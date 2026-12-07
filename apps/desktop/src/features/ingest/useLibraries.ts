import { useState, useRef, useEffect, useCallback } from 'react';
import { isTauri } from '@tauri-apps/api/core';
import { open, save } from '@tauri-apps/plugin-dialog';
import { unwrap, type ApiClient } from '@/api/client';
import {
  createSynonymApiV1LibrariesSynonymsPost,
  deleteSynonymApiV1LibrariesSynonymsSynonymIdDelete,
  exportLibraryCsvApiV1LibrariesExportCsvGet,
  importLibraryCsvApiV1LibrariesImportCsvPost,
  listSynonymsApiV1LibrariesSynonymsGet,
} from '@/api/generated/endpoints';
import type { SynonymEntry as ApiSynonymEntry } from '@/api/generated/model';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { markDownstreamStale } from '@/lib/columnUtils';
import { downloadBlob } from '@/lib/download';
import { showToast } from '@/lib/toast';

export interface SynonymEntry {
  id: string;
  domain: string;
  rawTerm: string;
  canonicalTerm: string;
  isProjectOverride: boolean;
}

export const DEFAULT_CATEGORIES = ['project_custom', 'company_suffixes', 'person_names', 'address_terms'];

function deduplicateSynonyms(items: SynonymEntry[]): SynonymEntry[] {
  const seenIds = new Set<string>();
  const seenDomainTerms = new Set<string>();
  const result: SynonymEntry[] = [];
  for (const item of items) {
    const key = `${item.domain}::${item.rawTerm.toLowerCase()}`;
    if (!seenIds.has(item.id) && !seenDomainTerms.has(key)) {
      seenIds.add(item.id);
      seenDomainTerms.add(key);
      result.push(item);
    }
  }
  return result;
}

function mapApiSynonym(r: ApiSynonymEntry, idx: number): SynonymEntry {
  const domain = typeof r.category === 'string' && r.category ? r.category : 'project_custom';
  const rawTerm = typeof r.term === 'string' && r.term ? r.term : `term_${String(idx)}`;
  return {
    id: r.id || `lib_${String(idx)}`,
    domain,
    rawTerm,
    canonicalTerm: typeof r.canonical === 'string' && r.canonical ? r.canonical : rawTerm,
    isProjectOverride: r.scope === 'project' ? true : r.scope === 'global' ? false : domain === 'project_custom',
  };
}

export function useLibraries(client: ApiClient | null) {
  const [entries, setEntries] = useState<SynonymEntry[]>([]);
  const [total, setTotal] = useState(0);
  const [allTotal, setAllTotal] = useState<number | null>(null);
  const [tier, setTier] = useState<'all' | 'global' | 'project'>('all');
  const [searchTerm, setSearchTerm] = useState('');
  const [debouncedQuery, setDebouncedQuery] = useState('');
  const [page, setPage] = useState(0);
  const [newRaw, setNewRaw] = useState('');
  const [newCanonical, setNewCanonical] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('project_custom');
  const [isAdding, setIsAdding] = useState(false);
  const [isImporting, setIsImporting] = useState(false);
  const [isExporting, setIsExporting] = useState(false);

  const requestSeqRef = useRef(0);
  const addingRef = useRef(false);
  const importingRef = useRef(false);
  const exportingRef = useRef(false);
  const { selectedProject, captureGuard } = useProjectGuard(() => {
    requestSeqRef.current += 1;
    addingRef.current = false;
    importingRef.current = false;
    exportingRef.current = false;
    setEntries([]);
    setTotal(0);
    setAllTotal(null);
    setPage(0);
    setIsAdding(false);
    setIsImporting(false);
    setIsExporting(false);
  });

  useEffect(() => {
    if (!searchTerm.trim()) {
      setDebouncedQuery('');
      return;
    }
    const t = setTimeout(() => setDebouncedQuery(searchTerm.trim()), 150);
    return () => clearTimeout(t);
  }, [searchTerm]);

  const loadEntries = useCallback(
    async (signal?: AbortSignal) => {
      if (!client) return;
      const seq = ++requestSeqRef.current;
      const isProjStale = captureGuard();
      const params = {
        offset: page * 100,
        limit: 100,
        ...(tier !== 'all' ? { scope: tier } : {}),
        ...(debouncedQuery ? { query: debouncedQuery } : {}),
      };
      const res = unwrap(
        await listSynonymsApiV1LibrariesSynonymsGet(params, { client, ...(signal ? { signal } : {}) }),
      );
      if (signal?.aborted || seq !== requestSeqRef.current || isProjStale()) return;
      const items = res?.items;
      const rawList: SynonymEntry[] = Array.isArray(items) ? items.map(mapApiSynonym) : [];
      const deduped = deduplicateSynonyms(rawList);
      const nextTotal = typeof res?.total === 'number' ? res.total : deduped.length;
      setEntries(deduped);
      setTotal(nextTotal);
      if (tier === 'all' && !debouncedQuery) setAllTotal(nextTotal);
      if (page > 0 && page * 100 >= nextTotal) setPage(Math.max(0, Math.ceil(nextTotal / 100) - 1));
    },
    [client, tier, debouncedQuery, page, captureGuard],
  );

  useEffect(() => {
    if (!client) return;
    let a = true;
    const controller = new AbortController();
    loadEntries(controller.signal).catch((err: unknown) => {
      if (a && !controller.signal.aborted && !(err instanceof DOMException && err.name === 'AbortError')) {
        showToast.problem('Failed to load libraries', err);
      }
    });
    return () => {
      a = false;
      controller.abort();
    };
  }, [client, loadEntries, selectedProject]);

  const refreshAfterMutation = useCallback(async () => {
    if (tier === 'all' && !debouncedQuery) {
      await loadEntries();
      return;
    }
    const isStale = captureGuard();
    setAllTotal(null);
    await Promise.all([
      loadEntries(),
      client
        ? listSynonymsApiV1LibrariesSynonymsGet({ offset: 0, limit: 1 }, { client })
            .then((resp) => {
              const r = unwrap(resp);
              if (!isStale() && typeof r?.total === 'number') setAllTotal(r.total);
            })
            .catch(() => undefined)
        : Promise.resolve(),
    ]);
  }, [client, tier, debouncedQuery, loadEntries, captureGuard]);

  const handleAddOverride = useCallback(async () => {
    if (addingRef.current) return;
    if (!newRaw.trim() || !newCanonical.trim()) {
      showToast.error('Please enter both raw term and canonical replacement.');
      return;
    }
    if (!client) return;
    const rawTerm = newRaw.trim().toLowerCase();
    const canonicalTerm = newCanonical.trim();
    const domain = selectedCategory || 'project_custom';
    const isStale = captureGuard();
    addingRef.current = true;
    setIsAdding(true);
    try {
      const res = unwrap(
        await createSynonymApiV1LibrariesSynonymsPost(
          { category: domain, term: rawTerm, canonical: canonicalTerm, variants: [rawTerm], scope: 'project' },
          { client },
        ),
      );
      if (isStale()) return;
      const finalCanon = typeof res?.canonical === 'string' && res.canonical ? res.canonical : canonicalTerm;
      setNewRaw('');
      setNewCanonical('');
      markDownstreamStale('normalize', 'Synonym overrides modified');
      await refreshAfterMutation();
      if (isStale()) return;
      showToast.success(`Added project synonym override: "${rawTerm}" → "${finalCanon}".`);
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to add synonym override', err);
    } finally {
      if (!isStale()) {
        addingRef.current = false;
        setIsAdding(false);
      }
    }
  }, [client, newRaw, newCanonical, selectedCategory, refreshAfterMutation, captureGuard]);

  const handleImportCsv = useCallback(
    async (directPath?: string) => {
      if (!client || importingRef.current) return;
      const isStale = captureGuard();
      const category = selectedCategory || 'project_custom';
      importingRef.current = true;
      let filePath = directPath;
      if (!filePath) {
        try {
          const sel = await open({ multiple: false, filters: [{ name: 'CSV Synonym Library', extensions: ['csv'] }] });
          if (isStale() || typeof sel !== 'string' || !sel) return;
          filePath = sel;
        } catch (err: unknown) {
          if (!isStale()) showToast.problem('Failed to open file dialog', err);
          return;
        } finally {
          if (!filePath && !isStale()) importingRef.current = false;
        }
      }
      if (isStale() || !filePath) {
        if (!isStale()) importingRef.current = false;
        return;
      }
      setIsImporting(true);
      try {
        const res = unwrap(
          await importLibraryCsvApiV1LibrariesImportCsvPost({ file_path: filePath, category }, { client }),
        );
        if (isStale()) return;
        markDownstreamStale('normalize', 'Synonym overrides modified');
        await refreshAfterMutation();
        if (isStale()) return;
        showToast.success(`Imported ${String(res?.count ?? 0)} library entries into "${res?.category ?? category}".`);
      } catch (err: unknown) {
        if (!isStale()) showToast.problem('Failed to import library CSV', err);
      } finally {
        if (!isStale()) {
          importingRef.current = false;
          setIsImporting(false);
        }
      }
    },
    [client, selectedCategory, refreshAfterMutation, captureGuard],
  );

  const handleExportCsv = useCallback(async () => {
    if (!client || exportingRef.current) return;
    const isStale = captureGuard();
    exportingRef.current = true;
    setIsExporting(true);
    try {
      if (isTauri()) {
        const dest = await save({
          defaultPath: 'synonyms_library.csv',
          filters: [{ name: 'CSV Synonym Library', extensions: ['csv'] }],
        });
        if (isStale() || !dest) return;
        const res = unwrap(
          await exportLibraryCsvApiV1LibrariesExportCsvGet({ destination_path: dest }, { client }),
        ) as { path?: string; count?: number };
        if (isStale()) return;
        showToast.success(`Exported ${String(res?.count ?? 0)} library entries to ${res?.path ?? dest}.`);
        return;
      }
      const csvData = unwrap(
        await exportLibraryCsvApiV1LibrariesExportCsvGet(undefined, { client, headers: { Accept: 'text/csv' } }),
      );
      const csvText = typeof csvData === 'string' ? csvData : '';
      if (isStale()) return;
      downloadBlob(csvText, 'library_all.csv', 'text/csv;charset=utf-8');
      showToast.success('Exported synonym library CSV.');
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to export library CSV', err);
    } finally {
      if (!isStale()) {
        exportingRef.current = false;
        setIsExporting(false);
      }
    }
  }, [client, captureGuard]);

  const handleDelete = useCallback(
    async (id: string) => {
      if (!client) return;
      const isStale = captureGuard();
      try {
        await deleteSynonymApiV1LibrariesSynonymsSynonymIdDelete(id, { client });
        if (isStale()) return;
        markDownstreamStale('normalize', 'Synonym overrides modified');
        await refreshAfterMutation();
        if (isStale()) return;
        showToast.info('Deleted library entry.');
      } catch (err: unknown) {
        if (!isStale()) showToast.problem('Failed to delete library entry', err);
      }
    },
    [client, refreshAfterMutation, captureGuard],
  );

  return {
    entries,
    total,
    allTotal,
    debouncedQuery,
    tier,
    setTier: (t: 'all' | 'global' | 'project') => {
      setTier(t);
      setPage(0);
    },
    searchTerm,
    setSearchTerm: (q: string) => {
      setSearchTerm(q);
      setPage(0);
    },
    page,
    setPage,
    newRaw,
    setNewRaw,
    newCanonical,
    setNewCanonical,
    selectedCategory,
    setSelectedCategory,
    isAdding,
    isImporting,
    isExporting,
    handleAddOverride,
    handleImportCsv,
    handleExportCsv,
    handleDelete,
  };
}
