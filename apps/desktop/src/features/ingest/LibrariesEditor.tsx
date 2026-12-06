import React, { useState, useRef, useEffect, useCallback } from 'react';
import {
  ActionIcon,
  Badge,
  Button,
  Card,
  Group,
  NativeSelect,
  SegmentedControl,
  Stack,
  Text,
  TextInput
} from '@mantine/core';
import {
  BookOpen,
  Building2,
  ChevronLeft,
  ChevronRight,
  Download,
  Globe,
  Plus,
  Search,
  Trash2,
  Upload
} from 'lucide-react';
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
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useUIStore } from '@/state/useUIStore';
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

const DEFAULT_CATEGORIES = ['project_custom', 'company_suffixes', 'person_names', 'address_terms'];

function deduplicateSynonyms(items: SynonymEntry[]): SynonymEntry[] {
  const seenIds = new Set<string>(), seenDomainTerms = new Set<string>(), result: SynonymEntry[] = [];
  for (const item of items) {
    const key = `${item.domain}::${item.rawTerm.toLowerCase()}`;
    if (!seenIds.has(item.id) &&
      !seenDomainTerms.has(key)) {
      seenIds.add(item.id);
      seenDomainTerms.add(key);
      result.push(item);
    }
  }
  return result;
}

function useLibraries(client: ApiClient | null) {
  const [entries, setEntries] = useState<SynonymEntry[]>([]),
    [total, setTotal] = useState(0),
    [allTotal, setAllTotal] = useState<number |
      null>(null);
  const [tier, setTier] = useState<'all' |
    'global' |
    'project'>('all'),
    [searchTerm, setSearchTerm] = useState(''),
    [debouncedQuery, setDebouncedQuery] = useState(''),
    [page, setPage] = useState(0);
  const [newRaw, setNewRaw] = useState(''),
    [newCanonical, setNewCanonical] = useState(''),
    [selectedCategory, setSelectedCategory] = useState('project_custom');
  const [isAdding, setIsAdding] = useState(false),
    [isImporting, setIsImporting] = useState(false),
    [isExporting, setIsExporting] = useState(false);

  const requestSeqRef = useRef(0),
    addingRef = useRef(false),
    importingRef = useRef(false),
    exportingRef = useRef(false);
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
    if (!searchTerm.trim()) { setDebouncedQuery(''); return; }
    const t = setTimeout(() => setDebouncedQuery(searchTerm.trim()), 150);
    return () => clearTimeout(t);
  }, [searchTerm]);

  const loadEntries = useCallback(async (signal?: AbortSignal) => {
    if (!client) return;
    const seq = ++requestSeqRef.current, isProjStale = captureGuard();
    const params = {
      offset: page * 100,
      limit: 100,
      ...(tier !== 'all'
        ? { scope: tier }
        : {}),
      ...(debouncedQuery
        ? { query: debouncedQuery }
        : {})
    };
    const res = unwrap(await listSynonymsApiV1LibrariesSynonymsGet(params, { client, ...(signal ? { signal } : {}) }));
    if (signal?.aborted || seq !== requestSeqRef.current || isProjStale()) return;
    const items = res?.items;
    const rawList: SynonymEntry[] = Array.isArray(items) ? items.map((raw, idx) => {
      const r = raw as unknown as Record<string, unknown>,
        domain = typeof r.category === 'string'
          ? r.category
          : 'project_custom',
        rawTerm = typeof r.term === 'string'
          ? r.term
          : `term_${String(idx)}`;
      return {
        id: typeof r.id === 'string' ||
          typeof r.id === 'number'
          ? String(r.id)
          : `lib_${String(idx)}`,
        domain,
        rawTerm,
        canonicalTerm: typeof r.canonical === 'string'
          ? r.canonical
          : rawTerm,
        isProjectOverride: r.scope === 'project'
          ? true
          : r.scope === 'global'
            ? false
            : domain === 'project_custom'
      };
    }) : [];
    const deduped = deduplicateSynonyms(rawList),
      nextTotal = typeof res?.total === 'number'
        ? res.total
        : deduped.length;
    setEntries(deduped);
    setTotal(nextTotal);
    if (tier === 'all' && !debouncedQuery) setAllTotal(nextTotal);
    if (page > 0 && page * 100 >= nextTotal) setPage(Math.max(0, Math.ceil(nextTotal / 100) - 1));
  }, [client, tier, debouncedQuery, page, captureGuard]);

  useEffect(() => {
    if (!client) return;
    let a = true;
    const controller = new AbortController();
    loadEntries(controller.signal).catch((err: unknown) => {
      if (a &&
        !controller.signal.aborted &&
        !(err instanceof DOMException &&
          err.name === 'AbortError'))
        showToast.problem(
          'Failed to load libraries',
          err
        );
    });
    return () => { a = false; controller.abort(); };
  }, [client, loadEntries, selectedProject]);

  const refreshAfterMutation = useCallback(async () => {
    if (tier === 'all' && !debouncedQuery) { await loadEntries(); return; }
    const isStale = captureGuard();
    setAllTotal(null);
    await Promise.all([
      loadEntries(),
      (client
        ? listSynonymsApiV1LibrariesSynonymsGet({ offset: 0, limit: 1 }, { client })
          .then((resp) => {
            const r = unwrap(resp);
            if (!isStale() &&
              typeof r?.total === 'number')
              setAllTotal(r.total);
          })
          .catch(() => undefined)
        : Promise.resolve()),
    ]);
  }, [client, tier, debouncedQuery, loadEntries, captureGuard]);

  const handleAddOverride = useCallback(async () => {
    if (addingRef.current) return;
    if (!newRaw.trim() ||
      !newCanonical.trim()) {
      showToast.error('Please enter both raw term and canonical replacement.');
      return;
    }
    if (!client) return;
    const rawTerm = newRaw.trim().toLowerCase(),
      canonicalTerm = newCanonical.trim(),
      domain = selectedCategory ||
        'project_custom',
      isStale = captureGuard();
    addingRef.current = true;
    setIsAdding(true);
    try {
      const res = unwrap(await createSynonymApiV1LibrariesSynonymsPost(
        {
          category: domain,
          term: rawTerm,
          canonical: canonicalTerm,
          variants: [rawTerm],
          scope: 'project'
        },
        { client }
      ));
      if (isStale()) return;
      const finalCanon = typeof res?.canonical === 'string' && res.canonical ? res.canonical : canonicalTerm;
      setNewRaw('');
      setNewCanonical('');
      markDownstreamStale(
        'normalize',
        'Synonym overrides modified'
      );
      await refreshAfterMutation();
      if (isStale()) return;
      showToast.success(`Added project synonym override: "${rawTerm}" → "${finalCanon}".`);
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to add synonym override', err);
    } finally {
      if (!isStale()) { addingRef.current = false; setIsAdding(false); }
    }
  }, [client, newRaw, newCanonical, selectedCategory, refreshAfterMutation, captureGuard]);

  const handleImportCsv = useCallback(async (directPath?: string) => {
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
      const res = unwrap(await importLibraryCsvApiV1LibrariesImportCsvPost(
        {
          file_path: filePath,
          category
        },
        { client }
      ));
      if (isStale()) return;
      markDownstreamStale('normalize', 'Synonym overrides modified');
      await refreshAfterMutation();
      if (isStale()) return;
      showToast.success(`Imported ${String(res?.count ?? 0)} library entries into "${res?.category ?? category}".`);
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to import library CSV', err);
    } finally {
      if (!isStale()) { importingRef.current = false; setIsImporting(false); }
    }
  }, [client, selectedCategory, refreshAfterMutation, captureGuard]);

  const handleExportCsv = useCallback(async () => {
    if (!client || exportingRef.current) return;
    const isStale = captureGuard();
    exportingRef.current = true;
    setIsExporting(true);
    try {
      if (isTauri()) {
        const dest = await save({
          defaultPath: 'synonyms_library.csv',
          filters: [{
            name: 'CSV Synonym Library',
            extensions: ['csv']
          }]
        });
        if (isStale() || !dest) return;
        const res = unwrap(await exportLibraryCsvApiV1LibrariesExportCsvGet(
          { destination_path: dest },
          { client }
        )) as {
          path?: string;
          count?: number
        };
        if (isStale()) return;
        showToast.success(`Exported ${String(res?.count ?? 0)} library entries to ${res?.path ?? dest}.`);
        return;
      }
      const csvData = unwrap(await exportLibraryCsvApiV1LibrariesExportCsvGet(
        undefined,
        {
          client,
          headers: { Accept: 'text/csv' }
        }
      ));
      const csvText = typeof csvData === 'string' ? csvData : '';
      if (isStale()) return;
      downloadBlob(csvText, 'library_all.csv', 'text/csv;charset=utf-8');
      showToast.success('Exported synonym library CSV.');
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to export library CSV', err);
    } finally {
      if (!isStale()) { exportingRef.current = false; setIsExporting(false); }
    }
  }, [client, captureGuard]);

  const handleDelete = useCallback(async (id: string) => {
    if (!client) return;
    const isStale = captureGuard();
    try {
      await deleteSynonymApiV1LibrariesSynonymsSynonymIdDelete(id, { client });
      if (isStale()) return;
      markDownstreamStale('normalize', 'Synonym overrides modified'); await refreshAfterMutation();
      if (isStale()) return;
      showToast.info('Deleted library entry.');
    } catch (err: unknown) { if (!isStale()) showToast.problem('Failed to delete library entry', err); }
  }, [client, refreshAfterMutation, captureGuard]);

  return {
    entries,
    total,
    allTotal,
    debouncedQuery,
    tier,
    setTier: (t: 'all' |
      'global' |
      'project') => {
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
    handleDelete
  };
}

export function LibrariesEditor(): React.JSX.Element {
  const { client } = useEngine();
  const canonicalInputRef = useRef<HTMLInputElement>(null);
  const {
    entries,
    total,
    allTotal,
    debouncedQuery,
    tier,
    setTier,
    searchTerm,
    setSearchTerm,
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
    handleDelete
  } = useLibraries(client);
  const totalPages = Math.ceil(total / 100), safePage = page >= totalPages && totalPages > 0 ? totalPages - 1 : page;
  const allCount = tier === 'all' && !debouncedQuery ? (allTotal ?? total) : allTotal;
  const categoryOptions = DEFAULT_CATEGORIES.includes(selectedCategory)
    ? DEFAULT_CATEGORIES
    : [
      selectedCategory,
      ...DEFAULT_CATEGORIES
    ];

  const saveRef = useRef<() => void>(() => { });
  saveRef.current = () => {
    if (newRaw.trim() || newCanonical.trim()) {
      void handleAddOverride();
    }
  };
  useEffect(() => {
    const onSave = (e: Event) => {
      if (useUIStore.getState().activeModal !== null) return;
      e.preventDefault();
      saveRef.current();
    };
    window.addEventListener('fuse:save-active', onSave);
    return () => { window.removeEventListener('fuse:save-active', onSave); };
  }, []);

  const handlePrefillSeedOverride = (entry: SynonymEntry) => {
    setSelectedCategory(entry.domain || 'project_custom');
    setNewRaw(entry.rawTerm);
    setNewCanonical(entry.canonicalTerm);
    canonicalInputRef.current?.focus();
    canonicalInputRef.current?.select();
  };

  return (
    <Card withBorder padding="sm" radius="md">
      <Group justify="space-between" pb="sm" mb="sm" className="border-b border-border" wrap="wrap">
        <div>
          <Group gap="xs">
            <BookOpen className="w-4 h-4 text-primary" />
            <Text
              size="sm"
              fw={600}
            >Synonym &amp; Acronym Standardization Libraries</Text>
          </Group>
          <Text
            size="xs"
            c="dimmed"
          >Global built-in seed dictionaries and project-specific custom overrides.</Text>
        </div>
        <SegmentedControl
          size="xs"
          value={tier}
          onChange={(v) => setTier(v as typeof tier)}
          data={[
            {
              value: 'all',
              label: allCount !== null
                ? `All (${String(allCount)})`
                : 'All'
            },
            {
              value: 'global',
              label: 'Global Seeds'
            },
            {
              value: 'project',
              label: 'Project Overrides'
            }
          ]}
        />
      </Group>
      <Stack gap="sm">
        <Group gap="xs" wrap="wrap">
          <TextInput
            size="xs"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.currentTarget.value)}
            placeholder="Search synonym terms or canonical replacements..."
            aria-label="Search synonyms"
            leftSection={<Search className="w-4 h-4" />}
            className="flex-1 min-w-[200px]"
          />
          <NativeSelect
            size="xs"
            aria-label="Synonym category"
            value={selectedCategory}
            data={categoryOptions}
            onChange={(e) => setSelectedCategory(e.currentTarget.value)}
          />
          <TextInput
            size="xs"
            value={newRaw}
            onChange={(e) => setNewRaw(e.currentTarget.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                void handleAddOverride();
              }
            }}
            placeholder="Raw (e.g. corp)"
            aria-label="Raw synonym variant"
            className="w-32"
          />
          <TextInput
            ref={canonicalInputRef}
            size="xs"
            value={newCanonical}
            onChange={(e) => setNewCanonical(e.currentTarget.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                void handleAddOverride();
              }
            }}
            placeholder="Canonical"
            aria-label="Canonical replacement term"
            className="w-36"
          />
          <Button
            size="xs"
            loading={isAdding}
            leftSection={<Plus className="w-3.5 h-3.5" />}
            onClick={() => void handleAddOverride()}
          >Add Override</Button>
          <Button
            size="xs"
            variant="default"
            data-testid="import-library-csv-btn"
            loading={isImporting}
            leftSection={<Upload className="w-3.5 h-3.5 text-primary" />}
            onClick={() => void handleImportCsv()}
          >Import CSV</Button>
          <Button
            size="xs"
            variant="default"
            data-testid="export-library-csv-btn"
            loading={isExporting}
            leftSection={<Download className="w-3.5 h-3.5 text-primary" />}
            onClick={() => void handleExportCsv()}
          >Export CSV</Button>
        </Group>
        {entries.length > 0 ? (<>
          <Stack
            gap={6}
            tabIndex={0}
            role="region"
            aria-label="Synonym entries"
            className="max-h-[440px] overflow-y-auto pr-1"
          >{entries.map((e) => (
            <Group key={e.id} justify="space-between" p="xs" className="rounded-lg border border-border bg-card">
              <Group gap="xs">
                <span className="text-xs font-mono font-semibold">
                  {e.rawTerm}
                </span>
                <span className="text-xs text-muted-foreground">→</span>
                <Badge variant="light">
                  {e.canonicalTerm}
                </Badge>
                <Badge
                  variant="outline"
                  size="xs"
                >
                  {e.domain}
                </Badge>
              </Group>
              <Group gap="xs">
                <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
                  {e.isProjectOverride
                    ? <><Building2 className="w-3 h-3 text-primary" />Project Override</>
                    : <><Globe className="w-3 h-3" />Global Seed</>}
                </span>
                {e.isProjectOverride ? (
                  <ActionIcon
                    variant="subtle"
                    color="red"
                    size="sm"
                    aria-label={`Delete mapping ${e.rawTerm}`}
                    onClick={() => void handleDelete(e.id)}
                  >
                    <Trash2 className="w-3 h-3" />
                  </ActionIcon>
                ) : (
                  <Button
                    size="compact-xs"
                    variant="subtle"
                    data-testid={`override-seed-${e.rawTerm}-btn`}
                    aria-label={`Override global seed ${e.rawTerm}`}
                    onClick={() => handlePrefillSeedOverride(e)}
                  >Override</Button>
                )}
              </Group>
            </Group>
          ))}</Stack>
          <Group justify="space-between" className="text-xs text-muted-foreground">
            <span>Page {safePage + 1} of {Math.max(1, totalPages)} ({total} entries)</span>
            <Group gap="xs">
              <Button
                size="compact-xs"
                variant="default"
                disabled={safePage === 0}
                leftSection={<ChevronLeft className="w-3.5 h-3.5" />}
                onClick={() => setPage((p) => Math.max(
                  0,
                  p - 1
                ))}
              >Previous</Button>
              <Button
                size="compact-xs"
                variant="default"
                disabled={safePage >= totalPages - 1}
                rightSection={<ChevronRight className="w-3.5 h-3.5" />}
                onClick={() => setPage((p) => Math.min(
                  totalPages - 1,
                  p + 1
                ))}
              >Next</Button>
            </Group>
          </Group>
        </>) : <div className="p-8 text-center rounded-lg bg-muted/40 border border-border text-xs text-muted-foreground">No standardization entries found for the selected tier.</div>}
      </Stack>
    </Card>
  );
}
