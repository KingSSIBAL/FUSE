/* eslint-disable react-refresh/only-export-components */
import React, { useState, useRef, useEffect, useCallback, useMemo } from 'react';
import { ActionIcon, Alert, Badge, Button, Card, Group, NativeSelect, Progress, Stack, Table, Tabs, Text, TextInput, Title } from '@mantine/core';
import {
  Database, Activity, Wand2, BookOpen, Link2, Unlink, UploadCloud, FolderOpen, Save, FileText,
  AlertTriangle, ArrowUp, ArrowDown, ArrowUpDown, Check, Search, ChevronDown,
  ChevronRight,
} from 'lucide-react';
import { open } from '@tauri-apps/plugin-dialog';
import { isTauri } from '@tauri-apps/api/core';
import { getCurrentWebview } from '@tauri-apps/api/webview';
import { useEngine } from '@/context/EngineContext';
import { ApiError, type ApiClient, type ProfileResponseSchema } from '@/api/client';
import { useUIStore, persistLinkModeChange, type LinkMode } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { CompletenessChartCard, LazyColumnProfileChart, SampleRecordsCard } from '@/features/ingest/ExploratoryCharts';
import { LibrariesEditor } from '@/features/ingest/LibrariesEditor';
import { MacroStepChain } from '@/features/normalize/MacroStepChain';
import { isGroundTruthOrInternalColumn, markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { normalizePath } from './ProjectsView';

export interface SourceFileItem { id: string; name: string; path: string; format: 'csv' | 'tsv' | 'parquet' | 'xlsx'; sizeBytes: number; rowCount?: number | undefined; uniqueIdCol?: string | undefined; truthCol?: string | undefined; }
export interface ColumnMappingPair { id: string; sourceLCol: string; sourceRCol: string; canonicalName: string; semanticType: string; isMapped: boolean; }
export interface ColumnProfileData {
  columnName: string; sourceDataset: string; semanticType?: string | undefined; totalCount: number; nullCount: number; nullPercentage: number; inferredType: string;
  avgLength?: number | undefined; minValue?: string | undefined; maxValue?: string | undefined; formatMaskPattern?: string | undefined; patterns?: string[] | undefined;
  distinctCount: number; distinctRatio: number; placeholderCount?: number | undefined; placeholderPercentage?: number | undefined; mixedScriptCount?: number | undefined;
  topValues: Array<{ value: string; count: number; percentage: number }>;
}

const ALLOWED_EXTS = ['.csv', '.tsv', '.tab', '.parquet', '.pq', '.xlsx'];
const SEMANTIC_TYPES = ['person_name', 'email', 'phone', 'date', 'datetime', 'postal_code', 'address', 'company_name', 'numeric_id', 'uuid', 'id', 'numeric', 'categorical', 'boolean', 'url', 'ip_address', 'free_text', 'unknown'] as const;
type SortField = 'columnName' | 'inferredType' | 'semanticType' | 'completeness' | 'distinctRatio';
const HEADERS: ReadonlyArray<{ field: SortField; label: string; right?: boolean }> = [{ field: 'columnName', label: 'Column' }, { field: 'inferredType', label: 'DuckDB Type' }, { field: 'semanticType', label: 'Semantic Type' }, { field: 'completeness', label: 'Completeness' }, { field: 'distinctRatio', label: 'Distinct', right: true }];
const asStr = (v: unknown, fb = ''): string => (typeof v === 'string' && v ? v : fb);
const inferFormat = (p: string): SourceFileItem['format'] => { const ext = p.split('.').pop()?.toLowerCase(); return ext === 'parquet' || ext === 'pq' ? 'parquet' : ext === 'xlsx' ? 'xlsx' : ext === 'tsv' || ext === 'tab' ? 'tsv' : 'csv'; };
const isTermJob = (st?: string): boolean => st === 'completed' || st === 'done' || st === 'failed' || st === 'cancelled' || st === 'interrupted';
const sanitizeCanon = (raw: string, fb: string): string => (raw.trim() || fb).replace(/[^A-Za-z0-9_]/g, '_').replace(/^([0-9])/, 'col_$1');

export function FilePickerIngest(): React.JSX.Element {
  const { client } = useEngine(), linkMode = useUIStore((s) => s.projectMetadata?.linkMode ?? 'dedupe_only'), selectedProject = useUIStore((s) => s.selectedProject);
  const termAt = useJobProgressStore((s) => (isTermJob(s.status) ? s.lastUpdated : 0));
  const [sources, setSources] = useState<SourceFileItem[]>([]), [selectedSource, setSelectedSource] = useState<string | null>(null);
  const [uniqueIdCol, setUniqueIdCol] = useState('id'), [truthCol, setTruthCol] = useState(''), [isDragging, setIsDragging] = useState(false), [formatError, setFormatError] = useState<string | null>(null);
  const selectedSourceRef = useRef<string | null>(null), sourcesRef = useRef<SourceFileItem[]>([]), dirtyRef = useRef({ uid: false, truth: false });
  const prevProjectRef = useRef(selectedProject), projectEpochRef = useRef(0), loadSeqRef = useRef(0), prevTermAtRef = useRef(termAt);
  const pendingByPathRef = useRef(new Map<string, { item: SourceFileItem; jobId?: string | undefined; optimistic: boolean }>());
  selectedSourceRef.current = selectedSource; sourcesRef.current = sources;

  const loadSources = useCallback(async () => {
    if (!client) return;
    const ep = projectEpochRef.current, seq = ++loadSeqRef.current;
    try {
      const srcs = (await client.get<{ sources?: Array<Record<string, unknown>> }>('/api/v1/projects/config'))?.sources ?? [];
      if (ep !== projectEpochRef.current || seq !== loadSeqRef.current) return;
      const hydrated: SourceFileItem[] = srcs.map((s, i) => {
        const name = asStr(s.name, `source_${String(i + 1)}`), p = asStr(s.file_path) || asStr(s.path) || name, truth = asStr(s.truth_col);
        const format = (asStr(s.format) || inferFormat(p)) as SourceFileItem['format'];
        const rawRows = typeof s.row_count === 'number' ? s.row_count : typeof s.rowCount === 'number' ? s.rowCount : typeof s.total_rows === 'number' ? s.total_rows : typeof s.totalRows === 'number' ? s.totalRows : undefined;
        return { id: `src_${String(i)}_${name}`, name, path: p, format, sizeBytes: typeof s.file_size_bytes === 'number' ? s.file_size_bytes : typeof s.size_bytes === 'number' ? s.size_bytes : 0, ...(typeof rawRows === 'number' ? { rowCount: rawRows } : {}), uniqueIdCol: asStr(s.unique_id_col, 'id'), truthCol: truth !== '__none__' ? truth : '' };
      });
      const jobs = useJobStore.getState().jobs, merged = [...hydrated];
      for (const [normP, pend] of pendingByPathRef.current) {
        if (!pend.optimistic) continue;
        const inConfig = hydrated.some((h) => normalizePath(h.path) === normP || h.name === pend.item.name);
        const jobDone = Boolean(pend.jobId && isTermJob(jobs[pend.jobId]?.status));
        if (inConfig || jobDone) pendingByPathRef.current.delete(normP);
        else if (!merged.some((s) => normalizePath(s.path) === normP || s.name === pend.item.name)) merged.push(pend.item);
      }
      sourcesRef.current = merged; setSources(merged);
      const active = (selectedSourceRef.current && merged.find((s) => s.name === selectedSourceRef.current)) || merged[0];
      setUniqueIdCol(active?.uniqueIdCol || 'id'); setTruthCol(active?.truthCol || '');
      dirtyRef.current = { uid: false, truth: false };
      useUIStore.getState().updateProjectMetadata({ hasSources: merged.length > 0, totalRows: merged.reduce((acc, s) => acc + (s.rowCount ?? 0), 0) });
    } catch { /* ignore */ }
  }, [client]);

  useEffect(() => {
    if (prevProjectRef.current !== selectedProject) {
      prevProjectRef.current = selectedProject;
      projectEpochRef.current += 1; loadSeqRef.current += 1; pendingByPathRef.current.clear();
      sourcesRef.current = []; setSources([]); setSelectedSource(null); setUniqueIdCol('id'); setTruthCol(''); setFormatError(null); dirtyRef.current = { uid: false, truth: false };
    }
    void loadSources();
  }, [loadSources, selectedProject]);
  useEffect(() => {
    const prev = prevTermAtRef.current;
    prevTermAtRef.current = termAt;
    if (termAt > 0 && termAt !== prev) void loadSources();
  }, [termAt, loadSources]);
  useEffect(() => useJobStore.subscribe((s, prev) => {
    if (s.jobs === prev.jobs) return;
    for (const p of pendingByPathRef.current.values()) if (p.optimistic && p.jobId && isTermJob(s.jobs[p.jobId]?.status)) { void loadSources(); break; }
  }), [loadSources]);

  const handleSelectSource = (srcName: string | null) => {
    setSelectedSource(srcName);
    const active = srcName ? sources.find((s) => s.name === srcName) : sources[0];
    setUniqueIdCol(active?.uniqueIdCol || 'id'); setTruthCol(active?.truthCol || '');
    dirtyRef.current = { uid: false, truth: false };
  };

  const handleSaveDesignations = useCallback(async () => {
    if (!client) return;
    const ep = projectEpochRef.current, reqProj = useUIStore.getState().selectedProject;
    const isStale = () => ep !== projectEpochRef.current || useUIStore.getState().selectedProject !== reqProj;
    const sendUid = dirtyRef.current.uid, sendTruth = dirtyRef.current.truth;
    if (!sendUid && !sendTruth) return;
    try {
      const srcs = (await client.get<{ sources?: Array<{ name: string }> }>('/api/v1/projects/config'))?.sources ?? [];
      if (isStale() || srcs.length === 0) return;
      const targets = selectedSource ? srcs.filter((s) => s.name === selectedSource) : srcs;
      if (targets.length === 0) return;
      const nextUid = uniqueIdCol.trim() || 'id', nextTruth = truthCol.trim() || null;
      for (const s of targets) {
        if (sendUid) { await client.put('/api/v1/sources/unique-id', { source_name: s.name, unique_id_col: nextUid }); if (isStale()) return; }
        if (sendTruth) { await client.put('/api/v1/sources/truth-column', { source_name: s.name, truth_col: nextTruth }); if (isStale()) return; }
      }
      showToast.success(targets.length === 1 ? `Updated column designations for '${targets[0]?.name ?? ''}'.` : `Updated column designations for ${String(targets.length)} sources.`);
      if (sendUid) {
        markDownstreamStale('ingest', 'Column designations modified');
      } else if (useUIStore.getState().isStageUnlocked('review')) {
        useUIStore.getState().setStageStatus('review', 'stale', 'Ground-truth column updated');
      }
      await loadSources();
    } catch (err: unknown) { if (!isStale()) showToast.error(`Failed to update designations: ${err instanceof Error ? err.message : String(err)}`); }
  }, [client, selectedSource, uniqueIdCol, truthCol, loadSources]);

  useEffect(() => { const fn = (e: Event) => { e.preventDefault(); void handleSaveDesignations(); }; window.addEventListener('fuse:save-active', fn); return () => window.removeEventListener('fuse:save-active', fn); }, [handleSaveDesignations]);

  const acceptPaths = useCallback((rawPaths: string[]) => {
    setFormatError(null);
    const valid = rawPaths.filter((p) => ALLOWED_EXTS.some((ext) => p.toLowerCase().endsWith(ext))), rejected = rawPaths.filter((p) => !valid.includes(p));
    if (rejected.length > 0) {
      const xls = rejected.filter((p) => p.toLowerCase().endsWith('.xls')).map((p) => p.split(/[\\/]/).pop() ?? p);
      const other = rejected.filter((p) => !p.toLowerCase().endsWith('.xls')).map((p) => p.split(/[\\/]/).pop() ?? p);
      const msg = [xls.length > 0 ? `Legacy Excel format (.xls) is not supported (${xls.join(', ')}). Please open the file in Excel and Save As .xlsx before importing.` : '', other.length > 0 ? `Unsupported file format: ${other.join(', ')}. Supported formats: CSV/TSV (.csv, .tsv, .tab), Parquet (.parquet, .pq), and Excel (.xlsx).` : ''].filter(Boolean).join(' ');
      setFormatError(msg); showToast.error(msg);
    }
    if (!client || valid.length === 0) return;
    const sanitizeSourceName = (raw: string, idx: number) => raw.replace(/\.[^.]+$/, '').replace(/[^A-Za-z0-9_]/g, '_').replace(/^([0-9])/, 'src_$1') || `source_${String(idx + 1)}`;
    const usedNames = new Set([...sourcesRef.current.map((s) => s.name.toLowerCase()), ...Array.from(pendingByPathRef.current.values(), (p) => p.item.name.toLowerCase())]), seenPaths = new Set<string>(), newItems: SourceFileItem[] = [];
    for (const [i, p] of valid.entries()) {
      const normP = normalizePath(p);
      if (seenPaths.has(normP)) continue;
      seenPaths.add(normP);
      const existing = sourcesRef.current.find((s) => normalizePath(s.path) === normP), pendingName = pendingByPathRef.current.get(normP)?.item.name, stem = sanitizeSourceName(p.split(/[\\/]/).pop() || `source_${String(i + 1)}`, i);
      let name = existing?.name ?? pendingName ?? stem, n = 2;
      if (!existing && !pendingName && usedNames.has(name.toLowerCase())) { while (usedNames.has(`${stem}_${String(n)}`.toLowerCase())) n += 1; name = `${stem}_${String(n)}`; }
      usedNames.add(name.toLowerCase());
      newItems.push({ id: existing?.id ?? `src_${String(Date.now())}_${String(i)}`, name, path: p, format: inferFormat(p), sizeBytes: existing?.sizeBytes ?? 0, ...(existing?.rowCount !== undefined ? { rowCount: existing.rowCount } : {}) });
    }
    for (const it of newItems) { const k = normalizePath(it.path); if (!pendingByPathRef.current.get(k)?.optimistic) pendingByPathRef.current.set(k, { item: it, optimistic: false }); }
    void (async () => {
      const ep = projectEpochRef.current;
      const added: SourceFileItem[] = [], queuedJobIds: string[] = [];
      try {
        for (const item of newItems) {
          const normP = normalizePath(item.path);
          try {
            const res = await client.post<{ job_id?: string }>('/api/v1/sources', { name: item.name, file_path: item.path, unique_id_col: uniqueIdCol.trim() || 'id', truth_col: truthCol.trim() || null });
            if (ep !== projectEpochRef.current) return;
            if (res?.job_id && !isTermJob(useJobStore.getState().jobs[res.job_id]?.status)) {
              queuedJobIds.push(res.job_id);
              pendingByPathRef.current.set(normP, { item, jobId: res.job_id, optimistic: true });
              useJobProgressStore.getState().updateProgress({ jobId: res.job_id, progress: 0, status: 'queued' });
            } else pendingByPathRef.current.delete(normP);
            added.push(item);
          } catch (err: unknown) {
            if (ep === projectEpochRef.current) pendingByPathRef.current.delete(normP);
            if (ep !== projectEpochRef.current) return;
            showToast.error(`Failed to ingest ${item.name}: ${err instanceof Error ? err.message : String(err)}`);
          }
        }
        if (ep !== projectEpochRef.current) return;
        if (added.length > 0) {
          loadSeqRef.current += 1; markDownstreamStale('ingest', 'Source files modified');
          const next = [...sourcesRef.current];
          for (const item of added) {
            const idx = next.findIndex((s) => normalizePath(s.path) === normalizePath(item.path) || s.name === item.name), prevItem = idx >= 0 ? next[idx] : undefined;
            if (prevItem) next[idx] = { ...prevItem, ...item, id: prevItem.id }; else next.push(item);
          }
          sourcesRef.current = next; setSources(next);
          useUIStore.getState().updateProjectMetadata({ hasSources: next.length > 0, totalRows: next.reduce((acc, s) => acc + (s.rowCount ?? 0), 0) });
          if (queuedJobIds.length === 0) { await loadSources(); if (ep !== projectEpochRef.current) return; }
          showToast.success(`Added ${String(added.length)} source file(s) for ingestion.`);
        }
      } finally {
        if (ep === projectEpochRef.current) for (const it of newItems) { const k = normalizePath(it.path); if (!pendingByPathRef.current.get(k)?.optimistic) pendingByPathRef.current.delete(k); }
      }
    })();
  }, [client, uniqueIdCol, truthCol, loadSources]);

  useEffect(() => {
    if (!isTauri()) return;
    let disposed = false, unlisten: (() => void) | undefined;
    void getCurrentWebview().onDragDropEvent((ev) => {
      if (ev.payload.type === 'enter' || ev.payload.type === 'over') setIsDragging(true);
      else if (ev.payload.type === 'leave') setIsDragging(false);
      else if (ev.payload.type === 'drop') { setIsDragging(false); acceptPaths(ev.payload.paths); }
    }).then((fn) => { if (disposed) fn(); else unlisten = fn; });
    return () => { disposed = true; unlisten?.(); };
  }, [acceptPaths]);

  const handlePickNative = async () => {
    try { const sel = await open({ multiple: true, filters: [{ name: 'Supported Data', extensions: ['csv', 'tsv', 'tab', 'parquet', 'pq', 'xlsx'] }] }); if (Array.isArray(sel)) acceptPaths(sel); else if (typeof sel === 'string') acceptPaths([sel]); }
    catch (err: unknown) { showToast.error(`Failed to open file dialog: ${err instanceof Error ? err.message : String(err)}`); }
  };

  return (
    <Stack gap="sm">
      {sources.length > 1 && <Group gap="xs"><Text size="xs" fw={600} c="dimmed">Target source:</Text><Button size="compact-xs" variant={!selectedSource ? 'light' : 'default'} aria-pressed={!selectedSource} onClick={() => handleSelectSource(null)}>All Sources</Button>{sources.map((s) => <Button key={s.id} size="compact-xs" variant={selectedSource === s.name ? 'light' : 'default'} aria-pressed={selectedSource === s.name} onClick={() => handleSelectSource(s.name)}>{s.name}</Button>)}</Group>}
      <Card withBorder padding="sm" radius="md">
        <Group justify="space-between" align="flex-end" wrap="wrap" gap="sm">
          <Group gap="sm" wrap="wrap" align="flex-end">
            <NativeSelect size="xs" label="Link Mode" data-testid="ingest-link-mode-select" value={linkMode} data={[{ value: 'dedupe_only', label: 'Dedupe Only' }, { value: 'link_only', label: 'Link Only' }, { value: 'link_and_dedupe', label: 'Link & Dedupe' }]} onChange={(e) => void persistLinkModeChange(client, e.currentTarget.value as LinkMode)} />
            <TextInput size="xs" label="Unique ID Column" data-testid="unique-id-input" value={uniqueIdCol} onChange={(e) => { dirtyRef.current.uid = true; setUniqueIdCol(e.currentTarget.value); }} placeholder="id" className="w-36 font-mono" />
            <TextInput size="xs" label="Ground-Truth Cluster Column (Optional)" data-testid="truth-column-input" value={truthCol} onChange={(e) => { dirtyRef.current.truth = true; setTruthCol(e.currentTarget.value); }} placeholder="e.g. cluster or entity_id" className="w-56 font-mono" />
          </Group>
          <Button size="xs" variant="default" data-testid="save-column-designations-btn" leftSection={<Save className="w-3.5 h-3.5" />} onClick={() => void handleSaveDesignations()}>Save Designations</Button>
        </Group>
      </Card>
      {formatError && <Alert color="red" role="alert" data-testid="file-format-error" icon={<AlertTriangle className="w-4 h-4" />} withCloseButton onClose={() => setFormatError(null)}>{formatError}</Alert>}
      <div role="button" tabIndex={0} aria-label="Upload data files dropzone — Drag & Drop Data Files or Browse Locally. Supports CSV/TSV, Parquet, and Excel (.xlsx). Native filesystem paths stream directly into DuckDB. Select Files" onClick={() => void handlePickNative()} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); void handlePickNative(); } }} className={`p-8 border-2 border-dashed rounded-xl text-center cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${isDragging ? 'border-primary bg-primary-tint' : 'border-border bg-muted/40 hover:border-input'}`}>
        <UploadCloud className="w-9 h-9 mx-auto text-primary/80 mb-2" /><Text size="sm" fw={600}>Drag &amp; Drop Data Files or Browse Locally</Text>{' '}
        <Text size="xs" c="dimmed" mt={4} mb="sm">Supports CSV/TSV, Parquet, and Excel (.xlsx). Native filesystem paths stream directly into DuckDB.</Text>{' '}
        <Button size="xs" variant="default" component="span" tabIndex={-1} aria-hidden="true" leftSection={<FolderOpen className="w-4 h-4" />} className="pointer-events-none">Select Files</Button>
      </div>
      {sources.length > 0 && (
        <Card withBorder padding="sm" radius="md">
          <Text size="xs" fw={600} mb="xs">Configured Data Sources ({sources.length})</Text>
          <div className="divide-y divide-border">{sources.map((s) => (
            <Group key={s.id} justify="space-between" py="xs" wrap="nowrap">
              <Group gap="xs" wrap="nowrap" className="min-w-0"><FileText className="w-4 h-4 text-primary shrink-0" /><div className="min-w-0"><Group gap={6}><Text size="xs" fw={500}>{s.name}</Text><Badge size="xs" variant="outline">{s.format.toUpperCase()}</Badge></Group><Text size="xs" c="dimmed" truncate className="font-mono">{s.path}</Text></div></Group>
              <div className="text-right text-xs font-mono tabular-nums text-muted-foreground shrink-0"><div>{s.rowCount !== undefined ? s.rowCount.toLocaleString() : 'Unknown'} rows</div><div>{(s.sizeBytes / 1024).toFixed(0)} KB</div></div>
            </Group>
          ))}</div>
        </Card>
      )}
    </Stack>
  );
}

async function resolveSchemaCols(client: ApiClient, src: string, rawCols?: string[], fb: string[] = []): Promise<string[]> {
  const clean = (cols: string[]) => cols.filter((c) => c !== '__row' && !isGroundTruthOrInternalColumn(c));
  const cfgCols = clean(rawCols ?? []);
  if (cfgCols.length > 0) return cfgCols;
  const s = await client.get<{ columns?: Array<{ name: string }> }>(`/api/v1/tables/${encodeURIComponent(src)}/schema`)
    .catch(() => client.get<{ columns?: Array<{ name: string }> }>(`/api/v1/tables/${encodeURIComponent(`src_${src}`)}/schema`).catch(() => null));
  const raw = s?.columns?.map((c) => c.name);
  return clean(raw && raw.length > 0 ? raw : fb);
}

export function buildLoadedPairs(colsL: string[], existingL: Record<string, string>, existingR: Record<string, string>, colsR: string[] = []): ColumnMappingPair[] {
  const validColsL = colsL.filter((c) => Boolean(c) && !isGroundTruthOrInternalColumn(c)), validSetL = new Set(validColsL);
  const validColsR = colsR.filter((c) => Boolean(c) && !isGroundTruthOrInternalColumn(c));
  const rByLow = new Map(validColsR.map((c) => [c.toLowerCase(), c]));
  const canonL: Record<string, string> = {}, canonR: Record<string, string> = {};
  for (const [c, k] of Object.entries(existingL)) if (c && k && !isGroundTruthOrInternalColumn(c) && !isGroundTruthOrInternalColumn(k)) canonL[k] = c;
  for (const [c, k] of Object.entries(existingR)) if (c && k && !isGroundTruthOrInternalColumn(c) && !isGroundTruthOrInternalColumn(k)) canonR[k] = c;
  const claimedL = new Set(Object.values(canonL)), claimedR = new Set(Object.values(canonR)), pairs: ColumnMappingPair[] = [];
  const hasSavedR = Object.keys(canonR).length > 0;
  for (const canon of new Set([...Object.keys(canonL), ...Object.keys(canonR)])) {
    if (isGroundTruthOrInternalColumn(canon)) continue;
    const leftCol = canonL[canon] ?? (validSetL.has(canon) && !claimedL.has(canon) ? canon : '');
    if (!leftCol) continue;
    claimedL.add(leftCol);
    const autoR = !hasSavedR ? (rByLow.get(canon.toLowerCase()) ?? rByLow.get(leftCol.toLowerCase())) : undefined;
    const matchedR = canonR[canon] ?? (autoR && !claimedR.has(autoR) ? autoR : '');
    if (matchedR) claimedR.add(matchedR);
    pairs.push({ id: `m_${String(pairs.length)}`, sourceLCol: leftCol, sourceRCol: matchedR, canonicalName: canon, semanticType: 'text', isMapped: Boolean(matchedR) });
  }
  for (const col of validColsL) {
    if (claimedL.has(col)) continue;
    const autoR = !hasSavedR ? rByLow.get(col.toLowerCase()) : undefined;
    const matchedR = autoR && !claimedR.has(autoR) ? autoR : '';
    if (matchedR) claimedR.add(matchedR);
    pairs.push({ id: `m_${String(pairs.length)}`, sourceLCol: col, sourceRCol: matchedR, canonicalName: col, semanticType: 'text', isMapped: Boolean(matchedR) });
  }
  return pairs;
}

export function findDuplicateRightColumns(pairs: ColumnMappingPair[]): string[] {
  const seen = new Set<string>(), dupes = new Set<string>();
  for (const m of pairs) if (m.isMapped && m.sourceLCol && m.sourceRCol) { if (seen.has(m.sourceRCol)) dupes.add(m.sourceRCol); else seen.add(m.sourceRCol); }
  return Array.from(dupes);
}

export function pairsToMappingRecords(pairs: ColumnMappingPair[]): { mappingL: Record<string, string>; mappingR: Record<string, string> } {
  const mappingL: Record<string, string> = {}, mappingR: Record<string, string> = {};
  for (const m of pairs) if (m.isMapped && m.sourceLCol && m.sourceRCol) { const canon = sanitizeCanon(m.canonicalName, m.sourceLCol); mappingL[m.sourceLCol] = canon; mappingR[m.sourceRCol] = canon; }
  return { mappingL, mappingR };
}

export function useColumnMappings(client: ApiClient | null) {
  const selectedProject = useUIStore((s) => s.selectedProject), doneAt = useJobProgressStore((s) => (s.status === 'done' ? s.lastUpdated : 0));
  const [mappings, setMappings] = useState<ColumnMappingPair[]>([]), [sourceNames, setSourceNames] = useState({ left: '', right: '' });
  const [secondarySources, setSecondarySources] = useState<string[]>([]), [availableRCols, setAvailableRCols] = useState<string[]>([]);
  const [isSaving, setIsSaving] = useState(false), [isSingleSource, setIsSingleSource] = useState(false);
  const leftRef = useRef<Record<string, string>>({}), spokesRef = useRef<Record<string, Record<string, string>>>({}), dirtyRef = useRef(false), rightRef = useRef('');
  const prevProjRef = useRef(selectedProject), projEpochRef = useRef(0), loadSeqRef = useRef(0), savingCountRef = useRef(0), prevDoneAtRef = useRef(doneAt);
  rightRef.current = sourceNames.right;

  const loadMappings = useCallback(async (targetR?: string) => {
    if (!client) return;
    const ep = projEpochRef.current, seq = ++loadSeqRef.current;
    try {
      const sources = (await client.get<{ sources?: Array<{ name: string; mapping?: Record<string, string>; columns?: string[] }> }>('/api/v1/projects/config'))?.sources ?? [];
      if (ep !== projEpochRef.current || seq !== loadSeqRef.current) return;
      if (sources.length < 2) { setIsSingleSource(true); setSecondarySources([]); setSourceNames({ left: sources[0]?.name ?? 'default', right: '' }); setMappings([]); return; }
      setIsSingleSource(false);
      const srcLObj = sources[0], srcL = srcLObj?.name ?? 'source_1', spokes = sources.slice(1).map((s) => s.name).filter(Boolean);
      leftRef.current = { ...(srcLObj?.mapping ?? {}) }; setSecondarySources(spokes);
      spokesRef.current = Object.fromEntries(sources.slice(1).filter((s) => s.name).map((s) => [s.name, { ...(s.mapping ?? {}) }]));
      const activeR = targetR && spokes.includes(targetR) ? targetR : (spokes[0] ?? 'source_2'), srcRObj = sources.find((s) => s.name === activeR) ?? sources[1];
      setSourceNames({ left: srcL, right: activeR });
      const [colsL, colsR] = await Promise.all([resolveSchemaCols(client, srcL, srcLObj?.columns, Object.keys(srcLObj?.mapping ?? {})), resolveSchemaCols(client, activeR, srcRObj?.columns, Object.keys(srcRObj?.mapping ?? {}))]);
      if (ep !== projEpochRef.current || seq !== loadSeqRef.current) return;
      setAvailableRCols(colsR); setMappings(buildLoadedPairs(colsL, srcLObj?.mapping ?? {}, srcRObj?.mapping ?? {}, colsR));
    } catch { if (ep === projEpochRef.current && seq === loadSeqRef.current) setMappings([]); }
  }, [client]);

  useEffect(() => {
    if (prevProjRef.current !== selectedProject) { prevProjRef.current = selectedProject; projEpochRef.current += 1; setIsSaving(false); }
    loadSeqRef.current += 1; setMappings([]); setSecondarySources([]); setAvailableRCols([]); leftRef.current = {}; spokesRef.current = {}; dirtyRef.current = false; void loadMappings();
  }, [loadMappings, selectedProject]);
  useEffect(() => {
    const prev = prevDoneAtRef.current;
    prevDoneAtRef.current = doneAt;
    if (doneAt > 0 && doneAt !== prev && !dirtyRef.current && savingCountRef.current === 0) void loadMappings(rightRef.current || undefined);
  }, [doneAt, loadMappings]);
  const duplicateRCols = useMemo(() => findDuplicateRightColumns(mappings), [mappings]);

  const handleSaveMappings = async () => {
    if (!client || !sourceNames.left || !sourceNames.right) { showToast.error('Two data sources must be present to save cross-source mappings.'); return; }
    if (duplicateRCols.length > 0) { showToast.error(`Duplicate target column mapping (${duplicateRCols.join(', ')}).`); return; }
    const leftName = sourceNames.left, rightName = sourceNames.right;
    const { mappingL, mappingR } = pairsToMappingRecords(mappings);
    const nextSpokes = { ...spokesRef.current, [rightName]: mappingR }, mergedL = { ...leftRef.current, ...mappingL };
    for (const m of mappings) {
      const canon = sanitizeCanon(m.canonicalName, m.sourceLCol);
      if (!m.isMapped && !Object.entries(nextSpokes).some(([sp, map]) => sp !== rightName && (Object.values(map).includes(canon) || Object.values(map).includes(m.canonicalName)))) delete mergedL[m.sourceLCol];
    }
    const activeCanons = mappings.filter((m) => m.isMapped && m.sourceLCol && m.sourceRCol).map((m) => sanitizeCanon(m.canonicalName, m.sourceLCol));
    if (activeCanons.some((c) => c.toLowerCase() === '__row') || Object.values(mergedL).some((c) => c.toLowerCase() === '__row')) { showToast.error('Canonical column name "__row" is reserved.'); return; }
    const seenCanon = new Set<string>(), dupCanons = new Set<string>();
    for (const c of activeCanons) { const k = c.toLowerCase(); if (seenCanon.has(k)) dupCanons.add(c); else seenCanon.add(k); }
    const seenMerged = new Set<string>();
    for (const c of Object.values(mergedL)) { const k = c.toLowerCase(); if (seenMerged.has(k)) dupCanons.add(c); else seenMerged.add(k); }
    if (dupCanons.size > 0) { showToast.error(`Duplicate canonical column name (${Array.from(dupCanons).join(', ')}).`); return; }
    const ep = projEpochRef.current, seq = loadSeqRef.current, reqProj = useUIStore.getState().selectedProject;
    const isStale = () => ep !== projEpochRef.current || seq !== loadSeqRef.current || useUIStore.getState().selectedProject !== reqProj;
    savingCountRef.current += 1; setIsSaving(true);
    try {
      await client.put('/api/v1/sources/mapping', { source_name: leftName, mapping: mergedL });
      if (isStale()) return;
      await client.put('/api/v1/sources/mapping', { source_name: rightName, mapping: mappingR });
      if (isStale()) return;
      spokesRef.current = nextSpokes; leftRef.current = mergedL; dirtyRef.current = false;
      markDownstreamStale('ingest', 'Column mappings modified');
      showToast.success(`Saved column mappings for '${leftName}' and '${rightName}'.`);
    } catch (err: unknown) { if (!isStale()) showToast.error(`Failed to save mappings: ${err instanceof Error ? err.message : String(err)}`); }
    finally { savingCountRef.current -= 1; if (savingCountRef.current === 0) setIsSaving(false); }
  };

  return { mappings, duplicateRCols, sourceNames, secondarySources, availableRCols, isSaving, isSingleSource, selectRightSource: (r: string) => { dirtyRef.current = false; void loadMappings(r); }, toggleMapped: (id: string) => { setMappings((p) => p.map((m) => { if (m.id !== id) return m; const next = Boolean(m.sourceLCol && m.sourceRCol) && !m.isMapped; if (next !== m.isMapped) dirtyRef.current = true; return { ...m, isMapped: next }; })); }, updateMappingRCol: (id: string, col: string) => { dirtyRef.current = true; setMappings((p) => p.map((m) => (m.id === id ? { ...m, sourceRCol: col, isMapped: Boolean(m.sourceLCol && col) } : m))); }, updateCanonicalName: (id: string, canonicalName: string) => { dirtyRef.current = true; setMappings((p) => p.map((m) => (m.id === id ? { ...m, canonicalName } : m))); }, handleSaveMappings };
}

export function ColumnMappingEditor(): React.JSX.Element {
  const { client } = useEngine();
  const { mappings, duplicateRCols, sourceNames, secondarySources, selectRightSource, availableRCols, isSaving, isSingleSource, toggleMapped, updateMappingRCol, updateCanonicalName, handleSaveMappings } = useColumnMappings(client);
  const saveRef = useRef(handleSaveMappings);
  saveRef.current = handleSaveMappings;
  useEffect(() => {
    const fn = (e: Event) => { e.preventDefault(); void saveRef.current(); };
    window.addEventListener('fuse:save-active', fn);
    return () => window.removeEventListener('fuse:save-active', fn);
  }, []);

  return (
    <Card withBorder padding="sm" radius="md">
      <Group justify="space-between" pb="sm" mb="sm" className="border-b border-border">
        <div>
          <Group gap="xs">
            <Link2 className="w-4 h-4 text-primary" /><Title order={2} fz={18} lh="28px" fw={600}>Cross-Source Column Alignment</Title>
            {sourceNames.left && sourceNames.right && (secondarySources.length > 1
              ? <Group gap={6}><Badge variant="outline" size="xs">{sourceNames.left} (anchor)</Badge><span className="text-xs text-muted-foreground">↔</span><NativeSelect size="xs" aria-label="Select secondary source to align" value={sourceNames.right} data={secondarySources} onChange={(e) => selectRightSource(e.currentTarget.value)} /></Group>
              : <Badge variant="outline" size="xs">{sourceNames.left} ↔ {sourceNames.right}</Badge>)}
          </Group>
          <Text size="xs" c="dimmed" mt={2}>Align attributes across sources against your primary anchor table.</Text>
        </div>
        <Button size="xs" data-testid="save-column-mappings-btn" leftSection={<Save className="w-3.5 h-3.5" />} loading={isSaving} disabled={isSingleSource || mappings.length === 0 || duplicateRCols.length > 0} onClick={() => void handleSaveMappings()}>Save Mappings</Button>
      </Group>
      {duplicateRCols.length > 0 && <Alert color="red" role="alert" mb="sm">Duplicate target column selection ({duplicateRCols.join(', ')}). Map each secondary column at most once before saving.</Alert>}
      {mappings.length > 0 ? (
        <Stack gap="xs">{mappings.map((m, idx) => {
          const opts = [{ value: '', label: '-- Unmapped --' }, ...(m.sourceRCol && !availableRCols.includes(m.sourceRCol) ? [{ value: m.sourceRCol, label: `${m.sourceRCol} (unlisted)` }] : []), ...availableRCols.map((c) => ({ value: c, label: c }))];
          return (
            <div key={m.id} data-testid="column-mapping-row" className={`p-2 rounded-lg border border-border flex items-center justify-between gap-2 ${m.isMapped ? 'bg-card' : 'bg-muted/40 opacity-60'}`}>
              <Group gap="xs" wrap="wrap">
                <span className="text-xs font-mono text-muted-foreground w-5">{idx + 1}.</span><span className="text-xs font-mono bg-card px-2 py-0.5 rounded border border-border">{m.sourceLCol}</span><Link2 className="w-3.5 h-3.5 text-muted-foreground" />
                {availableRCols.length > 0 ? <NativeSelect size="xs" aria-label={`Target column for ${m.sourceLCol}`} value={m.sourceRCol} data={opts} onChange={(e) => updateMappingRCol(m.id, e.currentTarget.value)} /> : <span className="text-xs font-mono bg-card px-2 py-0.5 rounded border border-border">{m.sourceRCol || '—'}</span>}
                <span className="text-xs text-muted-foreground">as</span>
                <TextInput size="xs" aria-label={`Canonical column name for ${m.sourceLCol}`} value={m.canonicalName} onChange={(e) => updateCanonicalName(m.id, e.currentTarget.value)} placeholder={m.sourceLCol} className="w-36 font-mono" />
                <Badge size="xs" variant="light">{m.semanticType}</Badge>
              </Group>
              <Group gap={4} wrap="nowrap">
                <Button size="compact-xs" data-testid="toggle-mapped-btn" variant={m.isMapped ? 'default' : 'subtle'} disabled={!m.sourceLCol || !m.sourceRCol} leftSection={m.isMapped ? <Check className="w-3 h-3 text-primary" /> : <Unlink className="w-3 h-3" />} onClick={() => toggleMapped(m.id)}>{m.isMapped ? 'Linked' : 'Ignored'}</Button>
              </Group>
            </div>
          );
        })}</Stack>
      ) : <div className="p-8 text-center rounded-lg bg-muted/40 border border-border text-xs text-muted-foreground">No column mappings configured. Ingest at least two sources to align columns.</div>}
    </Card>
  );
}

function mapRawColumn(c: Record<string, unknown>, idx: number, src: string): ColumnProfileData {
  const totalCount = typeof c.total_count === 'number' ? c.total_count : 0, nullCount = typeof c.null_count === 'number' ? c.null_count : 0, distinctCount = typeof c.distinct_count === 'number' ? c.distinct_count : 0;
  const junk = c.junk_stats as { placeholder_count?: number; mixed_script_count?: number; detected_patterns?: unknown } | undefined, sem = typeof c.suggested_semantic_type === 'string' ? c.suggested_semantic_type : typeof c.semantic_type === 'string' ? c.semantic_type : undefined;
  const topRaw = (c.top_frequencies as ColumnProfileData['topValues'] | undefined) ?? c.top_values, phRaw = junk?.placeholder_count ?? c.placeholder_count, mixedRaw = junk?.mixed_script_count ?? c.mixed_script_count;
  const avgLen = typeof c.avg_string_length === 'number' ? c.avg_string_length : typeof c.avg_length === 'number' ? c.avg_length : undefined;
  const minVal = typeof c.min_value === 'string' && c.min_value ? c.min_value : typeof c.min_value === 'number' ? String(c.min_value) : undefined;
  const maxVal = typeof c.max_value === 'string' && c.max_value ? c.max_value : typeof c.max_value === 'number' ? String(c.max_value) : undefined;
  const rawPats: unknown[] = [...(Array.isArray(c.patterns) ? (c.patterns as unknown[]) : []), ...(Array.isArray(junk?.detected_patterns) ? (junk.detected_patterns as unknown[]) : [])];
  const pats = Array.from(new Set(rawPats.filter((x): x is string => typeof x === 'string' && Boolean(x))));
  const mask = typeof c.format_mask_pattern === 'string' && c.format_mask_pattern ? c.format_mask_pattern : pats[0];
  return {
    columnName: asStr(c.column) || asStr(c.column_name) || asStr(c.columnName) || `col_${String(idx)}`,
    sourceDataset: typeof c.source_dataset === 'string' ? c.source_dataset : src, ...(sem ? { semanticType: sem } : {}),
    totalCount, nullCount, nullPercentage: typeof c.null_percentage === 'number' ? c.null_percentage : totalCount > 0 ? (nullCount / totalCount) * 100 : 0,
    inferredType: asStr(c.dtype) || asStr(c.inferred_type) || 'VARCHAR',
    ...(avgLen !== undefined ? { avgLength: avgLen } : {}), ...(minVal !== undefined ? { minValue: minVal } : {}), ...(maxVal !== undefined ? { maxValue: maxVal } : {}),
    ...(mask ? { formatMaskPattern: mask } : {}), ...(pats.length > 0 ? { patterns: pats } : {}),
    distinctCount, distinctRatio: typeof c.distinct_ratio === 'number' ? c.distinct_ratio : totalCount > 0 ? distinctCount / totalCount : 0,
    placeholderCount: typeof phRaw === 'number' ? phRaw : 0, ...(typeof mixedRaw === 'number' ? { mixedScriptCount: mixedRaw } : {}),
    topValues: Array.isArray(topRaw) ? (topRaw as ColumnProfileData['topValues']) : [],
  };
}

export function ProfileView(): React.JSX.Element {
  const { client } = useEngine(), selectedProject = useUIStore((s) => s.selectedProject), doneAt = useJobProgressStore((s) => (s.status === 'done' ? s.lastUpdated : 0));
  const [liveProfiles, setLiveProfiles] = useState<ColumnProfileData[]>([]), [profileInProgressMsg, setProfileInProgressMsg] = useState<string | null>(null);
  const [isProfiling, setIsProfiling] = useState(false), [search, setSearch] = useState(''), [samplePageIndex, setSamplePageIndex] = useState(0);
  const [sortField, setSortField] = useState<SortField>('columnName'), [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc'), [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const [sourcesState, setSourcesState] = useState<{ project: string | null; names: string[]; loaded: boolean }>(() => ({ project: selectedProject, names: [], loaded: false }));
  const [selectedSource, setSelectedSource] = useState('');
  const projectMatched = sourcesState.project === selectedProject;
  const availableSources = projectMatched ? sourcesState.names : [];
  const sourcesLoaded = projectMatched && sourcesState.loaded;
  const activeSource = selectedSource && availableSources.includes(selectedSource) ? selectedSource : (availableSources[0] ?? '');

  const prevProjectRef = useRef(selectedProject), projEpochRef = useRef(0), activeSourceRef = useRef(activeSource);
  activeSourceRef.current = activeSource;
  useEffect(() => {
    if (prevProjectRef.current === selectedProject) return;
    prevProjectRef.current = selectedProject; projEpochRef.current += 1;
    setSourcesState({ project: selectedProject, names: [], loaded: false });
    setSelectedSource(''); setLiveProfiles([]); setProfileInProgressMsg(null); setSamplePageIndex(0);
  }, [selectedProject]);

  useEffect(() => {
    if (!client) return;
    let a = true;
    void client.get<{ sources?: Array<{ name: string }> }>('/api/v1/projects/config').then((cfg) => {
      const names = (cfg?.sources ?? []).map((s) => s.name).filter(Boolean);
      if (a) setSourcesState({ project: selectedProject, names, loaded: true });
    }).catch(() => { if (a) setSourcesState((p) => ({ project: selectedProject, names: p.project === selectedProject ? p.names : [], loaded: true })); });
    return () => { a = false; };
  }, [client, doneAt, selectedProject]);

  useEffect(() => {
    if (!client || !activeSource) return;
    let a = true;
    void (async () => {
      try {
        const res = await client.get<ProfileResponseSchema>('/api/v1/profile', { source_name: activeSource });
        if (!a || !res) return;
        const resolved = asStr(res.source, activeSource);
        const mapped = Array.isArray(res.columns) ? res.columns.map((c, i) => mapRawColumn(c as unknown as Record<string, unknown>, i, resolved)) : [];
        setProfileInProgressMsg(null);
        setLiveProfiles(mapped);
        if (mapped.length > 0) useUIStore.getState().updateProjectMetadata({ isProfiled: true });
      } catch (err: unknown) {
        if (!a) return;
        if (err instanceof ApiError && err.status === 404 && err.problem?.code === 'PROFILE_IN_PROGRESS') {
          setLiveProfiles([]);
          setProfileInProgressMsg(err.problem.detail || `Profiling for '${activeSource}' is currently in progress.`);
        } else if ((err instanceof ApiError && err.status === 404) || (err instanceof Error && /404|not found|not profiled/i.test(err.message))) {
          setProfileInProgressMsg(null);
          setLiveProfiles([]);
        } else {
          setProfileInProgressMsg(null);
          showToast.error(`Failed to load profile summary: ${err instanceof Error ? err.message : String(err)}`);
        }
      }
    })();
    return () => { a = false; };
  }, [client, activeSource, doneAt, selectedProject]);

  const handleSemanticChange = async (col: string, next: string) => {
    if (!activeSource) return;
    const reqSource = activeSource, ep = projEpochRef.current, reqProj = useUIStore.getState().selectedProject;
    const sameProj = () => ep === projEpochRef.current && useUIStore.getState().selectedProject === reqProj;
    const sameSource = () => sameProj() && activeSourceRef.current === reqSource;
    const prevType = liveProfiles.find((p) => p.columnName === col)?.semanticType;
    setLiveProfiles((prev) => prev.map((p) => (p.columnName === col ? { ...p, semanticType: next } : p)));
    if (!client) return;
    try {
      await client.put('/api/v1/profile/semantic-types', { source_name: reqSource, semantic_types: { [col]: next } });
      if (!sameProj()) return;
      markDownstreamStale('ingest', `Semantic type updated for ${col}`);
      showToast.success(`Updated semantic type for "${col}" to ${next}.`);
    } catch (err: unknown) {
      if (sameSource()) setLiveProfiles((prev) => prev.map((p) => (p.columnName === col ? { ...p, semanticType: prevType } : p)));
      if (sameProj()) showToast.error(`Failed to update semantic type: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const displayed = useMemo(() => (projectMatched ? liveProfiles : []), [projectMatched, liveProfiles]);
  const sorted = useMemo(() => {
    const q = search.toLowerCase(), dir = sortDir === 'asc' ? 1 : -1;
    return displayed.filter((p) => p.columnName.toLowerCase().includes(q) || Boolean(p.semanticType?.toLowerCase().includes(q))).sort((a, b) => {
      if (sortField === 'columnName') return a.columnName.localeCompare(b.columnName) * dir;
      if (sortField === 'inferredType') return a.inferredType.localeCompare(b.inferredType) * dir;
      if (sortField === 'semanticType') return (a.semanticType ?? 'unknown').localeCompare(b.semanticType ?? 'unknown') * dir;
      return (sortField === 'completeness' ? (100 - a.nullPercentage) - (100 - b.nullPercentage) : a.distinctRatio - b.distinctRatio) * dir;
    });
  }, [displayed, search, sortField, sortDir]);

  const displayedColumns = useMemo(() => displayed.map((p) => p.columnName), [displayed]);
  const avgComp = displayed.reduce((acc, p) => acc + (100 - (Number.isFinite(p.nullPercentage) ? p.nullPercentage : 0)), 0) / (displayed.length || 1);
  const sourceTabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const handleSourceTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    const len = availableSources.length;
    if (len === 0) return;
    const nextIdx = e.key === 'ArrowRight' ? (idx + 1) % len : e.key === 'ArrowLeft' ? (idx - 1 + len) % len : e.key === 'Home' ? 0 : e.key === 'End' ? len - 1 : -1;
    const nextSrc = nextIdx >= 0 ? availableSources[nextIdx] : undefined;
    if (!nextSrc) return;
    e.preventDefault();
    setSelectedSource(nextSrc);
    setSamplePageIndex(0);
    sourceTabRefs.current[nextIdx]?.focus();
  };

  return (
    <Stack gap="sm">
      <Card withBorder padding="sm" radius="md">
        <Group justify="space-between">
          <Group gap="sm"><Activity className="w-5 h-5 text-primary" aria-hidden="true" /><div><Title order={2} fz={18} lh="28px" fw={600}>Column Quality Profile</Title><Text size="xs" c="dimmed">Completeness, format patterns, and value distributions across source columns</Text></div></Group>
          <Group gap="md" className="text-right"><div><Text size="xs" c="dimmed" fw={600}>Columns profiled</Text><Text size="sm" fw={700} className="font-mono tabular-nums">{displayed.length}</Text></div><div><Text size="xs" c="dimmed" fw={600}>Avg completeness</Text><Text size="sm" fw={700} c="teal" className="font-mono tabular-nums">{avgComp.toFixed(1)}%</Text></div></Group>
        </Group>
      </Card>
      {availableSources.length > 1 && <div className="flex flex-wrap items-center gap-2 p-2 rounded-lg bg-card border border-border"><span className="text-xs font-semibold text-muted-foreground px-1">Source:</span><div role="tablist" aria-label="Source dataset selector" className="flex flex-wrap items-center gap-1.5">{availableSources.map((src, idx) => <button key={src} ref={(el) => { sourceTabRefs.current[idx] = el; }} type="button" role="tab" aria-selected={activeSource === src} aria-controls="source-profile-tabpanel" id={`source-tab-${src}`} tabIndex={activeSource === src ? 0 : -1} onClick={() => { setSelectedSource(src); setSamplePageIndex(0); }} onKeyDown={(e) => handleSourceTabKeyDown(e, idx)} className={`px-3 py-1 min-h-[28px] min-w-[28px] rounded text-xs font-mono focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${activeSource === src ? 'bg-primary-tint border border-primary text-primary font-semibold' : 'bg-card border border-border text-muted-foreground'}`}>{src}</button>)}</div></div>}
      <div id={availableSources.length > 1 ? 'source-profile-tabpanel' : undefined} role={availableSources.length > 1 ? 'tabpanel' : undefined} aria-labelledby={availableSources.length > 1 ? `source-tab-${activeSource}` : undefined} className="space-y-3">
        <TextInput value={search} onChange={(e) => setSearch(e.currentTarget.value)} placeholder="Search column names or types..." aria-label="Search columns" leftSection={<Search className="w-4 h-4" />} size="xs" className="max-w-sm" />
        {displayed.length > 0 && <CompletenessChartCard activeSource={activeSource} availableSources={availableSources} />}
        {displayed.length > 0 ? (
          <Card withBorder padding={0} radius="md" className="overflow-x-auto"><Table highlightOnHover verticalSpacing="xs">
            <Table.Thead><Table.Tr><Table.Th className="w-8"><span className="sr-only">Expand row</span></Table.Th>{HEADERS.map((h) => (
              <Table.Th key={h.field} aria-sort={sortField !== h.field ? 'none' : sortDir === 'asc' ? 'ascending' : 'descending'} className={h.right ? 'text-right' : ''}>
                <button type="button" onClick={() => { if (sortField === h.field) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc')); else { setSortField(h.field); setSortDir(h.field === 'completeness' || h.field === 'distinctRatio' ? 'desc' : 'asc'); } }} className="inline-flex items-center gap-1 min-h-[28px] min-w-[28px] px-1 rounded text-xs font-semibold focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"><span>{h.label}</span>{sortField !== h.field ? <ArrowUpDown className="w-3 h-3" /> : sortDir === 'asc' ? <ArrowUp className="w-3 h-3 text-primary" /> : <ArrowDown className="w-3 h-3 text-primary" />}</button>
              </Table.Th>
            ))}<Table.Th className="text-xs font-semibold">Top Value</Table.Th></Table.Tr></Table.Thead>
            <Table.Tbody>{sorted.length > 0 ? sorted.map((p) => {
              const key = `${p.sourceDataset}_${p.columnName}`, isExp = expanded.has(key), comp = Math.max(0, 100 - p.nullPercentage), top = p.topValues[0], sem = p.semanticType || 'unknown';
              const opts = SEMANTIC_TYPES.includes(sem as (typeof SEMANTIC_TYPES)[number]) ? [...SEMANTIC_TYPES] : [sem, ...SEMANTIC_TYPES];
              return (
                <React.Fragment key={key}>
                  <Table.Tr>
                    <Table.Td><ActionIcon variant="subtle" size="sm" aria-expanded={isExp} aria-label={`Toggle details for ${p.columnName}`} onClick={() => setExpanded((prev) => { const n = new Set(prev); if (n.has(key)) n.delete(key); else n.add(key); return n; })}>{isExp ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}</ActionIcon></Table.Td>
                    <Table.Td className="font-mono text-xs font-semibold">{p.columnName}</Table.Td><Table.Td><Badge variant="outline" size="xs">{p.inferredType}</Badge></Table.Td>
                    <Table.Td><NativeSelect size="xs" aria-label={`Semantic type for ${p.columnName}`} value={sem} data={opts} onChange={(e) => void handleSemanticChange(p.columnName, e.currentTarget.value)} /></Table.Td>
                    <Table.Td><Group gap="xs" wrap="nowrap"><Progress aria-label={`Completeness for ${p.columnName}: ${comp.toFixed(1)}%`} value={comp} size="sm" color={comp > 90 ? 'teal' : comp > 70 ? 'orange' : 'red'} className="flex-1 min-w-[70px]" /><span className="font-mono text-xs tabular-nums">{comp.toFixed(1)}%</span></Group></Table.Td>
                    <Table.Td className="text-right font-mono text-xs tabular-nums">{p.distinctCount.toLocaleString()} ({(p.distinctRatio * 100).toFixed(1)}%)</Table.Td>
                    <Table.Td className="font-mono text-xs truncate max-w-[180px]">{top ? `${top.value || '<empty>'} (${(p.totalCount > 0 ? (top.count / p.totalCount) * 100 : 0).toFixed(1)}%)` : '—'}</Table.Td>
                  </Table.Tr>
                  {isExp && <Table.Tr><Table.Td colSpan={7} className="bg-muted/30 text-xs font-mono"><Stack gap="xs"><Group gap="md" wrap="wrap"><span>Total: <strong>{p.totalCount.toLocaleString()}</strong></span><span>Nulls: <strong>{p.nullCount.toLocaleString()}</strong></span>{p.avgLength !== undefined && <span>Avg Len: <strong>{p.avgLength.toFixed(1)}</strong></span>}{(p.minValue !== undefined || p.maxValue !== undefined) && <span>Bounds: <strong>[{p.minValue ?? '—'}..{p.maxValue ?? '—'}]</strong></span>}{((p.patterns?.length ?? 0) > 0 || p.formatMaskPattern) && <span>Patterns: <strong>{p.patterns?.length ? p.patterns.join(', ') : p.formatMaskPattern}</strong></span>}{(p.placeholderCount ?? 0) > 0 && <span className="inline-flex items-center gap-1 text-stale"><AlertTriangle className="w-3.5 h-3.5" />Junk: {p.placeholderCount}</span>}{(p.mixedScriptCount ?? 0) > 0 && <span className="inline-flex items-center gap-1 text-stale"><AlertTriangle className="w-3.5 h-3.5" />Confusables: {p.mixedScriptCount}</span>}</Group><LazyColumnProfileChart sourceName={activeSource} columnName={p.columnName} /></Stack></Table.Td></Table.Tr>}
                </React.Fragment>
              );
            }) : <Table.Tr><Table.Td colSpan={7} className="text-center text-xs text-muted-foreground py-6">No columns match filter</Table.Td></Table.Tr>}</Table.Tbody>
          </Table></Card>
        ) : sourcesLoaded && profileInProgressMsg ? (
          <Card withBorder padding="xl" role="status" data-testid="profile-in-progress-state" className="text-center"><Activity className="w-5 h-5 mx-auto text-primary mb-2" /><Text size="sm" fw={600} mb={4}>Profiling in Progress</Text><Text size="xs" c="dimmed">{profileInProgressMsg}</Text></Card>
        ) : sourcesLoaded ? (
          <Card withBorder padding="xl" className="text-center"><Text size="xs" c="dimmed" mb="sm">No column profiles available. Ingest source tables to view column quality metrics.</Text><Button size="xs" data-testid="run-profile-btn" loading={isProfiling} disabled={!client || !activeSource || availableSources.length === 0} onClick={() => { if (!client || !activeSource) return; setIsProfiling(true); void client.post<{ job_id?: string }>('/api/v1/profile', { source_name: activeSource }).then((res) => { showToast.info('Column profiling started.'); if (res?.job_id) { useJobProgressStore.getState().updateProgress({ jobId: res.job_id, progress: 0, status: 'queued' }); } }).catch((err: unknown) => showToast.error(err instanceof Error ? err.message : String(err))).finally(() => setIsProfiling(false)); }}>Run Profile</Button></Card>
        ) : null}
        <SampleRecordsCard activeSource={activeSource} projectMatched={projectMatched} displayedColumns={displayedColumns} samplePageIndex={samplePageIndex} onPageChange={setSamplePageIndex} doneAt={doneAt} />
      </div>
    </Stack>
  );
}

export function IngestView(): React.JSX.Element {
  const ingestSubStep = useUIStore((s) => s.activeSubStep.ingest), setActiveSubStep = useUIStore((s) => s.setActiveSubStep);
  const showMapping = useUIStore((s) => s.projectMetadata?.linkMode) !== 'dedupe_only', selectedProject = useUIStore((s) => s.selectedProject);
  const rawTab = ingestSubStep || 'sources', currentTab = rawTab === 'diff' ? 'macros' : rawTab === 'mapping' && !showMapping ? 'sources' : rawTab;
  return (
    <div className="space-y-4">
      <div className="pb-2 border-b border-border">
        <Group gap="xs"><Database className="w-5 h-5 text-primary shrink-0" aria-hidden="true" /><Title order={1} fz={24} lh="32px" fw={600} className="text-foreground">Data Ingestion &amp; Normalization</Title></Group>
        <Text size="xs" c="dimmed" mt={2}>Configure data sources, column profiling, cross-table column mapping, and cleaning pipelines</Text>
      </div>
      <Tabs value={currentTab} onChange={(val) => val && setActiveSubStep('ingest', val)} keepMounted={false}>
        <Tabs.List>
          <Tabs.Tab value="sources" leftSection={<Database className="w-3.5 h-3.5" />}>Sources</Tabs.Tab>
          {showMapping && <Tabs.Tab value="mapping" leftSection={<Link2 className="w-3.5 h-3.5" />}>Mapping</Tabs.Tab>}
          <Tabs.Tab value="profile" leftSection={<Activity className="w-3.5 h-3.5" />}>Profile</Tabs.Tab>
          <Tabs.Tab value="macros" leftSection={<Wand2 className="w-3.5 h-3.5" />}>Macro Chain</Tabs.Tab>
          <Tabs.Tab value="libraries" leftSection={<BookOpen className="w-3.5 h-3.5" />}>Libraries</Tabs.Tab>
        </Tabs.List>
        <Tabs.Panel value="sources" pt="sm"><FilePickerIngest /></Tabs.Panel>
        <Tabs.Panel value="mapping" pt="sm"><ColumnMappingEditor /></Tabs.Panel>
        <Tabs.Panel value="profile" pt="sm"><ProfileView key={selectedProject ?? 'none'} /></Tabs.Panel>
        <Tabs.Panel value="macros" pt="sm"><MacroStepChain /></Tabs.Panel>
        <Tabs.Panel value="libraries" pt="sm"><LibrariesEditor /></Tabs.Panel>
      </Tabs>
    </div>
  );
}
