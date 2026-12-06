import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Alert, Badge, Button, Card, Group, NativeSelect, Stack, Text, TextInput } from '@mantine/core';
import { AlertTriangle, FileText, FolderOpen, Save, UploadCloud } from 'lucide-react';
import { open } from '@tauri-apps/plugin-dialog';
import { isTauri } from '@tauri-apps/api/core';
import { getCurrentWebview } from '@tauri-apps/api/webview';
import { unwrap } from '@/api/client';
import {
  getProjectConfigApiV1ProjectsConfigGet,
  ingestSourceApiV1SourcesPost,
  updateSourceTruthColumnApiV1SourcesTruthColumnPut,
  updateSourceUniqueIdApiV1SourcesUniqueIdPut,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { persistLinkModeChange, useUIStore, type LinkMode } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { markDownstreamStale } from '@/lib/columnUtils';
import { asStr } from '@/lib/format';
import { showToast } from '@/lib/toast';
import { normalizePath } from '../ProjectsView';
import { PreIngestPreviewModal, type ConfirmedIngestItem, type StagedIngestItem } from './PreIngestPreviewModal';

interface SourceFileItem {
  id: string;
  name: string;
  path: string;
  format: 'csv' | 'tsv' | 'parquet' | 'xlsx';
  sizeBytes: number;
  rowCount?: number | undefined;
  uniqueIdCol?: string | undefined;
  truthCol?: string | undefined;
}

const ALLOWED_EXTS = ['.csv', '.tsv', '.tab', '.parquet', '.pq', '.xlsx'];
const inferFormat = (p: string): SourceFileItem['format'] => {
  const ext = p.split('.').pop()?.toLowerCase();
  return ext === 'parquet' ||
    ext === 'pq'
    ? 'parquet'
    : ext === 'xlsx'
      ? 'xlsx'
      : ext === 'tsv' ||
        ext === 'tab'
        ? 'tsv'
        : 'csv';
};
const isTermJob = (st?: string): boolean => st === 'completed' ||
  st === 'done' ||
  st === 'failed' ||
  st === 'cancelled' ||
  st === 'interrupted';

export function FilePickerIngest(): React.JSX.Element {
  const { client } = useEngine();
  const queryClient = useQueryClient();
  const linkMode = useUIStore((s) => s.projectMetadata?.linkMode ?? 'dedupe_only');
  const termAt = useJobProgressStore((s) => (isTermJob(s.status) ? s.lastUpdated : 0));
  const [sources, setSources] = useState<SourceFileItem[]>([]);
  const [selectedSource, setSelectedSource] = useState<string | null>(null);
  const [uniqueIdCol, setUniqueIdCol] = useState('id');
  const [truthCol, setTruthCol] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const [formatError, setFormatError] = useState<string | null>(null);
  const [stagedItems, setStagedItems] = useState<StagedIngestItem[]>([]);
  const selectedSourceRef = useRef<string | null>(null);
  const sourcesRef = useRef<SourceFileItem[]>([]);
  const dirtyRef = useRef({ uid: false, truth: false });
  const uidEditSeqRef = useRef(0);
  const truthEditSeqRef = useRef(0);
  const savingDesigRef = useRef(false);
  const pickingNativeRef = useRef(false);
  const loadSeqRef = useRef(0);
  const prevTermAtRef = useRef(termAt);
  const pendingByPathRef = useRef(new Map<string, {
    item: SourceFileItem;
    jobId?: string |
    undefined;
    optimistic: boolean
  }>());
  selectedSourceRef.current = selectedSource;
  sourcesRef.current = sources;

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    loadSeqRef.current += 1;
    uidEditSeqRef.current += 1;
    truthEditSeqRef.current += 1;
    savingDesigRef.current = false;
    pickingNativeRef.current = false;
    pendingByPathRef.current.clear();
    sourcesRef.current = [];
    setSources([]);
    setSelectedSource(null);
    selectedSourceRef.current = null;
    setUniqueIdCol('id');
    setTruthCol('');
    setFormatError(null);
    setStagedItems([]);
    dirtyRef.current = { uid: false, truth: false };
  });

  const loadSources = useCallback(async () => {
    if (!client) return;
    const isProjStale = captureGuard(), seq = ++loadSeqRef.current;
    try {
      const srcs = (unwrap(await getProjectConfigApiV1ProjectsConfigGet({ client }))?.sources ??
        []) as unknown as Array<Record<string, unknown>>;
      if (isProjStale() || seq !== loadSeqRef.current) return;
      const hydrated: SourceFileItem[] = srcs.map((s, i) => {
        const name = asStr(
          s.name,
          `source_${String(i + 1)}`
        ),
          p = asStr(s.file_path) ||
            asStr(s.path) ||
            name,
          truth = asStr(s.truth_col);
        const format = (asStr(s.format) || inferFormat(p)) as SourceFileItem['format'];
        const rawRows = typeof s.row_count === 'number'
          ? s.row_count
          : typeof s.rowCount === 'number'
            ? s.rowCount
            : typeof s.total_rows === 'number'
              ? s.total_rows
              : typeof s.totalRows === 'number'
                ? s.totalRows
                : undefined;
        return {
          id: `src_${String(i)}_${name}`,
          name,
          path: p,
          format,
          sizeBytes: typeof s.file_size_bytes === 'number'
            ? s.file_size_bytes
            : typeof s.size_bytes === 'number'
              ? s.size_bytes
              : 0,
          ...(typeof rawRows === 'number'
            ? { rowCount: rawRows }
            : {}),
          uniqueIdCol: asStr(
            s.unique_id_col,
            'id'
          ),
          truthCol: truth !== '__none__'
            ? truth
            : ''
        };
      });
      const jobs = useJobStore.getState().jobs, merged = [...hydrated];
      for (const [normP, pend] of pendingByPathRef.current) {
        if (!pend.optimistic) continue;
        const inConfig = hydrated.some((h) => normalizePath(h.path) === normP || h.name === pend.item.name);
        const jobDone = Boolean(pend.jobId && isTermJob(jobs[pend.jobId]?.status));
        if (inConfig || jobDone) pendingByPathRef.current.delete(normP);
        else if (!merged.some((s) => normalizePath(s.path) === normP ||
          s.name === pend.item.name))
          merged.push(pend.item);
      }
      sourcesRef.current = merged;
      setSources(merged);
      const active = (selectedSourceRef.current &&
        merged.find((s) => s.name === selectedSourceRef.current)) ||
        merged[0];
      if (!dirtyRef.current.uid) setUniqueIdCol(active?.uniqueIdCol || 'id');
      if (!dirtyRef.current.truth) setTruthCol(active?.truthCol || '');
      useUIStore.getState().updateProjectMetadata({
        hasSources: merged.length > 0,
        totalRows: merged.reduce(
          (
            acc,
            s
          ) => acc + (s.rowCount ??
            0),
          0
        )
      });
    } catch { /* ignore */ }
  }, [client, captureGuard]);

  useEffect(() => {
    void loadSources();
  }, [loadSources, selectedProject]);
  useEffect(() => {
    const prev = prevTermAtRef.current;
    prevTermAtRef.current = termAt;
    if (termAt > 0 && termAt !== prev) void loadSources();
  }, [termAt, loadSources]);
  useEffect(() => useJobStore.subscribe((s, prev) => {
    if (s.jobs === prev.jobs) return;
    for (const p of pendingByPathRef.current.values())
      if (p.optimistic &&
        p.jobId &&
        isTermJob(s.jobs[p.jobId]?.status)) {
        void loadSources();
        break;
      }
  }), [loadSources]);

  const handleSelectSource = (srcName: string | null) => {
    setSelectedSource(srcName);
    selectedSourceRef.current = srcName;
    const active = srcName ? sources.find((s) => s.name === srcName) : sources[0];
    setUniqueIdCol(active?.uniqueIdCol || 'id'); setTruthCol(active?.truthCol || '');
    uidEditSeqRef.current += 1;
    truthEditSeqRef.current += 1;
    dirtyRef.current = { uid: false, truth: false };
  };

  const handleSaveDesignations = useCallback(async () => {
    if (!client || savingDesigRef.current) return;
    const isStale = captureGuard();
    const sendUid = dirtyRef.current.uid, sendTruth = dirtyRef.current.truth;
    if (!sendUid && !sendTruth) return;
    const startUidSeq = uidEditSeqRef.current, startTruthSeq = truthEditSeqRef.current;
    const reqSource = selectedSource;
    const nextUid = uniqueIdCol.trim() || 'id', nextTruth = truthCol.trim() || null;
    savingDesigRef.current = true;
    try {
      const srcs = (unwrap(await getProjectConfigApiV1ProjectsConfigGet({ client }))?.sources ??
        []).filter((s): s is typeof s &
        { name: string } => typeof s?.name === 'string' &&
          s.name.length > 0);
      if (isStale() || srcs.length === 0) return;
      const targets = reqSource ? srcs.filter((s) => s.name === reqSource) : srcs;
      if (targets.length === 0) return;
      for (const s of targets) {
        if (sendUid) {
          await updateSourceUniqueIdApiV1SourcesUniqueIdPut(
            {
              source_name: s.name,
              unique_id_col: nextUid
            },
            { client }
          );
          if (isStale())
            return;
        }
        if (sendTruth) {
          await updateSourceTruthColumnApiV1SourcesTruthColumnPut(
            {
              source_name: s.name,
              truth_col: nextTruth
            },
            { client }
          );
          if (isStale())
            return;
        }
      }
      for (const queryKey of [
        queryKeys.projects.config(),
        queryKeys.dashboard.all,
        queryKeys.charts.all,
        queryKeys.tables.all
      ]) {
        void queryClient.invalidateQueries({ queryKey });
      }
      showToast.success(targets.length === 1
        ? `Updated column designations for '${targets[0]?.name ??
        ''}'.`
        : `Updated column designations for ${String(targets.length)} sources.`);
      if (sendUid) {
        markDownstreamStale('ingest', 'Column designations modified');
      } else if (useUIStore.getState().isStageUnlocked('review')) {
        useUIStore.getState().setStageStatus('review', 'stale', 'Ground-truth column updated');
      }
      if (sendUid &&
        uidEditSeqRef.current === startUidSeq &&
        selectedSourceRef.current === reqSource)
        dirtyRef.current.uid = false;
      if (sendTruth &&
        truthEditSeqRef.current === startTruthSeq &&
        selectedSourceRef.current === reqSource)
        dirtyRef.current.truth = false;
      await loadSources();
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to update designations', err);
    } finally {
      if (!isStale()) savingDesigRef.current = false;
    }
  }, [client, queryClient, selectedSource, uniqueIdCol, truthCol, loadSources, captureGuard]);

  useEffect(
    () => {
      const fn = (e: Event) => {
        if (useUIStore.getState().activeModal !== null)
          return;
        e.preventDefault();
        void handleSaveDesignations();
      };
      window.addEventListener(
        'fuse:save-active',
        fn
      );
      return () => window.removeEventListener(
        'fuse:save-active',
        fn
      );
    },
    [handleSaveDesignations]
  );

  const confirmIngest = useCallback((confirmed: ConfirmedIngestItem[]) => {
    setStagedItems([]);
    if (!client || confirmed.length === 0) return;
    for (const entry of confirmed) {
      const k = normalizePath(entry.item.path);
      if (!pendingByPathRef.current.get(k)?.optimistic) {
        pendingByPathRef.current.set(k, {
          item: { ...entry.item, uniqueIdCol: entry.uniqueIdCol, truthCol: entry.truthCol ?? '' },
          optimistic: false,
        });
      }
    }
    const isStale = captureGuard();
    void (async () => {
      const added: SourceFileItem[] = [], queuedJobIds: string[] = [];
      try {
        for (const entry of confirmed) {
          const item: SourceFileItem = {
            ...entry.item,
            uniqueIdCol: entry.uniqueIdCol,
            truthCol: entry.truthCol ??
              ''
          };
          const normP = normalizePath(item.path);
          try {
            const res = unwrap(await ingestSourceApiV1SourcesPost({
              name: item.name,
              file_path: item.path,
              unique_id_col: entry.uniqueIdCol,
              truth_col: entry.truthCol,
            }, { client }));
            if (isStale()) return;
            if (res?.job_id && !isTermJob(useJobStore.getState().jobs[res.job_id]?.status)) {
              queuedJobIds.push(res.job_id);
              pendingByPathRef.current.set(normP, { item, jobId: res.job_id, optimistic: true });
              useJobProgressStore.getState().updateProgress({ jobId: res.job_id, progress: 0, status: 'queued' });
            } else pendingByPathRef.current.delete(normP);
            added.push(item);
          } catch (err: unknown) {
            if (!isStale()) pendingByPathRef.current.delete(normP);
            if (isStale()) return;
            showToast.problem(`Failed to ingest ${item.name}`, err);
          }
        }
        if (isStale()) return;
        if (added.length > 0) {
          loadSeqRef.current += 1;
          markDownstreamStale('ingest', 'Source files modified');
          const next = [...sourcesRef.current];
          for (const item of added) {
            const idx = next.findIndex((s) => normalizePath(s.path) === normalizePath(item.path) ||
              s.name === item.name),
              prevItem = idx >= 0
                ? next[idx]
                : undefined;
            if (prevItem) next[idx] = { ...prevItem, ...item, id: prevItem.id }; else next.push(item);
          }
          sourcesRef.current = next;
          setSources(next);
          useUIStore.getState().updateProjectMetadata({
            hasSources: next.length > 0,
            totalRows: next.reduce(
              (
                acc,
                s
              ) => acc + (s.rowCount ??
                0),
              0
            )
          });
          if (queuedJobIds.length === 0) { await loadSources(); if (isStale()) return; }
          showToast.success(`Added ${String(added.length)} source file(s) for ingestion.`);
        }
      } finally {
        if (!isStale())
          for (const entry of confirmed) {
            const k = normalizePath(entry.item.path);
            if (!pendingByPathRef.current.get(k)?.optimistic)
              pendingByPathRef.current.delete(k);
          }
      }
    })();
  }, [client, loadSources, captureGuard]);

  const acceptPaths = useCallback((rawPaths: string[]) => {
    setFormatError(null);
    const valid = rawPaths.filter((p) => ALLOWED_EXTS.some((ext) => p.toLowerCase().endsWith(ext))),
      rejected = rawPaths.filter((p) => !valid.includes(p));
    if (rejected.length > 0) {
      const xls = rejected.filter((p) => p.toLowerCase().endsWith('.xls')).map((p) => p.split(/[\\/]/).pop() ?? p);
      const other = rejected.filter((p) => !p.toLowerCase().endsWith('.xls')).map((p) => p.split(/[\\/]/).pop() ?? p);
      const msg = [
        xls.length > 0
          ? `Legacy Excel format (.xls) is not supported (${xls.join(', ')}). Please open the file in Excel and Save As .xlsx before importing.`
          : '',
        other.length > 0
          ? `Unsupported file format: ${other.join(', ')}. Supported formats: CSV/TSV (.csv, .tsv, .tab), Parquet (.parquet, .pq), and Excel (.xlsx).`
          : ''
      ].filter(Boolean).join(' ');
      setFormatError(msg);
      showToast.error(msg);
    }
    if (!client || valid.length === 0) return;
    const sanitizeSourceName = (
      raw: string,
      idx: number
    ) => raw.replace(
      /\.[^.]+$/,
      ''
    ).replace(
      /[^A-Za-z0-9_]/g,
      '_'
    ).replace(
      /^([0-9])/,
      'src_$1'
    ) ||
      `source_${String(idx + 1)}`;
    const usedNames = new Set([
      ...sourcesRef.current.map((s) => s.name.toLowerCase()),
      ...Array.from(
        pendingByPathRef.current.values(),
        (p) => p.item.name.toLowerCase()
      )
    ]),
      seenPaths = new Set<string>(),
      newItems: StagedIngestItem[] = [];
    for (const [i, p] of valid.entries()) {
      const normP = normalizePath(p);
      if (seenPaths.has(normP)) continue;
      seenPaths.add(normP);
      const existing = sourcesRef.current.find((s) => normalizePath(s.path) === normP),
        pendingName = pendingByPathRef.current.get(normP)?.item.name,
        stem = sanitizeSourceName(
          p.split(/[\\/]/).pop() ||
          `source_${String(i + 1)}`,
          i
        );
      let name = existing?.name ?? pendingName ?? stem, n = 2;
      if (!existing &&
        !pendingName &&
        usedNames.has(name.toLowerCase())) {
        while (usedNames.has(`${stem}_${String(n)}`.toLowerCase()))
          n += 1;
        name = `${stem}_${String(n)}`;
      }
      usedNames.add(name.toLowerCase());
      newItems.push({
        id: existing?.id ??
          `src_${String(Date.now())}_${String(i)}`,
        name,
        path: p,
        format: inferFormat(p),
        sizeBytes: existing?.sizeBytes ??
          0,
        ...(existing?.rowCount !== undefined
          ? { rowCount: existing.rowCount }
          : {})
      });
    }
    if (newItems.length > 0) setStagedItems(newItems);
  }, [client]);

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
    if (pickingNativeRef.current) return;
    const isStale = captureGuard();
    pickingNativeRef.current = true;
    try {
      const sel = await open({
        multiple: true,
        filters: [{
          name: 'Supported Data',
          extensions: [
            'csv',
            'tsv',
            'tab',
            'parquet',
            'pq',
            'xlsx'
          ]
        }]
      });
      if (isStale()) return;
      if (Array.isArray(sel)) acceptPaths(sel);
      else if (typeof sel === 'string') acceptPaths([sel]);
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to open file dialog', err);
    } finally {
      if (!isStale()) pickingNativeRef.current = false;
    }
  };

  return (
    <Stack gap="sm">
      {sources.length > 1 &&
        <Group gap="xs">
          <Text
            size="xs"
            fw={600}
            c="dimmed"
          >Target source:</Text>
          <Button
            size="compact-xs"
            variant={!selectedSource
              ? 'light'
              : 'default'}
            aria-pressed={!selectedSource}
            onClick={() => handleSelectSource(null)}
          >All Sources</Button>
          {sources.map((s) => <Button
            key={s.id}
            size="compact-xs"
            variant={selectedSource === s.name
              ? 'light'
              : 'default'}
            aria-pressed={selectedSource === s.name}
            onClick={() => handleSelectSource(s.name)}
          >
            {s.name}
          </Button>)}
        </Group>}
      <Card withBorder padding="sm" radius="md">
        <Group justify="space-between" align="flex-end" wrap="wrap" gap="sm">
          <Group gap="sm" wrap="wrap" align="flex-end">
            <NativeSelect
              size="xs"
              label="Link Mode"
              data-testid="ingest-link-mode-select"
              value={linkMode}
              data={[
                {
                  value: 'dedupe_only',
                  label: 'Dedupe Only'
                },
                {
                  value: 'link_only',
                  label: 'Link Only'
                },
                {
                  value: 'link_and_dedupe',
                  label: 'Link & Dedupe'
                }
              ]}
              onChange={(e) => void persistLinkModeChange(
                client,
                e.currentTarget.value as LinkMode
              )}
            />
            <TextInput
              size="xs"
              label="Unique ID Column"
              data-testid="unique-id-input"
              value={uniqueIdCol}
              onChange={(e) => {
                dirtyRef.current.uid = true;
                uidEditSeqRef.current += 1;
                setUniqueIdCol(e.currentTarget.value);
              }}
              placeholder="id"
              className="w-36 font-mono"
            />
            <TextInput
              size="xs"
              label="Ground-Truth Cluster Column (Optional)"
              data-testid="truth-column-input"
              value={truthCol}
              onChange={(e) => {
                dirtyRef.current.truth = true;
                truthEditSeqRef.current += 1;
                setTruthCol(e.currentTarget.value);
              }}
              placeholder="e.g. cluster or entity_id"
              className="w-56 font-mono"
            />
          </Group>
          <Button
            size="xs"
            variant="default"
            data-testid="save-column-designations-btn"
            leftSection={<Save className="w-3.5 h-3.5" />}
            onClick={() => void handleSaveDesignations()}
          >Save Designations</Button>
        </Group>
      </Card>
      {formatError &&
        <Alert
          color="red"
          role="alert"
          data-testid="file-format-error"
          icon={<AlertTriangle className="w-4 h-4" />}
          withCloseButton
          onClose={() => setFormatError(null)}
        >
          {formatError}
        </Alert>}
      <div
        role="button"
        tabIndex={0}
        aria-label="Upload data files dropzone — Drag & Drop Data Files or Browse Locally. Supports CSV/TSV, Parquet, and Excel (.xlsx). Native filesystem paths stream directly into DuckDB. Select Files"
        onClick={() => void handlePickNative()}
        onKeyDown={(e) => {
          if (e.key === 'Enter' ||
            e.key === ' ') {
            e.preventDefault();
            void handlePickNative();
          }
        }}
        className={`p-8 border-2 border-dashed rounded-xl text-center cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${isDragging
          ? 'border-primary bg-primary-tint'
          : 'border-border bg-muted/40 hover:border-input'}`}
      >
        <UploadCloud className="w-9 h-9 mx-auto text-primary/80 mb-2" /><Text
          size="sm"
          fw={600}
        >Drag &amp; Drop Data Files or Browse Locally</Text>{' '}
        <Text
          size="xs"
          c="dimmed"
          mt={4}
          mb="sm"
        >Supports CSV/TSV, Parquet, and Excel (.xlsx). Native filesystem paths stream directly into DuckDB.</Text>{' '}
        <Button
          size="xs"
          variant="default"
          component="span"
          tabIndex={-1}
          aria-hidden="true"
          leftSection={<FolderOpen className="w-4 h-4" />}
          className="pointer-events-none"
        >Select Files</Button>
      </div>
      {sources.length > 0 && (
        <Card withBorder padding="sm" radius="md">
          <Text size="xs" fw={600} mb="xs">Configured Data Sources ({sources.length})</Text>
          <div className="divide-y divide-border">{sources.map((s) => (
            <Group key={s.id} justify="space-between" py="xs" wrap="nowrap">
              <Group
                gap="xs"
                wrap="nowrap"
                className="min-w-0"
              >
                <FileText className="w-4 h-4 text-primary shrink-0" />
                <div className="min-w-0">
                  <Group gap={6}>
                    <Text
                      size="xs"
                      fw={500}
                    >
                      {s.name}
                    </Text>
                    <Badge
                      size="xs"
                      variant="outline"
                    >
                      {s.format.toUpperCase()}
                    </Badge>
                  </Group>
                  <Text
                    size="xs"
                    c="dimmed"
                    truncate
                    className="font-mono"
                  >
                    {s.path}
                  </Text>
                </div>
              </Group>
              <div className="text-right text-xs font-mono tabular-nums text-muted-foreground shrink-0">
                <div>{s.rowCount !== undefined
                  ? s.rowCount.toLocaleString()
                  : 'Unknown'} rows</div>
                <div>{(s.sizeBytes / 1024).toFixed(0)} KB</div>
              </div>
            </Group>
          ))}</div>
        </Card>
      )}
      {stagedItems.length > 0 && (
        <PreIngestPreviewModal
          opened
          items={stagedItems}
          defaultUniqueIdCol={uniqueIdCol}
          defaultTruthCol={truthCol}
          onConfirm={confirmIngest}
          onCancel={() => setStagedItems([])}
        />
      )}
    </Stack>
  );
}
