import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Alert, Button, Stack, Text } from '@mantine/core';
import { AlertTriangle, FolderOpen, UploadCloud } from 'lucide-react';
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
import { markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { persistLinkModeChange, useUIStore } from '@/state/useUIStore';
import { normalizePath } from '../ProjectsView';
import { PreIngestPreviewModal, type ConfirmedIngestItem, type StagedIngestItem } from './PreIngestPreviewModal';
import { ConfiguredSourcesCard, SourceDesignationsCard } from './SourceDesignationsCard';
import {
  ALLOWED_EXTS,
  buildStagedIngestItems,
  formatRejectedFilesMessage,
  hydrateSourceItems,
  isTermJob,
  type SourceFileItem,
} from './ingestSourceHelpers';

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
  const pendingByPathRef = useRef(
    new Map<string, { item: SourceFileItem; jobId?: string | undefined; optimistic: boolean }>(),
  );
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
    const isProjStale = captureGuard();
    const seq = ++loadSeqRef.current;
    try {
      const srcs = unwrap(await getProjectConfigApiV1ProjectsConfigGet({ client }))?.sources ?? [];
      if (isProjStale() || seq !== loadSeqRef.current) return;
      const hydrated = hydrateSourceItems(srcs);
      const jobs = useJobStore.getState().jobs;
      const merged = [...hydrated];
      for (const [normP, pend] of pendingByPathRef.current) {
        if (!pend.optimistic) continue;
        const inConfig = hydrated.some((h) => normalizePath(h.path) === normP || h.name === pend.item.name);
        const jobDone = Boolean(pend.jobId && isTermJob(jobs[pend.jobId]?.status));
        if (inConfig || jobDone) pendingByPathRef.current.delete(normP);
        else if (!merged.some((s) => normalizePath(s.path) === normP || s.name === pend.item.name)) {
          merged.push(pend.item);
        }
      }
      sourcesRef.current = merged;
      setSources(merged);
      const active =
        (selectedSourceRef.current && merged.find((s) => s.name === selectedSourceRef.current)) || merged[0];
      if (!dirtyRef.current.uid) setUniqueIdCol(active?.uniqueIdCol || 'id');
      if (!dirtyRef.current.truth) setTruthCol(active?.truthCol || '');
      useUIStore.getState().updateProjectMetadata({
        hasSources: merged.length > 0,
        totalRows: merged.reduce((acc, s) => acc + (s.rowCount ?? 0), 0),
      });
    } catch {
      /* ignore */
    }
  }, [client, captureGuard]);

  useEffect(() => {
    void loadSources();
  }, [loadSources, selectedProject]);
  useEffect(() => {
    const prev = prevTermAtRef.current;
    prevTermAtRef.current = termAt;
    if (termAt > 0 && termAt !== prev) void loadSources();
  }, [termAt, loadSources]);
  useEffect(
    () =>
      useJobStore.subscribe((s, prev) => {
        if (s.jobs === prev.jobs) return;
        for (const p of pendingByPathRef.current.values()) {
          if (p.optimistic && p.jobId && isTermJob(s.jobs[p.jobId]?.status)) {
            void loadSources();
            break;
          }
        }
      }),
    [loadSources],
  );

  const handleSelectSource = (srcName: string | null) => {
    setSelectedSource(srcName);
    selectedSourceRef.current = srcName;
    const active = srcName ? sources.find((s) => s.name === srcName) : sources[0];
    setUniqueIdCol(active?.uniqueIdCol || 'id');
    setTruthCol(active?.truthCol || '');
    uidEditSeqRef.current += 1;
    truthEditSeqRef.current += 1;
    dirtyRef.current = { uid: false, truth: false };
  };

  const handleSaveDesignations = useCallback(async () => {
    if (!client || savingDesigRef.current) return;
    const isStale = captureGuard();
    const sendUid = dirtyRef.current.uid;
    const sendTruth = dirtyRef.current.truth;
    if (!sendUid && !sendTruth) return;
    const startUidSeq = uidEditSeqRef.current;
    const startTruthSeq = truthEditSeqRef.current;
    const reqSource = selectedSource;
    const nextUid = uniqueIdCol.trim() || 'id';
    const nextTruth = truthCol.trim() || null;
    savingDesigRef.current = true;
    try {
      const srcs = (unwrap(await getProjectConfigApiV1ProjectsConfigGet({ client }))?.sources ?? []).filter(
        (s): s is typeof s & { name: string } => typeof s?.name === 'string' && s.name.length > 0,
      );
      if (isStale() || srcs.length === 0) return;
      const targets = reqSource ? srcs.filter((s) => s.name === reqSource) : srcs;
      if (targets.length === 0) return;
      for (const s of targets) {
        if (sendUid) {
          await updateSourceUniqueIdApiV1SourcesUniqueIdPut(
            { source_name: s.name, unique_id_col: nextUid },
            { client },
          );
          if (isStale()) return;
        }
        if (sendTruth) {
          await updateSourceTruthColumnApiV1SourcesTruthColumnPut(
            { source_name: s.name, truth_col: nextTruth },
            { client },
          );
          if (isStale()) return;
        }
      }
      for (const queryKey of [
        queryKeys.projects.config(),
        queryKeys.dashboard.all,
        queryKeys.charts.all,
        queryKeys.tables.all,
      ]) {
        void queryClient.invalidateQueries({ queryKey });
      }
      showToast.success(
        targets.length === 1
          ? `Updated column designations for '${targets[0]?.name ?? ''}'.`
          : `Updated column designations for ${String(targets.length)} sources.`,
      );
      if (sendUid) {
        markDownstreamStale('ingest', 'Column designations modified');
      } else if (useUIStore.getState().isStageUnlocked('review')) {
        useUIStore.getState().setStageStatus('review', 'stale', 'Ground-truth column updated');
      }
      if (sendUid && uidEditSeqRef.current === startUidSeq && selectedSourceRef.current === reqSource) {
        dirtyRef.current.uid = false;
      }
      if (sendTruth && truthEditSeqRef.current === startTruthSeq && selectedSourceRef.current === reqSource) {
        dirtyRef.current.truth = false;
      }
      await loadSources();
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to update designations', err);
    } finally {
      if (!isStale()) savingDesigRef.current = false;
    }
  }, [client, queryClient, selectedSource, uniqueIdCol, truthCol, loadSources, captureGuard]);

  useEffect(() => {
    const fn = (e: Event) => {
      if (useUIStore.getState().activeModal !== null) return;
      e.preventDefault();
      void handleSaveDesignations();
    };
    window.addEventListener('fuse:save-active', fn);
    return () => window.removeEventListener('fuse:save-active', fn);
  }, [handleSaveDesignations]);

  const confirmIngest = useCallback(
    (confirmed: ConfirmedIngestItem[]) => {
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
        const added: SourceFileItem[] = [];
        const queuedJobIds: string[] = [];
        try {
          for (const entry of confirmed) {
            const item: SourceFileItem = {
              ...entry.item,
              uniqueIdCol: entry.uniqueIdCol,
              truthCol: entry.truthCol ?? '',
            };
            const normP = normalizePath(item.path);
            try {
              const res = unwrap(
                await ingestSourceApiV1SourcesPost(
                  {
                    name: item.name,
                    file_path: item.path,
                    unique_id_col: entry.uniqueIdCol,
                    truth_col: entry.truthCol,
                  },
                  { client },
                ),
              );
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
              const idx = next.findIndex(
                (s) => normalizePath(s.path) === normalizePath(item.path) || s.name === item.name,
              );
              const prevItem = idx >= 0 ? next[idx] : undefined;
              if (prevItem) next[idx] = { ...prevItem, ...item, id: prevItem.id };
              else next.push(item);
            }
            sourcesRef.current = next;
            setSources(next);
            useUIStore.getState().updateProjectMetadata({
              hasSources: next.length > 0,
              totalRows: next.reduce((acc, s) => acc + (s.rowCount ?? 0), 0),
            });
            if (queuedJobIds.length === 0) {
              await loadSources();
              if (isStale()) return;
            }
            showToast.success(`Added ${String(added.length)} source file(s) for ingestion.`);
          }
        } finally {
          if (!isStale()) {
            for (const entry of confirmed) {
              const k = normalizePath(entry.item.path);
              if (!pendingByPathRef.current.get(k)?.optimistic) pendingByPathRef.current.delete(k);
            }
          }
        }
      })();
    },
    [client, loadSources, captureGuard],
  );

  const acceptPaths = useCallback(
    (rawPaths: string[]) => {
      setFormatError(null);
      const valid = rawPaths.filter((p) => ALLOWED_EXTS.some((ext) => p.toLowerCase().endsWith(ext)));
      const rejected = rawPaths.filter((p) => !valid.includes(p));
      if (rejected.length > 0) {
        const msg = formatRejectedFilesMessage(rejected);
        setFormatError(msg);
        showToast.error(msg);
      }
      if (!client || valid.length === 0) return;
      const newItems = buildStagedIngestItems(valid, sourcesRef.current, pendingByPathRef.current.values());
      if (newItems.length > 0) setStagedItems(newItems);
    },
    [client],
  );

  useEffect(() => {
    if (!isTauri()) return;
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void getCurrentWebview()
      .onDragDropEvent((ev) => {
        if (ev.payload.type === 'enter' || ev.payload.type === 'over') setIsDragging(true);
        else if (ev.payload.type === 'leave') setIsDragging(false);
        else if (ev.payload.type === 'drop') {
          setIsDragging(false);
          acceptPaths(ev.payload.paths);
        }
      })
      .then((fn) => {
        if (disposed) fn();
        else unlisten = fn;
      });
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, [acceptPaths]);

  const handlePickNative = async () => {
    if (pickingNativeRef.current) return;
    const isStale = captureGuard();
    pickingNativeRef.current = true;
    try {
      const sel = await open({
        multiple: true,
        filters: [{ name: 'Supported Data', extensions: ['csv', 'tsv', 'tab', 'parquet', 'pq', 'xlsx'] }],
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
      <SourceDesignationsCard
        sources={sources}
        selectedSource={selectedSource}
        linkMode={linkMode}
        uniqueIdCol={uniqueIdCol}
        truthCol={truthCol}
        onSelectSource={handleSelectSource}
        onLinkModeChange={(nextMode) => void persistLinkModeChange(client, nextMode)}
        onUniqueIdChange={(val) => {
          dirtyRef.current.uid = true;
          uidEditSeqRef.current += 1;
          setUniqueIdCol(val);
        }}
        onTruthColChange={(val) => {
          dirtyRef.current.truth = true;
          truthEditSeqRef.current += 1;
          setTruthCol(val);
        }}
        onSaveDesignations={() => void handleSaveDesignations()}
      />
      {formatError && (
        <Alert
          color="red"
          role="alert"
          data-testid="file-format-error"
          icon={<AlertTriangle className="w-4 h-4" />}
          withCloseButton
          onClose={() => setFormatError(null)}
        >
          {formatError}
        </Alert>
      )}
      <button
        type="button"
        aria-label={
          'Upload data files dropzone — Drag & Drop Data Files or Browse Locally. ' +
          'Supports CSV/TSV, Parquet, and Excel (.xlsx). Native filesystem paths stream directly into DuckDB. Select Files'
        }
        onClick={() => void handlePickNative()}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            void handlePickNative();
          }
        }}
        className={
          'block w-full p-8 border-2 border-dashed rounded-xl text-center cursor-pointer ' +
          'focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ' +
          (isDragging ? 'border-primary bg-primary-tint' : 'border-border bg-muted/40 hover:border-input')
        }
      >
        <UploadCloud className="w-9 h-9 mx-auto text-primary/80 mb-2" aria-hidden="true" />
        <Text component="span" display="block" size="sm" fw={600}>
          Drag &amp; Drop Data Files or Browse Locally
        </Text>{' '}
        <Text component="span" display="block" size="xs" c="dimmed" mt={4} mb="sm">
          Supports CSV/TSV, Parquet, and Excel (.xlsx). Native filesystem paths stream directly into DuckDB.
        </Text>{' '}
        <Button
          size="xs"
          variant="default"
          component="span"
          tabIndex={-1}
          aria-hidden="true"
          leftSection={<FolderOpen className="w-4 h-4" />}
          className="pointer-events-none"
        >
          Select Files
        </Button>
      </button>
      <ConfiguredSourcesCard sources={sources} />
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
