import React, { useState, useEffect, useMemo, useRef } from 'react';
import { Alert, Stack } from '@mantine/core';
import { AlertTriangle } from 'lucide-react';
import { open as openDialog } from '@tauri-apps/plugin-dialog';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { unwrap, waitForJob } from '@/api/client';
import {
  getJobApiV1JobsJobIdGet,
  getProjectConfigApiV1ProjectsConfigGet,
  listBridgeItemsApiV1OutputsBridgesGet,
  listModelsApiV1TrainingModelsGet,
  resolveBridgeApiV1OutputsBridgesBridgeIdResolvePost,
  submitIncrementalMatchApiV1OutputsIncrementalPost,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { type IncrementalSessionSnapshot, useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useEngine } from '@/context/EngineContext';
import { showToast } from '@/lib/toast';
import { BridgeQueueList } from './BridgeQueueList';
import { DriftTombstonePanel } from './DriftTombstonePanel';
import { IncrementalRunCard } from './IncrementalRunCard';
import {
  BRIDGE_PAGE_SIZE,
  type BridgeItem,
  canonModelVer,
  extractStats,
  hydrateBridgeFocusPairs,
  hydratedJobStats,
  type IncrementalStats,
  type RawBridge,
  VALID_IDENT_RE,
  ZERO_STATS,
} from './incrementalUtils';

export function IncrementalMatchingView(): React.JSX.Element {
  const { client } = useEngine();
  const queryClient = useQueryClient();
  const initProj = useUIStore.getState().selectedProject;
  const storedSnap = useUIStore.getState().incrementalSession;
  const initSnap = storedSnap && storedSnap.projectId === initProj ? storedSnap : null;
  const [bridges, setBridges] = useState<BridgeItem[]>(() => initSnap?.bridges ?? []);
  const [bridgePage, setBridgePage] = useState(1);
  const [stats, setStats] = useState<IncrementalStats>(() => initSnap?.stats ?? ZERO_STATS);
  const [isRunning, setIsRunning] = useState(false);
  const [filePath, setFilePath] = useState(() => initSnap?.filePath ?? '');
  const [sourceName, setSourceName] = useState(() => initSnap?.sourceName ?? 'incoming_delta');
  const [modelVersion, setModelVersion] = useState(() => initSnap?.modelVersion ?? '');
  const [error, setError] = useState<string | null>(null);
  const userPickedModelRef = useRef(Boolean(initSnap?.userPickedModel));
  const hasRunStatsRef = useRef(Boolean(initSnap?.hasRunStats));
  const skipNextStatsSyncRef = useRef(false);
  const inspectSeqRef = useRef(0);
  const runningRef = useRef(false);
  const runSeqRef = useRef(0);
  const resolvingIdsRef = useRef(new Map<string, string>());
  const activeModelVerRef = useRef('');

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    inspectSeqRef.current += 1;
    runSeqRef.current += 1;
    runningRef.current = false;
    skipNextStatsSyncRef.current = false;
    resolvingIdsRef.current.clear();
    useUIStore.getState().setIncrementalSession(null);
    hasRunStatsRef.current = false;
    setBridges([]);
    setBridgePage(1);
    setStats(ZERO_STATS);
    setFilePath('');
    setSourceName('incoming_delta');
    userPickedModelRef.current = false;
    setModelVersion(activeModelVerRef.current);
    setError(null);
    setIsRunning(false);
  });

  const { data: configRaw } = useQuery({
    queryKey: [...queryKeys.projects.config(selectedProject ?? undefined)] as const,
    queryFn: async ({ signal }) =>
      unwrap(await getProjectConfigApiV1ProjectsConfigGet({ client: client ?? undefined, signal })),
    enabled: Boolean(client),
    retry: false,
  });
  const { data: modelsRaw } = useQuery({
    queryKey: [...queryKeys.training.models(), selectedProject] as const,
    queryFn: async () =>
      client
        ? (unwrap(await listModelsApiV1TrainingModelsGet(undefined, { client })) as
            | { rows?: Array<{ version?: string | number; applied?: boolean }> }
            | Array<{ version?: string | number; applied?: boolean }>)
        : { rows: [] },
    enabled: Boolean(client),
    retry: false,
  });
  const sourceNames = useMemo(() => {
    const raw = (configRaw as { sources?: Array<{ name?: unknown }> } | undefined)?.sources;
    return Array.isArray(raw)
      ? Array.from(new Set(raw.map((s) => (typeof s?.name === 'string' ? s.name.trim() : '')).filter(Boolean)))
      : [];
  }, [configRaw]);
  const modelRows = useMemo(() => (Array.isArray(modelsRaw) ? modelsRaw : (modelsRaw?.rows ?? [])), [modelsRaw]);
  const modelOptions = useMemo(
    () =>
      modelRows.flatMap((m) => {
        const v = m?.version != null ? String(m.version).trim() : '';
        return v ? [{ value: v, label: m.applied ? `${v} (active)` : v }] : [];
      }),
    [modelRows],
  );
  const activeModelVer = useMemo(() => {
    const act = modelRows.find((m) => m?.applied && m.version != null);
    return act?.version != null ? String(act.version).trim() : '';
  }, [modelRows]);
  activeModelVerRef.current = activeModelVer;

  const effectiveModelVer = modelVersion || activeModelVer || undefined;
  const bridgesQueryKey = useMemo(
    () => ['outputs-bridges', selectedProject, effectiveModelVer ?? 'active'] as const,
    [selectedProject, effectiveModelVer],
  );
  const { data: bridgesRaw, error: bridgesQueryErr } = useQuery({
    queryKey: bridgesQueryKey,
    queryFn: async ({ signal }) => {
      if (!client) return null;
      return unwrap(
        await listBridgeItemsApiV1OutputsBridgesGet(
          effectiveModelVer ? { model_version: effectiveModelVer } : undefined,
          { client, signal },
        ),
      );
    },
    enabled: Boolean(client),
    retry: false,
    staleTime: 0,
  });

  useEffect(() => () => {
    runningRef.current = false;
    runSeqRef.current += 1;
    inspectSeqRef.current += 1;
  }, []);

  useEffect(() => {
    const snap: IncrementalSessionSnapshot = {
      projectId: selectedProject,
      bridges,
      stats,
      filePath,
      sourceName,
      modelVersion,
      userPickedModel: userPickedModelRef.current,
      hasRunStats: hasRunStatsRef.current,
    };
    useUIStore.getState().setIncrementalSession(snap);
  }, [selectedProject, bridges, stats, filePath, sourceName, modelVersion]);

  useEffect(() => {
    if (!bridgesRaw) return;
    const obj = !Array.isArray(bridgesRaw) ? (bridgesRaw as { bridges?: RawBridge[]; items?: RawBridge[] }) : undefined;
    const list = Array.isArray(bridgesRaw) ? bridgesRaw : (obj?.bridges ?? obj?.items ?? []);
    const mapped: BridgeItem[] = list.map((it) => {
      const cids = Array.from(new Set((it.candidate_cluster_ids ?? []).map((c) => c.trim()).filter(Boolean)));
      const candidateClusters = cids.map((cid) => {
        const w = it.match_weights?.[cid];
        return typeof w === 'number' && Number.isFinite(w) ? { id: cid, matchWeight: w } : { id: cid };
      });
      const pendingRes = resolvingIdsRef.current.get(it.id);
      const mv = it.model_version?.trim() || effectiveModelVer;
      return {
        id: it.id,
        incomingRecordId: it.record_id,
        sourceDataset: it.source_dataset?.trim() || 'incoming_delta',
        recordSummary: `Record ${it.record_id} links candidate clusters`,
        candidateClusters,
        status: pendingRes ? 'resolved' : 'pending',
        ...(pendingRes ? { resolution: pendingRes } : {}),
        ...(mv ? { modelVersion: mv } : {}),
      };
    });
    setBridges((prev) => {
      const mappedIds = new Set(mapped.map((m) => m.id));
      const targetMv = canonModelVer(effectiveModelVer);
      const keptResolved = prev.filter(
        (b) =>
          b.status === 'resolved' &&
          !mappedIds.has(b.id) &&
          (!targetMv || !b.modelVersion || canonModelVer(b.modelVersion) === targetMv),
      );
      const resolvedMap = new Map(prev.filter((b) => b.status === 'resolved').map((b) => [b.id, b.resolution]));
      return [
        ...mapped.map((m) =>
          m.status === 'pending' && resolvedMap.has(m.id)
            ? { ...m, status: 'resolved' as const, resolution: resolvedMap.get(m.id) }
            : m,
        ),
        ...keptResolved,
      ];
    });
    const refreshOnly = skipNextStatsSyncRef.current;
    skipNextStatsSyncRef.current = false;
    if (refreshOnly) return;
    const p = extractStats(Array.isArray(bridgesRaw) ? undefined : bridgesRaw, mapped.length);
    const fromJob = !hasRunStatsRef.current && Array.isArray(bridgesRaw) ? hydratedJobStats() : {};
    if (Object.keys(fromJob).length > 0 || p.newRecordsIngested !== undefined || p.directlyAttached !== undefined) {
      hasRunStatsRef.current = true;
    }
    setStats((s) => ({
      ...s,
      ...fromJob,
      ...p,
      newRecordsIngested:
        p.newRecordsIngested ?? fromJob.newRecordsIngested ?? Math.max(s.newRecordsIngested, mapped.length),
      bridgeItemsQueued: p.bridgeItemsQueued ?? mapped.length,
    }));
  }, [bridgesRaw, effectiveModelVer]);

  useEffect(() => {
    if (bridgesQueryErr) {
      setError(bridgesQueryErr instanceof Error ? bridgesQueryErr.message : String(bridgesQueryErr));
    }
  }, [bridgesQueryErr]);

  useEffect(() => {
    if (!userPickedModelRef.current) setModelVersion(activeModelVer);
  }, [activeModelVer, selectedProject]);

  const trimmedSource = sourceName.trim();
  const isSourceValid = trimmedSource.length === 0 || VALID_IDENT_RE.test(trimmedSource);
  const canRun =
    isSourceValid && Boolean(filePath.trim() || (trimmedSource.length > 0 && sourceNames.includes(trimmedSource)));

  const handleRun = async () => {
    if (!canRun || !client || runningRef.current) return;
    runningRef.current = true;
    const isProjectStale = captureGuard();
    const seq = ++runSeqRef.current;
    const isStale = () => isProjectStale() || runSeqRef.current !== seq;
    setIsRunning(true);
    setError(null);
    let jobId: string | null = null;
    try {
      const res = unwrap(
        await submitIncrementalMatchApiV1OutputsIncrementalPost(
          {
            file_path: filePath.trim(),
            source_name: trimmedSource || 'incoming_delta',
            ...(modelVersion ? { model_version: modelVersion } : {}),
          },
          { client },
        ),
      ) as { job_id: string } & Record<string, unknown>;
      if (isStale()) return;
      jobId = res.job_id;
      const p0 = extractStats(res);
      if (Object.keys(p0).length) {
        hasRunStatsRef.current = true;
        setStats((s) => ({ ...s, ...p0 }));
      }
      useJobProgressStore.getState().updateProgress({ jobId, progress: 0, status: 'queued' });
      let jr: Record<string, unknown> | null = (await waitForJob(client, jobId, isStale)) ?? null;
      if (!isStale() && Object.keys(extractStats(jr)).length === 0) {
        const jobRes = await getJobApiV1JobsJobIdGet(jobId, { client })
          .then((r) => unwrap(r))
          .catch(() => null);
        if (jobRes) jr = { ...jobRes };
      }
      if (isStale()) return;
      runningRef.current = false;
      setIsRunning(false);
      useJobProgressStore.getState().updateProgress({ jobId, progress: 1, status: 'done' });
      if (jr) {
        const p = extractStats(jr);
        if (Object.keys(p).length) {
          hasRunStatsRef.current = true;
          setStats((s) => ({ ...s, ...p }));
        }
      }
      for (const queryKey of [
        bridgesQueryKey,
        queryKeys.outputs.all,
        queryKeys.dashboard.all,
        queryKeys.charts.all,
        queryKeys.predict.all,
        queryKeys.tables.all,
        queryKeys.sources.all,
        queryKeys.profile.all,
        queryKeys.normalize.all,
        queryKeys.projects.config(selectedProject ?? undefined),
      ]) {
        void queryClient.invalidateQueries({ queryKey });
      }
      showToast.success('Incremental batch matched and touched-subgraph clusters updated.');
    } catch (e: unknown) {
      if (isStale()) return;
      runningRef.current = false;
      setIsRunning(false);
      const m = e instanceof Error ? e.message : String(e);
      setError(m);
      if (jobId) {
        const st = (e as { status?: string } | null)?.status;
        useJobProgressStore.getState().updateProgress({
          jobId,
          progress: 0,
          status: st === 'cancelled' || st === 'interrupted' ? st : 'failed',
          message: m,
        });
      } else {
        showToast.problem('Incremental match failed', e);
      }
    }
  };

  const handleResolve = (
    bridgeId: string,
    action: 'merge' | 'attach' | 'new_cluster',
    targetClusterId?: string,
    resolutionLabel?: string,
  ) => {
    if (!client) return;
    const isStale = captureGuard();
    const b = bridges.find((x) => x.id === bridgeId);
    if (!b || b.status !== 'pending' || resolvingIdsRef.current.has(bridgeId)) return;
    if (action === 'attach' && !targetClusterId) return;
    if (action === 'merge' && b.candidateClusters.length < 2) return;
    const isAtt = action !== 'new_cluster';
    const resLabel = resolutionLabel ?? action;
    resolvingIdsRef.current.set(bridgeId, resLabel);
    setBridges((p) => p.map((x) => (x.id === bridgeId ? { ...x, status: 'resolved' as const, resolution: resLabel } : x)));
    void resolveBridgeApiV1OutputsBridgesBridgeIdResolvePost(
      bridgeId,
      { action, ...(targetClusterId ? { target_cluster_id: targetClusterId } : {}) },
      { client },
    )
      .then(() => {
        if (isStale()) return;
        hasRunStatsRef.current = true;
        setBridges((p) => p.map((x) => (x.id === bridgeId ? { ...x, status: 'resolved' as const, resolution: resLabel } : x)));
        setStats((p) => ({
          ...p,
          directlyAttached: isAtt ? p.directlyAttached + 1 : p.directlyAttached,
          newSingletons: !isAtt ? p.newSingletons + 1 : p.newSingletons,
        }));
        for (const queryKey of [
          queryKeys.outputs.all,
          queryKeys.dashboard.all,
          queryKeys.charts.all,
          queryKeys.predict.all,
          queryKeys.tables.all,
        ]) {
          void queryClient.invalidateQueries({ queryKey });
        }
        if (action === 'merge') {
          skipNextStatsSyncRef.current = true;
          void queryClient.invalidateQueries({ queryKey: bridgesQueryKey });
        }
        showToast.success(`Resolved bridge record ${bridgeId}.`);
      })
      .catch((e: unknown) => {
        if (isStale()) return;
        setError(e instanceof Error ? e.message : String(e));
        setBridges((c) => c.map((x) => (x.id === bridgeId ? { ...x, status: 'pending' as const, resolution: undefined } : x)));
      })
      .finally(() => {
        if (!isStale()) resolvingIdsRef.current.delete(bridgeId);
      });
  };

  const handleInspectInFocusMode = async (br: BridgeItem) => {
    const isProjectStale = captureGuard();
    const seq = ++inspectSeqRef.current;
    const isStale = () => isProjectStale() || inspectSeqRef.current !== seq;
    const mv = br.modelVersion || modelVersion || activeModelVer || undefined;
    const res = await hydrateBridgeFocusPairs(br, client, mv, isStale);
    if (!res) return;
    if (res.failedClusters > 0 && res.hydratedClusters > 0) {
      showToast.warning(
        `Loaded partial cluster details (${String(br.candidateClusters.length - res.failedClusters)}/` +
          `${String(br.candidateClusters.length)} clusters).`,
      );
    }
    useReviewStore.getState().startBridgeInspection({ bridgeId: br.id, pairs: res.pairs });
    const ui = useUIStore.getState();
    if (!ui.projectMetadata?.hasPredictions) ui.updateProjectMetadata({ hasPredictions: true });
    ui.setFocusMode(true);
    ui.setActiveStage('review', 'queue');
  };

  const pendingCount = bridges.filter((b) => b.status === 'pending').length;
  const totalBridgePages = Math.max(1, Math.ceil(bridges.length / BRIDGE_PAGE_SIZE));
  const safeBridgePage = Math.min(bridgePage, totalBridgePages);

  return (
    <Stack gap="md">
      {error && <Alert color="orange" icon={<AlertTriangle size={16} />}>Incremental Matching Error: {error}</Alert>}
      <IncrementalRunCard
        sourceNames={sourceNames}
        sourceName={sourceName}
        isSourceValid={isSourceValid}
        onSourceNameChange={setSourceName}
        modelOptions={modelOptions}
        modelVersion={modelVersion}
        onModelVersionChange={(nextVer) => {
          userPickedModelRef.current = Boolean(nextVer);
          setModelVersion(nextVer);
          setBridgePage(1);
        }}
        filePath={filePath}
        onFilePathChange={setFilePath}
        isRunning={isRunning}
        canRun={canRun}
        onBrowseFile={() => {
          const isProjectStale = captureGuard();
          void openDialog({
            multiple: false,
            filters: [{ name: 'Tabular Datasets', extensions: ['parquet', 'csv', 'tsv', 'xlsx'] }],
          })
            .then((s) => {
              if (!isProjectStale() && typeof s === 'string' && s.trim()) setFilePath(s.trim());
            })
            .catch(() => {});
        }}
        onRun={() => void handleRun()}
        stats={stats}
        pendingCount={pendingCount}
      />
      <BridgeQueueList
        bridges={bridges}
        pendingCount={pendingCount}
        safeBridgePage={safeBridgePage}
        totalBridgePages={totalBridgePages}
        onPageChange={setBridgePage}
        onInspect={(br) => void handleInspectInFocusMode(br)}
        onResolve={handleResolve}
      />
      <DriftTombstonePanel refreshNonce={stats.newRecordsIngested + stats.directlyAttached + stats.newSingletons} />
    </Stack>
  );
}
