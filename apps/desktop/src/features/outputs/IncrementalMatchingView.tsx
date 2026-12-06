import React, { useState, useEffect, useMemo, useRef } from 'react';
import {
  Alert,
  Autocomplete,
  Badge,
  Button,
  Group,
  NativeSelect,
  Pagination,
  Paper,
  SimpleGrid,
  Stack,
  Text,
  TextInput
} from '@mantine/core';
import {
  CheckCircle2,
  GitMerge,
  AlertTriangle,
  Play,
  RotateCcw,
  FolderOpen,
  PlusCircle,
  Maximize2
} from 'lucide-react';
import { open as openDialog } from '@tauri-apps/plugin-dialog';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { unwrap, waitForJob } from '@/api/client';
import {
  getClusterDetailApiV1OutputsClustersClusterIdGet,
  getJobApiV1JobsJobIdGet,
  getProjectConfigApiV1ProjectsConfigGet,
  listBridgeItemsApiV1OutputsBridgesGet,
  listModelsApiV1TrainingModelsGet,
  resolveBridgeApiV1OutputsBridgesBridgeIdResolvePost,
  submitIncrementalMatchApiV1OutputsIncrementalPost,
} from '@/api/generated/endpoints';
import type { BridgeItemResponse } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { type IncrementalSessionSnapshot, useUIStore } from '@/state/useUIStore';
import { useReviewStore, type CandidatePair } from '@/state/useReviewStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useEngine } from '@/context/EngineContext';
import { showToast } from '@/lib/toast';
import { DriftTombstonePanel } from './DriftTombstonePanel';

const VALID_IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]{0,127}$/;
const BRIDGE_PAGE_SIZE = 25;
const CLUSTER_FETCH_CONCURRENCY = 8;

interface BridgeCandidateCluster {
  id: string;
  matchWeight?: number | undefined;
}

interface BridgeItem {
  id: string;
  incomingRecordId: string;
  sourceDataset: string;
  recordSummary: string;
  candidateClusters: BridgeCandidateCluster[];
  status: 'pending' | 'resolved';
  resolution?: string | undefined;
  modelVersion?: string | undefined;
}

type RawBridge = Omit<BridgeItemResponse, 'candidate_cluster_ids' | 'match_weights' | 'created_at'> & {
  candidate_cluster_ids?: string[];
  match_weights?: Record<string, number>;
  created_at?: string;
};

const canonModelVer = (v?: string | null) => (v ? v.trim().replace(/^v0*/i, 'v').toLowerCase() : '');

function stripLeadingSourcePrefix(uid: string, src: string): string {
  if (!src || !uid) return uid;
  const pfx = `${src.toLowerCase()}:`;
  return uid.length > pfx.length && uid.toLowerCase().startsWith(pfx) ? uid.slice(pfx.length) : uid;
}

function extractStats(raw: Record<string, unknown> | null | undefined, bridgeCount?: number) {
  if (!raw || typeof raw !== 'object') return bridgeCount !== undefined ? { bridgeItemsQueued: bridgeCount } : {};
  const nested = (raw.params ?? raw.result ?? {}) as Record<string, unknown>;
  const pick = (k: string) => {
    const v = raw[k] ?? nested[k];
    return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
  };
  const ing = pick('new_records_ingested');
  const att = pick('directly_attached');
  const sng = pick('new_singletons');
  const que = pick('bridge_items_queued') ?? bridgeCount;
  return {
    ...(ing !== undefined ? { newRecordsIngested: ing } : {}),
    ...(att !== undefined ? { directlyAttached: att } : {}),
    ...(sng !== undefined ? { newSingletons: sng } : {}),
    ...(que !== undefined ? { bridgeItemsQueued: que } : {}),
  };
}

interface IncrementalStats {
  newRecordsIngested: number;
  directlyAttached: number;
  newSingletons: number;
  bridgeItemsQueued: number;
}

const ZERO_STATS: IncrementalStats = {
  newRecordsIngested: 0,
  directlyAttached: 0,
  newSingletons: 0,
  bridgeItemsQueued: 0
};

function hydratedJobStats(): Partial<IncrementalStats> {
  const { jobs, recentJobIds } = useJobStore.getState();
  for (const id of recentJobIds) {
    const j = jobs[id];
    const k = (j?.kind ?? '').toLowerCase();
    if (j &&
      (j.status === 'done' ||
        j.status === 'completed') &&
      (k.includes('incremental_match') ||
        k.includes('match_incremental'))) {
      const p = extractStats({ params: j.params, ...(j.data ?? {}) });
      if (p.newRecordsIngested !== undefined ||
        p.directlyAttached !== undefined ||
        p.newSingletons !== undefined)
        return p;
    }
  }
  return {};
}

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
    queryFn: async ({ signal }) => unwrap(await getProjectConfigApiV1ProjectsConfigGet({
      client: client ??
        undefined,
      signal
    })),
    enabled: Boolean(client),
    retry: false,
  });
  const { data: modelsRaw } = useQuery({
    queryKey: [...queryKeys.training.models(), selectedProject] as const,
    queryFn: async () => (client
      ? (unwrap(await listModelsApiV1TrainingModelsGet(
        undefined,
        { client }
      )) as {
        rows?: Array<{
          version?: string |
          number;
          applied?: boolean
        }>
      } |
        Array<{
          version?: string |
          number;
          applied?: boolean
        }>)
      : { rows: [] }),
    enabled: Boolean(client),
    retry: false,
  });
  const sourceNames = useMemo(() => {
    const raw = (configRaw as { sources?: Array<{ name?: unknown }> } | undefined)?.sources;
    return Array.isArray(raw)
      ? Array.from(new Set(raw.map((s) => (typeof s?.name === 'string'
        ? s.name.trim()
        : '')).filter(Boolean)))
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
        (b) => b.status === 'resolved' &&
          !mappedIds.has(b.id) &&
          (!targetMv ||
            !b.modelVersion ||
            canonModelVer(b.modelVersion) === targetMv),
      );
      const resolvedMap = new Map(prev.filter((b) => b.status === 'resolved').map((b) => [b.id, b.resolution]));
      return [
        ...mapped.map((m) => (m.status === 'pending' &&
          resolvedMap.has(m.id)
          ? {
            ...m,
            status: 'resolved' as const,
            resolution: resolvedMap.get(m.id)
          }
          : m)),
        ...keptResolved,
      ];
    });
    const refreshOnly = skipNextStatsSyncRef.current;
    skipNextStatsSyncRef.current = false;
    if (refreshOnly) return;
    const p = extractStats(Array.isArray(bridgesRaw) ? undefined : bridgesRaw, mapped.length);
    const fromJob = !hasRunStatsRef.current && Array.isArray(bridgesRaw) ? hydratedJobStats() : {};
    if (Object.keys(fromJob).length > 0 ||
      p.newRecordsIngested !== undefined ||
      p.directlyAttached !== undefined)
      hasRunStatsRef.current = true;
    setStats((s) => ({
      ...s,
      ...fromJob,
      ...p,
      newRecordsIngested: p.newRecordsIngested ??
        fromJob.newRecordsIngested ??
        Math.max(
          s.newRecordsIngested,
          mapped.length
        ),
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
  const canRun = isSourceValid &&
    Boolean(filePath.trim() ||
      (trimmedSource.length > 0 &&
        sourceNames.includes(trimmedSource)));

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
      const res = unwrap(await submitIncrementalMatchApiV1OutputsIncrementalPost({
        file_path: filePath.trim(),
        source_name: trimmedSource || 'incoming_delta',
        ...(modelVersion ? { model_version: modelVersion } : {}),
      }, { client })) as { job_id: string } & Record<string, unknown>;
      if (isStale()) return;
      jobId = res.job_id;
      const p0 = extractStats(res);
      if (Object.keys(p0).length) { hasRunStatsRef.current = true; setStats((s) => ({ ...s, ...p0 })); }
      useJobProgressStore.getState().updateProgress({ jobId, progress: 0, status: 'queued' });
      let jr = await waitForJob(client, jobId, isStale);
      if (!isStale() && Object.keys(extractStats(jr)).length === 0) {
        jr = await getJobApiV1JobsJobIdGet(
          jobId,
          { client }
        ).then((r) => unwrap(r) as unknown as Record<string, unknown>).catch(() => jr);
      }
      if (isStale()) return;
      runningRef.current = false;
      setIsRunning(false);
      useJobProgressStore.getState().updateProgress({ jobId, progress: 1, status: 'done' });
      if (jr) {
        const p = extractStats(jr);
        if (Object.keys(p).length) { hasRunStatsRef.current = true; setStats((s) => ({ ...s, ...p })); }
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
        queryKeys.projects.config(selectedProject ??
          undefined)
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
          status: st === 'cancelled' ||
            st === 'interrupted'
            ? st
            : 'failed',
          message: m
        });
      } else showToast.problem('Incremental match failed', e);
    }
  };

  const handleResolve = (
    bridgeId: string,
    action: 'merge' |
      'attach' |
      'new_cluster',
    targetClusterId?: string,
    resolutionLabel?: string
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
    setBridges((p) => p.map((x) => (x.id === bridgeId
      ? {
        ...x,
        status: 'resolved' as const,
        resolution: resLabel
      }
      : x)));
    void resolveBridgeApiV1OutputsBridgesBridgeIdResolvePost(bridgeId, {
      action,
      ...(targetClusterId ? { target_cluster_id: targetClusterId } : {}),
    }, { client })
      .then(() => {
        if (isStale()) return;
        hasRunStatsRef.current = true;
        setBridges((p) => p.map((x) => (x.id === bridgeId
          ? {
            ...x,
            status: 'resolved' as const,
            resolution: resLabel
          }
          : x)));
        setStats((p) => ({
          ...p,
          directlyAttached: isAtt
            ? p.directlyAttached + 1
            : p.directlyAttached,
          newSingletons: !isAtt
            ? p.newSingletons + 1
            : p.newSingletons
        }));
        for (const queryKey of [
          queryKeys.outputs.all,
          queryKeys.dashboard.all,
          queryKeys.charts.all,
          queryKeys.predict.all,
          queryKeys.tables.all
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
        setBridges((c) => c.map((x) => (x.id === bridgeId
          ? {
            ...x,
            status: 'pending' as const,
            resolution: undefined
          }
          : x)));
      })
      .finally(() => {
        if (!isStale()) resolvingIdsRef.current.delete(bridgeId);
      });
  };

  const handleInspectInFocusMode = async (br: BridgeItem) => {
    const isProjectStale = captureGuard();
    const seq = ++inspectSeqRef.current;
    const isStale = () => isProjectStale() || inspectSeqRef.current !== seq;
    const srcL = br.sourceDataset || 'default';
    const uidL = stripLeadingSourcePrefix(br.incomingRecordId.trim(), srcL);
    const mv = br.modelVersion || modelVersion || activeModelVer || undefined;
    const hydrated: CandidatePair[] = [];
    let hydratedClusters = 0;
    let failedClusters = 0;
    if (client && br.candidateClusters.length > 0) {
      const seen = new Set<string>();
      const settled: Array<PromiseSettledResult<{ records?: Array<Record<string, unknown>> }>> = [];
      for (let i = 0; i < br.candidateClusters.length; i += CLUSTER_FETCH_CONCURRENCY) {
        const batch = br.candidateClusters.slice(i, i + CLUSTER_FETCH_CONCURRENCY);
        const batchRes = await Promise.allSettled(
          batch.map((cl) => getClusterDetailApiV1OutputsClustersClusterIdGet(
            cl.id,
            mv
              ? { model_version: mv }
              : undefined,
            { client }
          ).then(unwrap)),
        );
        if (isStale()) return;
        settled.push(...batchRes);
      }
      for (let idx = 0; idx < br.candidateClusters.length; idx++) {
        const cl = br.candidateClusters[idx];
        const res = settled[idx];
        if (!cl || !res) continue;
        if (res.status === 'fulfilled') {
          let addedForCluster = 0;
          for (const rec of res.value.records ?? []) {
            const rawUid = rec['unique_id'] ?? rec['id'] ?? rec['record_id'];
            const rawUidStr = typeof rawUid === 'string' || typeof rawUid === 'number' ? String(rawUid).trim() : '';
            if (!rawUidStr) continue;
            const rawSrc = rec['source_dataset'] ?? rec['__source'];
            const srcR = typeof rawSrc === 'string' && rawSrc.trim() ? rawSrc.trim() : srcL;
            const uidR = stripLeadingSourcePrefix(rawUidStr, srcR);
            if (!uidR || (uidR === uidL && srcR.toLowerCase() === srcL.toLowerCase())) continue;
            const key = `${srcR}:::${uidR}`;
            if (seen.has(key)) continue;
            seen.add(key);
            addedForCluster += 1;
            hydrated.push({
              uid_l: uidL,
              src_l: srcL,
              uid_r: uidR,
              src_r: srcR,
              ...(cl.matchWeight !== undefined ? { matchWeight: cl.matchWeight } : {}),
            });
          }
          if (addedForCluster > 0) hydratedClusters += 1;
        } else {
          failedClusters += 1;
          const synUidR = cl.id !== uidL ? cl.id : `${cl.id}_cluster`;
          const synKey = `${srcL}:::${synUidR}`;
          if (!seen.has(synKey)) {
            seen.add(synKey);
            hydrated.push({
              uid_l: uidL,
              src_l: srcL,
              uid_r: synUidR,
              src_r: srcL,
              isClusterSynthetic: true,
              ...(cl.matchWeight !== undefined ? { matchWeight: cl.matchWeight } : {}),
            });
          }
        }
      }
    }
    if (isStale()) return;
    if (failedClusters > 0 && hydratedClusters > 0) {
      showToast.warning(`Loaded partial cluster details (${String(br.candidateClusters.length - failedClusters)}/${String(br.candidateClusters.length)} clusters).`);
    }
    const pairs: CandidatePair[] = hydrated.length > 0
      ? hydrated
      : br.candidateClusters.length > 0
        ? br.candidateClusters.map((cl) => ({
          uid_l: uidL,
          src_l: srcL,
          uid_r: cl.id !== uidL ? cl.id : `${cl.id}_cluster`,
          src_r: srcL,
          isClusterSynthetic: true,
          ...(cl.matchWeight !== undefined ? { matchWeight: cl.matchWeight } : {}),
        }))
        : [{ uid_l: uidL, src_l: srcL, uid_r: `${uidL}_candidate`, src_r: srcL, isClusterSynthetic: true }];
    useReviewStore.getState().startBridgeInspection({ bridgeId: br.id, pairs });
    const ui = useUIStore.getState();
    if (!ui.projectMetadata?.hasPredictions) ui.updateProjectMetadata({ hasPredictions: true });
    ui.setFocusMode(true);
    ui.setActiveStage('review', 'queue');
  };

  const pendingCount = bridges.filter((b) => b.status === 'pending').length;
  const totalBridgePages = Math.max(1, Math.ceil(bridges.length / BRIDGE_PAGE_SIZE));
  const safeBridgePage = Math.min(bridgePage, totalBridgePages);
  const visibleBridges = bridges.slice((safeBridgePage - 1) * BRIDGE_PAGE_SIZE, safeBridgePage * BRIDGE_PAGE_SIZE);

  return (
    <Stack gap="md">
      {error && <Alert color="orange" icon={<AlertTriangle size={16} />}>Incremental Matching Error: {error}</Alert>}
      <Paper withBorder p="sm" radius="md">
        <Group justify="space-between" wrap="wrap" gap="sm">
          <Group gap="xs"><GitMerge size={16} /><Text size="xs" fw={600}>Incremental Matching</Text></Group>
          <Group gap="xs" wrap="wrap">
            <Autocomplete
              size="xs"
              w={170}
              aria-label="Delta source name"
              placeholder="Source name..."
              data={sourceNames}
              value={sourceName}
              error={!isSourceValid
                ? 'Use letters, digits, _'
                : undefined}
              onChange={setSourceName}
            />
            <NativeSelect
              size="xs"
              w={150}
              aria-label="Incremental model version"
              data={[{ value: '', label: 'Active model' }, ...modelOptions]}
              value={modelVersion}
              onChange={(e) => {
                const nextVer = e.currentTarget.value;
                userPickedModelRef.current = Boolean(nextVer);
                setModelVersion(nextVer);
                setBridgePage(1);
              }}
            />
            <TextInput
              size="xs"
              w={220}
              aria-label="Delta file path"
              placeholder="Select or paste delta file..."
              value={filePath}
              onChange={(e) => setFilePath(e.currentTarget.value)}
            />
            <Button
              size="xs"
              variant="default"
              disabled={isRunning}
              leftSection={<FolderOpen size={14} />}
              onClick={() => {
                const isProjectStale = captureGuard();
                void openDialog({
                  multiple: false,
                  filters: [{
                    name: 'Tabular Datasets',
                    extensions: [
                      'parquet',
                      'csv',
                      'tsv',
                      'xlsx'
                    ]
                  }]
                })
                  .then((s) => {
                    if (isProjectStale()) return;
                    if (typeof s === 'string' && s.trim()) setFilePath(s.trim());
                  })
                  .catch(() => { });
              }}
            >
              Browse File...
            </Button>
            <Button
              size="xs"
              disabled={isRunning ||
                !canRun}
              leftSection={isRunning
                ? <RotateCcw size={14} />
                : <Play size={14} />}
              onClick={() => {
                void handleRun();
              }}
            >
              {isRunning ? 'Matching Batch...' : 'Run Incremental Match'}
            </Button>
          </Group>
        </Group>
        <Text size="xs" c="dimmed" mt="xs">
          Incremental 1:1 (Single Best Links) is a touched-neighborhood greedy approximation; run full Re-cluster for global 1:1 exactness.
        </Text>
      </Paper>
      <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="sm">
        {[
          [
            'New Records Ingested',
            stats.newRecordsIngested.toLocaleString()
          ],
          [
            'Directly Attached',
            stats.directlyAttached.toLocaleString()
          ],
          [
            'New Singletons',
            stats.newSingletons.toLocaleString()
          ],
          [
            'Ambiguous Bridges',
            String(pendingCount)
          ]
        ].map(([l, v]) => (
          <Paper
            key={l}
            withBorder
            p="sm"
          >
            <Text
              size="xs"
              c="dimmed"
              fw={600}
              tt="uppercase"
            >
              {l}
            </Text>
            <Text
              size="xl"
              fw={700}
              ff="monospace"
            >
              {v}
            </Text>
          </Paper>
        ))}
      </SimpleGrid>
      <Stack gap="sm">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Text size="sm" fw={600}>Ambiguous Bridge Records ({pendingCount} pending)</Text>
          {totalBridgePages > 1 && (
            <Group gap="xs">
              <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
                Showing {(safeBridgePage - 1) * BRIDGE_PAGE_SIZE + 1}–{Math.min(
                  safeBridgePage * BRIDGE_PAGE_SIZE,
                  bridges.length
                )} of {bridges.length.toLocaleString()}
              </Text>
              <Pagination
                size="xs"
                total={totalBridgePages}
                value={safeBridgePage}
                onChange={setBridgePage}
                aria-label="Bridge records pagination"
                data-testid="bridge-pagination"
              />
            </Group>
          )}
        </Group>
        {visibleBridges.map((br) => {
          const hasA = Boolean(br.candidateClusters[0]?.id);
          const hasTwo = br.candidateClusters.length >= 2 && Boolean(br.candidateClusters[1]?.id);
          return (
            <Paper key={br.id} withBorder p="sm">
              <Stack gap="xs">
                <Group justify="space-between">
                  <Group gap="xs">
                    <AlertTriangle size={14} />
                    <Text
                      size="xs"
                      fw={600}
                    >Bridge Item: <code>
                        {br.incomingRecordId}
                      </code></Text>
                    <Badge
                      variant="outline"
                      size="xs"
                    >
                      {br.sourceDataset}
                    </Badge>
                  </Group>
                  {br.status === 'resolved' &&
                    <Badge
                      color="teal"
                      size="xs"
                      leftSection={<CheckCircle2 size={12} />}
                    >
                      {br.resolution?.replace(
                        '_',
                        ' '
                      )}
                    </Badge>}
                </Group>
                <Text size="xs" c="dimmed" ff="monospace">{br.recordSummary}</Text>
                {br.candidateClusters.length > 0 && (
                  <SimpleGrid cols={br.candidateClusters.length > 1 ? 2 : 1} spacing="xs">
                    {br.candidateClusters.map((cl) => (
                      <Paper key={cl.id} withBorder p="xs">
                        <Group justify="space-between">
                          <Text size="xs" fw={600}>Cluster {cl.id}</Text>
                          {cl.matchWeight !== undefined && (
                            <Badge variant="light" size="xs" ff="monospace">
                              Weight: {cl.matchWeight > 0 ? '+' : ''}{cl.matchWeight.toFixed(1)}
                            </Badge>
                          )}
                        </Group>
                      </Paper>
                    ))}
                  </SimpleGrid>
                )}
                {br.status === 'pending' && (
                  <Group justify="flex-end" gap="xs" wrap="wrap">
                    <Button
                      size="compact-xs"
                      variant="light"
                      data-testid="inspect-bridge-focus-btn"
                      leftSection={<Maximize2 size={12} />}
                      onClick={() => {
                        void handleInspectInFocusMode(br);
                      }}
                    >
                      Inspect in Focus Mode
                    </Button>
                    {br.candidateClusters.map((c, idx) => {
                      const label = idx === 0
                        ? 'Attach to Cluster A'
                        : idx === 1
                          ? 'Attach to Cluster B'
                          : `Attach ${c.id}`;
                      const resKey = idx === 0 ? 'attach_a' : idx === 1 ? 'attach_b' : `attach_${c.id}`;
                      return (
                        <Button
                          key={c.id}
                          size="compact-xs"
                          variant="default"
                          onClick={() => handleResolve(
                            br.id,
                            'attach',
                            c.id,
                            resKey
                          )}
                        >
                          {label}
                        </Button>
                      );
                    })}
                    {!hasA && <Button size="compact-xs" variant="default" disabled>Attach to Cluster A</Button>}
                    {!hasTwo && <Button size="compact-xs" variant="default" disabled>Attach to Cluster B</Button>}
                    <Button
                      size="compact-xs"
                      variant="default"
                      leftSection={<PlusCircle size={12} />}
                      onClick={() => handleResolve(
                        br.id,
                        'new_cluster'
                      )}
                    >
                      Create New Cluster
                    </Button>
                    <Button
                      size="compact-xs"
                      disabled={!hasTwo}
                      leftSection={<GitMerge size={12} />}
                      onClick={() => handleResolve(
                        br.id,
                        'merge'
                      )}
                    >
                      {br.candidateClusters.length > 2
                        ? `Merge All (${br.candidateClusters.length})`
                        : 'Merge Clusters A & B'}
                    </Button>
                  </Group>
                )}
              </Stack>
            </Paper>
          );
        })}
      </Stack>
      <DriftTombstonePanel refreshNonce={stats.newRecordsIngested + stats.directlyAttached + stats.newSingletons} />
    </Stack>
  );
}
