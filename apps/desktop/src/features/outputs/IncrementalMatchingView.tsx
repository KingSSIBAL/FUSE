import React, { useState, useEffect, useMemo, useRef, useCallback } from 'react';
import { Alert, Autocomplete, Badge, Button, Group, NativeSelect, Paper, SimpleGrid, Stack, Text, TextInput } from '@mantine/core';
import { CheckCircle2, GitMerge, AlertTriangle, Play, RotateCcw, FolderOpen, PlusCircle, Maximize2 } from 'lucide-react';
import { open as openDialog } from '@tauri-apps/plugin-dialog';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { idleOpenapiQuery, waitForJob, withQueryKey } from '@/api/client';
import type { BridgeItemResponse } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore, type CandidatePair } from '@/state/useReviewStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useEngine } from '@/context/EngineContext';
import { showToast } from '@/lib/toast';

const VALID_IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]{0,127}$/;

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

interface IncrementalSessionSnapshot {
  projectId: string | null;
  bridges: BridgeItem[];
  stats: IncrementalStats;
  filePath: string;
  sourceName: string;
  modelVersion: string;
  userPickedModel: boolean;
  hasRunStats: boolean;
}

const ZERO_STATS: IncrementalStats = { newRecordsIngested: 0, directlyAttached: 0, newSingletons: 0, bridgeItemsQueued: 0 };
let sessionSnap: IncrementalSessionSnapshot | null = null;
useUIStore.subscribe((s) => {
  if (sessionSnap && s.selectedProject !== sessionSnap.projectId) sessionSnap = null;
});

function hydratedJobStats(): Partial<IncrementalStats> {
  const { jobs, recentJobIds } = useJobStore.getState();
  for (const id of recentJobIds) {
    const j = jobs[id];
    const k = (j?.kind ?? '').toLowerCase();
    if (j && (j.status === 'done' || j.status === 'completed') && (k.includes('incremental_match') || k.includes('match_incremental'))) {
      const p = extractStats({ params: j.params, ...(j.data ?? {}) });
      if (p.newRecordsIngested !== undefined || p.directlyAttached !== undefined || p.newSingletons !== undefined) return p;
    }
  }
  return {};
}

export function IncrementalMatchingView(): React.JSX.Element {
  const { client } = useEngine();
  const queryClient = useQueryClient();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const initSnap = sessionSnap && sessionSnap.projectId === selectedProject ? sessionSnap : null;
  const [bridges, setBridges] = useState<BridgeItem[]>(() => initSnap?.bridges ?? []);
  const [stats, setStats] = useState<IncrementalStats>(() => initSnap?.stats ?? ZERO_STATS);
  const [isRunning, setIsRunning] = useState(false);
  const [filePath, setFilePath] = useState(() => initSnap?.filePath ?? '');
  const [sourceName, setSourceName] = useState(() => initSnap?.sourceName ?? 'incoming_delta');
  const [modelVersion, setModelVersion] = useState(() => initSnap?.modelVersion ?? '');
  const [error, setError] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const projectRef = useRef(selectedProject);
  const prevProjectRef = useRef(selectedProject);
  const userPickedModelRef = useRef(Boolean(initSnap?.userPickedModel));
  const hasRunStatsRef = useRef(Boolean(initSnap?.hasRunStats));
  const projectSeqRef = useRef(0);
  const bridgesSeqRef = useRef(0);
  const inspectSeqRef = useRef(0);
  const runningRef = useRef(false);
  const runSeqRef = useRef(0);
  const resolvingIdsRef = useRef(new Map<string, string>());
  projectRef.current = selectedProject;
  const q = client?.query ?? idleOpenapiQuery;
  const { data: configRaw } = useQuery({
    ...withQueryKey([...queryKeys.projects.config(selectedProject ?? undefined)] as const, q.queryOptions('get', '/api/v1/projects/config')),
    enabled: Boolean(client),
    retry: false,
  });
  const { data: modelsRaw } = useQuery({
    queryKey: [...queryKeys.training.models(), selectedProject] as const,
    queryFn: async () => (client ? client.get<{ rows?: Array<{ version?: string | number; applied?: boolean }> } | Array<{ version?: string | number; applied?: boolean }>>('/api/v1/training/models') : { rows: [] }),
    enabled: Boolean(client),
    retry: false,
  });
  const sourceNames = useMemo(() => {
    const raw = (configRaw as { sources?: Array<{ name?: unknown }> } | undefined)?.sources;
    return Array.isArray(raw) ? Array.from(new Set(raw.map((s) => (typeof s?.name === 'string' ? s.name.trim() : '')).filter(Boolean))) : [];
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
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      runningRef.current = false;
      runSeqRef.current += 1;
      projectSeqRef.current += 1;
      bridgesSeqRef.current += 1;
      inspectSeqRef.current += 1;
    };
  }, []);

  useEffect(() => {
    sessionSnap = {
      projectId: selectedProject,
      bridges,
      stats,
      filePath,
      sourceName,
      modelVersion,
      userPickedModel: userPickedModelRef.current,
      hasRunStats: hasRunStatsRef.current,
    };
  }, [selectedProject, bridges, stats, filePath, sourceName, modelVersion]);

  const loadBridges = useCallback(
    (signal?: AbortSignal, versionFilter?: string) => {
      if (!client || !mountedRef.current) return;
      const reqProject = projectRef.current;
      const projSeq = projectSeqRef.current;
      const bridgeSeq = ++bridgesSeqRef.current;
      const isStale = () => Boolean(signal?.aborted) || !mountedRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq || bridgesSeqRef.current !== bridgeSeq;
      const queryParams = versionFilter ? { model_version: versionFilter } : undefined;
      client
        .get<RawBridge[] | Record<string, unknown>>('/api/v1/outputs/bridges', queryParams, { signal: signal ?? null })
        .then((res) => {
          if (isStale() || !res) return;
          const obj = !Array.isArray(res) ? (res as { bridges?: RawBridge[]; items?: RawBridge[] }) : undefined;
          const list = Array.isArray(res) ? res : (obj?.bridges ?? obj?.items ?? []);
          const mapped: BridgeItem[] = list.map((it) => {
            const cids = Array.from(new Set((it.candidate_cluster_ids ?? []).map((c) => c.trim()).filter(Boolean)));
            const candidateClusters = cids.map((cid) => {
              const w = it.match_weights?.[cid];
              return typeof w === 'number' && Number.isFinite(w) ? { id: cid, matchWeight: w } : { id: cid };
            });
            const pendingRes = resolvingIdsRef.current.get(it.id);
            const mv = it.model_version?.trim() || versionFilter;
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
            const targetMv = canonModelVer(versionFilter);
            const keptResolved = prev.filter(
              (b) => b.status === 'resolved' && !mappedIds.has(b.id) && (!targetMv || !b.modelVersion || canonModelVer(b.modelVersion) === targetMv),
            );
            const resolvedMap = new Map(prev.filter((b) => b.status === 'resolved').map((b) => [b.id, b.resolution]));
            return [
              ...mapped.map((m) => (m.status === 'pending' && resolvedMap.has(m.id) ? { ...m, status: 'resolved' as const, resolution: resolvedMap.get(m.id) } : m)),
              ...keptResolved,
            ];
          });
          const p = extractStats(Array.isArray(res) ? undefined : res, mapped.length);
          const fromJob = !hasRunStatsRef.current && Array.isArray(res) ? hydratedJobStats() : {};
          if (Object.keys(fromJob).length > 0 || p.newRecordsIngested !== undefined || p.directlyAttached !== undefined) hasRunStatsRef.current = true;
          setStats((s) => ({
            ...s,
            ...fromJob,
            ...p,
            newRecordsIngested: p.newRecordsIngested ?? fromJob.newRecordsIngested ?? Math.max(s.newRecordsIngested, mapped.length),
            bridgeItemsQueued: p.bridgeItemsQueued ?? mapped.length,
          }));
        })
        .catch((e: unknown) => {
          if (!isStale()) setError(e instanceof Error ? e.message : String(e));
        });
    },
    [client],
  );

  useEffect(() => {
    const projectChanged = prevProjectRef.current !== selectedProject;
    prevProjectRef.current = selectedProject;
    projectSeqRef.current += 1;
    bridgesSeqRef.current += 1;
    inspectSeqRef.current += 1;
    runSeqRef.current += 1;
    runningRef.current = false;
    resolvingIdsRef.current.clear();
    if (projectChanged) {
      sessionSnap = null;
      hasRunStatsRef.current = false;
      setBridges([]);
      setStats(ZERO_STATS);
      setFilePath('');
      setSourceName('incoming_delta');
      userPickedModelRef.current = false;
      setModelVersion(activeModelVer);
    }
    setError(null);
    setIsRunning(false);
    const ctrl = new AbortController();
    const verFilter = !projectChanged ? (modelVersion || activeModelVer || undefined) : undefined;
    loadBridges(ctrl.signal, verFilter);
    return () => ctrl.abort();
  }, [loadBridges, selectedProject]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!userPickedModelRef.current) setModelVersion(activeModelVer);
  }, [activeModelVer, selectedProject]);

  const trimmedSource = sourceName.trim();
  const isSourceValid = trimmedSource.length === 0 || VALID_IDENT_RE.test(trimmedSource);
  const canRun = isSourceValid && Boolean(filePath.trim() || (trimmedSource.length > 0 && sourceNames.includes(trimmedSource)));

  const handleRun = async () => {
    if (!canRun || !client || runningRef.current) return;
    runningRef.current = true;
    const seq = ++runSeqRef.current;
    const reqProject = projectRef.current;
    const isStale = () => !mountedRef.current || projectRef.current !== reqProject || runSeqRef.current !== seq;
    setIsRunning(true);
    setError(null);
    let jobId: string | null = null;
    const pickedVer = modelVersion || activeModelVer || undefined;
    try {
      const res = await client.post<{ job_id: string } & Record<string, unknown>>('/api/v1/outputs/incremental', {
        file_path: filePath.trim(),
        source_name: trimmedSource || 'incoming_delta',
        ...(modelVersion ? { model_version: modelVersion } : {}),
      });
      if (isStale()) return;
      jobId = res.job_id;
      const p0 = extractStats(res);
      if (Object.keys(p0).length) { hasRunStatsRef.current = true; setStats((s) => ({ ...s, ...p0 })); }
      useJobProgressStore.getState().updateProgress({ jobId, progress: 0, status: 'queued' });
      let jr = await waitForJob(client, jobId, isStale);
      if (!isStale() && Object.keys(extractStats(jr)).length === 0) {
        jr = await client.get<Record<string, unknown>>(`/api/v1/jobs/${encodeURIComponent(jobId)}`).catch(() => jr);
      }
      if (isStale()) return;
      runningRef.current = false;
      setIsRunning(false);
      useJobProgressStore.getState().updateProgress({ jobId, progress: 1, status: 'done' });
      if (jr) {
        const p = extractStats(jr);
        if (Object.keys(p).length) { hasRunStatsRef.current = true; setStats((s) => ({ ...s, ...p })); }
      }
      for (const queryKey of [queryKeys.outputs.all, queryKeys.dashboard.all, queryKeys.charts.all, queryKeys.predict.all, queryKeys.tables.all, queryKeys.sources.all, queryKeys.profile.all, queryKeys.normalize.all, queryKeys.projects.config(selectedProject ?? undefined)]) {
        void queryClient.invalidateQueries({ queryKey });
      }
      showToast.success('Incremental batch matched and touched-subgraph clusters updated.');
      loadBridges(undefined, pickedVer);
    } catch (e: unknown) {
      if (isStale()) return;
      runningRef.current = false;
      setIsRunning(false);
      const m = e instanceof Error ? e.message : String(e);
      setError(m);
      if (jobId) {
        const st = (e as { status?: string } | null)?.status;
        useJobProgressStore.getState().updateProgress({ jobId, progress: 0, status: st === 'cancelled' || st === 'interrupted' ? st : 'failed', message: m });
      } else showToast.error('Incremental match failed.', m);
    }
  };

  const handleResolve = (bridgeId: string, action: 'merge' | 'attach' | 'new_cluster', targetClusterId?: string, resolutionLabel?: string) => {
    if (!client) return;
    const reqProject = projectRef.current;
    const projSeq = projectSeqRef.current;
    const isStale = () => !mountedRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq;
    const b = bridges.find((x) => x.id === bridgeId);
    if (!b || b.status !== 'pending' || resolvingIdsRef.current.has(bridgeId)) return;
    if (action === 'attach' && !targetClusterId) return;
    if (action === 'merge' && b.candidateClusters.length < 2) return;
    const isAtt = action !== 'new_cluster';
    const resLabel = resolutionLabel ?? action;
    resolvingIdsRef.current.set(bridgeId, resLabel);
    setBridges((p) => p.map((x) => (x.id === bridgeId ? { ...x, status: 'resolved' as const, resolution: resLabel } : x)));
    void client
      .post(`/api/v1/outputs/bridges/${encodeURIComponent(bridgeId)}/resolve`, {
        action,
        ...(targetClusterId ? { target_cluster_id: targetClusterId } : {}),
      })
      .then(() => {
        if (isStale()) return;
        hasRunStatsRef.current = true;
        setBridges((p) => p.map((x) => (x.id === bridgeId ? { ...x, status: 'resolved' as const, resolution: resLabel } : x)));
        setStats((p) => ({ ...p, directlyAttached: isAtt ? p.directlyAttached + 1 : p.directlyAttached, newSingletons: !isAtt ? p.newSingletons + 1 : p.newSingletons }));
        for (const queryKey of [queryKeys.outputs.all, queryKeys.dashboard.all, queryKeys.charts.all, queryKeys.predict.all, queryKeys.tables.all]) {
          void queryClient.invalidateQueries({ queryKey });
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
    const reqProject = projectRef.current;
    const projSeq = projectSeqRef.current;
    const seq = ++inspectSeqRef.current;
    const isStale = () => !mountedRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq || inspectSeqRef.current !== seq;
    const srcL = br.sourceDataset || 'default';
    const uidL = stripLeadingSourcePrefix(br.incomingRecordId.trim(), srcL);
    const mv = br.modelVersion || modelVersion || activeModelVer || undefined;
    const hydrated: CandidatePair[] = [];
    if (client && br.candidateClusters.length > 0) {
      const seen = new Set<string>();
      for (const cl of br.candidateClusters) {
        try {
          const det = await client.get(`/api/v1/outputs/clusters/${encodeURIComponent(cl.id)}`, mv ? { model_version: mv } : undefined);
          if (isStale()) return;
          for (const rec of det.records ?? []) {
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
            hydrated.push({
              uid_l: uidL,
              src_l: srcL,
              uid_r: uidR,
              src_r: srcR,
              ...(cl.matchWeight !== undefined ? { matchWeight: cl.matchWeight } : {}),
            });
          }
        } catch {
          if (isStale()) return;
        }
      }
    }
    if (isStale()) return;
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
  return (
    <Stack gap="md">
      {error && <Alert color="orange" icon={<AlertTriangle size={16} />}>Incremental Matching Error: {error}</Alert>}
      <Paper withBorder p="sm" radius="md">
        <Group justify="space-between" wrap="wrap" gap="sm">
          <Group gap="xs"><GitMerge size={16} /><Text size="xs" fw={600}>Incremental Matching</Text></Group>
          <Group gap="xs" wrap="wrap">
            <Autocomplete size="xs" w={170} aria-label="Delta source name" placeholder="Source name..." data={sourceNames} value={sourceName} error={!isSourceValid ? 'Use letters, digits, _' : undefined} onChange={setSourceName} />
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
                loadBridges(undefined, nextVer || activeModelVer || undefined);
              }}
            />
            <TextInput size="xs" w={220} aria-label="Delta file path" placeholder="Select or paste delta file..." value={filePath} onChange={(e) => setFilePath(e.currentTarget.value)} />
            <Button
              size="xs"
              variant="default"
              disabled={isRunning}
              leftSection={<FolderOpen size={14} />}
              onClick={() => {
                const reqProject = projectRef.current;
                const projSeq = projectSeqRef.current;
                void openDialog({ multiple: false, filters: [{ name: 'Tabular Datasets', extensions: ['parquet', 'csv', 'tsv', 'xlsx'] }] })
                  .then((s) => {
                    if (!mountedRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq) return;
                    if (typeof s === 'string' && s.trim()) setFilePath(s.trim());
                  })
                  .catch(() => {});
              }}
            >
              Browse File...
            </Button>
            <Button size="xs" disabled={isRunning || !canRun} leftSection={isRunning ? <RotateCcw size={14} /> : <Play size={14} />} onClick={() => { void handleRun(); }}>
              {isRunning ? 'Matching Batch...' : 'Run Incremental Match'}
            </Button>
          </Group>
        </Group>
        <Text size="xs" c="dimmed" mt="xs">
          Incremental 1:1 (Single Best Links) is a touched-neighborhood greedy approximation; run full Re-cluster for global 1:1 exactness.
        </Text>
      </Paper>
      <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="sm">
        {[['New Records Ingested', stats.newRecordsIngested.toLocaleString()], ['Directly Attached', stats.directlyAttached.toLocaleString()], ['New Singletons', stats.newSingletons.toLocaleString()], ['Ambiguous Bridges', String(pendingCount)]].map(([l, v]) => (
          <Paper key={l} withBorder p="sm"><Text size="xs" c="dimmed" fw={600} tt="uppercase">{l}</Text><Text size="xl" fw={700} ff="monospace">{v}</Text></Paper>
        ))}
      </SimpleGrid>
      <Stack gap="sm">
        <Text size="sm" fw={600}>Ambiguous Bridge Records ({pendingCount} pending)</Text>
        {bridges.map((br) => {
          const hasA = Boolean(br.candidateClusters[0]?.id);
          const hasTwo = br.candidateClusters.length >= 2 && Boolean(br.candidateClusters[1]?.id);
          return (
            <Paper key={br.id} withBorder p="sm">
              <Stack gap="xs">
                <Group justify="space-between">
                  <Group gap="xs"><AlertTriangle size={14} /><Text size="xs" fw={600}>Bridge Item: <code>{br.incomingRecordId}</code></Text><Badge variant="outline" size="xs">{br.sourceDataset}</Badge></Group>
                  {br.status === 'resolved' && <Badge color="teal" size="xs" leftSection={<CheckCircle2 size={12} />}>{br.resolution?.replace('_', ' ')}</Badge>}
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
                    <Button size="compact-xs" variant="light" data-testid="inspect-bridge-focus-btn" leftSection={<Maximize2 size={12} />} onClick={() => { void handleInspectInFocusMode(br); }}>
                      Inspect in Focus Mode
                    </Button>
                    {br.candidateClusters.map((c, idx) => {
                      const label = idx === 0 ? 'Attach to Cluster A' : idx === 1 ? 'Attach to Cluster B' : `Attach ${c.id}`;
                      const resKey = idx === 0 ? 'attach_a' : idx === 1 ? 'attach_b' : `attach_${c.id}`;
                      return (
                        <Button key={c.id} size="compact-xs" variant="default" onClick={() => handleResolve(br.id, 'attach', c.id, resKey)}>
                          {label}
                        </Button>
                      );
                    })}
                    {!hasA && <Button size="compact-xs" variant="default" disabled>Attach to Cluster A</Button>}
                    {!hasTwo && <Button size="compact-xs" variant="default" disabled>Attach to Cluster B</Button>}
                    <Button size="compact-xs" variant="default" leftSection={<PlusCircle size={12} />} onClick={() => handleResolve(br.id, 'new_cluster')}>
                      Create New Cluster
                    </Button>
                    <Button size="compact-xs" disabled={!hasTwo} leftSection={<GitMerge size={12} />} onClick={() => handleResolve(br.id, 'merge')}>
                      {br.candidateClusters.length > 2 ? `Merge All (${br.candidateClusters.length})` : 'Merge Clusters A & B'}
                    </Button>
                  </Group>
                )}
              </Stack>
            </Paper>
          );
        })}
      </Stack>
    </Stack>
  );
}
