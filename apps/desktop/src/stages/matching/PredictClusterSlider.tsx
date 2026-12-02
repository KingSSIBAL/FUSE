import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowRight, Network, Play, RefreshCw } from 'lucide-react';
import { Badge, Button, Card, Group, NumberInput, SegmentedControl, SimpleGrid, Slider, Stack, Switch, Text, Title, Tooltip } from '@mantine/core';
import { useQueryClient } from '@tanstack/react-query';
import { waitForJob } from '@/api/client';
import { useEngine } from '@/context/EngineContext';
import { invalidateMatchingCaches, useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { showToast } from '@/lib/toast';
import { PreflightFeasibilityAlert, type PreflightFeasibilityInfo } from '@/features/matching/TrainingOptionsPanel';

const SLIDER_MARKS = [-20, 0, 20, 40].map((v) => ({ value: v, label: v > 0 ? `+${v}` : String(v) }));
const roundThreshold = (v: number): number => Math.max(-60, Math.min(60, Number(v.toFixed(1)))) || 0;
const formatCutoffProb = (th: number): string => {
  const p = 1 / (1 + 2 ** -th);
  return p > 0.999 ? '>99.9%' : p < 0.001 ? '<0.1%' : `~${(p * 100).toFixed(1)}%`;
};
const formatModelVer = (raw: string | number | null | undefined): string =>
  `v${raw !== null && raw !== undefined ? String(raw).replace(/^v/i, '') || '1' : '1'}`;
const DEFAULT_PREFLIGHT: PreflightFeasibilityInfo = { isFeasible: true, warning: null, estimatedDiskBytes: 0, diskAvailableBytes: 0 };
const NO_PROJECT = '__none__';
type ClusterMethod = 'connected_components' | 'single_best_links' | 'correlation_clustering';

export interface PredictClusterSliderProps {
  isActive?: boolean | undefined;
  isLocked?: boolean | undefined;
  onRunPredict?: ((threshold: number) => void) | undefined;
}

export function PredictClusterSlider({ isActive = true, isLocked = false, onRunPredict }: PredictClusterSliderProps): React.JSX.Element {
  const { client } = useEngine();
  const queryClient = useQueryClient();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const activeModelVersion = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const linkMode = useUIStore((s) => s.projectMetadata?.linkMode);
  const hasPredictions = useUIStore((s) => Boolean(s.projectMetadata?.hasPredictions));
  const hasClusters = useUIStore((s) => Boolean(s.projectMetadata?.hasClusters));
  const storedThreshold = useUIStore((s) => s.projectMetadata?.decisionThreshold);
  const manualThresholdProject = useUIStore((s) => s.manualThresholdProject);
  const isManual = manualThresholdProject === (selectedProject ?? NO_PROJECT);
  const [threshold, setThreshold] = useState<number>(typeof storedThreshold === 'number' && Number.isFinite(storedThreshold) ? roundThreshold(storedThreshold) : 2.4);
  const [clusterMethod, setClusterMethod] = useState<ClusterMethod>(linkMode === 'link_only' ? 'single_best_links' : 'connected_components');
  const [tiesMethod, setTiesMethod] = useState<'lowest_id' | 'drop' | 'highest_weight' | 'random'>('lowest_id');
  const [autoThreshold, setAutoThreshold] = useState(false);
  const [runningMode, setRunningMode] = useState<'full' | 'cluster' | null>(null);
  const isRunning = runningMode !== null;
  const [estimates, setEstimates] = useState({ pairs: 0, clusters: 0, singletons: 0, isScored: true });
  const [preflightScored, setPreflightScored] = useState(false);
  const [preflightInfo, setPreflightInfo] = useState<PreflightFeasibilityInfo>(DEFAULT_PREFLIGHT);
  const [statsVer, setStatsVer] = useState(0);
  const runningRef = useRef(false);
  const mountedRef = useRef(true);
  const projectRef = useRef(selectedProject);
  const prevProjectRef = useRef(selectedProject);
  const projectSeqRef = useRef(0);
  const runSeqRef = useRef(0);
  const thresholdRef = useRef(threshold);
  const autoThresholdRef = useRef(autoThreshold);
  const onRunRef = useRef(onRunPredict);
  projectRef.current = selectedProject;
  thresholdRef.current = threshold;
  autoThresholdRef.current = autoThreshold;
  onRunRef.current = onRunPredict;

  useEffect(() => { setClusterMethod(linkMode === 'link_only' ? 'single_best_links' : 'connected_components'); }, [linkMode]);
  useEffect(() => {
    if (!isManual && !runningRef.current) {
      const clean = typeof storedThreshold === 'number' && Number.isFinite(storedThreshold) ? roundThreshold(storedThreshold) : 2.4;
      thresholdRef.current = clean;
      setThreshold(clean);
    }
  }, [isManual, storedThreshold]);
  useEffect(() => {
    if (prevProjectRef.current === selectedProject) return;
    prevProjectRef.current = selectedProject;
    projectSeqRef.current += 1;
    runSeqRef.current += 1;
    const meta = useUIStore.getState().projectMetadata;
    runningRef.current = false;
    setRunningMode(null);
    const nextThreshold = typeof meta?.decisionThreshold === 'number' && Number.isFinite(meta.decisionThreshold) ? roundThreshold(meta.decisionThreshold) : 2.4;
    thresholdRef.current = nextThreshold;
    setThreshold(nextThreshold);
    setClusterMethod(meta?.linkMode === 'link_only' ? 'single_best_links' : 'connected_components');
    setTiesMethod('lowest_id');
    setAutoThreshold(false);
    autoThresholdRef.current = false;
    setEstimates({ pairs: 0, clusters: 0, singletons: 0, isScored: true });
    setPreflightScored(false);
    setPreflightInfo(DEFAULT_PREFLIGHT);
  }, [selectedProject]);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      runningRef.current = false;
      projectSeqRef.current += 1;
      runSeqRef.current += 1;
    };
  }, []);

  useEffect(() => {
    if (!client || !isActive) return;
    const ctrl = new AbortController();
    const reqProject = projectRef.current, projSeq = projectSeqRef.current;
    const isStale = () => ctrl.signal.aborted || !mountedRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq;
    const modelVer = activeModelVersion != null ? formatModelVer(activeModelVersion) : undefined;
    const timer = setTimeout(() => {
      client.request<{
        estimated_pairs?: number | null; estimated_clusters?: number | null; estimated_singletons?: number | null;
        pairs_above_threshold?: number | null; is_feasible?: boolean; warning?: string | null;
        estimated_disk_bytes?: number; disk_available_bytes?: number;
      }>('/api/v1/predict/preflight', {
        method: 'POST',
        signal: ctrl.signal,
        body: JSON.stringify({ threshold_match_weight: threshold, ...(modelVer ? { model_version: modelVer } : {}) }),
      })
        .then((res) => {
          if (!isStale() && res) {
            const isScored = res.estimated_clusters != null || res.pairs_above_threshold != null;
            setEstimates({ pairs: res.estimated_pairs ?? 0, clusters: res.estimated_clusters ?? 0, singletons: res.estimated_singletons ?? 0, isScored });
            setPreflightScored(isScored);
            setPreflightInfo({
              isFeasible: res.is_feasible !== false,
              warning: typeof res.warning === 'string' && res.warning.trim() ? res.warning.trim() : null,
              estimatedDiskBytes: typeof res.estimated_disk_bytes === 'number' ? res.estimated_disk_bytes : 0,
              diskAvailableBytes: typeof res.disk_available_bytes === 'number' ? res.disk_available_bytes : 0,
            });
          }
        })
        .catch(() => { if (!isStale()) { setEstimates({ pairs: 0, clusters: 0, singletons: 0, isScored: true }); setPreflightScored(false); setPreflightInfo(DEFAULT_PREFLIGHT); } });
    }, 200);
    return () => { clearTimeout(timer); ctrl.abort(); };
  }, [client, isActive, threshold, statsVer, selectedProject, activeModelVersion]);

  const executeClusterPipeline = useCallback(async (skipPredict: boolean) => {
    if (!client || runningRef.current || isLocked) return;
    const reqProject = projectRef.current, projSeq = projectSeqRef.current, runSeq = ++runSeqRef.current;
    const isStale = () => !mountedRef.current || !runningRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq || runSeqRef.current !== runSeq;
    let predJobId: string | null = null;
    let clustJobId: string | null = null;
    setRunningMode(skipPredict ? 'cluster' : 'full');
    runningRef.current = true;
    const modelVer = formatModelVer(useUIStore.getState().projectMetadata?.activeModelVersion);
    try {
      if (!skipPredict) {
        const pred = await client.post<{ job_id: string }>('/api/v1/predict', { model_version: modelVer, mode: 'full', threshold_match_weight: thresholdRef.current });
        if (isStale()) return;
        predJobId = pred.job_id;
        useJobProgressStore.getState().updateProgress({ jobId: pred.job_id, progress: 0, status: 'queued' });
        await waitForJob(client, pred.job_id, isStale);
        if (isStale()) return;
      }
      const useAuto = autoThresholdRef.current;
      const clust = await client.post<{ job_id: string }>('/api/v1/predict/cluster', { model_version: modelVer, threshold_match_weight: thresholdRef.current, auto_threshold: useAuto, method: clusterMethod, ties_method: tiesMethod, hairball_node_cutoff: 500 });
      if (isStale()) return;
      clustJobId = clust.job_id;
      useJobProgressStore.getState().updateProgress({ jobId: clust.job_id, progress: 0, status: 'queued' });
      await waitForJob(client, clust.job_id, isStale);
      if (isStale()) return;
      let finalThreshold = thresholdRef.current;
      if (useAuto) {
        try {
          const res = await client.get<{ rows?: Array<Record<string, unknown>> }>('/api/v1/training/models');
          if (isStale()) return;
          const row = res?.rows?.find((m) => formatModelVer(m.version as string | number | null | undefined) === modelVer) ?? res?.rows?.find((m) => Boolean(m.applied));
          if (typeof row?.threshold_weight === 'number' && Number.isFinite(row.threshold_weight)) {
            finalThreshold = roundThreshold(row.threshold_weight);
            thresholdRef.current = finalThreshold;
            setThreshold(finalThreshold);
            useUIStore.getState().setManualThresholdProject(null);
          }
        } catch {
          if (isStale()) return;
        }
      }
      setRunningMode(null);
      runningRef.current = false;
      setStatsVer((v) => v + 1);
      invalidateMatchingCaches(queryClient);
      useUIStore.getState().updateProjectMetadata({ ...(skipPredict ? {} : { hasPredictions: true }), hasClusters: true, decisionThreshold: finalThreshold });
      useUIStore.getState().setStageStatus('matching', 'done');
      if (useUIStore.getState().isStageUnlocked('outputs')) useUIStore.getState().setStageStatus('outputs', 'ready');
      onRunRef.current?.(finalThreshold);
      showToast.success(skipPredict ? 'Graph re-clustering complete.' : 'Pairwise scoring and clustering complete.');
    } catch (err: unknown) {
      if (isStale()) return;
      for (const id of [clustJobId, predJobId]) if (id) void client.post(`/api/v1/jobs/${id}/cancel`).catch(() => {});
      setRunningMode(null);
      runningRef.current = false;
      showToast.error(`${skipPredict ? 'Re-cluster' : 'Predict & Cluster'} failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [client, clusterMethod, isLocked, queryClient, tiesMethod]);

  const pendingAction = useUIStore((s) => s.pendingAction);
  useEffect(() => {
    if (!client || pendingAction !== 'predict' || isRunning || isLocked || runningRef.current) return;
    useUIStore.getState().setPendingAction(null); void executeClusterPipeline(false);
  }, [client, executeClusterPipeline, isLocked, isRunning, pendingAction]);

  const updateThreshold = (val: number) => {
    const clean = roundThreshold(val);
    useUIStore.getState().setManualThresholdProject(projectRef.current ?? NO_PROJECT);
    thresholdRef.current = clean;
    setThreshold(clean); useUIStore.getState().updateProjectMetadata({ decisionThreshold: clean });
  };
  const showRecluster = hasPredictions || preflightScored;
  const belowPruneFloor = !autoThreshold && threshold < -4.0;
  const reclusterBtn = (
    <Button
      size="xs"
      variant="default"
      data-testid="recluster-only-btn"
      disabled={isRunning || isLocked || belowPruneFloor}
      leftSection={<RefreshCw size={14} />}
      onClick={() => { void executeClusterPipeline(true); }}
    >
      {runningMode === 'cluster' ? 'Clustering...' : 'Re-cluster Only'}
    </Button>
  );

  return (
    <Card withBorder radius="md" padding="md">
      <Stack gap="sm">
        <Group justify="space-between" align="flex-start" wrap="wrap" gap="xs">
          <div><Group gap="xs"><Network size={16} className="text-primary" aria-hidden="true" /><Title order={2} fz={18} lh="28px" fw={600}>Predict &amp; graph clustering</Title></Group><Text size="xs" c="dimmed">Score candidate pairs and group linked records into entity clusters.</Text></div>
          <Group gap="xs" wrap="wrap">
            <SegmentedControl size="xs" aria-label="Clustering mode" disabled={isLocked} value={clusterMethod} onChange={(v) => { setClusterMethod(v as ClusterMethod); }} data={[{ value: 'connected_components', label: 'One-to-Many' }, { value: 'single_best_links', label: 'One-to-One' }, { value: 'correlation_clustering', label: 'Bridge-Cut' }]} />
            {clusterMethod === 'single_best_links' ? <SegmentedControl size="xs" aria-label="Tie-breaking method" disabled={isLocked} value={tiesMethod} onChange={(v) => { setTiesMethod(v as 'lowest_id' | 'drop' | 'highest_weight' | 'random'); }} data={[{ value: 'lowest_id', label: 'Lowest ID' }, { value: 'drop', label: 'Drop' }, { value: 'highest_weight', label: 'Highest Weight' }, { value: 'random', label: 'Random' }]} /> : null}
            <Button size="xs" data-testid="run-predict-btn" disabled={isRunning || isLocked} leftSection={<Play size={14} />} onClick={() => { void executeClusterPipeline(false); }}>{runningMode === 'full' ? 'Scoring & Clustering...' : 'Run Predict & Cluster'}</Button>
            {showRecluster && (
              <Tooltip
                disabled={!belowPruneFloor}
                label="Bulk scoring prunes candidate pairs below match weight -4.0. Run Predict & Cluster to score and cluster below -4.0."
              >
                <span className="inline-flex">{reclusterBtn}</span>
              </Tooltip>
            )}
            {hasClusters && !isRunning && <Button size="xs" variant="default" data-testid="view-clusters-btn" rightSection={<ArrowRight size={14} />} onClick={() => { useUIStore.getState().setActiveStage('outputs', 'clusters'); }}>View Clusters</Button>}
          </Group>
        </Group>
        <Group justify="space-between">
          <Group gap="sm">
            <Text size="xs" fw={600}><GlossaryTerm term="match_weight">Match weight</GlossaryTerm> cutoff threshold</Text>
            <Switch size="xs" label="Auto threshold" aria-label="Auto threshold" disabled={isLocked} checked={autoThreshold} onChange={(e) => { setAutoThreshold(e.currentTarget.checked); }} />
          </Group>
          <Group gap="xs"><Badge variant="light" ff="monospace" className="tabular-nums">{formatCutoffProb(threshold)} prob</Badge><NumberInput size="xs" w={95} min={-60} max={60} step={0.1} decimalScale={1} disabled={autoThreshold || isLocked} aria-label="Match weight cutoff threshold" value={threshold} onChange={(v) => { if (typeof v === 'number' && Number.isFinite(v)) updateThreshold(v); }} /></Group>
        </Group>
        <Slider min={threshold < -20 ? Math.max(-60, Math.floor(threshold)) : -20} max={threshold > 40 ? Math.min(60, Math.ceil(threshold)) : 40} step={0.1} disabled={autoThreshold || isLocked} value={threshold} onChange={updateThreshold} aria-label="Match weight slider" thumbLabel="Match weight slider" marks={SLIDER_MARKS} mb="md" />
        <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="xs">
          <Card withBorder padding="xs"><Text size="xs" c="dimmed">{estimates.isScored ? 'Candidate pairs above cutoff' : 'Blocked candidate pairs (pre-score)'}</Text><Text fw={700} ff="monospace" className="tabular-nums">{estimates.pairs.toLocaleString()} pairs</Text></Card>
          <Card withBorder padding="xs"><Text size="xs" c="dimmed">Multi-record clusters</Text><Text fw={700} ff="monospace" className="tabular-nums">{estimates.isScored ? `${estimates.clusters.toLocaleString()} clusters` : 'Run Predict first'}</Text></Card>
          <Card withBorder padding="xs"><Text size="xs" c="dimmed">Unlinked singletons</Text><Text fw={700} ff="monospace" className="tabular-nums">{estimates.isScored ? `${estimates.singletons.toLocaleString()} singletons` : 'Run Predict first'}</Text></Card>
        </SimpleGrid>
        <PreflightFeasibilityAlert info={preflightInfo} />
      </Stack>
    </Card>
  );
}
