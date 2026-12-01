import React, { useState, useEffect, useCallback, useRef } from 'react';
import { Activity, ArrowRight, Check, Cpu, Filter, GitMerge, History, Network, Play, RotateCcw, Sliders, Trash2 } from 'lucide-react';
import { Badge, Button, Card, Group, NumberInput, Progress, SegmentedControl, SimpleGrid, Slider, Stack, Switch, Tabs, Text, Title } from '@mantine/core';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { idleOpenapiQuery, waitForJob, withQueryKey } from '@/api/client';
import type { ModelVersionSummary as ApiModelVersionSummary } from '@/api/generated/model';
import { useEngine } from '@/context/EngineContext';
import { queryKeys } from '@/api/queryKeys';
import { clampSeed, useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { BlockingEditor } from '@/features/matching/BlockingEditor';
import { ComparisonBuilder } from '@/features/matching/ComparisonBuilder';
import { ModelDiffAndErrorsPanel } from '@/charts/ModelDiffAndErrorsPanel';
import { DiagnosticsChartsCard, PreflightFeasibilityAlert, TrainingOptionsPanel, type PreflightFeasibilityInfo, type TrainingOptions } from '@/features/matching/TrainingOptionsPanel';

const DEFAULT_TRAINING_OPTIONS: TrainingOptions = {
  kind: 'em', maxIterations: 25, recordSampleProportion: null, maxPairs: null, emConvergence: null,
  fixUProbabilities: true, estimateWithoutTermFrequencies: true, materializeTfTables: true, trainingRule: '', deterministicMatchingRules: '',
};

function buildTrainingRequestPayload(seed: number, options: TrainingOptions): Record<string, unknown> {
  const trainingRule = options.trainingRule.trim();
  const detRules = options.deterministicMatchingRules.split(/\r?\n/).map((r) => r.trim()).filter(Boolean);
  return {
    kind: options.kind,
    seed,
    max_iterations: options.maxIterations,
    fix_u_probabilities: options.fixUProbabilities,
    estimate_without_term_frequencies: options.estimateWithoutTermFrequencies,
    materialize_tf_tables: options.materializeTfTables,
    ...(options.recordSampleProportion !== null ? { record_sample_proportion: options.recordSampleProportion } : {}),
    ...(options.maxPairs !== null ? { max_pairs: options.maxPairs } : {}),
    ...(options.emConvergence !== null ? { em_convergence: options.emConvergence } : {}),
    ...(trainingRule ? { training_rule: trainingRule } : {}),
    ...(detRules.length > 0 ? { deterministic_matching_rules: detRules } : {}),
  };
}

interface ModelVersionSummary { version: number; trainingMode: string; f1Estimate?: number | undefined; isApplied: boolean; }
const SLIDER_MARKS = [-20, 0, 20, 40].map((v) => ({ value: v, label: v > 0 ? `+${v}` : String(v) }));
const roundThreshold = (v: number): number => Math.max(-60, Math.min(60, Number(v.toFixed(1)))) || 0;
const formatCutoffProb = (th: number): string => { const p = 1 / (1 + 2 ** -th); return p > 0.999 ? '>99.9%' : p < 0.001 ? '<0.1%' : `~${(p * 100).toFixed(1)}%`; };
const formatModelVer = (raw: string | number | null | undefined): string => `v${raw !== null && raw !== undefined ? String(raw).replace(/^v/i, '') || '1' : '1'}`;

const DEFAULT_PREFLIGHT: PreflightFeasibilityInfo = { isFeasible: true, warning: null, estimatedDiskBytes: 0, diskAvailableBytes: 0 };
const NO_PROJECT = '__none__';
let manualThresholdProject: string | null = null;
const manualThresholdListeners = new Set<() => void>();
const clearManualThreshold = (): void => {
  manualThresholdProject = null;
  manualThresholdListeners.forEach((fn) => fn());
};
useUIStore.subscribe((state, prev) => {
  const prevVer = prev.projectMetadata?.activeModelVersion;
  const nextVer = state.projectMetadata?.activeModelVersion;
  if (
    state.selectedProject !== prev.selectedProject ||
    (prevVer != null && nextVer != null && formatModelVer(nextVer) !== formatModelVer(prevVer)) ||
    (prev.projectMetadata?.isModelApplied === false && state.projectMetadata?.isModelApplied === true)
  ) {
    clearManualThreshold();
  }
});

function invalidateMatchingCaches(qc: ReturnType<typeof useQueryClient>): void {
  for (const queryKey of [queryKeys.training.all, queryKeys.charts.all, queryKeys.dashboard.all, queryKeys.outputs.all, queryKeys.predict.all]) {
    void qc.invalidateQueries({ queryKey });
  }
}

export function TrainingPanel({ isActive = true, onModelApplied }: { isActive?: boolean | undefined; onModelApplied?: ((version: number) => void) | undefined }): React.JSX.Element {
  const { client } = useEngine();
  const queryClient = useQueryClient();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const storeSeed = useUIStore((s) => s.projectMetadata?.seed);
  const [fallbackSeedState, setFallbackSeedState] = useState<{ proj: string | null; seed: number }>({ proj: selectedProject, seed: 42 });
  const effectiveSeed = clampSeed(storeSeed ?? (fallbackSeedState.proj === selectedProject ? fallbackSeedState.seed : 42));
  const [isTraining, setIsTraining] = useState(false);
  const [applyingVer, setApplyingVer] = useState<number | null>(null);
  const [rollingBackVer, setRollingBackVer] = useState<number | null>(null);
  const [deletingVer, setDeletingVer] = useState<number | null>(null);
  const [models, setModels] = useState<ModelVersionSummary[]>([]);
  const [trainingOptions, setTrainingOptions] = useState<TrainingOptions>(DEFAULT_TRAINING_OPTIONS);
  const jobIdRef = useRef<string | null>(null), runningRef = useRef(false), applyingRef = useRef(false), rollingBackRef = useRef(false), deletingRef = useRef(false), mountedRef = useRef(true), onAppliedRef = useRef(onModelApplied);
  const projectRef = useRef(selectedProject), projectSeqRef = useRef(0), runSeqRef = useRef(0), modelsSeqRef = useRef(0), seedHydratedRef = useRef(false);
  const seedPromiseRef = useRef<Promise<{ seed?: number | null } | null> | null>(null);
  projectRef.current = selectedProject;
  onAppliedRef.current = onModelApplied;
  const jobPercentage = useJobProgressStore((s) => s.percentage);
  const jobStep = useJobProgressStore((s) => s.step);

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; runningRef.current = false; applyingRef.current = false; rollingBackRef.current = false; deletingRef.current = false; projectSeqRef.current += 1; runSeqRef.current += 1; modelsSeqRef.current += 1; };
  }, []);
  useEffect(() => {
    projectSeqRef.current += 1;
    runSeqRef.current += 1;
    modelsSeqRef.current += 1;
    jobIdRef.current = null;
    runningRef.current = false;
    applyingRef.current = false;
    rollingBackRef.current = false;
    deletingRef.current = false;
    setIsTraining(false);
    setApplyingVer(null);
    setRollingBackVer(null);
    setDeletingVer(null);
    setModels([]);
    seedHydratedRef.current = false;
    seedPromiseRef.current = null;
    setTrainingOptions(DEFAULT_TRAINING_OPTIONS);
  }, [selectedProject]);

  const hydrateSeed = useCallback(async (): Promise<number> => {
    const existing = useUIStore.getState().projectMetadata?.seed;
    if (!client || existing !== undefined || seedHydratedRef.current) return clampSeed(existing ?? effectiveSeed);
    const reqProject = projectRef.current, projSeq = projectSeqRef.current;
    const req = seedPromiseRef.current ?? client.get<{ seed?: number | null }>('/api/v1/projects/config').catch(() => null);
    seedPromiseRef.current = req;
    const cfg = await req;
    if (seedPromiseRef.current === req) seedPromiseRef.current = null;
    if (!mountedRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq) return effectiveSeed;
    seedHydratedRef.current = true;
    const latest = useUIStore.getState().projectMetadata?.seed;
    if (latest !== undefined) return clampSeed(latest);
    if (typeof cfg?.seed !== 'number' || !Number.isFinite(cfg.seed)) return effectiveSeed;
    const hydrated = clampSeed(cfg.seed);
    setFallbackSeedState({ proj: reqProject, seed: hydrated });
    useUIStore.getState().updateProjectMetadata({ seed: hydrated });
    return hydrated;
  }, [client, effectiveSeed]);

  useEffect(() => { if (isActive && storeSeed === undefined) void hydrateSeed(); }, [hydrateSeed, isActive, selectedProject, storeSeed]);

  const loadModels = useCallback((syncThreshold = false) => {
    if (!client || !mountedRef.current) return;
    const reqProject = projectRef.current, projSeq = projectSeqRef.current, modSeq = ++modelsSeqRef.current;
    const isStale = () => !mountedRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq || modelsSeqRef.current !== modSeq;
    client.get<{ rows?: Array<Partial<ApiModelVersionSummary> & { version?: string | number }> }>('/api/v1/training/models')
      .then((res) => {
        if (isStale() || !Array.isArray(res?.rows)) return;
        let activeTw: number | undefined;
        const mapped: ModelVersionSummary[] = res.rows.map((m, idx) => {
          const ver = typeof m.version === 'number' ? m.version : typeof m.version === 'string' ? parseInt(m.version.replace(/^v/i, ''), 10) || idx + 1 : idx + 1;
          const f1 = m.metrics?.f1;
          if (m.applied && typeof m.threshold_weight === 'number' && Number.isFinite(m.threshold_weight)) activeTw = roundThreshold(m.threshold_weight);
          return { version: ver, trainingMode: typeof m.kind === 'string' && m.kind ? m.kind : 'EM Training', ...(typeof f1 === 'number' && Number(m.label_count) > 0 ? { f1Estimate: f1 } : {}), isApplied: Boolean(m.applied) };
        });
        setModels(mapped);
        const active = mapped.find((m) => m.isApplied);
        const curMetaTw = useUIStore.getState().projectMetadata?.decisionThreshold;
        if (active && (syncThreshold || (manualThresholdProject === null && curMetaTw === undefined))) {
          const resolvedTw = activeTw ?? (typeof curMetaTw === 'number' && Number.isFinite(curMetaTw) ? roundThreshold(curMetaTw) : 2.4);
          useUIStore.getState().updateProjectMetadata({ decisionThreshold: resolvedTw });
          if (syncThreshold) clearManualThreshold();
        }
        if (active) onAppliedRef.current?.(active.version);
      })
      .catch((err: unknown) => {
        if (!isStale()) showToast.error(`Failed to load model history: ${err instanceof Error ? err.message : String(err)}`);
      });
  }, [client]);

  useEffect(() => { if (isActive) loadModels(); }, [isActive, loadModels, selectedProject]);

  const runTrainingPipeline = useCallback(async () => {
    if (!client || runningRef.current || applyingRef.current || rollingBackRef.current || deletingRef.current || jobIdRef.current) return;
    const reqProject = projectRef.current, projSeq = projectSeqRef.current, runSeq = ++runSeqRef.current;
    const trainedKind = trainingOptions.kind;
    runningRef.current = true;
    const isStale = () => !mountedRef.current || !runningRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq || runSeqRef.current !== runSeq;
    setIsTraining(true);
    try {
      const cleanSeed = await hydrateSeed();
      if (isStale()) return;
      const res = await client.post<{ job_id: string }>('/api/v1/training/run', buildTrainingRequestPayload(cleanSeed, trainingOptions));
      if (isStale()) return;
      jobIdRef.current = res.job_id;
      useJobProgressStore.getState().updateProgress({ jobId: res.job_id, progress: 0, status: 'queued' });
      await waitForJob(client, res.job_id, () => isStale() || jobIdRef.current !== res.job_id);
      if (isStale() || jobIdRef.current !== res.job_id) return;
      jobIdRef.current = null; runningRef.current = false; setIsTraining(false);
      clearManualThreshold();
      markDownstreamStale('train', 'Model retrained');
      useUIStore.getState().updateProjectMetadata({ hasModel: true });
      invalidateMatchingCaches(queryClient);
      const doneToast = trainedKind === 'u' ? 'U-probability estimation complete.' : trainedKind === 'prior' ? 'Prior match probability estimation complete.' : 'EM parameter training complete.';
      showToast.success(doneToast); loadModels(true);
    } catch (err: unknown) {
      if (isStale()) return;
      jobIdRef.current = null; runningRef.current = false; setIsTraining(false);
      showToast.error(`Training failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [client, hydrateSeed, loadModels, queryClient, trainingOptions]);

  const pendingAction = useUIStore((s) => s.pendingAction);
  useEffect(() => {
    if (!isActive || !client || pendingAction !== 'training' || isTraining || runningRef.current || applyingRef.current || rollingBackRef.current || deletingRef.current) return;
    useUIStore.getState().setPendingAction(null); void runTrainingPipeline();
  }, [applyingVer, client, deletingVer, isActive, isTraining, pendingAction, rollingBackVer, runTrainingPipeline]);

  const handleApply = async (ver: number) => {
    if (!client || applyingRef.current || rollingBackRef.current || deletingRef.current || runningRef.current) return;
    const reqProject = projectRef.current, projSeq = projectSeqRef.current, runSeq = ++runSeqRef.current;
    applyingRef.current = true;
    setApplyingVer(ver);
    const isStale = () => !mountedRef.current || !applyingRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq || runSeqRef.current !== runSeq;
    try {
      const res = await client.post<{ threshold_weight?: number | null }>(`/api/v1/training/models/v${ver}/apply`);
      if (isStale()) return;
      modelsSeqRef.current += 1;
      applyingRef.current = false; setApplyingVer(null);
      const curTw = useUIStore.getState().projectMetadata?.decisionThreshold;
      const nextTw = typeof res?.threshold_weight === 'number' && Number.isFinite(res.threshold_weight) ? roundThreshold(res.threshold_weight) : (typeof curTw === 'number' && Number.isFinite(curTw) ? roundThreshold(curTw) : 2.4);
      useUIStore.getState().updateProjectMetadata({ hasModel: true, activeModelVersion: ver, isModelApplied: true, decisionThreshold: nextTw });
      clearManualThreshold();
      setModels((prev) => prev.map((m) => ({ ...m, isApplied: m.version === ver })));
      markDownstreamStale('train', `Model version v${ver} applied`);
      invalidateMatchingCaches(queryClient);
      showToast.success(`Applied model version v${ver}.`); onAppliedRef.current?.(ver);
    } catch (err: unknown) {
      if (isStale()) return;
      applyingRef.current = false; setApplyingVer(null);
      showToast.error(`Apply failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleRollback = async (ver: number) => {
    if (!client || rollingBackRef.current || applyingRef.current || deletingRef.current || runningRef.current) return;
    const reqProject = projectRef.current, projSeq = projectSeqRef.current, runSeq = ++runSeqRef.current;
    rollingBackRef.current = true;
    setRollingBackVer(ver);
    const isStale = () => !mountedRef.current || !rollingBackRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq || runSeqRef.current !== runSeq;
    try {
      const res = await client.post<{ threshold_weight?: number | null }>(`/api/v1/training/models/v${ver}/rollback`);
      if (isStale()) return;
      modelsSeqRef.current += 1;
      rollingBackRef.current = false; setRollingBackVer(null);
      if (typeof res?.threshold_weight === 'number' && Number.isFinite(res.threshold_weight)) {
        useUIStore.getState().updateProjectMetadata({ decisionThreshold: roundThreshold(res.threshold_weight) });
      }
      clearManualThreshold();
      setModels((prev) => prev.map((m) => ({ ...m, isApplied: m.version === ver })));
      markDownstreamStale('train', `Model rolled back to version v${ver}`);
      invalidateMatchingCaches(queryClient);
      showToast.success(`Rolled back active model to version v${ver}.`); onAppliedRef.current?.(ver);
    } catch (err: unknown) {
      if (isStale()) return;
      rollingBackRef.current = false; setRollingBackVer(null);
      showToast.error(`Rollback failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleDelete = async (ver: number) => {
    if (!client || deletingRef.current || applyingRef.current || rollingBackRef.current || runningRef.current) return;
    const reqProject = projectRef.current, projSeq = projectSeqRef.current, runSeq = ++runSeqRef.current;
    deletingRef.current = true;
    setDeletingVer(ver);
    const isStale = () => !mountedRef.current || !deletingRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq || runSeqRef.current !== runSeq;
    try {
      await client.del(`/api/v1/training/models/v${ver}`);
      if (isStale()) return;
      modelsSeqRef.current += 1;
      deletingRef.current = false; setDeletingVer(null);
      setModels((prev) => prev.filter((m) => m.version !== ver));
      invalidateMatchingCaches(queryClient);
      showToast.success(`Deleted model version v${ver}.`);
      loadModels();
    } catch (err: unknown) {
      if (isStale()) return;
      deletingRef.current = false; setDeletingVer(null);
      showToast.error(`Delete failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const actionBusy = isTraining || applyingVer !== null || rollingBackVer !== null || deletingVer !== null;
  const activeAppliedVer = models.find((x) => x.isApplied)?.version ?? 0;

  return (
    <Card withBorder radius="md" padding="md">
      <Stack gap="sm">
        <Group justify="space-between" align="flex-start">
          <div><Group gap="xs"><Cpu size={16} className="text-primary" aria-hidden="true" /><Title order={2} fz={18} lh="28px" fw={600}>Splink 5 Training Supervisor</Title></Group><Text size="xs" c="dimmed">Guided Fellegi-Sunter parameter training</Text></div>
          <Badge variant="light" ff="monospace" className="tabular-nums">UK RAP · Seed #{String(effectiveSeed)}</Badge>
        </Group>
        <TrainingOptionsPanel value={trainingOptions} onChange={setTrainingOptions} disabled={actionBusy} />
        {isTraining ? (
          <Stack gap={4}>
            <Group justify="space-between"><Text size="xs" fw={600}>Training progress</Text><Text size="xs" ff="monospace" className="tabular-nums">{jobPercentage}%</Text></Group>
            <Progress value={jobPercentage} size="sm" aria-label="Training progress" />
            <Text size="xs" ff="monospace" c="dimmed">{jobStep || 'Running parameter estimation...'}</Text>
          </Stack>
        ) : (
          <Group justify="space-between">
            <Text size="xs" c="dimmed">Estimates m and u comparison probabilities from blocking passes</Text>
            <Button size="xs" data-testid="start-training-btn" disabled={applyingVer !== null || rollingBackVer !== null || deletingVer !== null} leftSection={<Play size={14} />} onClick={() => { void runTrainingPipeline(); }}>Train New Version</Button>
          </Group>
        )}
        <Group gap="xs"><History size={14} aria-hidden="true" /><Text size="xs" fw={600} c="dimmed">Model version history &amp; rollback</Text></Group>
        {models.length > 0 ? (
          <Stack gap={4}>
            {models.map((m) => (
              <Card key={m.version} withBorder padding="xs" radius="sm">
                <Group justify="space-between">
                  <Group gap="xs"><Text size="xs" ff="monospace" fw={700} className="tabular-nums">v{m.version}</Text>{m.isApplied ? <Badge size="xs" color="teal">Active</Badge> : null}<Text size="xs" c="dimmed">{m.trainingMode}</Text></Group>
                  <Group gap="xs">
                    {m.f1Estimate !== undefined ? <Text size="xs" ff="monospace" c="dimmed" className="tabular-nums">F1: {m.f1Estimate.toFixed(3)}</Text> : null}
                    {!m.isApplied ? (
                      <>
                        {m.version > activeAppliedVer ? (
                          <Button size="compact-xs" variant="light" data-testid={`apply-stage2-model-v${m.version}-btn`} disabled={actionBusy} leftSection={<Check size={12} />} onClick={() => { void handleApply(m.version); }}>Apply</Button>
                        ) : (
                          <Button size="compact-xs" variant="subtle" disabled={actionBusy} leftSection={<RotateCcw size={12} />} onClick={() => { void handleRollback(m.version); }}>Rollback</Button>
                        )}
                        <Button size="compact-xs" variant="subtle" color="red" disabled={actionBusy} leftSection={<Trash2 size={12} />} onClick={() => { void handleDelete(m.version); }}>Delete</Button>
                      </>
                    ) : null}
                  </Group>
                </Group>
              </Card>
            ))}
          </Stack>
        ) : <Text size="xs" c="dimmed" ta="center" py="sm">No model versions recorded yet. Train a new version to establish linkage parameters.</Text>}
      </Stack>
    </Card>
  );
}

export function PredictClusterSlider({ isActive = true, onRunPredict }: { isActive?: boolean | undefined; onRunPredict?: ((threshold: number) => void) | undefined }): React.JSX.Element {
  const { client } = useEngine();
  const queryClient = useQueryClient();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const activeModelVersion = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const linkMode = useUIStore((s) => s.projectMetadata?.linkMode);
  const hasClusters = useUIStore((s) => Boolean(s.projectMetadata?.hasClusters));
  const storedThreshold = useUIStore((s) => s.projectMetadata?.decisionThreshold);
  const [threshold, setThreshold] = useState<number>(typeof storedThreshold === 'number' && Number.isFinite(storedThreshold) ? roundThreshold(storedThreshold) : 2.4);
  const [clusterMethod, setClusterMethod] = useState<'connected_components' | 'single_best_links'>(linkMode === 'link_only' ? 'single_best_links' : 'connected_components');
  const [tiesMethod, setTiesMethod] = useState<'lowest_id' | 'drop' | 'highest_weight' | 'random'>('lowest_id');
  const [autoThreshold, setAutoThreshold] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [estimates, setEstimates] = useState({ pairs: 0, clusters: 0, singletons: 0, isScored: true });
  const [preflightInfo, setPreflightInfo] = useState<PreflightFeasibilityInfo>(DEFAULT_PREFLIGHT);
  const [statsVer, setStatsVer] = useState(0);
  const runningRef = useRef(false), mountedRef = useRef(true);
  const projectRef = useRef(selectedProject), prevProjectRef = useRef(selectedProject), projectSeqRef = useRef(0), runSeqRef = useRef(0);
  const thresholdRef = useRef(threshold), autoThresholdRef = useRef(autoThreshold), onRunRef = useRef(onRunPredict);
  const touchedRef = useRef<boolean>(manualThresholdProject === (selectedProject ?? NO_PROJECT));
  projectRef.current = selectedProject;
  thresholdRef.current = threshold;
  autoThresholdRef.current = autoThreshold;
  onRunRef.current = onRunPredict;

  useEffect(() => { setClusterMethod(linkMode === 'link_only' ? 'single_best_links' : 'connected_components'); }, [linkMode]);
  useEffect(() => {
    const onClear = () => {
      touchedRef.current = false;
      const next = useUIStore.getState().projectMetadata?.decisionThreshold;
      if (!runningRef.current) {
        const clean = typeof next === 'number' && Number.isFinite(next) ? roundThreshold(next) : 2.4;
        thresholdRef.current = clean;
        setThreshold(clean);
      }
    };
    manualThresholdListeners.add(onClear);
    return () => { manualThresholdListeners.delete(onClear); };
  }, []);
  useEffect(() => {
    if (
      !touchedRef.current &&
      !runningRef.current &&
      typeof storedThreshold === 'number' &&
      Number.isFinite(storedThreshold)
    ) {
      const clean = roundThreshold(storedThreshold);
      thresholdRef.current = clean;
      setThreshold(clean);
    }
  }, [storedThreshold]);
  useEffect(() => {
    if (prevProjectRef.current === selectedProject) return;
    prevProjectRef.current = selectedProject;
    projectSeqRef.current += 1;
    runSeqRef.current += 1;
    const meta = useUIStore.getState().projectMetadata;
    runningRef.current = false;
    setIsRunning(false);
    const nextThreshold = typeof meta?.decisionThreshold === 'number' && Number.isFinite(meta.decisionThreshold) ? roundThreshold(meta.decisionThreshold) : 2.4;
    thresholdRef.current = nextThreshold;
    setThreshold(nextThreshold);
    touchedRef.current = manualThresholdProject === (selectedProject ?? NO_PROJECT);
    setClusterMethod(meta?.linkMode === 'link_only' ? 'single_best_links' : 'connected_components');
    setTiesMethod('lowest_id');
    setAutoThreshold(false);
    autoThresholdRef.current = false;
    setEstimates({ pairs: 0, clusters: 0, singletons: 0, isScored: true });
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
            setPreflightInfo({
              isFeasible: res.is_feasible !== false,
              warning: typeof res.warning === 'string' && res.warning.trim() ? res.warning.trim() : null,
              estimatedDiskBytes: typeof res.estimated_disk_bytes === 'number' ? res.estimated_disk_bytes : 0,
              diskAvailableBytes: typeof res.disk_available_bytes === 'number' ? res.disk_available_bytes : 0,
            });
          }
        })
        .catch(() => { if (!isStale()) { setEstimates({ pairs: 0, clusters: 0, singletons: 0, isScored: true }); setPreflightInfo(DEFAULT_PREFLIGHT); } });
    }, 200);
    return () => { clearTimeout(timer); ctrl.abort(); };
  }, [client, isActive, threshold, statsVer, selectedProject, activeModelVersion]);

  const handleRun = useCallback(async () => {
    if (!client || runningRef.current) return;
    const reqProject = projectRef.current, projSeq = projectSeqRef.current, runSeq = ++runSeqRef.current;
    const isStale = () => !mountedRef.current || !runningRef.current || projectRef.current !== reqProject || projectSeqRef.current !== projSeq || runSeqRef.current !== runSeq;
    let predJobId: string | null = null;
    let clustJobId: string | null = null;
    setIsRunning(true); runningRef.current = true;
    const modelVer = formatModelVer(useUIStore.getState().projectMetadata?.activeModelVersion);
    try {
      const pred = await client.post<{ job_id: string }>('/api/v1/predict', { model_version: modelVer, mode: 'full', threshold_match_weight: thresholdRef.current });
      if (isStale()) return;
      predJobId = pred.job_id;
      useJobProgressStore.getState().updateProgress({ jobId: pred.job_id, progress: 0, status: 'queued' });
      await waitForJob(client, pred.job_id, isStale);
      if (isStale()) return;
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
            clearManualThreshold();
          }
        } catch {
          if (isStale()) return;
        }
      }
      setIsRunning(false); runningRef.current = false;
      setStatsVer((v) => v + 1);
      invalidateMatchingCaches(queryClient);
      useUIStore.getState().updateProjectMetadata({ hasPredictions: true, hasClusters: true, decisionThreshold: finalThreshold });
      useUIStore.getState().setStageStatus('matching', 'done');
      if (useUIStore.getState().isStageUnlocked('outputs')) useUIStore.getState().setStageStatus('outputs', 'ready');
      onRunRef.current?.(finalThreshold); showToast.success('Pairwise scoring and clustering complete.');
    } catch (err: unknown) {
      if (isStale()) return;
      for (const id of [clustJobId, predJobId]) if (id) void client.post(`/api/v1/jobs/${id}/cancel`).catch(() => {});
      setIsRunning(false); runningRef.current = false;
      showToast.error(`Predict & Cluster failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [client, clusterMethod, queryClient, tiesMethod]);

  const pendingAction = useUIStore((s) => s.pendingAction);
  useEffect(() => {
    if (!client || pendingAction !== 'predict' || isRunning || runningRef.current) return;
    useUIStore.getState().setPendingAction(null); void handleRun();
  }, [client, handleRun, isRunning, pendingAction]);

  const updateThreshold = (val: number) => {
    const clean = roundThreshold(val);
    manualThresholdProject = projectRef.current ?? NO_PROJECT;
    thresholdRef.current = clean;
    touchedRef.current = true;
    setThreshold(clean); useUIStore.getState().updateProjectMetadata({ decisionThreshold: clean });
  };

  return (
    <Card withBorder radius="md" padding="md">
      <Stack gap="sm">
        <Group justify="space-between" align="flex-start" wrap="wrap" gap="xs">
          <div><Group gap="xs"><Network size={16} className="text-primary" aria-hidden="true" /><Title order={2} fz={18} lh="28px" fw={600}>Predict &amp; graph clustering</Title></Group><Text size="xs" c="dimmed">Score candidate pairs and group linked records into entity clusters.</Text></div>
          <Group gap="xs" wrap="wrap">
            <SegmentedControl size="xs" aria-label="Clustering mode" value={clusterMethod} onChange={(v) => { setClusterMethod(v as 'connected_components' | 'single_best_links'); }} data={[{ value: 'connected_components', label: 'One-to-Many' }, { value: 'single_best_links', label: 'One-to-One' }]} />
            {clusterMethod === 'single_best_links' ? <SegmentedControl size="xs" aria-label="Tie-breaking method" value={tiesMethod} onChange={(v) => { setTiesMethod(v as 'lowest_id' | 'drop' | 'highest_weight' | 'random'); }} data={[{ value: 'lowest_id', label: 'Lowest ID' }, { value: 'drop', label: 'Drop' }, { value: 'highest_weight', label: 'Highest Weight' }, { value: 'random', label: 'Random' }]} /> : null}
            <Button size="xs" data-testid="run-predict-btn" disabled={isRunning} leftSection={<Play size={14} />} onClick={() => { void handleRun(); }}>{isRunning ? 'Scoring & Clustering...' : 'Run Predict & Cluster'}</Button>
            {hasClusters && !isRunning && <Button size="xs" variant="default" data-testid="view-clusters-btn" rightSection={<ArrowRight size={14} />} onClick={() => { useUIStore.getState().setActiveStage('outputs', 'clusters'); }}>View Clusters</Button>}
          </Group>
        </Group>
        <Group justify="space-between">
          <Group gap="sm">
            <Text size="xs" fw={600}><GlossaryTerm term="match_weight">Match weight</GlossaryTerm> cutoff threshold</Text>
            <Switch size="xs" label="Auto threshold" aria-label="Auto threshold" checked={autoThreshold} onChange={(e) => { setAutoThreshold(e.currentTarget.checked); }} />
          </Group>
          <Group gap="xs"><Badge variant="light" ff="monospace" className="tabular-nums">{formatCutoffProb(threshold)} prob</Badge><NumberInput size="xs" w={95} min={-60} max={60} step={0.1} decimalScale={1} disabled={autoThreshold} aria-label="Match weight cutoff threshold" value={threshold} onChange={(v) => { if (typeof v === 'number' && Number.isFinite(v)) updateThreshold(v); }} /></Group>
        </Group>
        <Slider min={threshold < -20 ? Math.max(-60, Math.floor(threshold)) : -20} max={threshold > 40 ? Math.min(60, Math.ceil(threshold)) : 40} step={0.1} disabled={autoThreshold} value={threshold} onChange={updateThreshold} aria-label="Match weight slider" thumbLabel="Match weight slider" marks={SLIDER_MARKS} mb="md" />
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

export function MatchingView(): React.JSX.Element {
  const matchingSubStep = useUIStore((s) => s.activeSubStep.matching);
  const setActiveSubStep = useUIStore((s) => s.setActiveSubStep);
  const updateProjectMetadata = useUIStore((s) => s.updateProjectMetadata);
  const hasModel = useUIStore((s) => Boolean(s.projectMetadata?.hasModel));
  const metaHasPreds = useUIStore((s) => Boolean(s.projectMetadata?.hasPredictions));
  const metaHasClusters = useUIStore((s) => Boolean(s.projectMetadata?.hasClusters));
  const selectedProject = useUIStore((s) => s.selectedProject);
  const jobStatus = useJobProgressStore((s) => s.status);
  const activeJobStep = useJobProgressStore((s) => s.step);
  const activeJobKind = useJobStore((s) => {
    const id = s.activeJobId ?? s.recentJobIds[0];
    return id ? (s.jobs[id]?.kind ?? null) : null;
  });
  const { client } = useEngine();
  const q = client?.query ?? idleOpenapiQuery;

  const { data: predictStatus } = useQuery({ ...withQueryKey([...queryKeys.predict.status(), selectedProject], q.queryOptions('get', '/api/v1/predict/status')), enabled: Boolean(client), retry: false });
  const statusHasPreds = Boolean(predictStatus && ((predictStatus.scored_pairs_count ?? 0) > 0 || predictStatus.full_ready || predictStatus.pool_ready));
  const canDiagnostics = hasModel || metaHasPreds || statusHasPreds;
  const rawSub = matchingSubStep || 'blocking';
  const currentTab = rawSub === 'diagnostics' && !canDiagnostics ? 'predict' : rawSub;

  useEffect(() => {
    if (!predictStatus) return;
    const hasClusters = (predictStatus.clusters_count ?? 0) > 0;
    if ((statusHasPreds && !metaHasPreds) || (hasClusters && !metaHasClusters)) {
      updateProjectMetadata({ ...(statusHasPreds ? { hasPredictions: true } : {}), ...(hasClusters ? { hasClusters: true } : {}) });
    }
  }, [predictStatus, metaHasPreds, metaHasClusters, statusHasPreds, updateProjectMetadata]);

  const prevStatusRef = useRef(jobStatus);

  useEffect(() => {
    const prev = prevStatusRef.current;
    prevStatusRef.current = jobStatus;
    const tag = activeJobKind || activeJobStep;
    if (
      prev !== 'done' &&
      jobStatus === 'done' &&
      tag &&
      !/score_pool|incremental_match|match_incremental/i.test(tag)
    ) {
      if (/cluster|predict_full/i.test(tag)) {
        updateProjectMetadata({ hasPredictions: true, hasClusters: true });
        useUIStore.getState().setStageStatus('matching', 'done');
      } else if (/predict|score/i.test(tag)) {
        updateProjectMetadata({ hasPredictions: true });
      }
    }
  }, [jobStatus, activeJobKind, activeJobStep, updateProjectMetadata]);

  return (
    <Stack gap="md">
      <div className="pb-2 border-b border-border">
        <Group gap="xs"><GitMerge className="w-5 h-5 text-primary shrink-0" aria-hidden="true" /><Title order={1} fz={24} lh="32px" fw={600} className="text-foreground">Matching Rules &amp; Model Training</Title></Group>
        <Text size="xs" c="dimmed" mt={2}>Construct <GlossaryTerm term="blocking_rule">blocking rules</GlossaryTerm>, comparison levels, train Splink 5 models, and score clusters</Text>
      </div>
      <Tabs keepMounted={false} value={currentTab} onChange={(val) => { if (val) setActiveSubStep('matching', val); }}>
        <Tabs.List>
          <Tabs.Tab value="blocking" leftSection={<Filter size={14} aria-hidden="true" />}>Blocking Rules</Tabs.Tab>
          <Tabs.Tab value="comparisons" leftSection={<Sliders size={14} aria-hidden="true" />}>Comparison Levels</Tabs.Tab>
          <Tabs.Tab value="training" leftSection={<Cpu size={14} aria-hidden="true" />}>Training</Tabs.Tab>
          <Tabs.Tab value="predict" leftSection={<Network size={14} aria-hidden="true" />}>Predict &amp; Cluster</Tabs.Tab>
          <Tabs.Tab value="diagnostics" disabled={!canDiagnostics} leftSection={<Activity size={14} aria-hidden="true" />}>{canDiagnostics ? 'Diagnostics' : 'Diagnostics (Train or Predict first)'}</Tabs.Tab>
        </Tabs.List>
        <Tabs.Panel value="blocking" pt="sm"><BlockingEditor /></Tabs.Panel>
        <Tabs.Panel value="comparisons" pt="sm"><ComparisonBuilder /></Tabs.Panel>
        <Tabs.Panel value="training" pt="sm" keepMounted><TrainingPanel isActive={currentTab === 'training'} onModelApplied={(ver) => { updateProjectMetadata({ hasModel: true, activeModelVersion: ver, isModelApplied: true }); }} /></Tabs.Panel>
        <Tabs.Panel value="predict" pt="sm" keepMounted><PredictClusterSlider isActive={currentTab === 'predict'} onRunPredict={(th) => { updateProjectMetadata({ hasPredictions: true, hasClusters: true, decisionThreshold: th }); useUIStore.getState().setStageStatus('matching', 'done'); }} /></Tabs.Panel>
        <Tabs.Panel value="diagnostics" pt="sm">
          <Stack gap="md">
            <Title order={2} className="sr-only">Model diagnostics</Title>
            <DiagnosticsChartsCard />
            <ModelDiffAndErrorsPanel />
          </Stack>
        </Tabs.Panel>
      </Tabs>
    </Stack>
  );
}
