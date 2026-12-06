import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Check, Cpu, History, Play, RotateCcw, Trash2 } from 'lucide-react';
import { Badge, Button, Card, Group, Progress, Stack, Text, Title } from '@mantine/core';
import { useQueryClient } from '@tanstack/react-query';
import { unwrap, waitForJob } from '@/api/client';
import {
  activateModelApiV1TrainingModelsVersionApplyPost,
  deleteModelApiV1TrainingModelsVersionDelete,
  getProjectConfigApiV1ProjectsConfigGet,
  listModelsApiV1TrainingModelsGet,
  rollbackModelApiV1TrainingModelsVersionRollbackPost,
  submitTrainingApiV1TrainingRunPost,
} from '@/api/generated/endpoints';
import type { ModelVersionSummary as ApiModelVersionSummary } from '@/api/generated/model';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { clampSeed, invalidateMatchingCaches, useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { markDownstreamStale } from '@/lib/columnUtils';
import { roundThreshold } from '@/lib/format';
import { showToast } from '@/lib/toast';
import {
  DEFAULT_TRAINING_OPTIONS,
  TrainingOptionsPanel,
  type TrainingOptions
} from '@/features/matching/TrainingOptionsPanel';

interface ModelVersionSummary {
  version: number;
  trainingMode: string;
  f1Estimate?: number |
  undefined;
  isApplied: boolean;
}

function buildTrainingRequestPayload(seed: number, options: TrainingOptions): Record<string, unknown> {
  const trainingRule = options.trainingRule.trim();
  const detRules = options.deterministicMatchingRules.split(/\r?\n/).map((r) => r.trim()).filter(Boolean);
  return {
    kind: options.kind, seed, max_iterations: options.maxIterations,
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

export interface TrainingPanelProps {
  isActive?: boolean | undefined;
  onModelApplied?: ((version: number) => void) | undefined;
}

export function TrainingPanel({ isActive = true, onModelApplied }: TrainingPanelProps): React.JSX.Element {
  const { client } = useEngine();
  const queryClient = useQueryClient();
  const storeSeed = useUIStore((s) => s.projectMetadata?.seed);
  const [isTraining, setIsTraining] = useState(false);
  const [applyingVer, setApplyingVer] = useState<number | null>(null);
  const [rollingBackVer, setRollingBackVer] = useState<number | null>(null);
  const [deletingVer, setDeletingVer] = useState<number | null>(null);
  const [models, setModels] = useState<ModelVersionSummary[]>([]);
  const [trainingOptions, setTrainingOptions] = useState<TrainingOptions>(DEFAULT_TRAINING_OPTIONS);
  const jobIdRef = useRef<string | null>(null);
  const runningRef = useRef(false);
  const applyingRef = useRef(false);
  const rollingBackRef = useRef(false);
  const deletingRef = useRef(false);
  const onAppliedRef = useRef(onModelApplied);
  const runSeqRef = useRef(0);
  const modelsSeqRef = useRef(0);
  const seedHydratedRef = useRef(false);
  const seedPromiseRef = useRef<Promise<{ seed?: number | null } | null> | null>(null);
  onAppliedRef.current = onModelApplied;
  const jobPercentage = useJobProgressStore((s) => s.percentage);
  const jobStep = useJobProgressStore((s) => s.step);

  const { selectedProject, projectRef, mountedRef, captureGuard } = useProjectGuard(() => {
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
  });

  const [fallbackSeedState, setFallbackSeedState] = useState<{
    proj: string |
    null;
    seed: number
  }>({
    proj: selectedProject,
    seed: 42
  });
  const effectiveSeed = clampSeed(storeSeed ??
    (fallbackSeedState.proj === selectedProject
      ? fallbackSeedState.seed
      : 42));

  useEffect(() => () => {
    runningRef.current = false;
    applyingRef.current = false;
    rollingBackRef.current = false;
    deletingRef.current = false;
    runSeqRef.current += 1;
    modelsSeqRef.current += 1;
  }, []);

  const hydrateSeed = useCallback(async (): Promise<number> => {
    const existing = useUIStore.getState().projectMetadata?.seed;
    if (!client || existing !== undefined || seedHydratedRef.current) return clampSeed(existing ?? effectiveSeed);
    const reqProject = projectRef.current;
    const isProjectStale = captureGuard();
    const req = seedPromiseRef.current ??
      getProjectConfigApiV1ProjectsConfigGet({ client }).then(unwrap).catch(() => null);
    seedPromiseRef.current = req;
    const cfg = await req;
    if (seedPromiseRef.current === req) seedPromiseRef.current = null;
    if (isProjectStale()) return effectiveSeed;
    seedHydratedRef.current = true;
    const latest = useUIStore.getState().projectMetadata?.seed;
    if (latest !== undefined) return clampSeed(latest);
    if (typeof cfg?.seed !== 'number' || !Number.isFinite(cfg.seed)) return effectiveSeed;
    const hydrated = clampSeed(cfg.seed);
    setFallbackSeedState({ proj: reqProject, seed: hydrated });
    useUIStore.getState().updateProjectMetadata({ seed: hydrated });
    return hydrated;
  }, [captureGuard, client, effectiveSeed, projectRef]);

  useEffect(
    () => {
      if (isActive &&
        storeSeed === undefined)
        void hydrateSeed();
    },
    [
      hydrateSeed,
      isActive,
      selectedProject,
      storeSeed
    ]
  );

  const loadModels = useCallback((syncThreshold = false) => {
    if (!client || !mountedRef.current) return;
    const isProjectStale = captureGuard();
    const modSeq = ++modelsSeqRef.current;
    const isStale = () => isProjectStale() || modelsSeqRef.current !== modSeq;
    listModelsApiV1TrainingModelsGet(undefined, { client })
      .then((resp) => {
        const res = unwrap(resp) as { rows?: Array<Partial<ApiModelVersionSummary> & { version?: string | number }> };
        if (isStale() || !Array.isArray(res?.rows)) return;
        let activeTw: number | undefined;
        const mapped: ModelVersionSummary[] = res.rows.map((m, idx) => {
          const ver = typeof m.version === 'number'
            ? m.version
            : typeof m.version === 'string'
              ? parseInt(
                m.version.replace(
                  /^v/i,
                  ''
                ),
                10
              ) ||
              idx + 1
              : idx + 1;
          const f1 = m.metrics?.f1;
          if (m.applied &&
            typeof m.threshold_weight === 'number' &&
            Number.isFinite(m.threshold_weight))
            activeTw = roundThreshold(m.threshold_weight);
          return {
            version: ver,
            trainingMode: typeof m.kind === 'string' &&
              m.kind
              ? m.kind
              : 'EM Training',
            ...(typeof f1 === 'number' &&
              Number(m.label_count) > 0
              ? { f1Estimate: f1 }
              : {}),
            isApplied: Boolean(m.applied)
          };
        });
        setModels(mapped);
        const active = mapped.find((m) => m.isApplied);
        const curMetaTw = useUIStore.getState().projectMetadata?.decisionThreshold;
        if (active &&
          (syncThreshold ||
            (useUIStore.getState().manualThresholdProject === null &&
              curMetaTw === undefined))) {
          const resolvedTw = activeTw ??
            (typeof curMetaTw === 'number' &&
              Number.isFinite(curMetaTw)
              ? roundThreshold(curMetaTw)
              : 2.4);
          useUIStore.getState().updateProjectMetadata({ decisionThreshold: resolvedTw });
          if (syncThreshold) useUIStore.getState().setManualThresholdProject(null);
        }
        if (active) onAppliedRef.current?.(active.version);
      })
      .catch((err: unknown) => {
        if (!isStale()) showToast.problem('Failed to load model history', err);
      });
  }, [captureGuard, client, mountedRef]);

  useEffect(() => { if (isActive) loadModels(); }, [isActive, loadModels, selectedProject]);

  const runTrainingPipeline = useCallback(async () => {
    if (!client ||
      runningRef.current ||
      applyingRef.current ||
      rollingBackRef.current ||
      deletingRef.current ||
      jobIdRef.current)
      return;
    const isProjectStale = captureGuard();
    const runSeq = ++runSeqRef.current;
    const trainedKind = trainingOptions.kind;
    runningRef.current = true;
    const isStale = () => !runningRef.current || isProjectStale() || runSeqRef.current !== runSeq;
    setIsTraining(true);
    try {
      const cleanSeed = await hydrateSeed();
      if (isStale()) return;
      const res = unwrap(await submitTrainingApiV1TrainingRunPost(
        buildTrainingRequestPayload(
          cleanSeed,
          trainingOptions
        ),
        { client }
      ));
      if (isStale()) return;
      jobIdRef.current = res.job_id;
      useJobProgressStore.getState().updateProgress({ jobId: res.job_id, progress: 0, status: 'queued' });
      await waitForJob(client, res.job_id, () => isStale() || jobIdRef.current !== res.job_id);
      if (isStale() || jobIdRef.current !== res.job_id) return;
      jobIdRef.current = null;
      runningRef.current = false;
      setIsTraining(false);
      useUIStore.getState().setManualThresholdProject(null);
      markDownstreamStale('train', 'Model retrained');
      useUIStore.getState().updateProjectMetadata({ hasModel: true });
      invalidateMatchingCaches(queryClient);
      const doneToast = trainedKind === 'u'
        ? 'U-probability estimation complete.'
        : trainedKind === 'prior'
          ? 'Prior match probability estimation complete.'
          : 'EM parameter training complete.';
      showToast.success(doneToast);
      loadModels(true);
    } catch (err: unknown) {
      if (isStale()) return;
      jobIdRef.current = null; runningRef.current = false; setIsTraining(false);
      showToast.problem('Training failed', err);
    }
  }, [captureGuard, client, hydrateSeed, loadModels, queryClient, trainingOptions]);

  const pendingAction = useUIStore((s) => s.pendingAction);
  useEffect(() => {
    if (!isActive ||
      !client ||
      pendingAction !== 'training' ||
      isTraining ||
      runningRef.current ||
      applyingRef.current ||
      rollingBackRef.current ||
      deletingRef.current)
      return;
    useUIStore.getState().setPendingAction(null);
    void runTrainingPipeline();
  }, [applyingVer, client, deletingVer, isActive, isTraining, pendingAction, rollingBackVer, runTrainingPipeline]);

  const handleApply = async (ver: number) => {
    if (!client || applyingRef.current || rollingBackRef.current || deletingRef.current || runningRef.current) return;
    const isProjectStale = captureGuard();
    const runSeq = ++runSeqRef.current;
    applyingRef.current = true;
    setApplyingVer(ver);
    const isStale = () => !applyingRef.current || isProjectStale() || runSeqRef.current !== runSeq;
    try {
      const res = unwrap(await activateModelApiV1TrainingModelsVersionApplyPost(`v${ver}`, { client }));
      if (isStale()) return;
      modelsSeqRef.current += 1;
      applyingRef.current = false;
      setApplyingVer(null);
      const curTw = useUIStore.getState().projectMetadata?.decisionThreshold;
      const nextTw = typeof res?.threshold_weight === 'number' &&
        Number.isFinite(res.threshold_weight)
        ? roundThreshold(res.threshold_weight)
        : (typeof curTw === 'number' &&
          Number.isFinite(curTw)
          ? roundThreshold(curTw)
          : 2.4);
      useUIStore.getState().updateProjectMetadata({
        hasModel: true,
        activeModelVersion: ver,
        isModelApplied: true,
        decisionThreshold: nextTw
      });
      useUIStore.getState().setManualThresholdProject(null);
      setModels((prev) => prev.map((m) => ({ ...m, isApplied: m.version === ver })));
      markDownstreamStale('train', `Model version v${ver} applied`);
      invalidateMatchingCaches(queryClient);
      showToast.success(`Applied model version v${ver}.`);
      onAppliedRef.current?.(ver);
    } catch (err: unknown) {
      if (isStale()) return;
      applyingRef.current = false; setApplyingVer(null);
      showToast.problem('Apply failed', err);
    }
  };

  const handleRollback = async (ver: number) => {
    if (!client || rollingBackRef.current || applyingRef.current || deletingRef.current || runningRef.current) return;
    const isProjectStale = captureGuard();
    const runSeq = ++runSeqRef.current;
    rollingBackRef.current = true;
    setRollingBackVer(ver);
    const isStale = () => !rollingBackRef.current || isProjectStale() || runSeqRef.current !== runSeq;
    try {
      const res = unwrap(await rollbackModelApiV1TrainingModelsVersionRollbackPost(`v${ver}`, { client }));
      if (isStale()) return;
      modelsSeqRef.current += 1;
      rollingBackRef.current = false; setRollingBackVer(null);
      if (typeof res?.threshold_weight === 'number' && Number.isFinite(res.threshold_weight)) {
        useUIStore.getState().updateProjectMetadata({ decisionThreshold: roundThreshold(res.threshold_weight) });
      }
      useUIStore.getState().setManualThresholdProject(null);
      setModels((prev) => prev.map((m) => ({ ...m, isApplied: m.version === ver })));
      markDownstreamStale('train', `Model rolled back to version v${ver}`);
      invalidateMatchingCaches(queryClient);
      showToast.success(`Rolled back active model to version v${ver}.`); onAppliedRef.current?.(ver);
    } catch (err: unknown) {
      if (isStale()) return;
      rollingBackRef.current = false; setRollingBackVer(null);
      showToast.problem('Rollback failed', err);
    }
  };

  const handleDelete = async (ver: number) => {
    if (!client || deletingRef.current || applyingRef.current || rollingBackRef.current || runningRef.current) return;
    const isProjectStale = captureGuard();
    const runSeq = ++runSeqRef.current;
    deletingRef.current = true;
    setDeletingVer(ver);
    const isStale = () => !deletingRef.current || isProjectStale() || runSeqRef.current !== runSeq;
    try {
      await deleteModelApiV1TrainingModelsVersionDelete(`v${ver}`, { client });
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
      showToast.problem('Delete failed', err);
    }
  };

  const actionBusy = isTraining || applyingVer !== null || rollingBackVer !== null || deletingVer !== null;
  const activeAppliedVer = models.find((x) => x.isApplied)?.version ?? 0;

  return (
    <Card withBorder radius="md" padding="md">
      <Stack gap="sm">
        <Group justify="space-between" align="flex-start">
          <div>
            <Group gap="xs">
              <Cpu
                size={16}
                className="text-primary"
                aria-hidden="true"
              />
              <Title
                order={2}
                fz={18}
                lh="28px"
                fw={600}
              >Splink 5 Training Supervisor</Title>
            </Group>
            <Text
              size="xs"
              c="dimmed"
            >Guided Fellegi-Sunter parameter training</Text>
          </div>
          <Badge variant="light" ff="monospace" className="tabular-nums">UK RAP · Seed #{String(effectiveSeed)}</Badge>
        </Group>
        <TrainingOptionsPanel value={trainingOptions} onChange={setTrainingOptions} disabled={actionBusy} />
        {isTraining ? (
          <Stack gap={4}>
            <Group justify="space-between">
              <Text
                size="xs"
                fw={600}
              >Training progress</Text>
              <Text
                size="xs"
                ff="monospace"
                className="tabular-nums"
              >{jobPercentage}%</Text>
            </Group>
            <Progress value={jobPercentage} size="sm" aria-label="Training progress" />
            <Text size="xs" ff="monospace" c="dimmed">{jobStep || 'Running parameter estimation...'}</Text>
          </Stack>
        ) : (
          <Group justify="space-between">
            <Text size="xs" c="dimmed">Estimates m and u comparison probabilities from blocking passes</Text>
            <Button
              size="xs"
              data-testid="start-training-btn"
              disabled={applyingVer !== null ||
                rollingBackVer !== null ||
                deletingVer !== null}
              leftSection={<Play size={14} />}
              onClick={() => {
                void runTrainingPipeline();
              }}
            >Train New Version</Button>
          </Group>
        )}
        <Group gap="xs">
          <History
            size={14}
            aria-hidden="true"
          />
          <Text
            size="xs"
            fw={600}
            c="dimmed"
          >Model version history &amp; rollback</Text>
        </Group>
        {models.length > 0 ? (
          <Stack gap={4}>
            {models.map((m) => (
              <Card key={m.version} withBorder padding="xs" radius="sm">
                <Group justify="space-between">
                  <Group gap="xs">
                    <Text
                      size="xs"
                      ff="monospace"
                      fw={700}
                      className="tabular-nums"
                    >v{m.version}</Text>
                    {m.isApplied
                      ? <Badge
                        size="xs"
                        color="teal"
                      >Active</Badge>
                      : null}
                    <Text
                      size="xs"
                      c="dimmed"
                    >
                      {m.trainingMode}
                    </Text>
                  </Group>
                  <Group gap="xs">
                    {m.f1Estimate !== undefined
                      ? <Text
                        size="xs"
                        ff="monospace"
                        c="dimmed"
                        className="tabular-nums"
                      >F1: {m.f1Estimate.toFixed(3)}</Text>
                      : null}
                    {!m.isApplied ? (
                      <>
                        {m.version > activeAppliedVer ? (
                          <Button
                            size="compact-xs"
                            variant="light"
                            data-testid={`apply-stage2-model-v${m.version}-btn`}
                            disabled={actionBusy}
                            leftSection={<Check size={12} />}
                            onClick={() => {
                              void handleApply(m.version);
                            }}
                          >Apply</Button>
                        ) : (
                          <Button
                            size="compact-xs"
                            variant="subtle"
                            disabled={actionBusy}
                            leftSection={<RotateCcw size={12} />}
                            onClick={() => {
                              void handleRollback(m.version);
                            }}
                          >Rollback</Button>
                        )}
                        <Button
                          size="compact-xs"
                          variant="subtle"
                          color="red"
                          disabled={actionBusy}
                          leftSection={<Trash2 size={12} />}
                          onClick={() => {
                            void handleDelete(m.version);
                          }}
                        >Delete</Button>
                      </>
                    ) : null}
                  </Group>
                </Group>
              </Card>
            ))}
          </Stack>
        ) : <Text
          size="xs"
          c="dimmed"
          ta="center"
          py="sm"
        >No model versions recorded yet. Train a new version to establish linkage parameters.</Text>}
      </Stack>
    </Card>
  );
}
