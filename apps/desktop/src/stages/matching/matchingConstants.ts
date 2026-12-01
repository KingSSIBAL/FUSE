import { useQueryClient } from '@tanstack/react-query';
import { queryKeys } from '@/api/queryKeys';
import { useUIStore } from '@/state/useUIStore';
import type { PreflightFeasibilityInfo, TrainingOptions } from '@/features/matching/TrainingOptionsPanel';

export interface ModelVersionSummary {
  version: number;
  trainingMode: string;
  f1Estimate?: number | undefined;
  isApplied: boolean;
}

export const DEFAULT_TRAINING_OPTIONS: TrainingOptions = {
  kind: 'em',
  maxIterations: 25,
  recordSampleProportion: null,
  maxPairs: null,
  emConvergence: null,
  fixUProbabilities: true,
  estimateWithoutTermFrequencies: true,
  materializeTfTables: true,
  trainingRule: '',
  deterministicMatchingRules: '',
};

export function buildTrainingRequestPayload(seed: number, options: TrainingOptions): Record<string, unknown> {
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

export const SLIDER_MARKS = [-20, 0, 20, 40].map((v) => ({ value: v, label: v > 0 ? `+${v}` : String(v) }));

export const roundThreshold = (v: number): number => Math.max(-60, Math.min(60, Number(v.toFixed(1)))) || 0;

export const formatCutoffProb = (th: number): string => {
  const p = 1 / (1 + 2 ** -th);
  return p > 0.999 ? '>99.9%' : p < 0.001 ? '<0.1%' : `~${(p * 100).toFixed(1)}%`;
};

export const formatModelVer = (raw: string | number | null | undefined): string =>
  `v${raw !== null && raw !== undefined ? String(raw).replace(/^v/i, '') || '1' : '1'}`;

export const DEFAULT_PREFLIGHT: PreflightFeasibilityInfo = {
  isFeasible: true,
  warning: null,
  estimatedDiskBytes: 0,
  diskAvailableBytes: 0,
};

export const NO_PROJECT = '__none__';

let manualThresholdProject: string | null = null;
const manualThresholdListeners = new Set<() => void>();

export const clearManualThreshold = (): void => {
  manualThresholdProject = null;
  manualThresholdListeners.forEach((fn) => fn());
};

export const isManualThresholdProject = (project: string | null): boolean =>
  manualThresholdProject === (project ?? NO_PROJECT);

export const hasManualThresholdOverride = (): boolean => manualThresholdProject !== null;

export const markManualThresholdProject = (project: string | null): void => {
  manualThresholdProject = project ?? NO_PROJECT;
};

export const subscribeManualThreshold = (listener: () => void): (() => void) => {
  manualThresholdListeners.add(listener);
  return () => {
    manualThresholdListeners.delete(listener);
  };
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

export function invalidateMatchingCaches(qc: ReturnType<typeof useQueryClient>): void {
  for (const queryKey of [
    queryKeys.training.all,
    queryKeys.charts.all,
    queryKeys.dashboard.all,
    queryKeys.outputs.all,
    queryKeys.predict.all,
  ]) {
    void qc.invalidateQueries({ queryKey });
  }
}
