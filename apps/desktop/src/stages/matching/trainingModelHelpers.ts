import type { ModelVersionSummary as ApiModelVersionSummary, TrainModelRequest } from '@/api/generated/model';
import type { TrainingOptions } from '@/features/matching/TrainingOptionsPanel';
import { roundThreshold } from '@/lib/format';

export interface ModelVersionItem {
  version: number;
  trainingMode: string;
  f1Estimate?: number | undefined;
  isApplied: boolean;
}

export function buildTrainingRequestPayload(seed: number, options: TrainingOptions): TrainModelRequest {
  const trainingRule = options.trainingRule.trim();
  const detRules = options.deterministicMatchingRules
    .split(/\r?\n/)
    .map((r) => r.trim())
    .filter(Boolean);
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

export function mapApiModelVersions(rows: ApiModelVersionSummary[]): {
  mapped: ModelVersionItem[];
  activeThresholdWeight: number | undefined;
} {
  let activeThresholdWeight: number | undefined;
  const mapped: ModelVersionItem[] = rows.map((m, idx) => {
    const rawVer = m.version as string | number | undefined;
    const ver =
      typeof rawVer === 'number'
        ? rawVer
        : typeof rawVer === 'string'
          ? parseInt(rawVer.replace(/^v/i, ''), 10) || idx + 1
          : idx + 1;
    const f1 = m.metrics?.f1;
    if (m.applied && typeof m.threshold_weight === 'number' && Number.isFinite(m.threshold_weight)) {
      activeThresholdWeight = roundThreshold(m.threshold_weight);
    }
    return {
      version: ver,
      trainingMode: typeof m.kind === 'string' && m.kind ? m.kind : 'EM Training',
      ...(typeof f1 === 'number' && Number(m.label_count) > 0 ? { f1Estimate: f1 } : {}),
      isApplied: Boolean(m.applied),
    };
  });
  return { mapped, activeThresholdWeight };
}
