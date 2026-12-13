import type {
  ModelVersionSummary,
  OasisActiveInferenceMetrics,
  PagedResponseModelVersionSummary,
  ReviewRoundDetailResponse,
} from '@/api/generated/model';
import { normalizeModelVer } from '@/lib/format';
import { generatePairKey, useReviewStore, type CandidatePair } from '@/state/useReviewStore';

export interface CiBounds {
  lower: number;
  upper: number;
  half_width?: number | undefined;
}

export const parseCiBounds = (raw: CiBounds | null | undefined): { lower: number; upper: number } | null =>
  raw &&
  typeof raw.lower === 'number' &&
  Number.isFinite(raw.lower) &&
  typeof raw.upper === 'number' &&
  Number.isFinite(raw.upper)
    ? { lower: raw.lower, upper: raw.upper }
    : null;

export interface ActiveRoundData {
  id: string;
  label_set_id?: string | null | undefined;
  round_number?: number | undefined;
  is_holdout?: boolean | undefined;
  n_per_band?: number | undefined;
  f1_ci95?: number | null | undefined;
  ci_95?: { lower: number; upper: number } | null | undefined;
  n_unsure?: number | undefined;
  f1_manski_lower?: number | null | undefined;
  f1_manski_upper?: number | null | undefined;
  precision_ci_95?: { lower: number; upper: number } | null | undefined;
  recall_ci_95?: { lower: number; upper: number } | null | undefined;
  status?: string | undefined;
  current_index?: number | undefined;
  labeled_count?: number | null | undefined;
  model_in_version?: string | null | undefined;
  model_out_version?: string | null | undefined;
  pool_pair_flips?: number | null | undefined;
  pool_flip_rate?: number | null | undefined;
  current_f1?: number | undefined;
  delta_f1?: number | undefined;
  threshold_weight_drift?: number | undefined;
  oasis_metrics?: OasisActiveInferenceMetrics | null | undefined;
}

export const toId = (v: unknown): string => (typeof v === 'string' || typeof v === 'number' ? String(v) : '');

export function readExtraField(obj: object | null | undefined, key: string): unknown {
  if (!obj) return undefined;
  return Object.entries(obj).find(([k]) => k === key)?.[1];
}

export function extractModelRows(
  res: PagedResponseModelVersionSummary | ModelVersionSummary[] | null | undefined,
): ModelVersionSummary[] {
  if (!res) return [];
  if (Array.isArray(res)) return res;
  if (Array.isArray(res.rows)) return res.rows;
  const items = readExtraField(res, 'items');
  return Array.isArray(items) ? (items as ModelVersionSummary[]) : [];
}

export const extractModelF1 = (m: ModelVersionSummary | undefined): number | undefined => {
  if (!m) return undefined;
  const isUnlabelledEm = m.kind === 'em' && !m.label_count;
  const rawMetricsJson = readExtraField(m, 'metrics_json');
  const metrics =
    m.metrics ??
    (rawMetricsJson && typeof rawMetricsJson === 'object' ? (rawMetricsJson as Record<string, unknown>) : undefined);
  const cm =
    metrics && typeof metrics.cluster_metrics === 'object' && metrics.cluster_metrics !== null
      ? (metrics.cluster_metrics as Record<string, unknown>)
      : undefined;
  const topF1 = readExtraField(m, 'f1');
  for (const v of [metrics?.f1, cm?.f1, topF1]) {
    if (typeof v === 'number' && Number.isFinite(v) && !(isUnlabelledEm && v === 0)) return v;
  }
  return undefined;
};

export function resolveModelPairMetrics(
  list: ModelVersionSummary[],
  modelOutVer: string,
  modelInVer: string | null,
): {
  outF1: number | undefined;
  inF1: number | undefined;
  drift: number | undefined;
} {
  const outM = list.find((m) => m.version != null && normalizeModelVer(m.version) === normalizeModelVer(modelOutVer));
  const effInVer =
    modelInVer ?? (typeof outM?.parent_version === 'string' && outM.parent_version ? outM.parent_version : null);
  const inM = effInVer
    ? list.find((m) => m.version != null && normalizeModelVer(m.version) === normalizeModelVer(effInVer))
    : undefined;
  const appliedM = list.find(
    (m) => Boolean(m.applied) && m.version != null && normalizeModelVer(m.version) !== normalizeModelVer(modelOutVer),
  );
  const baseTw =
    (typeof appliedM?.threshold_weight === 'number' && Number.isFinite(appliedM.threshold_weight)
      ? appliedM.threshold_weight
      : undefined) ??
    (typeof inM?.threshold_weight === 'number' && Number.isFinite(inM.threshold_weight)
      ? inM.threshold_weight
      : undefined);
  const drift =
    typeof outM?.threshold_weight === 'number' && Number.isFinite(outM.threshold_weight) && baseTw !== undefined
      ? outM.threshold_weight - baseTw
      : undefined;
  const outF1 = extractModelF1(outM);
  const outMetrics =
    outM?.metrics ??
    (readExtraField(outM, 'metrics_json') && typeof readExtraField(outM, 'metrics_json') === 'object'
      ? (readExtraField(outM, 'metrics_json') as Record<string, unknown>)
      : undefined);
  const rawBaseF1 = outMetrics?.['baseline_f1'];
  const inF1 =
    (typeof rawBaseF1 === 'number' && Number.isFinite(rawBaseF1) ? rawBaseF1 : undefined) ?? extractModelF1(inM);
  return { outF1, inF1, drift };
};

export const getExistingLabel = (
  st: ReturnType<typeof useReviewStore.getState>,
  uL: string,
  uR: string,
  sL?: string,
  sR?: string,
) => st.labelsByPairKey[generatePairKey(uL, uR, sL, sR)] ?? st.labelsByPairKey[generatePairKey(uR, uL, sR, sL)];

export const resumeKey = (projectId: string | null | undefined, roundId: string | null | undefined): string =>
  `${projectId ?? ''}:${roundId ?? ''}`;

export const countCompletedPairs = (
  pairs: readonly CandidatePair[],
  resumedIdx: number,
  priorLabeled?: number | null,
  decidedIdx?: ReadonlySet<number> | null,
): number => {
  const st = useReviewStore.getState();
  if (decidedIdx) {
    return pairs.filter(
      (p, i) => decidedIdx.has(i) || Boolean(getExistingLabel(st, p.uid_l, p.uid_r, p.src_l, p.src_r)),
    ).length;
  }
  if (priorLabeled == null) {
    return pairs.filter((p, i) => i < resumedIdx || Boolean(getExistingLabel(st, p.uid_l, p.uid_r, p.src_l, p.src_r)))
      .length;
  }
  let before = 0;
  let after = 0;
  pairs.forEach((p, i) => {
    if (getExistingLabel(st, p.uid_l, p.uid_r, p.src_l, p.src_r)) {
      if (i < resumedIdx) before += 1;
      else after += 1;
    }
  });
  return Math.min(
    pairs.length,
    Math.max(priorLabeled, Math.min(resumedIdx, Math.min(priorLabeled, resumedIdx) + before)) + after,
  );
};

export function readDecidedIndices(active: ReviewRoundDetailResponse): Set<number> | null {
  const rawDecList = active.metrics_delta?.['decided_indices'];
  return Array.isArray(rawDecList) ? new Set(rawDecList.filter((x): x is number => typeof x === 'number')) : null;
}

export function buildInitialActiveRoundData(
  active: ReviewRoundDetailResponse,
  rounds: ReviewRoundDetailResponse[],
  activeHoldout: boolean,
  prev: ActiveRoundData | null,
): {
  data: ActiveRoundData;
  targetModelVer: string | undefined;
  modelInVer: string | null;
  modelOutVer: string | null;
  rawLabeled: number | null;
} {
  const rawDelta = active.metrics_delta;
  const nPerBand = typeof rawDelta?.['n_per_band'] === 'number' && rawDelta['n_per_band'] > 0 ? rawDelta['n_per_band'] : undefined;
  const rawIn = active.model_in_version as string | number | null | undefined;
  const rawOut = active.model_out_version as string | number | null | undefined;
  const modelInVer = typeof rawIn === 'string' && rawIn ? rawIn : typeof rawIn === 'number' ? String(rawIn) : null;
  const modelOutVer = typeof rawOut === 'string' && rawOut ? rawOut : typeof rawOut === 'number' ? String(rawOut) : null;
  const targetModelVer = modelOutVer ?? modelInVer ?? undefined;
  const rawLabeled = typeof active.labeled_count === 'number' && active.labeled_count >= 0 ? active.labeled_count : null;
  const extraRoundNum = readExtraField(active, 'round_number');
  const extraF1 = readExtraField(active, 'current_f1');
  const samePrev = prev && prev.id === active.id;

  const data: ActiveRoundData = {
    id: active.id,
    label_set_id: active.label_set_id ?? null,
    is_holdout: activeHoldout,
    ...(nPerBand !== undefined ? { n_per_band: nPerBand } : {}),
    round_number:
      typeof extraRoundNum === 'number'
        ? extraRoundNum
        : rounds.filter((r) => (r.started_at ?? '') <= (active.started_at ?? '')).length,
    status: active.status,
    current_index: active.current_index,
    labeled_count: rawLabeled,
    model_in_version: modelInVer,
    model_out_version: modelOutVer,
    pool_pair_flips: active.pool_pair_flips ?? null,
    pool_flip_rate: active.pool_flip_rate ?? null,
    current_f1: typeof extraF1 === 'number' ? extraF1 : samePrev && (prev.current_f1 ?? -1) > 0 ? prev.current_f1 : -1,
    f1_ci95: samePrev ? prev.f1_ci95 : null,
    ci_95: samePrev ? prev.ci_95 : null,
    n_unsure: samePrev ? prev.n_unsure : 0,
    f1_manski_lower: samePrev ? prev.f1_manski_lower : null,
    f1_manski_upper: samePrev ? prev.f1_manski_upper : null,
    precision_ci_95: samePrev ? prev.precision_ci_95 : null,
    recall_ci_95: samePrev ? prev.recall_ci_95 : null,
    threshold_weight_drift: 0,
    oasis_metrics: active.oasis_metrics ?? null,
  };
  return { data, targetModelVer, modelInVer, modelOutVer, rawLabeled };
}
