import type { ReviewRoundSchema } from '@/api/client';
import { generatePairKey, useReviewStore, type CandidatePair } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';

export type ReviewRoundItem = ReviewRoundSchema & {
  round_number?: number | undefined;
  current_f1?: number | undefined;
};

export interface ActiveRoundData {
  id: string;
  round_number?: number | undefined;
  is_holdout?: boolean | undefined;
  n_per_band?: number | undefined;
  f1_ci95?: number | null | undefined;
  ci_95?: { lower: number; upper: number } | null | undefined;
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
}

export interface ModelSummaryItem {
  version?: string | number | undefined;
  parent_version?: string | null | undefined;
  applied?: boolean | null | undefined;
  threshold_weight?: number | null | undefined;
  metrics?: Record<string, unknown> | null | undefined;
  metrics_json?: Record<string, unknown> | null | undefined;
  f1?: number | null | undefined;
}

export type ModelsPayload =
  | ModelSummaryItem[]
  | { rows?: ModelSummaryItem[] | undefined; items?: ModelSummaryItem[] | undefined };

export const toId = (v: unknown): string => (typeof v === 'string' || typeof v === 'number' ? String(v) : '');

export const normalizeModelVer = (raw: string | number): string => {
  const s = String(raw).trim();
  const m = /^v?0*(\d+)$/i.exec(s);
  return m?.[1] ?? s.replace(/^v/i, '').toLowerCase();
};

export const extractModelF1 = (m: ModelSummaryItem | undefined): number | undefined => {
  if (!m) return undefined;
  const raw = m as Record<string, unknown>;
  const isUnlabelledEm = raw['kind'] === 'em' && !raw['label_count'];
  const metrics = m.metrics ?? m.metrics_json;
  const cm = metrics && typeof metrics.cluster_metrics === 'object' && metrics.cluster_metrics !== null
    ? (metrics.cluster_metrics as Record<string, unknown>)
    : undefined;
  for (const v of [metrics?.f1, cm?.f1, m.f1]) {
    if (typeof v === 'number' && Number.isFinite(v) && !(isUnlabelledEm && v === 0)) return v;
  }
  return undefined;
};

export const getExistingLabel = (
  st: ReturnType<typeof useReviewStore.getState>,
  uL: string,
  uR: string,
  sL?: string,
  sR?: string,
) => st.labelsByPairKey[generatePairKey(uL, uR, sL, sR)] ?? st.labelsByPairKey[generatePairKey(uR, uL, sR, sL)];

export const resumedIdxByRound = new Map<string, number>();
export const priorLabeledByRound = new Map<string, number | null>();
export const decidedIdxByRound = new Map<string, ReadonlySet<number> | null>();

export const resumeKey = (projectId: string | null | undefined, roundId: string | null | undefined): string =>
  `${projectId ?? ''}:${roundId ?? ''}`;

useUIStore.subscribe((state, prev) => {
  if (state.currentProjectId !== prev.currentProjectId) {
    resumedIdxByRound.clear();
    priorLabeledByRound.clear();
    decidedIdxByRound.clear();
  }
});

useReviewStore.subscribe((state, prev) => {
  if (prev.activeRoundId && state.activeRoundId !== prev.activeRoundId) {
    const rk = resumeKey(useUIStore.getState().currentProjectId, prev.activeRoundId);
    resumedIdxByRound.delete(rk);
    priorLabeledByRound.delete(rk);
    decidedIdxByRound.delete(rk);
  }
});

export const countCompletedPairs = (
  pairs: readonly CandidatePair[],
  resumedIdx: number,
  priorLabeled?: number | null,
  decidedIdx?: ReadonlySet<number> | null,
): number => {
  const st = useReviewStore.getState();
  if (decidedIdx) {
    return pairs.filter((p, i) => decidedIdx.has(i) || Boolean(getExistingLabel(st, p.uid_l, p.uid_r, p.src_l, p.src_r))).length;
  }
  if (priorLabeled == null) {
    return pairs.filter((p, i) => i < resumedIdx || Boolean(getExistingLabel(st, p.uid_l, p.uid_r, p.src_l, p.src_r))).length;
  }
  let before = 0, after = 0;
  pairs.forEach((p, i) => {
    if (getExistingLabel(st, p.uid_l, p.uid_r, p.src_l, p.src_r)) {
      if (i < resumedIdx) before += 1;
      else after += 1;
    }
  });
  return Math.min(pairs.length, Math.max(priorLabeled, Math.min(resumedIdx, Math.min(priorLabeled, resumedIdx) + before)) + after);
};
