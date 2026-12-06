export type LabelDecision = 'match' | 'non_match' | 'unsure';
export type SubmissionStatus = 'pending' | 'persisted' | 'failed';
export type ReviewQueueSource =
  | 'manual'
  | 'uncertain'
  | 'random'
  | 'suspicious'
  | 'simulation'
  | 'imported'
  | 'holdout'
  | 'bridge';

export interface CandidatePair {
  uid_l: string;
  src_l?: string | undefined;
  uid_r: string;
  src_r?: string | undefined;
  matchWeight?: number | undefined;
  matchProbability?: number | undefined;
  recordL?: Record<string, unknown> | undefined;
  recordR?: Record<string, unknown> | undefined;
  isClusterSynthetic?: boolean | undefined;
}

export interface StagedLabel {
  round_id?: string | null | undefined;
  uid_l: string;
  src_l: string;
  uid_r: string;
  src_r: string;
  clerical_match_score: number | null;
  decision: LabelDecision;
  reviewer: string;
  queue_source: string;
  scores_visible?: boolean | undefined;
  note?: string | null | undefined;
  timestamp: number;
}

export interface PendingLabelSubmission extends StagedLabel {
  status: SubmissionStatus;
  labelId?: string | undefined;
  errorMessage?: string | undefined;
  retryCount: number;
}

export type PairRef = { uid_l: string; uid_r: string; src_l?: string | undefined; src_r?: string | undefined };

export interface RoundResumeSnapshot {
  resumedIdx: number;
  priorLabeled: number | null;
  decidedIdx: number[] | null;
}

export interface StabilizableRound {
  id: string;
  label_set_id?: string | null | undefined;
  status?: string | null | undefined;
  started_at?: string | null | undefined;
  round_number?: number | undefined;
  model_out_version?: string | number | null | undefined;
  pool_flip_rate?: number | null | undefined;
  is_holdout?: boolean | null | undefined;
  label_set_kind?: unknown;
  metrics_delta?: unknown;
}

export const MIN_STABILIZATION_POS_LABELS = 5;
export const MIN_STABILIZATION_NEG_LABELS = 5;

export const isHoldoutRound = (
  r:
    | {
        is_holdout?: boolean | null | undefined;
        label_set_kind?: unknown;
        metrics_delta?: unknown;
      }
    | null
    | undefined,
): boolean =>
  Boolean(
    r &&
      (r.is_holdout === true ||
        r.label_set_kind === 'holdout' ||
        (typeof r.metrics_delta === 'object' &&
          r.metrics_delta !== null &&
          (r.metrics_delta as Record<string, unknown>).kind === 'holdout_4band')),
  );

const readMetricCount = (delta: unknown, key: string): number | null => {
  if (typeof delta !== 'object' || delta === null) return null;
  const v = (delta as Record<string, unknown>)[key];
  return typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null;
};

const meetsStabilizationLabelFloor = (
  round: StabilizableRound | undefined,
  labelCounts?: { positive: number; negative: number } | null,
): boolean => {
  const pos = labelCounts?.positive ?? readMetricCount(round?.metrics_delta, 'positive_labels');
  const neg = labelCounts?.negative ?? readMetricCount(round?.metrics_delta, 'negative_labels');
  return pos != null && neg != null && pos >= MIN_STABILIZATION_POS_LABELS && neg >= MIN_STABILIZATION_NEG_LABELS;
};

export const isLowFlipRate = (rate: number | null | undefined): rate is number =>
  typeof rate === 'number' && Number.isFinite(rate) && rate >= 0 && rate < 0.01;

export function resolveRoundStabilization(
  rounds: readonly StabilizableRound[],
  activeRoundId?: string | null,
  activeFlipRate?: number | null,
  isHoldout = false,
  isBridgeMode = false,
  activeLabelSetId?: string | null,
  labelCounts?: { positive: number; negative: number } | null,
): { prevPoolFlipRate: number | null; convergedFlipRate: number | null } {
  if (isHoldout) return { prevPoolFlipRate: null, convergedFlipRate: null };
  const allCompleted = rounds
    .filter(
      (r) =>
        !isHoldoutRound(r) &&
        (r.status === 'completed' || r.status === 'finished' || r.status === 'retrained') &&
        Boolean(r.model_out_version) &&
        r.pool_flip_rate != null &&
        Number.isFinite(r.pool_flip_rate),
    )
    .map((r, idx) => ({ r, idx }))
    .sort((a, b) => {
      if (
        typeof a.r.round_number === 'number' &&
        typeof b.r.round_number === 'number' &&
        a.r.round_number !== b.r.round_number
      ) {
        return a.r.round_number - b.r.round_number;
      }
      const sA = a.r.started_at ?? '';
      const sB = b.r.started_at ?? '';
      if (sA && sB && sA !== sB) return sA.localeCompare(sB);
      return b.idx - a.idx;
    })
    .map((x) => x.r);
  const activeRound = activeRoundId ? rounds.find((r) => r.id === activeRoundId) : undefined;
  const targetLabelSetId =
    activeLabelSetId ?? activeRound?.label_set_id ?? allCompleted[allCompleted.length - 1]?.label_set_id ?? null;
  const completed =
    targetLabelSetId != null ? allCompleted.filter((r) => r.label_set_id === targetLabelSetId) : allCompleted;
  const idx = activeRoundId ? completed.findIndex((r) => r.id === activeRoundId) : -1;
  const lastRound = completed[completed.length - 1];
  const floorRound = idx >= 0 ? completed[idx] : lastRound;
  const hasMinLabels = meetsStabilizationLabelFloor(floorRound, labelCounts);
  const prevPoolFlipRate = hasMinLabels && idx > 0 ? (completed[idx - 1]?.pool_flip_rate ?? null) : null;
  if (isBridgeMode || completed.length < 2 || !hasMinLabels || !meetsStabilizationLabelFloor(lastRound, labelCounts)) {
    return { prevPoolFlipRate, convergedFlipRate: null };
  }
  const prev = completed[completed.length - 2]?.pool_flip_rate;
  const last = lastRound?.pool_flip_rate;
  if (!isLowFlipRate(prev) || !isLowFlipRate(last) || (activeFlipRate != null && !isLowFlipRate(activeFlipRate))) {
    return { prevPoolFlipRate, convergedFlipRate: null };
  }
  return { prevPoolFlipRate, convergedFlipRate: isLowFlipRate(activeFlipRate) ? activeFlipRate : last };
}

export const generatePairKey = (uid_l: string, uid_r: string, src_l = 'default', src_r = 'default'): string =>
  `${src_l || 'default'}:::${uid_l}:::${src_r || 'default'}:::${uid_r}`;

export const formatTicketRecordId = (p: PairRef): string => {
  const sep = p.uid_l.includes(':') || p.uid_r.includes(':') ? ':::' : ':';
  return `${p.src_l || 'default'}${sep}${p.uid_l}${sep}${p.src_r || 'default'}${sep}${p.uid_r}`;
};

export const isSamePair = (a: PairRef, b: PairRef): boolean => {
  const asL = a.src_l || 'default';
  const asR = a.src_r || 'default';
  const bsL = b.src_l || 'default';
  const bsR = b.src_r || 'default';
  return (
    (a.uid_l === b.uid_l && asL === bsL && a.uid_r === b.uid_r && asR === bsR) ||
    (a.uid_l === b.uid_r && asL === bsR && a.uid_r === b.uid_l && asR === bsL)
  );
};

const SRC_TOKEN_RE = /^(?:src_|norm_)[a-z0-9_]+$/i;

function buildKnownSourcePrefixes(knownSources?: readonly string[]): string[] {
  if (!knownSources?.length) return [];
  const seen = new Set<string>();
  for (const item of knownSources) {
    const s = item.trim().toLowerCase();
    if (!s) continue;
    const base = s.replace(/^(?:src_|norm_)/, '');
    for (const v of [s, base, ...(base ? [`src_${base}`, `norm_${base}`] : [])]) {
      if (v) seen.add(v);
    }
  }
  if (seen.size > 0) seen.add('default');
  return Array.from(seen).sort((a, b) => b.length - a.length);
}

function splitByKnownSources(raw: string, prefixes: readonly string[]): CandidatePair | null {
  if (!prefixes.length) return null;
  const low = raw.toLowerCase();
  for (const sl of prefixes) {
    if (!low.startsWith(`${sl}:`)) continue;
    const src_l = raw.slice(0, sl.length) || 'default';
    const rest = raw.slice(sl.length + 1);
    const restLow = low.slice(sl.length + 1);
    for (let pos = 1; pos < rest.length - 2; pos += 1) {
      if (rest[pos] !== ':') continue;
      const sr = prefixes.find((cand) => restLow.startsWith(`:${cand}:`, pos) && pos + cand.length + 2 < rest.length);
      if (sr) {
        return {
          src_l,
          uid_l: rest.slice(0, pos),
          src_r: rest.slice(pos + 1, pos + 1 + sr.length) || 'default',
          uid_r: rest.slice(pos + 2 + sr.length),
        };
      }
    }
  }
  return null;
}

export const derivePairsFromRecordIds = (ids: string[], knownSources?: readonly string[]): CandidatePair[] => {
  const prefixes = buildKnownSourcePrefixes(knownSources);
  return ids
    .map((raw) => {
      if (raw.includes(':::')) {
        const q = raw.split(':::');
        return {
          src_l: q[0] || 'default',
          uid_l: q[1] ?? '',
          src_r: q[2] || 'default',
          uid_r: q.slice(3).join(':::'),
        };
      }
      const byKnown = splitByKnownSources(raw, prefixes);
      if (byKnown) return byKnown;
      const p = raw.split(':');
      const idx = raw.indexOf(':');
      const first = p[0];
      const sameSrcIdx =
        p.length > 4 && first
          ? p.findIndex((t, i) => i >= 2 && i < p.length - 1 && t.toLowerCase() === first.toLowerCase())
          : -1;
      if (sameSrcIdx > 1) {
        return {
          src_l: first || 'default',
          uid_l: p.slice(1, sameSrcIdx).join(':'),
          src_r: p[sameSrcIdx] || 'default',
          uid_r: p.slice(sameSrcIdx + 1).join(':'),
        };
      }
      const pfxSrcIdx =
        p.length > 4 && first && SRC_TOKEN_RE.test(first)
          ? p.findIndex((t, i) => i >= 2 && i < p.length - 1 && SRC_TOKEN_RE.test(t))
          : -1;
      if (pfxSrcIdx > 1) {
        return {
          src_l: first || 'default',
          uid_l: p.slice(1, pfxSrcIdx).join(':'),
          src_r: p[pfxSrcIdx] || 'default',
          uid_r: p.slice(pfxSrcIdx + 1).join(':'),
        };
      }
      return p.length >= 4
        ? { src_l: p[0] || 'default', uid_l: p[1] || raw, src_r: p[2] || 'default', uid_r: p.slice(3).join(':') }
        : idx !== -1
          ? { uid_l: raw.slice(0, idx) || raw, uid_r: raw.slice(idx + 1), src_l: 'default', src_r: 'default' }
          : { uid_l: raw, uid_r: '', src_l: 'default', src_r: 'default' };
    })
    .filter((p) => Boolean(p.uid_l && p.uid_r !== undefined));
};
