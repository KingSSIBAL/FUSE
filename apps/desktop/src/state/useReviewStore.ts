import { create } from 'zustand';
import { getProjectStateEpoch, useUIStore } from './useUIStore';

export type LabelDecision = 'match' | 'non_match' | 'unsure';
export type SubmissionStatus = 'pending' | 'persisted' | 'failed';
export type ReviewQueueSource = 'manual' |
  'uncertain' |
  'random' |
  'suspicious' |
  'simulation' |
  'imported' |
  'holdout' |
  'bridge';
export interface CandidatePair {
  uid_l: string;
  src_l?: string |
  undefined;
  uid_r: string;
  src_r?: string |
  undefined;
  matchWeight?: number |
  undefined;
  matchProbability?: number |
  undefined;
  recordL?: Record<string, unknown> |
  undefined;
  recordR?: Record<string, unknown> |
  undefined;
  isClusterSynthetic?: boolean |
  undefined;
}
export interface StagedLabel {
  round_id?: string |
  null |
  undefined;
  uid_l: string;
  src_l: string;
  uid_r: string;
  src_r: string;
  clerical_match_score: number |
  null;
  decision: LabelDecision;
  reviewer: string;
  queue_source: string;
  scores_visible?: boolean |
  undefined;
  note?: string |
  null |
  undefined;
  timestamp: number;
}
export interface PendingLabelSubmission extends StagedLabel {
  status: SubmissionStatus;
  labelId?: string |
  undefined;
  errorMessage?: string |
  undefined;
  retryCount: number;
}
type PairRef = { uid_l: string; uid_r: string; src_l?: string | undefined; src_r?: string | undefined };
export interface RoundResumeSnapshot {
  resumedIdx: number;
  priorLabeled: number | null;
  decidedIdx: number[] | null;
}
export interface ReviewState {
  activeProjectId: string | null;
  activeRoundId: string | null;
  activeBridgeId: string | null;
  activeLabelSetId: string | null;
  queueSource: ReviewQueueSource | (string & {});
  candidatePairs: CandidatePair[];
  activePairIndex: number;
  labelledCount: number;
  labelsByPairKey: Record<string, StagedLabel>;
  notesByPairKey: Record<string, string>;
  pendingSubmissions: Record<string, PendingLabelSubmission>;
  isPersisting: boolean;
  submissionErrors: Array<{ pairKey: string; error: string; timestamp: number }>;
  reviewerId: string;
  hideScores: boolean;
  roundResumeByKey: Record<string, RoundResumeSnapshot>;
  setActiveProjectId: (projectId: string | null) => void;
  setActiveRound: (roundId: string, labelSetId: string, recordIds: string[], queueSource?: ReviewQueueSource |
    (string &
    {}), initialIndex?: number, knownSources?: readonly string[]) => void;
  setRoundResumeState: (key: string, patch: Partial<RoundResumeSnapshot>) => void;
  clearRoundResumeState: (key?: string) => void;
  startBridgeInspection: (params: {
    bridgeId: string;
    pairs: CandidatePair[];
    labelSetId?: string |
    null |
    undefined
  }) => void;
  setCandidatePairs: (pairs: CandidatePair[], initialIndex?: number) => void;
  nextPair: () => boolean;
  prevPair: () => boolean;
  recordDecision: (pair: PairRef, decision: LabelDecision, note?: string | undefined) => StagedLabel;
  markSubmissionPersisted: (pairKey: string, labelId: string, expectedTimestamp?: number) => void;
  markSubmissionFailed: (pairKey: string, error: string, expectedTimestamp?: number) => void;
  retryFailedSubmissions: (persister: (entry: StagedLabel, expectedTimestamp?: number) => Promise<void>) => Promise<void>;
  toggleHideScores: () => void;
  resetReviewStore: () => void;
  getActivePair: () => CandidatePair | null;
  getPairKey: (uid_l: string, uid_r: string, src_l?: string, src_r?: string) => string;
}

export const isHoldoutRound = (r: {
  is_holdout?: boolean |
  null |
  undefined;
  label_set_kind?: unknown;
  metrics_delta?: unknown
} |
  null |
  undefined): boolean =>
  Boolean(r &&
    (r.is_holdout === true ||
      r.label_set_kind === 'holdout' ||
      (typeof r.metrics_delta === 'object' &&
        r.metrics_delta !== null &&
        (r.metrics_delta as Record<string, unknown>).kind === 'holdout_4band')));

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
const readMetricCount = (delta: unknown, key: string): number | null => {
  if (typeof delta !== 'object' || delta === null) return null;
  const v = (delta as Record<string, unknown>)[key];
  return typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null;
};
const meetsStabilizationLabelFloor = (
  round: StabilizableRound |
    undefined,
  labelCounts?: {
    positive: number;
    negative: number
  } |
    null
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
    .filter((r) => !isHoldoutRound(r) &&
      (r.status === 'completed' ||
        r.status === 'finished' ||
        r.status === 'retrained') &&
      Boolean(r.model_out_version) &&
      r.pool_flip_rate != null &&
      Number.isFinite(r.pool_flip_rate))
    .map((r, idx) => ({ r, idx }))
    .sort((a, b) => {
      if (typeof a.r.round_number === 'number' &&
        typeof b.r.round_number === 'number' &&
        a.r.round_number !== b.r.round_number)
        return a.r.round_number - b.r.round_number;
      const sA = a.r.started_at ?? '', sB = b.r.started_at ?? '';
      if (sA && sB && sA !== sB) return sA.localeCompare(sB);
      return b.idx - a.idx;
    })
    .map((x) => x.r);
  const activeRound = activeRoundId ? rounds.find((r) => r.id === activeRoundId) : undefined;
  const targetLabelSetId = activeLabelSetId ??
    activeRound?.label_set_id ??
    allCompleted[allCompleted.length - 1]?.label_set_id ??
    null;
  const completed = targetLabelSetId != null
    ? allCompleted.filter((r) => r.label_set_id === targetLabelSetId)
    : allCompleted;
  const idx = activeRoundId ? completed.findIndex((r) => r.id === activeRoundId) : -1;
  const lastRound = completed[completed.length - 1];
  const floorRound = idx >= 0 ? completed[idx] : lastRound;
  const hasMinLabels = meetsStabilizationLabelFloor(floorRound, labelCounts);
  const prevPoolFlipRate = hasMinLabels && idx > 0 ? (completed[idx - 1]?.pool_flip_rate ?? null) : null;
  if (isBridgeMode || completed.length < 2 || !hasMinLabels || !meetsStabilizationLabelFloor(lastRound, labelCounts)) {
    return { prevPoolFlipRate, convergedFlipRate: null };
  }
  const prev = completed[completed.length - 2]?.pool_flip_rate, last = lastRound?.pool_flip_rate;
  if (!isLowFlipRate(prev) || !isLowFlipRate(last) || (activeFlipRate != null && !isLowFlipRate(activeFlipRate))) {
    return { prevPoolFlipRate, convergedFlipRate: null };
  }
  return { prevPoolFlipRate, convergedFlipRate: isLowFlipRate(activeFlipRate) ? activeFlipRate : last };
}
export const generatePairKey = (
  uid_l: string,
  uid_r: string,
  src_l = 'default',
  src_r = 'default'
): string => `${src_l ||
'default'}:::${uid_l}:::${src_r ||
'default'}:::${uid_r}`;
export const formatTicketRecordId = (p: PairRef): string => {
  const sep = p.uid_l.includes(':') ||
    p.uid_r.includes(':')
    ? ':::'
    : ':';
  return `${p.src_l ||
    'default'}${sep}${p.uid_l}${sep}${p.src_r ||
    'default'}${sep}${p.uid_r}`;
};
export const isSamePair = (a: PairRef, b: PairRef): boolean => {
  const asL = a.src_l || 'default', asR = a.src_r || 'default', bsL = b.src_l || 'default', bsR = b.src_r || 'default';
  return (a.uid_l === b.uid_l &&
    asL === bsL &&
    a.uid_r === b.uid_r &&
    asR === bsR) ||
    (a.uid_l === b.uid_r &&
      asL === bsR &&
      a.uid_r === b.uid_l &&
      asR === bsL);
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
    const rest = raw.slice(sl.length + 1), restLow = low.slice(sl.length + 1);
    for (let pos = 1; pos < rest.length - 2; pos += 1) {
      if (rest[pos] !== ':') continue;
      const sr = prefixes.find((cand) => restLow.startsWith(`:${cand}:`, pos) && pos + cand.length + 2 < rest.length);
      if (sr)
        return {
          src_l,
          uid_l: rest.slice(
            0,
            pos
          ),
          src_r: rest.slice(
            pos + 1,
            pos + 1 + sr.length
          ) ||
            'default',
          uid_r: rest.slice(pos + 2 + sr.length)
        };
    }
  }
  return null;
}
export const derivePairsFromRecordIds = (ids: string[], knownSources?: readonly string[]): CandidatePair[] => {
  const prefixes = buildKnownSourcePrefixes(knownSources);
  return ids.map((raw) => {
    if (raw.includes(':::')) {
      const q = raw.split(':::');
      return {
        src_l: q[0] ||
          'default',
        uid_l: q[1] ??
          '',
        src_r: q[2] ||
          'default',
        uid_r: q.slice(3).join(':::')
      };
    }
    const byKnown = splitByKnownSources(raw, prefixes);
    if (byKnown) return byKnown;
    const p = raw.split(':'), idx = raw.indexOf(':'), first = p[0];
    const sameSrcIdx = p.length > 4 &&
      first
      ? p.findIndex((
        t,
        i
      ) => i >= 2 &&
      i < p.length - 1 &&
        t.toLowerCase() === first.toLowerCase())
      : -1;
    if (sameSrcIdx > 1)
      return {
        src_l: first ||
          'default',
        uid_l: p.slice(
          1,
          sameSrcIdx
        ).join(':'),
        src_r: p[sameSrcIdx] ||
          'default',
        uid_r: p.slice(sameSrcIdx + 1).join(':')
      };
    const pfxSrcIdx = p.length > 4 &&
      first &&
      SRC_TOKEN_RE.test(first)
      ? p.findIndex((
        t,
        i
      ) => i >= 2 &&
      i < p.length - 1 &&
        SRC_TOKEN_RE.test(t))
      : -1;
    if (pfxSrcIdx > 1)
      return {
        src_l: first ||
          'default',
        uid_l: p.slice(
          1,
          pfxSrcIdx
        ).join(':'),
        src_r: p[pfxSrcIdx] ||
          'default',
        uid_r: p.slice(pfxSrcIdx + 1).join(':')
      };
    return p.length >= 4
      ? {
        src_l: p[0] ||
          'default',
        uid_l: p[1] ||
          raw,
        src_r: p[2] ||
          'default',
        uid_r: p.slice(3).join(':')
      }
      : idx !== -1
        ? {
          uid_l: raw.slice(
            0,
            idx
          ) ||
            raw,
          uid_r: raw.slice(idx + 1),
          src_l: 'default',
          src_r: 'default'
        }
        : {
          uid_l: raw,
          uid_r: '',
          src_l: 'default',
          src_r: 'default'
        };
  }).filter((p) => Boolean(p.uid_l && p.uid_r !== undefined));
};
let lastTs = 0;
let retrySeq = 0;
const INITIAL = {
  activeProjectId: null,
  activeRoundId: null,
  activeBridgeId: null as string | null,
  activeLabelSetId: null,
  queueSource: 'uncertain' as ReviewQueueSource | (string & {}),
  candidatePairs: [] as CandidatePair[],
  activePairIndex: 0,
  labelledCount: 0,
  labelsByPairKey: {} as Record<string, StagedLabel>,
  notesByPairKey: {} as Record<string, string>,
  pendingSubmissions: {} as Record<string, PendingLabelSubmission>,
  isPersisting: false,
  submissionErrors: [] as Array<{ pairKey: string; error: string; timestamp: number }>,
  reviewerId: 'reviewer',
  hideScores: true,
  roundResumeByKey: {} as Record<string, RoundResumeSnapshot>,
};

let projectWatcherInitialized = false;
export function initActiveProjectWatcher(): (() => void) | undefined {
  if (projectWatcherInitialized) return undefined;
  if (!useUIStore || typeof useUIStore.subscribe !== 'function') return undefined;
  projectWatcherInitialized = true;
  let lastProjectId = useUIStore.getState().selectedProject;
  return useUIStore.subscribe((state) => {
    const nextId = state.selectedProject;
    if (nextId !== lastProjectId) {
      lastProjectId = nextId;
      useReviewStore.getState().setActiveProjectId(nextId);
    }
  });
}

function ensureProjectWatcher(): void {
  initActiveProjectWatcher();
}

if (typeof queueMicrotask !== 'undefined') {
  queueMicrotask(() => {
    ensureProjectWatcher();
  });
}

export const useReviewStore = create<ReviewState>()((set, get) => ({
  ...INITIAL,
  setActiveProjectId: (projectId) => {
    ensureProjectWatcher();
    const curState = get();
    if (curState.activeProjectId !== projectId) {
      set({
        ...INITIAL,
        activeProjectId: projectId,
        reviewerId: curState.reviewerId,
        hideScores: curState.hideScores,
      });
    }
  },
  setActiveRound: (roundId, labelSetId, recordIds, queueSource = 'uncertain', initialIndex = 0, knownSources) => {
    ensureProjectWatcher();
    const pairs = derivePairsFromRecordIds(
      recordIds,
      knownSources
    ),
      idx = pairs.length > 0
        ? Math.max(
          0,
          Math.min(
            initialIndex,
            pairs.length - 1
          )
        )
        : 0;
    set((cur) => {
      let nextResume = cur.roundResumeByKey;
      if (cur.activeRoundId && cur.activeRoundId !== roundId) {
        const oldSuffix = `:${cur.activeRoundId}`;
        nextResume = Object.fromEntries(Object.entries(cur.roundResumeByKey).filter(([k]) => !k.endsWith(oldSuffix)));
      }
      return {
        activeRoundId: roundId,
        activeBridgeId: null,
        activeLabelSetId: labelSetId,
        queueSource,
        candidatePairs: pairs,
        activePairIndex: idx,
        roundResumeByKey: nextResume
      };
    });
  },
  setRoundResumeState: (key, patch) => set((cur) => {
    const prev = cur.roundResumeByKey[key] ?? { resumedIdx: 0, priorLabeled: null, decidedIdx: null };
    return { roundResumeByKey: { ...cur.roundResumeByKey, [key]: { ...prev, ...patch } } };
  }),
  clearRoundResumeState: (key) => set((cur) => {
    if (key === undefined) return { roundResumeByKey: {} };
    if (!(key in cur.roundResumeByKey)) return cur;
    const next = { ...cur.roundResumeByKey };
    delete next[key];
    return { roundResumeByKey: next };
  }),
  startBridgeInspection: ({ bridgeId, pairs, labelSetId }) => {
    ensureProjectWatcher();
    set((cur) => ({
      activeRoundId: null,
      activeBridgeId: bridgeId,
      activeLabelSetId: labelSetId !== undefined ? labelSetId : cur.activeLabelSetId,
      queueSource: 'bridge',
      candidatePairs: pairs,
      activePairIndex: 0,
      labelledCount: 0,
      labelsByPairKey: {},
      notesByPairKey: {},
      pendingSubmissions: {},
      submissionErrors: [],
    }));
  },
  setCandidatePairs: (pairs, initialIndex = 0) => {
    ensureProjectWatcher();
    const idx = pairs.length > 0 ? Math.max(0, Math.min(initialIndex, pairs.length - 1)) : 0;
    set({ candidatePairs: pairs, activePairIndex: idx });
  },
  nextPair: () => {
    const {
      activePairIndex: i,
      candidatePairs: p
    } = get();
    if (i >= p.length - 1)
      return false;
    set({ activePairIndex: i + 1 });
    return true;
  },
  prevPair: () => {
    const { activePairIndex: i } = get();
    if (i <= 0)
      return false;
    set({ activePairIndex: i - 1 });
    return true;
  },
  recordDecision: (pair, decision, note) => {
    const s = get(),
      key = generatePairKey(
        pair.uid_l,
        pair.uid_r,
        pair.src_l,
        pair.src_r
      );
    lastTs = Math.max(
      Date.now(),
      lastTs + 1
    );
    let stored: string |
      null = null;
    try {
      if (typeof localStorage !== 'undefined' &&
        typeof localStorage.getItem === 'function')
        stored = localStorage.getItem('fuse_reviewer_name');
    } catch { /* ignore */ }
    const staged: StagedLabel = {
      round_id: s.activeRoundId,
      uid_l: pair.uid_l,
      src_l: pair.src_l ||
        'default',
      uid_r: pair.uid_r,
      src_r: pair.src_r ||
        'default',
      clerical_match_score: decision === 'match'
        ? 1.0
        : decision === 'non_match'
          ? 0.0
          : null,
      decision,
      reviewer: stored ||
        s.reviewerId,
      queue_source: s.queueSource,
      scores_visible: !s.hideScores,
      note: note ??
        s.notesByPairKey[key] ??
        null,
      timestamp: lastTs
    };
    set((cur) => ({
      labelledCount: cur.labelsByPairKey[key] ? cur.labelledCount : cur.labelledCount + 1,
      labelsByPairKey: { ...cur.labelsByPairKey, [key]: staged },
      notesByPairKey: note !== undefined ? { ...cur.notesByPairKey, [key]: note } : cur.notesByPairKey,
      pendingSubmissions: { ...cur.pendingSubmissions, [key]: { ...staged, status: 'pending', retryCount: 0 } },
    }));
    return staged;
  },
  markSubmissionPersisted: (pairKey, _labelId, expectedTs) => set((s) => {
    const p = s.pendingSubmissions[pairKey], ex = s.labelsByPairKey[pairKey];
    if (!p || (expectedTs !== undefined && (p.timestamp !== expectedTs || (ex && ex.timestamp > expectedTs)))) return s;
    const nextPending = { ...s.pendingSubmissions };
    delete nextPending[pairKey];
    const restored: StagedLabel = {
      round_id: p.round_id,
      uid_l: p.uid_l,
      src_l: p.src_l,
      uid_r: p.uid_r,
      src_r: p.src_r,
      clerical_match_score: p.clerical_match_score,
      decision: p.decision,
      reviewer: p.reviewer,
      queue_source: p.queue_source,
      scores_visible: p.scores_visible,
      note: p.note ??
        null,
      timestamp: p.timestamp
    };
    return {
      labelsByPairKey: ex
        ? s.labelsByPairKey
        : {
          ...s.labelsByPairKey,
          [pairKey]: restored
        },
      labelledCount: ex
        ? s.labelledCount
        : s.labelledCount + 1,
      pendingSubmissions: nextPending,
      submissionErrors: s.submissionErrors.filter((e) => e.pairKey !== pairKey)
    };
  }),
  markSubmissionFailed: (pairKey, error, expectedTs) => set((s) => {
    const p = s.pendingSubmissions[pairKey], ex = s.labelsByPairKey[pairKey];
    if (!p || (expectedTs !== undefined && (p.timestamp !== expectedTs || (ex && ex.timestamp > expectedTs)))) return s;
    return {
      pendingSubmissions: {
        ...s.pendingSubmissions,
        [pairKey]: {
          ...p,
          status: 'failed',
          errorMessage: error,
          retryCount: p.retryCount + 1
        }
      },
      submissionErrors: [
        ...s.submissionErrors.slice(-49),
        {
          pairKey,
          error,
          timestamp: Date.now()
        }
      ]
    };
  }),
  retryFailedSubmissions: async (persister) => {
    const start = get();
    if (start.isPersisting) return;
    const projectId = start.activeProjectId;
    const startEpoch = getProjectStateEpoch();
    const failed = Object.values(start.pendingSubmissions).filter((sub) => sub.status === 'failed');
    if (!failed.length) return;
    const seq = ++retrySeq;
    const isStaleProject = (): boolean => getProjectStateEpoch() !== startEpoch || get().activeProjectId !== projectId;
    set({ isPersisting: true });
    try {
      for (const entry of failed) {
        const cur = get();
        if (isStaleProject()) break;
        const pk = generatePairKey(entry.uid_l, entry.uid_r, entry.src_l, entry.src_r);
        const sub = cur.pendingSubmissions[pk];
        if (!sub || sub.status !== 'failed' || sub.timestamp !== entry.timestamp) continue;
        try {
          await persister(entry, entry.timestamp);
        } catch (err: unknown) {
          if (isStaleProject()) break;
          get().markSubmissionFailed(pk, err instanceof Error ? err.message : String(err), entry.timestamp);
        }
        if (isStaleProject()) break;
      }
    } finally {
      if (retrySeq === seq && !isStaleProject()) set({ isPersisting: false });
    }
  },
  toggleHideScores: () => set((s) => ({ hideScores: !s.hideScores })),
  resetReviewStore: () => {
    ensureProjectWatcher();
    set({ ...INITIAL });
  },
  getActivePair: () => {
    const {
      candidatePairs: p,
      activePairIndex: i
    } = get();
    return i >= 0 &&
      i < p.length
      ? (p[i] ??
        null)
      : null;
  },
  getPairKey: generatePairKey,
}));
