import { create } from 'zustand';
import { getProjectStateEpoch, useUIStore } from './useUIStore';
import {
  type CandidatePair,
  derivePairsFromRecordIds,
  formatTicketRecordId,
  generatePairKey,
  isHoldoutRound,
  isLowFlipRate,
  isSamePair,
  type LabelDecision,
  type PairRef,
  type PendingLabelSubmission,
  resolveRoundStabilization,
  type ReviewQueueSource,
  type RoundResumeSnapshot,
  type StagedLabel,
} from './reviewPairUtils';

export type {
  CandidatePair,
  LabelDecision,
  PendingLabelSubmission,
  ReviewQueueSource,
  RoundResumeSnapshot,
  StagedLabel,
};
export {
  derivePairsFromRecordIds,
  formatTicketRecordId,
  generatePairKey,
  isHoldoutRound,
  isLowFlipRate,
  isSamePair,
  resolveRoundStabilization,
};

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
  setActiveRound: (
    roundId: string,
    labelSetId: string,
    recordIds: string[],
    queueSource?: ReviewQueueSource | (string & {}),
    initialIndex?: number,
    knownSources?: readonly string[],
  ) => void;
  setRoundResumeState: (key: string, patch: Partial<RoundResumeSnapshot>) => void;
  clearRoundResumeState: (key?: string) => void;
  startBridgeInspection: (params: {
    bridgeId: string;
    pairs: CandidatePair[];
    labelSetId?: string | null | undefined;
  }) => void;
  setCandidatePairs: (pairs: CandidatePair[], initialIndex?: number) => void;
  nextPair: () => boolean;
  prevPair: () => boolean;
  recordDecision: (pair: PairRef, decision: LabelDecision, note?: string | undefined) => StagedLabel;
  markSubmissionPersisted: (pairKey: string, labelId: string, expectedTimestamp?: number) => void;
  markSubmissionFailed: (pairKey: string, error: string, expectedTimestamp?: number) => void;
  retryFailedSubmissions: (
    persister: (entry: StagedLabel, expectedTimestamp?: number) => Promise<void>,
  ) => Promise<void>;
  toggleHideScores: () => void;
  resetReviewStore: () => void;
  getActivePair: () => CandidatePair | null;
  getPairKey: (uid_l: string, uid_r: string, src_l?: string, src_r?: string) => string;
}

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
    const pairs = derivePairsFromRecordIds(recordIds, knownSources);
    const idx = pairs.length > 0 ? Math.max(0, Math.min(initialIndex, pairs.length - 1)) : 0;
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
        roundResumeByKey: nextResume,
      };
    });
  },
  setRoundResumeState: (key, patch) =>
    set((cur) => {
      const prev = cur.roundResumeByKey[key] ?? { resumedIdx: 0, priorLabeled: null, decidedIdx: null };
      return { roundResumeByKey: { ...cur.roundResumeByKey, [key]: { ...prev, ...patch } } };
    }),
  clearRoundResumeState: (key) =>
    set((cur) => {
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
    const { activePairIndex: i, candidatePairs: p } = get();
    if (i >= p.length - 1) return false;
    set({ activePairIndex: i + 1 });
    return true;
  },
  prevPair: () => {
    const { activePairIndex: i } = get();
    if (i <= 0) return false;
    set({ activePairIndex: i - 1 });
    return true;
  },
  recordDecision: (pair, decision, note) => {
    const s = get();
    const key = generatePairKey(pair.uid_l, pair.uid_r, pair.src_l, pair.src_r);
    lastTs = Math.max(Date.now(), lastTs + 1);
    let stored: string | null = null;
    try {
      if (typeof localStorage !== 'undefined' && typeof localStorage.getItem === 'function') {
        stored = localStorage.getItem('fuse_reviewer_name');
      }
    } catch {
      /* ignore */
    }
    const staged: StagedLabel = {
      round_id: s.activeRoundId,
      uid_l: pair.uid_l,
      src_l: pair.src_l || 'default',
      uid_r: pair.uid_r,
      src_r: pair.src_r || 'default',
      clerical_match_score: decision === 'match' ? 1.0 : decision === 'non_match' ? 0.0 : null,
      decision,
      reviewer: stored || s.reviewerId,
      queue_source: s.queueSource,
      scores_visible: !s.hideScores,
      note: note ?? s.notesByPairKey[key] ?? null,
      timestamp: lastTs,
    };
    set((cur) => ({
      labelledCount: cur.labelsByPairKey[key] ? cur.labelledCount : cur.labelledCount + 1,
      labelsByPairKey: { ...cur.labelsByPairKey, [key]: staged },
      notesByPairKey: note !== undefined ? { ...cur.notesByPairKey, [key]: note } : cur.notesByPairKey,
      pendingSubmissions: { ...cur.pendingSubmissions, [key]: { ...staged, status: 'pending', retryCount: 0 } },
    }));
    return staged;
  },
  markSubmissionPersisted: (pairKey, _labelId, expectedTs) =>
    set((s) => {
      const p = s.pendingSubmissions[pairKey];
      const ex = s.labelsByPairKey[pairKey];
      if (!p || (expectedTs !== undefined && (p.timestamp !== expectedTs || (ex && ex.timestamp > expectedTs)))) {
        return s;
      }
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
        note: p.note ?? null,
        timestamp: p.timestamp,
      };
      return {
        labelsByPairKey: ex ? s.labelsByPairKey : { ...s.labelsByPairKey, [pairKey]: restored },
        labelledCount: ex ? s.labelledCount : s.labelledCount + 1,
        pendingSubmissions: nextPending,
        submissionErrors: s.submissionErrors.filter((e) => e.pairKey !== pairKey),
      };
    }),
  markSubmissionFailed: (pairKey, error, expectedTs) =>
    set((s) => {
      const p = s.pendingSubmissions[pairKey];
      const ex = s.labelsByPairKey[pairKey];
      if (!p || (expectedTs !== undefined && (p.timestamp !== expectedTs || (ex && ex.timestamp > expectedTs)))) {
        return s;
      }
      return {
        pendingSubmissions: {
          ...s.pendingSubmissions,
          [pairKey]: { ...p, status: 'failed', errorMessage: error, retryCount: p.retryCount + 1 },
        },
        submissionErrors: [...s.submissionErrors.slice(-49), { pairKey, error, timestamp: Date.now() }],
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
    const { candidatePairs: p, activePairIndex: i } = get();
    return i >= 0 && i < p.length ? (p[i] ?? null) : null;
  },
  getPairKey: generatePairKey,
}));
