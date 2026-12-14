import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import fc from 'fast-check';
import { useJobProgressStore } from './useJobProgressStore';
import { useJobStore } from './useJobStore';
import {
  useReviewStore,
  initActiveProjectWatcher,
  generatePairKey,
  derivePairsFromRecordIds,
  formatTicketRecordId,
  resolveRoundStabilization,
  isLowFlipRate,
  isSamePair,
} from './useReviewStore';
import { useUIStore } from './useUIStore';

function resetStores(): void {
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useReviewStore.getState().resetReviewStore();
}

describe('useReviewStore: clerical decisions, retries & project switches', () => {
  beforeEach(resetStores);

  it('records clerical decisions, retries failed items independently, and clears on project switch', async () => {
    const ui = useUIStore.getState();
    ui.setSelectedProject('proj_alpha');
    useReviewStore.setState({ reviewerId: 'alice', hideScores: false });

    const rs = useReviewStore.getState();
    rs.setActiveRound('round_1', 'set_1', ['default:1:default:2', 'default:3:default:4']);
    const pairs = [
      { uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default' },
      { uid_l: '3', uid_r: '4', src_l: 'default', src_r: 'default' },
    ];
    rs.setCandidatePairs(pairs);

    const e1 = rs.recordDecision(pairs[0]!, 'match', 'Note 1');
    const e2 = rs.recordDecision(pairs[1]!, 'non_match', 'Note 2');
    expect(e1.clerical_match_score).toBe(1.0);
    expect(e2.clerical_match_score).toBe(0.0);
    expect(useReviewStore.getState().labelledCount).toBe(2);

    const pk1 = rs.getPairKey('1', '2', 'default', 'default');
    const pk2 = rs.getPairKey('3', '4', 'default', 'default');
    rs.markSubmissionFailed(pk1, 'Initial error 1', e1.timestamp);
    rs.markSubmissionFailed(pk2, 'Initial error 2', e2.timestamp);

    const submitFn = vi.fn(async (entry: { uid_l: string }) => {
      if (entry.uid_l === '1') throw new Error('Network timeout on item 1');
      useReviewStore.getState().markSubmissionPersisted(pk2, 'lbl_success');
    });

    await useReviewStore.getState().retryFailedSubmissions(submitFn);
    expect(submitFn).toHaveBeenCalledTimes(2);
    expect(useReviewStore.getState().pendingSubmissions[pk1]?.errorMessage).toBe('Network timeout on item 1');
    expect(useReviewStore.getState().pendingSubmissions[pk2]).toBeUndefined();

    ui.setSelectedProject('proj_beta');
    const next = useReviewStore.getState();
    expect(next.activeProjectId).toBe('proj_beta');
    expect(next.labelledCount).toBe(0);
    expect(next.candidatePairs).toEqual([]);
    expect(next.labelsByPairKey).toEqual({});
    expect(next.notesByPairKey).toEqual({});
    expect(next.pendingSubmissions).toEqual({});
    expect(next.reviewerId).toBe('alice');
    expect(next.hideScores).toBe(false);
  });

  it('guards retryFailedSubmissions against concurrent calls, stale entries, and mid-retry project switches', async () => {
    const ui = useUIStore.getState();
    ui.setSelectedProject('proj_alpha');
    const rs = useReviewStore.getState();
    rs.setActiveRound('round_1', 'set_alpha', ['default:1:default:2', 'default:3:default:4', 'default:5:default:6']);
    const p1 = { uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default' };
    const p2 = { uid_l: '3', uid_r: '4', src_l: 'default', src_r: 'default' };
    const p3 = { uid_l: '5', uid_r: '6', src_l: 'default', src_r: 'default' };
    const e1 = rs.recordDecision(p1, 'match');
    const e2 = rs.recordDecision(p2, 'non_match');
    const e3 = rs.recordDecision(p3, 'match');
    rs.markSubmissionFailed(rs.getPairKey('1', '2'), 'err1', e1.timestamp);
    rs.markSubmissionFailed(rs.getPairKey('3', '4'), 'err2', e2.timestamp);
    rs.markSubmissionFailed(rs.getPairKey('5', '6'), 'err3', e3.timestamp);

    let releaseFirst!: () => void;
    const posted: string[] = [];
    const persister = vi.fn(async (entry: { uid_l: string }) => {
      posted.push(`${String(useReviewStore.getState().activeLabelSetId)}:${entry.uid_l}`);
      if (entry.uid_l === '1') {
        await new Promise<void>((r) => {
          releaseFirst = r;
        });
        useReviewStore.getState().recordDecision(p2, 'match');
        ui.setSelectedProject('proj_beta');
        useReviewStore.getState().setActiveRound('round_2', 'set_beta', ['default:9:default:10']);
      }
    });

    const firstRun = useReviewStore.getState().retryFailedSubmissions(persister);
    await useReviewStore.getState().retryFailedSubmissions(persister);
    expect(persister).toHaveBeenCalledTimes(1);
    releaseFirst();
    await firstRun;
    expect(posted).toEqual(['set_alpha:1']);
    expect(useReviewStore.getState().isPersisting).toBe(false);
  });
});

describe('useReviewStore: bridge inspection, monotonic timestamps & submission guards', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('covers startBridgeInspection, getActivePair, index clamping, monotonic recordDecision, and stale guards', async () => {
    const rs = useReviewStore.getState();
    expect(rs.getActivePair()).toBeNull();

    rs.setActiveProjectId('proj_r');
    rs.setActiveRound('r1', 'ls1', ['default:1:default:2', 'default:3:default:4'], 'uncertain', 99);
    expect(useReviewStore.getState().activePairIndex).toBe(1);
    expect(useReviewStore.getState().getActivePair()).toEqual({
      src_l: 'default',
      uid_l: '3',
      src_r: 'default',
      uid_r: '4',
    });
    expect(rs.prevPair()).toBe(true);
    expect(useReviewStore.getState().activePairIndex).toBe(0);

    rs.setCandidatePairs([{ uid_l: '10', uid_r: '20', src_l: 's', src_r: 's' }], -5);
    expect(useReviewStore.getState().activePairIndex).toBe(0);
    expect(useReviewStore.getState().getActivePair()).toEqual({ uid_l: '10', uid_r: '20', src_l: 's', src_r: 's' });

    rs.setActiveProjectId('proj_r');
    expect(useReviewStore.getState().candidatePairs).toHaveLength(1);

    rs.startBridgeInspection({
      bridgeId: 'br_1',
      pairs: [{ uid_l: 'b1', uid_r: 'b2', src_l: 'a', src_r: 'b' }],
    });
    expect(useReviewStore.getState()).toMatchObject({
      activeRoundId: null,
      activeBridgeId: 'br_1',
      activeLabelSetId: 'ls1',
      queueSource: 'bridge',
      activePairIndex: 0,
      labelledCount: 0,
    });
    rs.startBridgeInspection({
      bridgeId: 'br_2',
      labelSetId: 'ls_bridge',
      pairs: [{ uid_l: 'b1', uid_r: 'b2', src_l: 'a', src_r: 'b' }],
    });
    expect(useReviewStore.getState().activeLabelSetId).toBe('ls_bridge');

    vi.spyOn(Date, 'now').mockReturnValue(1_700_000_000_000);
    localStorage.setItem('fuse_reviewer_name', 'carol');
    const pair = { uid_l: 'b1', uid_r: 'b2', src_l: 'a', src_r: 'b' };
    const first = useReviewStore.getState().recordDecision(pair, 'unsure', 'First note');
    const second = useReviewStore.getState().recordDecision(pair, 'match');
    expect(first.clerical_match_score).toBeNull();
    expect(first.reviewer).toBe('carol');
    expect(first.scores_visible).toBe(false);
    expect(second.timestamp).toBeGreaterThan(first.timestamp);
    expect(second.note).toBe('First note');
    expect(useReviewStore.getState().labelledCount).toBe(1);

    const pk = generatePairKey('b1', 'b2', 'a', 'b');
    useReviewStore.getState().markSubmissionFailed(pk, 'stale-err', first.timestamp);
    expect(useReviewStore.getState().pendingSubmissions[pk]?.status).toBe('pending');
    useReviewStore.getState().markSubmissionPersisted(pk, 'lbl_stale', first.timestamp);
    expect(useReviewStore.getState().pendingSubmissions[pk]?.status).toBe('pending');

    for (let i = 0; i < 52; i += 1) {
      useReviewStore.getState().markSubmissionFailed(pk, `err_${i}`, second.timestamp);
    }
    expect(useReviewStore.getState().pendingSubmissions[pk]?.retryCount).toBe(52);
    expect(useReviewStore.getState().submissionErrors).toHaveLength(50);

    const otherPk = generatePairKey('x', 'y', 'a', 'b');
    useReviewStore.setState((s) => ({
      labelsByPairKey: {},
      labelledCount: 0,
      submissionErrors: [...s.submissionErrors.slice(-1), { pairKey: otherPk, error: 'keep', timestamp: 1 }],
    }));
    useReviewStore.getState().markSubmissionPersisted(pk, 'lbl_ok', second.timestamp);
    expect(useReviewStore.getState().labelsByPairKey[pk]).toBeDefined();
    expect(useReviewStore.getState().labelledCount).toBe(1);
    expect(useReviewStore.getState().submissionErrors).toEqual([{ pairKey: otherPk, error: 'keep', timestamp: 1 }]);

    useReviewStore.getState().recordDecision({ uid_l: 'p', uid_r: 'q', src_l: 'a', src_r: 'b' }, 'match');
    const persister = vi.fn(async () => {});
    await useReviewStore.getState().retryFailedSubmissions(persister);
    expect(persister).not.toHaveBeenCalled();
    expect(useReviewStore.getState().isPersisting).toBe(false);

    useReviewStore.getState().resetReviewStore();
    expect(useReviewStore.getState().activeBridgeId).toBeNull();
    expect(useReviewStore.getState().candidatePairs).toEqual([]);
    expect(useReviewStore.getState().getActivePair()).toBeNull();
  });
});

describe('useReviewStore: forward/backward clocks, newer-label guard & mixed retry', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('covers backward clock monotonicity, newer-label guards, mixed retry, and getActivePair bounds', async () => {
    const rs = useReviewStore.getState();
    rs.setActiveRound('r0', 'ls0', [], 'uncertain', 5);
    expect(useReviewStore.getState().activePairIndex).toBe(0);
    rs.setCandidatePairs([], 5);
    expect(useReviewStore.getState().activePairIndex).toBe(0);
    rs.setCandidatePairs([{ uid_l: '1', uid_r: '2' }, { uid_l: '3', uid_r: '4' }], 99);
    expect(useReviewStore.getState().activePairIndex).toBe(1);
    useReviewStore.setState({ activePairIndex: -1 });
    expect(useReviewStore.getState().getActivePair()).toBeNull();
    useReviewStore.setState({ activePairIndex: 2 });
    expect(useReviewStore.getState().getActivePair()).toBeNull();

    const nowSpy = vi.spyOn(Date, 'now');
    nowSpy.mockReturnValueOnce(5_000_000_000_000);
    const p1 = { uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default' };
    const e1 = useReviewStore.getState().recordDecision(p1, 'match');
    nowSpy.mockReturnValueOnce(1_000);
    const e2 = useReviewStore.getState().recordDecision(p1, 'non_match');
    expect(e2.timestamp).toBe(e1.timestamp + 1);

    const pk1 = generatePairKey('1', '2');
    useReviewStore.setState((s) => ({
      pendingSubmissions: {
        ...s.pendingSubmissions,
        [pk1]: { ...s.pendingSubmissions[pk1]!, timestamp: e1.timestamp },
      },
    }));
    useReviewStore.getState().markSubmissionPersisted(pk1, 'l1', e1.timestamp);
    expect(useReviewStore.getState().pendingSubmissions[pk1]).toBeDefined();
    useReviewStore.getState().markSubmissionFailed(pk1, 'blocked', e1.timestamp);
    expect(useReviewStore.getState().pendingSubmissions[pk1]?.status).toBe('pending');

    useUIStore.getState().setSelectedProject('p_retry_mix');
    const p2 = { uid_l: '3', uid_r: '4', src_l: 'default', src_r: 'default' };
    const p3 = { uid_l: '5', uid_r: '6', src_l: 'default', src_r: 'default' };
    const d1 = useReviewStore.getState().recordDecision(p1, 'match');
    const d2 = useReviewStore.getState().recordDecision(p2, 'match');
    useReviewStore.getState().recordDecision(p3, 'match');
    useReviewStore.getState().markSubmissionFailed(generatePairKey('1', '2'), 'e1', d1.timestamp);
    useReviewStore.getState().markSubmissionFailed(generatePairKey('3', '4'), 'e2', d2.timestamp);

    const seen: string[] = [];
    await useReviewStore.getState().retryFailedSubmissions(async (entry, ts) => {
      seen.push(entry.uid_l);
      useReviewStore.getState().markSubmissionPersisted(generatePairKey('1', '2'), 'ok1', ts);
      useReviewStore.getState().markSubmissionPersisted(generatePairKey('3', '4'), 'ok2', d2.timestamp);
    });
    expect(seen).toEqual(['1']);
    expect(useReviewStore.getState().isPersisting).toBe(false);

    const d4 = useReviewStore.getState().recordDecision(p1, 'match');
    const d5 = useReviewStore.getState().recordDecision(p2, 'match');
    useReviewStore.getState().markSubmissionFailed(generatePairKey('1', '2'), 'e4', d4.timestamp);
    useReviewStore.getState().markSubmissionFailed(generatePairKey('3', '4'), 'e5', d5.timestamp);
    const seenThrow: string[] = [];
    await useReviewStore.getState().retryFailedSubmissions(async (entry) => {
      seenThrow.push(entry.uid_l);
      useUIStore.getState().setSelectedProject('p_switched_throw');
      throw new Error('aborted');
    });
    expect(seenThrow).toEqual(['1']);
    expect(useReviewStore.getState().submissionErrors).toEqual([]);
    expect(useReviewStore.getState().isPersisting).toBe(false);
  });

  it('tracks forward wall-clock timestamps and skips re-recorded retries', async () => {
    vi.spyOn(Date, 'now').mockReturnValue(9_000_000_000_000);
    const pair = { uid_l: '1', uid_r: '2', src_l: 's', src_r: 's' };
    const rec = useReviewStore.getState().recordDecision(pair, 'match', 'KeepNote');
    expect(rec.timestamp).toBe(9_000_000_000_000);
    const pk = generatePairKey('1', '2', 's', 's');

    useReviewStore.setState({ labelsByPairKey: {}, labelledCount: 0 });
    useReviewStore.getState().markSubmissionPersisted(pk, 'l_bad', rec.timestamp - 1);
    expect(useReviewStore.getState().pendingSubmissions[pk]).toBeDefined();
    useReviewStore.getState().markSubmissionFailed(pk, 'bad', rec.timestamp - 1);
    expect(useReviewStore.getState().pendingSubmissions[pk]?.status).toBe('pending');
    useReviewStore.getState().markSubmissionPersisted(pk, 'l_ok', rec.timestamp);
    expect(useReviewStore.getState().labelsByPairKey[pk]?.note).toBe('KeepNote');

    const p2 = { uid_l: '3', uid_r: '4', src_l: 's', src_r: 's' };
    useReviewStore.getState().recordDecision(p2, 'match');
    let writes = 0;
    const unsub = useReviewStore.subscribe(() => {
      writes += 1;
    });
    await useReviewStore.getState().retryFailedSubmissions(async () => {});
    unsub();
    expect(writes).toBe(0);

    const pk2 = generatePairKey('3', '4', 's', 's');
    useReviewStore.getState().markSubmissionFailed(pk2, 'no-ts-err');
    expect(useReviewStore.getState().pendingSubmissions[pk2]?.status).toBe('failed');

    const p3 = { uid_l: '5', uid_r: '6', src_l: 's', src_r: 's' };
    const r3 = useReviewStore.getState().recordDecision(p3, 'match');
    const pk3 = generatePairKey('5', '6', 's', 's');
    useReviewStore.getState().markSubmissionFailed(pk3, 'err3', r3.timestamp);
    const retried: string[] = [];
    await useReviewStore.getState().retryFailedSubmissions(async (entry) => {
      retried.push(entry.uid_l);
      if (entry.uid_l === '3') {
        vi.spyOn(Date, 'now').mockReturnValue(9_000_000_000_500);
        const newer = useReviewStore.getState().recordDecision(p3, 'non_match');
        useReviewStore.getState().markSubmissionFailed(pk3, 'newer-err', newer.timestamp);
      }
    });
    expect(retried).toEqual(['3']);
  });
});

describe('useReviewStore fast-check properties: derivePairsFromRecordIds & resolveRoundStabilization', () => {
  it('round-trips formatted ticket record IDs with and without embedded colons', () => {
    const safeToken = fc.stringMatching(/^[a-zA-Z0-9_-]{1,12}$/);
    const uidWithOptionalColon = fc.oneof(
      safeToken,
      fc.tuple(safeToken, safeToken).map(([a, b]) => `${a}:${b}`),
    );
    fc.assert(
      fc.property(
        fc.array(
          fc.record({
            src_l: safeToken,
            uid_l: uidWithOptionalColon,
            src_r: safeToken,
            uid_r: uidWithOptionalColon,
          }),
          { minLength: 1, maxLength: 8 },
        ),
        (pairs) => {
          const tickets = pairs.map((p) => formatTicketRecordId(p));
          const knownSources = Array.from(new Set(pairs.flatMap((p) => [p.src_l, p.src_r])));
          const parsed = derivePairsFromRecordIds(tickets, knownSources);
          expect(parsed).toHaveLength(pairs.length);
          for (let i = 0; i < pairs.length; i += 1) {
            expect(isSamePair(parsed[i]!, pairs[i]!)).toBe(true);
          }
        },
      ),
      { numRuns: 100 },
    );
  });

  it('handles arbitrary record ID strings, src_/norm_ tokens, and same-source colon splits without throwing', () => {
    const seg = fc.stringMatching(/^[a-z0-9_]{1,8}$/);
    fc.assert(
      fc.property(
        fc.array(
          fc.oneof(
            fc.string({ maxLength: 32 }),
            fc.tuple(seg, seg, seg, seg, seg).map(([s, a, b, c, d]) => `${s}:${a}:${b}:${s}:${c}:${d}`),
            fc.tuple(seg, seg, seg, seg).map(([a, b, c, d]) => `src_${a}:${b}:x:norm_${c}:${d}`),
          ),
          { maxLength: 10 },
        ),
        (rawIds) => {
          const out = derivePairsFromRecordIds(rawIds, ['src_alpha', '   ', 'norm_beta']);
          for (const p of out) {
            expect(p.uid_l.length).toBeGreaterThan(0);
            expect(typeof p.uid_r).toBe('string');
            expect(Boolean(p.src_l)).toBe(true);
            expect(Boolean(p.src_r)).toBe(true);
          }
        },
      ),
      { numRuns: 100 },
    );
  });
});

describe('useReviewStore fast-check properties: resolveRoundStabilization', () => {
  it('enforces stabilization invariants across arbitrary round histories', () => {
    const roundArb = fc.record({
      id: fc.stringMatching(/^r_[0-9a-z]{1,6}$/),
      label_set_id: fc.constantFrom('ls_a', 'ls_b', null),
      status: fc.constantFrom('in_progress', 'completed', 'finished', 'retrained', 'failed'),
      started_at: fc.constantFrom('2026-11-01T00:00:00Z', '2026-11-02T00:00:00Z', '2026-11-03T00:00:00Z', null),
      round_number: fc.option(fc.integer({ min: 1, max: 20 }), { nil: undefined }),
      model_out_version: fc.constantFrom('v1', 'v2', null),
      pool_flip_rate: fc.oneof(
        fc.double({ min: -0.05, max: 0.25, noNaN: true }),
        fc.constant(Number.NaN),
        fc.constant(null),
      ),
      is_holdout: fc.boolean(),
      metrics_delta: fc.oneof(
        fc.constant(null),
        fc.record({
          positive_labels: fc.integer({ min: 0, max: 12 }),
          negative_labels: fc.integer({ min: 0, max: 12 }),
        }),
      ),
    });

    fc.assert(
      fc.property(
        fc.array(roundArb, { maxLength: 8 }),
        fc.boolean(),
        fc.boolean(),
        fc.option(fc.double({ min: 0, max: 0.05, noNaN: true }), { nil: null }),
        fc.option(
          fc.record({
            positive: fc.integer({ min: 0, max: 12 }),
            negative: fc.integer({ min: 0, max: 12 }),
          }),
          { nil: null },
        ),
        (rounds, isHoldout, isBridgeMode, activeFlip, labelCounts) => {
          const activeId = rounds[0]?.id ?? null;
          const res = resolveRoundStabilization(
            rounds,
            activeId,
            activeFlip,
            isHoldout,
            isBridgeMode,
            'ls_a',
            labelCounts,
          );
          if (isHoldout) {
            expect(res.prevPoolFlipRate).toBeNull();
            expect(res.convergedFlipRate).toBeNull();
            return;
          }
          if (isBridgeMode) {
            expect(res.convergedFlipRate).toBeNull();
          }
          if (res.convergedFlipRate !== null) {
            expect(isLowFlipRate(res.convergedFlipRate)).toBe(true);
            if (labelCounts !== null) {
              expect(labelCounts.positive).toBeGreaterThanOrEqual(5);
              expect(labelCounts.negative).toBeGreaterThanOrEqual(5);
            }
          }
        },
      ),
      { numRuns: 150 },
    );
  });
});

describe('useReviewStore: watcher idempotence, roundResumeByKey & clearRoundResumeState', () => {
  beforeEach(resetStores);

  it('keeps watcher singleton and ignores non-project UI store updates', () => {
    useUIStore.getState().setSelectedProject('proj_watch');
    expect(initActiveProjectWatcher()).toBeUndefined();
    useReviewStore.setState({ activeProjectId: 'manual_override' });
    useUIStore.getState().setSidebarCollapsed(true);
    expect(useReviewStore.getState().activeProjectId).toBe('manual_override');
  });

  it('initializes, prunes, and clears roundResumeByKey entries accurately', () => {
    const rs = useReviewStore.getState();
    rs.setRoundResumeState(':null', { resumedIdx: 1 });
    rs.setRoundResumeState('fresh', { resumedIdx: 4 });
    expect(useReviewStore.getState().roundResumeByKey['fresh']).toEqual({
      resumedIdx: 4,
      priorLabeled: null,
      decidedIdx: null,
    });

    rs.setActiveRound('r1', 'ls1', ['default:1:default:2']);
    expect(useReviewStore.getState().roundResumeByKey[':null']).toEqual({
      resumedIdx: 1,
      priorLabeled: null,
      decidedIdx: null,
    });

    rs.setRoundResumeState('proj:r1', { resumedIdx: 3, priorLabeled: 1, decidedIdx: [0] });
    rs.setRoundResumeState('other_key', { resumedIdx: 2, priorLabeled: 1, decidedIdx: [1] });
    rs.setActiveRound('r1', 'ls1', ['default:1:default:2']);
    expect(useReviewStore.getState().roundResumeByKey['proj:r1']).toBeDefined();

    rs.setActiveRound('r2', 'ls1', ['default:1:default:2']);
    expect(useReviewStore.getState().roundResumeByKey['proj:r1']).toBeUndefined();
    expect(useReviewStore.getState().roundResumeByKey['other_key']).toBeDefined();

    const refBefore = useReviewStore.getState().roundResumeByKey;
    rs.clearRoundResumeState('missing_key');
    expect(useReviewStore.getState().roundResumeByKey).toBe(refBefore);

    rs.clearRoundResumeState('other_key');
    expect(useReviewStore.getState().roundResumeByKey).toEqual({
      ':null': { resumedIdx: 1, priorLabeled: null, decidedIdx: null },
      fresh: { resumedIdx: 4, priorLabeled: null, decidedIdx: null },
    });

    rs.clearRoundResumeState();
    expect(useReviewStore.getState().roundResumeByKey).toEqual({});
  });
});

describe('useReviewStore: retryFailedSubmissions stale epoch, project, status & seq guards', () => {
  beforeEach(resetStores);

  it('aborts retry on epoch bump alone without resetting activeProjectId', async () => {
    const p1 = { uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default' };
    const p2 = { uid_l: '3', uid_r: '4', src_l: 'default', src_r: 'default' };
    const e1 = useReviewStore.getState().recordDecision(p1, 'match');
    const e2 = useReviewStore.getState().recordDecision(p2, 'match');
    const pk1 = generatePairKey('1', '2');
    useReviewStore.getState().markSubmissionFailed(pk1, 'err1', e1.timestamp);
    useReviewStore.getState().markSubmissionFailed(generatePairKey('3', '4'), 'err2', e2.timestamp);

    const seen: string[] = [];
    await useReviewStore.getState().retryFailedSubmissions(async (entry) => {
      seen.push(entry.uid_l);
      useUIStore.getState().resetUIStore();
      throw new Error('epoch_boom');
    });
    expect(seen).toEqual(['1']);
    expect(useReviewStore.getState().pendingSubmissions[pk1]?.retryCount).toBe(1);
    expect(useReviewStore.getState().submissionErrors).toHaveLength(2);
    expect(useReviewStore.getState().isPersisting).toBe(true);
  });

  it('aborts retry on activeProjectId change alone and skips non-failed items or stale seq', async () => {
    const p1 = { uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default' };
    const p2 = { uid_l: '3', uid_r: '4', src_l: 'default', src_r: 'default' };
    const pk1 = generatePairKey('1', '2');
    const pk2 = generatePairKey('3', '4');

    const failBoth = (): void => {
      const e1 = useReviewStore.getState().recordDecision(p1, 'match');
      const e2 = useReviewStore.getState().recordDecision(p2, 'match');
      useReviewStore.getState().markSubmissionFailed(pk1, 'e1', e1.timestamp);
      useReviewStore.getState().markSubmissionFailed(pk2, 'e2', e2.timestamp);
    };

    failBoth();
    const seenResolve: string[] = [];
    await useReviewStore.getState().retryFailedSubmissions(async (entry) => {
      seenResolve.push(entry.uid_l);
      useReviewStore.setState({ activeProjectId: 'proj_changed_a' });
    });
    expect(seenResolve).toEqual(['1']);
    expect(useReviewStore.getState().isPersisting).toBe(true);

    resetStores();
    failBoth();
    const seenStatus: string[] = [];
    await useReviewStore.getState().retryFailedSubmissions(async (entry) => {
      seenStatus.push(entry.uid_l);
      useReviewStore.setState((s) => ({
        pendingSubmissions: { ...s.pendingSubmissions, [pk2]: { ...s.pendingSubmissions[pk2]!, status: 'pending' } },
      }));
    });
    expect(seenStatus).toEqual(['1']);

    resetStores();
    const e1 = useReviewStore.getState().recordDecision(p1, 'match');
    useReviewStore.getState().markSubmissionFailed(pk1, 'e1', e1.timestamp);
    let releaseFirst!: () => void;
    let releaseSecond!: () => void;
    const run1 = useReviewStore.getState().retryFailedSubmissions(
      () => new Promise<void>((r) => {
        releaseFirst = r;
      }),
    );
    useReviewStore.setState({ isPersisting: false });
    const run2 = useReviewStore.getState().retryFailedSubmissions(
      () => new Promise<void>((r) => {
        releaseSecond = r;
      }),
    );
    releaseFirst();
    await run1;
    expect(useReviewStore.getState().isPersisting).toBe(true);
    releaseSecond();
    await run2;
    expect(useReviewStore.getState().isPersisting).toBe(false);
  });
});

describe('useReviewStore: fresh module initialization, toggleHideScores & edge guards', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.resetModules();
  });

  it('initializes defaults, microtask project watcher, toggleHideScores, resume state, and submission actions on fresh import', async () => {
    vi.resetModules();
    const { useReviewStore: freshReview, initActiveProjectWatcher: freshInit } = await import('./useReviewStore');
    const { useUIStore: freshUI } = await import('./useUIStore');

    expect(freshReview.getState().isPersisting).toBe(false);
    expect(freshReview.getState().hideScores).toBe(true);

    await new Promise<void>((r) => {
      queueMicrotask(r);
    });
    expect(freshInit()).toBeUndefined();
    freshUI.getState().setSelectedProject('proj_micro');
    expect(freshReview.getState().activeProjectId).toBe('proj_micro');

    freshReview.getState().toggleHideScores();
    expect(freshReview.getState().hideScores).toBe(false);
    const staged = freshReview.getState().recordDecision({ uid_l: '10', uid_r: '20' }, 'match');
    expect(staged.scores_visible).toBe(true);
    freshReview.getState().toggleHideScores();
    expect(freshReview.getState().hideScores).toBe(true);

    freshReview.getState().setRoundResumeState('k1', { resumedIdx: 3 });
    expect(freshReview.getState().roundResumeByKey['k1']?.resumedIdx).toBe(3);
    freshReview.getState().clearRoundResumeState('k1');
    expect(freshReview.getState().roundResumeByKey['k1']).toBeUndefined();

    const pk = freshReview.getState().getPairKey('10', '20');
    freshReview.getState().markSubmissionFailed(pk, 'err_fresh', staged.timestamp);
    expect(freshReview.getState().pendingSubmissions[pk]?.status).toBe('failed');
    freshReview.getState().markSubmissionPersisted(pk, 'lbl_fresh', staged.timestamp);
    expect(freshReview.getState().pendingSubmissions[pk]).toBeUndefined();
  });

  it('skips microtask watcher setup safely when queueMicrotask is undefined', async () => {
    vi.resetModules();
    vi.stubGlobal('queueMicrotask', undefined);
    const { useReviewStore: freshReview, initActiveProjectWatcher: freshInit } = await import('./useReviewStore');
    const { useUIStore: freshUI } = await import('./useUIStore');

    freshUI.getState().setSelectedProject('proj_no_micro');
    expect(freshReview.getState().activeProjectId).toBeNull();

    const unsub = freshInit();
    expect(typeof unsub).toBe('function');
    freshUI.getState().setSelectedProject('proj_manual_watch');
    expect(freshReview.getState().activeProjectId).toBe('proj_manual_watch');
    unsub?.();
  });

  it('toggles hideScores, handles localStorage errors/empty values, and checks getActivePair boundaries', () => {
    useReviewStore.setState({ reviewerId: 'fallback_rev' });
    expect(useReviewStore.getState().hideScores).toBe(true);
    useReviewStore.getState().toggleHideScores();
    expect(useReviewStore.getState().hideScores).toBe(false);

    vi.spyOn(Storage.prototype, 'getItem').mockImplementationOnce(() => {
      throw new Error('storage blocked');
    });
    const pair = { uid_l: '1', uid_r: '2', src_l: 's', src_r: 's' };
    const e1 = useReviewStore.getState().recordDecision(pair, 'match');
    expect(e1.reviewer).toBe('fallback_rev');
    expect(e1.scores_visible).toBe(true);

    localStorage.setItem('fuse_reviewer_name', '');
    const e2 = useReviewStore.getState().recordDecision(pair, 'non_match');
    expect(e2.reviewer).toBe('fallback_rev');

    useReviewStore.getState().setCandidatePairs([pair]);
    expect(useReviewStore.getState().getActivePair()).toEqual(pair);
    useReviewStore.setState({ activePairIndex: -1 });
    expect(useReviewStore.getState().getActivePair()).toBeNull();
    useReviewStore.setState({ activePairIndex: 1 });
    expect(useReviewStore.getState().getActivePair()).toBeNull();
  });
});
