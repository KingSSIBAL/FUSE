// @vitest-environment node
import { describe, it, expect, beforeEach } from 'vitest';
import { useJobProgressStore } from './useJobProgressStore';
import { useJobStore } from './useJobStore';
import {
  useReviewStore,
  isHoldoutRound,
  isLowFlipRate,
  resolveRoundStabilization,
  generatePairKey,
  formatTicketRecordId,
  isSamePair,
  derivePairsFromRecordIds,
} from './useReviewStore';
import { useUIStore } from './useUIStore';

function resetStores(): void {
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useReviewStore.getState().resetReviewStore();
}

describe('useReviewStore utils: pair formatting, symmetric matching & navigation', () => {
  beforeEach(resetStores);

  it('validates pair formatting, symmetric matching, holdout detection, and navigation bounds', () => {
    expect(isHoldoutRound({ label_set_kind: 'holdout' })).toBe(true);
    expect(isHoldoutRound({ metrics_delta: { kind: 'holdout_4band' } })).toBe(true);
    expect(isHoldoutRound({ label_set_kind: 'human' })).toBe(false);
    expect(generatePairKey('1', '2')).toBe('default:::1:::default:::2');
    expect(formatTicketRecordId({ uid_l: '1', uid_r: '2' })).toBe('default:1:default:2');
    expect(formatTicketRecordId({ uid_l: 'a:1', uid_r: '2', src_l: 's1', src_r: 's2' })).toBe('s1:::a:1:::s2:::2');
    expect(
      isSamePair({ uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'b' }, { uid_l: '2', uid_r: '1', src_l: 'b', src_r: 'a' }),
    ).toBe(true);
    expect(
      isSamePair({ uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'b' }, { uid_l: '2', uid_r: '1', src_l: 'a', src_r: 'b' }),
    ).toBe(false);

    const parsed = derivePairsFromRecordIds([
      'alpha:::10:::beta:::20',
      'crm:org:1:crm:org:2',
      'src_a:urn:3:src_b:201',
      'srcA:100:srcB:200',
      '500:600',
      '999',
    ]);
    expect(parsed).toEqual([
      { src_l: 'alpha', uid_l: '10', src_r: 'beta', uid_r: '20' },
      { src_l: 'crm', uid_l: 'org:1', src_r: 'crm', uid_r: 'org:2' },
      { src_l: 'src_a', uid_l: 'urn:3', src_r: 'src_b', uid_r: '201' },
      { src_l: 'srcA', uid_l: '100', src_r: 'srcB', uid_r: '200' },
      { src_l: 'default', uid_l: '500', src_r: 'default', uid_r: '600' },
      { src_l: 'default', uid_l: '999', src_r: 'default', uid_r: '' },
    ]);

    const rs = useReviewStore.getState();
    rs.setActiveRound('r1', 'ls1', ['default:1:default:2', 'default:3:default:4']);
    expect(rs.prevPair()).toBe(false);
    expect(rs.nextPair()).toBe(true);
    expect(rs.nextPair()).toBe(false);
    expect(rs.prevPair()).toBe(true);
    rs.toggleHideScores();
    expect(useReviewStore.getState().hideScores).toBe(false);
  });
});

describe('derivePairsFromRecordIds & resolveRoundStabilization', () => {
  beforeEach(resetStores);

  it('splits cross-source colon UIDs cleanly using knownSources and src_*/norm_* case-insensitive prefixes', () => {
    const crossSourceColonParsed = derivePairsFromRecordIds(
      ['crm:cust:100:erp:vend:200', 'src_crm:acct:9:norm_erp:inv:42', 'SALES_A:ord:1:sales_b:ord:2'],
      ['crm', 'erp', 'Sales_A', 'Sales_B'],
    );
    expect(crossSourceColonParsed).toEqual([
      { src_l: 'crm', uid_l: 'cust:100', src_r: 'erp', uid_r: 'vend:200' },
      { src_l: 'src_crm', uid_l: 'acct:9', src_r: 'norm_erp', uid_r: 'inv:42' },
      { src_l: 'SALES_A', uid_l: 'ord:1', src_r: 'sales_b', uid_r: 'ord:2' },
    ]);
  });

  it('filters resolveRoundStabilization to retrained rounds, label_set_id scope, and min-label floor', () => {
    const okMeta = { positive_labels: 5, negative_labels: 5 };
    const withUnretrainedGap = [
      {
        id: 'r3',
        label_set_id: 'set_1',
        round_number: 3,
        status: 'completed',
        model_out_version: 'v3',
        pool_flip_rate: 0.003,
        started_at: '2026-01-03T00:00:00Z',
        metrics_delta: okMeta,
      },
      {
        id: 'r2_unretrained',
        label_set_id: 'set_1',
        round_number: 2,
        status: 'completed',
        model_out_version: null,
        pool_flip_rate: null,
        started_at: '2026-01-02T00:00:00Z',
      },
      {
        id: 'r1',
        label_set_id: 'set_1',
        round_number: 1,
        status: 'completed',
        model_out_version: 'v2',
        pool_flip_rate: 0.004,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: okMeta,
      },
    ];
    expect(resolveRoundStabilization(withUnretrainedGap, 'r3', 0.003)).toEqual({
      prevPoolFlipRate: 0.004,
      convergedFlipRate: 0.003,
    });

    const missingModelOut = [
      {
        id: 'r2',
        label_set_id: 'set_1',
        round_number: 2,
        status: 'completed',
        model_out_version: null,
        pool_flip_rate: 0.0,
        started_at: '2026-01-02T00:00:00Z',
        metrics_delta: okMeta,
      },
      {
        id: 'r1',
        label_set_id: 'set_1',
        round_number: 1,
        status: 'completed',
        model_out_version: null,
        pool_flip_rate: 0.0,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: okMeta,
      },
    ];
    expect(resolveRoundStabilization(missingModelOut, 'r2', 0.0)).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });

    const mixedSets = [
      {
        id: 'rs_b',
        label_set_id: 'set_2',
        round_number: 2,
        status: 'completed',
        model_out_version: 'v3',
        pool_flip_rate: 0.002,
        started_at: '2026-01-02T00:00:00Z',
        metrics_delta: okMeta,
      },
      {
        id: 'rs_a',
        label_set_id: 'set_1',
        round_number: 1,
        status: 'completed',
        model_out_version: 'v2',
        pool_flip_rate: 0.003,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: okMeta,
      },
    ];
    expect(resolveRoundStabilization(mixedSets, 'rs_b', 0.002, false, false, 'set_2')).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });
  });
});

describe('resolveRoundStabilization min-label floor (#7-UI, R5)', () => {
  beforeEach(resetStores);

  it('enforces minimum pos/neg label floors for resolveRoundStabilization (#7-UI, R5)', () => {
    const lowPos = [
      {
        id: 'lp_2',
        label_set_id: 'set_1',
        round_number: 2,
        status: 'completed',
        model_out_version: 'v3',
        pool_flip_rate: 0.002,
        started_at: '2026-01-02T00:00:00Z',
        metrics_delta: { positive_labels: 4, negative_labels: 8 },
      },
      {
        id: 'lp_1',
        label_set_id: 'set_1',
        round_number: 1,
        status: 'completed',
        model_out_version: 'v2',
        pool_flip_rate: 0.003,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: { positive_labels: 4, negative_labels: 5 },
      },
    ];
    expect(resolveRoundStabilization(lowPos, 'lp_2', 0.002, false, false, 'set_1')).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });
    const lowNeg = [
      {
        id: 'ln_2',
        label_set_id: 'set_1',
        round_number: 2,
        status: 'completed',
        model_out_version: 'v3',
        pool_flip_rate: 0.002,
        started_at: '2026-01-02T00:00:00Z',
        metrics_delta: { positive_labels: 8, negative_labels: 4 },
      },
      {
        id: 'ln_1',
        label_set_id: 'set_1',
        round_number: 1,
        status: 'completed',
        model_out_version: 'v2',
        pool_flip_rate: 0.003,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: { positive_labels: 5, negative_labels: 4 },
      },
    ];
    expect(resolveRoundStabilization(lowNeg, 'ln_2', 0.002, false, false, 'set_1')).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });
    expect(resolveRoundStabilization(lowNeg, 'ln_2', 0.002, false, false, 'set_1', { positive: 5, negative: 5 })).toEqual(
      { prevPoolFlipRate: 0.003, convergedFlipRate: 0.002 },
    );
  });
});

describe('useReviewStore utils: stabilization modes, isSamePair fields & parser boundaries', () => {
  beforeEach(resetStores);

  it('verifies isHoldoutRound, isLowFlipRate, resolveRoundStabilization modes, and isSamePair fields', () => {
    expect(isHoldoutRound(null)).toBe(false);
    expect(isHoldoutRound({ is_holdout: true })).toBe(true);
    expect(isHoldoutRound({ is_holdout: false, metrics_delta: null })).toBe(false);

    expect(isLowFlipRate(0)).toBe(true);
    expect(isLowFlipRate(0.0099)).toBe(true);
    expect(isLowFlipRate(0.01)).toBe(false);
    expect(isLowFlipRate(-0.001)).toBe(false);
    expect(isLowFlipRate(Number.NaN)).toBe(false);
    expect(isLowFlipRate(null)).toBe(false);

    const okLabels = { positive_labels: 6, negative_labels: 6 };
    const rounds = [
      {
        id: 'r_hold',
        status: 'completed',
        is_holdout: true,
        model_out_version: 'v4',
        pool_flip_rate: 0.001,
        metrics_delta: okLabels,
      },
      {
        id: 'r_b',
        status: 'retrained',
        model_out_version: 'v3',
        pool_flip_rate: 0.002,
        started_at: '2026-01-02T00:00:00Z',
        metrics_delta: okLabels,
      },
      {
        id: 'r_a',
        status: 'finished',
        model_out_version: 'v2',
        pool_flip_rate: 0.003,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: okLabels,
      },
    ];
    expect(resolveRoundStabilization(rounds, 'r_b', 0.002, true, false)).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });
    expect(resolveRoundStabilization(rounds, 'r_b', 0.002, false, true)).toEqual({
      prevPoolFlipRate: 0.003,
      convergedFlipRate: null,
    });
    expect(resolveRoundStabilization(rounds, 'r_a', 0.003, false, false)).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: 0.003,
    });
    expect(resolveRoundStabilization(rounds, 'r_b', 0.05, false, false)).toEqual({
      prevPoolFlipRate: 0.003,
      convergedFlipRate: null,
    });
    expect(resolveRoundStabilization(rounds, undefined, null, false, false)).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: 0.002,
    });

    const tied = [
      { id: 'newest', status: 'completed', model_out_version: 'v2', pool_flip_rate: 0.001, metrics_delta: okLabels },
      { id: 'oldest', status: 'completed', model_out_version: 'v1', pool_flip_rate: 0.005, metrics_delta: okLabels },
    ];
    expect(resolveRoundStabilization(tied, 'newest', null)).toEqual({
      prevPoolFlipRate: 0.005,
      convergedFlipRate: 0.001,
    });

    const base = { uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'b' };
    expect(isSamePair(base, { uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'b' })).toBe(true);
    expect(isSamePair(base, { uid_l: 'X', uid_r: '2', src_l: 'a', src_r: 'b' })).toBe(false);
    expect(isSamePair(base, { uid_l: '1', uid_r: 'X', src_l: 'a', src_r: 'b' })).toBe(false);
    expect(isSamePair(base, { uid_l: '1', uid_r: '2', src_l: 'X', src_r: 'b' })).toBe(false);
    expect(isSamePair(base, { uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'X' })).toBe(false);
    expect(isSamePair(base, { uid_l: '2', uid_r: '1', src_l: 'b', src_r: 'a' })).toBe(true);
    expect(isSamePair(base, { uid_l: '2', uid_r: 'X', src_l: 'b', src_r: 'a' })).toBe(false);
    expect(isSamePair(base, { uid_l: '2', uid_r: '1', src_l: 'X', src_r: 'a' })).toBe(false);
    expect(isSamePair(base, { uid_l: '2', uid_r: '1', src_l: 'b', src_r: 'X' })).toBe(false);
    expect(generatePairKey('1', '2', '', '')).toBe('default:::1:::default:::2');

    expect(
      derivePairsFromRecordIds(
        ['crm_v2:u1:crm:u2', 'default:a:b:crm:c', 'a::::::b:::c', 's1:u1:s2:u2:s1'],
        ['  ', 'crm', 'crm_v2'],
      ),
    ).toEqual([
      { src_l: 'crm_v2', uid_l: 'u1', src_r: 'crm', uid_r: 'u2' },
      { src_l: 'default', uid_l: 'a:b', src_r: 'crm', uid_r: 'c' },
      { src_l: 's1', uid_l: 'u1', src_r: 's2', uid_r: 'u2:s1' },
    ]);
  });
});

describe('useReviewStore utils: started_at tie-breakers & prefix boundary parsing', () => {
  beforeEach(resetStores);

  it('covers started_at tie-breakers and swapped mismatch', () => {
    expect(isHoldoutRound({ metrics_delta: { kind: 'other' } })).toBe(false);
    expect(isHoldoutRound({ metrics_delta: 'text' })).toBe(false);

    const okLabels = { positive_labels: 6, negative_labels: 6 };
    const tieRounds = [
      {
        id: 'in_prog',
        status: 'in_progress',
        round_number: 3,
        model_out_version: 'v3',
        pool_flip_rate: 0.001,
        metrics_delta: okLabels,
      },
      {
        id: 'nan_r',
        status: 'completed',
        round_number: 4,
        model_out_version: 'v4',
        pool_flip_rate: Number.NaN,
        metrics_delta: okLabels,
      },
      {
        id: 'r_late',
        status: 'completed',
        round_number: 1,
        model_out_version: 'v2',
        pool_flip_rate: 0.002,
        started_at: '2026-01-02T00:00:00Z',
        metrics_delta: okLabels,
      },
      {
        id: 'r_early',
        status: 'completed',
        round_number: 1,
        model_out_version: 'v1',
        pool_flip_rate: 0.004,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: okLabels,
      },
    ];
    expect(resolveRoundStabilization(tieRounds, 'r_late', null)).toEqual({
      prevPoolFlipRate: 0.004,
      convergedFlipRate: 0.002,
    });
    expect(resolveRoundStabilization(tieRounds, 'r_early', null)).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: 0.002,
    });
    expect(resolveRoundStabilization([tieRounds[2]!], 'r_late', 0.002)).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });

    const mixedStarted = [
      {
        id: 'r_null_s',
        status: 'completed',
        model_out_version: 'v2',
        pool_flip_rate: 0.001,
        started_at: null,
        metrics_delta: okLabels,
      },
      {
        id: 'r_has_s',
        status: 'completed',
        model_out_version: 'v1',
        pool_flip_rate: 0.006,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: okLabels,
      },
    ];
    expect(resolveRoundStabilization(mixedStarted, 'r_null_s', null)).toEqual({
      prevPoolFlipRate: 0.006,
      convergedFlipRate: 0.001,
    });

    expect(
      isSamePair({ uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'b' }, { uid_l: 'X', uid_r: '1', src_l: 'b', src_r: 'a' }),
    ).toBe(false);
  });
});

describe('derivePairsFromRecordIds knownSources & fallback prefix boundaries', () => {
  beforeEach(resetStores);

  it('covers knownSources & fallback prefix boundary parsing', () => {

    expect(
      derivePairsFromRecordIds(
        ['crm:u1:u2:norm_crm:u3', 'crm_long:a:b:crm_long:c', 'crm:a:crm:'],
        ['  crm  ', 'crm_long', 'src_', 'my_src_x'],
      ),
    ).toEqual([
      { src_l: 'crm', uid_l: 'u1:u2', src_r: 'norm_crm', uid_r: 'u3' },
      { src_l: 'crm_long', uid_l: 'a:b', src_r: 'crm_long', uid_r: 'c' },
      { src_l: 'crm', uid_l: 'a', src_r: 'crm', uid_r: '' },
    ]);
    expect(
      derivePairsFromRecordIds(['src_a:u1:src_b:u2:u3', 'foo:u1:src_b:u2:u3', 'src_a:u1:u2:u3:src_b', 'a:b:c:a']),
    ).toEqual([
      { src_l: 'src_a', uid_l: 'u1', src_r: 'src_b', uid_r: 'u2:u3' },
      { src_l: 'foo', uid_l: 'u1', src_r: 'src_b', uid_r: 'u2:u3' },
      { src_l: 'src_a', uid_l: 'u1', src_r: 'u2', uid_r: 'u3:src_b' },
      { src_l: 'a', uid_l: 'b', src_r: 'c', uid_r: 'a' },
    ]);

    const okMeta = { positive_labels: 6, negative_labels: 6 };
    const orderedByStarted = [
      {
        id: 'r_early',
        status: 'completed',
        model_out_version: 'v1',
        pool_flip_rate: 0.004,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: okMeta,
      },
      {
        id: 'r_late',
        status: 'completed',
        model_out_version: 'v2',
        pool_flip_rate: 0.002,
        started_at: '2026-01-02T00:00:00Z',
        metrics_delta: okMeta,
      },
    ];
    expect(resolveRoundStabilization(orderedByStarted, 'r_late', null)).toEqual({
      prevPoolFlipRate: 0.004,
      convergedFlipRate: 0.002,
    });
    expect(resolveRoundStabilization(orderedByStarted, 'missing_id', null)).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: 0.002,
    });

    expect(derivePairsFromRecordIds(['foo_bar:a:b:foo_bar:c'], ['foo_src_bar'])).toEqual([
      { src_l: 'foo_bar', uid_l: 'a:b', src_r: 'foo_bar', uid_r: 'c' },
    ]);
    expect(derivePairsFromRecordIds(['a:b:u1:a:b:u2'], ['a', 'a:b'])).toEqual([
      { src_l: 'a:b', uid_l: 'u1', src_r: 'a:b', uid_r: 'u2' },
    ]);
    expect(derivePairsFromRecordIds(['crm:a:b:erp:'], ['crm', 'erp'])).toEqual([
      { src_l: 'crm', uid_l: 'a', src_r: 'b', uid_r: 'erp:' },
    ]);
    expect(derivePairsFromRecordIds(['a:u1:a:u2:u3', 'a:a:b:c'])).toEqual([
      { src_l: 'a', uid_l: 'u1', src_r: 'a', uid_r: 'u2:u3' },
      { src_l: 'a', uid_l: 'a', src_r: 'b', uid_r: 'c' },
    ]);
  });

  it('covers negative/NaN metric counts, default sources in isSamePair, and empty-segment pair IDs', () => {
    const badMeta = [
      {
        id: 'r2',
        status: 'completed',
        model_out_version: 'v2',
        pool_flip_rate: 0.001,
        metrics_delta: { positive_labels: -1, negative_labels: Number.NaN },
      },
      {
        id: 'r1',
        status: 'completed',
        model_out_version: 'v1',
        pool_flip_rate: 0.002,
        metrics_delta: { positive_labels: '5', negative_labels: 10 },
      },
    ];
    expect(resolveRoundStabilization(badMeta, 'r2', 0.001)).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });

    expect(isSamePair({ uid_l: '1', uid_r: '2' }, { uid_l: '2', uid_r: '1' })).toBe(true);
    expect(isSamePair({ uid_l: '1', uid_r: '2', src_l: '', src_r: '' }, { uid_l: '1', uid_r: '2' })).toBe(true);

    expect(derivePairsFromRecordIds([':::1::::::2', ':1::2', ':only_r', ':::'])).toEqual([
      { src_l: 'default', uid_l: '1', src_r: 'default', uid_r: '2' },
      { src_l: 'default', uid_l: '1', src_r: 'default', uid_r: '2' },
      { src_l: 'default', uid_l: ':only_r', src_r: 'default', uid_r: 'only_r' },
    ]);
  });
});
