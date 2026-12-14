// @vitest-environment node
import { describe, it, expect } from 'vitest';
import { derivePairsFromRecordIds, resolveRoundStabilization } from './reviewPairUtils';

describe('reviewPairUtils: resolveRoundStabilization sort & scoping boundaries', () => {
  const okMeta = { positive_labels: 6, negative_labels: 6 };

  it('orders by round_number ahead of started_at and breaks equal started_at ties by reverse index', () => {
    const numVsStarted = [
      {
        id: 'r1',
        label_set_id: 'ls_1',
        round_number: 1,
        status: 'completed',
        model_out_version: 'v1',
        pool_flip_rate: 0.004,
        started_at: '2026-01-02T00:00:00Z',
        metrics_delta: okMeta,
      },
      {
        id: 'r2',
        label_set_id: 'ls_1',
        round_number: 2,
        status: 'completed',
        model_out_version: 'v2',
        pool_flip_rate: 0.002,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: okMeta,
      },
    ];
    expect(resolveRoundStabilization(numVsStarted, 'r2')).toEqual({
      prevPoolFlipRate: 0.004,
      convergedFlipRate: 0.002,
    });

    const sameStarted = [
      {
        id: 'r_new',
        label_set_id: 'ls_1',
        status: 'completed',
        model_out_version: 'v2',
        pool_flip_rate: 0.002,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: okMeta,
      },
      {
        id: 'r_old',
        label_set_id: 'ls_1',
        status: 'completed',
        model_out_version: 'v1',
        pool_flip_rate: 0.004,
        started_at: '2026-01-01T00:00:00Z',
        metrics_delta: okMeta,
      },
    ];
    expect(resolveRoundStabilization(sameStarted, 'r_new')).toEqual({
      prevPoolFlipRate: 0.004,
      convergedFlipRate: 0.002,
    });
  });

  it('scopes label_set_id via activeRound, explicit activeLabelSetId, and last completed fallback', () => {
    const rounds = [
      {
        id: 'r_s2_only',
        label_set_id: 'set_2',
        round_number: 3,
        status: 'completed',
        model_out_version: 'v3',
        pool_flip_rate: 0.004,
        metrics_delta: okMeta,
      },
      {
        id: 'r_s1_a',
        label_set_id: 'set_1',
        round_number: 1,
        status: 'completed',
        model_out_version: 'v1',
        pool_flip_rate: 0.002,
        metrics_delta: okMeta,
      },
      {
        id: 'r_s1_b',
        label_set_id: 'set_1',
        round_number: 2,
        status: 'completed',
        model_out_version: 'v2',
        pool_flip_rate: 0.003,
        metrics_delta: okMeta,
      },
    ];
    expect(resolveRoundStabilization(rounds, 'r_s1_b')).toEqual({
      prevPoolFlipRate: 0.002,
      convergedFlipRate: 0.003,
    });
    expect(resolveRoundStabilization(rounds, 'r_s2_only', undefined, false, false, 'set_1')).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: 0.003,
    });

    const singlePerSet = [rounds[1]!, rounds[0]!];
    expect(resolveRoundStabilization(singlePerSet)).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });
  });
});

describe('reviewPairUtils: resolveRoundStabilization active floor boundary', () => {
  const okMeta = { positive_labels: 6, negative_labels: 6 };

  it('checks stabilization label floor on active idx === 0 even when lastRound meets floor', () => {
    const rounds = [
      {
        id: 'r_low',
        label_set_id: 'ls_1',
        round_number: 1,
        status: 'completed',
        model_out_version: 'v1',
        pool_flip_rate: 0.002,
        metrics_delta: { positive_labels: 2, negative_labels: 2 },
      },
      {
        id: 'r_ok',
        label_set_id: 'ls_1',
        round_number: 2,
        status: 'completed',
        model_out_version: 'v2',
        pool_flip_rate: 0.003,
        metrics_delta: okMeta,
      },
    ];
    expect(resolveRoundStabilization(rounds, 'r_low')).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });
  });
});

describe('reviewPairUtils: derivePairsFromRecordIds prefix & fallback boundaries', () => {
  it('enforces anchored src_/norm_ stripping, skips empty prefix tokens, and handles p.length === 4/6', () => {
    expect(derivePairsFromRecordIds(['foo_src_bar:a:b:foo_bar:c'], ['foo_src_bar'])).toEqual([
      { src_l: 'foo_src_bar', uid_l: 'a', src_r: 'b', uid_r: 'foo_bar:c' },
    ]);

    expect(derivePairsFromRecordIds([':a:b::c'], ['src_'])).toEqual([
      { src_l: 'default', uid_l: 'a', src_r: 'b', uid_r: ':c' },
    ]);

    expect(derivePairsFromRecordIds(['a::a:d'])).toEqual([
      { src_l: 'a', uid_l: 'a::a:d', src_r: 'a', uid_r: 'd' },
    ]);

    expect(derivePairsFromRecordIds(['crm:u1:crm:u2:crm:u3'])).toEqual([
      { src_l: 'crm', uid_l: 'u1', src_r: 'crm', uid_r: 'u2:crm:u3' },
    ]);

    expect(derivePairsFromRecordIds(['src_a::src_b:d', 'foo:u1:u2:src_b:u3', 'src_a:u1:src_b:u2:src_c:u3'])).toEqual([
      { src_l: 'src_a', uid_l: 'src_a::src_b:d', src_r: 'src_b', uid_r: 'd' },
      { src_l: 'foo', uid_l: 'u1', src_r: 'u2', uid_r: 'src_b:u3' },
      { src_l: 'src_a', uid_l: 'u1', src_r: 'src_b', uid_r: 'u2:src_c:u3' },
    ]);
  });
});
