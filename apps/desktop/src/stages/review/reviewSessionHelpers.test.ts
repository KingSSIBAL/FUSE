// @vitest-environment node
import { beforeEach, describe, expect, it } from 'vitest';
import type { ModelVersionSummary, ReviewRoundDetailResponse } from '@/api/generated/model';
import { useReviewStore } from '@/state/useReviewStore';
import {
  buildInitialActiveRoundData,
  countCompletedPairs,
  extractModelF1,
  extractModelRows,
  getExistingLabel,
  parseCiBounds,
  readDecidedIndices,
  readExtraField,
  resolveModelPairMetrics,
  resumeKey,
  toId,
  type ActiveRoundData,
} from './reviewSessionHelpers';

describe('reviewSessionHelpers: model metrics, CI bounds & label counting', () => {
  beforeEach(() => {
    useReviewStore.getState().resetReviewStore();
  });

  it('parses CI bounds, IDs, extra fields, model rows, and model F1 variants', () => {
    expect(parseCiBounds(null)).toBeNull();
    expect(parseCiBounds({ lower: Number.NaN, upper: 0.9 })).toBeNull();
    expect(parseCiBounds({ lower: 0.8, upper: 0.95 })).toEqual({ lower: 0.8, upper: 0.95 });

    expect(toId('abc')).toBe('abc');
    expect(toId(42)).toBe('42');
    expect(toId(null)).toBe('');
    expect(readExtraField(null, 'x')).toBeUndefined();
    expect(readExtraField({ foo: 'bar' }, 'foo')).toBe('bar');

    const m1: ModelVersionSummary = {
      version: 'v1',
      kind: 'em',
      parent_version: null,
      label_count: 0,
      threshold_weight: 2.0,
      applied: true,
      created_at: '2026-11-01T00:00:00Z',
    };
    expect(extractModelRows(null)).toEqual([]);
    expect(extractModelRows([m1])).toEqual([m1]);
    expect(extractModelRows({ rows: [m1], total: 1, next_offset: null })).toEqual([m1]);
    type PagedModel = { rows: ModelVersionSummary[]; total: number; next_offset: null };
    expect(extractModelRows({ items: [m1] } as unknown as PagedModel)).toEqual([m1]);
    expect(extractModelRows({} as unknown as PagedModel)).toEqual([]);

    expect(extractModelF1(undefined)).toBeUndefined();
    expect(extractModelF1({ ...m1, metrics: { f1: 0 } })).toBeUndefined();
    expect(extractModelF1({ ...m1, label_count: 10, metrics: { f1: 0.91 } })).toBe(0.91);
    const withJson = { ...m1, label_count: 5, ...{ metrics_json: { cluster_metrics: { f1: 0.84 } } } };
    expect(extractModelF1(withJson)).toBe(0.84);
    expect(extractModelF1({ ...m1, label_count: 5, ...{ f1: 0.77 } })).toBe(0.77);
  });

  it('resolves model pair metrics, counts completed pairs, and builds initial active round data', () => {
    const base: ModelVersionSummary = {
      version: 'v1',
      kind: 'em',
      parent_version: null,
      label_count: 10,
      threshold_weight: 2.0,
      applied: true,
      created_at: '2026-11-01T00:00:00Z',
      metrics: { f1: 0.8 },
    };
    const next: ModelVersionSummary = {
      version: 'v2',
      kind: 'active',
      parent_version: 'v1',
      label_count: 20,
      threshold_weight: 3.5,
      applied: false,
      created_at: '2026-11-02T00:00:00Z',
      metrics: { f1: 0.9, baseline_f1: 0.82 },
    };
    expect(resolveModelPairMetrics([base, next], 'v2', null)).toEqual({ outF1: 0.9, inF1: 0.82, drift: 1.5 });
    expect(resolveModelPairMetrics([base], 'v99', 'v1')).toEqual({ outF1: undefined, inF1: 0.8, drift: undefined });

    const pairs = [
      { uid_l: '1', uid_r: '2', src_l: 's', src_r: 's' },
      { uid_l: '3', uid_r: '4', src_l: 's', src_r: 's' },
      { uid_l: '5', uid_r: '6', src_l: 's', src_r: 's' },
    ];
    useReviewStore.getState().recordDecision({ uid_l: '2', uid_r: '1', src_l: 's', src_r: 's' }, 'match');
    useReviewStore.getState().recordDecision({ uid_l: '5', uid_r: '6', src_l: 's', src_r: 's' }, 'non_match');
    expect(getExistingLabel(useReviewStore.getState(), '1', '2', 's', 's')).toBeDefined();
    expect(resumeKey('p1', 'r1')).toBe('p1:r1');
    expect(resumeKey(null, undefined)).toBe(':');
    expect(countCompletedPairs(pairs, 1, null, new Set([1]))).toBe(3);
    expect(countCompletedPairs(pairs, 1, null, null)).toBe(2);
    expect(countCompletedPairs(pairs, 1, 1, null)).toBe(2);

    const active: ReviewRoundDetailResponse = {
      id: 'r2',
      label_set_id: 'ls1',
      label_set_kind: 'human',
      model_in_version: 'v1',
      model_out_version: 'v2',
      status: 'completed',
      current_index: 2,
      labeled_count: 5,
      record_ids: [],
      pool_pair_flips: 1,
      pool_flip_rate: 0.005,
      started_at: '2026-11-02T00:00:00Z',
      finished_at: '2026-11-02T01:00:00Z',
      metrics_delta: { decided_indices: [0, 2, 'bad'], n_per_band: 50 },
    };
    expect(readDecidedIndices(active)).toEqual(new Set([0, 2]));
    expect(readDecidedIndices({ ...active, metrics_delta: null })).toBeNull();

    const prev: ActiveRoundData = {
      id: 'r2',
      current_f1: 0.88,
      f1_ci95: 0.03,
      ci_95: { lower: 0.85, upper: 0.91 },
      n_unsure: 1,
      f1_manski_lower: 0.84,
      f1_manski_upper: 0.92,
      precision_ci_95: { lower: 0.86, upper: 0.93 },
      recall_ci_95: { lower: 0.82, upper: 0.9 },
    };
    const initSame = buildInitialActiveRoundData(active, [active], false, prev);
    expect(initSame.data.n_per_band).toBe(50);
    expect(initSame.data.current_f1).toBe(0.88);
    expect(initSame.targetModelVer).toBe('v2');

    const initFresh = buildInitialActiveRoundData(
      { ...active, id: 'r3', model_in_version: '', model_out_version: null, labeled_count: -1, metrics_delta: null },
      [active],
      true,
      prev,
    );
    expect(initFresh.data.current_f1).toBe(-1);
    expect(initFresh.rawLabeled).toBeNull();
    expect(initFresh.targetModelVer).toBeUndefined();
  });
});
