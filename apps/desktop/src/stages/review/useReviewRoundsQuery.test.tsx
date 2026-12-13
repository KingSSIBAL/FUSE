import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { ApiClient } from '@/api/client';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { useReviewRoundsEffect } from './useReviewRoundsQuery';
import type { ActiveRoundData } from './reviewSessionHelpers';

const CLIENT = new ApiClient({
  port: 8001,
  token: 'tok',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
});

function makeParams(overrides: Partial<Parameters<typeof useReviewRoundsEffect>[0]> = {}) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const wrapper = ({ children }: { children: React.ReactNode }) =>
    React.createElement(QueryClientProvider, { client: qc }, children);
  let activeRound: ActiveRoundData | null = null;
  const setActiveRoundData = vi.fn<React.Dispatch<React.SetStateAction<ActiveRoundData | null>>>((u) => {
    activeRound = typeof u === 'function' ? u(activeRound) : u;
  });
  const params: Parameters<typeof useReviewRoundsEffect>[0] = {
    client: CLIENT,
    qc,
    refreshKey: 0,
    currentProjectId: 'p_rq',
    mountedRef: { current: true },
    seqRef: { current: 1 },
    loadSeqRef: { current: 0 },
    preferredRoundIdRef: { current: null },
    preferHoldoutRef: { current: false },
    resumedIdxRef: { current: 0 },
    priorLabeledRef: { current: null },
    decidedIdxRef: { current: null },
    setRoundsError: vi.fn(),
    setRoundsList: vi.fn(),
    setActiveRoundData,
    setTruthCol: vi.fn(),
    ...overrides,
  };
  return { wrapper, params, getActive: () => activeRound };
}

describe('useReviewRoundsEffect: pair resolution, KPI/model hydration, resume & bridge/holdout modes', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_rq');
    useReviewStore.getState().resetReviewStore();
  });
  afterEach(() => vi.restoreAllMocks());

  it('loads rounds, resolves colon + non-colon record IDs, hydrates KPIs & model delta, and handles resume sync', async () => {
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r1',
            label_set_id: 'ls1',
            label_set_kind: 'human',
            model_in_version: 'v1',
            model_out_version: 'v2',
            status: 'in_progress',
            current_index: 1,
            labeled_count: 1,
            record_ids: ['crm:a:1:crm:b:2', 'rec_plain'],
            started_at: '2026-11-01T00:00:00Z',
            metrics_delta: { decided_indices: [0] },
          },
        ]),
      ),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () =>
        HttpResponse.json({ sources: [{ name: 'crm' }] }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/predict/pairs', () =>
        HttpResponse.json({
          rows: [
            {
              unique_id_l: 'rec_plain',
              unique_id_r: 'rec_other',
              source_dataset_l: 'crm',
              source_dataset_r: 'crm',
              match_weight: 3.25,
              match_probability: 0.91,
            },
          ],
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/dashboard/kpis', () =>
        HttpResponse.json({
          f1: 0.91,
          f1_ci95: 0.02,
          ci_95: { lower: 0.89, upper: 0.93 },
          n_unsure: 1,
          f1_manski_lower: 0.88,
          f1_manski_upper: 0.94,
          truth_col: 'cluster',
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            { version: 'v1', kind: 'em', label_count: 10, threshold_weight: 2.0, applied: true, metrics: { f1: 0.8 } },
            { version: 'v2', kind: 'active', parent_version: 'v1', label_count: 20, threshold_weight: 2.8, applied: false },
          ],
        }),
      ),
    );

    const { wrapper, params, getActive } = makeParams();
    const { rerender } = renderHook((p: Parameters<typeof useReviewRoundsEffect>[0]) => useReviewRoundsEffect(p), {
      initialProps: params,
      wrapper,
    });

    await waitFor(() => expect(useReviewStore.getState().candidatePairs).toHaveLength(2));
    const plainPair = useReviewStore.getState().candidatePairs.find((pair) => pair.uid_l === 'rec_plain');
    expect(plainPair?.matchWeight).toBe(3.25);
    expect(plainPair?.matchProbability).toBe(0.91);
    await waitFor(() => expect(getActive()?.delta_f1).toBeCloseTo(0.11, 2));
    expect(params.setTruthCol).toHaveBeenCalledWith('cluster');

    // Re-running on same active round exercises resume sync branch
    rerender({ ...params, refreshKey: 1 });
    await waitFor(() => expect(useReviewStore.getState().labelledCount).toBeGreaterThanOrEqual(1));
  });

  it('handles bridge inspection mode, empty/aborted rounds, holdout preference, and load error', async () => {
    useReviewStore.getState().startBridgeInspection({
      bridgeId: 'br_1',
      labelSetId: null,
      pairs: [{ uid_l: '1', uid_r: '2', src_l: 's', src_r: 's' }],
    });
    useReviewStore.setState({ hideScores: false });
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/review/rounds', () =>
        HttpResponse.json([
          { id: 'r_ho', label_set_id: 'ls_ho', is_holdout: true, status: 'in_progress', record_ids: [] },
          { id: 'r_hu', label_set_id: 'ls_hu', label_set_kind: 'human', status: 'completed', record_ids: [] },
        ]),
      ),
    );

    const { wrapper, params } = makeParams();
    const { unmount } = renderHook(() => useReviewRoundsEffect(params), { wrapper });
    await waitFor(() => expect(useReviewStore.getState().activeLabelSetId).toBe('ls_hu'));
    expect(useReviewStore.getState().hideScores).toBe(true);
    unmount();

    // Empty rounds + error path
    useReviewStore.getState().resetReviewStore();
    server.use(http.get('http://127.0.0.1:8001/api/v1/review/rounds', () => HttpResponse.json([])));
    const { wrapper: w2, params: p2 } = makeParams();
    const { unmount: u2 } = renderHook(() => useReviewRoundsEffect(p2), { wrapper: w2 });
    await waitFor(() => expect(p2.setActiveRoundData).toHaveBeenCalledWith(null));
    u2();

    server.use(http.get('http://127.0.0.1:8001/api/v1/review/rounds', () => new HttpResponse(null, { status: 500 })));
    const { wrapper: w3, params: p3 } = makeParams();
    renderHook(() => useReviewRoundsEffect(p3), { wrapper: w3 });
    await waitFor(() => expect(p3.setRoundsError).toHaveBeenCalledWith(expect.any(String)));
  });
});

describe('useReviewRoundsEffect: no-qc fallbacks, holdout preference, aborted rounds & error catches', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_rq2');
    useReviewStore.getState().resetReviewStore();
  });
  afterEach(() => vi.restoreAllMocks());

  it('runs without QueryClient, falls back on config/pairs/models errors, and resolves holdout + aborted rounds', async () => {
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_ab',
            label_set_id: 'ls_ab',
            status: 'aborted',
            record_ids: [],
          },
          {
            id: 'r_ho',
            label_set_id: 'ls_ho',
            is_holdout: true,
            status: 'in_progress',
            model_in_version: 'v1',
            current_index: 0,
            labeled_count: 0,
            record_ids: ['a:b:c:d:e', 'plain_1'],
          },
        ]),
      ),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () =>
        HttpResponse.json({ detail: 'No cfg' }, { status: 400 }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/predict/pairs', () =>
        HttpResponse.json({
          rows: [
            {
              join_key_l: 'plain_1',
              join_key_r: 'plain_2',
              source_dataset_l: null,
              source_dataset_r: null,
              match_weight: null,
              match_probability: null,
            },
          ],
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/dashboard/kpis', () =>
        HttpResponse.json({
          f1: 0,
          truth_col: '',
          precision_ci_95: { lower: 0.5, upper: 0.9 },
          recall_ci_95: { lower: 0.6, upper: 0.95 },
        }),
      ),
    );

    const { wrapper, params } = makeParams({
      qc: undefined,
      currentProjectId: 'p_rq2',
      preferHoldoutRef: { current: true },
    });
    const { unmount } = renderHook(() => useReviewRoundsEffect(params), { wrapper });
    await waitFor(() => expect(useReviewStore.getState().activeRoundId).toBe('r_ho'));
    const hoPlainPair = useReviewStore.getState().candidatePairs.find((pair) => pair.uid_l === 'plain_1');
    expect(hoPlainPair).toBeDefined();
    expect(hoPlainPair && 'matchWeight' in hoPlainPair).toBe(false);
    expect(hoPlainPair && 'matchProbability' in hoPlainPair).toBe(false);
    expect(useReviewStore.getState().queueSource).toBe('holdout');
    expect(params.setTruthCol).toHaveBeenCalledWith(null);
    unmount();

    // Only aborted rounds -> activeRoundData set to null
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'r_only_ab', label_set_id: 'ls1', status: 'aborted', record_ids: [] }]),
      ),
    );
    const { wrapper: w2, params: p2 } = makeParams({ qc: undefined, currentProjectId: 'p_rq2' });
    const { unmount: u2 } = renderHook(() => useReviewRoundsEffect(p2), { wrapper: w2 });
    await waitFor(() => expect(p2.setActiveRoundData).toHaveBeenCalledWith(null));
    u2();

    // No-qc model fetch + pairs preview error catch + preferredRoundIdRef + savedResume
    useReviewStore.getState().setRoundResumeState('p_rq2::r_pref', {
      resumedIdx: 0,
      priorLabeled: 1,
      decidedIdx: [0],
    });
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_pref',
            label_set_id: 'ls1',
            model_in_version: 'v1',
            model_out_version: 'v2',
            status: 'completed',
            current_index: 1,
            labeled_count: 1,
            record_ids: ['default:1:default:2', 'plain_err'],
          },
        ]),
      ),
      http.get('http://127.0.0.1:8001/api/v1/predict/pairs', () =>
        HttpResponse.json({ detail: 'Pairs error' }, { status: 400 }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () =>
        HttpResponse.json([{ version: 'v1', metrics: { f1: 0.7 } }, { version: 'v2', metrics: { f1: 0.85 } }]),
      ),
    );
    const { wrapper: w3, params: p3 } = makeParams({
      qc: undefined,
      currentProjectId: 'p_rq2',
      preferredRoundIdRef: { current: 'r_pref' },
    });
    renderHook(() => useReviewRoundsEffect(p3), { wrapper: w3 });
    await waitFor(() => expect(useReviewStore.getState().activeRoundId).toBe('r_pref'));
  });
});
