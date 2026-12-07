import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { ApiClient } from '@/api/client';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { useReviewMutations } from './useReviewMutations';

const CLIENT = new ApiClient({
  port: 8001,
  token: 'tok',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
});

function makeCtx(overrides: Partial<Parameters<typeof useReviewMutations>[0]> = {}) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const wrapper = ({ children }: { children: React.ReactNode }) =>
    React.createElement(QueryClientProvider, { client: qc }, children);
  const props: Parameters<typeof useReviewMutations>[0] = {
    client: CLIENT,
    engineStatus: 'online',
    qc,
    mountedRef: { current: true },
    seqRef: { current: 1 },
    startingRoundRef: { current: false },
    autoLabelingRef: { current: false },
    applyingRef: { current: false },
    startRoundSeqRef: { current: 0 },
    applyModelSeqRef: { current: 0 },
    autoLabelSeqRef: { current: 0 },
    preferredRoundIdRef: { current: null },
    preferHoldoutRef: { current: false },
    resumedIdxRef: { current: 0 },
    priorLabeledRef: { current: null },
    decidedIdxRef: { current: null },
    activeRoundData: { id: 'r1', model_in_version: 'v1', model_out_version: 'v2', labeled_count: 0 },
    activeModelVer: 'v2',
    isBlindLocked: false,
    hideScores: false,
    totalPairs: 2,
    activePairKey: 'default:::1:::default:::2',
    setRoundsError: vi.fn(),
    setIsStartingRound: vi.fn(),
    setIsAutoLabeling: vi.fn(),
    setIsApplying: vi.fn(),
    triggerRefresh: vi.fn(),
    syncRoundProgress: vi.fn(),
    ...overrides,
  };
  return { qc, wrapper, props };
}

describe('useReviewMutations: round start, notes, navigation & auto-label', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_mut');
    useReviewStore.getState().resetReviewStore();
    useJobProgressStore.getState().resetProgress();
  });
  afterEach(() => vi.restoreAllMocks());

  it('starts rounds (creating missing label set + error path), edits notes, navigates, and auto-labels', async () => {
    let setsCall = 0;
    let autoCall = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/review/label-sets', () => {
        setsCall += 1;
        if (setsCall === 1) return HttpResponse.json([{ id: 'ls_hold', kind: 'holdout' }]);
        return new HttpResponse(null, { status: 500 });
      }),
      http.post('http://127.0.0.1:8001/api/v1/review/label-sets', () => HttpResponse.json({ id: 'ls_new' })),
      http.post('http://127.0.0.1:8001/api/v1/review/rounds', () => HttpResponse.json({ id: 'r_created' })),
      http.put('http://127.0.0.1:8001/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ ok: true })),
      http.post('http://127.0.0.1:8001/api/v1/review/rounds/:id/auto-label', () => {
        autoCall += 1;
        return autoCall === 1 ? HttpResponse.json({ labeled_count: 2 }) : new HttpResponse(null, { status: 500 });
      }),
    );

    useReviewStore.getState().setActiveRound('r_old', 'ls_old', ['default:1:default:2', 'default:3:default:4']);
    const { wrapper, props } = makeCtx();
    const { result } = renderHook(() => useReviewMutations(props), { wrapper });

    await act(async () => {
      await result.current.handleStartRound();
    });
    expect(props.preferredRoundIdRef.current).toBe('r_created');
    expect(props.triggerRefresh).toHaveBeenCalledTimes(1);

    await act(async () => {
      await result.current.handleStartRound();
    });
    expect(props.setRoundsError).toHaveBeenCalledWith(expect.any(String));

    useReviewStore.getState().setActiveRound('r1', 'ls1', ['default:1:default:2', 'default:3:default:4']);
    act(() => {
      result.current.handleNoteChange('hello');
      result.current.handleNoteChange('');
      result.current.advanceNext();
      result.current.advancePrev();
    });
    expect(useReviewStore.getState().activePairIndex).toBe(0);

    act(() => {
      result.current.handleAutoLabel();
    });
    await waitFor(() => expect(useReviewStore.getState().labelledCount).toBe(2));

    act(() => {
      result.current.handleAutoLabel();
    });
    await waitFor(() => expect(props.setIsAutoLabeling).toHaveBeenLastCalledWith(false));
  });
});

describe('useReviewMutations: persistEntry, iframe labels, decisions & apply model', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_mut2');
    useReviewStore.getState().resetReviewStore();
    useJobProgressStore.getState().resetProgress();
  });
  afterEach(() => vi.restoreAllMocks());

  it('persists bridge/holdout/decision/iframe labels and handles offline & server failures', async () => {
    let submitCount = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/review/label-sets', () => HttpResponse.json([])),
      http.post('http://127.0.0.1:8001/api/v1/review/label-sets', () => HttpResponse.json({ id: 'ls_bridge' })),
      http.post('http://127.0.0.1:8001/api/v1/review/labels', () => {
        submitCount += 1;
        return submitCount <= 2 ? HttpResponse.json({ label_id: `lbl_${submitCount}` }) : new HttpResponse(null, { status: 500 });
      }),
      http.put('http://127.0.0.1:8001/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ ok: true })),
    );

    const onPostDecision = vi.fn();
    useReviewStore.getState().startBridgeInspection({
      bridgeId: 'b1',
      labelSetId: null,
      pairs: [
        { uid_l: '1', uid_r: '2', src_l: 's', src_r: 's' },
        { uid_l: '3', uid_r: '4', src_l: 's', src_r: 's' },
      ],
    });
    const { wrapper, props } = makeCtx({ onPostDecision, isBlindLocked: true });
    const { result } = renderHook(() => useReviewMutations(props), { wrapper });

    act(() => {
      useReviewStore.setState({ notesByPairKey: { 's:::1:::s:::2': '   ' } });
      result.current.handleDecision('match');
    });
    await waitFor(() => expect(submitCount).toBe(1));
    expect(onPostDecision).toHaveBeenCalledWith(expect.objectContaining({ scores_visible: false }));

    act(() => {
      result.current.handleIframeLabels([
        { uid_l: '1', uid_r: '2', src_l: 's', src_r: 's', clerical_match_score: 1.0, reviewer: 'rev', queue_source: 'bridge', note: null, scores_visible: false },
        { uid_l: '3', uid_r: '4', src_l: 's', src_r: 's', clerical_match_score: 0.0, reviewer: 'rev', queue_source: 'bridge', note: 'n', scores_visible: false },
        { uid_l: '5', uid_r: '6', src_l: 's', src_r: 's', clerical_match_score: null, reviewer: 'rev', queue_source: 'bridge', note: null, scores_visible: false },
      ]);
    });
    await waitFor(() => expect(submitCount).toBeGreaterThanOrEqual(3));
    expect(useReviewStore.getState().submissionErrors.length).toBeGreaterThanOrEqual(1);

    // Offline persist marks failed
    const { wrapper: offWrap, props: offProps } = makeCtx({ client: null, engineStatus: 'error' });
    const { result: offRes } = renderHook(() => useReviewMutations(offProps), { wrapper: offWrap });
    const staged = useReviewStore.getState().recordDecision({ uid_l: '9', uid_r: '10' }, 'match');
    await act(async () => {
      await offRes.current.persistEntry(staged, staged.timestamp);
    });
    expect(useReviewStore.getState().pendingSubmissions['default:::9:::default:::10']?.status).toBe('failed');
  });

  it('applies model with predict+cluster pipeline, without client, and on failure', async () => {
    vi.spyOn(showToast, 'success').mockReturnValue('t1');
    let applyCount = 0;
    server.use(
      http.post('http://127.0.0.1:8001/api/v1/training/models/:ver/apply', () => {
        applyCount += 1;
        return applyCount === 1
          ? HttpResponse.json({ threshold_weight: 2.5 })
          : new HttpResponse(null, { status: 500 });
      }),
      http.post('http://127.0.0.1:8001/api/v1/predict', () => HttpResponse.json({ job_id: 'j_pred' })),
      http.post('http://127.0.0.1:8001/api/v1/cluster', () => HttpResponse.json({ job_id: 'j_clus' })),
      http.post('http://127.0.0.1:8001/api/v1/predict/cluster', () => HttpResponse.json({ job_id: 'j_clus' })),
      http.get('http://127.0.0.1:8001/api/v1/jobs/:id', ({ params }) =>
        HttpResponse.json({
          id: String(params.id),
          kind: 'cluster',
          status: 'done',
          progress: 1,
          params: {},
          created_at: '2026-11-01T00:00:00Z',
        }),
      ),
    );
    useUIStore.getState().updateProjectMetadata({ linkMode: 'link_only', hasSources: true, isProfiled: true, hasModel: true });
    const { wrapper, props } = makeCtx();
    const { result } = renderHook(() => useReviewMutations(props), { wrapper });

    await act(async () => {
      await result.current.handleApplyModel(true);
    });
    expect(useUIStore.getState().activeStage).toBe('outputs');

    await act(async () => {
      await result.current.handleApplyModel(false);
    });
    expect(props.setRoundsError).toHaveBeenCalled();

    const { wrapper: w2, props: p2 } = makeCtx({ client: null });
    const { result: r2 } = renderHook(() => useReviewMutations(p2), { wrapper: w2 });
    await act(async () => {
      await r2.current.handleApplyModel(false);
    });
    expect(p2.setIsApplying).toHaveBeenLastCalledWith(false);
  });
});

describe('useReviewMutations: completion, holdout, synthetic guards & edge branches', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_mut3');
    useReviewStore.getState().resetReviewStore();
    useJobProgressStore.getState().resetProgress();
  });
  afterEach(() => vi.restoreAllMocks());

  it('covers round completion, existing human label set, empty activePairKey, and synthetic/duplicate guards', async () => {
    const cursorBodies: Array<Record<string, unknown>> = [];
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/review/label-sets', () =>
        HttpResponse.json([{ id: 'ls_human', kind: 'human' }]),
      ),
      http.post('http://127.0.0.1:8001/api/v1/review/rounds', () => HttpResponse.json({ id: 'r_hum' })),
      http.put('http://127.0.0.1:8001/api/v1/review/rounds/:id/cursor', async ({ request }) => {
        cursorBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ ok: true });
      }),
      http.post('http://127.0.0.1:8001/api/v1/review/labels', () => HttpResponse.json({ label_id: 'lbl_ho' })),
      http.post('http://127.0.0.1:8001/api/v1/review/rounds/:id/auto-label', () => HttpResponse.json({})),
    );

    const { wrapper, props } = makeCtx({
      activePairKey: null,
      activeModelVer: undefined,
      totalPairs: 1,
      activeRoundData: null,
    });
    const { result } = renderHook(() => useReviewMutations(props), { wrapper });

    // Existing human label set skips createLabelSet
    await act(async () => {
      await result.current.handleStartRound();
    });
    expect(props.preferredRoundIdRef.current).toBe('r_hum');

    // Guard returns when activePairKey is null or active pair is synthetic
    act(() => {
      result.current.handleNoteChange('ignored');
      useReviewStore.getState().setActiveRound('r_ho', 'ls_ho', ['default:1:default:2'], 'holdout');
      useReviewStore.setState({
        candidatePairs: [{ uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default', isClusterSynthetic: true }],
      });
      result.current.handleDecision('match');
    });
    expect(useReviewStore.getState().labelledCount).toBe(0);

    // Real holdout pair decision + completion via advanceNext
    useReviewStore.setState({
      candidatePairs: [{ uid_l: '1', uid_r: '2', src_l: '', src_r: '' }],
      notesByPairKey: { 'default:::1:::default:::2': 'real note' },
    });
    act(() => {
      result.current.handleDecision('unsure');
    });
    await waitFor(() => {
      expect(cursorBodies.some((b) => b.status === 'completed')).toBe(true);
    });

    // Duplicate iframe label hits persistPromises.length === 0 early return
    act(() => {
      result.current.handleIframeLabels([
        {
          uid_l: '1',
          uid_r: '2',
          src_l: '',
          src_r: '',
          clerical_match_score: null,
          reviewer: 'default_reviewer',
          queue_source: 'holdout',
          note: 'real note',
          scores_visible: false,
        },
      ]);
    });

    // Auto-label fallback when labeled_count omitted
    act(() => {
      result.current.handleAutoLabel();
    });
    await waitFor(() => expect(props.setIsAutoLabeling).toHaveBeenLastCalledWith(false));
  });
});

describe('useReviewMutations: bridge failure, existing note clear & cancelled apply', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_mut4');
    useReviewStore.getState().resetReviewStore();
    useJobProgressStore.getState().resetProgress();
  });
  afterEach(() => vi.restoreAllMocks());

  it('handles bridge label-set lookup failure, note clearing with existing label note, and cancelled apply job', async () => {
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/review/label-sets', () =>
        HttpResponse.json({ detail: 'Unavailable' }, { status: 400 }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/training/models/:ver/apply', () =>
        HttpResponse.json({ threshold_weight: 2.0 }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/predict', () => HttpResponse.json({ job_id: 'j_can' })),
      http.get('http://127.0.0.1:8001/api/v1/jobs/j_can', () =>
        HttpResponse.json({ id: 'j_can', kind: 'predict', status: 'cancelled', progress: 0, error: 'User stopped' }),
      ),
    );

    useReviewStore.getState().startBridgeInspection({
      bridgeId: 'b_err',
      labelSetId: null,
      pairs: [{ uid_l: '7', uid_r: '8', src_l: 'default', src_r: 'default' }],
    });
    useReviewStore.setState({
      labelsByPairKey: {
        'default:::7:::default:::8': {
          uid_l: '7',
          uid_r: '8',
          src_l: 'default',
          src_r: 'default',
          clerical_match_score: 1,
          decision: 'match',
          reviewer: 'rev',
          queue_source: 'bridge',
          note: 'existing',
          timestamp: 1,
        },
      },
    });
    const { wrapper, props } = makeCtx({ activePairKey: 'default:::7:::default:::8' });
    const { result } = renderHook(() => useReviewMutations(props), { wrapper });

    act(() => {
      result.current.handleNoteChange('');
    });
    expect(useReviewStore.getState().notesByPairKey['default:::7:::default:::8']).toBe('');

    const staged = useReviewStore.getState().recordDecision({ uid_l: '7', uid_r: '8' }, 'match');
    await act(async () => {
      await result.current.persistEntry(staged, staged.timestamp);
    });
    expect(useReviewStore.getState().pendingSubmissions['default:::7:::default:::8']?.status).toBe('failed');

    await act(async () => {
      await result.current.handleApplyModel(false);
    });
    expect(useJobProgressStore.getState().status).toBe('cancelled');
  });
});

const LINK_ONLY_META = {
  id: 'p_mut5',
  name: 'Link Only',
  path: 'C:/p5',
  linkMode: 'link_only' as const,
  activeModelVersion: 4,
  isModelApplied: false,
  hasSources: true,
  isProfiled: true,
  isNormalized: true,
  hasModel: true,
  hasPredictions: true,
  hasClusters: true,
  labelCount: 2,
};

const IFRAME_UPDATE_ROWS = [
  {
    uid_l: '10',
    uid_r: '20',
    src_l: 'a',
    src_r: 'b',
    clerical_match_score: 0.0,
    reviewer: 'rev',
    queue_source: 'bridge' as const,
    note: 'changed',
    scores_visible: false,
  },
  {
    uid_l: '99',
    uid_r: '100',
    src_l: '',
    src_r: '',
    clerical_match_score: 1.0,
    reviewer: 'rev',
    queue_source: 'bridge' as const,
    note: null,
    scores_visible: false,
  },
];

describe('useReviewMutations: bridge set creation, iframe edits, whitespace notes & link_only apply', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_mut5');
    useReviewStore.getState().resetReviewStore();
    useJobProgressStore.getState().resetProgress();
  });
  afterEach(() => vi.restoreAllMocks());

  it('creates bridge label set, updates existing iframe label, clears whitespace notes, and applies link_only model', async () => {
    const onPostDecision = vi.fn();
    let createdLabelSet = false;
    let lastClusterMethod = '';

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/review/label-sets', () =>
        HttpResponse.json([{ id: 'ls_imp', name: 'Imported', kind: 'imported' }]),
      ),
      http.post('http://127.0.0.1:8001/api/v1/review/label-sets', () => {
        createdLabelSet = true;
        return HttpResponse.json({ id: 'ls_new_bridge' });
      }),
      http.post('http://127.0.0.1:8001/api/v1/review/labels', () => HttpResponse.json({ label_id: 'lbl_99' })),
      http.put('http://127.0.0.1:8001/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ ok: true })),
      http.post('http://127.0.0.1:8001/api/v1/training/models/:ver/apply', () => HttpResponse.json({})),
      http.post('http://127.0.0.1:8001/api/v1/predict', () => HttpResponse.json({ job_id: 'j_p5' })),
      http.get('http://127.0.0.1:8001/api/v1/jobs/j_p5', () =>
        HttpResponse.json({ id: 'j_p5', kind: 'predict', status: 'done', progress: 1 }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/predict/cluster', async ({ request }) => {
        const body = (await request.json()) as { method?: string };
        lastClusterMethod = body.method ?? '';
        return HttpResponse.json({ job_id: 'j_c5' });
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/j_c5', () =>
        HttpResponse.json({ id: 'j_c5', kind: 'cluster', status: 'done', progress: 1 }),
      ),
    );

    useUIStore.setState({ currentProjectId: 'p_mut5', selectedProject: 'p_mut5', projectMetadata: LINK_ONLY_META });
    useReviewStore.getState().startBridgeInspection({
      bridgeId: 'b_create',
      labelSetId: null,
      pairs: [
        { uid_l: '10', uid_r: '20', src_l: 'a', src_r: 'b' },
        { uid_l: '30', uid_r: '40', src_l: 'a', src_r: 'b' },
      ],
    });
    useReviewStore.setState({ activeRoundId: 'r_b5', notesByPairKey: { 'a:::10:::b:::20': '   ' } });

    const { wrapper, props } = makeCtx({
      activeRoundData: null,
      activeModelVer: 'v4',
      isBlindLocked: true,
      totalPairs: 2,
      onPostDecision,
    });
    const { result } = renderHook(() => useReviewMutations(props), { wrapper });

    act(() => {
      result.current.handleDecision('match');
    });
    await waitFor(() => expect(createdLabelSet).toBe(true));
    expect(onPostDecision).toHaveBeenCalledWith(
      expect.objectContaining({ uid_l: '10', uid_r: '20', decision: 'match', scores_visible: false }),
    );
    expect(useReviewStore.getState().activePairIndex).toBe(1);

    act(() => {
      result.current.advancePrev();
    });
    expect(useReviewStore.getState().activePairIndex).toBe(0);

    act(() => {
      result.current.handleIframeLabels(IFRAME_UPDATE_ROWS);
    });
    await waitFor(() => expect(Object.keys(useReviewStore.getState().pendingSubmissions)).toHaveLength(0));

    await act(async () => {
      await result.current.handleApplyModel(true);
    });
    expect(lastClusterMethod).toBe('single_best_links');
    expect(useUIStore.getState().activeStage).toBe('outputs');
  });
});

describe('useReviewMutations: null-client guards', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_mut6');
  });

  it('allows handleApplyModel with null client and handles null-client handleStartRound no-op', async () => {
    const { wrapper, props } = makeCtx({ client: null, activeRoundData: null });
    const { result } = renderHook(() => useReviewMutations(props), { wrapper });
    await act(async () => {
      await result.current.handleStartRound();
      await result.current.handleApplyModel(false);
    });
    expect(props.setIsApplying).toHaveBeenLastCalledWith(false);
  });
});
