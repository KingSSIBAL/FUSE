import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import * as columnUtils from '@/lib/columnUtils';
import { queryKeys } from '@/api/queryKeys';
import { ReviewView } from './ReviewView';
import { PredictClusterSlider } from './matching/PredictClusterSlider';

function resetReviewTestState() {
  useUIStore.getState().resetUIStore();
  useReviewStore.getState().resetReviewStore();
  useUIStore.getState().setSelectedProject('proj_rev', {
    id: 'proj_rev',
    name: 'Review Project',
    path: 'C:/proj_rev',
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: false,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: false,
    labelCount: 0,
  });
  useUIStore.getState().setActiveStage('review', 'queue');
}

describe('ReviewView Okabe-Ito styling, keyboard shortcuts, and accessibility', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('renders Okabe-Ito Blue/Vermilion/Grey buttons (never red), posts FUSE.decision with "*" targetOrigin, and completes round cursor on final pair', async () => {
    const submittedScores: Array<number | null> = [];
    const cursorUpdates: Array<Record<string, unknown>> = [];

    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([
        {
          id: 'round_sim_1',
          label_set_id: 'set_1',
          status: 'in_progress',
          current_index: 0,
          record_ids: ['default:1:default:2', 'default:3:default:4', 'default:5:default:6', 'default:7:default:8'],
        },
      ])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.88, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 'tkt_1', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_1', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.put('*/api/v1/review/rounds/:id/cursor', async ({ request }) => {
        cursorUpdates.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        const body = (await request.json()) as { clerical_match_score: number | null };
        submittedScores.push(body.clerical_match_score);
        return HttpResponse.json({ label_id: `lbl_${submittedScores.length}` });
      }),
    );

    renderWithProviders(<ReviewView />);

    const matchBtn = await screen.findByTestId('decision-match-btn');
    const nonMatchBtn = screen.getByTestId('decision-non-match-btn');
    const unsureBtn = screen.getByTestId('decision-unsure-btn');

    const iframe = await screen.findByTitle('Splink Review Framing');
    const postSpy = vi.fn();
    Object.defineProperty(iframe, 'contentWindow', { value: { postMessage: postSpy }, configurable: true });

    // Sacred Okabe-Ito tokens: Match = bg-match (Blue), Non-Match = bg-nonmatch (Vermilion, NEVER red!), Unsure = Grey
    expect(matchBtn.textContent).toContain('[M] Match');
    expect(matchBtn.className).toContain('bg-match');
    expect(nonMatchBtn.textContent).toContain('[N] Non-Match');
    expect(nonMatchBtn.className).toContain('bg-nonmatch');
    expect(nonMatchBtn.className).not.toMatch(/\bbg-red|\btext-red/);
    expect(unsureBtn.textContent).toContain('[U] Unsure');

    // Keyboard shortcuts via Mantine useHotkeys (dispatched on document.body so they bubble to documentElement)
    fireEvent.keyDown(document.body, { key: 'm', bubbles: true });
    await waitFor(() => expect(submittedScores).toEqual([1.0]));
    expect(postSpy).toHaveBeenCalledWith(expect.objectContaining({ type: 'FUSE.decision', decision: 'match' }), '*');

    fireEvent.keyDown(document.body, { key: 'n', bubbles: true });
    await waitFor(() => expect(submittedScores).toEqual([1.0, 0.0]));

    fireEvent.keyDown(document.body, { key: 'u', bubbles: true });
    await waitFor(() => expect(submittedScores).toEqual([1.0, 0.0, null]));

    // Blind mode hotkey [B] (defaults to true so clerical review starts blinded)
    expect(useReviewStore.getState().hideScores).toBe(true);
    fireEvent.keyDown(document.body, { key: 'b', bubbles: true });
    expect(useReviewStore.getState().hideScores).toBe(false);

    // Final (4th) pair marks cursor completed with current_index === totalPairs (4)
    fireEvent.keyDown(document.body, { key: 'm', bubbles: true });
    await waitFor(() => {
      expect(submittedScores).toEqual([1.0, 0.0, null, 1.0]);
      expect(cursorUpdates).toContainEqual({ current_index: 4, status: 'completed' });
    });
  });

  it('has no accessibility violations in ReviewView', async () => {
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.88, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 'tkt_axe', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_axe', expires_in_s: 60 }),
      ),
    );
    const { container } = renderWithProviders(<ReviewView />);
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('ReviewView oracle auto-label and in-place apply', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('triggers simulation oracle auto-label round and clears pending submission errors', async () => {
    let autoLabeledRoundId: string | null = null;
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'round_sim_1', label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.88, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 'tkt_1', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_1', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/review/rounds/:id/auto-label', ({ params }) => {
        autoLabeledRoundId = String(params.id);
        return HttpResponse.json({ labeled_count: 1 });
      }),
    );

    renderWithProviders(<ReviewView />);
    const autoBtn = await screen.findByTestId('auto-label-round-btn');
    act(() => {
      useReviewStore.setState({ submissionErrors: [{ pairKey: 'k1', error: 'stale', timestamp: 1 }] });
    });
    fireEvent.click(autoBtn);
    await waitFor(() => {
      expect(autoLabeledRoundId).toBe('round_sim_1');
      expect(useReviewStore.getState().submissionErrors).toEqual([]);
    });
  });

  it('applies, scores, and clusters a model version in place from review summary without forcing a stage switch', async () => {
    const staleSpy = vi.spyOn(columnUtils, 'markDownstreamStale');
    let modelApplyCalled = false;
    let predictCalled = false;
    let clusterCalled = false;
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'round_1',
            label_set_id: 'set_1',
            status: 'completed',
            current_index: 2,
            record_ids: ['default:1:default:2', 'default:3:default:4'],
            model_out_version: 'v2',
            pool_flip_rate: 0.005,
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.95, labels_count: 2 })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_1', nonce: 'abc', url: '/api/v1/review/tool/tkt_1', expires_in_s: 60 })),
      http.post('*/api/v1/training/models/v2/apply', () => {
        modelApplyCalled = true;
        return HttpResponse.json({ status: 'ok', threshold_weight: 4.15 });
      }),
      http.post('*/api/v1/predict', () => {
        predictCalled = true;
        return HttpResponse.json({ job_id: 'job_p_inl' });
      }),
      http.post('*/api/v1/predict/cluster', () => {
        clusterCalled = true;
        return HttpResponse.json({ job_id: 'job_c_inl' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    const { queryClient } = renderWithProviders(<ReviewView />);
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');
    fireEvent.click(await screen.findByTestId('apply-model-btn'));

    await waitFor(() => {
      expect(modelApplyCalled).toBe(true);
      expect(predictCalled).toBe(true);
      expect(clusterCalled).toBe(true);
      expect(useUIStore.getState().projectMetadata?.decisionThreshold).toBe(4.2);
      expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(true);
      expect(staleSpy).toHaveBeenCalledWith('review', 'Model v2 applied from clerical review');
      expect(useUIStore.getState().activeStage).toBe('review');
      expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready');
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.training.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.charts.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all });
    });
    const clustersReviewBtn = await screen.findByTestId('view-clusters-review-btn');
    expect(clustersReviewBtn).toBeInstanceOf(HTMLElement);
    staleSpy.mockRestore();
  });
});

describe('ReviewView PredictClusterSlider sync and round numbering', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('resets manual PredictClusterSlider threshold and clusters in place with auto_threshold=false on ReviewView apply', async () => {
    const clusterBodies: Array<{ auto_threshold: boolean; threshold_match_weight: number }> = [];
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'r_ap', label_set_id: 'set_1', status: 'completed', current_index: 1, record_ids: ['default:1:default:2'], model_out_version: 'v2' }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.95, labels_count: 1 })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_ap', nonce: 'abc', url: '/api/v1/review/tool/tkt_ap', expires_in_s: 60 })),
      http.post('*/api/v1/predict/preflight', () => HttpResponse.json({ estimated_pairs: 10, estimated_clusters: 4, estimated_singletons: 2 })),
      http.post('*/api/v1/training/models/v2/apply', () => HttpResponse.json({ version: 'v2', applied: true, threshold_weight: 4.2 })),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_p_ap' })),
      http.post('*/api/v1/predict/cluster', async ({ request }) => {
        clusterBodies.push((await request.json()) as { auto_threshold: boolean; threshold_match_weight: number });
        return HttpResponse.json({ job_id: 'job_c_ap' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 'v2', applied: true, threshold_weight: 4.2 }] })),
    );
    renderWithProviders(<><ReviewView /><PredictClusterSlider /></>);
    fireEvent.change(await screen.findByLabelText('Match weight cutoff threshold'), { target: { value: '8.8' } });
    fireEvent.click(await screen.findByTestId('apply-model-btn'));
    await waitFor(() => {
      expect((screen.getByLabelText('Match weight cutoff threshold') as HTMLInputElement).value).toBe('4.2');
      expect(clusterBodies).toContainEqual(
        expect.objectContaining({ auto_threshold: false, threshold_match_weight: 4.2 }),
      );
    });
  });

  it('renders compact table of prior review rounds in rounds tab to track convergence (STG-03)', async () => {
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([
        { id: 'round_1', round_number: 1, label_set_id: 'set_1', status: 'completed', current_index: 10, record_ids: ['a:1:a:2'], model_in_version: 'v1', model_out_version: 'v2', pool_pair_flips: 42, pool_flip_rate: 0.042 },
        { id: 'round_2', round_number: 2, label_set_id: 'set_1', status: 'in_progress', current_index: 5, record_ids: ['a:3:a:4'], model_in_version: 'v2', pool_pair_flips: 8, pool_flip_rate: 0.008 },
      ])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.92, labels_count: 15 })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 'tkt_1', nonce: 'abc', url: '/api/v1/review/tool/tkt_1', expires_in_s: 60 }),
      ),
    );

    renderWithProviders(<ReviewView />);

    const roundsTab = await screen.findByRole('tab', { name: /Review Rounds/i });
    fireEvent.click(roundsTab);

    await waitFor(() => {
      const table = screen.getByTestId('review-rounds-table');
      expect(table).toBeDefined();
      expect(screen.getByText('Prior Review Rounds')).toBeDefined();
      expect(within(table).getByText('Round 1')).toBeDefined();
      expect(within(table).getByText('Round 2')).toBeDefined();
      expect(within(table).getByText('4.20%')).toBeDefined();
    });
  });

  it('numbers Prior Review Rounds chronologically when round_number is omitted from /api/v1/review/rounds', async () => {
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([
        { id: 'r_new', label_set_id: 'set_1', status: 'in_progress', current_index: 1, record_ids: ['a:3:a:4', 'a:5:a:6'], started_at: '2026-01-02T00:00:00Z' },
        { id: 'r_old', label_set_id: 'set_1', status: 'completed', current_index: 2, record_ids: ['a:1:a:2'], started_at: '2026-01-01T00:00:00Z' },
      ])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 3 })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_ord', nonce: 'abc', url: '/api/v1/review/tool/tkt_ord', expires_in_s: 60 })),
    );
    renderWithProviders(<ReviewView />);
    fireEvent.click(await screen.findByRole('tab', { name: /Review Rounds/i }));
    const round2Progress = await screen.findByText('Review Round 2 In Progress');
    expect(round2Progress).toBeInstanceOf(HTMLElement);
    const rows = within(screen.getByTestId('review-rounds-table')).getAllByRole('row').slice(1);
    expect(rows).toHaveLength(2);
    expect(within(rows[0]!).getByText('Round 2')).toBeInstanceOf(HTMLElement);
    expect(within(rows[0]!).getByText('in_progress')).toBeInstanceOf(HTMLElement);
    expect(within(rows[1]!).getByText('Round 1')).toBeInstanceOf(HTMLElement);
    expect(within(rows[1]!).getByText('completed')).toBeInstanceOf(HTMLElement);
  });
});

describe('ReviewView mid-round resume and iframe FUSE.labels', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('hydrates labelledCount on mid-round resume so completing remaining pairs PUTs status completed', async () => {
    const cursorUpdates: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([
        {
          id: 'round_resume',
          label_set_id: 'set_1',
          status: 'in_progress',
          current_index: 2,
          record_ids: ['default:1:default:2', 'default:3:default:4', 'default:5:default:6', 'default:7:default:8'],
        },
      ])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.85, labels_count: 2 })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_res', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_res', expires_in_s: 60 })),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.put('*/api/v1/review/rounds/:id/cursor', async ({ request }) => {
        cursorUpdates.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
      http.post('*/api/v1/review/labels', () => HttpResponse.json({ label_id: 'lbl_res' })),
    );

    renderWithProviders(<ReviewView />);

    await waitFor(() => expect(useReviewStore.getState().labelledCount).toBe(2));
    expect(useReviewStore.getState().activePairIndex).toBe(2);

    fireEvent.click(await screen.findByTestId('decision-match-btn'));
    await waitFor(() => expect(cursorUpdates).toContainEqual({ current_index: 3 }));

    fireEvent.click(screen.getByTestId('decision-non-match-btn'));
    await waitFor(() => {
      expect(cursorUpdates).toContainEqual({ current_index: 4, status: 'completed' });
    });
  });

  it('advances cursor and completes round when iframe FUSE.labels finishes all pairs', async () => {
    const cursorUpdates: Array<Record<string, unknown>> = [];
    const nonce = '0123456789abcdef0123456789abcdef';
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'round_iframe',
            label_set_id: 'set_1',
            status: 'in_progress',
            current_index: 0,
            record_ids: ['default:1:default:2', 'default:3:default:4'],
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.88, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 'tkt_if', nonce, url: '/api/v1/review/tool/tkt_if', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.put('*/api/v1/review/rounds/:id/cursor', async ({ request }) => {
        cursorUpdates.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
      http.post('*/api/v1/review/labels', () => HttpResponse.json({ label_id: 'lbl_if' })),
    );

    renderWithProviders(<ReviewView />);
    const iframe = await screen.findByTitle('Splink Review Framing');
    await waitFor(() => expect(useReviewStore.getState().activeRoundId).toBe('round_iframe'));
    const childWin = { postMessage: vi.fn() } as unknown as Window;
    Object.defineProperty(iframe, 'contentWindow', { value: childWin, configurable: true });

    window.dispatchEvent(new MessageEvent('message', {
      source: childWin,
      origin: 'null',
      data: { type: 'FUSE.labels', nonce, scores_visible: false, rows: [{ uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default', label: 'match' }] },
    }));
    await waitFor(() => expect(cursorUpdates).toContainEqual({ current_index: 1 }));

    window.dispatchEvent(new MessageEvent('message', {
      source: childWin,
      origin: 'null',
      data: { type: 'FUSE.labels', nonce, scores_visible: false, rows: [{ uid_l: '3', uid_r: '4', src_l: 'default', src_r: 'default', label: 'non_match' }] },
    }));
    await waitFor(() => expect(cursorUpdates).toContainEqual({ current_index: 2, status: 'completed' }));
  });
});

describe('ReviewView oracle banner truthCol guard and R retrain shortcut', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('hides oracle auto-label banner when truthCol is undefined/null/empty and renders truthCol code directly when set', async () => {
    let kpiPayload: Record<string, unknown> = { f1: 0.88, labels_count: 0 };
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'r_tc', label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json(kpiPayload)),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_tc', nonce: 'abc', url: '/api/v1/review/tool/tkt_tc', expires_in_s: 60 })),
    );

    const first = renderWithProviders(<ReviewView />);
    await screen.findByTitle('Splink Review Framing');
    await waitFor(() => expect(screen.queryByTestId('auto-label-round-btn')).toBeNull());
    first.unmount();

    for (const badVal of [null, '']) {
      resetReviewTestState();
      kpiPayload = { f1: 0.88, labels_count: 0, truth_col: badVal };
      const view = renderWithProviders(<ReviewView />);
      await screen.findByTitle('Splink Review Framing');
      await waitFor(() => expect(screen.queryByTestId('auto-label-round-btn')).toBeNull());
      view.unmount();
    }

    resetReviewTestState();
    kpiPayload = { f1: 0.88, labels_count: 0, truth_col: 'entity_id' };
    renderWithProviders(<ReviewView />);
    const autoBtn = await screen.findByTestId('auto-label-round-btn');
    expect(autoBtn).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('entity_id').tagName.toLowerCase()).toBe('code');
  });
});

describe('ReviewView R retrain shortcut guards', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('triggers retrain via R shortcut on completed Phase 1 summary and Focus Mode, while respecting modal/holdout/retrained/zero-label guards', async () => {
    let retrainCalls = 0;
    let roundsPayload: Array<Record<string, unknown>> = [
      { id: 'r_hk_done', round_number: 1, label_set_id: 'set_1', status: 'ready_to_retrain', current_index: 1, labeled_count: 1, record_ids: ['default:1:default:2'], model_in_version: 'v1' },
    ];

    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json(roundsPayload)),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.91, labels_count: 1, truth_col: null })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_r', nonce: 'abc', url: '/api/v1/review/tool/tkt_r', expires_in_s: 60 })),
      http.post('*/api/v1/review/rounds/:id/retrain', () => {
        retrainCalls += 1;
        return HttpResponse.json({ job_id: `job_rt_${String(retrainCalls)}` });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    const view1 = renderWithProviders(<ReviewView />);
    await screen.findByText('Review Round 1 Complete');

    act(() => { useUIStore.getState().openModal('shortcuts'); });
    fireEvent.keyDown(document.body, { key: 'r', bubbles: true });
    expect(retrainCalls).toBe(0);

    act(() => { useUIStore.getState().closeModal(); });
    act(() => {
      useReviewStore.setState({
        pendingSubmissions: {
          'default:::1:::default:::2': {
            round_id: 'r_hk_done',
            uid_l: '1',
            src_l: 'default',
            uid_r: '2',
            src_r: 'default',
            clerical_match_score: 1.0,
            decision: 'match',
            reviewer: 'reviewer',
            queue_source: 'uncertain',
            timestamp: 1,
            status: 'pending',
            retryCount: 0,
          },
        },
      });
    });
    fireEvent.keyDown(document.body, { key: 'r', bubbles: true });
    expect(retrainCalls).toBe(0);

    act(() => { useReviewStore.setState({ pendingSubmissions: {} }); });
    fireEvent.keyDown(document.body, { key: 'r', bubbles: true });
    await waitFor(() => expect(retrainCalls).toBe(1));
    view1.unmount();

    resetReviewTestState();
    act(() => { useUIStore.getState().setFocusMode(true); });
    roundsPayload = [
      { id: 'r_hk_fm', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, labeled_count: 0, record_ids: ['default:1:default:2', 'default:3:default:4'], model_in_version: 'v1' },
    ];
    const view2 = renderWithProviders(<ReviewView />);
    await screen.findByTitle('Splink Review Framing');
    fireEvent.keyDown(document.body, { key: 'r', bubbles: true });
    expect(retrainCalls).toBe(1);

    act(() => { useReviewStore.setState({ labelledCount: 1, queueSource: 'bridge' }); });
    fireEvent.keyDown(document.body, { key: 'r', bubbles: true });
    expect(retrainCalls).toBe(1);

    act(() => { useReviewStore.setState({ queueSource: 'uncertain' }); });
    fireEvent.keyDown(document.body, { key: 'r', bubbles: true });
    await waitFor(() => expect(retrainCalls).toBe(2));
    view2.unmount();

    resetReviewTestState();
    roundsPayload = [
      { id: 'r_hk_ho', round_number: 1, label_set_id: 'ls_ho', label_set_kind: 'holdout', is_holdout: true, status: 'completed', current_index: 1, labeled_count: 1, record_ids: ['default:1:default:2'] },
    ];
    const view3 = renderWithProviders(<ReviewView />);
    await screen.findByTestId('holdout-quarantine-badge');
    fireEvent.keyDown(document.body, { key: 'r', bubbles: true });
    expect(retrainCalls).toBe(2);
    view3.unmount();

    resetReviewTestState();
    roundsPayload = [
      { id: 'r_hk_p2', round_number: 1, label_set_id: 'set_1', status: 'completed', current_index: 1, labeled_count: 1, record_ids: ['default:1:default:2'], model_in_version: 'v1', model_out_version: 'v2' },
    ];
    renderWithProviders(<ReviewView />);
    await screen.findByTestId('apply-model-btn');
    fireEvent.keyDown(document.body, { key: 'r', bubbles: true });
    expect(retrainCalls).toBe(2);
  });
});
