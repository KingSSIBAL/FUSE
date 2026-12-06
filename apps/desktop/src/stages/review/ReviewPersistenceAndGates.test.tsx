import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { useJobStore } from '@/state/useJobStore';
import { queryKeys } from '@/api/queryKeys';
import { useGlobalHotkeys } from '@/hooks/useGlobalHotkeys';
import { ReviewView } from '../ReviewView';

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

describe('ReviewView round retrain and threshold sync', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('syncs active model threshold_weight and invalidates training queries after round retrain', async () => {
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([{ id: 'round_rt', label_set_id: 'set_1', status: 'ready_to_retrain', current_index: 1, record_ids: ['default:1:default:2'] }])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 1 })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_rt', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_rt', expires_in_s: 60 })),
      http.post('*/api/v1/review/rounds/:id/retrain', () => HttpResponse.json({ job_id: 'job_rt_1' })),
      http.get('*/api/v1/jobs/job_rt_1', () => HttpResponse.json({ status: 'done' })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 'v2', applied: true, threshold_weight: 3.75 }] })),
    );

    const { queryClient } = renderWithProviders(<ReviewView />);
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');
    const retrainBtn = await screen.findByTestId('retrain-round-btn');
    fireEvent.click(retrainBtn);

    await waitFor(() => {
      expect(useUIStore.getState().projectMetadata?.decisionThreshold).toBe(3.75);
      expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(2);
      expect(useUIStore.getState().projectMetadata?.hasModel).toBe(true);
      expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.training.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.charts.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all });
    });
  });

  it('marks outputs stale and routes guidance to Predict & Cluster after round retrain when v1 clusters exist', async () => {
    useUIStore.getState().updateProjectMetadata({ hasPredictions: true, hasClusters: true });
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready');
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'round_rt_stale', label_set_id: 'set_1', status: 'ready_to_retrain', current_index: 1, record_ids: ['default:1:default:2'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 1 })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 'tkt_rts', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_rts', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/review/rounds/:id/retrain', () => HttpResponse.json({ job_id: 'job_rt_stale' })),
      http.get('*/api/v1/jobs/job_rt_stale', () => HttpResponse.json({ status: 'done' })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v2', applied: true, threshold_weight: 3.75 }] }),
      ),
    );

    renderWithProviders(<ReviewView />);
    fireEvent.click(await screen.findByTestId('retrain-round-btn'));

    await waitFor(() => {
      expect(useUIStore.getState().stageStatuses.outputs.status).toBe('stale');
      expect(useUIStore.getState().stageStatuses.outputs.reason).toBe('Model retrained — re-run Predict & Cluster to update clusters.');
      expect(useUIStore.getState().getNextStepGuidance()).toMatchObject({
        actionLabel: 'Predict & Cluster',
        targetStage: 'matching',
        targetSubStep: 'predict',
        runsAction: true,
      });
    });
  });
});

describe('ReviewView queue navigation and label retry persistence', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('does not double-count pairs < resumedIdx when navigating back to re-label on a resumed round', async () => {
    const cursorUpdates: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'round_back',
            label_set_id: 'set_1',
            status: 'in_progress',
            current_index: 2,
            record_ids: ['default:1:default:2', 'default:3:default:4', 'default:5:default:6', 'default:7:default:8'],
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.85, labels_count: 2 })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 'tkt_bk', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_bk', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.put('*/api/v1/review/rounds/:id/cursor', async ({ request }) => {
        cursorUpdates.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
      http.post('*/api/v1/review/labels', () => HttpResponse.json({ label_id: 'lbl_bk' })),
    );

    renderWithProviders(<ReviewView />);
    await waitFor(() => expect(useReviewStore.getState().labelledCount).toBe(2));

    // Step back to pair 1 (< resumedIdx 2) and re-label it
    fireEvent.click(screen.getByTestId('decision-prev-btn'));
    await waitFor(() => expect(useReviewStore.getState().activePairIndex).toBe(1));
    fireEvent.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => expect(useReviewStore.getState().activePairIndex).toBe(2));
    expect(useReviewStore.getState().labelledCount).toBe(2);
    expect(cursorUpdates.some((u) => u.status === 'completed')).toBe(false);

    // Label pair 2 -> count becomes 3 (still not completed)
    fireEvent.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => expect(useReviewStore.getState().activePairIndex).toBe(3));
    expect(useReviewStore.getState().labelledCount).toBe(3);
    expect(cursorUpdates.some((u) => u.status === 'completed')).toBe(false);

    // Label final pair 3 -> now reaches 4 and marks completed
    fireEvent.click(screen.getByTestId('decision-non-match-btn'));
    await waitFor(() => {
      expect(cursorUpdates).toContainEqual({ current_index: 4, status: 'completed' });
    });
  });

  it('awaits final label persistence before sending completed cursor and completes upon retry', async () => {
    const cursorUpdates: Array<Record<string, unknown>> = [];
    let failSecondLabel = true;
    let labelCalls = 0;
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'round_fail_last', label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2', 'default:3:default:4'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.85, labels_count: 0 })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 'tkt_fl', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_fl', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.put('*/api/v1/review/rounds/:id/cursor', async ({ request }) => {
        cursorUpdates.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
      http.post('*/api/v1/review/labels', () => {
        labelCalls += 1;
        if (labelCalls === 2 && failSecondLabel) {
          return HttpResponse.json({ detail: 'SQLite busy' }, { status: 500 });
        }
        return HttpResponse.json({ label_id: `lbl_${labelCalls}` });
      }),
    );

    renderWithProviders(<ReviewView />);
    fireEvent.click(await screen.findByTestId('decision-match-btn'));
    await waitFor(() => expect(cursorUpdates).toContainEqual({ current_index: 1 }));

    fireEvent.click(screen.getByTestId('decision-non-match-btn'));
    const retryBtn = await screen.findByRole('button', { name: 'Retry Failed Labels' });
    expect(cursorUpdates.some((u) => u.status === 'completed')).toBe(false);

    failSecondLabel = false;
    fireEvent.click(retryBtn);
    await waitFor(() => {
      expect(cursorUpdates).toContainEqual({ current_index: 2, status: 'completed' });
    });
  });
});

describe('ReviewView out-of-order label persistence', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('completes round cursor when Pair 0 POST resolves after final Pair 1 POST (out-of-order)', async () => {
    const cursorUpdates: Array<Record<string, unknown>> = [];
    let resolveFirst!: (r: Response) => void;
    let calls = 0;
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'round_ooo', label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2', 'default:3:default:4'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.85, labels_count: 0 })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 'tkt_ooo', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_ooo', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.put('*/api/v1/review/rounds/:id/cursor', async ({ request }) => {
        cursorUpdates.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
      http.post('*/api/v1/review/labels', () => {
        calls += 1;
        if (calls === 1) {
          return new Promise<Response>((r) => {
            resolveFirst = r;
          });
        }
        return HttpResponse.json({ label_id: 'lbl_2' });
      }),
    );

    renderWithProviders(<ReviewView />);
    fireEvent.click(await screen.findByTestId('decision-match-btn'));
    await waitFor(() => expect(resolveFirst).toBeTypeOf('function'));
    fireEvent.click(screen.getByTestId('decision-non-match-btn'));
    await waitFor(() => expect(calls).toBe(2));
    expect(cursorUpdates.some((u) => u.status === 'completed')).toBe(false);

    await act(async () => {
      resolveFirst(HttpResponse.json({ label_id: 'lbl_1' }));
    });
    await waitFor(() => expect(cursorUpdates).toContainEqual({ current_index: 2, status: 'completed' }));
  });
});

describe('ReviewView watermark remount and prompt states', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('persists resumedIdx watermark across unmount/remount so mid-round resume still completes round', async () => {
    const cursorUpdates: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'round_remount',
            label_set_id: 'set_1',
            status: 'in_progress',
            current_index: 2,
            record_ids: ['default:1:default:2', 'default:3:default:4', 'default:5:default:6', 'default:7:default:8'],
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.85, labels_count: 2 })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_rm', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_rm', expires_in_s: 60 })),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.put('*/api/v1/review/rounds/:id/cursor', async ({ request }) => {
        cursorUpdates.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
      http.post('*/api/v1/review/labels', () => HttpResponse.json({ label_id: 'lbl_rm' })),
    );

    const first = renderWithProviders(<ReviewView />);
    await waitFor(() => expect(useReviewStore.getState().labelledCount).toBe(2));
    fireEvent.click(await screen.findByTestId('decision-match-btn'));
    await waitFor(() => expect(useReviewStore.getState().labelledCount).toBe(3));
    first.unmount();

    renderWithProviders(<ReviewView />);
    fireEvent.click(await screen.findByTestId('decision-non-match-btn'));
    await waitFor(() => {
      expect(useReviewStore.getState().labelledCount).toBe(4);
      expect(cursorUpdates).toContainEqual({ current_index: 4, status: 'completed' });
    });
  });

  it('shows Start Review Round prompt when no rounds exist and in-progress card when active round is incomplete', async () => {
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.85, labels_count: 0 })),
    );

    const first = renderWithProviders(<ReviewView />);
    fireEvent.click(await screen.findByRole('tab', { name: /Review Rounds/i }));
    const noRoundsTitle = await screen.findByText('No Review Rounds Yet');
    expect(noRoundsTitle).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('button', { name: /Start Review Round/i })).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/Review Round \d+ Complete/i)).toBeNull();
    first.unmount();

    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([{ id: 'round_prog', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['a:1:a:2', 'a:3:a:4'] }])),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_prog', nonce: 'abc', url: '/api/v1/review/tool/tkt_prog', expires_in_s: 60 })),
    );

    renderWithProviders(<ReviewView />);
    fireEvent.click(await screen.findByRole('tab', { name: /Review Rounds/i }));
    const inProgressTitle = await screen.findByText('Review Round 1 In Progress');
    expect(inProgressTitle).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('button', { name: /Resume Review Queue/i })).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/Review Round \d+ Complete/i)).toBeNull();
  });
});

describe('ReviewView deduplication and threshold drift metrics', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('deduplicates back-to-back FUSE.labels + label_decision and does not advance queue on secondary SLT rows', async () => {
    const nonce = '0123456789abcdef0123456789abcdef';
    const labelPosts: Array<Record<string, unknown>> = [];
    const cursors: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([{ id: 'r_dup', label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2', 'default:3:default:4', 'default:5:default:6'] }])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.88 })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_d', nonce, url: '/api/v1/review/tool/tkt_d', expires_in_s: 60 })),
      http.put('*/api/v1/review/rounds/:id/cursor', async ({ request }) => {
        cursors.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelPosts.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: `l_${labelPosts.length}` });
      }),
    );
    renderWithProviders(<ReviewView />);
    const iframe = await screen.findByTitle('Splink Review Framing');
    await waitFor(() => expect(useReviewStore.getState().activeRoundId).toBe('r_dup'));
    const childWin = { postMessage: vi.fn() } as unknown as Window;
    Object.defineProperty(iframe, 'contentWindow', { value: childWin, configurable: true });

    window.dispatchEvent(new MessageEvent('message', { source: childWin, origin: 'null', data: { type: 'FUSE.labels', nonce, scores_visible: false, rows: [{ uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default', clerical_match_score: 1.0 }] } }));
    window.dispatchEvent(new MessageEvent('message', { source: childWin, origin: 'null', data: { type: 'label_decision', nonce, scores_visible: false, uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default', clerical_match_score: 1.0 } }));
    await waitFor(() => expect(labelPosts).toHaveLength(1));
    expect(useReviewStore.getState().activePairIndex).toBe(1);
    expect(cursors).toEqual([{ current_index: 1 }]);

    window.dispatchEvent(new MessageEvent('message', { source: childWin, origin: 'null', data: { type: 'FUSE.labels', nonce, scores_visible: false, rows: [{ uid_l: '1', uid_r: '99', src_l: 'default', src_r: 'default', clerical_match_score: 0.0 }] } }));
    await waitFor(() => expect(labelPosts).toHaveLength(2));
    expect(useReviewStore.getState().activePairIndex).toBe(1);
    expect(cursors).toEqual([{ current_index: 1 }]);
  });

  it('passes model_version to kpis and computes > 3.0 threshold_weight_drift alert and delta_f1 from training models (G-11)', async () => {
    const kpiVers: Array<string | null> = [];
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([{ id: 'r_drift', label_set_id: 'set_1', status: 'completed', current_index: 2, record_ids: ['default:1:default:2', 'default:3:default:4'], model_in_version: 'v0001', model_out_version: 'v0002', pool_pair_flips: 12, pool_flip_rate: 0.02 }])),
      http.get('*/api/v1/dashboard/kpis', ({ request }) => {
        kpiVers.push(new URL(request.url).searchParams.get('model_version'));
        return HttpResponse.json({ f1: 0.94, labels_count: 10 });
      }),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 'v0001', threshold_weight: 1.5, metrics: { f1: 0.85 } }, { version: 'v0002', parent_version: 'v0001', threshold_weight: 5.2, metrics: { f1: 0.94 } }] })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_dr', nonce: 'abc', url: '/api/v1/review/tool/tkt_dr', expires_in_s: 60 })),
    );
    renderWithProviders(<ReviewView />);
    const driftNotice = await screen.findByText('Notice: Threshold Drift > 3.0 Points');
    expect(driftNotice).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('+3.7')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('+0.090 this round')).toBeInstanceOf(HTMLElement);
    expect(kpiVers).toContain('v0002');
  });

  it('closes open JobDrawer on first Escape without exiting ReviewView Focus Mode, then exits Focus Mode on second Escape', async () => {
    function HotkeyHarness() {
      useGlobalHotkeys();
      return <ReviewView />;
    }
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([{ id: 'r_esc', label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2'], model_in_version: 'v0001' }])),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_esc', nonce: 'n'.repeat(24), url: '/api/v1/review/tool/tkt_esc', expires_in_s: 60 })),
    );
    act(() => {
      useUIStore.getState().setFocusMode(true);
      useJobStore.getState().setDrawerOpen(true);
    });
    renderWithProviders(<HotkeyHarness />);
    expect(await screen.findByTitle('Splink Review Framing')).toBeInstanceOf(HTMLElement);

    act(() => {
      document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    });
    expect(useJobStore.getState().isDrawerOpen).toBe(false);
    expect(useUIStore.getState().isFocusMode).toBe(true);

    act(() => {
      document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    });
    expect(useUIStore.getState().isFocusMode).toBe(false);
  });
});

describe('ReviewView cross-source colon UIDs and 2-round stabilization gate', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('parses cross-source colon UIDs using configured project sources for ticket requests', async () => {
    const ticketRecords: Array<string | null> = [];
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json({
          project_name: 'Cross Source',
          link_mode: 'link_only',
          seed: 42,
          sources: [{ name: 'crm' }, { name: 'erp' }],
          blocking: [],
          comparisons: [],
        }),
      ),
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          { id: 'r_colon_xsrc', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['crm:cust:100:erp:vend:200'] },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 0 })),
      http.get('*/api/v1/review/tool-ticket', ({ request }) => {
        ticketRecords.push(new URL(request.url).searchParams.get('record_id'));
        return HttpResponse.json({ ticket_id: 'tkt_xsrc', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_xsrc', expires_in_s: 60 });
      }),
    );

    renderWithProviders(<ReviewView />);
    await waitFor(() => {
      expect(useReviewStore.getState().candidatePairs).toEqual([{ src_l: 'crm', uid_l: 'cust:100', src_r: 'erp', uid_r: 'vend:200' }]);
      expect(ticketRecords).toContain('crm:::cust:100:::erp:::vend:200');
    });
  });
});

describe('ReviewView 2-round stabilization gate and cumulative drift', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('requires 2 consecutive completed non-holdout rounds with pool_flip_rate < 0.01 before displaying stabilization banners', async () => {
    let roundsPayload: Array<Record<string, unknown>> = [
      { id: 'r_single', round_number: 1, label_set_id: 'set_1', status: 'completed', current_index: 2, record_ids: ['default:1:default:2', 'default:3:default:4'], model_in_version: 'v1', model_out_version: 'v2', pool_pair_flips: 10, pool_flip_rate: 0.005, started_at: '2026-01-01T00:00:00Z' },
    ];
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json(roundsPayload)),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.92, labels_count: 2 })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_st', nonce: 'abc', url: '/api/v1/review/tool/tkt_st', expires_in_s: 60 })),
    );

    const first = renderWithProviders(<ReviewView />);
    expect(await screen.findByText('Review Round 1 Complete')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('Stop guidance: model has stabilized')).toBeNull();
    expect(screen.queryByTestId('apply-model-convergence-btn')).toBeNull();
    first.unmount();

    resetReviewTestState();
    roundsPayload = [
      { id: 'r_st_2', round_number: 3, label_set_id: 'set_1', status: 'completed', current_index: 2, record_ids: ['default:3:default:4'], model_in_version: 'v2', model_out_version: 'v3', pool_pair_flips: 8, pool_flip_rate: 0.004, started_at: '2026-01-03T00:00:00Z', metrics_delta: { positive_labels: 6, negative_labels: 6 } },
      { id: 'r_ho_mid', round_number: 2, label_set_id: 'set_ho', label_set_kind: 'holdout', is_holdout: true, status: 'completed', current_index: 200, record_ids: ['default:9:default:10'], pool_flip_rate: null, started_at: '2026-01-02T00:00:00Z' },
      { id: 'r_st_1', round_number: 1, label_set_id: 'set_1', status: 'completed', current_index: 2, record_ids: ['default:1:default:2'], model_in_version: 'v1', model_out_version: 'v2', pool_pair_flips: 12, pool_flip_rate: 0.006, started_at: '2026-01-01T00:00:00Z', metrics_delta: { positive_labels: 5, negative_labels: 5 } },
    ];

    const second = renderWithProviders(<ReviewView />);
    expect(await screen.findByText('Stop guidance: model has stabilized')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/Pool flip rate is under 1% \(0\.40%\) across 2 consecutive rounds\./i)).toBeInstanceOf(HTMLElement);
    second.unmount();

    resetReviewTestState();
    roundsPayload = [
      { id: 'r_st_3', round_number: 4, label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:5:default:6'], model_in_version: 'v3', pool_flip_rate: null, started_at: '2026-01-04T00:00:00Z' },
      ...roundsPayload,
    ];
    renderWithProviders(<ReviewView />);
    const convBtn = await screen.findByTestId('apply-model-convergence-btn');
    expect(convBtn).toBeInstanceOf(HTMLButtonElement);
  });

  it('measures cumulative threshold_weight_drift from applied pool-base model and preserves >30 threshold on apply (#19-UI, #36)', async () => {
    const clusterBodies: Array<{ threshold_match_weight: number }> = [];
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_cum',
            round_number: 2,
            label_set_id: 'set_1',
            status: 'completed',
            current_index: 2,
            record_ids: ['default:1:default:2'],
            model_in_version: 'v2',
            model_out_version: 'v3',
            pool_pair_flips: 10,
            pool_flip_rate: 0.02,
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.95, labels_count: 4 })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            { version: 'v1', applied: true, threshold_weight: 1.5, metrics: { f1: 0.82 } },
            { version: 'v2', parent_version: 'v1', applied: false, threshold_weight: 3.4, metrics: { f1: 0.90 } },
            { version: 'v3', parent_version: 'v2', applied: false, threshold_weight: 5.0, metrics: { f1: 0.95 } },
          ],
        }),
      ),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_cum', nonce: 'abc', url: '/api/v1/review/tool/tkt_cum', expires_in_s: 60 })),
      http.post('*/api/v1/training/models/v3/apply', () => HttpResponse.json({ status: 'ok', threshold_weight: 35.4 })),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_p_cum' })),
      http.post('*/api/v1/predict/cluster', async ({ request }) => {
        clusterBodies.push((await request.json()) as { threshold_match_weight: number });
        return HttpResponse.json({ job_id: 'job_c_cum' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<ReviewView />);
    expect(await screen.findByText('Notice: Threshold Drift > 3.0 Points')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('+3.5')).toBeInstanceOf(HTMLElement);

    fireEvent.click(screen.getByTestId('apply-model-btn'));
    await waitFor(() => {
      expect(clusterBodies).toContainEqual(expect.objectContaining({ threshold_match_weight: 35.4 }));
      expect(useUIStore.getState().projectMetadata?.decisionThreshold).toBe(35.4);
    });
  });
});
