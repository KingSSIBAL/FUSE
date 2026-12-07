import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { queryKeys } from '@/api/queryKeys';
import { showToast } from '@/lib/toast';
import { ReviewView } from './ReviewView';

function resetReviewFocusTestState() {
  useUIStore.getState().resetUIStore();
  useReviewStore.getState().resetReviewStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().setSelectedProject('proj_rev_ex', {
    id: 'proj_rev_ex',
    name: 'Review Extra Project',
    path: 'C:/proj_rev_ex',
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

describe('ReviewFocusAndHoldout round numbering and dashboard invalidation', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('uses rec.round_number for activeRoundData when rounds share started_at timestamps', async () => {
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([
        { id: 'r_1', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2'], started_at: '2026-01-01T00:00:00Z' },
        { id: 'r_2', round_number: 2, label_set_id: 'set_1', status: 'completed', current_index: 1, record_ids: ['default:3:default:4'], started_at: '2026-01-01T00:00:00Z' },
      ])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 1 })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_rn', nonce: 'abc', url: '/api/v1/review/tool/tkt_rn', expires_in_s: 60 })),
    );

    renderWithProviders(<ReviewView />);
    const round1Text = await screen.findByText('Round 1');
    expect(round1Text).toBeInstanceOf(HTMLElement);

    fireEvent.click(screen.getByRole('tab', { name: /Review Rounds/i }));
    const inProgressText = await screen.findByText('Review Round 1 In Progress');
    expect(inProgressText).toBeInstanceOf(HTMLElement);
    const table = screen.getByTestId('review-rounds-table');
    expect(within(table).getByText('Round 1')).toBeInstanceOf(HTMLElement);
  });

  it('invalidates queryKeys.dashboard.all on label persist and auto-label', async () => {
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'r_inv', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2', 'default:3:default:4'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_inv', nonce: 'abc', url: '/api/v1/review/tool/tkt_inv', expires_in_s: 60 })),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.put('*/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ status: 'ok' })),
      http.post('*/api/v1/review/labels', () => HttpResponse.json({ label_id: 'lbl_1' })),
      http.post('*/api/v1/review/rounds/:id/auto-label', () => HttpResponse.json({ labeled_count: 2 })),
    );

    const { queryClient } = renderWithProviders(<ReviewView />);
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');

    fireEvent.click(await screen.findByTestId('decision-match-btn'));
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all }));

    invSpy.mockClear();
    fireEvent.click(screen.getByTestId('auto-label-round-btn'));
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all }));
  });
});

describe('ReviewFocusAndHoldout button double-click guards and retrain error handling', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('guards Start Review Round and Auto-Label against rapid double-clicks with disabled state', async () => {
    let roundPosts = 0;
    let autoPosts = 0;
    let resolveRoundPost!: (r: Response) => void;
    let resolveAutoPost!: (r: Response) => void;
    let hasStarted = false;

    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json(hasStarted ? [{ id: 'r_dbl', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2'] }] : []),
      ),
      http.get('*/api/v1/review/label-sets', () => HttpResponse.json([{ id: 'set_1' }])),
      http.post('*/api/v1/review/rounds', () => {
        roundPosts += 1;
        hasStarted = true;
        return new Promise<Response>((r) => {
          resolveRoundPost = r;
        });
      }),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.85, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_dbl', nonce: 'abc', url: '/api/v1/review/tool/tkt_dbl', expires_in_s: 60 })),
      http.post('*/api/v1/review/rounds/:id/auto-label', () => {
        autoPosts += 1;
        return new Promise<Response>((r) => {
          resolveAutoPost = r;
        });
      }),
    );

    renderWithProviders(<ReviewView />);
    const startBtn = (await screen.findByTestId('start-review-round-btn')) as HTMLButtonElement;
    fireEvent.click(startBtn);
    fireEvent.click(startBtn);
    await waitFor(() => expect(resolveRoundPost).toBeTypeOf('function'));
    expect(roundPosts).toBe(1);
    expect(startBtn.disabled).toBe(true);

    await act(async () => {
      resolveRoundPost(HttpResponse.json({ id: 'r_dbl', label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2'] }));
    });

    const autoBtn = (await screen.findByTestId('auto-label-round-btn')) as HTMLButtonElement;
    fireEvent.click(autoBtn);
    fireEvent.click(autoBtn);
    await waitFor(() => expect(resolveAutoPost).toBeTypeOf('function'));
    expect(autoPosts).toBe(1);
    expect(autoBtn.disabled).toBe(true);

    await act(async () => {
      resolveAutoPost(HttpResponse.json({ detail: 'Temporary error' }, { status: 500 }));
    });
    await waitFor(() => expect(autoBtn.disabled).toBe(false));

    fireEvent.click(autoBtn);
    await waitFor(() => expect(autoPosts).toBe(2));
    await act(async () => {
      resolveAutoPost(HttpResponse.json({ labeled_count: 1 }));
    });
    const completeText = await screen.findByText('Review Round 1 Complete');
    expect(completeText).toBeInstanceOf(HTMLElement);
  });

  it('resets isPolling and sets job progress status on useRetrainRound failure, cancellation, and POST error', async () => {
    let jobStatus = 'failed';
    let failPost = false;
    const toastSpy = vi.spyOn(showToast, 'error');

    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'r_rt_err', round_number: 1, label_set_id: 'set_1', status: 'ready_to_retrain', current_index: 1, record_ids: ['default:1:default:2'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 1 })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_rte', nonce: 'abc', url: '/api/v1/review/tool/tkt_rte', expires_in_s: 60 })),
      http.post('*/api/v1/review/rounds/:id/retrain', () =>
        (failPost ? HttpResponse.json({ detail: 'Insufficient labels' }, { status: 400 }) : HttpResponse.json({ job_id: `job_rt_${jobStatus}` })),
      ),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: jobStatus, error: `Job ${jobStatus}` })),
    );

    renderWithProviders(<ReviewView />);
    const retrainBtn = (await screen.findByTestId('retrain-round-btn')) as HTMLButtonElement;

    fireEvent.click(retrainBtn);
    await waitFor(() => expect(useJobProgressStore.getState().status).toBe('failed'));
    await waitFor(() => expect(retrainBtn.disabled).toBe(false));

    jobStatus = 'cancelled';
    fireEvent.click(retrainBtn);
    await waitFor(() => expect(useJobProgressStore.getState().status).toBe('cancelled'));
    await waitFor(() => expect(retrainBtn.disabled).toBe(false));

    failPost = true;
    fireEvent.click(retrainBtn);
    await waitFor(() => expect(toastSpy).toHaveBeenCalledWith('Retraining failed to start: Insufficient labels'));
    expect(retrainBtn.disabled).toBe(false);
    toastSpy.mockRestore();
  });
});

describe('ReviewFocusAndHoldout auto-start pending queue and colonless pairs fallback', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('auto-starts round when pendingAction is queue only if no in_progress round exists', async () => {
    let createdRounds = 0;
    let existingRounds: Array<Record<string, unknown>> = [];

    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json(existingRounds)),
      http.get('*/api/v1/review/label-sets', () => HttpResponse.json([{ id: 'set_1' }])),
      http.post('*/api/v1/review/rounds', () => {
        createdRounds += 1;
        return HttpResponse.json({ id: `r_auto_${createdRounds}` });
      }),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_pa', nonce: 'abc', url: '/api/v1/review/tool/tkt_pa', expires_in_s: 60 })),
    );

    useUIStore.getState().setPendingAction('queue');
    const first = renderWithProviders(<ReviewView />);
    await waitFor(() => expect(createdRounds).toBe(1));
    expect(useUIStore.getState().pendingAction).toBeNull();
    first.unmount();

    existingRounds = [{ id: 'r_active', label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2'] }];
    useUIStore.getState().setPendingAction('queue');
    renderWithProviders(<ReviewView />);
    await waitFor(() => expect(useUIStore.getState().pendingAction).toBeNull());
    expect(createdRounds).toBe(1);
  });

  it('hydrates candidatePairs from /api/v1/predict/pairs when record_ids lack colons', async () => {
    let pairsLimit: string | null = null;
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'r_nc', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['101', '999'] }]),
      ),
      http.get('*/api/v1/predict/pairs', ({ request }) => {
        pairsLimit = new URL(request.url).searchParams.get('limit');
        return HttpResponse.json({
          rows: [
            { unique_id_l: '101', unique_id_r: '202', source_dataset_l: 'src_a', source_dataset_r: 'src_b' },
            { join_key_l: '303', join_key_r: '404', source_dataset_l: 'default', source_dataset_r: 'default' },
          ],
        });
      }),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_nc', nonce: 'abc', url: '/api/v1/review/tool/tkt_nc', expires_in_s: 60 })),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
    );

    renderWithProviders(<ReviewView />);
    await waitFor(() => {
      expect(pairsLimit).toBe('200');
      expect(useReviewStore.getState().candidatePairs).toEqual([
        { uid_l: '101', uid_r: '202', src_l: 'src_a', src_r: 'src_b' },
      ]);
    });
  });
});

describe('ReviewFocusAndHoldout Apply Model double-click and column visibility toggle', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('guards both Apply Model buttons against rapid double-clicks with disabled state and resets on error', async () => {
    let applyPosts = 0;
    let resolveApply!: (r: Response) => void;
    let roundsPayload: Array<Record<string, unknown>> = [
      { id: 'r_ap_1', round_number: 1, label_set_id: 'set_1', status: 'completed', current_index: 1, record_ids: ['default:1:default:2'], model_out_version: 'v2' },
    ];

    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json(roundsPayload)),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.94, labels_count: 1 })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_ap_dbl', nonce: 'abc', url: '/api/v1/review/tool/tkt_ap_dbl', expires_in_s: 60 })),
      http.post('*/api/v1/training/models/v2/apply', () => {
        applyPosts += 1;
        return new Promise<Response>((r) => {
          resolveApply = r;
        });
      }),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_p_dbl' })),
      http.post('*/api/v1/predict/cluster', () => HttpResponse.json({ job_id: 'job_c_dbl' })),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    const first = renderWithProviders(<ReviewView />);
    const applyBtn = (await screen.findByTestId('apply-model-btn')) as HTMLButtonElement;
    fireEvent.click(applyBtn);
    fireEvent.click(applyBtn);
    await waitFor(() => expect(resolveApply).toBeTypeOf('function'));
    expect(applyPosts).toBe(1);
    expect(applyBtn.disabled).toBe(true);

    await act(async () => {
      resolveApply(HttpResponse.json({ detail: 'Apply failed' }, { status: 500 }));
    });
    await waitFor(() => expect(applyBtn.disabled).toBe(false));

    fireEvent.click(applyBtn);
    await waitFor(() => expect(applyPosts).toBe(2));
    await act(async () => {
      resolveApply(HttpResponse.json({ status: 'ok', threshold_weight: 4.1 }));
    });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true));
    first.unmount();

    applyPosts = 0;
    useUIStore.getState().setSelectedProject('proj_rev_ex2', {
      id: 'proj_rev_ex2',
      name: 'Review Extra Project 2',
      path: 'C:/proj_rev_ex2',
      linkMode: 'dedupe_only',
      activeModelVersion: 2,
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
    roundsPayload = [
      { id: 'r_ap_prev_1', round_number: 1, label_set_id: 'set_1', status: 'completed', current_index: 1, record_ids: ['default:1:default:2'], model_in_version: 'v1', model_out_version: 'v2', pool_flip_rate: 0.007, started_at: '2026-01-01T00:00:00Z', metrics_delta: { positive_labels: 6, negative_labels: 6 } },
      { id: 'r_ap_prev_2', round_number: 2, label_set_id: 'set_1', status: 'completed', current_index: 1, record_ids: ['default:3:default:4'], model_in_version: 'v2', model_out_version: 'v2', pool_flip_rate: 0.005, started_at: '2026-01-02T00:00:00Z', metrics_delta: { positive_labels: 6, negative_labels: 6 } },
      { id: 'r_ap_2', round_number: 3, label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:5:default:6'], model_in_version: 'v2', pool_flip_rate: null, started_at: '2026-01-03T00:00:00Z' },
    ];
    renderWithProviders(<ReviewView />);
    const convBtn = (await screen.findByTestId('apply-model-convergence-btn')) as HTMLButtonElement;
    fireEvent.click(convBtn);
    fireEvent.click(convBtn);
    await waitFor(() => expect(applyPosts).toBe(1));
    expect(convBtn.disabled).toBe(true);
    await act(async () => { resolveApply(HttpResponse.json({ status: 'ok', threshold_weight: 4.3 })); });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true));
    expect(applyPosts).toBe(1);
  });
});

describe('ReviewFocusAndHoldout column visibility toggle', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('toggles individual column visibility once per click in Columns menu without nested checkbox role', async () => {
    const nonce = '0123456789abcdef0123456789abcdef';
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'r_cols', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_cols', nonce, url: '/api/v1/review/tool/tkt_cols', expires_in_s: 60 })),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
    );

    renderWithProviders(<ReviewView />);
    const iframe = await screen.findByTitle('Splink Review Framing');
    await waitFor(() => expect(iframe.getAttribute('src')).toContain('tkt_cols'));
    const postSpy = vi.fn();
    const childWin = { postMessage: postSpy } as unknown as Window;
    Object.defineProperty(iframe, 'contentWindow', { value: childWin, configurable: true });
    fireEvent.load(iframe);
    await waitFor(() => expect(postSpy).toHaveBeenCalled());
    postSpy.mockClear();

    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        source: childWin,
        origin: 'null',
        data: { type: 'FUSE.columns', nonce, all_columns: ['first_name', 'surname', 'dob'], visible_columns: ['first_name', 'surname', 'dob'] },
      }));
    });

    const colsBtn = await screen.findByTestId('review-columns-dropdown');
    expect(colsBtn.textContent).toContain('Columns (3/3)');
    fireEvent.click(colsBtn);

    const surnameItem = await screen.findByRole('menuitemcheckbox', { name: 'surname' });
    expect(surnameItem.getAttribute('aria-checked')).toBe('true');
    expect(within(surnameItem).queryByRole('checkbox')).toBeNull();

    fireEvent.click(within(surnameItem).getByText('surname'));
    await waitFor(() => {
      expect(colsBtn.textContent).toContain('Columns (2/3)');
      expect(surnameItem.getAttribute('aria-checked')).toBe('false');
      expect(postSpy).toHaveBeenCalledWith({ type: 'FUSE.set_visible_columns', visible_columns: ['first_name', 'dob'], nonce }, '*');
    });

    fireEvent.click(within(surnameItem).getByText('surname'));
    await waitFor(() => {
      expect(colsBtn.textContent).toContain('Columns (3/3)');
      expect(surnameItem.getAttribute('aria-checked')).toBe('true');
    });
  });
});

describe('ReviewFocusAndHoldout ticket handshake retry and tab switching tickets', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('exposes Retry Ticket Handshake when tool-ticket fails and recovers on retry', async () => {
    let fail = true;
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([{ id: 'r_err', label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2'] }])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.88 })),
      http.get('*/api/v1/review/tool-ticket', () => (fail
        ? HttpResponse.json({ detail: 'Ticket failed' }, { status: 500 })
        : HttpResponse.json({ ticket_id: 'tkt_ok', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_ok', expires_in_s: 60 }))),
    );
    renderWithProviders(<ReviewView />);
    const retryBtn = await screen.findByRole('button', { name: 'Retry Ticket Handshake' });
    fail = false;
    fireEvent.click(retryBtn);
    const iframe = await screen.findByTitle('Splink Review Framing');
    expect(iframe).toBeInstanceOf(HTMLElement);
  });

  it('mints a fresh review ticket after switching sub-tabs, hides Auto-Label without truth_col, and ignores skipped pairs in labelledCount', async () => {
    let tickets = 0;
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([{ id: 'r_tabs', label_set_id: 'set_1', status: 'in_progress', current_index: 2, labeled_count: 0, record_ids: ['default:1:default:2', 'default:3:default:4', 'default:5:default:6'] }])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.88, labels_count: 0, truth_col: null })),
      http.get('*/api/v1/review/tool-ticket', () => {
        tickets += 1;
        return HttpResponse.json({ ticket_id: `t_tab_${tickets}`, nonce: '0123456789abcdef0123456789abcdef', url: `/api/v1/review/tool/t_tab_${tickets}`, expires_in_s: 60 });
      }),
    );
    renderWithProviders(<ReviewView />);
    const iframe1 = (await screen.findByTitle('Splink Review Framing')) as HTMLIFrameElement;
    expect(iframe1.getAttribute('src')).toContain('/api/v1/review/tool/t_tab_1');
    await waitFor(() => {
      expect(useReviewStore.getState().labelledCount).toBe(0);
      expect(screen.queryByTestId('auto-label-round-btn')).toBeNull();
    });
    fireEvent.click(screen.getByRole('tab', { name: /Review Rounds/i }));
    const roundsTable = await screen.findByTestId('review-rounds-table');
    expect(roundsTable).toBeInstanceOf(HTMLElement);
    fireEvent.click(screen.getByRole('tab', { name: /Interactive Queue/i }));
    await waitFor(() => {
      const iframe2 = screen.getByTitle('Splink Review Framing') as HTMLIFrameElement;
      expect(iframe2.getAttribute('src')).toContain('/api/v1/review/tool/t_tab_2');
    });
    expect(tickets).toBe(2);
  });
});
