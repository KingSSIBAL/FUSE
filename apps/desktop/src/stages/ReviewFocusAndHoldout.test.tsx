import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { queryKeys } from '@/api/queryKeys';
import { showToast } from '@/lib/toast';
import { IncrementalMatchingView } from '@/features/outputs/IncrementalMatchingView';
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

describe('ReviewFocusAndHoldout project switch aborts and query key qualification', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('aborts in-flight start, auto-label, retrain, apply, and pendingAction queue across A -> B -> A project switches', async () => {
    let resolveSets!: (r: Response) => void;
    let resolveAuto!: (r: Response) => void;
    let resolveRetrain!: (r: Response) => void;
    let resolveApply!: (r: Response) => void;
    const pendingRoundResolvers: Array<(r: Response) => void> = [];
    let holdRounds = false;
    let roundPosts = 0;
    let setGets = 0;
    let roundsPayload: Array<Record<string, unknown>> = [
      { id: 'r_aba_prev_1', round_number: 1, label_set_id: 'set_1', status: 'completed', current_index: 1, record_ids: ['default:1:default:2'], model_in_version: 'v1', model_out_version: 'v2', pool_flip_rate: 0.006, started_at: '2026-01-01T00:00:00Z', metrics_delta: { positive_labels: 6, negative_labels: 6 } },
      { id: 'r_aba_prev_2', round_number: 2, label_set_id: 'set_1', status: 'completed', current_index: 1, record_ids: ['default:3:default:4'], model_in_version: 'v2', model_out_version: 'v2', pool_flip_rate: 0.004, started_at: '2026-01-02T00:00:00Z', metrics_delta: { positive_labels: 6, negative_labels: 6 } },
      { id: 'r_aba', round_number: 3, label_set_id: 'set_1', status: 'in_progress', current_index: 0, record_ids: ['default:5:default:6'], model_in_version: 'v2', pool_flip_rate: null, started_at: '2026-01-03T00:00:00Z' },
    ];
    const switchABA = () => {
      const metaA = { id: 'proj_rev_ex', name: 'A', path: 'C:/a', linkMode: 'dedupe_only' as const, activeModelVersion: 2, isModelApplied: false, hasSources: true, isProfiled: true, isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: false, labelCount: 0 };
      const metaB = { ...metaA, id: 'proj_b', name: 'B', path: 'C:/b' };
      act(() => {
        useUIStore.getState().setSelectedProject('proj_b', metaB);
      });
      act(() => {
        useUIStore.getState().setSelectedProject('proj_rev_ex', metaA);
        useUIStore.getState().setActiveStage('review', 'queue');
      });
    };

    server.use(
      http.get('*/api/v1/review/rounds', () => {
        if (holdRounds) {
          return new Promise<Response>((r) => {
            pendingRoundResolvers.push(r);
          });
        }
        return HttpResponse.json(roundsPayload);
      }),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, truth_col: 'cluster' })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_aba', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_aba', expires_in_s: 60 })),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.get('*/api/v1/review/label-sets', () => {
        setGets += 1;
        return new Promise<Response>((r) => {
          resolveSets = r;
        });
      }),
      http.post('*/api/v1/review/rounds', () => {
        roundPosts += 1;
        return HttpResponse.json({ id: 'r_new_aba' });
      }),
      http.post('*/api/v1/review/rounds/:id/auto-label', () => new Promise<Response>((r) => {
        resolveAuto = r;
      })),
      http.post('*/api/v1/review/rounds/:id/retrain', () => new Promise<Response>((r) => {
        resolveRetrain = r;
      })),
      http.post('*/api/v1/training/models/v2/apply', () => new Promise<Response>((r) => {
        resolveApply = r;
      })),
    );

    const view = renderWithProviders(<ReviewView />);
    fireEvent.click(await screen.findByTestId('auto-label-round-btn'));
    fireEvent.click(await screen.findByTestId('apply-model-convergence-btn'));
    await waitFor(() => {
      expect(resolveAuto).toBeTypeOf('function');
      expect(resolveApply).toBeTypeOf('function');
    });

    switchABA();
    await act(async () => {
      resolveAuto(HttpResponse.json({ labeled_count: 1 }));
      resolveApply(HttpResponse.json({ status: 'ok', threshold_weight: 9.9 }));
    });
    expect(useReviewStore.getState().labelledCount).toBe(0);
    expect(useUIStore.getState().activeStage).toBe('review');
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(false);

    roundsPayload = [{ id: 'r_aba_rt', round_number: 1, label_set_id: 'set_1', status: 'ready_to_retrain', current_index: 1, record_ids: ['default:1:default:2'] }];
    view.unmount();
    const rtView = renderWithProviders(<ReviewView />);
    const rtBtn = (await screen.findByTestId('retrain-round-btn')) as HTMLButtonElement;
    fireEvent.click(rtBtn);
    await waitFor(() => expect(resolveRetrain).toBeTypeOf('function'));
    expect(rtBtn.disabled).toBe(true);
    switchABA();
    await waitFor(() => expect((screen.getByTestId('retrain-round-btn') as HTMLButtonElement).disabled).toBe(false));
    await act(async () => {
      resolveRetrain(HttpResponse.json({ job_id: 'job_aba' }));
    });
    expect(useJobStore.getState().selectedJobId).toBeNull();
    expect(useJobProgressStore.getState().status).toBe('idle');

    roundsPayload = [];
    act(() => {
      useReviewStore.getState().resetReviewStore();
    });
    fireEvent.click(await screen.findByTestId('start-review-round-btn'));
    await waitFor(() => expect(resolveSets).toBeTypeOf('function'));
    switchABA();
    await act(async () => {
      resolveSets(HttpResponse.json([{ id: 'set_1' }]));
    });
    expect(roundPosts).toBe(0);

    rtView.unmount();
    const setsBeforePending = setGets;
    holdRounds = true;
    useUIStore.getState().setPendingAction('queue');
    renderWithProviders(<ReviewView />);
    await waitFor(() => expect(pendingRoundResolvers.length).toBeGreaterThanOrEqual(2));
    holdRounds = false;
    switchABA();
    await act(async () => {
      for (const r of pendingRoundResolvers) {
        r(HttpResponse.json([]));
      }
    });
    expect(setGets).toBe(setsBeforePending);
  });
});

describe('ReviewFocusAndHoldout query key qualification and async continuation aborts', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('qualifies fetchQuery keys and useReviewTicket with currentProjectId and aborts stale async continuations on project switch', async () => {
    let resolveSets!: (r: Response) => void;
    let resolveAuto!: (r: Response) => void;
    let resolveApply!: (r: Response) => void;
    let ticketCalls = 0;
    let roundPosts = 0;
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json(useUIStore.getState().currentProjectId === 'proj_b'
        ? [{ id: 'rb', label_set_id: 'sb', status: 'completed', current_index: 1, record_ids: ['default:1:default:2'], model_out_version: 'v2' }]
        : [{ id: 'ra', label_set_id: 'sa', status: 'in_progress', current_index: 0, record_ids: ['default:1:default:2'], model_in_version: 'v1' }])),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, truth_col: 'cluster' })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('*/api/v1/review/tool-ticket', () => {
        ticketCalls += 1;
        return HttpResponse.json({ ticket_id: `t_${ticketCalls}`, nonce: '0123456789abcdef0123456789abcdef', url: `/api/v1/review/tool/t_${ticketCalls}`, expires_in_s: 60 });
      }),
      http.get('*/api/v1/review/label-sets', () => new Promise<Response>((r) => {
        resolveSets = r;
      })),
      http.post('*/api/v1/review/rounds', () => {
        roundPosts += 1;
        return HttpResponse.json({ id: 'new_r' });
      }),
      http.post('*/api/v1/review/rounds/:id/auto-label', () => new Promise<Response>((r) => {
        resolveAuto = r;
      })),
      http.post('*/api/v1/training/models/v2/apply', () => new Promise<Response>((r) => {
        resolveApply = r;
      })),
    );
    const queryClient = (await import('@/test/utils')).createTestQueryClient();
    const fetchSpy = vi.spyOn(queryClient, 'fetchQuery');
    renderWithProviders(<ReviewView />, { queryClient });
    fireEvent.click(await screen.findByTestId('auto-label-round-btn'));
    await waitFor(() => {
      expect(ticketCalls).toBe(1);
      expect(fetchSpy).toHaveBeenCalledWith(expect.objectContaining({ queryKey: ['review', 'rounds', 'proj_rev_ex'] }));
      expect(fetchSpy).toHaveBeenCalledWith(expect.objectContaining({ queryKey: ['dashboard', 'kpis', 'v1', 'proj_rev_ex'] }));
    });
    act(() => {
      useReviewStore.getState().resetReviewStore();
    });
    fireEvent.click(await screen.findByTestId('start-review-round-btn'));
    await waitFor(() => expect(resolveSets).toBeTypeOf('function'));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_b', {
        id: 'proj_b',
        name: 'B',
        path: 'C:/b',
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
    });
    await act(async () => {
      resolveSets(HttpResponse.json([{ id: 'sa' }]));
      resolveAuto(HttpResponse.json({ labeled_count: 1 }));
    });
    expect(roundPosts).toBe(0);
    await waitFor(() => expect(ticketCalls).toBe(2));

    fireEvent.click(await screen.findByTestId('apply-model-btn'));
    await waitFor(() => expect(resolveApply).toBeTypeOf('function'));
    act(() => {
      useUIStore.getState().setSelectedProject('proj_c', {
        id: 'proj_c',
        name: 'C',
        path: 'C:/c',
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
    });
    await act(async () => {
      resolveApply(HttpResponse.json({ status: 'ok' }));
    });
    expect(useUIStore.getState().projectMetadata).toMatchObject({ id: 'proj_c', isModelApplied: false });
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

describe('ReviewFocusAndHoldout 4-band holdout dataset and blind review', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('generates 4-band holdout dataset (queued & ready), enforces blind review, exports/imports worksheets, and blocks retrain', async () => {
    const nonce = '0123456789abcdef0123456789abcdef';
    const holdoutBodies: Array<Record<string, unknown>> = [];
    const labelBodies: Array<Record<string, unknown>> = [];
    const exportBodies: Array<Record<string, unknown>> = [];
    const importBodies: Array<Record<string, unknown>> = [];
    let retrainCalls = 0;
    let createdHumanSets = 0;
    let hasHoldoutRound = false;

    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json(hasHoldoutRound ? [{
        id: 'r_ho_1',
        round_number: 1,
        label_set_id: 'ls_ho',
        label_set_kind: 'holdout',
        status: 'in_progress',
        current_index: 0,
        record_ids: ['ho:::acct:10:::ho:::acct:20'],
        metrics_delta: { kind: 'holdout_4band', cutpoints: [-4, 0, 4], N_h: [500, 100, 50, 25], n_sampled: [1, 0, 0, 0] },
      }] : [])),
      http.post('*/api/v1/review/holdout-sample', async ({ request }) => {
        holdoutBodies.push((await request.json()) as Record<string, unknown>);
        hasHoldoutRound = true;
        return HttpResponse.json({ status: 'queued', job_id: 'job_ho_bench', label_set_id: 'ls_ho' });
      }),
      http.get('*/api/v1/jobs/job_ho_bench', () => HttpResponse.json({ status: 'done' })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 'v1', applied: true, threshold_weight: 2.0 }] })),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ precision: 0.91, recall: 0.87, f1: 0.89, labels_count: 1, truth_col: null })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 't_ho', nonce, url: '/api/v1/review/tool/t_ho', expires_in_s: 60 })),
      http.post('*/api/v1/review/rounds/r_ho_1/export-worksheet', async ({ request }) => {
        const body = (await request.json()) as Record<string, unknown>;
        exportBodies.push(body);
        return HttpResponse.json({ status: 'exported', round_id: 'r_ho_1', path: `C:/proj_rev_ex/ws.${String(body.format)}`, format: body.format, row_count: 1 });
      }),
      http.post('*/api/v1/review/labels/import', async ({ request }) => {
        importBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ imported_count: 1, positive_count: 1, negative_count: 0 });
      }),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: 'lbl_ho_1' });
      }),
      http.put('*/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ status: 'ok' })),
      http.post('*/api/v1/review/rounds/:id/retrain', () => {
        retrainCalls += 1;
        return HttpResponse.json({ detail: 'Forbidden' }, { status: 409 });
      }),
      http.get('*/api/v1/review/label-sets', () => HttpResponse.json([{ id: 'ls_ho', kind: 'holdout', name: 'Holdout' }])),
      http.post('*/api/v1/review/label-sets', () => {
        createdHumanSets += 1;
        return HttpResponse.json({ id: 'ls_hum', kind: 'human' });
      }),
      http.post('*/api/v1/review/rounds', () => HttpResponse.json({ id: 'r_hum_1', label_set_id: 'ls_hum', status: 'in_progress', record_ids: ['default:1:default:2'] })),
    );

    useReviewStore.setState({ hideScores: false });
    renderWithProviders(<ReviewView />);

    fireEvent.click(await screen.findByTestId('generate-holdout-btn'));
    const holdoutBadge = await screen.findByTestId('holdout-dataset-badge');
    expect(holdoutBadge).toBeInstanceOf(HTMLElement);
    expect(holdoutBodies).toEqual([{ n_per_band: 250, cutpoints: [-4, 0, 4] }]);
    expect(useReviewStore.getState().hideScores).toBe(true);

    const blindBtn = screen.getByTestId('toggle-blind-scores-btn') as HTMLButtonElement;
    expect(blindBtn.disabled).toBe(true);
    await waitFor(() => expect(screen.queryByTestId('auto-label-round-btn')).toBeNull());
    expect(blindBtn.getAttribute('aria-pressed')).toBe('false');
    fireEvent.keyDown(document.body, { key: 'b', bubbles: true });
    expect(useReviewStore.getState().hideScores).toBe(true);
    expect(screen.queryByText('Bayesian Evidence Breakdown')).toBeNull();

    const iframe = await screen.findByTitle('Splink Review Framing');
    await waitFor(() => expect(iframe.getAttribute('src')).toContain('/api/v1/review/tool/t_ho'), { timeout: 3000 });
    const postSpy = vi.fn();
    Object.defineProperty(iframe, 'contentWindow', { value: { postMessage: postSpy }, configurable: true });
    fireEvent.load(iframe);
    await waitFor(
      () => expect(postSpy).toHaveBeenCalledWith({ type: 'slt:set-scores-visible', scores_visible: false, nonce }, '*'),
      { timeout: 3000 },
    );

    fireEvent.click(screen.getByTestId('export-worksheet-btn'));
    await waitFor(() => expect(exportBodies).toEqual([{ format: 'xlsx' }]));
    fireEvent.change(screen.getByTestId('worksheet-format-select'), { target: { value: 'csv' } });
    fireEvent.click(screen.getByTestId('export-worksheet-btn'));
    await waitFor(() => expect(exportBodies).toEqual([{ format: 'xlsx' }, { format: 'csv' }]));

    fireEvent.click(screen.getByTestId('import-annotations-btn'));
    fireEvent.change(await screen.findByTestId('import-file-path-input'), { target: { value: 'C:/proj_rev_ex/ws.csv' } });
    fireEvent.click(screen.getByTestId('submit-import-labels-btn'));
    await waitFor(() => expect(importBodies[0]).toMatchObject({ file_path: 'C:/proj_rev_ex/ws.csv', kind: 'holdout', round_id: 'r_ho_1' }));

    fireEvent.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => expect(labelBodies[0]).toMatchObject({ uid_l: 'acct:10', uid_r: 'acct:20', src_l: 'ho', src_r: 'ho', queue_source: 'holdout', scores_visible: false, clerical_match_score: 1.0 }));

    const retrainBtn = (await screen.findByTestId('retrain-round-btn')) as HTMLButtonElement;
    expect(retrainBtn.disabled).toBe(true);
    expect(screen.getByText('+1 Labels Incorporated')).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('holdout-quarantine-badge').textContent).toContain('Holdout Dataset (Quarantined from Training)');
    fireEvent.click(retrainBtn);
    expect(retrainCalls).toBe(0);

    fireEvent.click(screen.getByRole('button', { name: 'View Holdout Evaluation' }));
    const htBadge = await screen.findByTestId('ht-unbiased-badge');
    expect(htBadge).toBeInstanceOf(HTMLElement);

    fireEvent.click(screen.getByRole('tab', { name: /Interactive Queue/i }));
    act(() => {
      hasHoldoutRound = false;
      useReviewStore.getState().resetReviewStore();
    });
    fireEvent.click(await screen.findByTestId('start-review-round-btn'));
    await waitFor(() => expect(createdHumanSets).toBe(1));
  });
});

describe('ReviewFocusAndHoldout accuracy dashboard holdout vs training evaluation', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('toggles HT-weighted Holdout Evaluation vs Training Pairs in AccuracyDashboard without leaking holdout pair weights', async () => {
    const kpiModes: Array<string | null> = [];
    const curveModes: Array<string | null> = [];
    let prChartCalls = 0;
    let rocChartCalls = 0;
    let waterfallCalls = 0;
    let previewPairCalls = 0;
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([{
        id: 'r_ho_dash',
        round_number: 1,
        label_set_id: 'ls_ho',
        label_set_kind: 'holdout',
        status: 'in_progress',
        current_index: 0,
        record_ids: ['default:::11:::default:::22'],
        metrics_delta: { kind: 'holdout_4band' },
      }])),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 't_hd', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_hd', expires_in_s: 60 })),
      http.get('*/api/v1/dashboard/kpis', ({ request }) => {
        const mode = new URL(request.url).searchParams.get('evaluation_mode');
        kpiModes.push(mode);
        return HttpResponse.json(mode === 'holdout'
          ? { precision: 0.88, recall: 0.82, f1: 0.849, f1_ci95: 0.024, pr_auc: 0.912, mcc: 0.831, labels_count: 120 }
          : { precision: 0.96, recall: 0.94, f1: 0.95, pr_auc: 0.98, mcc: 0.93, labels_count: 30 });
      }),
      http.get('*/api/v1/charts/match_weights_histogram', () => HttpResponse.json({ spec: null })),
      http.get('*/api/v1/charts/precision_recall', () => {
        prChartCalls += 1;
        return HttpResponse.json({ spec: null });
      }),
      http.get('*/api/v1/charts/roc', () => {
        rocChartCalls += 1;
        return HttpResponse.json({ spec: null });
      }),
      http.get('*/api/v1/dashboard/curves', ({ request }) => {
        curveModes.push(new URL(request.url).searchParams.get('evaluation_mode'));
        return HttpResponse.json({ precision_recall: [{ x: 0.82, y: 0.88, threshold: 0.0 }], roc: [{ x: 0.02, y: 0.82, threshold: 0.0 }] });
      }),
      http.get('*/api/v1/predict/pairs', () => {
        previewPairCalls += 1;
        return HttpResponse.json({ rows: [{ join_key_l: '11', join_key_r: '22', match_weight: 9.5 }] });
      }),
      http.post('*/api/v1/charts/score-pair', () => {
        waterfallCalls += 1;
        return HttpResponse.json({ spec: null });
      }),
    );

    renderWithProviders(<ReviewView />);
    await screen.findByTestId('holdout-dataset-badge');
    fireEvent.click(screen.getByRole('tab', { name: /Accuracy Dashboard/i }));

    const holdoutToggle = await screen.findByTestId('eval-mode-holdout-btn');
    fireEvent.click(holdoutToggle);
    const htBadge = await screen.findByTestId('ht-unbiased-badge');
    expect(htBadge).toBeInstanceOf(HTMLElement);
    expect(htBadge.textContent).toBe('HT Weighted');
    const scoreVal = await screen.findByText('0.849');
    expect(scoreVal).toBeInstanceOf(HTMLElement);
    const scopeTxt = screen.getByTestId('holdout-estimator-scope').textContent ?? '';
    expect(scopeTxt).toContain('design-unbiased');
    expect(scopeTxt).toContain('ratio estimates');
    expect(scopeTxt).toContain('blocker-generated eligible candidate pairs only');
    expect(screen.getByTestId('ht-f1-ci95').textContent).toBe('±0.024 (approx. 95% CI)');
    expect(screen.getByTestId('ht-f1-ci95').getAttribute('title')).toContain('coverage is not guaranteed to be exactly 95%');
    expect(screen.getByText('Pairwise sample (no cluster graph)')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('P: 0.880')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('R: 0.820')).toBeInstanceOf(HTMLElement);
    const curvesGrid = await screen.findByTestId('pr-roc-curves-grid');
    expect(curvesGrid).toBeInstanceOf(HTMLElement);
    expect(curveModes).toContain('holdout');

    fireEvent.click(screen.getByTestId('eval-mode-training-btn'));
    const trainingScore = await screen.findByText('0.950');
    expect(trainingScore).toBeInstanceOf(HTMLElement);
    expect(kpiModes).toContain('training');
    await waitFor(() => expect(curveModes).toContain('training'));
    expect(prChartCalls).toBe(0);
    expect(rocChartCalls).toBe(0);

    fireEvent.click(screen.getByRole('tab', { name: 'Bayesian Waterfall Breakdown' }));
    await screen.findByRole('status', { name: 'No pair selected for waterfall breakdown' });
    expect(previewPairCalls).toBe(0);
    expect(waterfallCalls).toBe(0);
  });
});

describe('ReviewFocusAndHoldout tool-ticket scores_visible and postMessage reveal', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('passes scores_visible and model_version to tool-ticket/labels and reveals via postMessage without ticket refetch', async () => {
    const nonce = '0123456789abcdef0123456789abcdef';
    const ticketQueries: Array<{ scores_visible: string | null; model_version: string | null }> = [];
    const labelBodies: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'r_sv', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, model_in_version: 'v0002', record_ids: ['default:1:default:2', 'default:3:default:4'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', ({ request }) => {
        const sp = new URL(request.url).searchParams;
        ticketQueries.push({ scores_visible: sp.get('scores_visible'), model_version: sp.get('model_version') });
        return HttpResponse.json({ ticket_id: `t_sv_${ticketQueries.length}`, nonce, url: `/api/v1/review/tool/t_sv_${ticketQueries.length}`, expires_in_s: 60 });
      }),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.put('*/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ status: 'ok' })),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: `lbl_sv_${labelBodies.length}` });
      }),
    );

    renderWithProviders(<ReviewView />);
    const iframe = await screen.findByTitle('Splink Review Framing');
    await waitFor(() => {
      expect(ticketQueries).toEqual([{ scores_visible: 'false', model_version: 'v0002' }]);
      expect(iframe.getAttribute('src')).toContain('/api/v1/review/tool/t_sv_1');
    }, { timeout: 3000 });

    const postSpy = vi.fn();
    Object.defineProperty(iframe, 'contentWindow', { value: { postMessage: postSpy }, configurable: true });
    fireEvent.load(iframe);
    await waitFor(
      () => expect(postSpy).toHaveBeenCalledWith({ type: 'slt:set-scores-visible', scores_visible: false, nonce }, '*'),
      { timeout: 3000 },
    );
    postSpy.mockClear();

    fireEvent.click(screen.getByTestId('toggle-blind-scores-btn'));
    await waitFor(
      () => expect(postSpy).toHaveBeenCalledWith({ type: 'slt:set-scores-visible', scores_visible: true, nonce }, '*'),
      { timeout: 3000 },
    );
    expect(ticketQueries).toHaveLength(1);

    fireEvent.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => {
      expect(labelBodies[0]).toMatchObject({ scores_visible: true, model_version: 'v0002' });
      expect(ticketQueries).toEqual([{ scores_visible: 'false', model_version: 'v0002' }, { scores_visible: 'true', model_version: 'v0002' }]);
    });
  });
});

describe('ReviewFocusAndHoldout project-wide blind holdout lock and Bridge Focus Mode (REV-10 / OUT-06)', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('enforces project-wide blind lock on human rounds whenever any round in roundsList has is_holdout=true and status=in_progress', async () => {
    const user = userEvent.setup();
    const labelBodies: Array<Record<string, unknown>> = [];
    const ticketScoresVis: Array<string | null> = [];

    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_human_1',
            round_number: 1,
            label_set_id: 'set_human',
            label_set_kind: 'human',
            is_holdout: false,
            status: 'in_progress',
            current_index: 0,
            model_in_version: 'v1',
            record_ids: ['default:1:default:2'],
            started_at: '2026-01-01T00:00:00Z',
          },
          {
            id: 'r_holdout_bg',
            round_number: 2,
            label_set_id: 'set_ho',
            is_holdout: true,
            status: 'in_progress',
            current_index: 0,
            model_in_version: 'v1',
            record_ids: ['default:9:default:10'],
            started_at: '2026-01-02T00:00:00Z',
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', ({ request }) => {
        ticketScoresVis.push(new URL(request.url).searchParams.get('scores_visible'));
        return HttpResponse.json({ ticket_id: 't_lock', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_lock', expires_in_s: 60 });
      }),
      http.put('*/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ status: 'ok' })),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: 'lbl_locked_1' });
      }),
    );

    useReviewStore.setState({ hideScores: false });
    const { container } = renderWithProviders(<ReviewView />);

    await waitFor(() => {
      const blindBtn = screen.getByTestId('toggle-blind-scores-btn') as HTMLButtonElement;
      expect(blindBtn.disabled).toBe(true);
      expect(blindBtn.textContent).toContain('Blind Mode (Locked)');
      expect(useReviewStore.getState().hideScores).toBe(true);
      expect(ticketScoresVis).toContain('false');
    });
    expect(await axe(container)).toHaveNoViolations();

    fireEvent.keyDown(document.body, { key: 'b', bubbles: true });
    expect(useReviewStore.getState().hideScores).toBe(true);

    await user.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => {
      expect(labelBodies[0]).toMatchObject({
        round_id: 'r_human_1',
        queue_source: 'uncertain',
        scores_visible: false,
      });
    });
  });

});

describe('ReviewFocusAndHoldout Bridge Focus Mode (REV-10 / OUT-06)', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('launches Bridge Candidate Inspection in Focus Mode from IncrementalMatchingView, passes queue_source=bridge, and returns to bridge queue', async () => {
    const user = userEvent.setup();
    const ticketParams: Array<{ queue_source: string | null; bridge_id: string | null; record_id: string | null }> = [];
    const labelBodies: Array<Record<string, unknown>> = [];

    useUIStore.getState().updateProjectMetadata({ hasClusters: true });
    useUIStore.getState().setActiveStage('outputs', 'incremental');

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_focus_1',
            record_id: 'rec_77',
            source_dataset: 'orders',
            candidate_cluster_ids: ['C_10', 'C_20'],
            match_weights: { C_10: 6.4, C_20: 5.1 },
          },
        ]),
      ),
      http.get('*/api/v1/outputs/clusters/:clusterId', ({ params }) =>
        HttpResponse.json({
          cluster_id: String(params['clusterId']),
          records:
            params['clusterId'] === 'C_10'
              ? [{ unique_id: 'cust_10', source_dataset: 'crm' }]
              : [{ unique_id: 'cust_20', source_dataset: 'crm' }],
        }),
      ),
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_prev',
            label_set_id: 'ls_human_1',
            label_set_kind: 'human',
            model_in_version: 'v1',
            status: 'completed',
            record_ids: ['orders:1:orders:2'],
            started_at: '2026-01-01T00:00:00Z',
          },
        ]),
      ),
      http.get('*/api/v1/review/tool-ticket', ({ request }) => {
        const sp = new URL(request.url).searchParams;
        ticketParams.push({ queue_source: sp.get('queue_source'), bridge_id: sp.get('bridge_id'), record_id: sp.get('record_id') });
        return HttpResponse.json({ ticket_id: 't_br', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_br', expires_in_s: 60 });
      }),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: 'lbl_br_1' });
      }),
    );

    const incRender = renderWithProviders(<IncrementalMatchingView />);
    const inspectBtn = await screen.findByTestId('inspect-bridge-focus-btn');
    await user.click(inspectBtn);

    await waitFor(() => {
      expect(useUIStore.getState().activeStage).toBe('review');
    });
    expect(useUIStore.getState().activeSubStep.review).toBe('queue');
    expect(useUIStore.getState().isFocusMode).toBe(true);
    expect(useReviewStore.getState().queueSource).toBe('bridge');
    expect(useReviewStore.getState().candidatePairs).toEqual([
      { uid_l: 'rec_77', src_l: 'orders', uid_r: 'cust_10', src_r: 'crm', matchWeight: 6.4 },
      { uid_l: 'rec_77', src_l: 'orders', uid_r: 'cust_20', src_r: 'crm', matchWeight: 5.1 },
    ]);
    incRender.unmount();

    const { container } = renderWithProviders(<ReviewView />);
    expect(await screen.findByTestId('bridge-inspection-banner')).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('bridge-inspection-badge').textContent).toBe('Bridge Candidate Inspection');
    await waitFor(() => {
      expect(ticketParams).toContainEqual({
        queue_source: 'bridge',
        bridge_id: 'br_focus_1',
        record_id: 'orders:rec_77:crm:cust_10',
      });
    });
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => {
      expect(labelBodies[0]).toMatchObject({
        label_set_id: 'ls_human_1',
        queue_source: 'bridge',
        uid_l: 'rec_77',
        src_l: 'orders',
        uid_r: 'cust_10',
        src_r: 'crm',
        clerical_match_score: 1.0,
      });
    });

    await user.click(screen.getByTestId('return-to-bridge-queue-btn'));
    expect(useUIStore.getState().activeStage).toBe('outputs');
    expect(useUIStore.getState().activeSubStep.outputs).toBe('incremental');
    expect(useUIStore.getState().isFocusMode).toBe(false);
  });
});

describe('ReviewFocusAndHoldout prefixed bridge record_id stripping in Focus Mode', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('strips redundant case-insensitive <src>: prefixes in handleInspectInFocusMode before formatting ticket record_id', async () => {
    const user = userEvent.setup();
    const ticketIds: Array<string | null> = [];

    useUIStore.getState().updateProjectMetadata({ hasClusters: true });
    useUIStore.getState().setActiveStage('outputs', 'incremental');

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_prefixed',
            record_id: 'Sales_B:11',
            source_dataset: 'Sales_B',
            candidate_cluster_ids: ['C_99'],
            match_weights: { C_99: 6.1 },
          },
        ]),
      ),
      http.get('*/api/v1/outputs/clusters/:clusterId', () =>
        HttpResponse.json({
          cluster_id: 'C_99',
          records: [
            { unique_id: 'sales_b:11', source_dataset: 'Sales_B' },
            { unique_id: 'sales_a:1', source_dataset: 'Sales_A' },
          ],
        }),
      ),
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([])),
      http.get('*/api/v1/review/tool-ticket', ({ request }) => {
        ticketIds.push(new URL(request.url).searchParams.get('record_id'));
        return HttpResponse.json({ ticket_id: 't_pfx', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_pfx', expires_in_s: 60 });
      }),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
    );

    const incRender = renderWithProviders(<IncrementalMatchingView />);
    await user.click(await screen.findByTestId('inspect-bridge-focus-btn'));
    await waitFor(() => {
      expect(useUIStore.getState().activeStage).toBe('review');
    });
    expect(useReviewStore.getState().candidatePairs).toEqual([
      { uid_l: '11', src_l: 'Sales_B', uid_r: '1', src_r: 'Sales_A', matchWeight: 6.1 },
    ]);
    incRender.unmount();

    renderWithProviders(<ReviewView />);
    await waitFor(() => {
      expect(ticketIds).toContain('Sales_B:11:Sales_A:1');
    });
  });
});

describe('ReviewFocusAndHoldout synthetic bridge cluster fallback guard', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('guards synthetic bridge cluster fallback from persisting cluster IDs or calling score-pair', async () => {
    const user = userEvent.setup();
    let scorePairCalls = 0;
    const labelBodies: Array<Record<string, unknown>> = [];

    useUIStore.getState().updateProjectMetadata({ hasClusters: true });
    useUIStore.getState().setActiveStage('outputs', 'incremental');
    useReviewStore.setState({ hideScores: false });

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_syn_1',
            record_id: 'rec_88',
            source_dataset: 'orders',
            candidate_cluster_ids: ['C_EMPTY'],
            match_weights: { C_EMPTY: 4.2 },
          },
        ]),
      ),
      http.get('*/api/v1/outputs/clusters/:clusterId', () => HttpResponse.json({ cluster_id: 'C_EMPTY', records: [] })),
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([])),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 't_syn', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_syn', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/charts/score-pair', () => {
        scorePairCalls += 1;
        return HttpResponse.json({ spec: null });
      }),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: 'lbl_syn' });
      }),
    );

    const incRender = renderWithProviders(<IncrementalMatchingView />);
    await user.click(await screen.findByTestId('inspect-bridge-focus-btn'));
    await waitFor(() => {
      expect(useUIStore.getState().activeStage).toBe('review');
    });
    expect(useReviewStore.getState().candidatePairs[0]?.isClusterSynthetic).toBe(true);
    incRender.unmount();

    renderWithProviders(<ReviewView />);
    expect((await screen.findByTestId('decision-match-btn')).hasAttribute('disabled')).toBe(true);
    expect(screen.getByTestId('decision-non-match-btn').hasAttribute('disabled')).toBe(true);
    expect(screen.getByTestId('decision-unsure-btn').hasAttribute('disabled')).toBe(true);

    await user.keyboard('mnu');
    expect(labelBodies).toEqual([]);
    expect(scorePairCalls).toBe(0);
  });
});

describe('ReviewFocusAndHoldout 70/30 Focus Mode split, shortcut strip, clerical note & blind holdout quarantine', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('renders non-scrolling 70/30 Focus Mode split without Tabs.List, persists clerical note, shows 32px shortcut strip, and uses hover:bg-muted', async () => {
    const user = userEvent.setup();
    const nonce = '0123456789abcdef0123456789abcdef';
    const labelBodies: Array<Record<string, unknown>> = [];
    let scorePairCalls = 0;

    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_fm_split',
            round_number: 1,
            label_set_id: 'set_1',
            status: 'in_progress',
            current_index: 0,
            record_ids: ['default:1:default:2', 'default:3:default:4'],
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 't_fm', nonce, url: '/api/v1/review/tool/t_fm', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/charts/score-pair', () => {
        scorePairCalls += 1;
        return HttpResponse.json({ spec: null });
      }),
      http.put('*/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ status: 'ok' })),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: `lbl_fm_${String(labelBodies.length)}` });
      }),
    );

    const { container } = renderWithProviders(<ReviewView />);
    expect(await screen.findByRole('heading', { level: 1, name: 'Clerical Review Queue' })).toBeInstanceOf(HTMLElement);
    const iframe = await screen.findByTitle('Splink Review Framing');
    const childWin = { postMessage: vi.fn() } as unknown as Window;
    Object.defineProperty(iframe, 'contentWindow', { value: childWin, configurable: true });
    act(() => {
      window.dispatchEvent(
        new MessageEvent('message', {
          source: childWin,
          origin: 'null',
          data: { type: 'FUSE.columns', nonce, all_columns: ['first_name', 'surname'], visible_columns: ['first_name', 'surname'] },
        }),
      );
    });

    await user.click(await screen.findByTestId('review-columns-dropdown'));
    const colMenuItem = await screen.findByRole('menuitemcheckbox', { name: 'first_name' });
    expect(colMenuItem.className).toContain('hover:bg-muted');
    expect(colMenuItem.className).not.toContain('hover:bg-gray-100');
    expect(colMenuItem.className).not.toContain('dark:hover:bg-dark-6');

    await user.click(screen.getByTestId('toggle-focus-mode-btn'));
    expect(screen.queryByRole('tablist')).toBeNull();

    const splitGrid = screen.getByTestId('focus-mode-split');
    expect(splitGrid.className).toContain('grid-cols-[1fr_minmax(320px,30%)]');
    expect(splitGrid.className).toContain('min-h-0');

    const shortcutStrip = screen.getByTestId('focus-shortcut-strip');
    expect(shortcutStrip.className).toContain('h-8');
    expect(shortcutStrip.textContent).toContain('Match');
    expect(shortcutStrip.textContent).toContain('Non-match');
    expect(shortcutStrip.textContent).toContain('Unsure');
    expect(shortcutStrip.textContent).toContain('Retrain');
    expect(shortcutStrip.textContent).toContain('Exit focus');

    const progressGroup = screen.getByTestId('focus-progress-group');
    expect(progressGroup.textContent).toContain('Labeled 0 / 2');
    const progressBar = screen.getByRole('progressbar', { name: 'Review round labeling progress' });
    expect(progressBar.getAttribute('aria-valuenow')).toBe('0');
    expect(screen.getByTestId('focus-queue-source-badge').textContent).toBe('source: uncertain');

    expect(screen.queryByText('Bayesian Evidence Breakdown')).toBeNull();
    expect(scorePairCalls).toBe(0);

    await user.click(screen.getByTestId('toggle-blind-scores-btn'));
    expect(await screen.findByText('Bayesian Evidence Breakdown')).toBeInstanceOf(HTMLElement);
    expect(scorePairCalls).toBeGreaterThan(0);

    const noteInput = screen.getByTestId('review-note-input');
    await user.type(noteInput, 'Confirmed middle name');
    expect(labelBodies).toHaveLength(0);

    await user.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => {
      expect(labelBodies[0]).toMatchObject({
        uid_l: '1',
        uid_r: '2',
        clerical_match_score: 1.0,
        note: 'Confirmed middle name',
      });
    });
    expect(screen.getByTestId('focus-progress-group').textContent).toContain('Labeled 1 / 2');
    expect(screen.getByRole('progressbar', { name: 'Review round labeling progress' }).getAttribute('aria-valuenow')).toBe('50');

    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('ReviewFocusAndHoldout Focus Mode blind holdout quarantine & in-place bridge resolution', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('quarantines Waterfall and match weights inside Focus Mode when a 4-band holdout round is active', async () => {
    const user = userEvent.setup();
    let scorePairCalls = 0;

    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_fm_ho',
            round_number: 1,
            label_set_id: 'ls_ho',
            label_set_kind: 'holdout',
            is_holdout: true,
            status: 'in_progress',
            current_index: 0,
            record_ids: ['default:10:default:20'],
            metrics_delta: { kind: 'holdout_4band' },
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.89, labels_count: 0 })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 't_fm_ho', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_fm_ho', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/charts/score-pair', () => {
        scorePairCalls += 1;
        return HttpResponse.json({ detail: 'Locked' }, { status: 409 });
      }),
    );

    useReviewStore.setState({ hideScores: false });
    const { container } = renderWithProviders(<ReviewView />);
    await screen.findByTestId('holdout-dataset-badge');

    await user.click(screen.getByTestId('toggle-focus-mode-btn'));
    expect(screen.queryByRole('tablist')).toBeNull();
    expect((screen.getByTestId('toggle-blind-scores-btn') as HTMLButtonElement).disabled).toBe(true);
    expect(screen.queryByText('Bayesian Evidence Breakdown')).toBeNull();
    expect(scorePairCalls).toBe(0);

    fireEvent.keyDown(document.body, { key: 'b', bubbles: true });
    expect(useReviewStore.getState().hideScores).toBe(true);
    expect(screen.queryByText('Bayesian Evidence Breakdown')).toBeNull();
    expect(scorePairCalls).toBe(0);
    expect(await axe(container)).toHaveNoViolations();
  });

  it('resolves incremental bridges directly inside ReviewView Focus Mode without exiting to Stage 4', async () => {
    const user = userEvent.setup();
    const resolvedPayloads: Array<Record<string, unknown>> = [];

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_in_focus',
            record_id: 'rec_90',
            source_dataset: 'delta',
            candidate_cluster_ids: ['C_1', 'C_2'],
            match_weights: { C_1: 7.2, C_2: 5.8 },
          },
        ]),
      ),
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([])),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 't_br_fm', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_br_fm', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/outputs/bridges/br_in_focus/resolve', async ({ request }) => {
        resolvedPayloads.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ bridge_id: 'br_in_focus', status: 'resolved' });
      }),
    );

    useReviewStore.getState().startBridgeInspection({
      bridgeId: 'br_in_focus',
      pairs: [{ uid_l: 'rec_90', src_l: 'delta', uid_r: 'cust_1', src_r: 'crm', matchWeight: 7.2 }],
    });
    useUIStore.getState().setFocusMode(true);

    const { container } = renderWithProviders(<ReviewView />);
    const mergeBtn = await screen.findByTestId('bridge-resolve-merge-btn');
    await waitFor(() => expect((mergeBtn as HTMLButtonElement).disabled).toBe(false));
    await user.click(mergeBtn);

    await waitFor(() => expect(resolvedPayloads).toEqual([{ action: 'merge' }]));
    expect(await screen.findByTestId('bridge-resolved-badge')).toBeInstanceOf(HTMLElement);
    expect(useUIStore.getState().activeStage).toBe('review');
    expect(useUIStore.getState().isFocusMode).toBe(true);
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('ReviewView completed holdout summary wires Manski Unsure bounds & P/R 95% CIs end-to-end', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('forwards n_unsure, f1_manski_lower/upper, precision_ci_95, and recall_ci_95 from /dashboard/kpis to RoundSummaryCard', async () => {
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_ho_manski',
            round_number: 2,
            label_set_id: 'ls_ho_m',
            label_set_kind: 'holdout',
            status: 'completed',
            current_index: 4,
            labeled_count: 4,
            record_ids: ['s:::1:::s:::2', 's:::3:::s:::4', 's:::5:::s:::6', 's:::7:::s:::8'],
            model_in_version: 'v1',
            metrics_delta: { kind: 'holdout_4band', n_per_band: 1 },
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () =>
        HttpResponse.json({
          f1: 0.84,
          precision: 0.8,
          recall: 0.884,
          labels_count: 3,
          f1_ci95: null,
          ci_95: { lower: 0.72, upper: 0.94, half_width: 0.11 },
          n_unsure: 1,
          f1_manski_lower: 0.65,
          f1_manski_upper: 0.92,
          precision_ci_95: { lower: 0.71, upper: 0.89, half_width: 0.09 },
          recall_ci_95: { lower: 0.42, upper: 1.0, half_width: 0.29 },
        }),
      ),
    );

    const { container } = renderWithProviders(<ReviewView />);
    expect((await screen.findByTestId('holdout-manski-bounds')).textContent).toBe('Manski Unsure bounds: [0.650, 0.920]');
    expect((await screen.findByTestId('round-precision-ci95')).textContent).toBe('P 95% CI: [0.710, 0.890]');
    expect((await screen.findByTestId('round-recall-ci95')).textContent).toBe('R 95% CI: [0.420, 1.000]');
    expect(await axe(container)).toHaveNoViolations();
  });

  it('clears consumed single-use ticket URL and issues a fresh ticket when toggling Focus Mode (F-103)', async () => {
    const user = userEvent.setup();
    let ticketSeq = 0;
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          { id: 'r_f103', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, labeled_count: 0, record_ids: ['default:1:default:2'] },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.85, labels_count: 0 })),
      http.get('*/api/v1/review/tool-ticket', () => {
        ticketSeq += 1;
        return HttpResponse.json({
          ticket_id: `tkt_f103_${ticketSeq}`,
          nonce: '0123456789abcdef0123456789abcdef',
          url: `/api/v1/review/tool/tkt_f103_${ticketSeq}`,
          expires_in_s: 60,
        });
      }),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
    );

    renderWithProviders(<ReviewView />);
    const inlineIframe = (await screen.findByTitle('Splink Review Framing')) as HTMLIFrameElement;
    expect(inlineIframe.src).toContain('/api/v1/review/tool/tkt_f103_1');

    await user.click(screen.getByTestId('toggle-focus-mode-btn'));
    await waitFor(() => {
      const focusIframe = screen.queryByTitle('Splink Review Framing') as HTMLIFrameElement | null;
      expect(focusIframe).not.toBeNull();
      expect(focusIframe?.src).toContain('/api/v1/review/tool/tkt_f103_2');
    });
    expect(ticketSeq).toBe(2);
  });
});

