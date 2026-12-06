import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { ReviewView } from '../ReviewView';
import { countCompletedPairs } from './useReviewRoundLoader';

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

function switchReviewABA() {
  const metaA = { id: 'proj_rev_ex', name: 'A', path: 'C:/a', linkMode: 'dedupe_only' as const, activeModelVersion: 2, isModelApplied: false, hasSources: true, isProfiled: true, isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: false, labelCount: 0 };
  const metaB = { ...metaA, id: 'proj_b', name: 'B', path: 'C:/b' };
  act(() => {
    useUIStore.getState().setSelectedProject('proj_b', metaB);
  });
  act(() => {
    useUIStore.getState().setSelectedProject('proj_rev_ex', metaA);
    useUIStore.getState().setActiveStage('review', 'queue');
  });
}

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

    switchReviewABA();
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
    switchReviewABA();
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
    switchReviewABA();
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
    switchReviewABA();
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

describe('ReviewView retrain project switch guards', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('bails out of useRetrainRound without mutating new project if selectedProject switches in flight', async () => {
    useUIStore.getState().updateProjectMetadata({ hasPredictions: true, hasClusters: true });
    let resolveRetrainJob!: (res: Response) => void;
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'round_sw', label_set_id: 'set_1', status: 'ready_to_retrain', current_index: 1, record_ids: ['default:1:default:2'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 1 })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 'tkt_sw', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_sw', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/review/rounds/:id/retrain', () => HttpResponse.json({ job_id: 'job_rt_sw' })),
      http.get('*/api/v1/jobs/job_rt_sw', () => new Promise<Response>((r) => {
        resolveRetrainJob = r;
      })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v9', applied: true, threshold_weight: 9.1 }] }),
      ),
    );

    renderWithProviders(<ReviewView />);
    fireEvent.click(await screen.findByTestId('retrain-round-btn'));
    await waitFor(() => expect(resolveRetrainJob).toBeTypeOf('function'));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_other_rt', {
        id: 'proj_other_rt',
        name: 'Other',
        path: 'C:/other',
        linkMode: 'dedupe_only',
        activeModelVersion: 1,
        isModelApplied: false,
        hasSources: true,
        isProfiled: true,
        isNormalized: true,
        hasModel: true,
        hasPredictions: true,
        hasClusters: true,
        labelCount: 1,
      });
    });
    await act(async () => {
      resolveRetrainJob(HttpResponse.json({ status: 'done' }));
    });
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready');
    expect(useUIStore.getState().projectMetadata).toMatchObject({ id: 'proj_other_rt', activeModelVersion: 1, isModelApplied: false });
  });

  it('bails out of useRetrainRound immediately after POST if selectedProject switches in flight without opening drawer or queuing progress', async () => {
    useJobStore.getState().resetJobStore();
    useJobProgressStore.getState().resetProgress();
    let resolveRetrainPost!: (res: Response) => void;
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'round_sw_post', label_set_id: 'set_1', status: 'ready_to_retrain', current_index: 1, record_ids: ['default:1:default:2'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 1 })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 'tkt_swp', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/tkt_swp', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/review/rounds/:id/retrain', () => new Promise<Response>((r) => {
        resolveRetrainPost = r;
      })),
    );

    renderWithProviders(<ReviewView />);
    fireEvent.click(await screen.findByTestId('retrain-round-btn'));
    await waitFor(() => expect(resolveRetrainPost).toBeTypeOf('function'));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_other_post', {
        id: 'proj_other_post',
        name: 'OtherPost',
        path: 'C:/other_post',
        linkMode: 'dedupe_only',
        activeModelVersion: 1,
        isModelApplied: false,
        hasSources: true,
        isProfiled: true,
        isNormalized: true,
        hasModel: true,
        hasPredictions: true,
        hasClusters: true,
        labelCount: 1,
      });
    });
    await act(async () => {
      resolveRetrainPost(HttpResponse.json({ job_id: 'job_rt_post_sw' }));
    });
    expect(useJobStore.getState().isDrawerOpen).toBe(false);
    expect(useJobStore.getState().selectedJobId).toBeNull();
    expect(useJobProgressStore.getState().activeJobId).toBeNull();
    expect(useJobProgressStore.getState().status).toBe('idle');
  });
});

describe('ReviewView countCompletedPairs and handleApplyModel stale cancellation (F-034, F-089)', () => {
  beforeEach(() => {
    resetReviewTestState();
  });

  it('computes countCompletedPairs cleanly across resumedIdx, decidedIdx, and priorLabeled without module globals (F-034)', () => {
    const pairs = [
      { uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default', match_weight: 1.0 },
      { uid_l: '3', uid_r: '4', src_l: 'default', src_r: 'default', match_weight: 0.5 },
      { uid_l: '5', uid_r: '6', src_l: 'default', src_r: 'default', match_weight: 0.2 },
    ];
    expect(countCompletedPairs(pairs, 1, null, new Set([0, 2]))).toBe(2);
    expect(countCompletedPairs(pairs, 2, null, null)).toBe(2);
    expect(countCompletedPairs(pairs, 0, 3, null)).toBe(3);

    useReviewStore.getState().setRoundResumeState('proj_rev::rnd_u', { resumedIdx: 2, decidedIdx: [0, 1] });
    expect(useReviewStore.getState().roundResumeByKey['proj_rev::rnd_u']?.resumedIdx).toBe(2);
    useReviewStore.getState().resetReviewStore();
    expect(useReviewStore.getState().roundResumeByKey).toEqual({});
  });

  it('cancels active cluster job on project switch during handleApplyModel without cancelling completed predict job (F-089)', async () => {
    const cancelledJobIds: string[] = [];
    let resolveCluster!: (r: Response) => void;
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          { id: 'r_apply_stale', round_number: 1, label_set_id: 'set_1', status: 'completed', current_index: 1, labeled_count: 1, record_ids: ['default:1:default:2'], model_in_version: 'v1', model_out_version: 'v2' },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 1 })),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 'tkt_ap_st', nonce: 'abc', url: '/api/v1/review/tool/tkt_ap_st', expires_in_s: 60 })),
      http.post('*/api/v1/training/models/v2/apply', () => HttpResponse.json({ version: 'v2', applied: true, threshold_weight: 4.2 })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 'v2', applied: true, threshold_weight: 4.2 }] })),
      http.post('*/api/v1/predict/preflight', () => HttpResponse.json({ estimated_pairs: 10, estimated_clusters: 4, estimated_singletons: 2 })),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_rev_pred_ok' })),
      http.post('*/api/v1/predict/cluster', () => HttpResponse.json({ job_id: 'job_rev_clust_pend' })),
      http.get('*/api/v1/jobs/:id', ({ params }) => {
        if (params.id === 'job_rev_pred_ok') return HttpResponse.json({ id: 'job_rev_pred_ok', status: 'completed', progress: 1 });
        return new Promise<Response>((r) => { resolveCluster = r; });
      }),
      http.post('*/api/v1/jobs/:id/cancel', ({ params }) => {
        cancelledJobIds.push(String(params.id));
        return HttpResponse.json({ status: 'cancelled' });
      }),
    );

    renderWithProviders(<ReviewView />);
    const applyBtn = await screen.findByTestId('apply-model-btn');
    fireEvent.click(applyBtn);
    await waitFor(() => expect(resolveCluster).toBeTypeOf('function'));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_switched_apply');
    });
    await waitFor(() => expect(cancelledJobIds).toContain('job_rev_clust_pend'));
    expect(cancelledJobIds).not.toContain('job_rev_pred_ok');
    resolveCluster(HttpResponse.json({ id: 'job_rev_clust_pend', status: 'cancelled' }));
  });
});
