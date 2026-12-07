import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildProjectConfig } from '@/test/mswTyped';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { showToast } from '@/lib/toast';
import { MatchingView } from '../MatchingView';
import { PredictClusterSlider } from './PredictClusterSlider';
import { TrainingPanel } from './TrainingPanel';

const resetMatchingStore = () => {
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().setSelectedProject('proj_m', {
    id: 'proj_m',
    name: 'Match Project',
    path: 'C:/proj_m',
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: false,
    hasClusters: false,
    labelCount: 0,
    totalRows: 1000,
  });
};

describe('PredictClusterSlider error handling and unmount safety', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('suppresses ghost error toast when PredictClusterSlider unmounts before predict failure (STG-01)', async () => {
    const user = userEvent.setup();
    let rejectPromise: ((reason?: unknown) => void) | null = null;

    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 10,
          estimated_clusters: 5,
          estimated_singletons: 2,
        }),
      ),
      http.post(
        '*/api/v1/predict',
        () =>
          new Promise((_, reject) => {
            rejectPromise = reject;
          }),
      ),
    );

    useUIStore.getState().setActiveSubStep('matching', 'predict');
    const toastErrorSpy = vi.spyOn(showToast, 'error');

    const { unmount } = renderWithProviders(<MatchingView />);
    expect(await screen.findByText('10 pairs')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByTestId('run-predict-btn'));
    await waitFor(() => {
      expect(rejectPromise).toBeTypeOf('function');
    });
    unmount();

    if (rejectPromise) {
      (rejectPromise as (reason?: unknown) => void)(new Error('Network disconnected'));
    }
    await waitFor(() => {
      expect(toastErrorSpy).not.toHaveBeenCalledWith(
        expect.stringContaining('Predict & Cluster failed'),
      );
    });
    toastErrorSpy.mockRestore();
  });
});

describe('PredictClusterSlider threshold sync and cache invalidation', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('passes model_version to preflight, syncs auto-tuned threshold_weight, and invalidates caches on cluster', async () => {
    const user = userEvent.setup();
    const preflightBodies: Array<Record<string, unknown>> = [];
    const onRunPredict = vi.fn();
    useUIStore.getState().setActiveSubStep('matching', 'predict');

    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.post('*/api/v1/predict/preflight', async ({ request }) => {
        preflightBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({
          estimated_pairs: 50,
          estimated_clusters: 20,
          estimated_singletons: 100,
        });
      }),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_p_auto' })),
      http.post('*/api/v1/predict/cluster', () => HttpResponse.json({ job_id: 'job_c_auto' })),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [{ version: 'v2', kind: 'EM Training', applied: true, threshold_weight: 5.7 }],
        }),
      ),
    );

    const { queryClient } = renderWithProviders(
      <PredictClusterSlider onRunPredict={onRunPredict} />,
    );
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');

    await waitFor(() => {
      expect(preflightBodies.some((b) => b.model_version === 'v1')).toBe(true);
    });

    await act(async () => {
      useUIStore
        .getState()
        .updateProjectMetadata({ activeModelVersion: 2, decisionThreshold: 5.7 });
    });
    await waitFor(() => {
      expect(preflightBodies.some((b) => b.model_version === 'v2')).toBe(true);
    });

    await user.click(screen.getByTestId('run-predict-btn'));
    await waitFor(() => {
      expect(onRunPredict).toHaveBeenCalledWith(5.7);
      expect(useUIStore.getState().projectMetadata?.decisionThreshold).toBe(5.7);
      const numInput = screen.getByLabelText('Match weight cutoff threshold') as HTMLInputElement;
      expect(numInput.value).toBe('5.7');
      for (const k of ['training', 'charts', 'dashboard', 'outputs', 'predict']) {
        expect(invSpy).toHaveBeenCalledWith({ queryKey: [k] });
      }
    });
  });
});

describe('PredictClusterSlider cutoff persistence and auto_threshold resets', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('preserves displayed slider cutoff with auto_threshold=false across runs and resets manual edits when a new model is trained', async () => {
    const user = userEvent.setup();
    const clusterCalls: Array<{ auto_threshold: boolean; threshold_match_weight: number }> = [];
    useUIStore.getState().setActiveSubStep('matching', 'predict');

    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 10,
          estimated_clusters: 5,
          estimated_singletons: 2,
        }),
      ),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_p1' })),
      http.post('*/api/v1/predict/cluster', async ({ request }) => {
        clusterCalls.push(
          (await request.json()) as { auto_threshold: boolean; threshold_match_weight: number },
        );
        return HttpResponse.json({ job_id: 'job_c1' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [{ version: 'v1', kind: 'EM Training', applied: true, threshold_weight: 4.8 }],
        }),
      ),
      http.post('*/api/v1/training/run', () => HttpResponse.json({ job_id: 'job_tr1' })),
    );

    renderWithProviders(<MatchingView />);
    const initialCut = Number(
      (
        (await screen.findByLabelText(
          'Match weight cutoff threshold',
        )) as HTMLInputElement
      ).value,
    );
    await user.click(await screen.findByTestId('run-predict-btn'));
    await waitFor(() => {
      expect(clusterCalls).toEqual([
        expect.objectContaining({ auto_threshold: false, threshold_match_weight: initialCut }),
      ]);
    });
    expect(
      Number(
        (screen.getByLabelText('Match weight cutoff threshold') as HTMLInputElement).value,
      ),
    ).toBe(initialCut);
    expect(await screen.findByTestId('view-clusters-btn')).toBeInstanceOf(HTMLElement);

    fireEvent.change(screen.getByLabelText('Match weight cutoff threshold'), {
      target: { value: '6.5' },
    });
    await user.click(screen.getByRole('tab', { name: /Training/i }));
    await user.click(screen.getByRole('tab', { name: /Predict & Cluster/i }));
    await user.click(await screen.findByTestId('run-predict-btn'));
    await waitFor(() => {
      expect(clusterCalls[1]).toMatchObject({
        auto_threshold: false,
        threshold_match_weight: 6.5,
      });
    });

    await user.click(screen.getByRole('tab', { name: /Training/i }));
    await user.click(await screen.findByTestId('start-training-btn'));
    await waitFor(() => {
      expect(useUIStore.getState().projectMetadata?.decisionThreshold).toBe(4.8);
    });

    await user.click(screen.getByRole('tab', { name: /Predict & Cluster/i }));
    await waitFor(() => {
      expect(
        (screen.getByLabelText('Match weight cutoff threshold') as HTMLInputElement).value,
      ).toBe('4.8');
    });
    await user.click(await screen.findByTestId('run-predict-btn'));
    await waitFor(() => {
      expect(clusterCalls[2]).toMatchObject({
        auto_threshold: false,
        threshold_match_weight: 4.8,
      });
    });
  });
});

describe('PredictClusterSlider and TrainingPanel project switch isolation', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('resets local state and ignores stale async continuations on project switch in PredictClusterSlider and TrainingPanel', async () => {
    const user = userEvent.setup();
    let resolveTrain!: (v: Response) => void;
    let resolvePredA!: (v: Response) => void;
    const cancelledIds: string[] = [];
    let predCalls = 0;

    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v1', kind: 'EM Training', applied: true }] }),
      ),
      http.post(
        '*/api/v1/training/run',
        () =>
          new Promise<Response>((r) => {
            resolveTrain = r;
          }),
      ),
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 1,
          estimated_clusters: 1,
          estimated_singletons: 0,
        }),
      ),
      http.post('*/api/v1/predict', () => {
        predCalls += 1;
        if (predCalls === 1) {
          return new Promise<Response>((r) => {
            resolvePredA = r;
          });
        }
        return HttpResponse.json({ job_id: 'job_b' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'running' })),
      http.post('*/api/v1/jobs/:id/cancel', ({ params }) => {
        cancelledIds.push(String(params.id));
        return HttpResponse.json({ status: 'cancelled' });
      }),
    );

    const onRun = vi.fn();
    renderWithProviders(
      <>
        <TrainingPanel />
        <PredictClusterSlider onRunPredict={onRun} />
      </>,
    );
    await screen.findByText('v1');
    expect(screen.queryByLabelText('Random Sampling Seed')).toBeNull();

    act(() => {
      useUIStore.getState().updateProjectMetadata({ seed: 99 });
    });
    expect(screen.getByText('UK RAP · Seed #99')).toBeInstanceOf(HTMLElement);
    fireEvent.change(screen.getByLabelText('Match weight cutoff threshold'), {
      target: { value: '7.5' },
    });
    await user.click(screen.getByTestId('start-training-btn'));
    await user.click(screen.getByTestId('run-predict-btn'));

    await waitFor(() => {
      expect(resolveTrain).toBeTypeOf('function');
      expect(resolvePredA).toBeTypeOf('function');
    });

    act(() => {
      useUIStore.getState().setSelectedProject('proj_next', {
        id: 'proj_next',
        name: 'Next',
        path: 'C:/next',
        linkMode: 'dedupe_only',
        seed: 42,
        activeModelVersion: 1,
        isModelApplied: false,
        hasSources: true,
        isProfiled: true,
        isNormalized: true,
        hasModel: false,
        hasPredictions: false,
        hasClusters: false,
        labelCount: 0,
        decisionThreshold: 1.5,
      });
    });

    expect(screen.getByText('UK RAP · Seed #42')).toBeInstanceOf(HTMLElement);
    expect(
      (screen.getByLabelText('Match weight cutoff threshold') as HTMLInputElement).value,
    ).toBe('1.5');

    await user.click(screen.getByTestId('run-predict-btn'));
    await waitFor(() => {
      expect(predCalls).toBe(2);
    });

    await act(async () => {
      resolveTrain(HttpResponse.json({ detail: 'Train failed' }, { status: 500 }));
      resolvePredA(HttpResponse.json({ detail: 'Pred failed' }, { status: 500 }));
    });
    expect(onRun).not.toHaveBeenCalled();
    expect(cancelledIds).toEqual([]);
  });
});

describe('PredictClusterSlider background cluster dispatch during tab switch', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('continues dispatching POST /api/v1/predict/cluster when switching sub-tabs during score_full', async () => {
    const user = userEvent.setup();
    let resolveScorePoll!: (res: Response) => void;
    let clusterDispatched = false;
    useUIStore.getState().setActiveSubStep('matching', 'predict');

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name'] }] }),
        ),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 's1' }])),
      http.get('*/api/v1/tables/:t/schema', () =>
        HttpResponse.json({ columns: [{ name: 'first_name' }] }),
      ),
      http.get('*/api/v1/blocking/rules', () => HttpResponse.json([])),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 10,
          estimated_clusters: 4,
          estimated_singletons: 2,
        }),
      ),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_sf_tab' })),
      http.post('*/api/v1/predict/cluster', () => {
        clusterDispatched = true;
        return HttpResponse.json({ job_id: 'job_cl_tab' });
      }),
      http.get('*/api/v1/jobs/:id', ({ params }) =>
        params.id === 'job_sf_tab'
          ? new Promise<Response>((resolve) => {
              resolveScorePoll = resolve;
            })
          : HttpResponse.json({ status: 'done' }),
      ),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v1', applied: true }] }),
      ),
    );

    renderWithProviders(<MatchingView />);
    expect(await screen.findByText('10 pairs')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByTestId('run-predict-btn'));
    await waitFor(() => {
      expect(resolveScorePoll).toBeTypeOf('function');
    });

    await user.click(screen.getByRole('tab', { name: /Blocking Rules/i }));
    resolveScorePoll(HttpResponse.json({ status: 'done' }));

    await waitFor(() => {
      expect(clusterDispatched).toBe(true);
      expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(true);
    });
  });
});

describe('PredictClusterSlider touchedRef threshold mid-predict updates', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('uses touchedRef.current in PredictClusterSlider.handleRun when threshold is edited mid-predict', async () => {
    const user = userEvent.setup();
    let resolvePredict!: (res: Response) => void;
    let clusterBody: Record<string, unknown> | null = null;
    const onRunPredict = vi.fn();

    server.use(
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 10,
          estimated_clusters: 4,
          estimated_singletons: 2,
        }),
      ),
      http.post(
        '*/api/v1/predict',
        () =>
          new Promise<Response>((r) => {
            resolvePredict = r;
          }),
      ),
      http.post('*/api/v1/predict/cluster', async ({ request }) => {
        clusterBody = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ job_id: 'job_c_touched' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [{ version: 'v1', applied: true, threshold_weight: 4.8 }],
        }),
      ),
    );

    renderWithProviders(<PredictClusterSlider onRunPredict={onRunPredict} />);
    expect(await screen.findByText('10 pairs')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByTestId('run-predict-btn'));
    await waitFor(() => {
      expect(resolvePredict).toBeTypeOf('function');
    });

    const numInput = screen.getByLabelText('Match weight cutoff threshold') as HTMLInputElement;
    fireEvent.change(numInput, { target: { value: '7.3' } });

    await act(async () => {
      resolvePredict(HttpResponse.json({ job_id: 'job_p_touched' }));
    });

    await waitFor(() => {
      expect(clusterBody).toMatchObject({
        threshold_match_weight: 7.3,
        auto_threshold: false,
      });
      expect(onRunPredict).toHaveBeenCalledWith(7.3);
    });
    expect(numInput.value).toBe('7.3');
    expect(useUIStore.getState().projectMetadata?.decisionThreshold).toBe(7.3);
  });
});

describe('PredictClusterSlider threshold sync on external metadata updates', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('syncs keepMounted PredictClusterSlider threshold and preflight when decisionThreshold updates externally', async () => {
    const user = userEvent.setup();
    const preflightThresholds: number[] = [];
    let predictThreshold: number | null = null;
    useUIStore.getState().setActiveSubStep('matching', 'training');

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name'] }] }),
        ),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 's1' }])),
      http.get('*/api/v1/tables/:t/schema', () =>
        HttpResponse.json({ columns: [{ name: 'first_name' }] }),
      ),
      http.get('*/api/v1/blocking/rules', () => HttpResponse.json([])),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v1', applied: true }] }),
      ),
      http.post('*/api/v1/predict/cluster', () =>
        HttpResponse.json({ job_id: 'job_sync_cl' }),
      ),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
      http.post('*/api/v1/predict/preflight', async ({ request }) => {
        preflightThresholds.push(
          ((await request.json()) as { threshold_match_weight: number }).threshold_match_weight,
        );
        return HttpResponse.json({
          estimated_pairs: 12,
          estimated_clusters: 4,
          estimated_singletons: 3,
        });
      }),
      http.post('*/api/v1/predict', async ({ request }) => {
        predictThreshold = (
          (await request.json()) as { threshold_match_weight: number }
        ).threshold_match_weight;
        return HttpResponse.json({ job_id: 'job_sync_th' });
      }),
    );

    renderWithProviders(<MatchingView />);
    act(() => {
      useUIStore.getState().updateProjectMetadata({ decisionThreshold: 5.9 });
    });

    await user.click(screen.getByRole('tab', { name: /Predict & Cluster/i }));
    await waitFor(() => {
      expect(preflightThresholds).toContain(5.9);
    });
    expect(
      (screen.getByLabelText('Match weight cutoff threshold') as HTMLInputElement).value,
    ).toBe('5.9');

    await user.click(screen.getByTestId('run-predict-btn'));
    await waitFor(() => {
      expect(predictThreshold).toBe(5.9);
    });
  });
});

describe('PredictClusterSlider link_only mode, auto-threshold fallback, and re-cluster failure', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('defaults to single_best_links for link_only, handles sparse preflight, auto-threshold models failure, and re-cluster failure', async () => {
    const user = userEvent.setup();
    useUIStore.getState().setSelectedProject('proj_lo', {
      id: 'proj_lo',
      name: 'Link Only',
      path: 'C:/lo',
      linkMode: 'link_only',
      activeModelVersion: null,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 0,
      totalRows: 100,
    });
    let clusterCalls = 0;
    server.use(
      http.post('*/api/v1/predict/preflight', () => HttpResponse.json({ is_feasible: true })),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_lo_p' })),
      http.post('*/api/v1/predict/cluster', () => {
        clusterCalls += 1;
        return clusterCalls === 1
          ? HttpResponse.json({ job_id: 'job_lo_c' })
          : HttpResponse.json({ detail: 'Cluster error' }, { status: 400 });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ detail: 'No models' }, { status: 400 })),
    );

    renderWithProviders(<PredictClusterSlider />);
    // Tie-breaking control visible in link_only -> single_best_links mode
    expect(screen.getByRole('radio', { name: 'Drop' })).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('radio', { name: 'Drop' }));

    // Enable auto-threshold and run predict+cluster (listModels rejects -> caught cleanly)
    await user.click(screen.getByLabelText('Auto threshold'));
    await user.click(screen.getByTestId('run-predict-btn'));
    await waitFor(() => expect(clusterCalls).toBe(1));

    // Re-cluster Only fails with 400 -> error toast & button re-enabled
    const reclBtn = screen.getByTestId('recluster-only-btn') as HTMLButtonElement;
    await user.click(reclBtn);
    await waitFor(() => {
      expect(clusterCalls).toBe(2);
      expect(reclBtn.disabled).toBe(false);
    });

    // Click View Clusters navigates to outputs/clusters
    await user.click(screen.getByTestId('view-clusters-btn'));
    expect(useUIStore.getState().activeStage).toBe('outputs');
  });
});
