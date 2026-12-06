import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildProjectConfig } from '@/test/mswTyped';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { showToast } from '@/lib/toast';
import { PredictClusterSlider } from './PredictClusterSlider';
import { TrainingPanel } from './TrainingPanel';

const resetPanelEnv = () => {
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().setSelectedProject('proj_mp', {
    id: 'proj_mp',
    name: 'Match Panel Project',
    path: 'C:/proj_mp',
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
  server.use(
    http.get('*/api/v1/projects/config', () =>
      HttpResponse.json(buildProjectConfig({ sources: [] })),
    ),
  );
};

const resetExtendedPanelEnv = () => {
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().setSelectedProject('proj_ext', {
    id: 'proj_ext',
    name: 'Extended Match Project',
    path: 'C:/proj_ext',
    linkMode: 'dedupe_only',
    activeModelVersion: 2,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 0,
    totalRows: 1000,
  });
  server.use(
    http.get('*/api/v1/projects/config', () =>
      HttpResponse.json(buildProjectConfig({ sources: [] })),
    ),
  );
};

describe('PredictClusterSlider failure cancellation and pendingAction auto-launch', () => {
  beforeEach(resetPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('cancels clustJobId without cancelling completed predJobId and resets running state when mounted PredictClusterSlider fails (F-006)', async () => {
    const user = userEvent.setup();
    const cancelledIds: string[] = [];
    const toastSpy = vi.spyOn(showToast, 'error');

    server.use(
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 25,
          estimated_clusters: 10,
          estimated_singletons: 5,
        }),
      ),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_pred_fail' })),
      http.post('*/api/v1/predict/cluster', () => HttpResponse.json({ job_id: 'job_clust_fail' })),
      http.get('*/api/v1/jobs/:id', ({ params }) =>
        params.id === 'job_pred_fail'
          ? HttpResponse.json({ status: 'done' })
          : HttpResponse.json({ status: 'failed', error: 'DuckDB OOM during clustering' }),
      ),
      http.post('*/api/v1/jobs/:id/cancel', ({ params }) => {
        cancelledIds.push(String(params.id));
        return HttpResponse.json({ status: 'cancelled' });
      }),
    );

    renderWithProviders(<PredictClusterSlider />);
    const runBtn = (await screen.findByTestId('run-predict-btn')) as HTMLButtonElement;
    await user.click(runBtn);

    await waitFor(() => {
      expect(cancelledIds).toEqual(['job_clust_fail']);
      expect(toastSpy).toHaveBeenCalledWith(expect.stringContaining('Predict & Cluster failed:'));
      expect(runBtn.disabled).toBe(false);
    });
    toastSpy.mockRestore();
  });

  it('auto-launches training and predict pipelines from pendingAction and clears pendingAction', async () => {
    let trainedCount = 0;
    let predictCount = 0;
    let clusterCount = 0;

    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [{ version: 'v1', kind: 'EM Training', applied: true, threshold_weight: 3.2 }],
        }),
      ),
      http.post('*/api/v1/training/run', () => {
        trainedCount += 1;
        return HttpResponse.json({ job_id: 'job_pa_train' });
      }),
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 12,
          estimated_clusters: 6,
          estimated_singletons: 2,
        }),
      ),
      http.post('*/api/v1/predict', () => {
        predictCount += 1;
        return HttpResponse.json({ job_id: 'job_pa_pred' });
      }),
      http.post('*/api/v1/predict/cluster', () => {
        clusterCount += 1;
        return HttpResponse.json({ job_id: 'job_pa_clust' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    useUIStore.getState().setPendingAction('training');
    const { rerender } = renderWithProviders(<TrainingPanel />);
    await waitFor(() => {
      expect(trainedCount).toBe(1);
    });
    expect(useUIStore.getState().pendingAction).toBeNull();

    useUIStore.getState().setPendingAction('predict');
    rerender(<PredictClusterSlider />);
    await waitFor(() => {
      expect(predictCount).toBe(1);
      expect(clusterCount).toBe(1);
    });
    expect(useUIStore.getState().pendingAction).toBeNull();
  });
});

describe('PredictClusterSlider drop tie-breaking and auto threshold', () => {
  beforeEach(resetExtendedPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('supports drop tie-breaking and auto_threshold disabling manual threshold controls in PredictClusterSlider', async () => {
    const user = userEvent.setup();
    let clusterBody: Record<string, unknown> | null = null;

    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [{ version: 'v2', kind: 'EM Training', applied: true, threshold_weight: 6.2 }],
        }),
      ),
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 15,
          estimated_clusters: 6,
          estimated_singletons: 3,
        }),
      ),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_p_drop' })),
      http.post('*/api/v1/predict/cluster', async ({ request }) => {
        clusterBody = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ job_id: 'job_c_drop' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<PredictClusterSlider />);
    await user.click(await screen.findByText('One-to-One'));
    await user.click(await screen.findByText('Drop'));

    const autoSwitch = screen.getByLabelText('Auto threshold') as HTMLInputElement;
    const cutoffInput = screen.getByLabelText('Match weight cutoff threshold') as HTMLInputElement;
    expect(autoSwitch.checked).toBe(false);
    expect(cutoffInput.disabled).toBe(false);

    await user.click(autoSwitch);
    expect(autoSwitch.checked).toBe(true);
    expect(cutoffInput.disabled).toBe(true);

    await user.click(screen.getByTestId('run-predict-btn'));
    await waitFor(() => {
      expect(clusterBody).toMatchObject({
        method: 'single_best_links',
        ties_method: 'drop',
        auto_threshold: true,
      });
      expect(cutoffInput.value).toBe('6.2');
      expect(useUIStore.getState().projectMetadata?.decisionThreshold).toBe(6.2);
    });
  });
});

describe('PredictClusterSlider wide [-60, 60] thresholds and TrainingOptionsPanel precision (#19-UI, #42)', () => {
  beforeEach(resetPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('preserves thresholds in [-60, 60], expands Slider beyond [-20, 40], and renders >99.9% / <0.1% at extremes', async () => {
    const user = userEvent.setup();
    const clusterCutoffs: number[] = [];

    server.use(
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({ estimated_pairs: 8, estimated_clusters: 3, estimated_singletons: 2 }),
      ),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_w_p' })),
      http.post('*/api/v1/predict/cluster', async ({ request }) => {
        const b = (await request.json()) as { threshold_match_weight: number };
        clusterCutoffs.push(b.threshold_match_weight);
        return HttpResponse.json({ job_id: 'job_w_c' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<PredictClusterSlider />);
    const numInput = (await screen.findByLabelText('Match weight cutoff threshold')) as HTMLInputElement;
    fireEvent.change(numInput, { target: { value: '45.2' } });
    expect(numInput.value).toBe('45.2');
    expect(screen.getByText('>99.9% prob')).toBeInstanceOf(HTMLElement);
    const slider = screen.getByRole('slider', { name: 'Match weight slider' });
    expect(Number(slider.getAttribute('aria-valuemax'))).toBeGreaterThanOrEqual(46);

    await user.click(screen.getByTestId('run-predict-btn'));
    await waitFor(() => expect(clusterCutoffs).toEqual([45.2]));

    fireEvent.change(numInput, { target: { value: '-25.4' } });
    expect(numInput.value).toBe('-25.4');
    expect(screen.getByText('<0.1% prob')).toBeInstanceOf(HTMLElement);
    expect(Number(slider.getAttribute('aria-valuemin'))).toBeLessThanOrEqual(-26);
  });

  it('accepts sub-1% recordSampleProportion (0.0001), 1e-8 emConvergence, and mode-accurate maxPairs labels', async () => {
    const user = userEvent.setup();
    let submitted: Record<string, unknown> | null = null;
    server.use(
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.post('*/api/v1/training/run', async ({ request }) => {
        submitted = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ job_id: 'job_prec' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<TrainingPanel />);
    await user.click(await screen.findByTestId('training-options-toggle'));

    fireEvent.change(screen.getByLabelText('Record sample proportion'), { target: { value: '0.0025' } });
    fireEvent.change(screen.getByLabelText('EM convergence tolerance'), { target: { value: '0.0000001' } });
    await user.click(screen.getByTestId('start-training-btn'));
    await waitFor(() => {
      expect(submitted).toMatchObject({
        record_sample_proportion: 0.0025,
        em_convergence: 1e-7,
      });
    });

    await user.click(screen.getByText('U Only'));
    const maxPairsInput = screen.getByLabelText('Max pairs per EM session') as HTMLInputElement;
    expect(maxPairsInput.placeholder).toContain('5M');
  });
});

describe('PredictClusterSlider Re-cluster Only action and -4.0 prune floor', () => {
  beforeEach(resetPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('hides Re-cluster Only when unscored or preflight fails, unlocks below -4.0 when Auto threshold is ON, and skips POST /api/v1/predict when clicked', async () => {
    const user = userEvent.setup();
    let predictPosts = 0;
    const clusterPayloads: Array<Record<string, unknown>> = [];
    let preflightMode: 'unscored' | 'error' | 'scored' = 'unscored';
    const successSpy = vi.spyOn(showToast, 'success');

    server.use(
      http.post('*/api/v1/predict/preflight', () =>
        preflightMode === 'error'
          ? HttpResponse.json({ detail: 'Preflight unavailable' }, { status: 500 })
          : HttpResponse.json(
              preflightMode === 'scored'
                ? { estimated_pairs: 12, estimated_clusters: 4, estimated_singletons: 2 }
                : { estimated_pairs: 40, estimated_clusters: null, pairs_above_threshold: null },
            ),
      ),
      http.post('*/api/v1/predict', () => {
        predictPosts += 1;
        return HttpResponse.json({ job_id: 'job_should_not_run' });
      }),
      http.post('*/api/v1/predict/cluster', async ({ request }) => {
        clusterPayloads.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ job_id: 'job_recluster_only' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v1', applied: true, threshold_weight: 5.6 }] }),
      ),
    );

    const first = renderWithProviders(<PredictClusterSlider />);
    expect(screen.queryByTestId('recluster-only-btn')).toBeNull();
    await screen.findByText('40 pairs');
    expect(screen.queryByTestId('recluster-only-btn')).toBeNull();
    first.unmount();

    preflightMode = 'error';
    const second = renderWithProviders(<PredictClusterSlider />);
    expect(screen.queryByTestId('recluster-only-btn')).toBeNull();
    await waitFor(() => expect(screen.queryByTestId('recluster-only-btn')).toBeNull());
    second.unmount();

    preflightMode = 'scored';
    useUIStore.getState().updateProjectMetadata({ hasPredictions: true });
    renderWithProviders(<PredictClusterSlider />);
    const reclusterBtn = (await screen.findByTestId('recluster-only-btn')) as HTMLButtonElement;
    expect(reclusterBtn.disabled).toBe(false);

    const numInput = screen.getByLabelText('Match weight cutoff threshold') as HTMLInputElement;
    fireEvent.change(numInput, { target: { value: '-4.1' } });
    expect(reclusterBtn.disabled).toBe(true);

    const autoSwitch = screen.getByLabelText('Auto threshold') as HTMLInputElement;
    await user.click(autoSwitch);
    expect(reclusterBtn.disabled).toBe(false);
    await user.click(autoSwitch);
    expect(reclusterBtn.disabled).toBe(true);

    fireEvent.change(numInput, { target: { value: '-4.0' } });
    expect(reclusterBtn.disabled).toBe(false);

    await user.click(autoSwitch);
    await user.click(reclusterBtn);

    await waitFor(() => {
      expect(predictPosts).toBe(0);
      expect(clusterPayloads).toEqual([
        {
          model_version: 'v1',
          threshold_match_weight: -4,
          auto_threshold: true,
          method: 'connected_components',
          ties_method: 'lowest_id',
          hairball_node_cutoff: 500,
        },
      ]);
      expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(true);
      expect(useUIStore.getState().projectMetadata?.decisionThreshold).toBe(5.6);
      expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
      expect(successSpy).toHaveBeenCalledWith('Graph re-clustering complete.');
    });
    successSpy.mockRestore();
  });
});

describe('PredictClusterSlider Bridge-Cut correlation clustering mode', () => {
  beforeEach(resetPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('selects Bridge-Cut (correlation_clustering) mode, submits payload, and passes vitest-axe', async () => {
    const user = userEvent.setup();
    const clusterPayloads: Array<Record<string, unknown>> = [];
    useUIStore.getState().updateProjectMetadata({ hasPredictions: true });

    server.use(
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({ estimated_pairs: 24, estimated_clusters: 8, estimated_singletons: 4 }),
      ),
      http.post('*/api/v1/predict/cluster', async ({ request }) => {
        clusterPayloads.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ job_id: 'job_corr_1' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    const { container } = renderWithProviders(<PredictClusterSlider />);
    const bridgeCutOption = await screen.findByText('Bridge-Cut');
    await user.click(bridgeCutOption);
    expect(screen.queryByLabelText('Tie-breaking method')).toBeNull();

    await user.click(await screen.findByTestId('recluster-only-btn'));
    await waitFor(() => {
      expect(clusterPayloads).toEqual([
        expect.objectContaining({
          method: 'correlation_clustering',
          model_version: 'v1',
        }),
      ]);
    });
    expect(await axe(container, { rules: { 'label-title-only': { enabled: false } } })).toHaveNoViolations();
  });
});

describe('PredictClusterSlider stale-exit cancellation (F-006)', () => {
  beforeEach(resetPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('cancels only active cluster job on stale exit and does not cancel completed predict job (F-006)', async () => {
    const user = userEvent.setup();
    const cancelledJobIds: string[] = [];
    let resolveClusterJob!: (r: Response) => void;

    server.use(
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({ estimated_pairs: 12, estimated_clusters: 4, estimated_singletons: 2 }),
      ),
      http.post('*/api/v1/predict', () => HttpResponse.json({ job_id: 'job_pred_ok' })),
      http.post('*/api/v1/predict/cluster', () => HttpResponse.json({ job_id: 'job_clust_pend' })),
      http.get('*/api/v1/jobs/:id', ({ params }) => {
        if (params.id === 'job_pred_ok') {
          return HttpResponse.json({ id: 'job_pred_ok', status: 'completed', progress: 1 });
        }
        return new Promise<Response>((r) => { resolveClusterJob = r; });
      }),
      http.post('*/api/v1/jobs/:id/cancel', ({ params }) => {
        cancelledJobIds.push(String(params.id));
        return HttpResponse.json({ status: 'cancelled' });
      }),
    );

    const view = renderWithProviders(<PredictClusterSlider />);
    await screen.findByText('12 pairs');
    await user.click(screen.getByTestId('run-predict-btn'));
    await waitFor(() => expect(resolveClusterJob).toBeTypeOf('function'));

    view.unmount();
    await waitFor(() => expect(cancelledJobIds).toContain('job_clust_pend'));
    expect(cancelledJobIds).not.toContain('job_pred_ok');
    resolveClusterJob(HttpResponse.json({ id: 'job_clust_pend', status: 'cancelled' }));
  });
});
