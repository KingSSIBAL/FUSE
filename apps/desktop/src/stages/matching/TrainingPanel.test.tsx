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
import { registerStaleHandler } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { MatchingView } from '../MatchingView';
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

describe('TrainingPanel model rollback and downstream staleness sync', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('calls markDownstreamStale and syncs decisionThreshold and PredictClusterSlider upon model rollback in TrainingPanel', async () => {
    const user = userEvent.setup();
    let staleStage: string | null = null;
    let staleReason: string | null = null;
    let rollbackCalled = false;

    registerStaleHandler((stage, reason) => {
      staleStage = stage;
      staleReason = reason;
    });
    useUIStore.getState().setActiveSubStep('matching', 'predict');

    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 10,
          estimated_clusters: 4,
          estimated_singletons: 2,
        }),
      ),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            { version: 'v2', kind: 'EM Training', applied: true, label_count: 10, threshold_weight: 5.5 },
            { version: 'v1', kind: 'EM Training', applied: false, label_count: 5, threshold_weight: 3.6 },
          ],
        }),
      ),
      http.post('*/api/v1/training/models/v1/rollback', () => {
        rollbackCalled = true;
        return HttpResponse.json({ version: 'v1', applied: true, threshold_weight: 3.6 });
      }),
    );

    renderWithProviders(<MatchingView />);
    const cutoffInput = await screen.findByLabelText('Match weight cutoff threshold');
    fireEvent.change(cutoffInput, { target: { value: '8.4' } });

    await user.click(screen.getByRole('tab', { name: /Training/i }));
    await user.click(await screen.findByRole('button', { name: /Rollback/i }));

    await waitFor(() => {
      expect(rollbackCalled).toBe(true);
      expect(staleStage).toBe('train');
      expect(staleReason).toBe('Model rolled back to version v1');
      expect(useUIStore.getState().projectMetadata?.decisionThreshold).toBe(3.6);
    });

    await user.click(screen.getByRole('tab', { name: /Predict & Cluster/i }));
    expect(
      (screen.getByLabelText('Match weight cutoff threshold') as HTMLInputElement).value,
    ).toBe('3.6');
  });
});

describe('TrainingPanel stale stage preservation on model applied', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('does not overwrite stale matching stageStatus when onModelApplied runs on Training tab (MATCH-TRAINING-OVERWRITES-STALE-STAGE)', async () => {
    useUIStore.getState().setActiveSubStep('matching', 'training');
    useUIStore.getState().setStageStatus('matching', 'stale', 'Modified blocking rules');

    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            {
              version: 'v2',
              kind: 'EM Training',
              applied: true,
              label_count: 10,
              metrics: { f1: 0.95 },
            },
          ],
        }),
      ),
    );

    renderWithProviders(<MatchingView />);

    await waitFor(() => {
      expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(2);
      expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);
    });

    expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');
    expect(useUIStore.getState().stageStatuses.matching.reason).toBe('Modified blocking rules');
  });
});

describe('TrainingPanel project switch reload and cache invalidation', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('reloads TrainingPanel models on project switch and invalidates matching caches on train and rollback', async () => {
    const user = userEvent.setup();
    let modelsFetchCount = 0;
    useUIStore.getState().setActiveSubStep('matching', 'training');

    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/training/models', () => {
        modelsFetchCount += 1;
        return HttpResponse.json({
          rows: [
            { version: 'v2', kind: 'EM Training', applied: true, label_count: 5 },
            { version: 'v1', kind: 'EM Training', applied: false, label_count: 2 },
          ],
        });
      }),
      http.post('*/api/v1/training/run', () => HttpResponse.json({ job_id: 'job_em_cache' })),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
      http.post('*/api/v1/training/models/v1/rollback', () => HttpResponse.json({ status: 'ok' })),
    );

    const { queryClient } = renderWithProviders(<MatchingView />);
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');
    await waitFor(() => {
      expect(modelsFetchCount).toBe(1);
    });

    await act(async () => {
      useUIStore.getState().setSelectedProject('proj_other', {
        id: 'proj_other',
        name: 'Other Project',
        path: 'C:/other',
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
      });
      useUIStore.getState().setActiveStage('matching', 'training');
    });
    await waitFor(() => {
      expect(modelsFetchCount).toBe(2);
    });

    await user.click(screen.getByTestId('start-training-btn'));
    await waitFor(() => {
      for (const k of ['charts', 'dashboard', 'outputs', 'predict']) {
        expect(invSpy).toHaveBeenCalledWith({ queryKey: [k] });
      }
    });

    invSpy.mockClear();
    await user.click(await screen.findByRole('button', { name: /Rollback/i }));
    await waitFor(() => {
      for (const k of ['training', 'charts', 'dashboard', 'outputs', 'predict']) {
        expect(invSpy).toHaveBeenCalledWith({ queryKey: [k] });
      }
    });
  });
});

describe('TrainingPanel keepMounted across sub-tab switches', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('keeps TrainingPanel mounted across sub-tab switches so EM training post-steps still run', async () => {
    const user = userEvent.setup();
    let resolveTrainJob!: (res: Response) => void;
    let staleStage: string | null = null;
    let modelLoads = 0;

    registerStaleHandler((stage) => {
      staleStage = stage;
    });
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
      http.get('*/api/v1/training/models', () => {
        modelLoads += 1;
        return HttpResponse.json({
          rows:
            modelLoads === 1
              ? [{ version: 'v1', kind: 'EM Training', applied: true }]
              : [
                  { version: 'v2', kind: 'EM Training', applied: true },
                  { version: 'v1', kind: 'EM Training', applied: false },
                ],
        });
      }),
      http.post('*/api/v1/training/run', () =>
        HttpResponse.json({ job_id: 'job_em_keepmounted' }),
      ),
      http.get(
        '*/api/v1/jobs/job_em_keepmounted',
        () =>
          new Promise<Response>((resolve) => {
            resolveTrainJob = resolve;
          }),
      ),
    );

    const { queryClient } = renderWithProviders(<MatchingView />);
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');

    await user.click(await screen.findByTestId('start-training-btn'));
    await waitFor(() => {
      expect(resolveTrainJob).toBeTypeOf('function');
    });

    await user.click(screen.getByRole('tab', { name: /Blocking Rules/i }));
    resolveTrainJob(HttpResponse.json({ status: 'done' }));

    await waitFor(() => {
      expect(staleStage).toBe('train');
      expect(invSpy).toHaveBeenCalledWith({ queryKey: ['predict'] });
      expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(2);
    });
  });
});

describe('TrainingPanel double-submit prevention and error recovery', () => {
  beforeEach(resetPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('prevents TrainingPanel double-submit before job_id resolves and resets on training failure', async () => {
    const user = userEvent.setup();
    let runPosts = 0;
    let resolveRun!: (r: Response) => void;
    const toastSpy = vi.spyOn(showToast, 'error');

    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v1', kind: 'EM Training', applied: true }] }),
      ),
      http.post('*/api/v1/training/run', () => {
        runPosts += 1;
        return new Promise<Response>((r) => {
          resolveRun = r;
        });
      }),
    );

    renderWithProviders(<TrainingPanel />);
    const trainBtn = await screen.findByTestId('start-training-btn');

    await user.click(trainBtn);
    fireEvent.click(trainBtn);
    await waitFor(() => {
      expect(resolveRun).toBeTypeOf('function');
    });
    expect(runPosts).toBe(1);
    expect(screen.queryByTestId('start-training-btn')).toBeNull();
    const trainProgress = screen.getByRole('progressbar');
    expect(trainProgress.querySelector('[data-animated="true"]')).toBeNull();
    expect(trainProgress.hasAttribute('data-animated')).toBe(false);

    await act(async () => {
      resolveRun(HttpResponse.json({ detail: 'EM diverged' }, { status: 500 }));
    });
    await waitFor(() => {
      expect(toastSpy).toHaveBeenCalledWith(expect.stringContaining('Training failed:'));
      expect(screen.getByTestId('start-training-btn')).toBeInstanceOf(HTMLElement);
    });
    toastSpy.mockRestore();
  });

  it('shows error toast and avoids stale marking when TrainingPanel rollback fails', async () => {
    const user = userEvent.setup();
    const staleSpy = vi.fn();
    registerStaleHandler(staleSpy);
    const toastSpy = vi.spyOn(showToast, 'error');

    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            { version: 'v2', kind: 'EM Training', applied: true },
            { version: 'v1', kind: 'EM Training', applied: false },
          ],
        }),
      ),
      http.post('*/api/v1/training/models/v1/rollback', () =>
        HttpResponse.json({ detail: 'Missing model artifact' }, { status: 404 }),
      ),
    );

    renderWithProviders(<TrainingPanel />);
    const rollbackBtn = await screen.findByRole('button', { name: /Rollback/i });
    await user.click(rollbackBtn);

    await waitFor(() => {
      expect(toastSpy).toHaveBeenCalledWith(expect.stringContaining('Rollback failed:'));
    });
    expect(staleSpy).not.toHaveBeenCalled();
    toastSpy.mockRestore();
  });
});

describe('TrainingPanel model deletion and cache invalidation', () => {
  beforeEach(resetExtendedPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('deletes non-applied model versions, reloads models, invalidates matching caches, and handles delete errors', async () => {
    const user = userEvent.setup();
    const deletedVersions: string[] = [];
    let failDelete = false;
    let modelRows = [
      { version: 'v2', kind: 'EM Training', applied: true },
      { version: 'v1', kind: 'EM Training', applied: false },
    ];
    const toastErrorSpy = vi.spyOn(showToast, 'error');

    server.use(
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: modelRows })),
      http.delete('*/api/v1/training/models/:version', ({ params }) => {
        if (failDelete) {
          return HttpResponse.json({ detail: 'Model locked' }, { status: 409 });
        }
        const ver = String(params.version);
        deletedVersions.push(ver);
        modelRows = modelRows.filter((r) => r.version !== ver);
        return HttpResponse.json({ status: 'deleted', version: ver });
      }),
    );

    const { queryClient } = renderWithProviders(<TrainingPanel />);
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');
    const delButtons = await screen.findAllByRole('button', { name: /^Delete$/i });
    expect(delButtons).toHaveLength(1);

    failDelete = true;
    await user.click(delButtons[0]!);
    await waitFor(() => {
      expect(toastErrorSpy).toHaveBeenCalledWith(expect.stringContaining('Delete failed:'));
    });

    failDelete = false;
    await user.click(screen.getByRole('button', { name: /^Delete$/i }));
    await waitFor(() => {
      expect(deletedVersions).toEqual(['v1']);
      expect(screen.queryByText('v1')).toBeNull();
      for (const k of ['training', 'charts', 'dashboard', 'outputs', 'predict']) {
        expect(invSpy).toHaveBeenCalledWith({ queryKey: [k] });
      }
    });
    toastErrorSpy.mockRestore();
  });
});

describe('TrainingPanel Apply button, dynamic kind toast, and 2.4 cutoff preservation', () => {
  beforeEach(resetPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders Apply for newer unapplied v2 model, preserves 2.4 default cutoff on null threshold_weight, and uses dynamic training toast', async () => {
    const user = userEvent.setup();
    let appliedCalls = 0;
    let failApply = true;
    const successSpy = vi.spyOn(showToast, 'success');
    const errorSpy = vi.spyOn(showToast, 'error');

    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            { version: 'v2', kind: 'u', applied: false, threshold_weight: null },
            { version: 'v1', kind: 'em', applied: true, threshold_weight: null },
          ],
        }),
      ),
      http.post('*/api/v1/training/models/v2/apply', () => {
        appliedCalls += 1;
        if (failApply) return HttpResponse.json({ detail: 'Busy' }, { status: 409 });
        return HttpResponse.json({ version: 'v2', applied: true, threshold_weight: null });
      }),
      http.post('*/api/v1/training/run', () => HttpResponse.json({ job_id: 'job_u_only' })),
      http.get('*/api/v1/jobs/job_u_only', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<TrainingPanel />);
    const applyBtn = await screen.findByTestId('apply-stage2-model-v2-btn');
    expect(applyBtn.textContent).toContain('Apply');
    expect(screen.queryByRole('button', { name: /Rollback/i })).toBeNull();
    expect(useUIStore.getState().projectMetadata?.decisionThreshold).toBe(2.4);

    await user.click(applyBtn);
    await waitFor(() => expect(errorSpy).toHaveBeenCalledWith(expect.stringContaining('Apply failed:')));

    failApply = false;
    await user.click(screen.getByTestId('apply-stage2-model-v2-btn'));
    await waitFor(() => {
      expect(appliedCalls).toBe(2);
      expect(useUIStore.getState().projectMetadata).toMatchObject({
        activeModelVersion: 2,
        isModelApplied: true,
        decisionThreshold: 2.4,
      });
    });
    expect(await screen.findByRole('button', { name: /Rollback/i })).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByTestId('training-options-toggle'));
    await user.click(screen.getByText('U Only'));
    await user.click(screen.getByTestId('start-training-btn'));
    await waitFor(() => {
      expect(successSpy).toHaveBeenCalledWith('U-probability estimation complete.');
    });
  });
});
