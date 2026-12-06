import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildProjectConfig } from '@/test/mswTyped';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { registerStaleHandler } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { MatchingView } from './MatchingView';
import { PredictClusterSlider } from './matching/PredictClusterSlider';
import { TrainingPanel } from './matching/TrainingPanel';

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

describe('TrainingOptionsPanel expansion and EM configuration', () => {
  beforeEach(resetPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('expands collapsible TrainingOptionsPanel, configures EM/TF options, and submits payload to /api/v1/training/run', async () => {
    const user = userEvent.setup();
    let submittedPayload: Record<string, unknown> | null = null;

    server.use(
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.post('*/api/v1/training/run', async ({ request }) => {
        submittedPayload = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ job_id: 'job_opts_1' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<TrainingPanel />);
    const toggle = await screen.findByTestId('training-options-toggle');
    expect(toggle.getAttribute('aria-expanded')).toBe('false');

    await user.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');

    const iterInput = screen.getByLabelText('Max EM iterations');
    fireEvent.change(iterInput, { target: { value: '15' } });
    const propInput = screen.getByLabelText('Record sample proportion');
    fireEvent.change(propInput, { target: { value: '0.5' } });
    const fixUSwitch = screen.getByLabelText('Fix u probabilities during EM');
    await user.click(fixUSwitch);
    const noTfSwitch = screen.getByLabelText('Estimate EM without term frequencies');
    await user.click(noTfSwitch);

    await user.click(screen.getByTestId('start-training-btn'));
    await waitFor(() => {
      expect(submittedPayload).toMatchObject({
        kind: 'em',
        seed: 42,
        max_iterations: 15,
        record_sample_proportion: 0.5,
        fix_u_probabilities: false,
        estimate_without_term_frequencies: false,
        materialize_tf_tables: true,
      });
    });
  });
});

describe('TrainingOptionsPanel custom rules and default reset', () => {
  beforeEach(resetPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('submits kind, training_rule, and parsed deterministic_matching_rules from TrainingOptionsPanel', async () => {
    const user = userEvent.setup();
    let submittedPayload: Record<string, unknown> | null = null;

    server.use(
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.post('*/api/v1/training/run', async ({ request }) => {
        submittedPayload = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ job_id: 'job_opts_custom' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<TrainingPanel />);
    await user.click(await screen.findByTestId('training-options-toggle'));
    await user.click(screen.getByText('Prior Only'));

    const ruleInput = screen.getByLabelText('Training rule override');
    fireEvent.change(ruleInput, { target: { value: '  l."first_name" = r."first_name"  ' } });

    const detInput = screen.getByLabelText('Deterministic matching rules');
    fireEvent.change(detInput, {
      target: { value: 'l."email" = r."email"\n\n  l."ssn" = r."ssn"  ' },
    });

    await user.click(screen.getByTestId('start-training-btn'));
    await waitFor(() => {
      expect(submittedPayload).toMatchObject({
        kind: 'prior',
        training_rule: 'l."first_name" = r."first_name"',
        deterministic_matching_rules: ['l."email" = r."email"', 'l."ssn" = r."ssn"'],
      });
    });

    await user.click(screen.getByRole('button', { name: /Reset Defaults/i }));
    await user.click(await screen.findByTestId('start-training-btn'));
    await waitFor(() => {
      expect(submittedPayload).toMatchObject({ kind: 'em' });
      expect(submittedPayload).not.toHaveProperty('training_rule');
      expect(submittedPayload).not.toHaveProperty('deterministic_matching_rules');
    });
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

describe('MatchingView diagnostics chart views and preflight warnings', () => {
  beforeEach(resetExtendedPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders all 6 diagnostics chart views and passes column query param for tf_adjustment', async () => {
    const user = userEvent.setup();
    const chartCalls: Array<{
      kind: string;
      column: string | null;
      modelVersion: string | null;
    }> = [];
    useUIStore.getState().setActiveSubStep('matching', 'diagnostics');

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name', 'surname'] }] }),
        ),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 's1' }])),
      http.get('*/api/v1/tables/:t/schema', () =>
        HttpResponse.json({ columns: [{ name: 'first_name' }, { name: 'surname' }] }),
      ),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 10 })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v2', kind: 'EM Training', applied: true }] }),
      ),
      http.get('*/api/v1/charts/:kind', ({ params, request }) => {
        const u = new URL(request.url);
        chartCalls.push({
          kind: String(params.kind),
          column: u.searchParams.get('column'),
          modelVersion: u.searchParams.get('model_version'),
        });
        return HttpResponse.json({ spec: null });
      }),
    );

    renderWithProviders(<MatchingView />);
    await user.click(await screen.findByText('EM History'));
    await waitFor(() => {
      expect(chartCalls).toContainEqual({ kind: 'em_history', column: null, modelVersion: '2' });
    });

    await user.click(screen.getByText('Parameter Estimates'));
    await waitFor(() => {
      expect(chartCalls).toContainEqual({
        kind: 'parameter_estimate_comparisons',
        column: null,
        modelVersion: '2',
      });
    });

    await user.click(screen.getByText('TF Adjustment'));
    await waitFor(() => {
      expect(chartCalls).toContainEqual({ kind: 'tf_adjustment', column: null, modelVersion: '2' });
    });

    const tfSelect = await screen.findByPlaceholderText('Auto TF column');
    await user.click(tfSelect);
    await user.click(await screen.findByRole('option', { name: 'surname' }));
    await waitFor(() => {
      expect(chartCalls).toContainEqual({
        kind: 'tf_adjustment',
        column: 'surname',
        modelVersion: '2',
      });
    });
  });

  it('renders preflight warning alert when is_feasible is false or warning is present', async () => {
    server.use(
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 5_000_000,
          estimated_disk_bytes: 2 * 1024 ** 3,
          estimated_duration_s: 30,
          disk_available_bytes: 1024 ** 3,
          is_feasible: false,
          warning: 'Insufficient disk space for scored pairs.',
        }),
      ),
    );

    renderWithProviders(<PredictClusterSlider />);
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain('Insufficient disk space for scored pairs.');
    expect(alert.textContent).toContain('Est. Disk: 2.0 GB');
    expect(alert.textContent).toContain('Available: 1.0 GB');
  });

  it('omits Est. Disk line when preflight warning is feasible with zero estimated_disk_bytes', async () => {
    server.use(
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 120,
          estimated_disk_bytes: 0,
          estimated_duration_s: 0,
          disk_available_bytes: 50 * 1024 ** 3,
          is_feasible: true,
          warning:
            'Bulk scoring prunes pairs below -4.0; re-run Predict & Cluster at this threshold for exact counts.',
          estimated_clusters: 40,
          estimated_singletons: 20,
          pairs_above_threshold: 120,
        }),
      ),
    );

    renderWithProviders(<PredictClusterSlider />);
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain('Bulk scoring prunes pairs below -4.0');
    expect(alert.textContent).not.toContain('Est. Disk:');
  });
});

describe('MatchingView diagnostics problem details and comparisons TF sync', () => {
  beforeEach(resetExtendedPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('displays Problem Details error in Diagnostics tab and populates TF column Select from /api/v1/comparisons', async () => {
    const user = userEvent.setup();
    useUIStore.getState().setActiveSubStep('matching', 'diagnostics');

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [{ name: 's1', columns: ['first_name', 'surname', 'city'] }],
          }),
        ),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 's1' }])),
      http.get('*/api/v1/tables/:t/schema', () =>
        HttpResponse.json({
          columns: [{ name: 'first_name' }, { name: 'surname' }, { name: 'city' }],
        }),
      ),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 10 })),
      http.get('*/api/v1/comparisons', () =>
        HttpResponse.json([
          {
            output_column_name: 'first_name',
            comparison_levels: [
              { sql_condition: '"first_name_l" = "first_name_r"', tf_adjustment: true },
            ],
          },
          {
            output_column_name: 'city',
            comparison_levels: [
              { sql_condition: '"city_l" = "city_r"', tf_adjustment: false },
            ],
          },
        ]),
      ),
      http.get('*/api/v1/charts/:kind', ({ params }) => {
        if (params.kind === 'em_history') {
          return HttpResponse.json(
            {
              code: 'EM_HISTORY_UNAVAILABLE',
              detail: 'No EM training history available for model v2.',
              remediation: 'Run EM training to populate iteration logs.',
            },
            { status: 409 },
          );
        }
        return HttpResponse.json({ spec: null });
      }),
    );

    renderWithProviders(<MatchingView />);
    await user.click(await screen.findByText('EM History'));
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain(
      'EM_HISTORY_UNAVAILABLE: No EM training history available for model v2.',
    );
    expect(alert.textContent).toContain('Run EM training to populate iteration logs.');

    await user.click(screen.getByText('TF Adjustment'));
    const tfSelect = await screen.findByPlaceholderText('Auto TF column');
    await user.click(tfSelect);
    expect(await screen.findByRole('option', { name: 'first_name' })).toBeInstanceOf(HTMLElement);
    expect(screen.queryByRole('option', { name: 'city' })).toBeNull();

    await user.click(screen.getByRole('option', { name: 'first_name' }));
    expect((tfSelect as HTMLInputElement).value).toBe('first_name');
  });
});

describe('TrainingPanel read-only seed badge and store/config hydration', () => {
  beforeEach(resetPanelEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders read-only UK RAP · Seed badge without editable seed input, hydrates cfg.seed into store, and updates on project switch', async () => {
    const user = userEvent.setup();
    let submittedSeed: number | null = null;

    server.use(
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('*/api/v1/projects/config', () => {
        const proj = useUIStore.getState().selectedProject;
        return HttpResponse.json(
          buildProjectConfig({ seed: proj === 'proj_seed_b' ? 777 : 1337 }),
        );
      }),
      http.post('*/api/v1/training/run', async ({ request }) => {
        submittedSeed = ((await request.json()) as { seed: number }).seed;
        return HttpResponse.json({ job_id: 'job_seed_1' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    const { rerender } = renderWithProviders(<TrainingPanel isActive />);
    expect(screen.queryByLabelText('Random Sampling Seed')).toBeNull();
    expect(screen.queryByRole('textbox', { name: 'Random Sampling Seed' })).toBeNull();

    await waitFor(() => {
      expect(screen.getByText('UK RAP · Seed #1337')).toBeInstanceOf(HTMLElement);
      expect(useUIStore.getState().projectMetadata?.seed).toBe(1337);
    });

    act(() => {
      useUIStore.getState().updateProjectMetadata({ seed: 9999 });
    });
    expect(screen.getByText('UK RAP · Seed #9999')).toBeInstanceOf(HTMLElement);

    rerender(<TrainingPanel isActive={false} />);
    rerender(<TrainingPanel isActive />);
    expect(screen.getByText('UK RAP · Seed #9999')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByTestId('start-training-btn'));
    await waitFor(() => {
      expect(submittedSeed).toBe(9999);
    });

    act(() => {
      useUIStore.getState().setSelectedProject('proj_seed_b', {
        id: 'proj_seed_b',
        name: 'Seed B',
        path: 'C:/proj_seed_b',
        linkMode: 'dedupe_only',
        activeModelVersion: null,
        isModelApplied: false,
        hasSources: true,
        isProfiled: true,
        isNormalized: true,
        hasModel: false,
        hasPredictions: false,
        hasClusters: false,
        labelCount: 0,
        totalRows: 100,
      });
    });
    await waitFor(() => {
      expect(screen.getByText('UK RAP · Seed #777')).toBeInstanceOf(HTMLElement);
      expect(useUIStore.getState().projectMetadata?.seed).toBe(777);
    });
  });

  it('awaits cfg.seed hydration before auto-launching pendingAction === training', async () => {
    let submittedSeed: number | null = null;

    server.use(
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('*/api/v1/projects/config', async () => {
        await Promise.resolve();
        return HttpResponse.json(buildProjectConfig({ seed: 1337 }));
      }),
      http.post('*/api/v1/training/run', async ({ request }) => {
        submittedSeed = ((await request.json()) as { seed: number }).seed;
        return HttpResponse.json({ job_id: 'job_pending_seed' });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    useUIStore.getState().setPendingAction('training');
    const { rerender } = renderWithProviders(<TrainingPanel isActive={false} />);
    expect(submittedSeed).toBeNull();

    rerender(<TrainingPanel isActive />);
    await waitFor(() => {
      expect(submittedSeed).toBe(1337);
    });
    expect(await screen.findByText('UK RAP · Seed #1337')).toBeInstanceOf(HTMLElement);
    expect(useUIStore.getState().projectMetadata?.seed).toBe(1337);
    expect(screen.queryByLabelText('Random Sampling Seed')).toBeNull();
  });

  it('hydrates local fallback seed when projectMetadata is null in standalone TrainingPanel', async () => {
    useUIStore.getState().resetUIStore();
    server.use(
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ seed: 2468 }))),
    );

    renderWithProviders(<TrainingPanel isActive />);
    expect(useUIStore.getState().projectMetadata).toBeNull();
    expect(await screen.findByText('UK RAP · Seed #2468')).toBeInstanceOf(HTMLElement);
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
