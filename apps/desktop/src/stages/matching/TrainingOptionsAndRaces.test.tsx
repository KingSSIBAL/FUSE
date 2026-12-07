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

const setProjAba = (id: string, th: number) =>
  useUIStore.getState().setSelectedProject(id, {
    id,
    name: id,
    path: `C:/${id}`,
    linkMode: 'dedupe_only',
    activeModelVersion: 3,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: false,
    hasPredictions: false,
    hasClusters: false,
    labelCount: 0,
    decisionThreshold: th,
  });

describe('TrainingPanel and PredictClusterSlider double-submit in flight', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('blocks double-submit and disables Rollback buttons in flight', async () => {
    const user = userEvent.setup();
    let resolveRollback!: (v: Response) => void;
    const rollbackVersions: string[] = [];

    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            { version: 'v3', applied: true },
            { version: 'v2', applied: false },
            { version: 'v1', applied: false },
          ],
        }),
      ),
      http.post('*/api/v1/training/models/:ver/rollback', ({ params }) => {
        rollbackVersions.push(String(params.ver));
        return new Promise<Response>((r) => {
          resolveRollback = r;
        });
      }),
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 2,
          estimated_clusters: 1,
          estimated_singletons: 0,
        }),
      ),
    );

    renderWithProviders(
      <>
        <TrainingPanel isActive onModelApplied={vi.fn()} />
        <PredictClusterSlider onRunPredict={vi.fn()} />
      </>,
    );

    const rbBtns = await screen.findAllByRole('button', { name: 'Rollback' });
    await user.click(rbBtns[0]!);
    fireEvent.click(rbBtns[0]!);
    fireEvent.click(rbBtns[1]!);

    expect(
      screen
        .getAllByRole('button', { name: 'Rollback' })
        .every((b) => (b as HTMLButtonElement).disabled),
    ).toBe(true);
    expect(
      (screen.getByTestId('start-training-btn') as HTMLButtonElement).disabled,
    ).toBe(true);

    await waitFor(() => {
      expect(rollbackVersions).toEqual(['v2']);
      expect(resolveRollback).toBeTypeOf('function');
    });
  });
});

describe('TrainingPanel models and rollback ABA race handling', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('ignores stale A->B->A models and rollback responses', async () => {
    let resolveRollback!: (v: Response) => void;
    let resolveModelsA!: (v: Response) => void;
    let holdModels = false;
    const onApplied = vi.fn();
    const onRun = vi.fn();

    server.use(
      http.get('*/api/v1/training/models', () =>
        holdModels
          ? new Promise<Response>((r) => {
              resolveModelsA = r;
            })
          : HttpResponse.json({
              rows: [
                { version: 'v3', applied: true },
                { version: 'v2', applied: false },
                { version: 'v1', applied: false },
              ],
            }),
      ),
      http.post('*/api/v1/training/models/:ver/rollback', () =>
        new Promise<Response>((r) => {
          resolveRollback = r;
        }),
      ),
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 2,
          estimated_clusters: 1,
          estimated_singletons: 0,
        }),
      ),
    );

    const { rerender } = renderWithProviders(
      <>
        <TrainingPanel isActive onModelApplied={onApplied} />
        <PredictClusterSlider onRunPredict={onRun} />
      </>,
    );

    rerender(
      <>
        <TrainingPanel isActive={false} onModelApplied={onApplied} />
        <PredictClusterSlider onRunPredict={onRun} />
      </>,
    );
    holdModels = true;
    rerender(
      <>
        <TrainingPanel isActive onModelApplied={onApplied} />
        <PredictClusterSlider onRunPredict={onRun} />
      </>,
    );
    await waitFor(() => {
      expect(resolveModelsA).toBeTypeOf('function');
    });

    holdModels = false;
    act(() => {
      setProjAba('proj_b', 1.2);
    });
    act(() => {
      setProjAba('proj_m', 6.4);
    });

    await waitFor(() => {
      expect(
        screen
          .getAllByRole('button', { name: 'Rollback' })
          .every((b) => !(b as HTMLButtonElement).disabled),
      ).toBe(true);
    });
    onApplied.mockClear();

    await act(async () => {
      resolveModelsA(HttpResponse.json({ rows: [{ version: 'v9', applied: true }] }));
      resolveRollback?.(HttpResponse.json({ threshold_weight: 2.1 }));
    });
    expect(onApplied).not.toHaveBeenCalled();
    expect(useUIStore.getState().projectMetadata?.decisionThreshold).toBe(6.4);
  });
});

describe('TrainingPanel training and predict ABA race handling', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('ignores stale A->B->A training and predict responses', async () => {
    const user = userEvent.setup();
    let resolveTrainA!: (v: Response) => void;
    let resolvePredA!: (v: Response) => void;
    const onRun = vi.fn();

    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            { version: 'v3', applied: true },
            { version: 'v2', applied: false },
            { version: 'v1', applied: false },
          ],
        }),
      ),
      http.post(
        '*/api/v1/training/run',
        () =>
          new Promise<Response>((r) => {
            resolveTrainA = r;
          }),
      ),
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 2,
          estimated_clusters: 1,
          estimated_singletons: 0,
        }),
      ),
      http.post(
        '*/api/v1/predict',
        () =>
          new Promise<Response>((r) => {
            resolvePredA = r;
          }),
      ),
      http.post('*/api/v1/predict/cluster', () =>
        HttpResponse.json({ job_id: 'job_cl_aba' }),
      ),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(
      <>
        <TrainingPanel isActive onModelApplied={vi.fn()} />
        <PredictClusterSlider onRunPredict={onRun} />
      </>,
    );

    await user.click(screen.getByTestId('start-training-btn'));
    await user.click(screen.getByTestId('run-predict-btn'));
    await waitFor(() => {
      expect(resolveTrainA).toBeTypeOf('function');
      expect(resolvePredA).toBeTypeOf('function');
    });

    act(() => {
      setProjAba('proj_b', 1.2);
    });
    act(() => {
      setProjAba('proj_m', 6.4);
    });

    await act(async () => {
      resolveTrainA(HttpResponse.json({ job_id: 'job_tr_aba' }));
      resolvePredA(HttpResponse.json({ job_id: 'job_pr_aba' }));
    });
    expect(useUIStore.getState().projectMetadata?.hasModel).toBe(false);
    expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(false);
    expect(onRun).not.toHaveBeenCalled();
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
