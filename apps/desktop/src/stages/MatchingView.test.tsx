import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildProjectConfig } from '@/test/mswTyped';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { MatchingView } from './MatchingView';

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

describe('MatchingView accessibility', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('has no WCAG 2.2 AA accessibility violations on initial render', async () => {
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ sources: [] })),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([])),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/blocking/rules', () => HttpResponse.json([])),
    );

    const { container } = renderWithProviders(<MatchingView />);
    expect(await screen.findByRole('heading', { level: 1, name: 'Matching Rules & Model Training' })).toBeInstanceOf(HTMLElement);
    expect(await screen.findByRole('tablist')).toBeInstanceOf(HTMLElement);
    expect(
      await axe(container, {
        rules: {
          'label-title-only': { enabled: false },
        },
      }),
    ).toHaveNoViolations();
  });
});

describe('MatchingView EM training and One-to-One clustering', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('triggers EM training, One-to-One Highest Weight clustering, and m_u_parameters diagnostics', async () => {
    const user = userEvent.setup();
    let trainedSeed: number | null = null;
    let predictedThreshold: number | null = null;
    let clusterBody: Record<string, unknown> | null = null;
    const requestedCharts: string[] = [];
    const chartUrls: string[] = [];
    useUIStore.getState().setActiveSubStep('matching', 'training');

    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            {
              version: 'v1',
              kind: 'EM Training',
              applied: true,
              label_count: 10,
              metrics: { f1: 0.912 },
            },
          ],
        }),
      ),
      http.post('*/api/v1/training/run', async ({ request }) => {
        trainedSeed = ((await request.json()) as { seed: number }).seed;
        return HttpResponse.json({ job_id: 'job_em_1' });
      }),
      http.post('*/api/v1/predict/preflight', () =>
        HttpResponse.json({
          estimated_pairs: 240,
          estimated_clusters: 180,
          estimated_singletons: 640,
        }),
      ),
      http.post('*/api/v1/predict', async ({ request }) => {
        predictedThreshold = ((await request.json()) as {
          threshold_match_weight: number;
        }).threshold_match_weight;
        return HttpResponse.json({ job_id: 'job_pred_1' });
      }),
      http.post('*/api/v1/predict/cluster', async ({ request }) => {
        clusterBody = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ job_id: 'job_clust_1' });
      }),
      http.get('*/api/v1/charts/:kind', ({ params, request }) => {
        requestedCharts.push(String(params.kind));
        chartUrls.push(request.url);
        return HttpResponse.json({ spec: null });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<MatchingView />);
    const trainBtn = await screen.findByTestId('start-training-btn');
    await user.click(trainBtn);
    await waitFor(() => {
      expect(trainedSeed).toBe(42);
    });

    await user.click(screen.getByRole('tab', { name: /Predict & Cluster/i }));
    expect(document.querySelector('[aria-label="Match weight slider"]')).toBeInstanceOf(Element);
    await user.click(await screen.findByText('One-to-One'));
    await user.click(await screen.findByText('Highest Weight'));
    const predBtn = await screen.findByTestId('run-predict-btn');
    await user.click(predBtn);

    await waitFor(() => {
      expect(predictedThreshold).toBe(2.4);
      expect(clusterBody).toMatchObject({
        method: 'single_best_links',
        ties_method: 'highest_weight',
        hairball_node_cutoff: 500,
      });
      expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(true);
    });

    await user.click(screen.getByRole('tab', { name: /^Diagnostics$/i }));
    await user.click(await screen.findByText('m & u Probabilities'));
    await waitFor(() => {
      expect(requestedCharts).toContain('m_u_parameters');
    });
    await waitFor(() => {
      const url = chartUrls.find((u) => u.includes('m_u_parameters'));
      expect(url).toBeDefined();
      expect(new URL(url!).searchParams.get('model_version')).toBe('1');
    });
  });
});

describe('MatchingView jobStatus stale overwrite guard', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('does not overwrite stale stageStatus when jobStatus is already done on mount (MATCH-JOB-STATUS-STALE-OVERWRITE)', async () => {
    useUIStore.getState().setStageStatus('matching', 'stale');
    useJobProgressStore
      .getState()
      .updateProgress({ jobId: 'j1', progress: 100, status: 'done', step: 'predict_full' });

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
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/blocking/rules', () => HttpResponse.json([])),
    );

    renderWithProviders(<MatchingView />);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');

    await act(async () => {
      useJobProgressStore.getState().setStatus('running');
    });
    await act(async () => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'j2', progress: 100, status: 'done', step: 'predict_full' });
    });
    await waitFor(() => {
      expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    });
  });
});

describe('MatchingView job completion effect step filtering', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('excludes score_pool and incremental_match steps from MatchingView job completion effect', async () => {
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
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/blocking/rules', () => HttpResponse.json([])),
    );

    renderWithProviders(<MatchingView />);
    for (const step of ['score_pool', 'incremental_match', 'match_incremental']) {
      await act(async () => {
        useJobProgressStore.getState().setStatus('running');
      });
      await act(async () => {
        useJobProgressStore
          .getState()
          .updateProgress({ jobId: `j_${step}`, progress: 1, status: 'done', step });
      });
      expect(useUIStore.getState().projectMetadata?.hasPredictions).toBe(false);
      expect(useUIStore.getState().stageStatuses.matching.status).not.toBe('done');
    }
  });
});

describe('MatchingView score_full vs cluster state transitions', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('sets only hasPredictions on score_full/score completion and reserves hasClusters/matching=done for cluster', async () => {
    useUIStore.getState().setStageStatus('matching', 'stale');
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
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/blocking/rules', () => HttpResponse.json([])),
    );

    renderWithProviders(<MatchingView />);

    await act(async () => {
      useJobProgressStore.getState().setStatus('running');
    });
    await act(async () => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'j_sc', progress: 1, status: 'done', step: 'score' });
    });
    expect(useUIStore.getState().projectMetadata?.hasPredictions).toBe(true);
    expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(false);
    expect(useUIStore.getState().isStageUnlocked('outputs')).toBe(false);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');

    await act(async () => {
      useJobStore.getState().handleJobEvent({
        event_type: 'job.queued',
        job_id: 'j_sf',
        kind: 'score_full',
        progress: 0,
        timestamp: '2026-01-01T00:00:00Z',
      });
      useJobStore.getState().handleJobEvent({
        event_type: 'job.done',
        job_id: 'j_sf',
        kind: 'score_full',
        progress: 1,
        step: 'score_chunk',
        timestamp: '2026-01-01T00:00:01Z',
      });
      useJobProgressStore.getState().setStatus('running');
    });
    await act(async () => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'j_sf', progress: 1, status: 'done', step: 'score_chunk' });
    });
    expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(false);
    expect(useUIStore.getState().isStageUnlocked('outputs')).toBe(false);

    await act(async () => {
      useJobStore.getState().handleJobEvent({
        event_type: 'job.queued',
        job_id: 'j_cl',
        kind: 'cluster',
        progress: 0,
        timestamp: '2026-01-01T00:00:02Z',
      });
      useJobStore.getState().handleJobEvent({
        event_type: 'job.done',
        job_id: 'j_cl',
        kind: 'cluster',
        progress: 1,
        step: 'cluster',
        timestamp: '2026-01-01T00:00:03Z',
      });
      useJobProgressStore.getState().setStatus('running');
    });
    await act(async () => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'j_cl', progress: 1, status: 'done', step: 'cluster' });
    });
    expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(true);
    expect(useUIStore.getState().isStageUnlocked('outputs')).toBe(true);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
  });
});

describe('MatchingView config soft-lock UI during matching-affecting heavy jobs', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('soft-locks blocking, comparisons, training, and predict while keeping tabs, diagnostics, and View Clusters interactive, then unlocks on completion', async () => {
    const user = userEvent.setup();
    useUIStore.getState().updateProjectMetadata({ hasPredictions: true, hasClusters: true });
    useJobStore.setState({
      jobs: {
        job_lock_1: {
          id: 'job_lock_1',
          kind: 'score_full',
          status: 'running',
          progress: 0.4,
          currentStep: 'scoring',
          step: 'scoring',
          message: 'Scoring',
          error: null,
          eta_s: 5,
          createdAt: '2026-01-01T00:00:00Z',
          startedAt: '2026-01-01T00:00:00Z',
          finishedAt: null,
        },
      },
      activeJobId: 'job_lock_1',
      activeJobIds: ['job_lock_1'],
      recentJobIds: [],
    });

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name'] }] })),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 's1' }])),
      http.get('*/api/v1/tables/:t/schema', () => HttpResponse.json({ columns: [{ name: 'first_name' }] })),
      http.get('*/api/v1/blocking/rules', () => HttpResponse.json([])),
      http.get('*/api/v1/comparisons', () => HttpResponse.json([])),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 'v1', applied: true }] })),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 10 })),
      http.post('*/api/v1/predict/preflight', () => HttpResponse.json({ estimated_pairs: 10, estimated_clusters: 4, estimated_singletons: 2 })),
      http.get('*/api/v1/charts/:kind', () => HttpResponse.json({ spec: null })),
      http.get('*/api/v1/dashboard/compare-models', () => HttpResponse.json({ models: [] })),
      http.get('*/api/v1/dashboard/errors', () => HttpResponse.json({ false_positives: [], false_negatives: [] })),
    );

    const { container } = renderWithProviders(<MatchingView />);
    const banner = await screen.findByTestId('config-soft-lock-banner');
    expect(banner.getAttribute('role')).toBe('alert');
    expect(banner.textContent).toContain("Configuration is read-only while 'score_full' job is in progress. Editing resumes automatically when the job finishes.");
    const addRuleBtn = screen.getByRole('button', { name: 'Add Anchored Rule' }) as HTMLButtonElement;
    expect(addRuleBtn.closest('fieldset')?.disabled).toBe(true);
    expect(await axe(container, { rules: { 'label-title-only': { enabled: false } } })).toHaveNoViolations();

    await user.click(screen.getByRole('tab', { name: /Comparison Levels/i }));
    expect(screen.getByTestId('config-soft-lock-banner').textContent).toContain("'score_full'");
    expect((await screen.findByRole('button', { name: 'Compile Comparator' })).closest('fieldset')?.disabled).toBe(true);

    await user.click(screen.getByRole('tab', { name: /Training/i }));
    expect((await screen.findByTestId('start-training-btn')).closest('fieldset')?.disabled).toBe(true);

    await user.click(screen.getByRole('tab', { name: /Predict & Cluster/i }));
    expect((screen.getByTestId('run-predict-btn') as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByTestId('recluster-only-btn') as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByLabelText('Match weight cutoff threshold') as HTMLInputElement).disabled).toBe(true);
    const viewClustersBtn = screen.getByTestId('view-clusters-btn') as HTMLButtonElement;
    expect(viewClustersBtn.disabled).toBe(false);

    await user.click(screen.getByRole('tab', { name: 'Diagnostics' }));
    expect(screen.queryByTestId('config-soft-lock-banner')).toBeNull();

    await user.click(screen.getByRole('tab', { name: /Predict & Cluster/i }));
    act(() => {
      useJobStore.getState().handleJobEvent({
        event_type: 'job.done',
        job_id: 'job_lock_1',
        kind: 'score_full',
      });
    });

    await waitFor(() => {
      expect(screen.queryByTestId('config-soft-lock-banner')).toBeNull();
      expect((screen.getByTestId('run-predict-btn') as HTMLButtonElement).disabled).toBe(false);
      expect((screen.getByTestId('recluster-only-btn') as HTMLButtonElement).disabled).toBe(false);
    });

    act(() => {
      useJobStore.getState().handleJobEvent({
        event_type: 'job.started',
        job_id: 'job_exp_1',
        kind: 'export',
      });
    });
    expect(screen.queryByTestId('config-soft-lock-banner')).toBeNull();
  });
});

describe('MatchingView diagnostics fallback and job completion metadata sync', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('redirects diagnostics tab to predict without model/predictions, hydrates clusters_count, and syncs done jobs', async () => {
    useUIStore.getState().updateProjectMetadata({ hasModel: false, hasPredictions: false, hasClusters: false });
    useUIStore.getState().setActiveSubStep('matching', 'diagnostics');
    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0, clusters_count: 0 })),
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      http.get('*/api/v1/tables', () => HttpResponse.json([])),
    );

    const { unmount } = renderWithProviders(<MatchingView />);
    expect(screen.getByRole('tab', { name: /Predict & Cluster/i }).getAttribute('aria-selected')).toBe('true');
    expect((screen.getByRole('tab', { name: /Diagnostics \(Train or Predict first\)/i }) as HTMLButtonElement).disabled).toBe(true);

    // Transition predict job to done -> sets hasPredictions
    act(() => {
      useJobProgressStore.getState().updateProgress({ jobId: 'j_p1', step: 'predict', progress: 0.5, status: 'running' });
    });
    act(() => {
      useJobProgressStore.getState().updateProgress({ jobId: 'j_p1', step: 'predict', progress: 1, status: 'done' });
    });
    expect(useUIStore.getState().projectMetadata?.hasPredictions).toBe(true);

    // Transition cluster job to done -> sets hasClusters + matching done
    act(() => {
      useJobProgressStore.getState().updateProgress({ jobId: 'j_c1', step: 'cluster', progress: 0.5, status: 'running' });
    });
    act(() => {
      useJobProgressStore.getState().updateProgress({ jobId: 'j_c1', step: 'cluster', progress: 1, status: 'done' });
    });
    expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(true);
    unmount();

    // Hydrate clusters_count > 0 from /predict/status
    resetMatchingStore();
    server.use(
      http.get('*/api/v1/predict/status', () =>
        HttpResponse.json({ scored_pairs_count: 10, clusters_count: 4, full_ready: true }),
      ),
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      http.get('*/api/v1/tables', () => HttpResponse.json([])),
      http.get('*/api/v1/blocking/rules', () => HttpResponse.json([])),
    );
    renderWithProviders(<MatchingView />);
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(true));
  });
});
