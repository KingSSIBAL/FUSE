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
import {
  buildPresetComparisonLevels,
  ensureValidLevelEnvelope,
  isExactComparisonLevel,
  mapRawLevel,
} from '@/features/matching/ComparisonLevelEditor';
import { registerStaleHandler } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { MatchingView } from './MatchingView';
import { PredictClusterSlider } from './matching/PredictClusterSlider';
import { TrainingPanel } from './matching/TrainingPanel';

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

describe('MatchingView blocking rule reordering and array explode', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('reorders blocking rules via S-14 Move buttons and validates equality anchors via POST /api/v1/blocking/validate', async () => {
    const user = userEvent.setup();
    let savedRules: Array<{ rule_sql: string }> = [];
    let validationCalls = 0;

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
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/blocking/rules', () =>
        HttpResponse.json([
          {
            id: 'r1',
            rule_sql: 'l."first_name" = r."first_name"',
            description: 'Exact first_name',
            enabled: true,
            cached_pairs_count: 120,
          },
          {
            id: 'r2',
            rule_sql: 'l."surname" = r."surname"',
            description: 'Exact surname',
            enabled: true,
            cached_pairs_count: 95,
          },
        ]),
      ),
      http.post('*/api/v1/blocking/analyse', () =>
        HttpResponse.json({ results: [], total_cartesian_pairs: 499500 }),
      ),
      http.put('*/api/v1/blocking/rules', async ({ request }) => {
        savedRules = (await request.json()) as Array<{ rule_sql: string }>;
        return HttpResponse.json(savedRules);
      }),
      http.post('*/api/v1/blocking/validate', async ({ request }) => {
        validationCalls += 1;
        const body = (await request.json()) as { rule_sql: string };
        return HttpResponse.json({
          valid: body.rule_sql.includes('='),
          normalized_rules: [body.rule_sql],
          error: null,
        });
      }),
    );

    renderWithProviders(<MatchingView />);
    const moveDownBtn = await screen.findByRole('button', { name: 'Move Exact first_name down' });
    await user.click(moveDownBtn);

    await waitFor(() => {
      expect(savedRules.map((r) => r.rule_sql)).toEqual([
        'l."surname" = r."surname"',
        'l."first_name" = r."first_name"',
      ]);
    });

    await user.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));
    await waitFor(() => {
      expect(validationCalls).toBe(1);
    });

    const opInput = screen.getByDisplayValue('Exact (l.col = r.col)');
    await user.click(opInput);
    await user.click(await screen.findByText('Array Intersect (explode)'));
    await user.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));

    await waitFor(() => {
      const explodeRule = savedRules.find((r) => r.rule_sql.includes('array_intersect')) as
        | Record<string, unknown>
        | undefined;
      expect(explodeRule).toBeDefined();
      expect(explodeRule).toHaveProperty('arrays_to_explode', ['first_name']);
    });
  });
});

describe('ComparisonBuilder sentinel hoisting and level pinning', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('enforces P-02 sentinel-hoisted null SQL (_l/_r) and pins Null & Terminal ELSE levels in ComparisonBuilder (S-14)', async () => {
    const user = userEvent.setup();
    const presetLevels = buildPresetComparisonLevels('levenshtein', 'first_name');
    expect(presetLevels[0]?.sqlCondition).toBe(
      'levenshtein("first_name_l", "first_name_r") = -100 OR "first_name_l" IS NULL OR "first_name_r" IS NULL',
    );
    expect(presetLevels[0]?.sqlCondition).not.toMatch(/\b[lr]\./);

    let savedComps: Array<{
      output_column_name: string;
      comparison_levels: Array<{ label_for_charts: string; sql_condition: string }>;
    }> = [];
    useUIStore.getState().setActiveSubStep('matching', 'comparisons');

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
      http.get('*/api/v1/comparisons', () =>
        HttpResponse.json([
          {
            output_column_name: 'first_name',
            comparison_levels: [
              {
                id: 'l_null',
                label_for_charts: 'Null',
                sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                is_null_level: true,
              },
              {
                id: 'l_ex',
                label_for_charts: 'Exact match',
                sql_condition: '"first_name_l" = "first_name_r"',
              },
              {
                id: 'l_else',
                label_for_charts: 'All other comparisons',
                sql_condition: 'ELSE',
              },
            ],
          },
        ]),
      ),
      http.put('*/api/v1/comparisons', async ({ request }) => {
        savedComps = (await request.json()) as typeof savedComps;
        return HttpResponse.json(savedComps);
      }),
    );

    renderWithProviders(<MatchingView />);
    const addJwBtn = await screen.findByRole('button', { name: '+ Jaro-Winkler' });
    await user.click(addJwBtn);

    await waitFor(() => {
      expect(savedComps[0]?.comparison_levels[0]?.sql_condition).toContain(
        'jaro_winkler_similarity("first_name_l", "first_name_r") = -100',
      );
    });

    const elseUpBtn = (await screen.findByRole('button', {
      name: 'Move All other comparisons up',
    })) as HTMLButtonElement;
    const nullDownBtn = screen.getByRole('button', { name: 'Move Null down' }) as HTMLButtonElement;
    const jwDownBtn = screen.getByRole('button', {
      name: 'Move Jaro-Winkler >= 0.90 down',
    }) as HTMLButtonElement;
    expect(elseUpBtn.disabled).toBe(true);
    expect(nullDownBtn.disabled).toBe(true);
    expect(jwDownBtn.disabled).toBe(true);

    await user.click(screen.getByRole('button', { name: 'Move Exact match down' }));
    await waitFor(() => {
      expect(savedComps[0]?.comparison_levels.map((l) => l.label_for_charts)).toEqual([
        'Null',
        'Jaro-Winkler >= 0.90',
        'Exact match',
        'All other comparisons',
      ]);
    });
  });
});

describe('ComparisonBuilder tf_adjustment mapping and reverse comparisons', () => {
  it('supports tf_adjustment mapping, function-wrapped fuzzy sentinel hoisting, and reversed exact TF toggles (P-02/S-14)', () => {
    expect(
      mapRawLevel({ sql_condition: '"first_name_l" = "first_name_r"', tf_adjustment: true }, 0)
        .tfAdjustment,
    ).toBe(true);
    expect(
      mapRawLevel({ sql_condition: '"first_name_l" = "first_name_r"', tfAdjustment: true }, 0)
        .tfAdjustment,
    ).toBe(true);
    expect(
      mapRawLevel(
        { sql_condition: '"first_name_l" = "first_name_r"', tf_adjustment_column: 'first_name' },
        0,
      ).tfAdjustment,
    ).toBe(true);
    expect(
      mapRawLevel(
        {
          sql_condition: '"first_name_l" = "first_name_r"',
          tf_adjustment: false,
          tfAdjustment: true,
        },
        0,
      ).tfAdjustment,
    ).toBe(false);
    expect(
      mapRawLevel({ sql_condition: '"first_name_l" = "first_name_r"' }, 0).tfAdjustment,
    ).toBe(false);

    const envelopedFuzzy = ensureValidLevelEnvelope('first_name', [
      {
        id: '1',
        label: 'Exact',
        sqlCondition: '"first_name_l" = "first_name_r"',
        mProbability: 0,
        uProbability: 0,
        matchWeight: 0,
        tfAdjustment: true,
      },
      {
        id: '2',
        label: 'JW Lower',
        sqlCondition: 'jaro_winkler_similarity(lower("first_name_l"), lower("first_name_r")) >= 0.90',
        mProbability: 0,
        uProbability: 0,
        matchWeight: 0,
      },
      {
        id: '3',
        label: 'Else',
        sqlCondition: 'ELSE',
        mProbability: 0,
        uProbability: 0,
        matchWeight: 0,
        isTerminalElse: true,
      },
    ]);
    expect(envelopedFuzzy[0]?.isSentinelHoisted).toBe(true);
    expect(envelopedFuzzy[0]?.sqlCondition).toBe(
      'jaro_winkler_similarity("first_name_l", "first_name_r") = -100 OR "first_name_l" IS NULL OR "first_name_r" IS NULL',
    );

    expect(isExactComparisonLevel('first_name', '"first_name_l" = "first_name_r"')).toBe(true);
    expect(isExactComparisonLevel('first_name', '"first_name_r" = "first_name_l"')).toBe(true);
    expect(isExactComparisonLevel('first_name', '("first_name_r" = "first_name_l")')).toBe(true);
    expect(
      isExactComparisonLevel(
        'first_name',
        'jaro_winkler_similarity("first_name_l", "first_name_r") >= 0.90',
      ),
    ).toBe(false);

    const envelopedReversed = ensureValidLevelEnvelope('first_name', [
      {
        id: '1',
        label: 'Exact Reversed',
        sqlCondition: '"first_name_r" = "first_name_l"',
        mProbability: 0,
        uProbability: 0,
        matchWeight: 0,
        tfAdjustment: true,
      },
      {
        id: '2',
        label: 'Else',
        sqlCondition: 'ELSE',
        mProbability: 0,
        uProbability: 0,
        matchWeight: 0,
        isTerminalElse: true,
      },
    ]);
    const exactRevLvl = envelopedReversed.find(
      (l) => l.sqlCondition === '"first_name_r" = "first_name_l"',
    );
    expect(exactRevLvl?.tfAdjustment).toBe(true);
  });
});

describe('ComparisonBuilder TF toggle display in UI', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders TF adjustment toggle only for exact match comparison level', async () => {
    useUIStore.getState().setActiveSubStep('matching', 'comparisons');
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
      http.get('*/api/v1/comparisons', () =>
        HttpResponse.json([
          {
            output_column_name: 'first_name',
            comparison_levels: [
              {
                id: 'l_null',
                label_for_charts: 'Null',
                sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                is_null_level: true,
              },
              {
                id: 'l_ex',
                label_for_charts: 'Exact match',
                sql_condition: '"first_name_l" = "first_name_r"',
                tf_adjustment: true,
              },
              {
                id: 'l_jw',
                label_for_charts: 'Jaro-Winkler >= 0.90',
                sql_condition: 'jaro_winkler_similarity("first_name_l", "first_name_r") >= 0.90',
              },
              {
                id: 'l_else',
                label_for_charts: 'All other comparisons',
                sql_condition: 'ELSE',
              },
            ],
          },
        ]),
      ),
    );

    renderWithProviders(<MatchingView />);
    expect(
      await screen.findByRole('switch', { name: 'Toggle TF adjustment on level 2' }),
    ).toBeInstanceOf(HTMLElement);
    expect(screen.queryByRole('switch', { name: 'Toggle TF adjustment on level 3' })).toBeNull();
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

describe('ComparisonBuilder column sync for non-person datasets', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('syncs selectedCol with first available column on non-person datasets without first_name (COMPARISON-ORPHAN-SELECTED-COLUMN)', async () => {
    useUIStore.getState().setActiveSubStep('matching', 'comparisons');
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [{ name: 'orgs', columns: ['company_name', 'registration_no'] }],
          }),
        ),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 'orgs' }])),
      http.get('*/api/v1/tables/:t/schema', () =>
        HttpResponse.json({ columns: [{ name: 'company_name' }, { name: 'registration_no' }] }),
      ),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/comparisons', () => HttpResponse.json([])),
    );

    renderWithProviders(<MatchingView />);
    const compBtn = await screen.findByRole('option', { name: /company_name/i });
    expect(compBtn).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(compBtn.getAttribute('aria-selected')).toBe('true');
    });
    expect(screen.queryByRole('option', { name: /first_name/i })).toBeNull();
  });
});

describe('BlockingEditor array explode isolation across OR branches', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('does not leak arraysToExplode to scalar branches when splitting OR rules (BLOCKING-ARRAY-EXPLODE-LEAK-TO-ALL-BRANCHES)', async () => {
    const user = userEvent.setup();
    let savedRules: Array<{ rule_sql: string; arrays_to_explode?: string[] | null }> = [];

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
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/blocking/rules', () => HttpResponse.json([])),
      http.post('*/api/v1/blocking/analyse', () =>
        HttpResponse.json({ results: [], total_cartesian_pairs: 100 }),
      ),
      http.put('*/api/v1/blocking/rules', async ({ request }) => {
        savedRules = (await request.json()) as typeof savedRules;
        return HttpResponse.json(savedRules);
      }),
      http.post('*/api/v1/blocking/validate', async () =>
        HttpResponse.json({
          valid: true,
          normalized_rules: [
            'len(array_intersect(l."first_name", r."first_name")) >= 1',
            'l."surname" = r."surname"',
          ],
          error: null,
        }),
      ),
    );

    renderWithProviders(<MatchingView />);
    await user.click(screen.getByDisplayValue('Exact (l.col = r.col)'));
    await user.click(await screen.findByText('Array Intersect (explode)'));
    await user.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));

    await waitFor(() => {
      expect(savedRules.length).toBe(2);
      expect(
        savedRules.find((r) => r.rule_sql.includes('array_intersect'))?.arrays_to_explode,
      ).toEqual(['first_name']);
      expect(savedRules.find((r) => r.rule_sql.includes('surname'))?.arrays_to_explode).toBeNull();
    });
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
