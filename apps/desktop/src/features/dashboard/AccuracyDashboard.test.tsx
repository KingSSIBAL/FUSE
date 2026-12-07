import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import type { ScorePairRequest, SourceTruthColumnRequest } from '@/api/generated/model';
import {
  buildChartResponse,
  buildDashboardCurvesResponse,
  buildDashboardMetricsResponse,
  buildModelVersionSummary,
  buildPagedModelsResponse,
  buildPairsPreviewResponse,
  buildProjectConfig,
  getGetChartSpecApiV1ChartsKindGetMockHandler,
  getGetDashboardCurvesApiV1DashboardCurvesGetMockHandler,
  getGetDashboardKpisApiV1DashboardKpisGetMockHandler,
  getGetProjectConfigApiV1ProjectsConfigGetMockHandler,
  getListModelsApiV1TrainingModelsGetMockHandler,
  getPreviewScoredPairsApiV1PredictPairsGetMockHandler,
  getScorePairChartApiV1ChartsScorePairPostMockHandler,
  getUpdateSourceTruthColumnApiV1SourcesTruthColumnPutMockHandler,
} from '@/test/mswTyped';
import { createTestQueryClient, renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { AccuracyDashboard } from './AccuracyDashboard';

const { openDialogSpy, saveDialogSpy, isTauriSpy, embedSpy } = vi.hoisted(() => ({
  openDialogSpy: vi.fn<(opts?: unknown) => Promise<string | null>>(async () => null),
  saveDialogSpy: vi.fn<(opts?: unknown) => Promise<string | null>>(async () => null),
  isTauriSpy: vi.fn(() => false),
  embedSpy: vi.fn(),
}));

vi.mock('@tauri-apps/api/core', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@tauri-apps/api/core')>()),
  isTauri: isTauriSpy,
}));
vi.mock('@tauri-apps/plugin-dialog', () => ({ open: openDialogSpy, save: saveDialogSpy }));
vi.mock('vega-embed', () => ({
  default: (el: unknown, spec: unknown, opts: unknown) => {
    embedSpy(el, spec, opts);
    return Promise.resolve({ finalize: vi.fn(), view: { resize: () => ({ runAsync: () => Promise.resolve() }) } });
  },
}));
vi.mock('vega', () => ({ loader: () => ({ sanitize: (uri: string) => Promise.resolve({ href: uri }) }) }));

function setProject(id: string, activeModelVersion = 1): void {
  useUIStore.getState().setSelectedProject(id, {
    id,
    name: id,
    path: `C:/${id}`,
    linkMode: 'dedupe_only',
    activeModelVersion,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 0,
    totalRows: 100,
  });
}

function resetDashboardEnv(): void {
  openDialogSpy.mockReset();
  openDialogSpy.mockResolvedValue(null);
  saveDialogSpy.mockReset();
  saveDialogSpy.mockResolvedValue(null);
  isTauriSpy.mockReturnValue(false);
  embedSpy.mockClear();
  useReviewStore.getState().resetReviewStore();
  useUIStore.getState().resetUIStore();
  setProject('proj_a');
}

describe('AccuracyDashboard KPIs & Okabe-Ito color remapping', () => {
  beforeEach(resetDashboardEnv);

  it('renders KPIs, preserves data strings while remapping red/green colors, and passes axe', async () => {
    const user = userEvent.setup();
    server.use(
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() =>
        buildDashboardMetricsResponse({
          precision: 0.94,
          recall: 0.9,
          f1: 0.92,
          f0_5: 0.932,
          f2: 0.908,
          mcc: 0.895,
          pr_auc: 0.961,
          b3_f1: 0.93,
          labels_count: 25,
          truth_col: 'cluster',
          source_columns: ['cluster', 'city'],
        }),
      ),
      getGetChartSpecApiV1ChartsKindGetMockHandler(() =>
        buildChartResponse({
          spec: {
            data: { values: [{ w: 1.5, c: 5 }] },
            encoding: { x: { field: 'w' } },
            layer: [{ mark: 'bar', encoding: { y: { field: 'c' } } }, { mark: 'line' }],
          },
        }),
      ),
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([buildModelVersionSummary({ applied: true, threshold_weight: 2.4 })]),
      ),
      getScorePairChartApiV1ChartsScorePairPostMockHandler(() =>
        buildChartResponse({
          spec: {
            data: { values: [{ column_name: 'color', value_l: 'red', value_r: 'green', note: 'gray status' }] },
            layer: [
              {
                mark: { type: 'bar' },
                encoding: { color: { condition: { test: '(datum.log2_bayes_factor < 0)', value: 'red' }, value: 'green' } },
              },
            ],
          },
        }),
      ),
    );

    const { container, rerender } = renderWithProviders(
      <AccuracyDashboard inspectedPair={{ uid_l: '1', uid_r: '2', matchWeight: 4.1 }} />,
    );
    expect(await screen.findByText('0.920')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('0.930')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('0.961')).toBeInstanceOf(HTMLElement);
    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(1));
    const firstHistSpec = embedSpy.mock.calls[0]?.[1] as unknown;
    rerender(<AccuracyDashboard inspectedPair={{ uid_l: '1', uid_r: '2', matchWeight: 4.9 }} />);
    expect(embedSpy).toHaveBeenCalledTimes(1);
    expect(embedSpy.mock.calls[0]?.[1]).toBe(firstHistSpec);
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByRole('button', { name: 'F0.5' }));
    expect(screen.getByText('0.932')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('tab', { name: 'Bayesian Waterfall Breakdown' }));
    await waitFor(() => {
      const waterfallCall = embedSpy.mock.calls.find((call) => {
        const values = ((call[1] as Record<string, unknown> | undefined)?.data as { values?: unknown[] })?.values;
        return (
          Array.isArray(values) &&
          (values as Array<Record<string, unknown>>)[0]?.value_l === 'red'
        );
      });
      expect(waterfallCall).toBeDefined();
      const spec = waterfallCall?.[1] as {
        data: { values: Array<Record<string, unknown>> };
        layer: Array<{ encoding: { color: { condition: { value: string }; value: string } } }>;
      };
      expect(spec.data.values[0]?.value_l).toBe('red');
      expect(spec.data.values[0]?.value_r).toBe('green');
      expect(spec.layer[0]?.encoding.color.condition.value).toBe('#C2410C');
      expect(spec.layer[0]?.encoding.color.value).toBe('#0072B2');
    });
  });
});

describe('AccuracyDashboard PR/ROC curves & multi-source truth columns', () => {
  beforeEach(resetDashboardEnv);

  it('renders PR/ROC/threshold curves via /dashboard/curves and sequences truth-column PUTs', async () => {
    const user = userEvent.setup();
    const truthPuts: SourceTruthColumnRequest[] = [];
    const curveModes: Array<string | null> = [];
    const scoreBodies: ScorePairRequest[] = [];
    let inFlightPuts = 0;
    let maxConcurrentPuts = 0;

    server.use(
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({
          sources: [
            { name: 'alpha', columns: ['unique_id', 'cluster', 'city'], truth_col: '__none__' },
            { name: 'beta', columns: ['unique_id', 'cluster'], truth_col: 'cluster' },
          ],
        }),
      ),
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() =>
        buildDashboardMetricsResponse({
          truth_col: 'cluster',
          source_name: 'beta',
          source_columns: ['cluster', 'city'],
          labels_count: 10,
        }),
      ),
      getGetDashboardCurvesApiV1DashboardCurvesGetMockHandler(({ request }) => {
        curveModes.push(new URL(request.url).searchParams.get('evaluation_mode'));
        return buildDashboardCurvesResponse({
          precision_recall: [{ x: 0.8, y: 0.9, threshold: 1.0 }],
          roc: [{ x: 0.1, y: 0.8, threshold: 1.0 }],
          threshold_selection: [
            { x: -2.0, y: 0.6, threshold: -2.0 },
            { x: 1.5, y: 0.88, threshold: 1.5 },
          ],
        });
      }),
      getUpdateSourceTruthColumnApiV1SourcesTruthColumnPutMockHandler(async ({ request }) => {
        inFlightPuts += 1;
        maxConcurrentPuts = Math.max(maxConcurrentPuts, inFlightPuts);
        await Promise.resolve();
        const payload = await request.json();
        truthPuts.push(payload);
        inFlightPuts -= 1;
        return { status: 'updated', source_name: payload.source_name, truth_col: payload.truth_col ?? null };
      }),
      getPreviewScoredPairsApiV1PredictPairsGetMockHandler(() => buildPairsPreviewResponse([])),
      getScorePairChartApiV1ChartsScorePairPostMockHandler(async ({ request }) => {
        scoreBodies.push(await request.json());
        return buildChartResponse({ spec: { mark: 'bar', data: { values: [{ col: 'name', w: 3.0 }] } } });
      }),
    );

    const qc = createTestQueryClient();
    const invalidateSpy = vi.spyOn(qc, 'invalidateQueries');
    renderWithProviders(<AccuracyDashboard />, { queryClient: qc });

    await user.click(await screen.findByRole('tab', { name: 'PR & ROC Curves' }));
    expect(await screen.findByTestId('pr-curve-panel')).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('roc-curve-panel')).toBeInstanceOf(HTMLElement);
    expect(await screen.findByTestId('threshold-curve-panel')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByTestId('eval-mode-holdout-btn'));
    await waitFor(() => expect(curveModes).toContain('holdout'));

    const srcSelect = (await screen.findByLabelText('Ground-truth source')) as HTMLSelectElement;
    const colSelect = screen.getByLabelText('Ground-truth cluster column') as HTMLSelectElement;
    fireEvent.change(colSelect, { target: { value: 'cluster' } });
    await waitFor(() => {
      expect(truthPuts).toEqual([
        { source_name: 'alpha', truth_col: 'cluster' },
        { source_name: 'beta', truth_col: 'cluster' },
      ]);
      expect(maxConcurrentPuts).toBe(1);
      expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ['dashboard'] });
      expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ['charts'] });
    });

    fireEvent.change(srcSelect, { target: { value: 'alpha' } });
    await waitFor(() => expect(colSelect.value).toBe(''));

    await user.click(screen.getByRole('tab', { name: 'Bayesian Waterfall Breakdown' }));
    fireEvent.change(await screen.findByLabelText('Lookup left record ID'), { target: { value: '1' } });
    fireEvent.change(screen.getByLabelText('Lookup right record ID'), { target: { value: '1' } });
    await user.click(screen.getByRole('button', { name: 'Inspect Pair' }));
    await waitFor(() =>
      expect(scoreBodies.at(-1)).toMatchObject({ uid_l: '1', uid_r: '1', src_l: 'alpha', src_r: 'beta' }),
    );
  });
});

describe('AccuracyDashboard DSH-04 Error Analysis & DSH-07 Report Export', () => {
  beforeEach(resetDashboardEnv);

  it('mounts ModelDiffAndErrorsPanel and exports HTML/Markdown evaluation reports', async () => {
    const user = userEvent.setup();
    const reportQueries: Array<{
      model_version: string | null;
      evaluation_mode: string | null;
      destination_path: string | null;
      format: string | null;
    }> = [];
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    URL.createObjectURL = vi.fn(() => 'blob:eval-report');
    URL.revokeObjectURL = vi.fn();
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});

    server.use(
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() =>
        buildDashboardMetricsResponse({ precision: 0.92, recall: 0.89, f1: 0.905, labels_count: 15 }),
      ),
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([
          buildModelVersionSummary({ version: 'v2', applied: true }),
          buildModelVersionSummary({ version: 'v1', applied: false }),
        ]),
      ),
      http.get('*/api/v1/dashboard/errors', () =>
        HttpResponse.json({
          run_id: 'v2',
          total_errors: 1,
          errors: [
            {
              left_id: '10',
              right_id: '20',
              src_l: 'default',
              src_r: 'default',
              error_type: 'false_positive',
              match_weight: 3.4,
              ground_truth: false,
            },
          ],
        }),
      ),
      http.get('*/api/v1/dashboard/report', ({ request }) => {
        const sp = new URL(request.url).searchParams;
        reportQueries.push({
          model_version: sp.get('model_version'),
          evaluation_mode: sp.get('evaluation_mode'),
          destination_path: sp.get('destination_path'),
          format: sp.get('format'),
        });
        return HttpResponse.json({
          generated_at: '2026-11-26T00:00:00Z',
          project_name: 'proj_a',
          link_mode: 'dedupe_only',
          kpis: buildDashboardMetricsResponse({ f1: 0.905 }),
          cluster_metrics: {
            total_clusters: 10,
            singletons: 2,
            multi_record_clusters: 8,
            max_cluster_size: 4,
            size_histogram: {},
            suspicious_clusters: [],
            density_summary: { mean_density: 0.9, min_density: 0.5, max_density: 1.0 },
          },
          lineage: {
            standard: 'GUILD',
            uk_rap_standard: 'RAP',
            is_applied: true,
            threshold_weight: 2.4,
            threshold_probability: 0.84,
            settings_hash16: '0123456789abcdef',
            seed: 42,
            splink_version: '5.0.0',
            duckdb_version: '1.5.6',
          },
          markdown_report: '# FUSE Report\n',
          html_report: '<!DOCTYPE html><html><body><h1>FUSE Report</h1></body></html>',
        });
      }),
    );

    try {
      const { container } = renderWithProviders(<AccuracyDashboard />);
      await user.click(await screen.findByTestId('dashboard-errors-diff-tab'));
      expect(await screen.findByText('Model Version Parameter Diffs')).toBeInstanceOf(HTMLElement);
      expect(await screen.findByText('False Positive')).toBeInstanceOf(HTMLElement);
      expect(await axe(container)).toHaveNoViolations();

      await user.click(screen.getByTestId('export-eval-report-btn'));
      await waitFor(() => {
        expect(reportQueries[0]).toEqual({
          model_version: '1',
          evaluation_mode: null,
          destination_path: null,
          format: null,
        });
        expect(clickSpy).toHaveBeenCalledTimes(1);
      });

      isTauriSpy.mockReturnValue(true);
      saveDialogSpy.mockResolvedValue('C:/Exports/eval_holdout.md');
      await user.click(screen.getByTestId('eval-mode-holdout-btn'));
      fireEvent.change(screen.getByTestId('eval-report-format-select'), { target: { value: 'md' } });
      await user.click(screen.getByTestId('export-eval-report-btn'));

      await waitFor(() => {
        expect(saveDialogSpy).toHaveBeenCalledWith(
          expect.objectContaining({ defaultPath: 'fuse_evaluation_report_v1.md' }),
        );
        expect(reportQueries[1]).toEqual({
          model_version: '1',
          evaluation_mode: 'holdout',
          destination_path: 'C:/Exports/eval_holdout.md',
          format: 'md',
        });
        expect(clickSpy).toHaveBeenCalledTimes(1);
      });
    } finally {
      clickSpy.mockRestore();
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
    }
  });
});

describe('AccuracyDashboard HT badges, asymmetric CIs & Manski bounds', () => {
  beforeEach(resetDashboardEnv);

  it('shows bounded CI, HT Weighted badges, and unapplied threshold parity', async () => {
    const user = userEvent.setup();
    setProject('proj_parity', 2);
    server.use(
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() =>
        buildDashboardMetricsResponse({
          f1: 0.96,
          f1_ci95: 0.085,
          ci_95: { lower: 0.875, upper: 1.0, half_width: 0.085 },
          evaluation_source: 'holdout',
          labels_count: 200,
        }),
      ),
      getGetDashboardCurvesApiV1DashboardCurvesGetMockHandler(() =>
        buildDashboardCurvesResponse({
          precision_recall: [{ x: 0.8, y: 0.95, threshold: 1.0 }],
          roc: [{ x: 0.05, y: 0.8, threshold: 1.0 }],
        }),
      ),
      getGetChartSpecApiV1ChartsKindGetMockHandler(() =>
        buildChartResponse({
          spec: {
            mark: 'bar',
            data: { values: [{ splink_score_bin_low: -4, splink_score_bin_high: -2, count_rows: 10 }] },
            encoding: {
              x: { field: 'splink_score_bin_low', type: 'quantitative' },
              y: { field: 'count_rows', type: 'quantitative' },
            },
          },
        }),
      ),
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([
          buildModelVersionSummary({ version: 'v1', applied: true, threshold_weight: 2.4 }),
          buildModelVersionSummary({ version: 'v2', applied: false, threshold_weight: -1.5 }),
        ]),
      ),
    );

    renderWithProviders(<AccuracyDashboard />);
    const htBadge = await screen.findByTestId('ht-unbiased-badge');
    expect(htBadge).toBeInstanceOf(HTMLElement);
    expect(htBadge.textContent).toBe('HT Weighted');
    expect((await screen.findByTestId('ht-f1-ci95')).textContent).toBe('[0.875, 1.000] (approx. 95% CI)');
    expect((await screen.findByTestId('holdout-estimator-scope')).textContent).toContain('ratio estimates');
    expect(await screen.findByText('Current Threshold: -1.5')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('tab', { name: 'PR & ROC Curves' }));
    expect((await screen.findByTestId('pr-curve-panel')).textContent).toContain('HT Weighted');
    expect(screen.getByTestId('roc-curve-panel').textContent).toContain('HT Weighted');
  });
});

describe('AccuracyDashboard holdout standalone, asymmetric CIs & Manski bounds', () => {
  beforeEach(resetDashboardEnv);

  it('qualifies standalone holdout imports without sampling-design metadata as unweighted', async () => {
    setProject('proj_standalone_ho', 1);
    server.use(
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() =>
        buildDashboardMetricsResponse({
          evaluation_source: 'holdout',
          labels_count: 40,
          effective_sample_size: 40,
          f1: 0.88,
          precision: 0.9,
          recall: 0.86,
          f1_ci95: null,
          ci_95: null,
          round_history: [
            {
              round_id: 'r_aborted',
              round_number: 1,
              label_set_id: 'ls_1',
              is_holdout: true,
              status: 'aborted',
              model_in_version: 'v1',
              labeled_count: 10,
              started_at: '2026-01-01T00:00:00Z',
            },
            {
              round_id: 'r_empty',
              round_number: 2,
              label_set_id: 'ls_2',
              is_holdout: true,
              status: 'in_progress',
              model_in_version: 'v1',
              labeled_count: 0,
              started_at: '2026-01-02T00:00:00Z',
            },
          ],
        }),
      ),
    );

    renderWithProviders(<AccuracyDashboard />);
    const badge = await screen.findByTestId('ht-unbiased-badge');
    expect(badge.textContent).toBe('Holdout Sample (Unweighted)');
    const scope = (await screen.findByTestId('holdout-estimator-scope')).textContent ?? '';
    expect(scope).toContain('unit weights');
    expect(scope).toContain('unknown sampling scope');
  });

  it('renders asymmetric ci_95, holdout-stale-alert, response_rate, and Manski bounds with CIs', async () => {
    setProject('proj_holdout_h1_h4', 2);
    server.use(
      http.get('*/api/v1/dashboard/kpis', () =>
        HttpResponse.json({
          ...buildDashboardMetricsResponse({
            evaluation_source: 'holdout',
            labels_count: 8,
            f1: 0.8889,
            precision: 0.8,
            recall: 1.0,
            f1_ci95: null,
            ci_95: { lower: 0.3826, upper: 0.9139, half_width: 0.2657 },
          }),
          response_rate: 0.8,
          n_unsure: 2,
          holdout_stale: true,
          holdout_stale_reason:
            'Holdout sample is stale: blocking rules changed (holdout 11112222 vs model 99998888). Resample.',
        }),
      ),
    );
    const { container, unmount } = renderWithProviders(<AccuracyDashboard defaultEvalMode="holdout" />);
    expect((await screen.findByTestId('ht-f1-ci95')).textContent).toBe('[0.383, 0.914] (approx. 95% CI)');
    const staleAlert = await screen.findByTestId('holdout-stale-alert');
    expect(staleAlert).toBeInstanceOf(HTMLElement);
    expect(staleAlert.textContent).toContain('blocking rules changed');
    expect((await screen.findByTestId('holdout-response-rate')).textContent).toBe('Response rate: 80.0% (2 unsure)');
    expect(screen.queryByTestId('holdout-manski-bounds')).toBeNull();
    expect(await axe(container)).toHaveNoViolations();
    unmount();

    setProject('proj_holdout_manski_ci', 3);
    server.use(
      http.get('*/api/v1/dashboard/kpis', () =>
        HttpResponse.json({
          ...buildDashboardMetricsResponse({
            evaluation_source: 'holdout',
            labels_count: 18,
            f1: 0.84,
            precision: 0.8,
            recall: 0.884,
            f1_ci95: null,
            ci_95: { lower: 0.72, upper: 0.94, half_width: 0.11 },
          }),
          response_rate: 0.9,
          n_unsure: 2,
          f1_manski_lower: 0.65,
          f1_manski_upper: 0.92,
          precision_ci_95: { lower: 0.71, upper: 0.89, half_width: 0.09 },
          recall_ci_95: { lower: 0.42, upper: 1.0, half_width: 0.29 },
        }),
      ),
    );
    const manski = renderWithProviders(<AccuracyDashboard defaultEvalMode="holdout" />);
    expect((await screen.findByTestId('holdout-manski-bounds')).textContent).toBe(
      'Manski Unsure bounds: [0.650, 0.920]',
    );
    expect((await screen.findByTestId('ht-precision-ci95')).textContent).toBe('95% CI: [0.710, 0.890]');
    expect((await screen.findByTestId('ht-recall-ci95')).textContent).toBe('95% CI: [0.420, 1.000]');
    expect(await axe(manski.container)).toHaveNoViolations();
  });
});

describe('AccuracyDashboard eval modes, report export errors, and holdout empty state', () => {
  beforeEach(resetDashboardEnv);

  it('switches auto/training/holdout modes, renders holdout empty alert, and handles Tauri report cancel/error', async () => {
    const user = userEvent.setup();
    server.use(
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() =>
        buildDashboardMetricsResponse({ labels_count: 0, truth_col: null }),
      ),
      http.get('*/api/v1/dashboard/report', () => HttpResponse.json({ detail: 'Report failed' }, { status: 400 })),
    );

    useReviewStore.getState().setActiveRound('r1', 'ls1', ['src_a:::1:::src_b:::2'], 'training');
    renderWithProviders(<AccuracyDashboard />);
    const exportBtn = (await screen.findByTestId('export-eval-report-btn')) as HTMLButtonElement;
    await waitFor(() => expect(exportBtn.disabled).toBe(false), { timeout: 2000 });

    // Auto -> Training -> Holdout mode switching
    await user.click(screen.getByTestId('eval-mode-training-btn'));
    await user.click(screen.getByTestId('eval-mode-auto-btn'));
    await user.click(screen.getByTestId('eval-mode-holdout-btn'));
    expect(await screen.findByText(/Generate and annotate a 4-band holdout dataset in Review/i)).toBeInstanceOf(
      HTMLElement,
    );

    // Tauri save() returns null -> cancels export cleanly
    isTauriSpy.mockReturnValue(true);
    saveDialogSpy.mockResolvedValueOnce(null);
    await user.click(exportBtn);
    await waitFor(() => {
      expect(saveDialogSpy).toHaveBeenCalledTimes(1);
      expect(exportBtn.disabled).toBe(false);
    });

    // Tauri save() picks .html -> hits report endpoint 400 error path
    saveDialogSpy.mockResolvedValueOnce('C:/Exports/eval_report.html');
    await user.click(exportBtn);
    await waitFor(() => {
      expect(saveDialogSpy).toHaveBeenCalledTimes(2);
      expect(exportBtn.disabled).toBe(false);
    });

    // Non-Tauri markdown export error path
    isTauriSpy.mockReturnValue(false);
    fireEvent.change(screen.getByTestId('eval-report-format-select'), { target: { value: 'md' } });
    await user.click(exportBtn);
    await waitFor(() => expect(exportBtn.disabled).toBe(false));
  });
});
