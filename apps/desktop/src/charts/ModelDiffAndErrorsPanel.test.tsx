import { describe, it, expect, beforeEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http } from 'msw';
import { server } from '@/test/setup';
import type { ScorePairRequest } from '@/api/generated/model';
import {
  buildBenchmarkErrorPair,
  buildBenchmarkErrorsResponse,
  buildChartResponse,
  buildModelComparisonResponse,
  buildModelVersionSummary,
  buildPagedModelsResponse,
  getCompareModelsApiV1DashboardCompareModelsGetMockHandler,
  getGetDashboardErrorsApiV1DashboardErrorsGetMockHandler,
  getListModelsApiV1TrainingModelsGetMockHandler,
  getScorePairChartApiV1ChartsScorePairPostMockHandler,
  typedProblemResponse,
} from '@/test/mswTyped';
import { renderWithProviders } from '@/test/utils';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { ModelDiffAndErrorsPanel } from './ModelDiffAndErrorsPanel';

const { embedSpy } = vi.hoisted(() => ({ embedSpy: vi.fn() }));
vi.mock('vega-embed', () => ({
  default: (el: unknown, spec: unknown, opts: unknown) => {
    embedSpy(el, spec, opts);
    return Promise.resolve({ finalize: vi.fn(), view: { resize: () => ({ runAsync: () => Promise.resolve() }) } });
  },
}));
vi.mock('vega', () => ({ loader: () => ({ sanitize: (uri: string) => Promise.resolve({ href: uri }) }) }));

function resetDiffEnv(): void {
  embedSpy.mockClear();
  useReviewStore.getState().resetReviewStore();
  useUIStore.getState().resetUIStore();
  useUIStore.getState().setSelectedProject('proj_diff', {
    id: 'proj_diff',
    name: 'Diff Project',
    path: 'C:/proj_diff',
    linkMode: 'dedupe_only',
    activeModelVersion: 2,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 10,
    totalRows: 100,
  });
}

describe('ModelDiffAndErrorsPanel parameter diffs & FP/FN waterfall inspection', () => {
  beforeEach(resetDiffEnv);

  it('renders m/u parameter diffs, filters changed levels, inspects FP/FN errors, and passes vitest-axe', async () => {
    const user = userEvent.setup();
    const scoreBodies: ScorePairRequest[] = [];
    server.use(
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([
          buildModelVersionSummary({ version: 'v2', applied: true }),
          buildModelVersionSummary({ version: 'v1', applied: false }),
        ]),
      ),
      getCompareModelsApiV1DashboardCompareModelsGetMockHandler(({ request }) => {
        const url = new URL(request.url);
        return buildModelComparisonResponse({
          left_version: url.searchParams.get('left_version') ?? 'v1',
          right_version: url.searchParams.get('right_version') ?? 'v2',
          metric_deltas: { f1: 0.12, precision: 0.08, recall: 0.15 },
          parameter_diffs: {
            probability_two_random_records_match: { left: 0.001, right: 0.002, delta: 0.001 },
            comparisons: [
              {
                column: 'first_name',
                levels: [
                  { label: 'Exact match', m_left: 0.8, m_right: 0.9, m_delta: 0.1, u_left: 0.05, u_right: 0.02, u_delta: -0.03, weight_delta: 1.49, changed: true },
                  { label: 'All other', m_left: 0.2, m_right: 0.2, m_delta: 0.0, u_left: 0.95, u_right: 0.95, u_delta: 0.0, weight_delta: 0.0, changed: false },
                ],
              },
            ],
          },
        });
      }),
      getGetDashboardErrorsApiV1DashboardErrorsGetMockHandler(() =>
        buildBenchmarkErrorsResponse(
          [
            buildBenchmarkErrorPair({ left_id: '10', right_id: '20', error_type: 'false_positive', match_weight: 3.1, ground_truth: false }),
            buildBenchmarkErrorPair({ left_id: '30', right_id: '40', error_type: 'false_negative', match_weight: -1.4, ground_truth: true }),
          ],
          { run_id: 'v2' },
        ),
      ),
      getScorePairChartApiV1ChartsScorePairPostMockHandler(async ({ request }) => {
        const body = await request.json();
        scoreBodies.push(body);
        return buildChartResponse({ spec: { mark: 'bar', data: { values: [{ col: 'first_name', w: 3.1 }] } } });
      }),
    );

    const { container } = renderWithProviders(<ModelDiffAndErrorsPanel />);

    expect(await screen.findByText('Exact match')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('All other')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('0.800 → 0.900')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('+0.100')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('0.050 → 0.020')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('-0.030')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('+1.5')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('+3.1')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('-1.4')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/F1: \+0\.120/i)).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByLabelText('Changed only'));
    expect(screen.getByText('Exact match')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('All other')).toBeNull();

    expect(screen.getByText('False Positive')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('False Negative')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByText('False Negatives'));
    expect(screen.queryByText('10')).toBeNull();
    expect(screen.getByText('30')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('button', { name: 'Inspect' }));
    await waitFor(() => expect(scoreBodies.at(-1)).toMatchObject({ uid_l: '30', uid_r: '40', model_version: 'v2' }));
    fireEvent.change(screen.getByLabelText('Right model version'), { target: { value: 'v1' } });
    await waitFor(() => expect(scoreBodies.at(-1)).toMatchObject({ uid_l: '30', uid_r: '40', model_version: 'v1' }));
    await waitFor(() => expect(embedSpy).toHaveBeenCalled());
  });

  it('passes evaluation_mode to GET /dashboard/errors, displays src_l:id, and forwards src_l/src_r', async () => {
    const user = userEvent.setup();
    const errorModes: Array<string | null> = [];
    const scoreBodies: ScorePairRequest[] = [];
    server.use(
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([buildModelVersionSummary({ version: 'v2', applied: true })]),
      ),
      getCompareModelsApiV1DashboardCompareModelsGetMockHandler(() =>
        buildModelComparisonResponse({ left_version: 'v2', right_version: 'v2' }),
      ),
      getGetDashboardErrorsApiV1DashboardErrorsGetMockHandler(({ request }) => {
        const mode = new URL(request.url).searchParams.get('evaluation_mode');
        errorModes.push(mode);
        return buildBenchmarkErrorsResponse(
          [
            mode === 'training'
              ? buildBenchmarkErrorPair({ left_id: '1', right_id: '1', src_l: 'alpha', src_r: 'beta', error_type: 'false_positive', match_weight: 2.8, ground_truth: false })
              : buildBenchmarkErrorPair({ left_id: '9', right_id: '10', src_l: 'default', src_r: 'default', error_type: 'false_negative', match_weight: -1.1, ground_truth: true }),
          ],
          { run_id: 'v2' },
        );
      }),
      getScorePairChartApiV1ChartsScorePairPostMockHandler(async ({ request }) => {
        scoreBodies.push(await request.json());
        return buildChartResponse({ spec: { mark: 'bar', data: { values: [{ col: 'first_name', w: 2.8 }] } } });
      }),
    );

    renderWithProviders(<ModelDiffAndErrorsPanel />);
    expect(await screen.findByText('9')).toBeInstanceOf(HTMLElement);
    expect(errorModes.at(-1)).toBe('auto');

    await user.click(screen.getByText('Training'));
    expect(await screen.findByText('alpha:1')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('beta:1')).toBeInstanceOf(HTMLElement);
    expect(errorModes.at(-1)).toBe('training');

    await user.click(screen.getByRole('button', { name: 'Inspect' }));
    await waitFor(() =>
      expect(scoreBodies.at(-1)).toMatchObject({ uid_l: '1', uid_r: '1', src_l: 'alpha', src_r: 'beta', model_version: 'v2' }),
    );
  });
});

describe('ModelDiffAndErrorsPanel blind holdout quarantine', () => {
  beforeEach(resetDiffEnv);

  it('quarantines error drill-down queries and Inspect lookup during active blind holdout', async () => {
    let errorsCalls = 0;
    let scoreCalls = 0;
    server.use(
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([buildModelVersionSummary({ version: 'v2', applied: true })]),
      ),
      getCompareModelsApiV1DashboardCompareModelsGetMockHandler(() =>
        buildModelComparisonResponse({ left_version: 'v2', right_version: 'v2' }),
      ),
      getGetDashboardErrorsApiV1DashboardErrorsGetMockHandler(() => {
        errorsCalls += 1;
        return buildBenchmarkErrorsResponse([buildBenchmarkErrorPair()], { run_id: 'v2' });
      }),
      getScorePairChartApiV1ChartsScorePairPostMockHandler(() => {
        scoreCalls += 1;
        return buildChartResponse();
      }),
    );

    act(() => {
      useReviewStore.getState().setActiveRound('r_ho', 'ls_ho', ['default:::10:::default:::20'], 'holdout');
    });

    renderWithProviders(<ModelDiffAndErrorsPanel />);
    expect(await screen.findByRole('status', { name: 'Error drill-down quarantined during blind holdout' })).toBeInstanceOf(
      HTMLElement,
    );
    expect(screen.queryByRole('button', { name: 'Inspect' })).toBeNull();
    expect(screen.queryByLabelText('Filter error pairs by type')).toBeNull();
    expect(errorsCalls).toBe(0);
    expect(scoreCalls).toBe(0);
  });

  it('quarantines error drill-down on 409 HOLDOUT_BLIND_LOCKED on cold app open without review store state', async () => {
    server.use(
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([buildModelVersionSummary({ version: 'v2', applied: true })]),
      ),
      getCompareModelsApiV1DashboardCompareModelsGetMockHandler(() =>
        buildModelComparisonResponse({ left_version: 'v2', right_version: 'v2' }),
      ),
      http.get('*/api/v1/dashboard/errors', () =>
        typedProblemResponse({
          status: 409,
          title: 'Conflict',
          code: 'HOLDOUT_BLIND_LOCKED',
          detail: 'Error drill-down is locked while a blind holdout round is in progress.',
        }),
      ),
    );

    renderWithProviders(<ModelDiffAndErrorsPanel />);
    expect(await screen.findByRole('status', { name: 'Error drill-down quarantined during blind holdout' })).toBeInstanceOf(
      HTMLElement,
    );
    expect(screen.queryByRole('alert')).toBeNull();
    expect(screen.queryByLabelText('Filter error pairs by type')).toBeNull();
  });

  it('formats tiny m/u/prior (<1e-3) with scientific/6-decimal precision, normalizes -0, and aligns deltaBadgeColor (#38)', async () => {
    server.use(
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([
          buildModelVersionSummary({ version: 'v2', applied: true }),
          buildModelVersionSummary({ version: 'v1', applied: false }),
        ]),
      ),
      getCompareModelsApiV1DashboardCompareModelsGetMockHandler(() =>
        buildModelComparisonResponse({
          left_version: 'v1',
          right_version: 'v2',
          metric_deltas: { f1: -0.0001 },
          parameter_diffs: {
            probability_two_random_records_match: { left: 1e-7, right: 3e-7, delta: -0 },
            comparisons: [
              {
                column: 'ssn',
                levels: [
                  { label: 'Exact SSN', m_left: 0.99, m_right: 0.99, m_delta: 0, u_left: 0.0004, u_right: 1e-6, u_delta: -0.000399, weight_delta: 8.64, changed: true },
                ],
              },
            ],
          },
        }),
      ),
      getGetDashboardErrorsApiV1DashboardErrorsGetMockHandler(() => buildBenchmarkErrorsResponse([])),
    );

    renderWithProviders(<ModelDiffAndErrorsPanel />);
    expect(await screen.findByText('Exact SSN')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('0.000400 → 1.00e-6')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('-0.000399')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/Prior λ: 1\.00e-7 → 3\.00e-7 \(0\.000000\)/)).toBeInstanceOf(HTMLElement);
    expect(document.body.textContent ?? '').not.toContain('-0.000000');

    const f1Badge = screen.getByText('F1: 0.000').closest('.mantine-Badge-root');
    expect(f1Badge?.getAttribute('style') ?? f1Badge?.className ?? '').not.toContain('orange');
  });
});

describe('ModelDiffAndErrorsPanel virtualization', () => {
  beforeEach(resetDiffEnv);

  it('virtualizes large parameter diff and error pair tables instead of mounting every row', async () => {
    const manyComparisons = Array.from({ length: 40 }, (_, idx) => ({
      column: `col_${String(idx + 1)}`,
      levels: [
        { label: 'Exact', m_left: 0.8, m_right: 0.9, m_delta: 0.1, u_left: 0.05, u_right: 0.04, u_delta: -0.01, weight_delta: 0.5, changed: true },
        { label: 'Else', m_left: 0.2, m_right: 0.1, m_delta: -0.1, u_left: 0.95, u_right: 0.96, u_delta: 0.01, weight_delta: -0.5, changed: true },
      ],
    }));
    const manyErrors = Array.from({ length: 90 }, (_, idx) =>
      buildBenchmarkErrorPair({
        left_id: `L_${String(idx + 1)}`,
        right_id: `R_${String(idx + 1)}`,
        error_type: idx % 2 === 0 ? 'false_positive' : 'false_negative',
        match_weight: 1.5,
      }),
    );
    server.use(
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([
          buildModelVersionSummary({ version: 'v2', applied: true }),
          buildModelVersionSummary({ version: 'v1', applied: false }),
        ]),
      ),
      getCompareModelsApiV1DashboardCompareModelsGetMockHandler(() =>
        buildModelComparisonResponse({
          left_version: 'v1',
          right_version: 'v2',
          parameter_diffs: { comparisons: manyComparisons },
        }),
      ),
      getGetDashboardErrorsApiV1DashboardErrorsGetMockHandler(() =>
        buildBenchmarkErrorsResponse(manyErrors, { run_id: 'v2' }),
      ),
    );
    renderWithProviders(<ModelDiffAndErrorsPanel />);
    const col1Cells = await screen.findAllByText('col_1');
    expect(col1Cells.length).toBeGreaterThanOrEqual(1);
    expect(await screen.findByText('L_1')).toBeInstanceOf(HTMLElement);
    const paramRegion = screen.getByRole('region', { name: 'Model parameter differences' });
    const errRegion = screen.getByRole('region', { name: 'False positive and false negative error pairs' });
    expect(paramRegion.querySelectorAll('tbody tr').length).toBeLessThan(40);
    expect(errRegion.querySelectorAll('tbody tr').length).toBeLessThan(40);
  });
});
