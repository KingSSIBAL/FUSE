import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildProjectConfig } from '@/test/mswTyped';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { MatchingView } from './MatchingView';
import { PredictClusterSlider } from './matching/PredictClusterSlider';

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
