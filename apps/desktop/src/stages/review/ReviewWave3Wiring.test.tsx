import { beforeEach, describe, expect, it } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { CalibrationAndLttPanel } from '@/features/review/CalibrationAndLttPanel';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { ReviewView } from '../ReviewView';

function seedReviewWave3Project(): void {
  useUIStore.getState().resetUIStore();
  useReviewStore.getState().resetReviewStore();
  useUIStore.getState().setSelectedProject('proj_w3', {
    id: 'proj_w3',
    name: 'Wave 3 Review Project',
    path: 'C:/proj_w3',
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: false,
    labelCount: 25,
  });
  useUIStore.getState().setActiveStage('review', 'queue');
}

describe('Wave 3 OASIS sampling, LTT filter & Cleanlab retrain wiring', () => {
  beforeEach(() => {
    seedReviewWave3Project();
  });

  it('sends opt-in OASIS sampling and LTT clerical filter on Start Review Round and renders OASIS metrics', async () => {
    const user = userEvent.setup();
    const roundBodies: Array<Record<string, unknown>> = [];
    let created = false;

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json({
          name: 'Wave 3 Review Project',
          ltt: { enabled: true, lower_threshold: 0.2, upper_threshold: 0.8, alpha: 0.05 },
        }),
      ),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v1', kind: 'em', applied: true, metrics: {} }] }),
      ),
      http.get('*/api/v1/review/label-sets', () => HttpResponse.json([{ id: 'ls_human', kind: 'human' }])),
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json(
          created
            ? [
                {
                  id: 'rnd_oasis_1',
                  label_set_id: 'ls_human',
                  model_in_version: 'v1',
                  status: 'in_progress',
                  current_index: 0,
                  labeled_count: 0,
                  record_ids: ['default:1:default:2'],
                  started_at: '2026-06-01T00:00:00Z',
                  oasis_metrics: {
                    precision: 0.92,
                    recall: 0.88,
                    f1: 0.9,
                    sample_size: 24,
                    population_size: 500,
                  },
                },
              ]
            : [],
        ),
      ),
      http.post('*/api/v1/review/rounds', async ({ request }) => {
        roundBodies.push((await request.json()) as Record<string, unknown>);
        created = true;
        return HttpResponse.json({
          id: 'rnd_oasis_1',
          label_set_id: 'ls_human',
          model_in_version: 'v1',
          status: 'in_progress',
          record_ids: ['default:1:default:2'],
          started_at: '2026-06-01T00:00:00Z',
        });
      }),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({
          ticket_id: 'tkt_o1',
          nonce: '0123456789abcdef0123456789abcdef',
          url: '/api/v1/review/tool/tkt_o1',
        }),
      ),
    );

    renderWithProviders(<ReviewView />);

    await user.click(await screen.findByTestId('oasis-sampling-switch'));
    await user.click(await screen.findByTestId('ltt-clerical-only-switch'));
    await user.click(screen.getByTestId('start-review-round-btn'));

    await waitFor(() => {
      expect(roundBodies).toEqual([
        { label_set_id: 'ls_human', sampling_strategy: 'oasis', ltt_clerical_only: true },
      ]);
    });

    await user.click(screen.getByRole('tab', { name: 'Review Rounds' }));
    const oasisBox = await screen.findByTestId('oasis-metrics-readout');
    expect(oasisBox.textContent).toContain('0.900');
    expect(screen.getByTestId('oasis-sample-badge').textContent).toContain('Active Labeled Sample');
  });
});

describe('Wave 3 Cleanlab exclusion & Bayes-factor monotonicity wiring', () => {
  beforeEach(() => {
    seedReviewWave3Project();
  });

  it('sends exclude_suspected_mislabels=true on retrain and renders OASIS plug-in + Cleanlab + Bayes warnings', async () => {
    const user = userEvent.setup();
    const retrainUrls: string[] = [];

    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            {
              version: 'v1',
              kind: 'em',
              applied: true,
              metrics: {
                cleanlab_excluded_count: 3,
                bayes_factor_monotonicity: {
                  is_monotonic: false,
                  warning_count: 1,
                  warnings: [
                    {
                      comparison: 'email',
                      higher_level_index: 2,
                      higher_level_label: 'Exact',
                      higher_log2_bf: 3.1,
                      lower_level_index: 1,
                      lower_level_label: 'Domain',
                      lower_log2_bf: 4.5,
                      message: 'Exact (3.10) < Domain (4.50)',
                    },
                  ],
                },
              },
            },
          ],
        }),
      ),
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'rnd_done',
            label_set_id: 'ls_human',
            model_in_version: 'v1',
            status: 'ready_to_retrain',
            current_index: 1,
            labeled_count: 1,
            record_ids: ['default:1:default:2'],
            started_at: '2026-06-01T00:00:00Z',
            oasis_metrics: {
              precision: 0.78,
              recall: 0.74,
              f1: 0.76,
              sample_size: 0,
              population_size: 400,
            },
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.85, labels_count: 1 })),
      http.post('*/api/v1/review/rounds/:id/retrain', ({ request }) => {
        retrainUrls.push(request.url);
        return HttpResponse.json({ job_id: 'job_cleanlab_rt' });
      }),
      http.get('*/api/v1/jobs/job_cleanlab_rt', () => HttpResponse.json({ status: 'done' })),
    );

    const { container } = renderWithProviders(<ReviewView />);

    expect((await screen.findByTestId('oasis-sample-badge')).textContent).toContain('sample_size = 0');
    expect(screen.getByTestId('cleanlab-excluded-badge').textContent).toContain('3');
    expect(screen.getByTestId('bayes-monotonicity-warning').textContent).toContain('email');
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByTestId('exclude-cleanlab-retrain-switch'));
    await user.click(screen.getByTestId('retrain-round-btn'));

    await waitFor(() => {
      expect(retrainUrls.some((u) => u.includes('exclude_suspected_mislabels=true'))).toBe(true);
    });
  });
});

describe('Wave 3 LTT 3-zone badges & CalibrationAndLttPanel persisted state', () => {
  beforeEach(() => {
    seedReviewWave3Project();
  });

  it('displays LTT 3-zone badges across all zones, Beta preview calibration toggle, and hides in Blind Mode', async () => {
    const user = userEvent.setup();

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json({
          name: 'Wave 3 Review Project',
          ltt: { enabled: true, lower_threshold: 0.25, upper_threshold: 0.75, alpha: 0.05 },
        }),
      ),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            {
              version: 'v1',
              kind: 'em',
              applied: true,
              metrics: {
                beta_calibration: { a: 1.2, b: 0.9, c: -0.05, eta: 0.02, ece_before: 0.07, ece_after: 0.02 },
              },
            },
          ],
        }),
      ),
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'rnd_ltt_zones',
            label_set_id: 'ls_human',
            model_in_version: 'v1',
            status: 'in_progress',
            current_index: 0,
            labeled_count: 0,
            record_ids: ['default:1:default:2', 'default:3:default:4', 'default:5:default:6'],
            started_at: '2026-06-01T00:00:00Z',
          },
        ]),
      ),
      http.get('*/api/v1/predict/pairs', ({ request }) => {
        const useBeta = new URL(request.url).searchParams.get('use_beta_calibration') === 'true';
        return HttpResponse.json({
          model_version: 'v1',
          rows: [
            {
              join_key_l: '1',
              join_key_r: '2',
              match_weight: 1.1,
              match_probability: 0.55,
              calibrated_probability: useBeta ? 0.91 : null,
            },
            { join_key_l: '3', join_key_r: '4', match_weight: -3.0, match_probability: 0.12 },
            { join_key_l: '5', join_key_r: '6', match_weight: 4.0, match_probability: 0.89 },
          ],
          total: 3,
          offset: 0,
          limit: 200,
        });
      }),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({
          ticket_id: 'tkt_z',
          nonce: '0123456789abcdef0123456789abcdef',
          url: '/api/v1/review/tool/tkt_z',
        }),
      ),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.put('*/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ status: 'ok' })),
    );

    renderWithProviders(<ReviewView />);

    expect(await screen.findByTestId('beta-calibration-active-badge')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByTestId('ltt-pair-zone-badge')).toBeNull();

    await user.click(screen.getByTestId('toggle-blind-scores-btn'));
    expect((await screen.findByTestId('ltt-pair-zone-badge')).textContent).toContain('Clerical (55.0%)');

    await user.click(screen.getByTestId('apply-beta-preview-switch'));
    await waitFor(() => {
      expect(screen.getByTestId('ltt-pair-zone-badge').textContent).toContain('Auto-Accept (91.0%)');
    });

    await user.click(screen.getByTestId('decision-next-btn'));
    await waitFor(() => {
      expect(screen.getByTestId('ltt-pair-zone-badge').textContent).toContain('Auto-Reject (12.0%)');
    });
    expect(screen.getByTestId('ltt-pair-zone-badge').className).not.toMatch(/\bbg-red|\btext-red/);

    await user.click(screen.getByTestId('toggle-blind-scores-btn'));
    expect(screen.queryByTestId('ltt-pair-zone-badge')).toBeNull();
  });
});

describe('Wave 3 CalibrationAndLttPanel persisted state', () => {
  beforeEach(() => {
    seedReviewWave3Project();
  });

  it('surfaces persisted Beta calibration, Cleanlab exclusion count, and Bayes warnings in CalibrationAndLttPanel', async () => {
    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            {
              version: 'v1',
              kind: 'em',
              applied: true,
              metrics: {
                cleanlab_excluded_count: 5,
                beta_calibration: { a: 1.05, b: 0.98, c: -0.02, eta: 0.01, ece_before: 0.06, ece_after: 0.015 },
                bayes_factor_monotonicity: {
                  is_monotonic: false,
                  warning_count: 1,
                  warnings: [
                    {
                      comparison: 'dob',
                      higher_level_index: 2,
                      higher_level_label: 'Exact',
                      higher_log2_bf: 2.0,
                      lower_level_index: 1,
                      lower_level_label: 'Year match',
                      lower_log2_bf: 2.9,
                      message: 'Exact (2.00) < Year match (2.90)',
                    },
                  ],
                },
              },
            },
          ],
        }),
      ),
    );

    const { container } = renderWithProviders(<CalibrationAndLttPanel />);
    expect(await screen.findByTestId('beta-calibration-active-badge')).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('cleanlab-excluded-badge').textContent).toContain('5');
    expect(screen.getByTestId('bayes-monotonicity-warning').textContent).toContain('dob');
    expect(await axe(container)).toHaveNoViolations();
  });
});
