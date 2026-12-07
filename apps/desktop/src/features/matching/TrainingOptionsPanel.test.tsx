import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithMantine, renderWithProviders } from '@/test/utils';
import { ApiError } from '@/api/client';
import { useUIStore } from '@/state/useUIStore';
import {
  DEFAULT_TRAINING_OPTIONS,
  DiagnosticsChartError,
  DiagnosticsChartsCard,
  PreflightFeasibilityAlert,
  TrainingOptionsPanel,
  type TrainingOptions,
} from './TrainingOptionsPanel';

vi.mock('@/charts/VegaChart', () => ({
  VegaChart: ({ title }: { title?: string }) => <div data-testid="mock-diag-chart">{title}</div>,
}));

describe('TrainingOptionsPanel, PreflightFeasibilityAlert & DiagnosticsChartError', () => {
  it('toggles panel, updates all training inputs/modes/switches, and resets defaults', async () => {
    const user = userEvent.setup();
    const onChange = vi.fn<(next: TrainingOptions) => void>();
    const { rerender } = renderWithMantine(
      <TrainingOptionsPanel value={DEFAULT_TRAINING_OPTIONS} onChange={onChange} defaultExpanded={false} />,
    );
    await user.click(screen.getByTestId('training-options-toggle'));
    expect(screen.getByTestId('training-options-toggle').getAttribute('aria-expanded')).toBe('true');

    await user.click(screen.getByRole('radio', { name: 'U Only' }));
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ kind: 'u' }));

    rerender(
      <TrainingOptionsPanel
        value={{
          ...DEFAULT_TRAINING_OPTIONS,
          kind: 'prior',
          fixUProbabilities: false,
          estimateWithoutTermFrequencies: false,
          deterministicMatchingRules: 'l.email = r.email',
        }}
        onChange={onChange}
        defaultExpanded
      />,
    );
    expect(screen.getByText(/Prior Only · Custom prior/i)).toBeInstanceOf(HTMLElement);

    fireEvent.change(screen.getByLabelText('Training rule override'), { target: { value: 'l.dob = r.dob' } });
    fireEvent.change(screen.getByLabelText('Deterministic matching rules'), { target: { value: 'l.a = r.a' } });
    fireEvent.click(screen.getByLabelText('Fix u probabilities during EM'));
    fireEvent.click(screen.getByLabelText('Estimate EM without term frequencies'));
    fireEvent.click(screen.getByLabelText('Materialize TF tables'));
    fireEvent.click(screen.getByRole('button', { name: 'Reset Defaults' }));
    expect(onChange).toHaveBeenLastCalledWith(DEFAULT_TRAINING_OPTIONS);
  });

  it('renders PreflightFeasibilityAlert and DiagnosticsChartError across problem & error shapes', () => {
    const { rerender } = renderWithMantine(
      <PreflightFeasibilityAlert
        info={{ isFeasible: true, warning: null, estimatedDiskBytes: 0, diskAvailableBytes: 0 }}
      />,
    );
    expect(screen.queryByRole('alert')).toBeNull();

    rerender(
      <PreflightFeasibilityAlert
        info={{ isFeasible: false, warning: null, estimatedDiskBytes: 2048, diskAvailableBytes: 1024 }}
      />,
    );
    expect(screen.getByText(/Estimated scoring output may exceed/i)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/Est\. Disk:/i)).toBeInstanceOf(HTMLElement);

    const apiErr = new ApiError(400, {
      status: 400,
      code: 'NO_MODEL',
      title: 'Missing model',
      detail: 'Train EM first',
      remediation: 'Run training stage.',
    });
    rerender(<DiagnosticsChartError error={apiErr} />);
    expect(screen.getByText('NO_MODEL: Train EM first')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Run training stage.')).toBeInstanceOf(HTMLElement);

    rerender(<DiagnosticsChartError error={new ApiError(500, { status: 500, title: 'ERR_TITLE' }, 'Boom')} />);
    expect(screen.getByText(/ERR_TITLE/)).toBeInstanceOf(HTMLElement);
    rerender(<DiagnosticsChartError error="plain failure" />);
    expect(screen.getByText('Failed to load diagnostics chart.')).toBeInstanceOf(HTMLElement);
  });
});

describe('DiagnosticsChartsCard: chart switching, TF column extraction & error fallback', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_diag', {
      id: 'p_diag',
      name: 'Diag',
      path: 'C:/p',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 0,
    });
  });
  afterEach(() => vi.restoreAllMocks());

  it('renders charts, extracts TF columns from comparisons, and surfaces chart API errors', async () => {
    const user = userEvent.setup();
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/comparisons', () =>
        HttpResponse.json([
          {
            output_column_name: 'first_name',
            comparison_levels: [{ tf_adjustment_column: 'first_name' }, { tf_adjustment: true }],
          },
          { column_name: 'city', tf_adjustment_column: 'city', comparison_levels: [] },
          { output_column_name: 'zip', term_frequency_adjustments: true, comparison_levels: [] },
        ]),
      ),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => HttpResponse.json({ sources: [] })),
      http.get('http://127.0.0.1:8001/api/v1/tables', () => HttpResponse.json([])),
      http.get('http://127.0.0.1:8001/api/v1/charts/:kind', ({ params }) => {
        if (params.kind === 'match_weights') {
          return HttpResponse.json({ kind: 'match_weights', spec: { data: { values: [{ x: 1 }] } } });
        }
        if (params.kind === 'tf_adjustment') return new HttpResponse(null, { status: 404 });
        return HttpResponse.json({ kind: String(params.kind), spec: { data: { values: [] } } });
      }),
    );

    renderWithProviders(<DiagnosticsChartsCard />);
    await waitFor(() => expect(screen.getByTestId('mock-diag-chart').textContent).toContain('match_weights'));

    await user.click(screen.getByRole('radio', { name: 'TF Adjustment' }));
    await waitFor(() => expect(screen.getByRole('alert')).toBeInstanceOf(HTMLElement));
    expect(screen.getByRole('textbox', { name: 'TF adjustment column' })).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('radio', { name: 'Unlinkables' }));
    await waitFor(() => expect(screen.getByText(/No unlinkables chart data/i)).toBeInstanceOf(HTMLElement));
  });
});
