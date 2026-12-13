import { describe, expect, it, vi } from 'vitest';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { renderWithMantine } from '@/test/utils';
import {
  BayesMonotonicityAlert,
  LttZoneBadge,
  OasisMetricsReadout,
  RoundSamplingOptions,
} from './ReviewDiagnosticControls';
import {
  classifyLttZone,
  findActiveModelVersion,
  findPairProbabilityFromPreview,
  parseBayesFactorMonotonicity,
  parseBetaCalibrationStatus,
  parseCleanlabExcludedCount,
  parseLttThresholds,
  parseScorePairProbability,
} from './reviewDiagnostics';

describe('reviewDiagnostics runtime parsers', () => {
  it('parses Bayes-factor monotonicity warnings, Beta calibration, Cleanlab count, and LTT thresholds', () => {
    const metrics = {
      cleanlab_excluded_count: 4,
      beta_calibration: { a: 1.15, b: 0.92, c: -0.08, eta: 0.03, ece_before: 0.08, ece_after: 0.02 },
      bayes_factor_monotonicity: {
        is_monotonic: false,
        warning_count: 1,
        warnings: [
          {
            comparison: 'first_name',
            higher_level_index: 2,
            higher_level_label: 'Exact match',
            higher_log2_bf: 2.1,
            lower_level_index: 1,
            lower_level_label: 'Jaro-Winkler >= 0.88',
            lower_log2_bf: 3.4,
            message: 'Exact match (2.10) < Jaro-Winkler >= 0.88 (3.40)',
          },
        ],
      },
      ltt_thresholds: { tau_lo: 0.15, tau_hi: 0.85 },
    };

    const mono = parseBayesFactorMonotonicity(metrics);
    expect(mono?.isMonotonic).toBe(false);
    expect(mono?.warningCount).toBe(1);
    expect(mono?.warnings[0]?.comparison).toBe('first_name');

    const beta = parseBetaCalibrationStatus(metrics);
    expect(beta?.a).toBe(1.15);
    expect(beta?.eceAfter).toBe(0.02);

    expect(parseCleanlabExcludedCount(metrics)).toBe(4);
    expect(parseCleanlabExcludedCount(null)).toBe(0);

    const lttFromModel = parseLttThresholds({ activeModelMetrics: metrics });
    expect(lttFromModel).toEqual({ tauLo: 0.15, tauHi: 0.85, source: 'model' });

    const lttFromConfig = parseLttThresholds({
      config: { ltt: { enabled: true, lower_threshold: 0.2, upper_threshold: 0.8 } },
      activeModelMetrics: metrics,
    });
    expect(lttFromConfig).toEqual({ tauLo: 0.2, tauHi: 0.8, source: 'config' });

    expect(classifyLttZone(0.9, { tauLo: 0.2, tauHi: 0.8 })).toBe('auto_accept');
    expect(classifyLttZone(0.5, { tauLo: 0.2, tauHi: 0.8 })).toBe('clerical');
    expect(classifyLttZone(0.1, { tauLo: 0.2, tauHi: 0.8 })).toBe('auto_reject');

    expect(
      parseLttThresholds({
        config: { ltt: { enabled: false, lower_threshold: 0.2, upper_threshold: 0.8 } },
        activeModelMetrics: metrics,
      }),
    ).toBeNull();
    expect(
      parseLttThresholds({
        config: { ltt: { certified: false, lower_threshold: 0.2, upper_threshold: 0.8 } },
        activeModelMetrics: metrics,
      }),
    ).toBeNull();
  });

  it('resolves active model and pair probability including multi-source prefixes and score-pair fallback', () => {
    const active = findActiveModelVersion(
      [
        { version: 'v1', kind: 'em', applied: false, created_at: '2026-01-01T00:00:00Z' },
        { version: 'v2', kind: 'em', applied: true, created_at: '2026-01-02T00:00:00Z' },
      ],
      '2',
    );
    expect(active?.version).toBe('v2');

    const rows = [
      {
        join_key_l: '20',
        join_key_r: '10',
        source_dataset_l: 'erp',
        source_dataset_r: 'crm',
        match_weight: 2.5,
        match_probability: 0.72,
        calibrated_probability: 0.91,
      },
    ];
    expect(findPairProbabilityFromPreview(rows, { uid_l: '10', uid_r: '20', src_l: 'crm', src_r: 'erp' }, false)).toBe(
      0.72,
    );
    expect(findPairProbabilityFromPreview(rows, { uid_l: '10', uid_r: '20', src_l: 'crm', src_r: 'erp' }, true)).toBe(
      0.91,
    );

    const prefixedRows = [
      {
        join_key_l: 'crm:101',
        join_key_r: 'erp:202',
        source_dataset_l: 'norm_crm',
        source_dataset_r: 'src_erp',
        match_weight: 1.5,
        match_probability: 0.64,
      },
    ];
    expect(
      findPairProbabilityFromPreview(prefixedRows, { uid_l: '101', uid_r: '202', src_l: 'crm', src_r: 'erp' }, false),
    ).toBe(0.64);
    expect(parseScorePairProbability({ match_probability: 0.42, calibrated_probability: 0.88 }, false)).toBe(0.42);
    expect(parseScorePairProbability({ match_probability: 0.42, calibrated_probability: 0.88 }, true)).toBe(0.88);
  });
});

describe('ReviewDiagnosticControls UI & accessibility', () => {
  it('renders OasisMetricsReadout for both active sample and plug-in estimates without axe violations', async () => {
    const { container, rerender } = renderWithMantine(
      <OasisMetricsReadout
        metrics={{ precision: 0.91, recall: 0.84, f1: 0.874, sample_size: 42, population_size: 1200 }}
      />,
    );
    expect(screen.getByTestId('oasis-sample-badge').textContent).toContain('Active Labeled Sample');
    expect(screen.getByTestId('oasis-metrics-readout').textContent).toContain('0.874');
    expect(screen.getByTestId('oasis-metrics-readout').textContent).toContain('42 / 1,200');
    expect(await axe(container)).toHaveNoViolations();

    rerender(
      <OasisMetricsReadout
        metrics={{ precision: 0.8, recall: 0.75, f1: 0.774, sample_size: 0, population_size: 500 }}
      />,
    );
    expect(screen.getByTestId('oasis-sample-badge').textContent).toContain('sample_size = 0');
    expect(await axe(container)).toHaveNoViolations();
  });

  it('renders LTT 3-zone badges with Okabe-Ito colors and hides when blind/scores hidden', async () => {
    const ltt = { tauLo: 0.2, tauHi: 0.8, source: 'config' as const };
    const { container, rerender } = renderWithMantine(
      <LttZoneBadge probability={0.92} ltt={ltt} scoresVisible={true} />,
    );
    expect(screen.getByTestId('ltt-pair-zone-badge').textContent).toContain('Auto-Accept (92.0%)');
    expect(screen.getByTestId('ltt-pair-zone-badge').className).not.toMatch(/\bbg-red|\btext-red/);
    expect(await axe(container)).toHaveNoViolations();

    rerender(<LttZoneBadge probability={0.55} ltt={ltt} scoresVisible={true} />);
    expect(screen.getByTestId('ltt-pair-zone-badge').textContent).toContain('Clerical (55.0%)');

    rerender(<LttZoneBadge probability={0.12} ltt={ltt} scoresVisible={true} />);
    expect(screen.getByTestId('ltt-pair-zone-badge').textContent).toContain('Auto-Reject (12.0%)');
    expect(screen.getByTestId('ltt-pair-zone-badge').className).not.toMatch(/\bbg-red|\btext-red/);

    rerender(<LttZoneBadge probability={0.92} ltt={ltt} scoresVisible={false} />);
    expect(screen.queryByTestId('ltt-pair-zone-badge')).toBeNull();
  });

  it('renders BayesMonotonicityAlert and RoundSamplingOptions interactively', async () => {
    const user = userEvent.setup();
    const onStrat = vi.fn();
    const onLttFilter = vi.fn();
    const { container } = renderWithMantine(
      <div>
        <BayesMonotonicityAlert
          monotonicity={{
            isMonotonic: false,
            warningCount: 1,
            warnings: [
              {
                comparison: 'surname',
                higherLevelIndex: 2,
                higherLevelLabel: 'Exact',
                higherLog2Bf: 1.5,
                lowerLevelIndex: 1,
                lowerLevelLabel: 'Fuzzy',
                lowerLog2Bf: 2.8,
                message: 'Exact (1.50) < Fuzzy (2.80)',
              },
            ],
          }}
        />
        <RoundSamplingOptions
          samplingStrategy="cte"
          onSamplingStrategyChange={onStrat}
          lttClericalOnly={false}
          onLttClericalOnlyChange={onLttFilter}
          certifiedLtt={{ tauLo: 0.2, tauHi: 0.85, source: 'config' }}
        />
      </div>,
    );

    const alert = screen.getByTestId('bayes-monotonicity-warning');
    expect(alert.getAttribute('role')).toBe('alert');
    expect(alert.textContent).toContain('surname');
    expect(alert.textContent).toContain('Exact (1.50) < Fuzzy (2.80)');

    await user.click(screen.getByTestId('oasis-sampling-switch'));
    expect(onStrat).toHaveBeenCalledWith('oasis');

    await user.click(screen.getByTestId('ltt-clerical-only-switch'));
    expect(onLttFilter).toHaveBeenCalledWith(true);

    expect(await axe(container)).toHaveNoViolations();
  });
});
