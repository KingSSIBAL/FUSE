import { describe, expect, it } from 'vitest';
import type {
  LttThresholdsResponse,
  ModelVersionSummary,
  ScoredPairPreviewItem,
} from '@/api/generated/model';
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

function makeSessionLtt(overrides: Partial<LttThresholdsResponse> = {}): LttThresholdsResponse {
  return {
    model_version: 'v1',
    certified: true,
    sample_count: 100,
    tau_lo: 0.2,
    tau_hi: 0.8,
    alpha: 0.05,
    alpha_fdr: 0.05,
    alpha_fnr: 0.05,
    delta: 0.05,
    persisted: true,
    ...overrides,
  };
}

function makeModel(overrides: { version?: string; applied?: boolean } = {}): ModelVersionSummary {
  return {
    version: overrides.version ?? 'v1',
    kind: 'em',
    applied: overrides.applied ?? false,
    created_at: '2026-06-01T00:00:00Z',
  };
}

function makePreviewRow(overrides: Partial<ScoredPairPreviewItem> = {}): ScoredPairPreviewItem {
  return {
    join_key_l: '1',
    join_key_r: '2',
    match_weight: 1.0,
    match_probability: 0.6,
    ...overrides,
  };
}

describe('parseBayesFactorMonotonicity', () => {
  it('returns null for non-records or missing monotonicity block', () => {
    expect(parseBayesFactorMonotonicity(null)).toBeNull();
    expect(parseBayesFactorMonotonicity([])).toBeNull();
    expect(parseBayesFactorMonotonicity('bad')).toBeNull();
    expect(parseBayesFactorMonotonicity({ bayes_factor_monotonicity: null })).toBeNull();
    expect(parseBayesFactorMonotonicity({ bayes_factor_monotonicity: [] })).toBeNull();
  });

  it('trims warning strings, rejects whitespace-only fields, filters non-record items, and builds fallback messages', () => {
    const res = parseBayesFactorMonotonicity({
      bayes_factor_monotonicity: {
        is_monotonic: false,
        warning_count: 2.9,
        warnings: [
          null,
          'ignored',
          [],
          {
            comparison: '  email  ',
            higher_level_index: 2,
            higher_level_label: '  Exact  ',
            higher_log2_bf: 1.25,
            lower_level_index: 1,
            lower_level_label: '  Domain  ',
            lower_log2_bf: 2.5,
            message: '   ',
          },
          {
            comparison: '   ',
            higher_level_label: '',
            lower_level_label: '  ',
            higher_log2_bf: Number.NaN,
            lower_log2_bf: 2.0,
            message: '  custom msg  ',
          },
          {
            comparison: 'dob',
            higher_level_label: 'Exact',
            lower_level_label: 'Year',
          },
        ],
      },
    });

    expect(res).toEqual({
      isMonotonic: false,
      warningCount: 2,
      warnings: [
        {
          comparison: 'email',
          higherLevelIndex: 2,
          higherLevelLabel: 'Exact',
          higherLog2Bf: 1.25,
          lowerLevelIndex: 1,
          lowerLevelLabel: 'Domain',
          lowerLog2Bf: 2.5,
          message: 'Exact (1.25) < Domain (2.50)',
        },
        {
          comparison: 'unknown',
          higherLevelIndex: null,
          higherLevelLabel: 'higher level',
          higherLog2Bf: null,
          lowerLevelIndex: null,
          lowerLevelLabel: 'lower level',
          lowerLog2Bf: 2.0,
          message: 'custom msg',
        },
        {
          comparison: 'dob',
          higherLevelIndex: null,
          higherLevelLabel: 'Exact',
          higherLog2Bf: null,
          lowerLevelIndex: null,
          lowerLevelLabel: 'Year',
          lowerLog2Bf: null,
          message: 'Exact inverted relative to Year',
        },
      ],
    });
  });

  it('handles non-array warnings, rawCount boundary (0 vs negative), and explicit vs inferred is_monotonic', () => {
    // Non-array warnings + omitted is_monotonic -> empty warnings, warningCount 0, monotonic true
    expect(
      parseBayesFactorMonotonicity({
        bayes_factor_monotonicity: { warnings: 'not-an-array' },
      }),
    ).toEqual({ isMonotonic: true, warningCount: 0, warnings: [] });

    // warning_count = 0 is respected even when warnings array is non-empty,
    // and inferred isMonotonic is false because warnings.length > 0
    const zeroCountWithWarning = parseBayesFactorMonotonicity({
      bayes_factor_monotonicity: {
        warning_count: 0,
        warnings: [{ comparison: 'name' }],
      },
    });
    expect(zeroCountWithWarning?.warningCount).toBe(0);
    expect(zeroCountWithWarning?.isMonotonic).toBe(false);

    // Negative warning_count falls back to warnings.length
    const negCount = parseBayesFactorMonotonicity({
      bayes_factor_monotonicity: {
        warning_count: -1,
        warnings: [{ comparison: 'name' }, { comparison: 'zip' }],
      },
    });
    expect(negCount?.warningCount).toBe(2);
    expect(negCount?.isMonotonic).toBe(false);

    // Positive warning_count with empty warnings infers isMonotonic = false
    const posCountNoWarnings = parseBayesFactorMonotonicity({
      bayes_factor_monotonicity: { warning_count: 1, warnings: [] },
    });
    expect(posCountNoWarnings?.warningCount).toBe(1);
    expect(posCountNoWarnings?.isMonotonic).toBe(false);

    // Explicit boolean is_monotonic overrides inferred value in both directions
    expect(
      parseBayesFactorMonotonicity({
        bayes_factor_monotonicity: { is_monotonic: true, warning_count: 2, warnings: [] },
      })?.isMonotonic,
    ).toBe(true);
    expect(
      parseBayesFactorMonotonicity({
        bayes_factor_monotonicity: { is_monotonic: false, warning_count: 0, warnings: [] },
      })?.isMonotonic,
    ).toBe(false);
  });
});

describe('parseBetaCalibrationStatus and parseCleanlabExcludedCount', () => {
  it('parses valid beta calibration parameters and rejects incomplete or non-finite values', () => {
    expect(parseBetaCalibrationStatus(null)).toBeNull();
    expect(parseBetaCalibrationStatus({ beta_calibration: null })).toBeNull();
    expect(parseBetaCalibrationStatus({ beta_calibration: { a: 1, b: Number.NaN, c: 0 } })).toBeNull();
    expect(parseBetaCalibrationStatus({ beta_calibration: { a: 1, b: 1, c: Number.POSITIVE_INFINITY } })).toBeNull();

    expect(
      parseBetaCalibrationStatus({
        beta_calibration: {
          a: 1.2,
          b: 0.8,
          c: -0.1,
          eta: 0.02,
          ece_before: 0.08,
          ece_after: 0.02,
          sample_count: 42,
        },
      }),
    ).toEqual({
      a: 1.2,
      b: 0.8,
      c: -0.1,
      eta: 0.02,
      eceBefore: 0.08,
      eceAfter: 0.02,
      sampleCount: 42,
    });
  });

  it('truncates positive cleanlab exclusion counts and returns 0 for non-positive or invalid values', () => {
    expect(parseCleanlabExcludedCount(null)).toBe(0);
    expect(parseCleanlabExcludedCount({ cleanlab_excluded_count: 0 })).toBe(0);
    expect(parseCleanlabExcludedCount({ cleanlab_excluded_count: -3 })).toBe(0);
    expect(parseCleanlabExcludedCount({ cleanlab_excluded_count: Number.NaN })).toBe(0);
    expect(parseCleanlabExcludedCount({ cleanlab_excluded_count: 1 })).toBe(1);
    expect(parseCleanlabExcludedCount({ cleanlab_excluded_count: 3.9 })).toBe(3);
  });
});

describe('parseLttThresholds and classifyLttZone', () => {
  it('validates threshold boundaries (0 <= tauLo <= tauHi <= 1) and resolves source precedence', () => {
    // Exact boundary values 0, 1, and tauLo === tauHi are valid
    expect(parseLttThresholds({ sessionLtt: makeSessionLtt({ tau_lo: 0, tau_hi: 1 }) })).toEqual({
      tauLo: 0,
      tauHi: 1,
      source: 'session',
    });
    expect(parseLttThresholds({ sessionLtt: makeSessionLtt({ tau_lo: 0.5, tau_hi: 0.5 }) })).toEqual({
      tauLo: 0.5,
      tauHi: 0.5,
      source: 'session',
    });

    // Out-of-range pairs are rejected
    expect(parseLttThresholds({ sessionLtt: makeSessionLtt({ tau_lo: -0.01, tau_hi: 0.5 }) })).toBeNull();
    expect(parseLttThresholds({ sessionLtt: makeSessionLtt({ tau_lo: 0.2, tau_hi: 1.01 }) })).toBeNull();
    expect(parseLttThresholds({ sessionLtt: makeSessionLtt({ tau_lo: 0.7, tau_hi: 0.6 }) })).toBeNull();
    expect(parseLttThresholds({ sessionLtt: makeSessionLtt({ tau_lo: Number.NaN, tau_hi: 0.8 }) })).toBeNull();

    // Uncertified session or certified session with invalid pair falls through to config
    expect(
      parseLttThresholds({
        sessionLtt: makeSessionLtt({ certified: false, tau_lo: 0.1, tau_hi: 0.9 }),
        config: { ltt: { enabled: true, lower_threshold: 0.25, upper_threshold: 0.75 } },
      }),
    ).toEqual({ tauLo: 0.25, tauHi: 0.75, source: 'config' });

    expect(
      parseLttThresholds({
        sessionLtt: makeSessionLtt({ certified: true, tau_lo: -1, tau_hi: 2 }),
        config: { ltt: { tau_lo: 0.3, tau_hi: 0.7 } },
      }),
    ).toEqual({ tauLo: 0.3, tauHi: 0.7, source: 'config' });

    // Disabled or uncertified config explicitly blocks model fallback
    expect(
      parseLttThresholds({
        config: { ltt: { enabled: false, lower_threshold: 0.2, upper_threshold: 0.8 } },
        activeModelMetrics: { ltt_thresholds: { tau_lo: 0.2, tau_hi: 0.8 } },
      }),
    ).toBeNull();
    expect(
      parseLttThresholds({
        config: { ltt: { certified: false, lower_threshold: 0.2, upper_threshold: 0.8 } },
        activeModelMetrics: { ltt_thresholds: { tau_lo: 0.2, tau_hi: 0.8 } },
      }),
    ).toBeNull();

    // Config with invalid pair falls through to model metrics
    expect(
      parseLttThresholds({
        config: { ltt: { enabled: true } },
        activeModelMetrics: { ltt_thresholds: { tau_lo: 0.15, tau_hi: 0.85 } },
      }),
    ).toEqual({ tauLo: 0.15, tauHi: 0.85, source: 'model' });

    // Model metrics with invalid pair returns null
    expect(
      parseLttThresholds({
        activeModelMetrics: { ltt_thresholds: { tau_lo: 0.9, tau_hi: 0.1 } },
      }),
    ).toBeNull();
  });

  it('classifies auto_accept, auto_reject, and clerical zones with inclusive boundary thresholds', () => {
    const ltt = { tauLo: 0.2, tauHi: 0.8 };
    expect(classifyLttZone(0.8, ltt)).toBe('auto_accept');
    expect(classifyLttZone(0.95, ltt)).toBe('auto_accept');
    expect(classifyLttZone(0.2, ltt)).toBe('auto_reject');
    expect(classifyLttZone(0.05, ltt)).toBe('auto_reject');
    expect(classifyLttZone(0.5, ltt)).toBe('clerical');
    expect(classifyLttZone(0.5, { tauLo: 0.5, tauHi: 0.5 })).toBe('auto_accept');
  });
});

describe('findActiveModelVersion', () => {
  it('handles invalid/empty arrays, normalized version match, applied fallback, and first-item fallback', () => {
    expect(findActiveModelVersion(null as unknown as ModelVersionSummary[])).toBeNull();
    expect(findActiveModelVersion([])).toBeNull();

    const m1 = makeModel({ version: 'v1', applied: false });
    const m2 = makeModel({ version: 'v2', applied: true });
    const m3 = makeModel({ version: 'v3', applied: false });

    // Matches normalized version even when another model is applied
    expect(findActiveModelVersion([m1, m2, m3], '3')).toBe(m3);
    // Unmatched activeModelVer falls back to applied model
    expect(findActiveModelVersion([m1, m2, m3], 'v99')).toBe(m2);
    // Omitted activeModelVer selects applied model
    expect(findActiveModelVersion([m1, m2, m3])).toBe(m2);
    // When none is applied, falls back to first item
    expect(findActiveModelVersion([m1, m3])).toBe(m1);
  });
});

describe('parseScorePairProbability and findPairProbabilityFromPreview', () => {
  it('parses score-pair probability honoring preferCalibrated and fallback to raw probability', () => {
    expect(parseScorePairProbability(null, true)).toBeNull();
    expect(parseScorePairProbability({ calibrated_probability: 0.91, match_probability: 0.55 }, true)).toBe(0.91);
    expect(parseScorePairProbability({ calibrated_probability: null, match_probability: 0.55 }, true)).toBe(0.55);
    expect(parseScorePairProbability({ calibrated_probability: 0.91, match_probability: 0.55 }, false)).toBe(0.55);
    expect(parseScorePairProbability({ calibrated_probability: null, match_probability: Number.NaN }, true)).toBeNull();
  });

  it('matches forward and reversed pairs, normalizes repeated prefixes, strips source prefixes, and checks source boundaries', () => {
    // Forward match with repeated norm_/src_/input_ prefixes and mixed casing/whitespace
    expect(
      findPairProbabilityFromPreview(
        [makePreviewRow({ join_key_l: 'crm:10', join_key_r: 'erp:20', source_dataset_l: '  NORM_SRC_CRM  ', source_dataset_r: 'input_erp', match_probability: 0.71 })],
        { uid_l: '10', uid_r: '20', src_l: 'crm', src_r: 'erp' },
        false,
      ),
    ).toBe(0.71);

    // Anchor check on prefix regex: mid-string src_ must NOT be stripped
    expect(
      findPairProbabilityFromPreview(
        [makePreviewRow({ join_key_l: '10', join_key_r: '20', source_dataset_l: 'my_src_crm', source_dataset_r: 'erp', match_probability: 0.71 })],
        { uid_l: '10', uid_r: '20', src_l: 'my_crm', src_r: 'erp' },
        false,
      ),
    ).toBeNull();

    // Empty normalized source (e.g. 'norm_') normalizes to 'default' wildcard and matches concrete pairSrc
    expect(
      findPairProbabilityFromPreview(
        [makePreviewRow({ join_key_l: 'crm:10', join_key_r: '20', source_dataset_l: 'norm_', source_dataset_r: null, match_probability: 0.64 })],
        { uid_l: '10', uid_r: '20', src_l: 'crm', src_r: 'erp' },
        false,
      ),
    ).toBe(0.64);

    // Leading colon ':10' (idx === 0) must NOT strip prefix
    expect(
      findPairProbabilityFromPreview(
        [makePreviewRow({ join_key_l: ':10', join_key_r: '20', match_probability: 0.5 })],
        { uid_l: '10', uid_r: '20' },
        false,
      ),
    ).toBeNull();

    // Mismatched colon prefix with concrete source must NOT strip
    expect(
      findPairProbabilityFromPreview(
        [makePreviewRow({ join_key_l: 'other:10', join_key_r: '20', source_dataset_l: 'crm', source_dataset_r: 'erp', match_probability: 0.5 })],
        { uid_l: '10', uid_r: '20', src_l: 'crm', src_r: 'erp' },
        false,
      ),
    ).toBeNull();

    // Exact raw UID match succeeds even when stripSrcPrefix would differ across concrete vs default source
    expect(
      findPairProbabilityFromPreview(
        [makePreviewRow({ join_key_l: 'other:10', join_key_r: '20', source_dataset_l: 'crm', source_dataset_r: 'erp', match_probability: 0.83 })],
        { uid_l: 'other:10', uid_r: '20', src_l: undefined, src_r: 'erp' },
        false,
      ),
    ).toBe(0.83);

    // Conflicting non-default sources must NOT match
    expect(
      findPairProbabilityFromPreview(
        [makePreviewRow({ join_key_l: '10', join_key_r: '20', source_dataset_l: 'crm', source_dataset_r: 'erp', match_probability: 0.8 })],
        { uid_l: '10', uid_r: '20', src_l: 'billing', src_r: 'erp' },
        false,
      ),
    ).toBeNull();

    // Reversed pair match + partial matches must NOT match
    expect(
      findPairProbabilityFromPreview(
        [
          makePreviewRow({ join_key_l: '10', join_key_r: '999', match_probability: 0.1 }),
          makePreviewRow({ join_key_l: '999', join_key_r: '20', match_probability: 0.2 }),
          makePreviewRow({ join_key_l: '20', join_key_r: '999', match_probability: 0.3 }),
          makePreviewRow({ join_key_l: '999', join_key_r: '10', match_probability: 0.4 }),
          makePreviewRow({ join_key_l: '20', join_key_r: '10', match_probability: Number.NaN }),
          makePreviewRow({ join_key_l: '20', join_key_r: '10', match_probability: 0.77, calibrated_probability: 0.92 }),
        ],
        { uid_l: '10', uid_r: '20' },
        false,
      ),
    ).toBe(0.77);

    // Calibrated preference with fallback when calibrated_probability is null
    expect(
      findPairProbabilityFromPreview(
        [makePreviewRow({ join_key_l: '20', join_key_r: '10', match_probability: 0.77, calibrated_probability: 0.92 })],
        { uid_l: '10', uid_r: '20' },
        true,
      ),
    ).toBe(0.92);
    expect(
      findPairProbabilityFromPreview(
        [makePreviewRow({ join_key_l: '10', join_key_r: '20', match_probability: 0.44, calibrated_probability: null })],
        { uid_l: '10', uid_r: '20' },
        true,
      ),
    ).toBe(0.44);
  });
});

describe('findPairProbabilityFromPreview dedupe_only colon ID guard (F-037)', () => {
  it('does not collide colon-containing record IDs in dedupe_only or concrete-vs-default matching (F-037)', () => {
    // dedupe_only colon-containing IDs must NOT collide across distinct prefixes or unprefixed IDs (F-037)
    expect(
      findPairProbabilityFromPreview(
        [
          makePreviewRow({
            join_key_l: 'orgA:100',
            join_key_r: 'orgB:200',
            source_dataset_l: null,
            source_dataset_r: null,
            match_probability: 0.95,
          }),
          makePreviewRow({
            join_key_l: 'deptX:100',
            join_key_r: 'deptY:200',
            source_dataset_l: null,
            source_dataset_r: null,
            match_probability: 0.12,
          }),
        ],
        { uid_l: 'deptX:100', uid_r: 'deptY:200' },
        false,
      ),
    ).toBe(0.12);

    expect(
      findPairProbabilityFromPreview(
        [
          makePreviewRow({
            join_key_l: 'orgA:100',
            join_key_r: '200',
            source_dataset_l: 'default',
            source_dataset_r: 'default',
            match_probability: 0.88,
          }),
        ],
        { uid_l: '100', uid_r: '200', src_l: 'default', src_r: 'default' },
        false,
      ),
    ).toBeNull();

    // Concrete rowSrc + default pairSrc must NOT strip mismatched colon prefix from pairUid
    expect(
      findPairProbabilityFromPreview(
        [
          makePreviewRow({
            join_key_l: 'crm:10',
            join_key_r: '20',
            source_dataset_l: 'crm',
            source_dataset_r: 'erp',
            match_probability: 0.66,
          }),
        ],
        { uid_l: 'other:10', uid_r: '20', src_l: undefined, src_r: 'erp' },
        false,
      ),
    ).toBeNull();
  });
});
