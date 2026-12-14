import type {
  LttThresholdsResponse,
  ModelVersionSummary,
  ScoredPairPreviewItem,
} from '@/api/generated/model';
import { normalizeModelVer } from '@/lib/format';

export interface BayesMonotonicityWarning {
  comparison: string;
  higherLevelIndex: number | null;
  higherLevelLabel: string;
  higherLog2Bf: number | null;
  lowerLevelIndex: number | null;
  lowerLevelLabel: string;
  lowerLog2Bf: number | null;
  message: string;
}

export interface BayesFactorMonotonicityState {
  isMonotonic: boolean;
  warningCount: number;
  warnings: BayesMonotonicityWarning[];
}

export interface BetaCalibrationStatus {
  a: number;
  b: number;
  c: number;
  eta: number | null;
  eceBefore: number | null;
  eceAfter: number | null;
  sampleCount: number | null;
}

export interface CertifiedLttThresholds {
  tauLo: number;
  tauHi: number;
  source: 'config' | 'model' | 'session';
}

export type LttZone = 'auto_accept' | 'clerical' | 'auto_reject';

function isPlainRecord(val: unknown): val is Record<string, unknown> {
  return typeof val === 'object' && val !== null && !Array.isArray(val);
}

function finiteNum(val: unknown): number | null {
  return typeof val === 'number' && Number.isFinite(val) ? val : null;
}

function nonEmptyStr(val: unknown): string | null {
  if (typeof val !== 'string') return null;
  const trimmed = val.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function parseWarningItem(raw: unknown): BayesMonotonicityWarning | null {
  if (!isPlainRecord(raw)) return null;
  const comparison = nonEmptyStr(raw['comparison']) ?? 'unknown';
  const higherLabel = nonEmptyStr(raw['higher_level_label']) ?? 'higher level';
  const lowerLabel = nonEmptyStr(raw['lower_level_label']) ?? 'lower level';
  const hiBf = finiteNum(raw['higher_log2_bf']);
  const loBf = finiteNum(raw['lower_log2_bf']);
  const fallbackMsg =
    hiBf !== null && loBf !== null
      ? `${higherLabel} (${hiBf.toFixed(2)}) < ${lowerLabel} (${loBf.toFixed(2)})`
      : `${higherLabel} inverted relative to ${lowerLabel}`;
  return {
    comparison,
    higherLevelIndex: finiteNum(raw['higher_level_index']),
    higherLevelLabel: higherLabel,
    higherLog2Bf: hiBf,
    lowerLevelIndex: finiteNum(raw['lower_level_index']),
    lowerLevelLabel: lowerLabel,
    lowerLog2Bf: loBf,
    message: nonEmptyStr(raw['message']) ?? fallbackMsg,
  };
}

export function parseBayesFactorMonotonicity(metrics: unknown): BayesFactorMonotonicityState | null {
  if (!isPlainRecord(metrics)) return null;
  const raw = metrics['bayes_factor_monotonicity'];
  if (!isPlainRecord(raw)) return null;
  const warnings: BayesMonotonicityWarning[] = [];
  if (Array.isArray(raw['warnings'])) {
    for (const entry of raw['warnings']) {
      const parsed = parseWarningItem(entry);
      if (parsed !== null) warnings.push(parsed);
    }
  }
  const rawCount = finiteNum(raw['warning_count']);
  const warningCount = rawCount !== null && rawCount >= 0 ? Math.trunc(rawCount) : warnings.length;
  const isMonotonic =
    typeof raw['is_monotonic'] === 'boolean' ? raw['is_monotonic'] : warningCount === 0 && warnings.length === 0;
  return {
    isMonotonic,
    warningCount,
    warnings,
  };
}

export function parseBetaCalibrationStatus(metrics: unknown): BetaCalibrationStatus | null {
  if (!isPlainRecord(metrics)) return null;
  const raw = metrics['beta_calibration'];
  if (!isPlainRecord(raw)) return null;
  const a = finiteNum(raw['a']);
  const b = finiteNum(raw['b']);
  const c = finiteNum(raw['c']);
  if (a === null || b === null || c === null) return null;
  return {
    a,
    b,
    c,
    eta: finiteNum(raw['eta']),
    eceBefore: finiteNum(raw['ece_before']),
    eceAfter: finiteNum(raw['ece_after']),
    sampleCount: finiteNum(raw['sample_count']),
  };
}

export function parseCleanlabExcludedCount(metrics: unknown): number {
  if (!isPlainRecord(metrics)) return 0;
  const count = finiteNum(metrics['cleanlab_excluded_count']);
  return count !== null && count >= 1 ? Math.trunc(count) : 0;
}

function validThresholdPair(lo: unknown, hi: unknown): { tauLo: number; tauHi: number } | null {
  const tauLo = finiteNum(lo);
  const tauHi = finiteNum(hi);
  if (tauLo === null || tauHi === null) return null;
  if (tauLo < 0 || tauHi > 1 || tauLo > tauHi) return null;
  return { tauLo, tauHi };
}

export function parseLttThresholds(sources: {
  config?: unknown;
  activeModelMetrics?: unknown;
  sessionLtt?: LttThresholdsResponse | null | undefined;
}): CertifiedLttThresholds | null {
  const { config, activeModelMetrics, sessionLtt } = sources;
  if (sessionLtt?.certified) {
    const pair = validThresholdPair(sessionLtt.tau_lo, sessionLtt.tau_hi);
    if (pair) return { ...pair, source: 'session' };
  }
  if (isPlainRecord(config) && isPlainRecord(config['ltt'])) {
    const cfgLtt = config['ltt'];
    if (cfgLtt['enabled'] === false || cfgLtt['certified'] === false) {
      return null;
    }
    const pair = validThresholdPair(
      cfgLtt['lower_threshold'] ?? cfgLtt['tau_lo'],
      cfgLtt['upper_threshold'] ?? cfgLtt['tau_hi'],
    );
    if (pair) return { ...pair, source: 'config' };
  }
  if (isPlainRecord(activeModelMetrics) && isPlainRecord(activeModelMetrics['ltt_thresholds'])) {
    const modelLtt = activeModelMetrics['ltt_thresholds'];
    const pair = validThresholdPair(modelLtt['tau_lo'], modelLtt['tau_hi']);
    if (pair) return { ...pair, source: 'model' };
  }
  return null;
}

export function classifyLttZone(
  probability: number,
  ltt: Pick<CertifiedLttThresholds, 'tauLo' | 'tauHi'>,
): LttZone {
  if (probability >= ltt.tauHi) return 'auto_accept';
  if (probability <= ltt.tauLo) return 'auto_reject';
  return 'clerical';
}

export function findActiveModelVersion(
  models: readonly ModelVersionSummary[],
  activeModelVer?: string | null,
): ModelVersionSummary | null {
  const list = models;
  if (!Array.isArray(models)) return null;
  if (activeModelVer) {
    const norm = normalizeModelVer(activeModelVer);
    const matched = list.find((m) => normalizeModelVer(m.version) === norm);
    if (matched) return matched;
  }
  return list.find((m) => Boolean(m.applied)) ?? list[0] ?? null;
}

function normSrc(src: string | null | undefined): string {
  const s = (src ?? '')
    .trim()
    .toLowerCase()
    .replace(/^(?:norm_|src_|input_)+/, '');
  return s === '' ? 'default' : s;
}

function stripSrcPrefix(uid: string, src: string, peerSrc?: string): string {
  const idx = uid.indexOf(':');
  if (idx <= 0) return uid;
  const prefix = normSrc(uid.slice(0, idx));
  if (src !== 'default') return prefix === src ? uid.slice(idx + 1) : uid;
  return peerSrc !== undefined && peerSrc !== 'default' && prefix === peerSrc ? uid.slice(idx + 1) : uid;
}

function sameEndpoint(
  rowUid: string | number,
  rowSrc: string | null | undefined,
  pairUid: string,
  pairSrc: string | undefined,
): boolean {
  const rSrc = normSrc(rowSrc);
  const pSrc = normSrc(pairSrc);
  if (rSrc !== 'default' && pSrc !== 'default' && rSrc !== pSrc) return false;
  const rawRow = String(rowUid);
  return rawRow === pairUid || stripSrcPrefix(rawRow, rSrc, pSrc) === stripSrcPrefix(pairUid, pSrc, rSrc);
}

export function parseScorePairProbability(raw: unknown, preferCalibrated: boolean): number | null {
  if (!isPlainRecord(raw)) return null;
  if (preferCalibrated) {
    const cal = finiteNum(raw['calibrated_probability']);
    if (cal !== null) return cal;
  }
  return finiteNum(raw['match_probability']);
}

export function findPairProbabilityFromPreview(
  rows: readonly ScoredPairPreviewItem[],
  pair: { uid_l: string; uid_r: string; src_l?: string | undefined; src_r?: string | undefined },
  preferCalibrated: boolean,
): number | null {
  for (const row of rows) {
    const fwd =
      sameEndpoint(row.join_key_l, row.source_dataset_l, pair.uid_l, pair.src_l) &&
      sameEndpoint(row.join_key_r, row.source_dataset_r, pair.uid_r, pair.src_r);
    const rev =
      sameEndpoint(row.join_key_l, row.source_dataset_l, pair.uid_r, pair.src_r) &&
      sameEndpoint(row.join_key_r, row.source_dataset_r, pair.uid_l, pair.src_l);
    if (!fwd && !rev) continue;
    if (preferCalibrated) {
      const calProb = finiteNum(row.calibrated_probability);
      if (calProb !== null) return calProb;
    }
    const rawProb = finiteNum(row.match_probability);
    if (rawProb !== null) return rawProb;
  }
  return null;
}
