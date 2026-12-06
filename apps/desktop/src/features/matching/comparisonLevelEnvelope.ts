import type { ComparisonConfig, ComparisonLevel } from '@/api/generated/model';
import { asStr } from '@/lib/format';
import {
  buildSentinelNullSql,
  calcBayesWeight,
  clampProb,
  type ComparisonLevelItem,
  isNonStringColumnType,
  isValidProb,
  mkLevel,
} from './comparisonLevelBuilders';

type RawLevelRecord = ComparisonLevel | Record<string, unknown>;

function readField(lvl: RawLevelRecord, key: string): unknown {
  return (lvl as Record<string, unknown>)[key];
}

export function mapRawLevel(lvl: RawLevelRecord, idx: number): ComparisonLevelItem {
  const sql = asStr(readField(lvl, 'sql_condition'), 'ELSE');
  const rawM = readField(lvl, 'm_probability');
  const rawU = readField(lvl, 'u_probability');
  const m = isValidProb(rawM) ? clampProb(rawM) : 0;
  const u = isValidProb(rawU) ? clampProb(rawU) : 0;
  const tfCol = asStr(readField(lvl, 'tf_adjustment_column') ?? readField(lvl, 'tfAdjustmentColumn'), '') || undefined;
  const rawWeight = readField(lvl, 'match_weight');
  const rawTfWeight = readField(lvl, 'tf_adjustment_weight');
  const rawTfMinU = readField(lvl, 'tf_minimum_u_value');
  return {
    id: asStr(readField(lvl, 'id'), `lvl_${idx}_${Math.random().toString(36).slice(2, 6)}`),
    label: asStr(readField(lvl, 'label_for_charts') ?? readField(lvl, 'label'), `Level ${idx + 1}`),
    sqlCondition: sql,
    mProbability: m,
    uProbability: u,
    matchWeight: typeof rawWeight === 'number' && Number.isFinite(rawWeight) ? rawWeight : calcBayesWeight(m, u),
    isSentinelHoisted: Boolean(readField(lvl, 'is_null_level')),
    isTerminalElse: sql.trim().toUpperCase() === 'ELSE',
    tfAdjustment: Boolean(tfCol) || Boolean(readField(lvl, 'tf_adjustment') ?? readField(lvl, 'tfAdjustment')),
    tfAdjustmentColumn: tfCol,
    disableTfExactMatchDetection: Boolean(
      readField(lvl, 'disable_tf_exact_match_detection') ?? readField(lvl, 'disableTfExactMatchDetection'),
    ),
    fixMProbability: isValidProb(rawM) && Boolean(readField(lvl, 'fix_m_probability')),
    fixUProbability: isValidProb(rawU) && Boolean(readField(lvl, 'fix_u_probability')),
    tfAdjustmentWeight: typeof rawTfWeight === 'number' && Number.isFinite(rawTfWeight) ? rawTfWeight : undefined,
    tfMinimumUValue: typeof rawTfMinU === 'number' && Number.isFinite(rawTfMinU) ? rawTfMinU : undefined,
  };
}

function normalizeLevelSql(sqlStr: string): string {
  const clean = sqlStr.trim();
  if (clean.toUpperCase() === 'ELSE') return 'ELSE';
  const rewrite = (seg: string) =>
    seg
      .replace(/\b([lr])\."((?:""|[^"])+)"/gi, (_, s: string, n: string) => `"${n}_${s.toLowerCase()}"`)
      .replace(/\b([lr])\.([a-zA-Z_][a-zA-Z0-9_]*)\b/gi, (_, s: string, n: string) => `"${n}_${s.toLowerCase()}"`);
  return clean
    .split(/('(?:''|[^'])*')/g)
    .map((part, i) => (i % 2 === 1 ? part : rewrite(part)))
    .join('');
}

export function inferTfColumnFromSql(sqlCondition: string): string | undefined {
  const norm = normalizeLevelSql(sqlCondition).trim();
  const m =
    /^\(*\s*(?:"((?:""|[^"])+)_([lr])"|([a-zA-Z_][a-zA-Z0-9_]*)_([lr]))\s*=\s*(?:"((?:""|[^"])+)_([lr])"|([a-zA-Z_][a-zA-Z0-9_]*)_([lr]))\s*\)*$/i.exec(
      norm,
    );
  if (!m) return undefined;
  const col1 = (m[1] ? m[1].replace(/""/g, '"') : m[3]) ?? '';
  const side1 = (m[2] ?? m[4] ?? '').toLowerCase();
  const col2 = (m[5] ? m[5].replace(/""/g, '"') : m[7]) ?? '';
  const side2 = (m[6] ?? m[8] ?? '').toLowerCase();
  return col1 && col2 && col1.toLowerCase() === col2.toLowerCase() && side1 !== side2 ? col1 : undefined;
}

export function isExactComparisonLevel(col: string, sqlCondition: string): boolean {
  const esc = col.replace(/"/g, '""').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const exactRe = new RegExp(
    `^\\(*\\s*(?:"?${esc}_l"?\\s*=\\s*"?${esc}_r"?|"?${esc}_r"?\\s*=\\s*"?${esc}_l"?)\\s*\\)*$`,
    'i',
  );
  return exactRe.test(normalizeLevelSql(sqlCondition).trim());
}

function hasFuzzySentinel(sql: string, fn?: string): boolean {
  if (!fn) return false;
  if (fn.toLowerCase() === 'jaccard') {
    return !/\bjaccard\s*\([^)]*\)\s*=\s*-100\b/i.test(sql) && /\blength\s*\(/i.test(sql);
  }
  const re = new RegExp(`\\b${fn}\\s*\\(`, 'gi');
  for (let m = re.exec(sql); m; m = re.exec(sql)) {
    let depth = 1;
    let i = m.index + m[0].length;
    let quote = '';
    for (; i < sql.length && depth > 0; i++) {
      const ch = sql[i];
      if (quote) {
        if (ch === quote) quote = '';
      } else if (ch === "'" || ch === '"') {
        quote = ch;
      } else if (ch === '(') {
        depth++;
      } else if (ch === ')') {
        depth--;
      }
    }
    if (depth === 0 && /^\s*=\s*-100\b/.test(sql.slice(i))) return true;
  }
  return false;
}

function extractHaversinePartnerCol(col: string, levels: ComparisonLevelItem[]): string | undefined {
  const normCol = col.toLowerCase();
  for (const l of levels) {
    if (l.isSentinelHoisted || l.isTerminalElse || !/\basin\s*\(/i.test(l.sqlCondition)) continue;
    const re = /"((?:""|[^"])+)_[lr]"/gi;
    for (let m = re.exec(l.sqlCondition); m; m = re.exec(l.sqlCondition)) {
      const cand = (m[1] ?? '').replace(/""/g, '"');
      if (cand && cand.toLowerCase() !== normCol) return cand;
    }
  }
  return undefined;
}

export function ensureValidLevelEnvelope(
  col: string,
  levels: ComparisonLevelItem[],
  columnType?: string,
): ComparisonLevelItem[] {
  if (levels.length === 0) return levels;
  const isElse = (l: ComparisonLevelItem) => l.isTerminalElse || l.sqlCondition.trim().toUpperCase() === 'ELSE';
  let list: ComparisonLevelItem[] = levels.map((l) => ({
    ...l,
    sqlCondition: isElse(l) ? 'ELSE' : normalizeLevelSql(l.sqlCondition),
    fixMProbability: !l.isSentinelHoisted && isValidProb(l.mProbability) && Boolean(l.fixMProbability),
    fixUProbability: !l.isSentinelHoisted && isValidProb(l.uProbability) && Boolean(l.fixUProbability),
  }));
  const nullIdx = list.findIndex((l) => l.isSentinelHoisted);
  if (nullIdx > 0) {
    const [n] = list.splice(nullIdx, 1);
    if (n) list.unshift(n);
  } else if (nullIdx === -1) {
    list.unshift(mkLevel('Null', buildSentinelNullSql(col), { isSentinelHoisted: true }));
  }
  if (!list.some((l) => !l.isSentinelHoisted && !isElse(l))) {
    const eIdx = list.findIndex(isElse);
    const quoted = col.replace(/"/g, '""');
    const exact = mkLevel('Exact match', `"${quoted}_l" = "${quoted}_r"`, { tfAdjustment: true });
    if (eIdx !== -1) list.splice(eIdx, 0, exact);
    else list.push(exact);
  }
  const esc = col.replace(/"/g, '""').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const fuzzyRe = new RegExp(
    `\\b(jaro_winkler_similarity|jaro_similarity|damerau_levenshtein|levenshtein|jaccard)\\s*\\(` +
      `\\s*(?:(CAST)\\s*\\(\\s*|[a-z_][a-z0-9_]*\\s*\\(\\s*)*"?${esc}_[lr]"?(?:\\s+AS\\s+(?:VARCHAR|TEXT))?`,
    'i',
  );
  const fuzzyMatch = list
    .filter((l) => !l.isSentinelHoisted && !isElse(l))
    .map((l) => l.sqlCondition.match(fuzzyRe))
    .find(Boolean);
  const fuzzyFn = fuzzyMatch?.[1]?.toLowerCase();
  const useCast = isNonStringColumnType(columnType) || Boolean(fuzzyMatch?.[2]);
  const haversinePartner = extractHaversinePartnerCol(col, list);
  const expectedNullSql = buildSentinelNullSql(col, fuzzyFn, useCast, haversinePartner);
  const plainNullRe = new RegExp(
    `^\\(*\\s*"?${esc}_[lr]"?\\s+IS\\s+NULL\\s+OR\\s+"?${esc}_[lr]"?\\s+IS\\s+NULL\\s*\\)*$`,
    'i',
  );
  const jaccardNullRe = new RegExp(
    `^\\(*\\s*"?${esc}_[lr]"?\\s+IS\\s+NULL\\s+OR\\s+"?${esc}_[lr]"?\\s+IS\\s+NULL\\s+OR\\s+` +
      `length\\s*\\([^)]+\\)\\s*=\\s*0\\s+OR\\s+length\\s*\\([^)]+\\)\\s*=\\s*0\\s*\\)*$`,
    'i',
  );
  const distNullRe = new RegExp(
    `^\\(\\s*"?${esc}_[lr]"?\\s+IS\\s+NULL\\s+OR\\s+"?${esc}_[lr]"?\\s+IS\\s+NULL\\s*\\)\\s+OR\\s+` +
      `\\(\\s*"?(?:""|[^"])+_[lr]"?\\s+IS\\s+NULL\\s+OR\\s+"?(?:""|[^"])+_[lr]"?\\s+IS\\s+NULL\\s*\\)$`,
    'i',
  );
  const castInNullRe = new RegExp(`CAST\\s*\\(\\s*"?${esc}_[lr]"?\\s+AS\\s+(?:VARCHAR|TEXT)\\s*\\)`, 'i');
  const first = list[0];
  const isRewritableNull = Boolean(
    first &&
      (first.sqlCondition.includes('-100') ||
        plainNullRe.test(first.sqlCondition.trim()) ||
        jaccardNullRe.test(first.sqlCondition.trim()) ||
        distNullRe.test(first.sqlCondition.trim())),
  );
  const canRewriteNull = Boolean(first?.isSentinelHoisted) && isRewritableNull;
  const needsSentinelUpdate = (f: ComparisonLevelItem) =>
    Boolean(haversinePartner) ||
    !hasFuzzySentinel(f.sqlCondition, fuzzyFn) ||
    (useCast && Boolean(fuzzyFn) && !castInNullRe.test(f.sqlCondition)) ||
    (!fuzzyFn && !haversinePartner && f.sqlCondition !== expectedNullSql);
  if (
    first &&
    canRewriteNull &&
    (fuzzyFn ||
      haversinePartner ||
      first.sqlCondition.includes('-100') ||
      jaccardNullRe.test(first.sqlCondition.trim()) ||
      distNullRe.test(first.sqlCondition.trim())) &&
    needsSentinelUpdate(first) &&
    first.sqlCondition !== expectedNullSql
  ) {
    list[0] = { ...first, sqlCondition: expectedNullSql };
  }
  const elseLevels = list.filter(isElse);
  const lastElse = elseLevels[elseLevels.length - 1];
  const trailingElse = lastElse
    ? { ...lastElse, sqlCondition: 'ELSE', isTerminalElse: true }
    : mkLevel('All other comparisons', 'ELSE', { isTerminalElse: true });
  list = [...list.filter((l) => !isElse(l)), trailingElse];
  const exactRe = new RegExp(
    `^\\(*\\s*(?:"?${esc}_l"?\\s*=\\s*"?${esc}_r"?|"?${esc}_r"?\\s*=\\s*"?${esc}_l"?)\\s*\\)*$`,
    'i',
  );
  const hasParentExact = list.some(
    (l) => !l.isSentinelHoisted && !l.isTerminalElse && exactRe.test(l.sqlCondition.trim()),
  );
  const keepTf = (l: ComparisonLevelItem) => {
    const tfCol = l.tfAdjustmentColumn || inferTfColumnFromSql(l.sqlCondition);
    return (
      hasParentExact ||
      Boolean(l.disableTfExactMatchDetection) ||
      Boolean(
        tfCol &&
          list.some(
            (x) => !x.isSentinelHoisted && !x.isTerminalElse && isExactComparisonLevel(tfCol, x.sqlCondition),
          ),
      )
    );
  };
  return list.map((l) => {
    if (!l.tfAdjustment) return l;
    if (!keepTf(l)) return { ...l, tfAdjustment: false, tfAdjustmentColumn: undefined };
    const inferred = inferTfColumnFromSql(l.sqlCondition);
    return !l.tfAdjustmentColumn && inferred && inferred !== col
      ? { ...l, tfAdjustmentColumn: inferred }
      : l;
  });
}

export function computeUpdatedComparisons(
  compList: ComparisonConfig[],
  targetCol: string,
  nextLevels: ComparisonLevelItem[],
  preserveEnvelope = false,
  comparisonDescription?: string,
  columnType?: string,
): ComparisonConfig[] {
  const match = (c: ComparisonConfig) =>
    c.output_column_name === targetCol || (c as { column_name?: string }).column_name === targetCol;
  const existing = compList.find(match);
  const desc =
    comparisonDescription ?? (typeof existing?.comparison_description === 'string' ? existing.comparison_description : '');
  const finalLevels = preserveEnvelope ? nextLevels : ensureValidLevelEnvelope(targetCol, nextLevels, columnType);
  const nextComp: ComparisonConfig = {
    output_column_name: targetCol,
    comparison_description: desc,
    comparison_levels: finalLevels.map(
      (l): ComparisonLevel => ({
        sql_condition: l.sqlCondition,
        label_for_charts: l.label,
        is_null_level: Boolean(l.isSentinelHoisted),
        tf_adjustment: Boolean(l.tfAdjustment),
        tf_adjustment_column: l.tfAdjustment && l.tfAdjustmentColumn ? l.tfAdjustmentColumn : null,
        tf_adjustment_weight:
          l.tfAdjustment && typeof l.tfAdjustmentWeight === 'number' && Number.isFinite(l.tfAdjustmentWeight)
            ? l.tfAdjustmentWeight
            : null,
        tf_minimum_u_value:
          l.tfAdjustment && typeof l.tfMinimumUValue === 'number' && Number.isFinite(l.tfMinimumUValue)
            ? l.tfMinimumUValue
            : null,
        disable_tf_exact_match_detection: Boolean(l.disableTfExactMatchDetection),
        m_probability: isValidProb(l.mProbability) ? clampProb(l.mProbability) : null,
        u_probability: isValidProb(l.uProbability) ? clampProb(l.uProbability) : null,
        fix_m_probability: !l.isSentinelHoisted && isValidProb(l.mProbability) && Boolean(l.fixMProbability),
        fix_u_probability: !l.isSentinelHoisted && isValidProb(l.uProbability) && Boolean(l.fixUProbability),
      }),
    ),
  };
  return compList.length === 0
    ? [nextComp]
    : compList.some(match)
      ? compList.map((c) => (match(c) ? { ...c, ...nextComp } : c))
      : [...compList, nextComp];
}
