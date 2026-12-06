/* eslint-disable react-refresh/only-export-components */
import React, { useEffect, useState } from 'react';
import {
  ActionIcon,
  Badge,
  Button,
  Card,
  Code,
  Group,
  NumberInput,
  Select,
  Stack,
  Switch,
  Text,
  TextInput,
  Title
} from '@mantine/core';
import { GripVertical, Sliders, Sparkles, Trash2 } from 'lucide-react';
import type { ComparisonLevelMeta } from '@/api/generated/model';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { SortableList } from '@/components/common/SortableList';
import { asStr } from '@/lib/format';

export interface ComparisonLevelItem {
  id: string; label: string; sqlCondition: string; mProbability: number; uProbability: number; matchWeight: number;
  isSentinelHoisted?: boolean | undefined; isTerminalElse?: boolean | undefined; tfAdjustment?: boolean | undefined;
  tfAdjustmentColumn?: string | undefined; disableTfExactMatchDetection?: boolean | undefined;
  fixMProbability?: boolean | undefined; fixUProbability?: boolean | undefined;
  tfAdjustmentWeight?: number | undefined; tfMinimumUValue?: number | undefined;
}
// TODO(T1): CosineSimilarityAtThresholds / CosineSimilarityLevel scaffolded only in v1 (PRD_NFR_AND_SPLINK_MAP.md §15 T1).
export type ComparisonPresetType = 'name_phonetic' |
  'name' |
  'forename_surname' |
  'jaro_winkler' |
  'levenshtein' |
  'damerau_levenshtein' |
  'exact' |
  'dob' |
  'email' |
  'array_intersect';

const COMPARISON_PRESET_OPTIONS: Array<{ value: ComparisonPresetType; label: string }> = [
  {
    value: 'name_phonetic',
    label: 'Name + Double Metaphone + Jaro-Winkler'
  }, {
    value: 'name',
    label: 'NameComparison (Exact + Reversed + JW)'
  },
  {
    value: 'forename_surname',
    label: 'ForenameSurnameComparison (2-Col)'
  }, {
    value: 'jaro_winkler',
    label: 'JaroWinklerAtThresholds (0.92, 0.80)'
  },
  {
    value: 'levenshtein',
    label: 'LevenshteinAtThresholds (1, 2)'
  }, {
    value: 'damerau_levenshtein',
    label: 'DamerauLevenshteinAtThresholds (1, 2)'
  },
  { value: 'exact', label: 'ExactMatch' }, { value: 'dob', label: 'DateOfBirthComparison (Exact + Diffs)' },
  {
    value: 'email',
    label: 'EmailComparison (Full + JW)'
  }, {
    value: 'array_intersect',
    label: 'ArrayIntersectAtSizes (1+)'
  },
];

type QuickLevelKind = 'exact' | 'jaro_winkler' | 'levenshtein' | 'dmetaphone' | 'columns_reversed' | 'date_diff';
const QUICK_LEVEL_OPTIONS: Array<{ kind: QuickLevelKind; label: string }> = [
  {
    kind: 'exact',
    label: 'Exact'
  }, {
    kind: 'jaro_winkler',
    label: 'Jaro-Winkler'
  }, {
    kind: 'levenshtein',
    label: 'Levenshtein'
  },
  {
    kind: 'dmetaphone',
    label: 'Metaphone'
  }, {
    kind: 'columns_reversed',
    label: 'Reversed'
  }, {
    kind: 'date_diff',
    label: 'Date <= 30d'
  },
];

const NON_STRING_TYPE_RE = /^(DATE|TIMESTAMP|TIME|INTERVAL|BOOL|BOOLEAN|TINYINT|SMALLINT|INT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|UINTEGER|UBIGINT|UHUGEINT|INT1|INT2|INT4|INT8|FLOAT|DOUBLE|REAL|DECIMAL|NUMERIC)\b/i;

export function isNonStringColumnType(columnType?: string): boolean {
  const clean = (columnType ?? '').trim();
  return Boolean(clean) && !clean.includes('[') && NON_STRING_TYPE_RE.test(clean);
}

const PROB_MIN = 1e-6;
const PROB_MAX = 1 - 1e-6;
const isValidProb = (p: unknown): p is number => typeof p === 'number' && Number.isFinite(p) && p > 0 && p < 1;
const clampProb = (p: number): number => Math.max(PROB_MIN, Math.min(PROB_MAX, p));
const calcBayesWeight = (
  m: number,
  u: number
): number => (isValidProb(m) &&
  isValidProb(u)
  ? Math.log2(clampProb(m) / clampProb(u))
  : 0);

function mkLevel(
  label: string,
  sqlCondition: string,
  opts?: {
    isSentinelHoisted?: boolean;
    isTerminalElse?: boolean;
    tfAdjustment?: boolean
  }
): ComparisonLevelItem {
  return {
    id: `lvl_${Date.now()}_${Math.random().toString(36).slice(
      2,
      7
    )}`, label, sqlCondition, mProbability: 0, uProbability: 0, matchWeight: 0,
    isSentinelHoisted: Boolean(opts?.isSentinelHoisted), isTerminalElse: Boolean(opts?.isTerminalElse), tfAdjustment: Boolean(opts?.tfAdjustment),
  };
}

function buildSentinelNullSql(col: string, funcName?: string, castToVarchar = false, partnerCol?: string): string {
  const c = col.replace(/"/g, '""');
  if (partnerCol && partnerCol !== col) {
    const o = partnerCol.replace(/"/g, '""');
    return `("${c}_l" IS NULL OR "${c}_r" IS NULL) OR ("${o}_l" IS NULL OR "${o}_r" IS NULL)`;
  }
  if (!funcName) return `"${c}_l" IS NULL OR "${c}_r" IS NULL`;
  const l = castToVarchar ? `CAST("${c}_l" AS VARCHAR)` : `"${c}_l"`;
  const r = castToVarchar ? `CAST("${c}_r" AS VARCHAR)` : `"${c}_r"`;
  if (funcName.toLowerCase() === 'jaccard')
    return `"${c}_l" IS NULL OR "${c}_r" IS NULL OR length(${l}) = 0 OR length(${r}) = 0`;
  return `${funcName}(${l}, ${r}) = -100 OR "${c}_l" IS NULL OR "${c}_r" IS NULL`;
}

export function buildQuickComparisonLevel(
  kind: QuickLevelKind,
  col: string,
  otherCol?: string,
  columnType?: string
): ComparisonLevelItem {
  const c = col.replace(/"/g, '""'), o = (otherCol && otherCol !== col ? otherCol : col).replace(/"/g, '""');
  const cast = isNonStringColumnType(columnType);
  const cl = cast ? `CAST("${c}_l" AS VARCHAR)` : `"${c}_l"`, cr = cast ? `CAST("${c}_r" AS VARCHAR)` : `"${c}_r"`;
  const ol = cast ? `CAST("${o}_l" AS VARCHAR)` : `"${o}_l"`, or_ = cast ? `CAST("${o}_r" AS VARCHAR)` : `"${o}_r"`;
  const [lbl, sql, tf] = ({
    exact: ['Exact match', `"${c}_l" = "${c}_r"`, true],
    jaro_winkler: ['Jaro-Winkler >= 0.90', `jaro_winkler_similarity(${cl}, ${cr}) >= 0.90`],
    levenshtein: ['Levenshtein <= 1', `levenshtein(${cl}, ${cr}) <= 1`],
    dmetaphone: [
      'Double Metaphone',
      `len(array_intersect(double_metaphone(CAST("${c}_l" AS VARCHAR)), double_metaphone(CAST("${c}_r" AS VARCHAR)))) > 0`
    ],
    columns_reversed: [
      'Columns reversed',
      cast
        ? `${cl} = ${or_} AND ${ol} = ${cr}`
        : `"${c}_l" = "${o}_r" AND "${o}_l" = "${c}_r"`
    ],
    date_diff: [
      'Within 30 days',
      `abs(date_diff('day', TRY_CAST("${c}_l" AS DATE), TRY_CAST("${c}_r" AS DATE))) <= 30`
    ],
  } satisfies Record<QuickLevelKind, [string, string, boolean?]>)[kind];
  return mkLevel(lbl, sql, tf ? { tfAdjustment: true } : undefined);
}

export function buildPresetComparisonLevels(
  preset: ComparisonPresetType,
  col: string,
  otherCol?: string,
  columnType?: string
): ComparisonLevelItem[] {
  const c = col.replace(/"/g, '""'), o = (otherCol && otherCol !== col ? otherCol : col).replace(/"/g, '""');
  const cast = isNonStringColumnType(columnType);
  const cl = cast ? `CAST("${c}_l" AS VARCHAR)` : `"${c}_l"`, cr = cast ? `CAST("${c}_r" AS VARCHAR)` : `"${c}_r"`;
  const nullPlain = mkLevel('Null', buildSentinelNullSql(c), { isSentinelHoisted: true });
  const exact = mkLevel('Exact match', `"${c}_l" = "${c}_r"`, { tfAdjustment: true });
  const elseLvl = mkLevel('All other comparisons', 'ELSE', { isTerminalElse: true });
  if (preset === 'exact') return [nullPlain, exact, elseLvl];
  if (preset === 'levenshtein' || preset === 'damerau_levenshtein') {
    const fn = preset === 'levenshtein' ? 'levenshtein' : 'damerau_levenshtein';
    return [
      mkLevel(
        'Null',
        buildSentinelNullSql(
          c,
          fn,
          cast
        ),
        { isSentinelHoisted: true }
      ),
      exact,
      mkLevel(
        `${fn} <= 1`,
        `${fn}(${cl}, ${cr}) <= 1`
      ),
      mkLevel(
        `${fn} <= 2`,
        `${fn}(${cl}, ${cr}) <= 2`
      ),
      elseLvl
    ];
  }
  if (preset === 'dob') {
    const dobNull = cast
      ? nullPlain
      : mkLevel(
        'Null',
        `TRY_CAST("${c}_l" AS DATE) IS NULL OR TRY_CAST("${c}_r" AS DATE) IS NULL`,
        { isSentinelHoisted: true }
      );
    return [
      dobNull,
      mkLevel(
        'Exact match',
        `"${c}_l" = "${c}_r"`
      ),
      buildQuickComparisonLevel(
        'date_diff',
        c,
        undefined,
        columnType
      ),
      mkLevel(
        'Within 365 days',
        `abs(date_diff('day', TRY_CAST("${c}_l" AS DATE), TRY_CAST("${c}_r" AS DATE))) <= 365`
      ),
      elseLvl
    ];
  }
  if (preset === 'array_intersect')
    return [
      mkLevel(
        'Null',
        `"${c}_l" IS NULL OR "${c}_r" IS NULL OR len("${c}_l") = 0 OR len("${c}_r") = 0`,
        { isSentinelHoisted: true }
      ),
      mkLevel(
        'Overlap >= 1',
        `len(array_intersect("${c}_l", "${c}_r")) >= 1`
      ),
      elseLvl
    ];
  if (preset === 'forename_surname')
    return [
      mkLevel(
        'Null',
        `("${c}_l" IS NULL OR "${c}_r" IS NULL) AND ("${o}_l" IS NULL OR "${o}_r" IS NULL)`,
        { isSentinelHoisted: true }
      ),
      mkLevel(
        `Exact ${c} + ${o}`,
        `("${c}_l" = "${c}_r") AND ("${o}_l" = "${o}_r")`
      ),
      buildQuickComparisonLevel(
        'columns_reversed',
        c,
        o,
        columnType
      ),
      exact,
      elseLvl
    ];
  const jwNull = mkLevel('Null', buildSentinelNullSql(c, 'jaro_winkler_similarity', cast), { isSentinelHoisted: true });
  const jw = [
    mkLevel(
      'Jaro-Winkler >= 0.92',
      `jaro_winkler_similarity(${cl}, ${cr}) >= 0.92`
    ),
    mkLevel(
      'Jaro-Winkler >= 0.80',
      `jaro_winkler_similarity(${cl}, ${cr}) >= 0.80`
    )
  ];
  if (preset === 'name_phonetic')
    return [
      jwNull,
      exact,
      ...jw,
      buildQuickComparisonLevel(
        'dmetaphone',
        c,
        undefined,
        columnType
      ),
      elseLvl
    ];
  return preset === 'name'
    ? [
      jwNull,
      exact,
      buildQuickComparisonLevel(
        'columns_reversed',
        c,
        o,
        columnType
      ),
      ...jw,
      elseLvl
    ]
    : [
      jwNull,
      exact,
      ...jw,
      elseLvl
    ];
}

export function inferPresetForColumn(col: string): ComparisonPresetType {
  const low = col.toLowerCase();
  if (low.includes('dob') || low.includes('birth') || low.includes('date')) return 'dob';
  return low.includes('email')
    ? 'email'
    : low.includes('name') ||
      low.includes('surname')
      ? 'name_phonetic'
      : 'jaro_winkler';
}

export function mapRawLevel(lvl: Record<string, unknown>, idx: number): ComparisonLevelItem {
  const sql = asStr(lvl.sql_condition, 'ELSE'), rawM = lvl.m_probability, rawU = lvl.u_probability;
  const m = isValidProb(rawM) ? clampProb(rawM) : 0, u = isValidProb(rawU) ? clampProb(rawU) : 0;
  const tfCol = asStr(lvl.tf_adjustment_column ?? lvl.tfAdjustmentColumn, '') || undefined;
  return {
    id: asStr(
      lvl.id,
      `lvl_${idx}_${Math.random().toString(36).slice(
        2,
        6
      )}`
    ), label: asStr(
      lvl.label_for_charts ??
      lvl.label,
      `Level ${idx + 1}`
    ),
    sqlCondition: sql, mProbability: m, uProbability: u, matchWeight: typeof lvl.match_weight === 'number' &&
      Number.isFinite(lvl.match_weight)
      ? lvl.match_weight
      : calcBayesWeight(
        m,
        u
      ),
    isSentinelHoisted: Boolean(lvl.is_null_level), isTerminalElse: sql.trim().toUpperCase() === 'ELSE',
    tfAdjustment: Boolean(tfCol) || Boolean(lvl.tf_adjustment ?? lvl.tfAdjustment),
    tfAdjustmentColumn: tfCol,
    disableTfExactMatchDetection: Boolean(lvl.disable_tf_exact_match_detection ?? lvl.disableTfExactMatchDetection),
    fixMProbability: isValidProb(rawM) && Boolean(lvl.fix_m_probability),
    fixUProbability: isValidProb(rawU) && Boolean(lvl.fix_u_probability),
    tfAdjustmentWeight: typeof lvl.tf_adjustment_weight === 'number' &&
      Number.isFinite(lvl.tf_adjustment_weight)
      ? lvl.tf_adjustment_weight
      : undefined,
    tfMinimumUValue: typeof lvl.tf_minimum_u_value === 'number' &&
      Number.isFinite(lvl.tf_minimum_u_value)
      ? lvl.tf_minimum_u_value
      : undefined,
  };
}

function normalizeLevelSql(sqlStr: string): string {
  const clean = sqlStr.trim();
  if (clean.toUpperCase() === 'ELSE') return 'ELSE';
  const rewrite = (seg: string) => seg
    .replace(/\b([lr])\."((?:""|[^"])+)"/gi, (_, s: string, n: string) => `"${n}_${s.toLowerCase()}"`)
    .replace(/\b([lr])\.([a-zA-Z_][a-zA-Z0-9_]*)\b/gi, (_, s: string, n: string) => `"${n}_${s.toLowerCase()}"`);
  return clean.split(/('(?:''|[^'])*')/g).map((part, i) => (i % 2 === 1 ? part : rewrite(part))).join('');
}

export function inferTfColumnFromSql(sqlCondition: string): string | undefined {
  const norm = normalizeLevelSql(sqlCondition).trim();
  const m = /^\(*\s*(?:"((?:""|[^"])+)_([lr])"|([a-zA-Z_][a-zA-Z0-9_]*)_([lr]))\s*=\s*(?:"((?:""|[^"])+)_([lr])"|([a-zA-Z_][a-zA-Z0-9_]*)_([lr]))\s*\)*$/i.exec(norm);
  if (!m) return undefined;
  const col1 = (m[1] ? m[1].replace(/""/g, '"') : m[3]) ?? '';
  const side1 = (m[2] ?? m[4] ?? '').toLowerCase();
  const col2 = (m[5] ? m[5].replace(/""/g, '"') : m[7]) ?? '';
  const side2 = (m[6] ?? m[8] ?? '').toLowerCase();
  return col1 && col2 && col1.toLowerCase() === col2.toLowerCase() && side1 !== side2 ? col1 : undefined;
}

export function buildLibraryComparisonLevel(
  levelName: string,
  col: string,
  otherCol?: string,
  columnType?: string
): ComparisonLevelItem {
  const c = col.replace(/"/g, '""'), o = (otherCol && otherCol !== col ? otherCol : col).replace(/"/g, '""');
  const cast = isNonStringColumnType(columnType);
  const cl = cast ? `CAST("${c}_l" AS VARCHAR)` : `"${c}_l"`, cr = cast ? `CAST("${c}_r" AS VARCHAR)` : `"${c}_r"`;
  const key = levelName.trim().toLowerCase().replace(/[_\s-]+/g, '');
  if (key === 'exactmatchlevel' ||
    key === 'literalmatchlevel')
    return buildQuickComparisonLevel(
      'exact',
      col,
      otherCol,
      columnType
    );
  if (key === 'jarowinklerlevel') return buildQuickComparisonLevel('jaro_winkler', col, otherCol, columnType);
  if (key === 'jarolevel') return mkLevel('Jaro >= 0.90', `jaro_similarity(${cl}, ${cr}) >= 0.90`);
  if (key === 'levenshteinlevel' ||
    key === 'pairwisestringdistancefunctionlevel')
    return buildQuickComparisonLevel(
      'levenshtein',
      col,
      otherCol,
      columnType
    );
  if (key === 'dameraulevenshteinlevel')
    return mkLevel(
      'Damerau-Levenshtein <= 1',
      `damerau_levenshtein(${cl}, ${cr}) <= 1`
    );
  if (key === 'jaccardlevel') return mkLevel('Jaccard >= 0.80', `jaccard(${cl}, ${cr}) >= 0.80`);
  if (key === 'columnsreversedlevel') return buildQuickComparisonLevel('columns_reversed', col, otherCol, columnType);
  if (key === 'arrayintersectlevel')
    return mkLevel(
      'Array intersect >= 1',
      `len(array_intersect("${c}_l", "${c}_r")) >= 1`
    );
  if (key === 'arraysubsetlevel')
    return mkLevel(
      'Array subset',
      `len("${c}_l") > 0 AND len("${c}_r") > 0 AND (len(array_intersect("${c}_l", "${c}_r")) = LEAST(len("${c}_l"), len("${c}_r")))`
    );
  if (key === 'absolutedatedifferencelevel') return buildQuickComparisonLevel('date_diff', col, otherCol, columnType);
  if (key === 'absolutetimedifferencelevel')
    return mkLevel(
      'Within 60 seconds',
      `abs(date_diff('second', TRY_CAST("${c}_l" AS TIMESTAMP), TRY_CAST("${c}_r" AS TIMESTAMP))) <= 60`
    );
  if (key === 'absolutedifferencelevel' ||
    key === 'distancefunctionlevel')
    return mkLevel(
      'Abs diff <= 5',
      `abs(TRY_CAST("${c}_l" AS DOUBLE) - TRY_CAST("${c}_r" AS DOUBLE)) <= 5`
    );
  if (key === 'percentagedifferencelevel')
    return mkLevel(
      'Pct diff <= 5%',
      `("${c}_l" = "${c}_r") OR abs(TRY_CAST("${c}_l" AS DOUBLE) - TRY_CAST("${c}_r" AS DOUBLE)) / NULLIF(GREATEST(abs(TRY_CAST("${c}_l" AS DOUBLE)), abs(TRY_CAST("${c}_r" AS DOUBLE))), 0) <= 0.05`
    );
  if (key === 'distanceinkmlevel') {
    if (!otherCol ||
      !otherCol.trim() ||
      otherCol === col)
      throw new Error('DistanceInKMLevel requires a distinct partner column.');
    return mkLevel(
      'Distance <= 10 km',
      `2 * 6371 * asin(LEAST(1.0, sqrt(pow(sin(radians((TRY_CAST("${c}_r" AS DOUBLE) - TRY_CAST("${c}_l" AS DOUBLE)) / 2)), 2) + cos(radians(TRY_CAST("${c}_l" AS DOUBLE))) * cos(radians(TRY_CAST("${c}_r" AS DOUBLE))) * pow(sin(radians((TRY_CAST("${o}_r" AS DOUBLE) - TRY_CAST("${o}_l" AS DOUBLE)) / 2)), 2)))) <= 10`
    );
  }
  return mkLevel(levelName, `"${c}_l" = "${c}_r"`);
}

export function isExactComparisonLevel(col: string, sqlCondition: string): boolean {
  const esc = col.replace(/"/g, '""').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const exactRe = new RegExp(
    `^\\(*\\s*(?:"?${esc}_l"?\\s*=\\s*"?${esc}_r"?|"?${esc}_r"?\\s*=\\s*"?${esc}_l"?)\\s*\\)*$`,
    'i'
  );
  return exactRe.test(normalizeLevelSql(sqlCondition).trim());
}

function hasFuzzySentinel(sql: string, fn?: string): boolean {
  if (!fn) return false;
  if (fn.toLowerCase() === 'jaccard')
    return !/\bjaccard\s*\([^)]*\)\s*=\s*-100\b/i.test(sql) &&
      /\blength\s*\(/i.test(sql);
  const re = new RegExp(`\\b${fn}\\s*\\(`, 'gi');
  for (let m = re.exec(sql); m; m = re.exec(sql)) {
    let depth = 1, i = m.index + m[0].length, quote = '';
    for (; i < sql.length && depth > 0; i++) {
      const ch = sql[i];
      if (quote) { if (ch === quote) quote = ''; }
      else if (ch === "'" || ch === '"') quote = ch;
      else if (ch === '(') depth++;
      else if (ch === ')') depth--;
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
  columnType?: string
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
  if (nullIdx > 0) { const [n] = list.splice(nullIdx, 1); if (n) list.unshift(n); }
  else if (nullIdx === -1) { list.unshift(mkLevel('Null', buildSentinelNullSql(col), { isSentinelHoisted: true })); }
  if (!list.some((l) => !l.isSentinelHoisted && !isElse(l))) {
    const eIdx = list.findIndex(isElse);
    const exact = mkLevel(
      'Exact match',
      `"${col.replace(
        /"/g,
        '""'
      )}_l" = "${col.replace(
        /"/g,
        '""'
      )}_r"`,
      { tfAdjustment: true }
    );
    if (eIdx !== -1) list.splice(eIdx, 0, exact); else list.push(exact);
  }
  const esc = col.replace(/"/g, '""').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const fuzzyRe = new RegExp(
    `\\b(jaro_winkler_similarity|jaro_similarity|damerau_levenshtein|levenshtein|jaccard)\\s*\\(\\s*(?:(CAST)\\s*\\(\\s*|[a-z_][a-z0-9_]*\\s*\\(\\s*)*"?${esc}_[lr]"?(?:\\s+AS\\s+(?:VARCHAR|TEXT))?`,
    'i'
  );
  const fuzzyMatch = list.filter((l) => !l.isSentinelHoisted &&
    !isElse(l)).map((l) => l.sqlCondition.match(fuzzyRe)).find(Boolean);
  const fuzzyFn = fuzzyMatch?.[1]?.toLowerCase();
  const useCast = isNonStringColumnType(columnType) || Boolean(fuzzyMatch?.[2]);
  const haversinePartner = extractHaversinePartnerCol(col, list);
  const expectedNullSql = buildSentinelNullSql(col, fuzzyFn, useCast, haversinePartner);
  const plainNullRe = new RegExp(
    `^\\(*\\s*"?${esc}_[lr]"?\\s+IS\\s+NULL\\s+OR\\s+"?${esc}_[lr]"?\\s+IS\\s+NULL\\s*\\)*$`,
    'i'
  );
  const jaccardNullRe = new RegExp(
    `^\\(*\\s*"?${esc}_[lr]"?\\s+IS\\s+NULL\\s+OR\\s+"?${esc}_[lr]"?\\s+IS\\s+NULL\\s+OR\\s+length\\s*\\([^)]+\\)\\s*=\\s*0\\s+OR\\s+length\\s*\\([^)]+\\)\\s*=\\s*0\\s*\\)*$`,
    'i'
  );
  const distNullRe = new RegExp(
    `^\\(\\s*"?${esc}_[lr]"?\\s+IS\\s+NULL\\s+OR\\s+"?${esc}_[lr]"?\\s+IS\\s+NULL\\s*\\)\\s+OR\\s+\\(\\s*"?(?:""|[^"])+_[lr]"?\\s+IS\\s+NULL\\s+OR\\s+"?(?:""|[^"])+_[lr]"?\\s+IS\\s+NULL\\s*\\)$`,
    'i'
  );
  const castInNullRe = new RegExp(`CAST\\s*\\(\\s*"?${esc}_[lr]"?\\s+AS\\s+(?:VARCHAR|TEXT)\\s*\\)`, 'i');
  const first = list[0];
  const isRewritableNull = Boolean(first &&
    (first.sqlCondition.includes('-100') ||
      plainNullRe.test(first.sqlCondition.trim()) ||
      jaccardNullRe.test(first.sqlCondition.trim()) ||
      distNullRe.test(first.sqlCondition.trim())));
  const canRewriteNull = Boolean(first?.isSentinelHoisted) && isRewritableNull;
  const needsSentinelUpdate = (f: ComparisonLevelItem) => Boolean(haversinePartner) ||
    !hasFuzzySentinel(
      f.sqlCondition,
      fuzzyFn
    ) ||
    (useCast &&
      Boolean(fuzzyFn) &&
      !castInNullRe.test(f.sqlCondition)) ||
    (!fuzzyFn &&
      !haversinePartner &&
      f.sqlCondition !== expectedNullSql);
  if (first &&
    canRewriteNull &&
    (fuzzyFn ||
      haversinePartner ||
      first.sqlCondition.includes('-100') ||
      jaccardNullRe.test(first.sqlCondition.trim()) ||
      distNullRe.test(first.sqlCondition.trim())) &&
    needsSentinelUpdate(first) &&
    first.sqlCondition !== expectedNullSql) {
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
    'i'
  );
  const hasParentExact = list.some((l) => !l.isSentinelHoisted &&
    !l.isTerminalElse &&
    exactRe.test(l.sqlCondition.trim()));
  const keepTf = (l: ComparisonLevelItem) => {
    const tfCol = l.tfAdjustmentColumn || inferTfColumnFromSql(l.sqlCondition);
    return hasParentExact
      || Boolean(l.disableTfExactMatchDetection)
      || Boolean(tfCol &&
        list.some((x) => !x.isSentinelHoisted &&
          !x.isTerminalElse &&
          isExactComparisonLevel(
            tfCol,
            x.sqlCondition
          )));
  };
  return list.map((l) => {
    if (!l.tfAdjustment) return l;
    if (!keepTf(l)) return { ...l, tfAdjustment: false, tfAdjustmentColumn: undefined };
    const inferred = inferTfColumnFromSql(l.sqlCondition);
    return !l.tfAdjustmentColumn && inferred && inferred !== col ? { ...l, tfAdjustmentColumn: inferred } : l;
  });
}

export function computeUpdatedComparisons(
  compList: Array<Record<string, unknown>>,
  targetCol: string,
  nextLevels: ComparisonLevelItem[],
  preserveEnvelope = false,
  comparisonDescription?: string,
  columnType?: string,
) {
  const match = (c: Record<string, unknown>) => c.output_column_name === targetCol || c.column_name === targetCol;
  const existing = compList.find(match);
  const desc = comparisonDescription ??
    (typeof existing?.comparison_description === 'string'
      ? existing.comparison_description
      : '');
  const nextComp = {
    output_column_name: targetCol,
    comparison_description: desc,
    comparison_levels: (preserveEnvelope
      ? nextLevels
      : ensureValidLevelEnvelope(
        targetCol,
        nextLevels,
        columnType
      )).map((l) => ({
        sql_condition: l.sqlCondition,
        label_for_charts: l.label,
        is_null_level: Boolean(l.isSentinelHoisted),
        tf_adjustment: Boolean(l.tfAdjustment),
        tf_adjustment_column: l.tfAdjustment && l.tfAdjustmentColumn ? l.tfAdjustmentColumn : null,
        tf_adjustment_weight: l.tfAdjustment &&
          typeof l.tfAdjustmentWeight === 'number' &&
          Number.isFinite(l.tfAdjustmentWeight)
          ? l.tfAdjustmentWeight
          : null,
        tf_minimum_u_value: l.tfAdjustment &&
          typeof l.tfMinimumUValue === 'number' &&
          Number.isFinite(l.tfMinimumUValue)
          ? l.tfMinimumUValue
          : null,
        disable_tf_exact_match_detection: Boolean(l.disableTfExactMatchDetection),
        m_probability: isValidProb(l.mProbability) ? clampProb(l.mProbability) : null,
        u_probability: isValidProb(l.uProbability) ? clampProb(l.uProbability) : null,
        fix_m_probability: !l.isSentinelHoisted && isValidProb(l.mProbability) && Boolean(l.fixMProbability),
        fix_u_probability: !l.isSentinelHoisted && isValidProb(l.uProbability) && Boolean(l.fixUProbability),
      })),
  };
  return compList.length === 0
    ? [nextComp]
    : compList.some(match)
      ? compList.map((c) => (match(c)
        ? {
          ...c,
          ...nextComp
        }
        : c))
      : [
        ...compList,
        nextComp
      ];
}

export interface ComparisonLevelEditorProps {
  selectedCol: string;
  partnerCol: string;
  columnType?: string | undefined;
  preset: ComparisonPresetType;
  onPresetChange: (preset: ComparisonPresetType) => void;
  levels: ComparisonLevelItem[];
  onLevelsChange: (next: ComparisonLevelItem[]) => void;
  paletteLevels?: readonly ComparisonLevelMeta[] | undefined;
}

const EXCLUDED_LIBRARY_LEVELS = new Set(['NullLevel', 'ElseLevel', 'CustomLevel', 'And', 'Or', 'Not']);

export function ComparisonLevelEditor({
  selectedCol,
  partnerCol,
  columnType,
  preset,
  onPresetChange,
  levels,
  onLevelsChange,
  paletteLevels
}: ComparisonLevelEditorProps): React.JSX.Element {
  const [customSql, setCustomSql] = useState('');
  const [probDrafts, setProbDrafts] = useState<Record<string, string | number>>({});
  const libraryOptions = (paletteLevels ?? [])
    .filter((lv) => Boolean(lv.name) && !EXCLUDED_LIBRARY_LEVELS.has(lv.name))
    .map((lv) => ({ value: lv.name, label: `${lv.name} (${lv.category})` }));
  const [selectedLibLevel, setSelectedLibLevel] = useState<string | null>(libraryOptions[0]?.value ?? null);
  const effectiveLibLevel = selectedLibLevel &&
    libraryOptions.some((o) => o.value === selectedLibLevel)
    ? selectedLibLevel
    : (libraryOptions[0]?.value ??
      null);

  useEffect(() => { setProbDrafts({}); }, [selectedCol]);

  const insertBeforeElse = (newLvl: ComparisonLevelItem) => {
    const cur = levels.length > 0
      ? [...levels]
      : buildPresetComparisonLevels(
        'exact',
        selectedCol,
        partnerCol,
        columnType
      );
    const elseIdx = cur.findIndex((l) => l.isTerminalElse);
    if (elseIdx !== -1) cur.splice(elseIdx, 0, newLvl); else cur.push(newLvl);
    onLevelsChange(ensureValidLevelEnvelope(selectedCol, cur, columnType));
  };

  const updateLevel = (id: string, patch: Partial<ComparisonLevelItem>) => {
    onLevelsChange(ensureValidLevelEnvelope(
      selectedCol,
      levels.map((l) => (l.id === id
        ? {
          ...l,
          ...patch
        }
        : l)),
      columnType
    ));
  };

  const handleProbChange = (level: ComparisonLevelItem, kind: 'm' | 'u', val: string | number) => {
    const key = `${level.id}:${kind}`;
    setProbDrafts((prev) => ({ ...prev, [key]: val }));
    if (val === '') {
      updateLevel(
        level.id,
        kind === 'm'
          ? {
            mProbability: 0,
            matchWeight: 0,
            fixMProbability: false
          }
          : {
            uProbability: 0,
            matchWeight: 0,
            fixUProbability: false
          }
      );
    } else if (typeof val === 'number' && Number.isFinite(val) && val > 0 && val < 1) {
      const clamped = clampProb(val);
      const other = kind === 'm' ? level.uProbability : level.mProbability;
      const mw = calcBayesWeight(kind === 'm' ? clamped : other, kind === 'u' ? clamped : other);
      updateLevel(
        level.id,
        kind === 'm'
          ? {
            mProbability: clamped,
            matchWeight: mw
          }
          : {
            uProbability: clamped,
            matchWeight: mw
          }
      );
    }
  };

  const clearProbDraft = (key: string) => {
    setProbDrafts((prev) => (key in prev ? Object.fromEntries(Object.entries(prev).filter(([k]) => k !== key)) : prev));
  };
  const hasDistinctPartner = Boolean(partnerCol && partnerCol.trim() && partnerCol !== selectedCol);
  const libNeedsPartner = effectiveLibLevel
    ? effectiveLibLevel.trim().toLowerCase().replace(
      /[_\s-]+/g,
      ''
    ) === 'distanceinkmlevel'
    : false;

  return (
    <Card withBorder radius="md" padding="md">
      <Stack gap="sm">
        <Group justify="space-between" align="flex-start" wrap="wrap" gap="xs">
          <div>
            <Group gap="xs">
              <Sliders
                size={16}
                className="text-primary"
                aria-hidden="true"
              />
              <Title
                order={2}
                fz={18}
                lh="28px"
                fw={600}
              >Levels for <code className="font-mono">
                  {selectedCol}
                </code></Title>
            </Group>
            <Text
              size="xs"
              c="dimmed"
            >Ordered similarity cascade (<GlossaryTerm term="bayes_factor">Bayes factor</GlossaryTerm> weights); Null pinned top, ELSE pinned bottom.</Text>
          </div>
          <Group gap="xs">
            <Select
              size="xs"
              aria-label="Select comparison preset"
              data={COMPARISON_PRESET_OPTIONS}
              value={preset}
              onChange={(v) => {
                if (v)
                  onPresetChange(v as ComparisonPresetType);
              }}
            />
            <Button
              size="xs"
              variant="light"
              leftSection={<Sparkles size={14} />}
              onClick={() => {
                onLevelsChange(buildPresetComparisonLevels(
                  preset,
                  selectedCol,
                  partnerCol,
                  columnType
                ));
              }}
            >Apply Preset</Button>
          </Group>
        </Group>
        <Group gap="xs" wrap="wrap">
          {QUICK_LEVEL_OPTIONS.map((opt) => <Button
            key={opt.kind}
            size="compact-xs"
            variant="default"
            onClick={() => {
              insertBeforeElse(buildQuickComparisonLevel(
                opt.kind,
                selectedCol,
                partnerCol,
                columnType
              ));
            }}
          >+ {opt.label}</Button>)}
          {libraryOptions.length > 0 ? (
            <>
              <Select
                size="xs"
                w={220}
                searchable
                aria-label="Splink level library"
                data-testid="level-library-select"
                data={libraryOptions}
                value={effectiveLibLevel}
                onChange={setSelectedLibLevel}
              />
              <Button
                size="xs"
                variant="default"
                data-testid="add-library-level-btn"
                disabled={!effectiveLibLevel ||
                  (libNeedsPartner &&
                    !hasDistinctPartner)}
                onClick={() => {
                  if (effectiveLibLevel &&
                    (!libNeedsPartner ||
                      hasDistinctPartner))
                    insertBeforeElse(buildLibraryComparisonLevel(
                      effectiveLibLevel,
                      selectedCol,
                      partnerCol,
                      columnType
                    ));
                }}
              >+ Library Level</Button>
            </>
          ) : null}
          <TextInput
            size="xs"
            placeholder='Custom SQL, e.g. "first_name_l" = "first_name_r"'
            aria-label="Custom comparison SQL input"
            value={customSql}
            onChange={(e) => {
              setCustomSql(e.currentTarget.value);
            }}
            style={{
              flex: 1,
              minWidth: 200
            }}
          />
          <Button
            size="xs"
            variant="light"
            disabled={!customSql.trim()}
            onClick={() => {
              insertBeforeElse(mkLevel(
                'Custom SQL level',
                customSql.trim()
              ));
              setCustomSql('');
            }}
          >Add SQL</Button>
        </Group>
        {levels.length > 0 ? (
          <div role="group" aria-label={`Comparison levels for ${selectedCol}`}>
            <SortableList
              items={levels}
              getId={(l) => l.id}
              getLabel={(l) => l.label}
              isPinned={(l) => Boolean(l.isTerminalElse || l.isSentinelHoisted)}
              onReorder={(next) => { onLevelsChange(ensureValidLevelEnvelope(selectedCol, next, columnType)); }}
              renderItem={(level, c) => {
                const weightText = level.matchWeight > 0
                  ? `+${level.matchWeight.toFixed(1)}`
                  : level.matchWeight.toFixed(1);
                return (
                  <Card withBorder padding="xs" radius="md">
                    <Group justify="space-between" wrap="nowrap" align="flex-start" gap="xs">
                      <Group gap="xs" wrap="wrap" className="flex-1 min-w-0">
                        {!c.isPinned
                          ? <button
                            type="button"
                            {...c.dragHandleProps}
                            className="cursor-grab text-muted-foreground hover:text-foreground p-1 min-w-[28px] min-h-[28px] shrink-0 inline-flex items-center justify-center rounded focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
                            aria-label={`Drag level ${level.label} to reorder`}
                          >
                            <GripVertical
                              size={14}
                              aria-hidden="true"
                            />
                          </button>
                          : <div className="w-7 shrink-0" />}
                        <Text
                          size="xs"
                          ff="monospace"
                          c="dimmed"
                          className="shrink-0 tabular-nums"
                        >{c.index + 1}.</Text>
                        <Text size="xs" fw={600} className="truncate max-w-[200px]">{level.label}</Text>
                        {!level.isTerminalElse
                          ? <Code
                            fz="xs"
                            title={level.sqlCondition}
                            className="truncate max-w-[280px] xl:max-w-[440px] inline-block align-bottom"
                          >
                            {level.sqlCondition}
                          </Code>
                          : null}
                        {level.isSentinelHoisted ? <Badge size="xs" variant="light">Null Level</Badge> : null}
                        {level.isTerminalElse
                          ? <Badge
                            size="xs"
                            color="gray"
                            variant="outline"
                          >Terminal ELSE</Badge>
                          : null}
                        {level.tfAdjustment ? <Badge size="xs" color="blue" variant="light">TF</Badge> : null}
                      </Group>
                      <Group gap={4} wrap="nowrap" className="shrink-0">
                        <Badge
                          size="sm"
                          color={level.matchWeight > 0
                            ? 'blue'
                            : level.matchWeight < 0
                              ? 'orange'
                              : 'gray'}
                          variant="light"
                          className="tabular-nums"
                          aria-label={`Match weight ${weightText}`}
                        >
                          {weightText}
                        </Badge>
                        {!c.isPinned &&
                          (isExactComparisonLevel(
                            level.tfAdjustmentColumn ||
                            inferTfColumnFromSql(level.sqlCondition) ||
                            selectedCol,
                            level.sqlCondition
                          ) ||
                            Boolean(level.tfAdjustment)) ? (
                          <Switch
                            size="xs"
                            label="TF"
                            checked={Boolean(level.tfAdjustment)}
                            aria-label={`Toggle TF adjustment on level ${c.index + 1}`}
                            onChange={(e) => {
                              const checked = e.currentTarget.checked;
                              const nextTfCol = checked
                                ? (level.tfAdjustmentColumn ||
                                  inferTfColumnFromSql(level.sqlCondition) ||
                                  selectedCol)
                                : undefined;
                              updateLevel(level.id, {
                                tfAdjustment: checked,
                                tfAdjustmentColumn: checked &&
                                  (nextTfCol !== selectedCol ||
                                    Boolean(level.tfAdjustmentColumn))
                                  ? nextTfCol
                                  : undefined,
                              });
                            }}
                          />
                        ) : null}
                        {c.moveButtons}
                        {!c.isPinned &&
                          c.total > 3
                          ? <ActionIcon
                            variant="subtle"
                            color="red"
                            size="sm"
                            aria-label={`Delete level ${c.index + 1} (${level.label})`}
                            onClick={() => {
                              onLevelsChange(ensureValidLevelEnvelope(
                                selectedCol,
                                levels.filter((l) => l.id !== level.id),
                                columnType
                              ));
                            }}
                          >
                            <Trash2
                              size={14}
                              aria-hidden="true"
                            />
                          </ActionIcon>
                          : null}
                      </Group>
                    </Group>
                    {!level.isSentinelHoisted ? (
                      <Group gap="sm" mt={6} pl={32} align="flex-end" wrap="wrap">
                        <NumberInput
                          size="xs" w={100} label="m" placeholder="auto" min={0.000001} max={0.999999} step={0.01} decimalScale={6} clampBehavior="none"
                          aria-label="m probability"
                          value={probDrafts[`${level.id}:m`] ??
                            (isValidProb(level.mProbability)
                              ? level.mProbability
                              : '')}
                          onChange={(val) => { handleProbChange(level, 'm', val); }}
                          onBlur={() => { clearProbDraft(`${level.id}:m`); }}
                        />
                        <Switch
                          size="xs"
                          label="Fix m"
                          disabled={!isValidProb(level.mProbability)}
                          checked={isValidProb(level.mProbability) &&
                            Boolean(level.fixMProbability)}
                          aria-label={`Fix m probability on level ${c.index + 1}`}
                          onChange={(e) => {
                            updateLevel(
                              level.id,
                              { fixMProbability: e.currentTarget.checked }
                            );
                          }}
                        />
                        <NumberInput
                          size="xs" w={100} label="u" placeholder="auto" min={0.000001} max={0.999999} step={0.01} decimalScale={6} clampBehavior="none"
                          aria-label="u probability"
                          value={probDrafts[`${level.id}:u`] ??
                            (isValidProb(level.uProbability)
                              ? level.uProbability
                              : '')}
                          onChange={(val) => { handleProbChange(level, 'u', val); }}
                          onBlur={() => { clearProbDraft(`${level.id}:u`); }}
                        />
                        <Switch
                          size="xs"
                          label="Fix u"
                          disabled={!isValidProb(level.uProbability)}
                          checked={isValidProb(level.uProbability) &&
                            Boolean(level.fixUProbability)}
                          aria-label={`Fix u probability on level ${c.index + 1}`}
                          onChange={(e) => {
                            updateLevel(
                              level.id,
                              { fixUProbability: e.currentTarget.checked }
                            );
                          }}
                        />
                        {level.tfAdjustment ? (
                          <>
                            <NumberInput
                              size="xs"
                              w={100}
                              label="TF weight"
                              placeholder="1.0"
                              min={0}
                              max={1}
                              step={0.1}
                              decimalScale={2}
                              aria-label={`TF adjustment weight on level ${c.index + 1}`}
                              value={level.tfAdjustmentWeight ??
                                ''}
                              onChange={(val) => {
                                updateLevel(
                                  level.id,
                                  {
                                    tfAdjustmentWeight: typeof val === 'number' &&
                                      Number.isFinite(val)
                                      ? val
                                      : undefined
                                  }
                                );
                              }}
                            />
                            <NumberInput
                              size="xs"
                              w={110}
                              label="TF min u"
                              placeholder="0.001"
                              min={0}
                              max={1}
                              step={0.001}
                              decimalScale={4}
                              aria-label={`TF minimum u value on level ${c.index + 1}`}
                              value={level.tfMinimumUValue ??
                                ''}
                              onChange={(val) => {
                                updateLevel(
                                  level.id,
                                  {
                                    tfMinimumUValue: typeof val === 'number' &&
                                      Number.isFinite(val)
                                      ? val
                                      : undefined
                                  }
                                );
                              }}
                            />
                          </>
                        ) : null}
                      </Group>
                    ) : null}
                  </Card>
                );
              }}
            />
          </div>
        ) : <Text size="xs" c="dimmed" ta="center" py="md">No levels configured for this column.</Text>}
      </Stack>
    </Card>
  );
}
