export interface ComparisonLevelItem {
  id: string;
  label: string;
  sqlCondition: string;
  mProbability: number;
  uProbability: number;
  matchWeight: number;
  isSentinelHoisted?: boolean | undefined;
  isTerminalElse?: boolean | undefined;
  tfAdjustment?: boolean | undefined;
  tfAdjustmentColumn?: string | undefined;
  disableTfExactMatchDetection?: boolean | undefined;
  fixMProbability?: boolean | undefined;
  fixUProbability?: boolean | undefined;
  tfAdjustmentWeight?: number | undefined;
  tfMinimumUValue?: number | undefined;
}

// TODO(T1): CosineSimilarityAtThresholds / CosineSimilarityLevel scaffolded only in v1
// (PRD_NFR_AND_SPLINK_MAP.md §15 T1).
export type ComparisonPresetType =
  | 'name_phonetic'
  | 'name'
  | 'forename_surname'
  | 'jaro_winkler'
  | 'levenshtein'
  | 'damerau_levenshtein'
  | 'exact'
  | 'dob'
  | 'email'
  | 'array_intersect'
  | 'org_simhash_branch';

export const ORG_SIMHASH_BRANCH_SCOPE_NOTE =
  'Multi-token org/company names only — do not use for person names or short prefix memos.';

export const COMPARISON_PRESET_OPTIONS: Array<{ value: ComparisonPresetType; label: string }> = [
  { value: 'name_phonetic', label: 'Name + Double Metaphone + Jaro-Winkler' },
  { value: 'name', label: 'NameComparison (Exact + Reversed + JW)' },
  { value: 'forename_surname', label: 'ForenameSurnameComparison (2-Col)' },
  { value: 'jaro_winkler', label: 'JaroWinklerAtThresholds (0.92, 0.80)' },
  { value: 'levenshtein', label: 'LevenshteinAtThresholds (1, 2)' },
  { value: 'damerau_levenshtein', label: 'DamerauLevenshteinAtThresholds (1, 2)' },
  { value: 'exact', label: 'ExactMatch' },
  { value: 'dob', label: 'DateOfBirthComparison (Exact + Diffs)' },
  { value: 'email', label: 'EmailComparison (Full + JW)' },
  { value: 'array_intersect', label: 'ArrayIntersectAtSizes (1+)' },
  { value: 'org_simhash_branch', label: 'Org S2_br SimHash + Branch Gate (Multi-token org/company names only)' },
];

export type QuickLevelKind =
  | 'exact'
  | 'jaro_winkler'
  | 'levenshtein'
  | 'dmetaphone'
  | 'columns_reversed'
  | 'date_diff';

export const QUICK_LEVEL_OPTIONS: Array<{ kind: QuickLevelKind; label: string }> = [
  { kind: 'exact', label: 'Exact' },
  { kind: 'jaro_winkler', label: 'Jaro-Winkler' },
  { kind: 'levenshtein', label: 'Levenshtein' },
  { kind: 'dmetaphone', label: 'Metaphone' },
  { kind: 'columns_reversed', label: 'Reversed' },
  { kind: 'date_diff', label: 'Date <= 30d' },
];

const NON_STRING_TYPE_RE = new RegExp(
  '^(DATE|TIMESTAMP|TIME|INTERVAL|BOOL|BOOLEAN|TINYINT|SMALLINT|INT|INTEGER|BIGINT|HUGEINT|' +
    'UTINYINT|USMALLINT|UINTEGER|UBIGINT|UHUGEINT|INT1|INT2|INT4|INT8|FLOAT|DOUBLE|REAL|DECIMAL|NUMERIC)\\b',
  'i',
);

export function isNonStringColumnType(columnType?: string): boolean {
  const clean = (columnType ?? '').trim();
  return Boolean(clean) && !clean.includes('[') && NON_STRING_TYPE_RE.test(clean);
}

const PROB_MIN = 1e-6;
const PROB_MAX = 1 - 1e-6;

export const isValidProb = (p: unknown): p is number =>
  typeof p === 'number' && Number.isFinite(p) && p > 0 && p < 1;

export const clampProb = (p: number): number => Math.max(PROB_MIN, Math.min(PROB_MAX, p));

export const calcBayesWeight = (m: number, u: number): number =>
  isValidProb(m) && isValidProb(u) ? Math.log2(clampProb(m) / clampProb(u)) : 0;

export function mkLevel(
  label: string,
  sqlCondition: string,
  opts?: {
    isSentinelHoisted?: boolean;
    isTerminalElse?: boolean;
    tfAdjustment?: boolean;
  },
): ComparisonLevelItem {
  return {
    id: `lvl_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    label,
    sqlCondition,
    mProbability: 0,
    uProbability: 0,
    matchWeight: 0,
    isSentinelHoisted: Boolean(opts?.isSentinelHoisted),
    isTerminalElse: Boolean(opts?.isTerminalElse),
    tfAdjustment: Boolean(opts?.tfAdjustment),
  };
}

export function buildSentinelNullSql(
  col: string,
  funcName?: string,
  castToVarchar = false,
  partnerCol?: string,
): string {
  const c = col.replace(/"/g, '""');
  if (partnerCol && partnerCol !== col) {
    const o = partnerCol.replace(/"/g, '""');
    return `("${c}_l" IS NULL OR "${c}_r" IS NULL) OR ("${o}_l" IS NULL OR "${o}_r" IS NULL)`;
  }
  if (!funcName) return `"${c}_l" IS NULL OR "${c}_r" IS NULL`;
  const l = castToVarchar ? `CAST("${c}_l" AS VARCHAR)` : `"${c}_l"`;
  const r = castToVarchar ? `CAST("${c}_r" AS VARCHAR)` : `"${c}_r"`;
  if (funcName.toLowerCase() === 'jaccard') {
    return `"${c}_l" IS NULL OR "${c}_r" IS NULL OR length(${l}) = 0 OR length(${r}) = 0`;
  }
  return `${funcName}(${l}, ${r}) = -100 OR "${c}_l" IS NULL OR "${c}_r" IS NULL`;
}

export function buildQuickComparisonLevel(
  kind: QuickLevelKind,
  col: string,
  otherCol?: string,
  columnType?: string,
): ComparisonLevelItem {
  const c = col.replace(/"/g, '""');
  const o = (otherCol && otherCol !== col ? otherCol : col).replace(/"/g, '""');
  const cast = isNonStringColumnType(columnType);
  const cl = cast ? `CAST("${c}_l" AS VARCHAR)` : `"${c}_l"`;
  const cr = cast ? `CAST("${c}_r" AS VARCHAR)` : `"${c}_r"`;
  const ol = cast ? `CAST("${o}_l" AS VARCHAR)` : `"${o}_l"`;
  const or_ = cast ? `CAST("${o}_r" AS VARCHAR)` : `"${o}_r"`;
  const [lbl, sql, tf] = (
    {
      exact: ['Exact match', `"${c}_l" = "${c}_r"`, true],
      jaro_winkler: ['Jaro-Winkler >= 0.90', `jaro_winkler_similarity(${cl}, ${cr}) >= 0.90`],
      levenshtein: ['Levenshtein <= 1', `levenshtein(${cl}, ${cr}) <= 1`],
      dmetaphone: [
        'Double Metaphone',
        `len(array_intersect(fuse_double_metaphone(CAST("${c}_l" AS VARCHAR)), ` +
          `fuse_double_metaphone(CAST("${c}_r" AS VARCHAR)))) > 0`,
      ],
      columns_reversed: [
        'Columns reversed',
        cast ? `${cl} = ${or_} AND ${ol} = ${cr}` : `"${c}_l" = "${o}_r" AND "${o}_l" = "${c}_r"`,
      ],
      date_diff: [
        'Within 30 days',
        `abs(date_diff('day', TRY_CAST("${c}_l" AS DATE), TRY_CAST("${c}_r" AS DATE))) <= 30`,
      ],
    } satisfies Record<QuickLevelKind, [string, string, boolean?]>
  )[kind];
  return mkLevel(lbl, sql, tf ? { tfAdjustment: true } : undefined);
}

const BRANCH_NUMBER_REGEX =
  '(?:^|[^a-z0-9])' +
  '(?:(?:branch|store|unit|site|plant|depot|outlet|br\\.)(?:[\\s.\\-/#]*(?:no\\.?[\\s.\\-/#]*)?)' +
  '|br(?:[\\s\\-/#]+(?:no\\.?[\\s.\\-/#]*)?)' +
  '|no\\.[\\s\\-]*|#[\\s\\-]*)' +
  '([0-9]+)(?:$|[^a-z0-9])';

export function buildBranchNumberExtractSql(colExpr: string): string {
  return `regexp_replace(regexp_extract(lower(CAST(${colExpr} AS VARCHAR)), '${BRANCH_NUMBER_REGEX}', 1), '^0+([0-9]+)$', '\\1')`;
}

export function buildBranchConflictPredicateSql(col: string): string {
  const c = col.replace(/"/g, '""');
  const bl = buildBranchNumberExtractSql(`"${c}_l"`);
  const br = buildBranchNumberExtractSql(`"${c}_r"`);
  return `(${bl} != '' AND ${br} != '' AND ${bl} != ${br})`;
}

export function buildSimhashHammingSql(sigCol: string): string {
  const s = sigCol.replace(/"/g, '""');
  return (
    `bit_count(xor(struct_extract("${s}_l", 'lo'), struct_extract("${s}_r", 'lo')))` +
    ` + bit_count(xor(struct_extract("${s}_l", 'hi'), struct_extract("${s}_r", 'hi')))`
  );
}

function mkWeightedLevel(
  label: string,
  sqlCondition: string,
  m: number,
  u: number,
  opts?: { isTerminalElse?: boolean; tfAdjustment?: boolean; tfAdjustmentColumn?: string },
): ComparisonLevelItem {
  const base = mkLevel(label, sqlCondition, opts);
  return {
    ...base,
    mProbability: m,
    uProbability: u,
    matchWeight: calcBayesWeight(m, u),
    ...(opts?.tfAdjustmentColumn ? { tfAdjustmentColumn: opts.tfAdjustmentColumn } : {}),
  };
}

function buildOrgSimhashBranchLevels(col: string, sigCol?: string): ComparisonLevelItem[] {
  const c = col.replace(/"/g, '""');
  const rawSig = sigCol ?? (col.toLowerCase().endsWith('_s2br') ? col : `${col}_s2br`);
  const s = rawSig.replace(/"/g, '""');
  const ham = buildSimhashHammingSql(rawSig);
  const nullSql =
    `"${c}_l" IS NULL OR "${c}_r" IS NULL ` +
    `OR TRIM(CAST("${c}_l" AS VARCHAR)) = '' OR TRIM(CAST("${c}_r" AS VARCHAR)) = '' ` +
    `OR "${s}_l" IS NULL OR "${s}_r" IS NULL`;
  return [
    mkLevel('Null', nullSql, { isSentinelHoisted: true }),
    mkWeightedLevel('Branch number conflict', buildBranchConflictPredicateSql(col), 0.005, 0.05),
    mkWeightedLevel(`Exact match on ${col}`, `"${c}_l" = "${c}_r"`, 0.55, 0.001, {
      tfAdjustment: true,
      tfAdjustmentColumn: col,
    }),
    mkWeightedLevel('S2_br Hamming <= 16', `${ham} <= 16`, 0.25, 0.005),
    mkWeightedLevel('S2_br Hamming <= 28', `${ham} <= 28`, 0.12, 0.02),
    mkWeightedLevel('S2_br Hamming <= 38', `${ham} <= 38`, 0.05, 0.03),
    mkWeightedLevel('All other comparisons', 'ELSE', 0.025, 0.894, { isTerminalElse: true }),
  ];
}

export function buildPresetComparisonLevels(
  preset: ComparisonPresetType,
  col: string,
  otherCol?: string,
  columnType?: string,
): ComparisonLevelItem[] {
  if (preset === 'org_simhash_branch') {
    const explicitSig = otherCol && otherCol.toLowerCase().endsWith('_s2br') ? otherCol : undefined;
    return buildOrgSimhashBranchLevels(col, explicitSig);
  }
  const c = col.replace(/"/g, '""');
  const o = (otherCol && otherCol !== col ? otherCol : col).replace(/"/g, '""');
  const cast = isNonStringColumnType(columnType);
  const cl = cast ? `CAST("${c}_l" AS VARCHAR)` : `"${c}_l"`;
  const cr = cast ? `CAST("${c}_r" AS VARCHAR)` : `"${c}_r"`;
  const nullPlain = mkLevel('Null', buildSentinelNullSql(col), { isSentinelHoisted: true });
  const exact = mkLevel('Exact match', `"${c}_l" = "${c}_r"`, { tfAdjustment: true });
  const elseLvl = mkLevel('All other comparisons', 'ELSE', { isTerminalElse: true });
  if (preset === 'exact') return [nullPlain, exact, elseLvl];
  if (preset === 'levenshtein' || preset === 'damerau_levenshtein') {
    const fn = preset === 'levenshtein' ? 'levenshtein' : 'damerau_levenshtein';
    return [
      mkLevel('Null', buildSentinelNullSql(col, fn, cast), { isSentinelHoisted: true }),
      exact,
      mkLevel(`${fn} <= 1`, `${fn}(${cl}, ${cr}) <= 1`),
      mkLevel(`${fn} <= 2`, `${fn}(${cl}, ${cr}) <= 2`),
      elseLvl,
    ];
  }
  if (preset === 'dob') {
    const dobNull = cast
      ? nullPlain
      : mkLevel(
        'Null',
        `TRY_CAST("${c}_l" AS DATE) IS NULL OR TRY_CAST("${c}_r" AS DATE) IS NULL`,
        { isSentinelHoisted: true },
      );
    return [
      dobNull,
      mkLevel('Exact match', `"${c}_l" = "${c}_r"`),
      buildQuickComparisonLevel('date_diff', col, undefined, columnType),
      mkLevel(
        'Within 365 days',
        `abs(date_diff('day', TRY_CAST("${c}_l" AS DATE), TRY_CAST("${c}_r" AS DATE))) <= 365`,
      ),
      elseLvl,
    ];
  }
  if (preset === 'array_intersect') {
    return [
      mkLevel(
        'Null',
        `"${c}_l" IS NULL OR "${c}_r" IS NULL OR len("${c}_l") = 0 OR len("${c}_r") = 0`,
        { isSentinelHoisted: true },
      ),
      mkLevel('Overlap >= 1', `len(array_intersect("${c}_l", "${c}_r")) >= 1`),
      elseLvl,
    ];
  }
  if (preset === 'forename_surname') {
    return [
      mkLevel(
        'Null',
        `("${c}_l" IS NULL OR "${c}_r" IS NULL) AND ("${o}_l" IS NULL OR "${o}_r" IS NULL)`,
        { isSentinelHoisted: true },
      ),
      mkLevel(`Exact ${c} + ${o}`, `("${c}_l" = "${c}_r") AND ("${o}_l" = "${o}_r")`),
      buildQuickComparisonLevel('columns_reversed', col, otherCol, columnType),
      exact,
      elseLvl,
    ];
  }
  const jwNull = mkLevel('Null', buildSentinelNullSql(col, 'jaro_winkler_similarity', cast), {
    isSentinelHoisted: true,
  });
  const jw = [
    mkLevel('Jaro-Winkler >= 0.92', `jaro_winkler_similarity(${cl}, ${cr}) >= 0.92`),
    mkLevel('Jaro-Winkler >= 0.80', `jaro_winkler_similarity(${cl}, ${cr}) >= 0.80`),
  ];
  if (preset === 'name_phonetic') {
    return [jwNull, exact, ...jw, buildQuickComparisonLevel('dmetaphone', col, undefined, columnType), elseLvl];
  }
  return preset === 'name'
    ? [jwNull, exact, buildQuickComparisonLevel('columns_reversed', col, otherCol, columnType), ...jw, elseLvl]
    : [jwNull, exact, ...jw, elseLvl];
}

export function inferPresetForColumn(col: string): ComparisonPresetType {
  const low = col.toLowerCase();
  if (low.includes('dob') || low.includes('birth') || low.includes('date')) return 'dob';
  return low.includes('email')
    ? 'email'
    : low.includes('name') || low.includes('surname')
      ? 'name_phonetic'
      : 'jaro_winkler';
}

export function buildLibraryComparisonLevel(
  levelName: string,
  col: string,
  otherCol?: string,
  columnType?: string,
): ComparisonLevelItem {
  const c = col.replace(/"/g, '""');
  const o = (otherCol && otherCol !== col ? otherCol : col).replace(/"/g, '""');
  const cast = isNonStringColumnType(columnType);
  const cl = cast ? `CAST("${c}_l" AS VARCHAR)` : `"${c}_l"`;
  const cr = cast ? `CAST("${c}_r" AS VARCHAR)` : `"${c}_r"`;
  const key = levelName.trim().toLowerCase().replace(/[_\s-]+/g, '');
  if (key === 'exactmatchlevel' || key === 'literalmatchlevel') {
    return buildQuickComparisonLevel('exact', col, otherCol, columnType);
  }
  if (key === 'jarowinklerlevel') return buildQuickComparisonLevel('jaro_winkler', col, otherCol, columnType);
  if (key === 'jarolevel') return mkLevel('Jaro >= 0.90', `jaro_similarity(${cl}, ${cr}) >= 0.90`);
  if (key === 'levenshteinlevel' || key === 'pairwisestringdistancefunctionlevel') {
    return buildQuickComparisonLevel('levenshtein', col, otherCol, columnType);
  }
  if (key === 'dameraulevenshteinlevel') {
    return mkLevel('Damerau-Levenshtein <= 1', `damerau_levenshtein(${cl}, ${cr}) <= 1`);
  }
  if (key === 'jaccardlevel') return mkLevel('Jaccard >= 0.80', `jaccard(${cl}, ${cr}) >= 0.80`);
  if (key === 'columnsreversedlevel') return buildQuickComparisonLevel('columns_reversed', col, otherCol, columnType);
  if (key === 'arrayintersectlevel') {
    return mkLevel('Array intersect >= 1', `len(array_intersect("${c}_l", "${c}_r")) >= 1`);
  }
  if (key === 'arraysubsetlevel') {
    return mkLevel(
      'Array subset',
      `len("${c}_l") > 0 AND len("${c}_r") > 0 AND ` +
        `(len(array_intersect("${c}_l", "${c}_r")) = LEAST(len("${c}_l"), len("${c}_r")))`,
    );
  }
  if (key === 'absolutedatedifferencelevel') return buildQuickComparisonLevel('date_diff', col, otherCol, columnType);
  if (key === 'absolutetimedifferencelevel') {
    return mkLevel(
      'Within 60 seconds',
      `abs(date_diff('second', TRY_CAST("${c}_l" AS TIMESTAMP), TRY_CAST("${c}_r" AS TIMESTAMP))) <= 60`,
    );
  }
  if (key === 'absolutedifferencelevel' || key === 'distancefunctionlevel') {
    return mkLevel('Abs diff <= 5', `abs(TRY_CAST("${c}_l" AS DOUBLE) - TRY_CAST("${c}_r" AS DOUBLE)) <= 5`);
  }
  if (key === 'percentagedifferencelevel') {
    return mkLevel(
      'Pct diff <= 5%',
      `("${c}_l" = "${c}_r") OR abs(TRY_CAST("${c}_l" AS DOUBLE) - TRY_CAST("${c}_r" AS DOUBLE)) / ` +
        `NULLIF(GREATEST(abs(TRY_CAST("${c}_l" AS DOUBLE)), abs(TRY_CAST("${c}_r" AS DOUBLE))), 0) <= 0.05`,
    );
  }
  if (key === 'distanceinkmlevel') {
    if (!otherCol || !otherCol.trim() || otherCol === col) {
      throw new Error('DistanceInKMLevel requires a distinct partner column.');
    }
    return mkLevel(
      'Distance <= 10 km',
      `2 * 6371 * asin(LEAST(1.0, sqrt(` +
        `pow(sin(radians((TRY_CAST("${c}_r" AS DOUBLE) - TRY_CAST("${c}_l" AS DOUBLE)) / 2)), 2) + ` +
        `cos(radians(TRY_CAST("${c}_l" AS DOUBLE))) * cos(radians(TRY_CAST("${c}_r" AS DOUBLE))) * ` +
        `pow(sin(radians((TRY_CAST("${o}_r" AS DOUBLE) - TRY_CAST("${o}_l" AS DOUBLE)) / 2)), 2)` +
        `))) <= 10`,
    );
  }
  return mkLevel(levelName, `"${c}_l" = "${c}_r"`);
}
