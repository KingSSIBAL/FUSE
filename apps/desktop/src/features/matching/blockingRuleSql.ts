import type { Operator, RuleGroupType, RuleType } from 'react-querybuilder';
import type { ComparisonConfig, MacroDefinition } from '@/api/generated/model';

export type BlockingPattern =
  | 'exact'
  | 'prefix3'
  | 'prefix1'
  | 'year'
  | 'dmetaphone'
  | 'soundex'
  | 'token_sort'
  | 'array_intersect'
  | 'swapped';

export interface BlockingRuleItem {
  id: string;
  sql: string;
  description: string;
  cachedPairsCount: number;
  skewEstimate?: number | undefined;
  isEquiJoinAnchored: boolean;
  enabled: boolean;
  arraysToExplode?: string[] | undefined;
}

export function isChartSpecRecord(val: unknown): val is Record<string, unknown> {
  return Boolean(val && typeof val === 'object' && !Array.isArray(val));
}

export const BLOCKING_OPERATORS: Operator[] = [
  { name: 'exact', label: 'Exact (l.col = r.col)' },
  { name: 'prefix3', label: '3-Char Prefix (1..3)' },
  { name: 'prefix1', label: '1st Initial (1..1)' },
  { name: 'year', label: 'Year / 4-Char (1..4)' },
  { name: 'dmetaphone', label: 'Double Metaphone' },
  { name: 'soundex', label: 'Soundex' },
  { name: 'token_sort', label: 'Token Sort Exact' },
  { name: 'array_intersect', label: 'Array Intersect (explode)' },
  { name: 'swapped', label: 'Swapped Columns (l.A = r.B)' },
];

export const COMBINATORS = [
  { name: 'and', label: 'AND' },
  { name: 'or', label: 'OR (split pass)' },
];

export function escapeSqlIdentifier(ident: string, fallback = 'first_name'): string {
  return (ident.replace(/\0/g, '').trim() || fallback).replace(/"/g, '""');
}

const escapeRegExp = (value: string): string => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

export function branchReferencesColumn(sql: string, col: string): boolean {
  const rawEsc = escapeRegExp(col);
  const sqlEsc = escapeRegExp(col.replace(/"/g, '""'));
  const pattern = new RegExp(`(?:[lr]\\."${sqlEsc}"|[lr]\\.${rawEsc}\\b|"${sqlEsc}"|\\b${rawEsc}\\b)`, 'i');
  return pattern.test(sql);
}

export function buildBlockingClause(
  col: string,
  op: BlockingPattern,
  swapCol?: string,
): { sql: string; label: string } {
  const c = escapeSqlIdentifier(col, 'first_name');
  const l = `CAST(l."${c}" AS VARCHAR)`;
  const r = `CAST(r."${c}" AS VARCHAR)`;
  const o = escapeSqlIdentifier(swapCol && swapCol !== col ? swapCol : col, col);
  const ts = (v: string) => `array_to_string(list_sort(str_split(LOWER(TRIM(${v})), ' ')), ' ')`;
  const [sql, label] = (
    {
      exact: [`l."${c}" = r."${c}"`, `Exact ${c}`],
      prefix3: [`substr(${l}, 1, 3) = substr(${r}, 1, 3)`, `3-char ${c}`],
      prefix1: [`substr(${l}, 1, 1) = substr(${r}, 1, 1)`, `1st-char ${c}`],
      year: [`substr(${l}, 1, 4) = substr(${r}, 1, 4)`, `Year(${c})`],
      dmetaphone: [`fuse_double_metaphone(${l})[1] = fuse_double_metaphone(${r})[1]`, `DMetaphone(${c})`],
      soundex: [`soundex(${l}) = soundex(${r})`, `Soundex(${c})`],
      token_sort: [`${ts(l)} = ${ts(r)}`, `TokenSort(${c})`],
      array_intersect: [`len(array_intersect(l."${c}", r."${c}")) >= 1`, `ArrayExplode(${c})`],
      swapped: [`l."${c}" = r."${o}" AND l."${o}" = r."${c}"`, `Swapped ${c} / ${o}`],
    } satisfies Record<BlockingPattern, [string, string]>
  )[op];
  return { sql, label };
}

export function queryToBlockingSql(group: RuleGroupType, allCols: readonly string[]) {
  const explodeSet = new Set<string>();
  const evalGroup = (g: RuleGroupType, nested: boolean): { sql: string; desc: string } => {
    const comb = g.combinator === 'or' ? 'OR' : 'AND';
    const items =
      g.rules.length > 0
        ? g.rules
        : [{ field: allCols[0] ?? 'first_name', operator: 'exact', value: '' } satisfies RuleType];
    const parts = items.map((entry) => {
      if ('rules' in entry) return evalGroup(entry, true);
      const col = entry.field || allCols[0] || 'first_name';
      const op = (entry.operator || 'exact') as BlockingPattern;
      if (op === 'array_intersect') explodeSet.add(col);
      const swapCol =
        typeof entry.value === 'string' && entry.value !== col && allCols.includes(entry.value)
          ? entry.value
          : allCols.find((x) => x !== col);
      const built = buildBlockingClause(col, op, swapCol);
      return { sql: built.sql, desc: built.label };
    });
    const joined = parts.map((p) => p.sql).join(` ${comb} `);
    return {
      sql: nested && parts.length > 1 ? `(${joined})` : joined,
      desc: parts.map((p) => p.desc).join(comb === 'OR' ? ' OR ' : ' + '),
    };
  };
  const res = evalGroup(group, false);
  return { sql: res.sql, description: res.desc, arraysToExplode: Array.from(explodeSet) };
}

export function sanitizeRuleFields(
  ruleList: (RuleType | RuleGroupType)[],
  validCols: readonly string[],
  fallbackCol: string,
): { rules: (RuleType | RuleGroupType)[]; changed: boolean } {
  let changed = false;
  const updated = ruleList.map((item) => {
    if ('rules' in item) {
      const nested = sanitizeRuleFields(item.rules, validCols, fallbackCol);
      if (nested.changed) {
        changed = true;
        return { ...item, rules: nested.rules };
      }
      return item;
    }
    if (!validCols.includes(item.field)) {
      changed = true;
      return { ...item, field: fallbackCol };
    }
    return item;
  });
  return { rules: updated, changed };
}

export function mapRawBlockingRules(
  res: Array<{
    id?: unknown;
    rule_sql?: unknown;
    sql?: unknown;
    cached_pairs_count?: unknown;
    description?: unknown;
    is_equi_join_anchored?: unknown;
    enabled?: boolean;
    arrays_to_explode?: unknown;
  }>,
): BlockingRuleItem[] {
  return res.map((r, idx) => {
    const rawSql = r.rule_sql ?? r.sql;
    const sql = typeof rawSql === 'string' ? rawSql.trim() : '';
    const explode = Array.isArray(r.arrays_to_explode)
      ? r.arrays_to_explode.filter((x): x is string => typeof x === 'string')
      : undefined;
    return {
      id: typeof r.id === 'string' && r.id ? r.id : `blk_${idx}`,
      sql,
      cachedPairsCount: Number(r.cached_pairs_count) || 0,
      description: typeof r.description === 'string' && r.description ? r.description : `Rule ${idx + 1}`,
      isEquiJoinAnchored:
        typeof r.is_equi_join_anchored === 'boolean' ? r.is_equi_join_anchored && Boolean(sql) : Boolean(sql),
      enabled: r.enabled ?? true,
      ...(explode?.length ? { arraysToExplode: explode } : {}),
    };
  });
}

export interface RareTokenJwWarning {
  columns: string[];
  message: string;
}

const RARE_TOKEN_STEP_NAMES = new Set(['rare_token_idf', 'idf_rare_tokens', 'b1_idf']);
const ORDER_INVARIANT_MACRO_STEPS = new Set([
  'token_sort',
  'string_sort',
  'sorted_tokens',
  'org_simhash_128',
  'simhash_128',
  's2_br',
]);
const DMETA_MACRO_STEPS = new Set(['double_metaphone', 'dmeta']);
const JW_SQL_RE = /\bjaro_winkler(?:_similarity)?\s*\(/i;
const STRICT_ORDER_INVARIANT_SQL_RE =
  /\b(?:org_simhash_128|simhash_128|s2_br|token_sort|list_sort|array_sort|jaccard|columns_reversed|bit_count)\b|_s2br\b/i;
const ARRAY_OVERLAP_SQL_RE = /\b(?:array_intersect|list_intersect|array_has_any|list_has_any)\b/i;
const DMETA_SQL_RE = /\b(?:fuse_)?double_metaphone\s*\(|_dmeta(?:_[lr])?\b/i;
const ORDER_INVARIANT_LABEL_RE =
  /\b(?:org_simhash|simhash|s2_?br|token[\s_-]*sort|jaccard|array[\s_-]*intersect|columns?[\s_-]*reversed|reversed)\b/i;
const ARRAY_INTERSECT_REF_RE =
  /\b(?:array_intersect|list_intersect|array_has_any|list_has_any)\s*\([^)]*\b[lr]\.(?:"((?:[^"]|"")+)"|([a-zA-Z0-9_]+))/gi;

function collectMacroOutputCols(macros: readonly MacroDefinition[], stepNames: ReadonlySet<string>): Set<string> {
  const cols = new Set<string>();
  for (const m of macros) {
    const hasStep = (m.steps ?? []).some(
      (st) => st.enabled !== false && stepNames.has((st.type ?? '').trim().toLowerCase()),
    );
    const out = (m.output_column ?? '').trim().toLowerCase();
    if (hasStep && out) cols.add(out);
  }
  return cols;
}

function isRareTokenColumn(col: string, rareMacroCols: ReadonlySet<string>): boolean {
  const low = col.trim().toLowerCase();
  return Boolean(low) && (low.endsWith('_rare_tokens') || rareMacroCols.has(low));
}

function sqlReferencesAnyColumn(sql: string, cols: ReadonlySet<string>): boolean {
  if (cols.size === 0) return false;
  for (const col of cols) {
    const rawEsc = escapeRegExp(col);
    const sqlEsc = escapeRegExp(col.replace(/"/g, '""'));
    if (new RegExp(`(?:"${sqlEsc}_[lr]"|\\b${rawEsc}_[lr]\\b|[lr]\\."${sqlEsc}"|[lr]\\.${rawEsc}\\b)`, 'i').test(sql)) {
      return true;
    }
  }
  return false;
}

function isOrderInvariantSql(sql: string, dmetaMacroCols: ReadonlySet<string>): boolean {
  if (STRICT_ORDER_INVARIANT_SQL_RE.test(sql)) return true;
  if (!ARRAY_OVERLAP_SQL_RE.test(sql)) return false;
  return !DMETA_SQL_RE.test(sql) && !sqlReferencesAnyColumn(sql, dmetaMacroCols);
}

export function detectRareTokenJwWarning(
  rules: readonly BlockingRuleItem[],
  comparisons: readonly ComparisonConfig[],
  macros: readonly MacroDefinition[],
): RareTokenJwWarning | null {
  const rareMacroCols = collectMacroOutputCols(macros, RARE_TOKEN_STEP_NAMES);
  const rareBlockingCols: string[] = [];
  const seenCols = new Set<string>();
  const addRareCol = (raw: string) => {
    const col = raw.trim();
    const low = col.toLowerCase();
    if (col && !seenCols.has(low) && isRareTokenColumn(col, rareMacroCols)) {
      seenCols.add(low);
      rareBlockingCols.push(col);
    }
  };

  for (const r of rules) {
    if (!r.enabled) continue;
    for (const col of r.arraysToExplode ?? []) addRareCol(col);
    for (const m of r.sql.matchAll(ARRAY_INTERSECT_REF_RE)) addRareCol((m[1] ? m[1].replace(/""/g, '"') : m[2]) ?? '');
  }
  if (rareBlockingCols.length === 0) return null;

  const orderInvariantMacroCols = collectMacroOutputCols(macros, ORDER_INVARIANT_MACRO_STEPS);
  const dmetaMacroCols = collectMacroOutputCols(macros, DMETA_MACRO_STEPS);
  let hasPlainJw = false;
  let hasOrderInvariant = false;

  for (const comp of comparisons) {
    const outCol = (comp.output_column_name ?? '').trim();
    if (
      orderInvariantMacroCols.has(outCol.toLowerCase()) ||
      STRICT_ORDER_INVARIANT_SQL_RE.test(outCol) ||
      ORDER_INVARIANT_LABEL_RE.test(comp.comparison_description ?? '')
    ) {
      hasOrderInvariant = true;
    }
    for (const lvl of comp.comparison_levels ?? []) {
      if (lvl.is_null_level) continue;
      const sql = lvl.sql_condition ?? '';
      const lbl = `${lvl.label ?? ''} ${lvl.label_for_charts ?? ''}`;
      if (
        isOrderInvariantSql(sql, dmetaMacroCols) ||
        ORDER_INVARIANT_LABEL_RE.test(lbl) ||
        sqlReferencesAnyColumn(sql, orderInvariantMacroCols)
      ) {
        hasOrderInvariant = true;
      }
      if (JW_SQL_RE.test(sql)) hasPlainJw = true;
    }
  }

  if (!hasPlainJw || hasOrderInvariant) return null;
  return {
    columns: rareBlockingCols,
    message:
      'B1 rare-token IDF blocking recalls reordered multi-token names, but plain Jaro-Winkler alone cannot rank reordered tokens and degrades PR-AUC. Add a token-order-invariant comparator (e.g., org_simhash_128 / S2_br, token_sort, jaccard, array_intersect, or columns_reversed) in Comparison Levels.',
  };
}
