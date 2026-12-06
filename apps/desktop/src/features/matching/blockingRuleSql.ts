import type { Operator, RuleGroupType, RuleType } from 'react-querybuilder';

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

export function branchReferencesColumn(sql: string, col: string): boolean {
  const escaped = col.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const pattern = new RegExp(`(?:[lr]\\."${escaped}"|[lr]\\.${escaped}\\b|"${escaped}"|\\b${escaped}\\b)`, 'i');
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
      dmetaphone: [`double_metaphone(${l})[1] = double_metaphone(${r})[1]`, `DMetaphone(${c})`],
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
