import type { ProfileColumnStats } from '@/api/generated/model';
import { asStr } from '@/lib/format';

export interface ColumnProfileData {
  columnName: string;
  sourceDataset: string;
  semanticType?: string | undefined;
  totalCount: number;
  nullCount: number;
  nullPercentage: number;
  inferredType: string;
  avgLength?: number | undefined;
  minValue?: string | undefined;
  maxValue?: string | undefined;
  formatMaskPattern?: string | undefined;
  patterns?: string[] | undefined;
  distinctCount: number;
  distinctRatio: number;
  placeholderCount?: number | undefined;
  mixedScriptCount?: number | undefined;
  topValues: Array<{ value: string; count: number; percentage: number }>;
}

export const SEMANTIC_TYPES = [
  'person_name',
  'email',
  'phone',
  'date',
  'datetime',
  'postal_code',
  'address',
  'company_name',
  'numeric_id',
  'uuid',
  'id',
  'numeric',
  'categorical',
  'boolean',
  'url',
  'ip_address',
  'free_text',
  'unknown',
] as const;

export type SortField = 'columnName' | 'inferredType' | 'semanticType' | 'completeness' | 'distinctRatio';

export const PROFILE_HEADERS: ReadonlyArray<{ field: SortField; label: string; right?: boolean }> = [
  { field: 'columnName', label: 'Column' },
  { field: 'inferredType', label: 'DuckDB Type' },
  { field: 'semanticType', label: 'Semantic Type' },
  { field: 'completeness', label: 'Completeness' },
  { field: 'distinctRatio', label: 'Distinct', right: true },
];

function readExtra(obj: object, key: string): unknown {
  return Object.entries(obj).find(([k]) => k === key)?.[1];
}

export function mapProfileColumn(c: ProfileColumnStats, idx: number, src: string): ColumnProfileData {
  const totalCount = typeof c.total_count === 'number' ? c.total_count : 0;
  const nullCount = typeof c.null_count === 'number' ? c.null_count : 0;
  const distinctCount = typeof c.distinct_count === 'number' ? c.distinct_count : 0;
  const junk = c.junk_stats;
  const extraSem = readExtra(c, 'semantic_type');
  const sem =
    typeof c.suggested_semantic_type === 'string'
      ? c.suggested_semantic_type
      : typeof extraSem === 'string'
        ? extraSem
        : undefined;
  const topRaw = c.top_frequencies ?? readExtra(c, 'top_values');
  const phRaw = junk?.placeholder_count ?? readExtra(c, 'placeholder_count');
  const mixedRaw = junk?.mixed_script_count ?? readExtra(c, 'mixed_script_count');
  const extraAvg = readExtra(c, 'avg_length');
  const avgLen =
    typeof c.avg_string_length === 'number'
      ? c.avg_string_length
      : typeof extraAvg === 'number'
        ? extraAvg
        : undefined;
  const rawMin = c.min_value as string | number | null | undefined;
  const rawMax = c.max_value as string | number | null | undefined;
  const minVal = typeof rawMin === 'string' && rawMin ? rawMin : typeof rawMin === 'number' ? String(rawMin) : undefined;
  const maxVal = typeof rawMax === 'string' && rawMax ? rawMax : typeof rawMax === 'number' ? String(rawMax) : undefined;
  const rawPats: unknown[] = [
    ...(Array.isArray(c.patterns) ? c.patterns : []),
    ...(Array.isArray(junk?.detected_patterns) ? junk.detected_patterns : []),
  ];
  const pats = Array.from(new Set(rawPats.filter((x): x is string => typeof x === 'string' && Boolean(x))));
  const extraMask = readExtra(c, 'format_mask_pattern');
  const mask = typeof extraMask === 'string' && extraMask ? extraMask : pats[0];
  const extraDistRatio = readExtra(c, 'distinct_ratio');
  const topValues = Array.isArray(topRaw)
    ? topRaw.map((item) => {
        const rec = item as { value?: unknown; count?: unknown; percentage?: unknown };
        return {
          value: asStr(rec.value, ''),
          count: typeof rec.count === 'number' ? rec.count : 0,
          percentage: typeof rec.percentage === 'number' ? rec.percentage : 0,
        };
      })
    : [];

  return {
    columnName:
      asStr(c.column) || asStr(readExtra(c, 'column_name')) || asStr(readExtra(c, 'columnName')) || `col_${String(idx)}`,
    sourceDataset: asStr(readExtra(c, 'source_dataset'), src),
    ...(sem ? { semanticType: sem } : {}),
    totalCount,
    nullCount,
    nullPercentage:
      typeof c.null_percentage === 'number'
        ? c.null_percentage
        : totalCount > 0
          ? (nullCount / totalCount) * 100
          : 0,
    inferredType: asStr(c.dtype) || asStr(readExtra(c, 'inferred_type')) || 'VARCHAR',
    ...(avgLen !== undefined ? { avgLength: avgLen } : {}),
    ...(minVal !== undefined ? { minValue: minVal } : {}),
    ...(maxVal !== undefined ? { maxValue: maxVal } : {}),
    ...(mask ? { formatMaskPattern: mask } : {}),
    ...(pats.length > 0 ? { patterns: pats } : {}),
    distinctCount,
    distinctRatio:
      typeof extraDistRatio === 'number'
        ? extraDistRatio
        : totalCount > 0
          ? distinctCount / totalCount
          : 0,
    placeholderCount: typeof phRaw === 'number' ? phRaw : 0,
    ...(typeof mixedRaw === 'number' ? { mixedScriptCount: mixedRaw } : {}),
    topValues,
  };
}
