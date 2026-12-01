export interface SourceFileItem {
  id: string;
  name: string;
  path: string;
  format: 'csv' | 'tsv' | 'parquet' | 'xlsx';
  sizeBytes: number;
  rowCount?: number | undefined;
  uniqueIdCol?: string | undefined;
  truthCol?: string | undefined;
}

export interface ColumnMappingPair {
  id: string;
  sourceLCol: string;
  sourceRCol: string;
  canonicalName: string;
  semanticType: string;
  isMapped: boolean;
}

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
  placeholderPercentage?: number | undefined;
  mixedScriptCount?: number | undefined;
  topValues: Array<{ value: string; count: number; percentage: number }>;
}

export const ALLOWED_EXTS = ['.csv', '.tsv', '.tab', '.parquet', '.pq', '.xlsx'];

export const SEMANTIC_TYPES = [
  'person_name', 'email', 'phone', 'date', 'datetime', 'postal_code', 'address',
  'company_name', 'numeric_id', 'uuid', 'id', 'numeric', 'categorical', 'boolean',
  'url', 'ip_address', 'free_text', 'unknown',
] as const;

export type SortField = 'columnName' | 'inferredType' | 'semanticType' | 'completeness' | 'distinctRatio';

export const PROFILE_HEADERS: ReadonlyArray<{ field: SortField; label: string; right?: boolean }> = [
  { field: 'columnName', label: 'Column' },
  { field: 'inferredType', label: 'DuckDB Type' },
  { field: 'semanticType', label: 'Semantic Type' },
  { field: 'completeness', label: 'Completeness' },
  { field: 'distinctRatio', label: 'Distinct', right: true },
];

export const asStr = (v: unknown, fb = ''): string => (typeof v === 'string' && v ? v : fb);

export const inferFormat = (p: string): SourceFileItem['format'] => {
  const ext = p.split('.').pop()?.toLowerCase();
  return ext === 'parquet' || ext === 'pq' ? 'parquet' : ext === 'xlsx' ? 'xlsx' : ext === 'tsv' || ext === 'tab' ? 'tsv' : 'csv';
};

export const isTermJob = (st?: string): boolean =>
  st === 'completed' || st === 'done' || st === 'failed' || st === 'cancelled' || st === 'interrupted';

export const sanitizeCanon = (raw: string, fb: string): string =>
  (raw.trim() || fb).replace(/[^A-Za-z0-9_]/g, '_').replace(/^([0-9])/, 'col_$1');

export function mapRawColumn(c: Record<string, unknown>, idx: number, src: string): ColumnProfileData {
  const totalCount = typeof c.total_count === 'number' ? c.total_count : 0;
  const nullCount = typeof c.null_count === 'number' ? c.null_count : 0;
  const distinctCount = typeof c.distinct_count === 'number' ? c.distinct_count : 0;
  const junk = c.junk_stats as { placeholder_count?: number; mixed_script_count?: number; detected_patterns?: unknown } | undefined;
  const sem = typeof c.suggested_semantic_type === 'string'
    ? c.suggested_semantic_type
    : typeof c.semantic_type === 'string'
      ? c.semantic_type
      : undefined;
  const topRaw = (c.top_frequencies as ColumnProfileData['topValues'] | undefined) ?? c.top_values;
  const phRaw = junk?.placeholder_count ?? c.placeholder_count;
  const mixedRaw = junk?.mixed_script_count ?? c.mixed_script_count;
  const avgLen = typeof c.avg_string_length === 'number' ? c.avg_string_length : typeof c.avg_length === 'number' ? c.avg_length : undefined;
  const minVal = typeof c.min_value === 'string' && c.min_value ? c.min_value : typeof c.min_value === 'number' ? String(c.min_value) : undefined;
  const maxVal = typeof c.max_value === 'string' && c.max_value ? c.max_value : typeof c.max_value === 'number' ? String(c.max_value) : undefined;
  const rawPats: unknown[] = [
    ...(Array.isArray(c.patterns) ? (c.patterns as unknown[]) : []),
    ...(Array.isArray(junk?.detected_patterns) ? (junk.detected_patterns as unknown[]) : []),
  ];
  const pats = Array.from(new Set(rawPats.filter((x): x is string => typeof x === 'string' && Boolean(x))));
  const mask = typeof c.format_mask_pattern === 'string' && c.format_mask_pattern ? c.format_mask_pattern : pats[0];
  return {
    columnName: asStr(c.column) || asStr(c.column_name) || asStr(c.columnName) || `col_${String(idx)}`,
    sourceDataset: typeof c.source_dataset === 'string' ? c.source_dataset : src,
    ...(sem ? { semanticType: sem } : {}),
    totalCount,
    nullCount,
    nullPercentage: typeof c.null_percentage === 'number' ? c.null_percentage : totalCount > 0 ? (nullCount / totalCount) * 100 : 0,
    inferredType: asStr(c.dtype) || asStr(c.inferred_type) || 'VARCHAR',
    ...(avgLen !== undefined ? { avgLength: avgLen } : {}),
    ...(minVal !== undefined ? { minValue: minVal } : {}),
    ...(maxVal !== undefined ? { maxValue: maxVal } : {}),
    ...(mask ? { formatMaskPattern: mask } : {}),
    ...(pats.length > 0 ? { patterns: pats } : {}),
    distinctCount,
    distinctRatio: typeof c.distinct_ratio === 'number' ? c.distinct_ratio : totalCount > 0 ? distinctCount / totalCount : 0,
    placeholderCount: typeof phRaw === 'number' ? phRaw : 0,
    ...(typeof mixedRaw === 'number' ? { mixedScriptCount: mixedRaw } : {}),
    topValues: Array.isArray(topRaw) ? (topRaw as ColumnProfileData['topValues']) : [],
  };
}
