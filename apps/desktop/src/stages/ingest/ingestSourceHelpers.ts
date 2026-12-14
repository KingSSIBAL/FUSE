import type { SourceCatalogEntry } from '@/api/generated/model';
import { asStr } from '@/lib/format';
import { normalizePath } from '../ProjectsView';
import type { StagedIngestItem } from './PreIngestPreviewModal';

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

export const ALLOWED_EXTS = ['.csv', '.tsv', '.tab', '.parquet', '.pq', '.xlsx'];

export const inferFormat = (p: string): SourceFileItem['format'] => {
  const ext = p.split('.').pop()?.toLowerCase();
  return ext === 'parquet' || ext === 'pq'
    ? 'parquet'
    : ext === 'xlsx'
      ? 'xlsx'
      : ext === 'tsv' || ext === 'tab'
        ? 'tsv'
        : 'csv';
};

export const isTermJob = (st?: string): boolean =>
  st === 'completed' || st === 'done' || st === 'failed' || st === 'cancelled' || st === 'interrupted';

function readLegacyProp(obj: object, key: string): unknown {
  return Object.entries(obj).find(([k]) => k === key)?.[1];
}

export function hydrateSourceItems(srcs: SourceCatalogEntry[]): SourceFileItem[] {
  return srcs.map((s, i) => {
    const name = asStr(s.name, `source_${String(i + 1)}`);
    const p = asStr(s.file_path) || asStr(s.path) || name;
    const truth = asStr(s.truth_col);
    const format = (asStr(s.format) || inferFormat(p)) as SourceFileItem['format'];
    const rawRows =
      s.row_count ??
      readLegacyProp(s, 'rowCount') ??
      readLegacyProp(s, 'total_rows') ??
      readLegacyProp(s, 'totalRows');
    const rawSize = s.file_size_bytes ?? readLegacyProp(s, 'size_bytes');
    return {
      id: `src_${String(i)}_${name}`,
      name,
      path: p,
      format,
      sizeBytes: typeof rawSize === 'number' ? rawSize : 0,
      ...(typeof rawRows === 'number' ? { rowCount: rawRows } : {}),
      uniqueIdCol: asStr(s.unique_id_col, 'id'),
      truthCol: truth !== '__none__' ? truth : '',
    };
  });
}

function sanitizeSourceName(raw: string, idx: number): string {
  return raw.replace(/\.[^.]+$/, '').replace(/[^A-Za-z0-9_]/g, '_').replace(/^([0-9])/, 'src_$1') || `source_${String(idx + 1)}`;
}

export function formatRejectedFilesMessage(rejected: string[]): string {
  const xls = rejected.filter((p) => p.toLowerCase().endsWith('.xls')).map((p) => p.split(/[\\/]/).pop() ?? p);
  const other = rejected.filter((p) => !p.toLowerCase().endsWith('.xls')).map((p) => p.split(/[\\/]/).pop() ?? p);
  return [
    xls.length > 0
      ? `Legacy Excel format (.xls) is not supported (${xls.join(', ')}). Please open the file in Excel and Save As .xlsx before importing.`
      : '',
    other.length > 0
      ? `Unsupported file format: ${other.join(', ')}. Supported formats: CSV/TSV (.csv, .tsv, .tab), Parquet (.parquet, .pq), and Excel (.xlsx).`
      : '',
  ]
    .filter(Boolean)
    .join(' ');
}

export function buildStagedIngestItems(
  validPaths: string[],
  existingSources: SourceFileItem[],
  pendingValues: Iterable<{ item: SourceFileItem }>,
): StagedIngestItem[] {
  const pendingByPath = new Map<string, string>();
  const usedNames = new Set(existingSources.map((s) => s.name.toLowerCase()));
  for (const pend of pendingValues) {
    usedNames.add(pend.item.name.toLowerCase());
    const normPend = normalizePath(pend.item.path);
    if (!pendingByPath.has(normPend)) pendingByPath.set(normPend, pend.item.name);
  }
  const seenPaths = new Set<string>();
  const newItems: StagedIngestItem[] = [];
  for (const [i, p] of validPaths.entries()) {
    const normP = normalizePath(p);
    if (seenPaths.has(normP)) continue;
    seenPaths.add(normP);
    const existing = existingSources.find((s) => normalizePath(s.path) === normP);
    const pendingName = pendingByPath.get(normP);
    const stem = sanitizeSourceName(p.split(/[\\/]/).pop() || `source_${String(i + 1)}`, i);
    let name = existing?.name ?? pendingName ?? stem;
    let n = 2;
    if (!existing && !pendingName && usedNames.has(name.toLowerCase())) {
      while (usedNames.has(`${stem}_${String(n)}`.toLowerCase())) n += 1;
      name = `${stem}_${String(n)}`;
    }
    usedNames.add(name.toLowerCase());
    newItems.push({
      id: existing?.id ?? `src_${String(Date.now())}_${String(i)}`,
      name,
      path: p,
      format: inferFormat(p),
      sizeBytes: existing?.sizeBytes ?? 0,
      ...(existing?.rowCount !== undefined ? { rowCount: existing.rowCount } : {}),
    });
  }
  return newItems;
}
