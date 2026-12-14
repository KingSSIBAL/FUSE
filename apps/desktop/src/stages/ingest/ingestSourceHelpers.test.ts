// @vitest-environment node
import { describe, it, expect } from 'vitest';
import type { SourceCatalogEntry } from '@/api/generated/model';
import {
  buildStagedIngestItems,
  formatRejectedFilesMessage,
  hydrateSourceItems,
  inferFormat,
  isTermJob,
  type SourceFileItem,
} from './ingestSourceHelpers';

describe('ingestSourceHelpers pure normalization and staging logic', () => {
  it('infers formats across csv, tsv/tab, parquet/pq, xlsx, and checks terminal job statuses', () => {
    expect(inferFormat('a.xlsx')).toBe('xlsx');
    expect(inferFormat('a.parquet')).toBe('parquet');
    expect(inferFormat('a.pq')).toBe('parquet');
    expect(inferFormat('a.tsv')).toBe('tsv');
    expect(inferFormat('a.tab')).toBe('tsv');
    expect(inferFormat('a.csv')).toBe('csv');
    expect(isTermJob('done')).toBe(true);
    expect(isTermJob('completed')).toBe(true);
    expect(isTermJob('failed')).toBe(true);
    expect(isTermJob('cancelled')).toBe(true);
    expect(isTermJob('interrupted')).toBe(true);
    expect(isTermJob('running')).toBe(false);
  });

  it('hydrates source items with fallback name/path, legacy rowCount/size_bytes, and __none__ truth column', () => {
    const entries = [
      {
        name: 'people',
        file_path: 'C:/data/people.xlsx',
        file_size_bytes: 2048,
        row_count: 50,
        unique_id_col: 'uid',
        truth_col: '__none__',
      },
      {
        name: '',
        path: '',
        format: '',
        rowCount: 12,
        size_bytes: 512,
        truth_col: 'cluster',
      },
      {
        name: 'bare',
        total_rows: 7,
      },
    ] as unknown as SourceCatalogEntry[];

    const hydrated = hydrateSourceItems(entries);
    expect(hydrated[0]).toMatchObject({
      name: 'people',
      format: 'xlsx',
      sizeBytes: 2048,
      rowCount: 50,
      uniqueIdCol: 'uid',
      truthCol: '',
    });
    expect(hydrated[1]).toMatchObject({
      name: 'source_2',
      path: 'source_2',
      format: 'csv',
      sizeBytes: 512,
      rowCount: 12,
      uniqueIdCol: 'id',
      truthCol: 'cluster',
    });
    expect(hydrated[2]).toMatchObject({
      name: 'bare',
      path: 'bare',
      sizeBytes: 0,
      rowCount: 7,
    });
  });

  it('formats rejected .xls and unsupported file messages', () => {
    const msg = formatRejectedFilesMessage(['C:\\old\\legacy.xls', 'D:/raw/doc.json']);
    expect(msg).toContain('legacy.xls');
    expect(msg).toContain('doc.json');
    expect(formatRejectedFilesMessage(['plain.xls'])).toContain('plain.xls');
    expect(formatRejectedFilesMessage(['plain.txt'])).toContain('plain.txt');
  });

  it('deduplicates staged paths, reuses existing/pending names, and disambiguates numeric/duplicate stems', () => {
    const existing: SourceFileItem[] = [
      { id: 'ex_1', name: 'customers', path: 'C:/data/customers.csv', format: 'csv', sizeBytes: 100, rowCount: 10 },
    ];
    const pending = [
      {
        item: {
          id: 'p_1',
          name: 'pending_src',
          path: 'C:/data/pending.parquet',
          format: 'parquet' as const,
          sizeBytes: 0,
        },
      },
    ];

    const staged = buildStagedIngestItems(
      [
        'C:/data/customers.csv',
        'C:/data/customers.csv', // duplicate path skipped
        'C:/data/pending.parquet', // matches pending path
        'C:/other/customers.csv', // collides with existing name -> customers_2
        'C:/other/2026-sales.csv', // starts with digit -> src_2026_sales
        'C:/other/.csv', // empty sanitized stem -> source_6
      ],
      existing,
      pending,
    );

    expect(staged.map((s) => s.name)).toEqual([
      'customers',
      'pending_src',
      'customers_2',
      'src_2026_sales',
      'source_6',
    ]);
    expect(staged[0]?.id).toBe('ex_1');
    expect(staged[0]?.rowCount).toBe(10);
  });
});

describe('buildStagedIngestItems single-use iterable support (F-022)', () => {
  it('reuses pending source names when pendingValues is a single-use MapIterator (F-022)', () => {
    const pendingMap = new Map<string, { item: SourceFileItem }>([
      [
        'c:/data/pending.parquet',
        {
          item: {
            id: 'p_1',
            name: 'custom_pending_name',
            path: 'C:/data/pending.parquet',
            format: 'parquet',
            sizeBytes: 0,
          },
        },
      ],
    ]);

    const staged = buildStagedIngestItems(
      ['C:\\data\\pending.parquet', 'D:/other/custom_pending_name.csv'],
      [],
      pendingMap.values(),
    );

    expect(staged.map((s) => s.name)).toEqual(['custom_pending_name', 'custom_pending_name_2']);
  });
});
