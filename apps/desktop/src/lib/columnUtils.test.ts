import React from 'react';
import { describe, it, expect, vi, afterEach } from 'vitest';
import fc from 'fast-check';
import { renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { ApiClient } from '@/api/client';
import {
  buildProjectConfig,
  buildTableSchemaResponse,
  buildTableSummary,
  getGetProjectConfigApiV1ProjectsConfigGetMockHandler,
  getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler,
  getListTablesApiV1TablesGetMockHandler,
} from '@/test/mswTyped';
import {
  EXCLUDED_AUTO_MAPPING_COLUMNS,
  getProjectColumnsQueryKey,
  getRegisteredProjectId,
  isGroundTruthOrInternalColumn,
  markDownstreamStale,
  registerProjectIdGetter,
  registerStaleHandler,
  useProjectColumns,
} from './columnUtils';

const ENDPOINT = {
  port: 8001,
  token: 'tok',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
};

function makeWrapper() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
    React.createElement(QueryClientProvider, { client: qc }, children);
  return { qc, wrapper };
}

describe('columnUtils helpers and query key', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('registers and invokes staleHandler and projectIdGetter safely', () => {
    const staleSpy = vi.fn();
    registerStaleHandler(staleSpy);
    markDownstreamStale('normalize', 'Rule changed');
    expect(staleSpy).toHaveBeenCalledWith('normalize', 'Rule changed');

    registerProjectIdGetter(() => 'proj_reg');
    expect(getRegisteredProjectId()).toBe('proj_reg');
    registerProjectIdGetter(() => null);
    expect(getRegisteredProjectId()).toBeNull();
  });

  it('pins the exact EXCLUDED_AUTO_MAPPING_COLUMNS members and size', () => {
    expect(EXCLUDED_AUTO_MAPPING_COLUMNS.size).toBe(16);
    expect(Array.from(EXCLUDED_AUTO_MAPPING_COLUMNS)).toStrictEqual([
      'cluster',
      'ground_truth',
      'rec_id',
      '__raw_rec_id',
      '__fuse_truth_cluster',
      'unique_id',
      'source_dataset',
      'source_id',
      '__source_id',
      '__fuse_uid',
      '__row',
      'cluster_id',
      'pair_id',
      'clerical_match_score',
      'match_weight',
      'match_probability',
    ]);
    for (const col of ['cluster', 'unique_id', 'match_weight', 'match_probability', 'pair_id'] as const) {
      expect(EXCLUDED_AUTO_MAPPING_COLUMNS.has(col)).toBe(true);
    }
  });

  it('builds project-scoped column query keys with default includeInternal=false', () => {
    expect(getProjectColumnsQueryKey('p1')).toEqual(['projects', 'config', 'p1', 'columns', false]);
    expect(getProjectColumnsQueryKey(null, true)).toEqual(['projects', 'config', 'columns', true]);
    expect(getProjectColumnsQueryKey(undefined, false)).toEqual(['projects', 'config', 'columns', false]);
  });

  it('detects ground truth, internal, prefix, whitespace/case, and invalid column names', () => {
    expect(isGroundTruthOrInternalColumn(null)).toBe(false);
    expect(isGroundTruthOrInternalColumn(undefined)).toBe(false);
    expect(isGroundTruthOrInternalColumn('')).toBe(false);
    expect(isGroundTruthOrInternalColumn('   ')).toBe(false);
    expect(isGroundTruthOrInternalColumn(123 as unknown as string)).toBe(false);
    expect(isGroundTruthOrInternalColumn('first_name')).toBe(false);

    for (const col of EXCLUDED_AUTO_MAPPING_COLUMNS) {
      expect(isGroundTruthOrInternalColumn(`  ${col.toUpperCase()}  `)).toBe(true);
    }
    expect(isGroundTruthOrInternalColumn('__FUSE_custom')).toBe(true);
    expect(isGroundTruthOrInternalColumn('__RAW_email')).toBe(true);
  });

  it('satisfies fast-check case/whitespace/prefix invariants for isGroundTruthOrInternalColumn and query keys', () => {
    const excludedList = Array.from(EXCLUDED_AUTO_MAPPING_COLUMNS);
    fc.assert(
      fc.property(
        fc.constantFrom(...excludedList),
        fc.stringMatching(/^[ \t]{0,4}$/),
        fc.stringMatching(/^[ \t]{0,4}$/),
        fc.boolean(),
        (col, pre, post, upper) => {
          const variant = `${pre}${upper ? col.toUpperCase() : col.toLowerCase()}${post}`;
          expect(isGroundTruthOrInternalColumn(variant)).toBe(true);
        },
      ),
      { numRuns: 100 },
    );

    fc.assert(
      fc.property(
        fc.constantFrom('__fuse_', '__FUSE_', '__raw_', '__RAW_'),
        fc.stringMatching(/^[a-zA-Z0-9_]{0,20}$/),
        (prefix, suffix) => {
          expect(isGroundTruthOrInternalColumn(` ${prefix}${suffix} `)).toBe(true);
        },
      ),
      { numRuns: 80 },
    );

    fc.assert(
      fc.property(
        fc.stringMatching(/^[a-z][a-z0-9_]{1,20}$/).filter(
          (name) => !EXCLUDED_AUTO_MAPPING_COLUMNS.has(name.toLowerCase()),
        ),
        (userCol) => {
          expect(isGroundTruthOrInternalColumn(userCol)).toBe(false);
          expect(isGroundTruthOrInternalColumn(userCol.toUpperCase())).toBe(false);
        },
      ),
      { numRuns: 100 },
    );

    fc.assert(
      fc.property(
        fc.option(fc.stringMatching(/^[a-z0-9_-]{1,16}$/), { nil: null }),
        fc.boolean(),
        (projId, includeInternal) => {
          const k1 = getProjectColumnsQueryKey(projId, includeInternal);
          const k2 = getProjectColumnsQueryKey(projId, includeInternal);
          expect(k1).toEqual(k2);
          expect(k1[k1.length - 1]).toBe(includeInternal);
          expect(k1[k1.length - 2]).toBe('columns');
        },
      ),
      { numRuns: 80 },
    );
  });
});

describe('useProjectColumns discovery, filtering, and error fallback', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    registerProjectIdGetter(() => null);
  });

  it('disables query when client or activeProjectId is missing and falls back to registered projectId when omitted', async () => {
    const client = new ApiClient(ENDPOINT);
    const { wrapper } = makeWrapper();

    let fetched = 0;
    server.use(
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() => {
        fetched += 1;
        return buildProjectConfig({ sources: [{ name: 'users', columns: ['email', 'cluster'] }] });
      }),
      getListTablesApiV1TablesGetMockHandler(() => []),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({ table_name: 'users', columns: [] }),
      ),
    );

    const { result: noClient } = renderHook(() => useProjectColumns(null, false, 'p1'), { wrapper });
    expect(noClient.current).toEqual([]);
    expect(fetched).toBe(0);

    registerProjectIdGetter(() => 'proj_active');
    const { result: explicitNull } = renderHook(() => useProjectColumns(client, false, null), { wrapper });
    expect(explicitNull.current).toEqual([]);
    expect(fetched).toBe(0);

    const { result: fromGetter } = renderHook(() => useProjectColumns(client), { wrapper });
    await waitFor(() => expect(fromGetter.current).toEqual(['email']));
    expect(fetched).toBe(1);
  });

  it('merges config columns, mappings, {tables} object with table_name, filters internal views, dedupes src_, and supports includeInternal=true', async () => {
    const client = new ApiClient(ENDPOINT);
    const { wrapper } = makeWrapper();
    const schemaTargets: string[] = [];

    server.use(
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({
          sources: [
            {
              name: 'customers',
              columns: ['__fuse_uid', 'last_name'],
              mapping: { raw_given: 'first_name', __raw_id: 'unique_id' },
            },
            {
              name: 'no_cols_src',
            },
          ],
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/tables', () =>
        HttpResponse.json({
          tables: [
            { name: 'src_customers' },
            { name: 'raw_items' },
            { name: 'items' },
            { name: 'user_profile_id' },
            { name: 'clusters_archive' },
            { name: 'clustersx' },
            { name: 'scoredx' },
            { table_name: 'orders' },
            { table_name: 'PROFILE_orders' },
            { name: 'tf_first_name' },
            { name: 'clusters' },
            { name: 'CLUSTERS_v2' },
            { name: 'edges_v1' },
            { name: 'graph_v1' },
            { name: 'scored' },
            { name: 'SCORED_v1' },
            { name: 'pool_v1' },
            { name: '_tmp' },
            { name: '__splink_m' },
          ],
        }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(({ params }) => {
        const tbl = String(params.tableName);
        schemaTargets.push(tbl);
        if (tbl === 'src_customers') {
          return buildTableSchemaResponse({
            table_name: tbl,
            columns: [
              { name: 'city', type: 'VARCHAR', nullable: true, primary_key: false },
              { name: 'cluster', type: 'BIGINT', nullable: false, primary_key: false },
            ],
          });
        }
        if (tbl === 'orders') {
          return buildTableSchemaResponse({
            table_name: tbl,
            columns: [{ name: 'amount', type: 'DOUBLE', nullable: true, primary_key: false }],
          });
        }
        return buildTableSchemaResponse({ table_name: tbl, columns: [] });
      }),
    );

    const { result: filtered } = renderHook(() => useProjectColumns(client, false, 'p_merge'), { wrapper });
    await waitFor(() => expect(filtered.current).toEqual(['amount', 'city', 'first_name', 'last_name', 'raw_given']));
    expect(schemaTargets.sort()).toEqual(['clustersx', 'items', 'no_cols_src', 'orders', 'raw_items', 'scoredx', 'src_customers', 'user_profile_id']);

    const { result: withInternal } = renderHook(() => useProjectColumns(client, true, 'p_merge'), { wrapper });
    await waitFor(() =>
      expect(withInternal.current).toEqual([
        '__fuse_uid',
        '__raw_id',
        'amount',
        'city',
        'cluster',
        'first_name',
        'last_name',
        'raw_given',
        'unique_id',
      ]),
    );
  });
});

describe('useProjectColumns discovery fallback and error propagation', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    registerProjectIdGetter(() => null);
  });

  it('probes default schema when both config and tables fail, succeeds if default schema succeeds, and does not probe default when tables succeed empty', async () => {
    const client = new ApiClient(ENDPOINT);
    const { wrapper } = makeWrapper();
    const schemaCalls: string[] = [];

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => new HttpResponse(null, { status: 500 })),
      http.get('http://127.0.0.1:8001/api/v1/tables', () => new HttpResponse(null, { status: 500 })),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(({ params }) => {
        schemaCalls.push(String(params.tableName));
        return buildTableSchemaResponse({
          table_name: 'default',
          columns: [
            { name: 'zip', type: 'VARCHAR', nullable: true, primary_key: false },
            { name: 'unique_id', type: 'VARCHAR', nullable: false, primary_key: true },
          ],
        });
      }),
    );

    const { result: fallbackRes } = renderHook(() => useProjectColumns(client, false, 'p_fallback'), { wrapper });
    await waitFor(() => expect(fallbackRes.current).toEqual(['zip']));
    expect(schemaCalls).toEqual(['default']);

    schemaCalls.length = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => new HttpResponse(null, { status: 500 })),
      getListTablesApiV1TablesGetMockHandler(() => [] as ReturnType<typeof buildTableSummary>[]),
    );
    const { result: emptyTablesRes } = renderHook(() => useProjectColumns(client, false, 'p_empty_tbl'), { wrapper });
    await waitFor(() => expect(emptyTablesRes.current).toEqual([]));
    expect(schemaCalls).toEqual([]);
  });

  it('throws when config, tables, and default schema all fail', async () => {
    const client = new ApiClient(ENDPOINT);
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, children);

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => new HttpResponse(null, { status: 500 })),
      http.get('http://127.0.0.1:8001/api/v1/tables', () => new HttpResponse(null, { status: 500 })),
      http.get('http://127.0.0.1:8001/api/v1/tables/default/schema', () => new HttpResponse(null, { status: 500 })),
    );

    renderHook(() => useProjectColumns(client, false, 'p_all_fail'), { wrapper });
    await waitFor(() => {
      const state = qc.getQueryState(getProjectColumnsQueryKey('p_all_fail', false));
      expect(state?.status).toBe('error');
      expect(state?.error).toBeInstanceOf(Error);
    });
  });
});

describe('columnUtils mutation edge cases', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    registerProjectIdGetter(() => null);
  });

  it('safely handles null staleHandler without throwing', () => {
    registerStaleHandler(null as unknown as Parameters<typeof registerStaleHandler>[0]);
    expect(() => markDownstreamStale('normalize', 'no-op')).not.toThrow();
  });

  it('safely handles null projectIdGetter in useProjectColumns when projectId is omitted', () => {
    registerProjectIdGetter(null as unknown as () => string | null);
    expect(getRegisteredProjectId()).toBeUndefined();
    const client = new ApiClient(ENDPOINT);
    const { wrapper } = makeWrapper();
    const { result } = renderHook(() => useProjectColumns(client), { wrapper });
    expect(result.current).toEqual([]);
  });

  it('handles missing sources/tables/columns payloads, empty source names, standalone src_ tables, and schema failure', async () => {
    const client = new ApiClient(ENDPOINT);
    const { wrapper } = makeWrapper();
    const schemaCalls: string[] = [];

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () =>
        HttpResponse.json({ sources: [{ name: '', columns: ['alpha'] }] }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/tables', () =>
        HttpResponse.json({ tables: [{ name: 'src_solo' }, { name: 'broken_tbl' }] }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/tables/:tableName/schema', ({ params }) => {
        const tbl = String(params.tableName);
        schemaCalls.push(tbl);
        if (tbl === 'src_solo') return HttpResponse.json({ table_name: tbl });
        return new HttpResponse(null, { status: 500 });
      }),
    );

    const { result } = renderHook(() => useProjectColumns(client, false, 'p_edges'), { wrapper });
    await waitFor(() => expect(result.current).toEqual(['alpha']));
    expect(schemaCalls.sort()).toEqual(['broken_tbl', 'src_solo']);
  });

  it('handles empty config and tables objects without probing default', async () => {
    const client = new ApiClient(ENDPOINT);
    const { wrapper } = makeWrapper();
    const schemaCalls: string[] = [];

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => HttpResponse.json({})),
      http.get('http://127.0.0.1:8001/api/v1/tables', () => HttpResponse.json({})),
      http.get('http://127.0.0.1:8001/api/v1/tables/:tableName/schema', ({ params }) => {
        schemaCalls.push(String(params.tableName));
        return HttpResponse.json({ columns: [] });
      }),
    );

    const { result } = renderHook(() => useProjectColumns(client, false, 'p_empty_objs'), { wrapper });
    await waitFor(() => expect(result.current).toEqual([]));
    expect(schemaCalls).toEqual([]);
  });

  it('propagates the underlying ApiError from failed discovery instead of generic fallback error', async () => {
    const client = new ApiClient(ENDPOINT);
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, children);

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () =>
        HttpResponse.json({ title: 'ConfigDown', detail: 'cfg fail' }, { status: 503 }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/tables', () =>
        HttpResponse.json({ title: 'TablesDown', detail: 'tbl fail' }, { status: 503 }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/tables/default/schema', () =>
        HttpResponse.json({ title: 'SchemaDown', detail: 'unique schema err' }, { status: 503 }),
      ),
    );

    renderHook(() => useProjectColumns(client, false, 'p_err_prop'), { wrapper });
    await waitFor(() => {
      const state = qc.getQueryState(getProjectColumnsQueryKey('p_err_prop', false));
      expect(state?.status).toBe('error');
      expect(state?.error?.message).toContain('unique schema err');
    });
  });
});

describe('columnUtils Stryker survivor regressions (lib-column-utils)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    registerProjectIdGetter(() => null);
  });

  it('returns exactly [] (not a placeholder) when disabled / before data arrives', () => {
    const client = new ApiClient(ENDPOINT);
    const { wrapper } = makeWrapper();
    const { result: noClient } = renderHook(() => useProjectColumns(null, false, 'p_disabled_a'), { wrapper });
    expect(noClient.current).toStrictEqual([]);
    const { result: noProject } = renderHook(() => useProjectColumns(client, false, null), { wrapper });
    expect(noProject.current).toStrictEqual([]);
  });

  it('anchors INTERNAL_VIEW_RE at start and matches bare clusters/scored, but not clustersx/scoredx', async () => {
    const client = new ApiClient(ENDPOINT);
    const { wrapper } = makeWrapper();
    const schemaCalls: string[] = [];

    server.use(
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() => buildProjectConfig({ sources: [] })),
      http.get('http://127.0.0.1:8001/api/v1/tables', () =>
        HttpResponse.json({
          tables: [
            { name: 'my_profile_data' },
            { name: 'customer_tf_table' },
            { name: 'clusters' },
            { name: 'scored' },
            { name: 'clusters_v2' },
            { name: 'scored_v1' },
            { name: 'clustersx' },
            { name: 'scoredx' },
          ],
        }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(({ params }) => {
        const tbl = String(params.tableName);
        schemaCalls.push(tbl);
        return buildTableSchemaResponse({
          table_name: tbl,
          columns: tbl === 'my_profile_data'
            ? [{ name: 'marker_col', type: 'VARCHAR', nullable: true, primary_key: false }]
            : [],
        });
      }),
    );

    const { result } = renderHook(() => useProjectColumns(client, false, 'p_internal_anchor'), { wrapper });
    await waitFor(() => expect(result.current).toStrictEqual(['marker_col']));
    expect([...schemaCalls].sort()).toStrictEqual(['clustersx', 'customer_tf_table', 'my_profile_data', 'scoredx']);
  });

  it('dedupes src_ against the sliced name, including the chained src_src_ case', async () => {
    const client = new ApiClient(ENDPOINT);
    const { wrapper } = makeWrapper();
    const schemaCalls: string[] = [];
    const schemaHandler = getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(({ params }) => {
      const tbl = String(params.tableName);
      schemaCalls.push(tbl);
      return buildTableSchemaResponse({
        table_name: tbl,
        columns: [{ name: 'marker_col', type: 'VARCHAR', nullable: true, primary_key: false }],
      });
    });

    server.use(
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() => buildProjectConfig({ sources: [] })),
      http.get('http://127.0.0.1:8001/api/v1/tables', () =>
        HttpResponse.json({ tables: [{ name: 'people' }, { name: 'src_people' }] }),
      ),
      schemaHandler,
    );
    const simple = renderHook(() => useProjectColumns(client, false, 'p_src_simple'), { wrapper });
    await waitFor(() => expect(simple.result.current).toStrictEqual(['marker_col']));
    // Actual line-111 behavior: src_people present => its slice "people" is deleted, src_people kept.
    expect([...schemaCalls].sort()).toStrictEqual(['src_people']);

    schemaCalls.length = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/tables', () =>
        HttpResponse.json({
          tables: [{ name: 'src_src_people' }, { name: 'src_people' }, { name: 'people' }],
        }),
      ),
      schemaHandler,
    );
    const chained = renderHook(() => useProjectColumns(client, false, 'p_src_chain'), { wrapper });
    await waitFor(() => expect(chained.result.current).toStrictEqual(['marker_col']));
    expect([...schemaCalls].sort()).toStrictEqual(['src_src_people']);
  });

  it('does not probe default when config yields a real source even if table discovery fails', async () => {
    const client = new ApiClient(ENDPOINT);
    const { wrapper } = makeWrapper();
    const schemaCalls: string[] = [];

    server.use(
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 'real_src', columns: ['alpha'] }] }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/tables', () => new HttpResponse(null, { status: 500 })),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(({ params }) => {
        const tbl = String(params.tableName);
        schemaCalls.push(tbl);
        return buildTableSchemaResponse({ table_name: tbl, columns: [] });
      }),
    );

    const { result } = renderHook(() => useProjectColumns(client, false, 'p_no_default_when_src'), { wrapper });
    await waitFor(() => expect(result.current).toStrictEqual(['alpha']));
    expect(schemaCalls).toStrictEqual(['real_src']);
    expect(schemaCalls).not.toContain('default');
  });
});

describe('columnUtils fresh dynamic import (module-level constants)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    registerProjectIdGetter(() => null);
  });

  it('evaluates module-level constants cleanly on fresh dynamic import', async () => {
    vi.resetModules();
    const FreshReact = await import('react');
    const { QueryClient: FreshQueryClient, QueryClientProvider: FreshQueryClientProvider } =
      await import('@tanstack/react-query');
    const { renderHook: freshRenderHook, waitFor: freshWaitFor } = await import('@testing-library/react');
    const fresh = await import('./columnUtils');

    expect(fresh.EXCLUDED_AUTO_MAPPING_COLUMNS.size).toBe(16);
    expect(fresh.EXCLUDED_AUTO_MAPPING_COLUMNS.has('cluster')).toBe(true);
    expect(fresh.EXCLUDED_AUTO_MAPPING_COLUMNS.has('match_weight')).toBe(true);

    const client = new ApiClient(ENDPOINT);
    const qc = new FreshQueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      FreshReact.createElement(FreshQueryClientProvider, { client: qc }, children);
    const { result: disabledRes } = freshRenderHook(
      () => fresh.useProjectColumns(null, false, 'p_fresh_disabled'),
      { wrapper },
    );
    expect(disabledRes.current).toStrictEqual([]);

    const schemaCalls: string[] = [];
    server.use(
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() => buildProjectConfig({ sources: [] })),
      http.get('http://127.0.0.1:8001/api/v1/tables', () =>
        HttpResponse.json({
          tables: [
            { name: 'my_profile_data' },
            { name: 'clusters' },
            { name: 'scored' },
            { name: 'clustersx' },
            { name: 'scoredx' },
          ],
        }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(({ params }) => {
        const tbl = String(params.tableName);
        schemaCalls.push(tbl);
        return buildTableSchemaResponse({
          table_name: tbl,
          columns: tbl === 'my_profile_data'
            ? [{ name: 'fresh_col', type: 'VARCHAR', nullable: true, primary_key: false }]
            : [],
        });
      }),
    );

    const { result } = freshRenderHook(() => fresh.useProjectColumns(client, false, 'p_fresh_regex'), { wrapper });
    await freshWaitFor(() => expect(result.current).toStrictEqual(['fresh_col']));
    expect([...schemaCalls].sort()).toStrictEqual(['clustersx', 'my_profile_data', 'scoredx']);
  });
});
