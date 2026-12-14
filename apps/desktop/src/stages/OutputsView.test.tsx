import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { queryKeys } from '@/api/queryKeys';
import { useUIStore } from '@/state/useUIStore';
import { ClusterExplorer } from '@/features/dashboard/ClusterExplorer';
import { IncrementalMatchingView, OutputsView } from './OutputsView';

const { openDialogSpy, saveDialogSpy, isTauriSpy } = vi.hoisted(() => ({
  openDialogSpy: vi.fn<() => Promise<string | null>>(async () => null),
  saveDialogSpy: vi.fn<() => Promise<string | null>>(async () => null),
  isTauriSpy: vi.fn(() => false),
}));

vi.mock('@tauri-apps/api/core', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@tauri-apps/api/core')>()),
  isTauri: isTauriSpy,
}));
vi.mock('@tauri-apps/plugin-dialog', () => ({ open: openDialogSpy, save: saveDialogSpy }));

function setIncProject(id: string) {
  useUIStore.getState().setSelectedProject(id, {
    id,
    name: id,
    path: `C:/${id}`,
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 0,
    totalRows: 100,
  });
}
function resetOutputsTestState() {
  openDialogSpy.mockReset();
  openDialogSpy.mockResolvedValue(null);
  saveDialogSpy.mockReset();
  saveDialogSpy.mockResolvedValue(null);
  isTauriSpy.mockReturnValue(false);
  useUIStore.getState().resetUIStore();
  useUIStore.getState().setSelectedProject('proj_xlsx', {
    id: 'proj_xlsx',
    name: 'Excel Export Project',
    path: 'C:/proj_xlsx',
    linkMode: 'dedupe_only',
    activeModelVersion: 2,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 10,
    totalRows: 500,
  });
}

describe('IncrementalMatchingView concurrent resolve and candidate rendering', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('preserves resolved bridge state when loadBridges completes while handleResolve is in flight', async () => {
    setIncProject('proj_a');
    let bridgesCall = 0;
    let resolveInFlightBridge!: (r: Response) => void;
    let resolvePostRunBridges!: (r: Response) => void;

    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesCall += 1;
        if (bridgesCall === 2) {
          return new Promise<Response>((r) => {
            resolvePostRunBridges = r;
          });
        }
        if (bridgesCall >= 3) {
          return HttpResponse.json([
            { id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C_A', 'C_B'] },
            { id: 'br_2', record_id: 'rec_2', candidate_cluster_ids: ['C_C', 'C_D'] },
          ]);
        }
        return HttpResponse.json([{ id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C_A', 'C_B'] }]);
      }),
      http.post('*/api/v1/outputs/incremental', () => HttpResponse.json({ job_id: 'job_inc_concurrent' })),
      http.get('*/api/v1/jobs/job_inc_concurrent', () => HttpResponse.json({ status: 'done', result: { new_records_ingested: 2 } })),
      http.post('*/api/v1/outputs/bridges/:id/resolve', () => new Promise<Response>((r) => {
        resolveInFlightBridge = r;
      })),
    );

    renderWithProviders(<IncrementalMatchingView />);
    fireEvent.click(await screen.findByRole('button', { name: 'Attach to Cluster A' }));
    expect(screen.queryByRole('button', { name: 'Attach to Cluster A' })).toBeNull();

    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'C:/proj_a/delta.parquet' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));
    await waitFor(() => expect(resolvePostRunBridges).toBeTypeOf('function'));

    await act(async () => {
      resolvePostRunBridges(HttpResponse.json([
        { id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C_A', 'C_B'] },
        { id: 'br_2', record_id: 'rec_2', candidate_cluster_ids: ['C_C', 'C_D'] },
      ]));
    });

    const rec2 = await screen.findByText('rec_2');
    expect(rec2).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Ambiguous Bridges')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/1 pending/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('attach a')).toBeInstanceOf(HTMLElement);
    expect(screen.getAllByRole('button', { name: 'Attach to Cluster A' })).toHaveLength(1);

    await act(async () => {
      resolveInFlightBridge(HttpResponse.json({ status: 'ok' }));
    });

    const attachedCard = screen.getByText('Directly Attached').closest('.mantine-Paper-root');
    await waitFor(() => expect(attachedCard?.textContent).toContain('1'));
    expect(screen.getByText(/1 pending/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('attach a')).toBeInstanceOf(HTMLElement);
    expect(screen.getAllByRole('button', { name: 'Attach to Cluster A' })).toHaveLength(1);
  });

  it('renders real source_dataset, match_weights badges, and > 2 candidate cluster attach buttons', async () => {
    setIncProject('proj_multi_br');
    const payloads: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_3c',
            record_id: 'rec_3c',
            source_dataset: 'crm_delta',
            candidate_cluster_ids: ['C_1', 'C_2', 'C_3'],
            match_weights: { C_1: 6.42, C_2: 4.1, C_3: 2.85 },
          },
        ]),
      ),
      http.post('*/api/v1/outputs/bridges/:id/resolve', async ({ request }) => {
        payloads.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ bridge_id: 'br_3c', status: 'resolved' });
      }),
    );

    renderWithProviders(<IncrementalMatchingView />);
    const crmDelta = await screen.findByText('crm_delta');
    expect(crmDelta).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Weight: +6.4')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Weight: +4.1')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Weight: +2.9')).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('button', { name: 'Attach to Cluster A' })).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('button', { name: 'Attach to Cluster B' })).toBeInstanceOf(HTMLElement);
    const thirdBtn = screen.getByRole('button', { name: 'Attach C_3' });
    fireEvent.click(thirdBtn);

    await waitFor(() => expect(payloads).toEqual([{ action: 'attach', target_cluster_id: 'C_3' }]));
  });
});

describe('OutputsView Clusters & Graph and ClusterExplorer', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('renders cluster match weight summary cards and table on the Clusters & Graph tab', async () => {
    setIncProject('proj_weights');
    useUIStore.getState().setActiveStage('outputs', 'clusters');
    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ clusters_model_version: 'v1' })),
      http.get('*/api/v1/dashboard/cluster-metrics', () => HttpResponse.json({ total_clusters: 2, singletons: 0, multi_record_clusters: 2 })),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ total_records: 6 })),
      http.get('*/api/v1/outputs/clusters', () =>
        HttpResponse.json([
          { cluster_id: 'CL_W1', size: 20, density: 1.0, is_oversized_hairball: false, min_weight: 2.5, max_weight: 9.5, mean_weight: 2.5 },
          { cluster_id: 'CL_W2', size: 2, density: 1.0, is_oversized_hairball: false, min_weight: 20.0, max_weight: 20.0, mean_weight: 20.0 },
        ]),
      ),
    );

    renderWithProviders(<OutputsView />);

    const tbl = await screen.findByTestId('cluster-weight-summary-table');
    expect(tbl.textContent).toContain('CL_W1');
    expect(tbl.textContent).toContain('2.5');
    expect(tbl.textContent).toContain('CL_W2');
    expect(tbl.textContent).toContain('20.0');

    const cards = screen.getByTestId('cluster-weight-summary-cards');
    expect(cards.textContent).toContain('Min Match Weight');
    expect(cards.textContent).toContain('2.5');
    expect(cards.textContent).toContain('Mean Match Weight');
    expect(cards.textContent).toContain('2.6');
    expect(cards.textContent).toContain('Max Match Weight');
    expect(cards.textContent).toContain('20.0');
  });

  it('ClusterExplorer detail modal unions columns across all records when row 0 is narrower', async () => {
    setIncProject('proj_union_cols');
    server.use(
      http.get('*/api/v1/outputs/clusters', () =>
        HttpResponse.json([{ cluster_id: 'CL_MIX', size: 2, density: 1.0, is_oversized_hairball: false }]),
      ),
      http.get('*/api/v1/outputs/clusters/CL_MIX', () =>
        HttpResponse.json({
          records: [
            { unique_id: '101', __internal: 'hide_me' },
            { unique_id: '102', first_name: 'Alice', surname: 'Smith' },
          ],
          edges: [],
        }),
      ),
    );

    renderWithProviders(<ClusterExplorer modelVersion="1" />);
    fireEvent.click(await screen.findByText('CL_MIX'));

    const aliceText = await screen.findByText('Alice');
    expect(aliceText).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('first_name')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('surname')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('__internal')).toBeNull();
  });
});

describe('OutputsView custom source configuration and tab persistence', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('supports custom source_name, ingested source without file_path, model_version selection, and resets on project switch', async () => {
    setIncProject('proj_cfg_1');
    const postedBodies: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/projects/config', () => HttpResponse.json({ sources: [{ name: 'ingested_delta' }, { name: 'customers' }] })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 'v1', applied: false }, { version: 'v2', applied: true }] })),
      http.get('*/api/v1/outputs/bridges', () => HttpResponse.json([])),
      http.post('*/api/v1/outputs/incremental', async ({ request }) => {
        postedBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ job_id: `job_inc_${postedBodies.length}` });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done', result: { new_records_ingested: 4 } })),
    );

    renderWithProviders(<IncrementalMatchingView />);
    const srcInput = screen.getByRole('textbox', { name: 'Delta source name' }) as HTMLInputElement;
    const modelSelect = screen.getByLabelText('Incremental model version') as HTMLSelectElement;
    const runBtn = screen.getByRole('button', { name: /Run Incremental Match/i });

    await waitFor(() => expect(modelSelect.value).toBe('v2'));
    expect(srcInput.value).toBe('incoming_delta');
    expect(runBtn.hasAttribute('disabled')).toBe(true);

    fireEvent.change(srcInput, { target: { value: 'ingested_delta' } });
    expect(runBtn.hasAttribute('disabled')).toBe(false);
    fireEvent.change(modelSelect, { target: { value: 'v1' } });
    fireEvent.click(runBtn);

    await waitFor(() => expect(postedBodies).toHaveLength(1));
    expect(postedBodies[0]).toEqual({ file_path: '', source_name: 'ingested_delta', model_version: 'v1' });

    act(() => {
      setIncProject('proj_cfg_2');
    });
    await waitFor(() => expect(srcInput.value).toBe('incoming_delta'));
    await waitFor(() => expect(modelSelect.value).toBe('v2'));

    fireEvent.change(srcInput, { target: { value: 'custom_batch' } });
    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'C:/delta/batch.parquet' } });
    fireEvent.click(runBtn);

    await waitFor(() => expect(postedBodies).toHaveLength(2));
    expect(postedBodies[1]).toEqual({ file_path: 'C:/delta/batch.parquet', source_name: 'custom_batch', model_version: 'v2' });

    act(() => {
      setIncProject('proj_cfg_1');
    });
    await waitFor(() => expect(srcInput.value).toBe('incoming_delta'));
    await waitFor(() => expect(modelSelect.value).toBe('v2'));
  });

  it('retains KPI stats and resolved bridge cards across OutputsView tab switches with real array /outputs/bridges contract', async () => {
    setIncProject('proj_tab_persist');
    useUIStore.getState().setActiveStage('outputs', 'incremental');
    let pendingBridges: Array<Record<string, unknown>> = [];

    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ clusters_model_version: 'v1', clusters_count: 271 })),
      http.get('*/api/v1/dashboard/cluster-metrics', () => HttpResponse.json({ total_clusters: 271, singletons: 70, multi_record_clusters: 201 })),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ total_records: 1006 })),
      http.get('*/api/v1/outputs/clusters', () => HttpResponse.json([])),
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 42 })),
      http.get('*/api/v1/outputs/bridges', () => HttpResponse.json(pendingBridges)),
      http.post('*/api/v1/outputs/incremental', () => {
        pendingBridges = [{ id: 'br_9005', record_id: '9005', source_dataset: 'incoming_delta', candidate_cluster_ids: ['413', '575'], match_weights: { '413': 11.3, '575': 6.2 } }];
        return HttpResponse.json({ job_id: 'job_inc_real' });
      }),
      http.get('*/api/v1/jobs/job_inc_real', () =>
        HttpResponse.json({ status: 'done', params: { new_records_ingested: 6, directly_attached: 3, new_singletons: 2, bridge_items_queued: 1 } }),
      ),
      http.post('*/api/v1/outputs/bridges/br_9005/resolve', () => {
        pendingBridges = [];
        return HttpResponse.json({ bridge_id: 'br_9005', status: 'resolved' });
      }),
    );

    const { queryClient } = renderWithProviders(<OutputsView />);
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');

    const srcInput = await screen.findByRole('textbox', { name: 'Delta source name' });
    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'C:/tmp/delta_b1.csv' } });
    fireEvent.change(srcInput, { target: { value: 'bad-source!' } });
    expect((screen.getByRole('button', { name: /Run Incremental Match/i }) as HTMLButtonElement).disabled).toBe(true);

    fireEvent.change(srcInput, { target: { value: 'incoming_delta' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));
    const bridgeHeader = await screen.findByText('Ambiguous Bridge Records (1 pending)');
    expect(bridgeHeader).toBeInstanceOf(HTMLElement);

    fireEvent.click(screen.getByRole('tab', { name: /Clusters & Graph/i }));
    await screen.findByTestId('cluster-weight-summary-cards');
    fireEvent.click(screen.getByRole('tab', { name: /Incremental Matching/i }));
    const bridgeHeader2 = await screen.findByText('Ambiguous Bridge Records (1 pending)');
    expect(bridgeHeader2).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('New Records Ingested').closest('.mantine-Paper-root')?.textContent).toContain('6');
    expect(screen.getByText('Directly Attached').closest('.mantine-Paper-root')?.textContent).toContain('3');
    expect(screen.getByText('New Singletons').closest('.mantine-Paper-root')?.textContent).toContain('2');

    invSpy.mockClear();
    fireEvent.click(screen.getByRole('button', { name: 'Merge Clusters A & B' }));
    await waitFor(() => expect(screen.getByText('Directly Attached').closest('.mantine-Paper-root')?.textContent).toContain('4'));
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.tables.all });

    fireEvent.click(screen.getByRole('tab', { name: /Export Datasets/i }));
    await screen.findByTestId('export-dataset-btn');
    fireEvent.click(screen.getByRole('tab', { name: /Incremental Matching/i }));
    const bridgeHeader3 = await screen.findByText('Ambiguous Bridge Records (0 pending)');
    expect(bridgeHeader3).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('merge')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Directly Attached').closest('.mantine-Paper-root')?.textContent).toContain('4');
  });
});

describe('OutputsView PA1-A9-04 incremental merge refresh & partial Focus hydration', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('reloads sibling bridge candidate clusters after merge while keeping merged bridge resolved and KPIs intact', async () => {
    setIncProject('proj_merge_refresh');
    let merged = false;
    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json(
          merged
            ? [{ id: 'br_sib', record_id: 'rec_sib', source_dataset: 'delta_s', candidate_cluster_ids: ['C_MERGED'] }]
            : [
                { id: 'br_1', record_id: 'rec_1', source_dataset: 'delta_s', candidate_cluster_ids: ['C_A', 'C_B'] },
                { id: 'br_sib', record_id: 'rec_sib', source_dataset: 'delta_s', candidate_cluster_ids: ['C_A', 'C_B'] },
              ],
        ),
      ),
      http.post('*/api/v1/outputs/bridges/br_1/resolve', () => {
        merged = true;
        return HttpResponse.json({ bridge_id: 'br_1', status: 'resolved' });
      }),
    );

    renderWithProviders(<IncrementalMatchingView />);
    await screen.findByText('Ambiguous Bridge Records (2 pending)');

    const mergeBtns = screen.getAllByRole('button', { name: 'Merge Clusters A & B' });
    fireEvent.click(mergeBtns[0]!);

    await waitFor(() => expect(screen.getByText('Cluster C_MERGED')).toBeInstanceOf(HTMLElement));
    expect(screen.getByText('Ambiguous Bridge Records (1 pending)')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('merge')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Directly Attached').closest('.mantine-Paper-root')?.textContent).toContain('1');
  });

  it('retains fulfilled cluster member pairs and adds synthetic fallback pair + warning on partial Focus Mode hydration failure', async () => {
    setIncProject('proj_partial_focus');
    const { useReviewStore } = await import('@/state/useReviewStore');
    const { showToast } = await import('@/lib/toast');
    useReviewStore.getState().resetReviewStore();
    const warnSpy = vi.spyOn(showToast, 'warning');

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_part',
            record_id: 'rec_in_1',
            source_dataset: 'delta_crm',
            candidate_cluster_ids: ['C_OK', 'C_ERR'],
            match_weights: { C_OK: 8.5, C_ERR: 5.2 },
          },
        ]),
      ),
      http.get('*/api/v1/outputs/clusters/C_OK', () =>
        HttpResponse.json({
          records: [{ unique_id: 'crm:mem_10', source_dataset: 'crm' }],
          edges: [],
        }),
      ),
      http.get('*/api/v1/outputs/clusters/C_ERR', () =>
        HttpResponse.json({ detail: 'DuckDB read error' }, { status: 500 }),
      ),
    );

    try {
      renderWithProviders(<IncrementalMatchingView />);
      const inspectBtn = await screen.findByTestId('inspect-bridge-focus-btn');
      fireEvent.click(inspectBtn);

      await waitFor(() => expect(useUIStore.getState().activeStage).toBe('review'));
      expect(useUIStore.getState().isFocusMode).toBe(true);
      expect(warnSpy).toHaveBeenCalledWith(expect.stringContaining('Loaded partial cluster details (1/2 clusters)'));

      const pairs = useReviewStore.getState().candidatePairs;
      expect(pairs).toEqual([
        { uid_l: 'rec_in_1', src_l: 'delta_crm', uid_r: 'mem_10', src_r: 'crm', matchWeight: 8.5 },
        { uid_l: 'rec_in_1', src_l: 'delta_crm', uid_r: 'C_ERR', src_r: 'delta_crm', isClusterSynthetic: true, matchWeight: 5.2 },
      ]);
    } finally {
      warnSpy.mockRestore();
      useReviewStore.getState().resetReviewStore();
    }
  });
});

describe('OutputsView pagination and >20 multi-record cluster weight KPIs', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('paginates >25 bridge cards, fetches limit=multi_record_clusters up to 5000 for KPIs & 50-row table, and shows — above 5000', async () => {
    setIncProject('proj_paged_bridges');
    const thirtyBridges = Array.from({ length: 30 }, (_, idx) => ({
      id: `br_pg_${String(idx + 1)}`,
      record_id: `rec_pg_${String(idx + 1)}`,
      source_dataset: 'delta_pg',
      candidate_cluster_ids: ['C_1', 'C_2'],
    }));
    server.use(http.get('*/api/v1/outputs/bridges', () => HttpResponse.json(thirtyBridges)));

    const { unmount } = renderWithProviders(<IncrementalMatchingView />);
    await screen.findByText('Showing 1–25 of 30');
    expect(screen.queryByText('rec_pg_26')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: '2' }));
    await screen.findByText('Showing 26–30 of 30');
    expect(screen.getByText('rec_pg_26')).toBeInstanceOf(HTMLElement);
    unmount();

    setIncProject('proj_55_multi');
    useUIStore.getState().setActiveStage('outputs', 'clusters');
    const seenLimits: number[] = [];
    const fiftyFiveMulti = Array.from({ length: 55 }, (_, idx) => ({
      cluster_id: `CL_M_${String(idx + 1)}`,
      size: 3,
      density: 1.0,
      is_oversized_hairball: false,
      min_weight: idx === 54 ? 1.2 : 3.0,
      max_weight: idx === 54 ? 9.8 : 5.0,
      mean_weight: 4.0,
    }));
    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ clusters_model_version: 'v1' })),
      http.get('*/api/v1/dashboard/cluster-metrics', () =>
        HttpResponse.json({ total_clusters: 125, singletons: 70, multi_record_clusters: 55 }),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ total_records: 235 })),
      http.get('*/api/v1/outputs/clusters', ({ request }) => {
        const lim = Number(new URL(request.url).searchParams.get('limit') ?? 20);
        seenLimits.push(lim);
        return HttpResponse.json(fiftyFiveMulti.slice(0, lim));
      }),
    );

    const { unmount: unmount2 } = renderWithProviders(<OutputsView />);
    const cards = await screen.findByTestId('cluster-weight-summary-cards');
    await waitFor(() => expect(cards.textContent).toContain('9.8'));
    expect(seenLimits).toContain(55);
    expect(cards.textContent).toContain('1.2');
    expect(cards.textContent).toContain('4.0');
    const tbl = screen.getByTestId('cluster-weight-summary-table');
    expect(tbl.textContent).toContain('55 clusters');
    expect(tbl.textContent).toContain('CL_M_1');
    expect(tbl.querySelectorAll('tbody tr').length).toBeLessThan(40);
    unmount2();

    setIncProject('proj_over_5k');
    useUIStore.getState().setActiveStage('outputs', 'clusters');
    seenLimits.length = 0;
    server.use(
      http.get('*/api/v1/dashboard/cluster-metrics', () =>
        HttpResponse.json({ total_clusters: 6000, singletons: 999, multi_record_clusters: 5001 }),
      ),
    );
    const { unmount: unmount3 } = renderWithProviders(<OutputsView />);
    const hugeCards = await screen.findByTestId('cluster-weight-summary-cards');
    await waitFor(() => expect(seenLimits).toContain(5000));
    expect(hugeCards.textContent).toContain('—');
    expect(hugeCards.textContent).not.toContain('1.2');
    unmount3();
  }, 20_000);
});

describe('OutputsView tab switching, export dataset modes, and fallback totals', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('switches across graph, export (pairs/posterior_mi), and incremental tabs with fallback metrics', async () => {
    useUIStore.getState().setSelectedProject('proj_tabs', {
      id: 'proj_tabs',
      name: 'Tabs Project',
      path: 'C:/proj_tabs',
      linkMode: 'dedupe_only',
      activeModelVersion: null,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
      totalRows: 50,
    });
    useUIStore.getState().setActiveStage('outputs', 'graph');
    server.use(
      http.get('*/api/v1/predict/status', () =>
        HttpResponse.json({ clusters_model_version: null, scored_pairs_count: 120, full_ready: true }),
      ),
      http.get('*/api/v1/dashboard/cluster-metrics', () => HttpResponse.json({ detail: 'none' }, { status: 404 })),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ detail: 'none' }, { status: 404 })),
      http.get('*/api/v1/outputs/clusters', () => HttpResponse.json({ not_an_array: true })),
      http.get('*/api/v1/outputs/bridges', () => HttpResponse.json([])),
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 42 })),
    );

    renderWithProviders(<OutputsView />);
    expect(screen.getByRole('tab', { name: /Clusters & Graph/i }).getAttribute('aria-selected')).toBe('true');

    fireEvent.click(screen.getByRole('tab', { name: /Export Datasets/i }));
    await waitFor(() =>
      expect(screen.getByRole('tab', { name: /Export Datasets/i }).getAttribute('aria-selected')).toBe('true'),
    );

    // Switch dataset radio options (clusters -> pairs -> posterior_mi) and verify selection
    const pairsRadio = (await screen.findByRole('radio', { name: 'Pairwise Links' })) as HTMLInputElement;
    fireEvent.click(pairsRadio);
    expect(pairsRadio.checked).toBe(true);

    const miRadio = screen.getByRole('radio', { name: 'Posterior MI (M=20)' }) as HTMLInputElement;
    fireEvent.click(miRadio);
    expect(miRadio.checked).toBe(true);

    fireEvent.click(screen.getByRole('tab', { name: /Incremental Matching/i }));
    await waitFor(() =>
      expect(screen.getByRole('tab', { name: /Incremental Matching/i }).getAttribute('aria-selected')).toBe('true'),
    );
  });
});
