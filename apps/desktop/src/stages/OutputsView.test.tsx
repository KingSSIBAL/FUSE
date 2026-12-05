import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { createTestQueryClient, renderWithProviders } from '@/test/utils';
import { queryKeys } from '@/api/queryKeys';
import { useUIStore } from '@/state/useUIStore';
import { ClusterExplorer } from '@/features/dashboard/ClusterExplorer';
import { ExportPanel, IncrementalMatchingView, OutputsView } from './OutputsView';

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

describe('OutputsView ExportPanel Excel and Tauri save()', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('dispatches xlsx export to /api/v1/outputs/export/excel with Tauri save() destination_path', async () => {
    saveDialogSpy.mockResolvedValue('C:/Exports/resolved_clusters.xlsx');
    let genericExportCalled = false;
    let excelBody: Record<string, unknown> | null = null;

    server.use(
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 77, splink_version: '5.0.0', duckdb_version: '1.5.6' })),
      http.post('*/api/v1/outputs/export', () => {
        genericExportCalled = true;
        return HttpResponse.json({ job_id: 'job_wrong' });
      }),
      http.post('*/api/v1/outputs/export/excel', async ({ request }) => {
        excelBody = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ job_id: 'job_xlsx_1' });
      }),
      http.get('*/api/v1/jobs/job_xlsx_1', () =>
        HttpResponse.json({
          status: 'done',
          params: { resolved_path: 'C:/proj_xlsx/exports/resolved_clusters.xlsx' },
        }),
      ),
    );

    renderWithProviders(<ExportPanel totalRows={500} activeModelVersion={2} clustersModelVersion={2} />);
    await screen.findByText(/UK RAP #77/);
    isTauriSpy.mockReturnValue(true);

    fireEvent.click(screen.getByRole('button', { name: /Microsoft Excel \(\.xlsx\)/i }));
    fireEvent.click(screen.getByTestId('export-dataset-btn'));

    await waitFor(() => {
      expect(saveDialogSpy).toHaveBeenCalledWith({
        defaultPath: 'C:/proj_xlsx/exports/clusters_v2.xlsx',
        filters: [{ name: 'XLSX', extensions: ['xlsx'] }],
      });
      expect(genericExportCalled).toBe(false);
      expect(excelBody).toEqual({
        export_type: 'clusters',
        format: 'xlsx',
        destination_path: 'C:/Exports/resolved_clusters.xlsx',
        sanitize_formulas: true,
        model_version: '2',
      });
    });
    const successMsg = await screen.findByText(/Exported 500 rows to C:\/proj_xlsx\/exports\/resolved_clusters\.xlsx with \.lineage\.json provenance\./i);
    expect(successMsg).toBeInstanceOf(HTMLElement);
  });

  it('has no accessibility violations in OutputsView', async () => {
    setIncProject('proj_axe_outputs');
    useUIStore.getState().setActiveStage('outputs', 'clusters');
    server.use(
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 77, splink_version: '5.0.0', duckdb_version: '1.5.6' })),
      http.get('*/api/v1/outputs/bridges', () => HttpResponse.json([])),
      http.get('*/api/v1/dashboard/cluster-metrics', () => HttpResponse.json({ total_clusters: 2, singletons: 0, multi_record_clusters: 2 })),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ total_records: 6 })),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ clusters_model_version: 'v1' })),
      http.get('*/api/v1/outputs/clusters', () => HttpResponse.json([])),
    );
    const { container } = renderWithProviders(<OutputsView />);
    const mainTitle = await screen.findByRole('heading', { level: 1, name: 'Clusters, Incremental Linkage & Output Export' });
    expect(mainTitle).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('OutputsView ExportPanel double-submit and size defaults', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('guards ExportPanel handleExport against double-submit during save() and ignores stale A->B->A runs', async () => {
    let resolveSave!: (v: string | null) => void;
    let resolveJobA!: (r: Response) => void;
    let exportPosts = 0;
    const switchProject = (id: string) => {
      useUIStore.getState().setSelectedProject(id, {
        id,
        name: id,
        path: `C:/${id}`,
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
    };

    saveDialogSpy.mockImplementation(() => new Promise<string | null>((r) => {
      resolveSave = r;
    }));
    server.use(
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 77, splink_version: '5.0.0', duckdb_version: '1.5.6' })),
      http.post('*/api/v1/outputs/export', () => {
        exportPosts += 1;
        return HttpResponse.json({ job_id: 'job_exp_a' });
      }),
      http.get('*/api/v1/jobs/job_exp_a', () => new Promise<Response>((r) => {
        resolveJobA = r;
      })),
    );

    renderWithProviders(<ExportPanel totalRows={500} activeModelVersion={2} clustersModelVersion={2} />);
    await screen.findByText(/UK RAP #77/);
    isTauriSpy.mockReturnValue(true);

    const exportBtn = screen.getByTestId('export-dataset-btn');
    fireEvent.click(exportBtn);
    fireEvent.click(exportBtn);

    await waitFor(() => expect(resolveSave).toBeTypeOf('function'));
    expect(exportBtn.textContent).toContain('Streaming Export...');
    expect(saveDialogSpy).toHaveBeenCalledTimes(1);

    await act(async () => {
      resolveSave('C:/Exports/proj_a.parquet');
    });
    await waitFor(() => expect(resolveJobA).toBeTypeOf('function'));
    expect(exportPosts).toBe(1);

    act(() => {
      switchProject('proj_b');
      switchProject('proj_xlsx');
    });
    expect(exportBtn.textContent).toContain('Export as PARQUET');
    await act(async () => {
      resolveJobA(HttpResponse.json({ status: 'done' }));
    });

    expect(screen.queryByText(/Exported 500 rows/i)).toBeNull();
  });

  it('defaults ExportPanel totalRows to 0 without fake MB and marks est. size when > 0', async () => {
    server.use(http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 42 })));
    const first = renderWithProviders(<ExportPanel />);
    const zeroMsg = await screen.findByText('0 records');
    expect(zeroMsg).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/24,500|MB/)).toBeNull();
    first.unmount();

    renderWithProviders(<ExportPanel totalRows={500} />);
    const estMsg = await screen.findByText(/est\. ~0\.1 MB \(500 records\)/);
    expect(estMsg).toBeInstanceOf(HTMLElement);
  });
});

describe('IncrementalMatchingView resolve and browse guards', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('guards IncrementalMatchingView handleResolve against double-submit and guards Browse File dialog on project switch', async () => {
    setIncProject('proj_a');
    let resolvePosts = 0;
    let resolvePostResp!: (r: Response) => void;
    let resolveDialog!: (v: string | null) => void;

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json(
          useUIStore.getState().selectedProject === 'proj_a'
            ? [{ id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C_A', 'C_B'], match_weights: { C_A: 3.1, C_B: 2.9 } }]
            : [],
        ),
      ),
      http.post('*/api/v1/outputs/bridges/:id/resolve', () => {
        resolvePosts += 1;
        return new Promise<Response>((r) => {
          resolvePostResp = r;
        });
      }),
    );

    renderWithProviders(<IncrementalMatchingView />);
    const attachBtn = await screen.findByRole('button', { name: 'Attach to Cluster A' });

    fireEvent.click(attachBtn);
    fireEvent.click(attachBtn);
    await waitFor(() => expect(resolvePosts).toBe(1));
    expect(screen.queryByRole('button', { name: 'Attach to Cluster A' })).toBeNull();

    openDialogSpy.mockImplementation(() => new Promise<string | null>((r) => {
      resolveDialog = r;
    }));
    fireEvent.click(screen.getByRole('button', { name: /Browse File/i }));
    await waitFor(() => expect(resolveDialog).toBeTypeOf('function'));

    act(() => {
      setIncProject('proj_b');
    });
    await act(async () => {
      resolveDialog('C:/proj_a/late_delta.parquet');
      resolvePostResp(HttpResponse.json({ detail: 'Conflict' }, { status: 409 }));
    });

    expect((screen.getByLabelText('Delta file path') as HTMLInputElement).value).toBe('');
    expect(resolvePosts).toBe(1);
  });

  it('guards IncrementalMatchingView handleRun against double-submit and ignores stale A->B->A completions', async () => {
    setIncProject('proj_a');
    let runPosts = 0;
    let bridgesGets = 0;
    let resolveRunJob!: (r: Response) => void;

    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesGets += 1;
        return HttpResponse.json({ new_records_ingested: 0, directly_attached: 0, bridges: [] });
      }),
      http.post('*/api/v1/outputs/incremental', () => {
        runPosts += 1;
        return HttpResponse.json({ job_id: 'job_inc_a' });
      }),
      http.get('*/api/v1/jobs/job_inc_a', () => new Promise<Response>((r) => {
        resolveRunJob = r;
      })),
    );

    renderWithProviders(<IncrementalMatchingView />);
    await waitFor(() => expect(bridgesGets).toBe(1));

    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'C:/proj_a/delta.parquet' } });
    const runBtn = screen.getByRole('button', { name: /Run Incremental Match/i });
    fireEvent.click(runBtn);
    fireEvent.click(runBtn);

    await waitFor(() => expect(resolveRunJob).toBeTypeOf('function'));
    expect(runPosts).toBe(1);

    act(() => {
      setIncProject('proj_b');
    });
    await waitFor(() => expect(bridgesGets).toBe(2));
    act(() => {
      setIncProject('proj_a');
    });
    await waitFor(() => expect(bridgesGets).toBe(3));

    await act(async () => {
      resolveRunJob(HttpResponse.json({ status: 'done', result: { new_records_ingested: 99 } }));
    });

    expect(screen.queryByText('99')).toBeNull();
    expect(bridgesGets).toBe(3);
  });
});

describe('IncrementalMatchingView stale response handling', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('ignores stale handleResolve and post-run loadBridges responses after A->B->A project switch', async () => {
    setIncProject('proj_a');
    let bridgesCall = 0;
    let resolveStalePostRunBridges!: (r: Response) => void;
    let resolveStaleBridgeAction!: (r: Response) => void;
    let resolvePostCount = 0;

    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesCall += 1;
        if (bridgesCall === 2) {
          return new Promise<Response>((r) => {
            resolveStalePostRunBridges = r;
          });
        }
        return HttpResponse.json(
          useUIStore.getState().selectedProject === 'proj_a'
            ? [{ id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C_A', 'C_B'] }]
            : [],
        );
      }),
      http.post('*/api/v1/outputs/incremental', () => HttpResponse.json({ job_id: 'job_inc_seq' })),
      http.get('*/api/v1/jobs/job_inc_seq', () => HttpResponse.json({ status: 'done', result: { new_records_ingested: 1 } })),
      http.post('*/api/v1/outputs/bridges/:id/resolve', () => {
        resolvePostCount += 1;
        if (resolvePostCount === 1) {
          return new Promise<Response>((r) => {
            resolveStaleBridgeAction = r;
          });
        }
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    const qc = createTestQueryClient();
    const invalidateSpy = vi.spyOn(qc, 'invalidateQueries');
    renderWithProviders(<IncrementalMatchingView />, { queryClient: qc });

    fireEvent.click(await screen.findByRole('button', { name: 'Attach to Cluster A' }));
    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'C:/proj_a/delta.parquet' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));
    await waitFor(() => expect(resolveStalePostRunBridges).toBeTypeOf('function'));
    await waitFor(() => expect(resolveStaleBridgeAction).toBeTypeOf('function'));

    invalidateSpy.mockClear();
    act(() => {
      setIncProject('proj_b');
    });
    await waitFor(() => expect(bridgesCall).toBe(3));
    act(() => {
      setIncProject('proj_a');
    });
    await screen.findByRole('button', { name: 'Attach to Cluster A' });

    await act(async () => {
      resolveStaleBridgeAction(HttpResponse.json({ status: 'ok' }));
      resolveStalePostRunBridges(HttpResponse.json([{ id: 'br_stale', record_id: 'rec_stale', candidate_cluster_ids: ['C_X'] }]));
    });

    expect(screen.queryByText('rec_stale')).toBeNull();
    const attachBtn = screen.getByRole('button', { name: 'Attach to Cluster A' });
    expect(attachBtn).toBeInstanceOf(HTMLElement);
    expect(invalidateSpy).not.toHaveBeenCalled();
  });

  it('does not wedge same-project handleResolve or drop initial loadBridges when handleRun starts and fails', async () => {
    setIncProject('proj_a');
    let resolveInitialBridges!: (r: Response) => void;
    let resolvePostCount = 0;
    let rejectFirstResolve!: (r: Response) => void;

    server.use(
      http.get('*/api/v1/outputs/bridges', () => new Promise<Response>((r) => {
        resolveInitialBridges = r;
      })),
      http.post('*/api/v1/outputs/incremental', () => HttpResponse.json({ detail: 'Bad delta' }, { status: 400 })),
      http.post('*/api/v1/outputs/bridges/:id/resolve', () => {
        resolvePostCount += 1;
        if (resolvePostCount === 1) {
          return new Promise<Response>((r) => {
            rejectFirstResolve = r;
          });
        }
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<IncrementalMatchingView />);
    await waitFor(() => expect(resolveInitialBridges).toBeTypeOf('function'));

    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'C:/proj_a/delta.parquet' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));
    const errorMsg = await screen.findByText(/Incremental Matching Error:/i);
    expect(errorMsg).toBeInstanceOf(HTMLElement);

    await act(async () => {
      resolveInitialBridges(HttpResponse.json([{ id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C_A', 'C_B'] }]));
    });
    const attachBtn = await screen.findByRole('button', { name: 'Attach to Cluster A' });

    fireEvent.click(attachBtn);
    await waitFor(() => expect(rejectFirstResolve).toBeTypeOf('function'));
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));
    await waitFor(() => expect(screen.getByRole('button', { name: /Run Incremental Match/i }).hasAttribute('disabled')).toBe(false));

    await act(async () => {
      rejectFirstResolve(HttpResponse.json({ detail: 'Server error' }, { status: 500 }));
    });
    const retryBtn = await screen.findByRole('button', { name: 'Attach to Cluster A' });
    fireEvent.click(retryBtn);
    await waitFor(() => expect(resolvePostCount).toBe(2));
  });
});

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

describe('OutputsView model package download', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('normalizes vv1/v1 to fuse_model_v1_package.json (never vv1) and supports Tauri save() with cancel guard', async () => {
    const downloadedNames: string[] = [];
    const pkgQueries: Array<{ model_version: string | null; destination_path: string | null }> = [];
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    URL.createObjectURL = vi.fn(() => 'blob:model-pkg');
    URL.revokeObjectURL = vi.fn();
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      downloadedNames.push(this.download);
    });

    server.use(
      http.get('*/api/v1/outputs/model-package', ({ request }) => {
        const sp = new URL(request.url).searchParams;
        pkgQueries.push({ model_version: sp.get('model_version'), destination_path: sp.get('destination_path') });
        return HttpResponse.json({ model_version: 'v0001', seed: 42 });
      }),
    );

    try {
      renderWithProviders(<ExportPanel totalRows={100} activeModelVersion="vv1" clustersModelVersion="vv1" />);
      const dlBtn = await screen.findByTestId('export-model-package-btn');
      fireEvent.click(dlBtn);
      await waitFor(() => {
        expect(downloadedNames).toEqual(['fuse_model_v1_package.json']);
      });

      isTauriSpy.mockReturnValue(true);
      saveDialogSpy.mockResolvedValueOnce(null);
      fireEvent.click(dlBtn);
      await waitFor(() => expect(saveDialogSpy).toHaveBeenCalledTimes(1));
      expect(downloadedNames).toHaveLength(1);

      saveDialogSpy.mockResolvedValueOnce('C:/Exports/custom_pkg.json');
      fireEvent.click(dlBtn);
      await waitFor(() => {
        expect(saveDialogSpy).toHaveBeenLastCalledWith({
          defaultPath: 'C:/proj_xlsx/exports/fuse_model_v1_package.json',
          filters: [{ name: 'JSON', extensions: ['json'] }],
        });
        expect(pkgQueries).toContainEqual({ model_version: '1', destination_path: 'C:/Exports/custom_pkg.json' });
      });
      expect(downloadedNames).toEqual(['fuse_model_v1_package.json']);
    } finally {
      clickSpy.mockRestore();
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
    }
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
    expect(tbl.querySelectorAll('tbody tr')).toHaveLength(50);
    expect(tbl.textContent).toContain('CL_M_50');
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
