import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { ExportPanel, OutputsView } from '../OutputsView';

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

function resetOutputsAndDashboardTestState() {
  isTauriSpy.mockReturnValue(false);
  saveDialogSpy.mockResolvedValue(null);
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().resetUIStore();
  useUIStore.getState().setSelectedProject('proj_out', {
    id: 'proj_out',
    name: 'Outputs Demo',
    path: 'C:/proj_out',
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 25,
    totalRows: 1_200_000,
  });
}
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

describe('OutputsView ExportPanel Excel and OWASP limits', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('disables .xlsx export when totalRows > 1,048,575 (G-15), sends F-04 OWASP flag, and renders error banner on UUIDv7 job failure', async () => {
    let exportBody: Record<string, unknown> | null = null;
    let shouldFailExport = false;
    let pkgCalls = 0;
    useUIStore.getState().setActiveStage('outputs', 'export');

    server.use(
      http.get('*/api/v1/dashboard/cluster-metrics', () => HttpResponse.json({ total_clusters: 500000, singletons: 100000 })),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ total_records: 1_200_000 })),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ clusters_model_version: '1' })),
      http.get('*/api/v1/outputs/model-package', () => {
        pkgCalls += 1;
        return HttpResponse.json({ seed: 42, splink_version: '5.0.0', duckdb_version: '1.5.6' });
      }),
      http.post('*/api/v1/outputs/export', async ({ request }) => {
        exportBody = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ job_id: '01930000-0000-7000-8000-000000000001' });
      }),
      http.get('*/api/v1/jobs/:id', () =>
        HttpResponse.json(shouldFailExport ? { status: 'failed', error: 'Disk quota exceeded' } : { status: 'done' }),
      ),
    );

    renderWithProviders(<OutputsView />);

    const limitWarning = await screen.findByTestId('excel-limit-warning');
    expect(limitWarning).toBeInstanceOf(HTMLElement);
    await waitFor(() => expect(pkgCalls).toBe(1));
    const excelBtn = screen.getByRole('button', { name: /Microsoft Excel \(\.xlsx\)/i }) as HTMLButtonElement;
    expect(excelBtn.disabled).toBe(true);

    // Toggle CSV and verify OWASP formula sanitization checkbox (default checked -> toggle false)
    fireEvent.click(screen.getByRole('button', { name: /Standard CSV/i }));
    const owaspCheckbox = screen.getByLabelText('Sanitize spreadsheet formulas (OWASP)') as HTMLInputElement;
    expect(owaspCheckbox.checked).toBe(true);
    fireEvent.click(owaspCheckbox);
    expect(owaspCheckbox.checked).toBe(false);

    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    await waitFor(() => expect(exportBody).toMatchObject({ format: 'csv', sanitize_formulas: false }));
    const exportSuccess = await screen.findByText(/Exported 1,200,000 rows to clusters_v1\.csv/i);
    expect(exportSuccess).toBeInstanceOf(HTMLElement);

    // Failed UUIDv7 export job renders export-error-banner via step: 'export'
    shouldFailExport = true;
    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    const errBanner = await screen.findByTestId('export-error-banner');
    expect(errBanner.textContent).toContain('Disk quota exceeded');

    // Also verify standalone ExportPanel unlocks .xlsx when <= 1,048,575
    const { unmount } = renderWithProviders(<ExportPanel totalRows={1_048_575} />);
    await waitFor(() => expect(pkgCalls).toBe(2));
    const unlockedExcel = screen.getAllByRole('button', { name: /Microsoft Excel \(\.xlsx\)/i })[1] as HTMLButtonElement;
    expect(unlockedExcel.disabled).toBe(false);
    unmount();
  });

  it('qualifies ExportPanel model-package query key with selectedProject', async () => {
    server.use(
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 42, splink_version: '5.0.0', duckdb_version: '1.5.6' })),
    );

    const { queryClient, unmount } = renderWithProviders(<ExportPanel activeModelVersion={1} />);
    await waitFor(() => {
      const q = queryClient.getQueryCache().getAll().find((x) => Array.isArray(x.queryKey) && x.queryKey[0] === 'outputs' && x.queryKey[1] === 'model-package');
      expect(q?.queryKey).toEqual(['outputs', 'model-package', '1', 'proj_out']);
    });
    unmount();
  });
});

describe('ExportPanel model version resolution and unmount cleanup', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('handles numeric clusters_model_version without TypeError and fetches targetVer on Download Model Package', async () => {
    const requestedPkgVers: Array<string | null> = [];
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    URL.createObjectURL = vi.fn(() => 'blob:mock-pkg');
    URL.revokeObjectURL = vi.fn();
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    server.use(
      http.get('*/api/v1/dashboard/cluster-metrics', () => HttpResponse.json({ total_clusters: 10, singletons: 2 })),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ total_records: 50 })),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ clusters_model_version: 2 })),
      http.get('*/api/v1/outputs/model-package', ({ request }) => {
        requestedPkgVers.push(new URL(request.url).searchParams.get('model_version'));
        return HttpResponse.json({ seed: 42, splink_version: '5.0.0', duckdb_version: '1.5.6' });
      }),
    );

    try {
      const { unmount } = renderWithProviders(
        <ExportPanel totalRows={50} activeModelVersion={2} clustersModelVersion={1} />,
      );
      const warningText = await screen.findByText(/Model v2 not applied/i);
      expect(warningText).toBeInstanceOf(HTMLElement);
      await waitFor(() => expect(requestedPkgVers).toContain('2'));
      fireEvent.click(screen.getByTestId('export-model-package-btn'));
      await waitFor(() => expect(requestedPkgVers).toContain('1'));
      expect(clickSpy).toHaveBeenCalledTimes(1);
      unmount();
    } finally {
      clickSpy.mockRestore();
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
    }
  });
});

describe('ExportPanel activeModelVersion vs clustersModelVersion for pairs and clusters', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('uses activeModelVersion for pairs export and gates un-clustered warning on clusters exportType', async () => {
    const exportPayloads: Array<Record<string, unknown>> = [];
    let pkgLoaded = false;
    server.use(
      http.get('*/api/v1/outputs/model-package', () => {
        pkgLoaded = true;
        return HttpResponse.json({ seed: 42, splink_version: '5.0.0', duckdb_version: '1.5.6' });
      }),
      http.post('*/api/v1/outputs/export', async ({ request }) => {
        exportPayloads.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ job_id: `job_exp_${exportPayloads.length}` });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<ExportPanel totalRows={500} scoredPairsCount={2000} activeModelVersion={3} clustersModelVersion="v1" />);
    const notApplied1 = await screen.findByText('Model v3 not applied · Apply now');
    expect(notApplied1).toBeInstanceOf(HTMLElement);
    await waitFor(() => expect(pkgLoaded).toBe(true));

    fireEvent.click(screen.getByRole('radio', { name: 'Pairwise Links' }));
    expect(screen.queryByText(/not applied/i)).toBeNull();
    expect(screen.getByText('Model v3 Applied')).toBeInstanceOf(HTMLElement);
    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    await waitFor(() => expect(exportPayloads[0]).toMatchObject({ export_type: 'pairs', destination_path: 'pairs_v3.parquet', model_version: '3' }));
    const exportedPairs = await screen.findByText(/Exported 2,000 rows to pairs_v3\.parquet/i);
    expect(exportedPairs).toBeInstanceOf(HTMLElement);

    fireEvent.click(screen.getByRole('radio', { name: 'Resolved Clusters' }));
    expect(screen.getByText('Model v3 not applied · Apply now')).toBeInstanceOf(HTMLElement);
    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    await waitFor(() => expect(exportPayloads[1]).toMatchObject({ export_type: 'clusters', destination_path: 'clusters_v1.parquet', model_version: '1' }));
    const exportedClusters = await screen.findByText(/Exported 500 rows to clusters_v1\.parquet/i);
    expect(exportedClusters).toBeInstanceOf(HTMLElement);
  });

  it('keeps clustersModelVersion and warning on pairs export when activeModelVersion is unscored (full_ready=false, scored_pairs_count=0)', async () => {
    const exportPayloads: Array<Record<string, unknown>> = [];
    useUIStore.getState().setSelectedProject('proj_unscored', {
      id: 'proj_unscored',
      name: 'Unscored Active',
      path: 'C:/proj_unscored',
      linkMode: 'dedupe_only',
      activeModelVersion: 2,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 5,
      totalRows: 100,
    });
    useUIStore.getState().setActiveStage('outputs', 'export');
    server.use(
      http.get('*/api/v1/dashboard/cluster-metrics', () => HttpResponse.json({ total_clusters: 10, singletons: 2 })),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ total_records: 100 })),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ full_ready: false, scored_pairs_count: 0, clusters_model_version: 'v0001' })),
      http.get('*/api/v1/predict/pairs', () => HttpResponse.json({ total: 0, rows: [] })),
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 42 })),
      http.post('*/api/v1/outputs/export', async ({ request }) => {
        exportPayloads.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ job_id: 'job_unscored_pairs' });
      }),
      http.get('*/api/v1/jobs/job_unscored_pairs', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<OutputsView />);
    fireEvent.click(await screen.findByRole('radio', { name: 'Pairwise Links' }));
    const notApplied = await screen.findByText('Model v2 not applied · Apply now');
    expect(notApplied).toBeInstanceOf(HTMLElement);
    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    await waitFor(() => expect(exportPayloads[0]).toMatchObject({ export_type: 'pairs', destination_path: 'pairs_v1.parquet', model_version: '1' }));
    const doneMsg = await screen.findByText(/Exported 0 rows to pairs_v1\.parquet/i);
    expect(doneMsg).toBeInstanceOf(HTMLElement);
  });
});

describe('ExportPanel project switch cancellation and bridge candidates', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('clears completedMsg on project switch and aborts in-flight save() or waitForJob() ExportPanel continuations', async () => {
    isTauriSpy.mockReturnValue(false);
    saveDialogSpy.mockReset();
    let exportPosts = 0;
    let waitPolls = 0;
    let resolveSave!: (v: string | null) => void;
    let resolveWaitPoll!: (r: Response) => void;
    const switchTo = (id: string) => {
      act(() => {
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
          totalRows: 50,
        });
      });
    };
    server.use(
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 84 })),
      http.post('*/api/v1/outputs/export', () => {
        exportPosts += 1;
        return HttpResponse.json({ job_id: exportPosts === 1 ? 'job_exp_done' : 'job_exp_wait' });
      }),
      http.get('*/api/v1/jobs/:id', ({ params }) => {
        if (params.id === 'job_exp_done') {
          return HttpResponse.json({ status: 'done' });
        }
        waitPolls += 1;
        return new Promise<Response>((r) => {
          resolveWaitPoll = r;
        });
      }),
    );

    renderWithProviders(<ExportPanel totalRows={50} />);
    await screen.findByText(/UK RAP #84/);
    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    const doneText = await screen.findByText(/Exported 50 rows to clusters_v1\.parquet/i);
    expect(doneText).toBeInstanceOf(HTMLElement);

    switchTo('proj_b');
    await waitFor(() => expect(screen.queryByText(/Exported 50 rows/i)).toBeNull());

    isTauriSpy.mockReturnValue(true);
    saveDialogSpy.mockImplementation(() => new Promise<string | null>((r) => {
      resolveSave = r;
    }));
    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    await waitFor(() => expect(resolveSave).toBeTypeOf('function'));
    switchTo('proj_c');
    await act(async () => {
      resolveSave('C:/stale_proj_b.parquet');
    });
    expect(exportPosts).toBe(1);

    isTauriSpy.mockReturnValue(false);
    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    await waitFor(() => expect(waitPolls).toBeGreaterThanOrEqual(1));
    expect(screen.getByTestId('export-dataset-btn').textContent).toContain('Streaming Export...');
    switchTo('proj_d');
    await waitFor(() => expect(screen.getByTestId('export-dataset-btn').textContent).toContain('Export as PARQUET'));
    const pollsAtSwitch = waitPolls;
    await act(async () => {
      resolveWaitPoll(HttpResponse.json({ status: 'done' }));
    });
    expect(waitPolls).toBe(pollsAtSwitch);
    expect(screen.queryByText(/Exported 50 rows/i)).toBeNull();
  });
});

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

describe('ExportPanel posterior_mi, save() cancel/error, and Apply now branches', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('auto-falls back xlsx to parquet on posterior_mi overflow, sends mi_imputations=20, and navigates on Apply now', async () => {
    const payloads: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 42 })),
      http.post('*/api/v1/outputs/export', async ({ request }) => {
        payloads.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ job_id: 'job_mi_1' });
      }),
      http.get('*/api/v1/jobs/job_mi_1', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<ExportPanel totalRows={60_000} activeModelVersion={3} clustersModelVersion={1} />);
    await screen.findByText(/UK RAP #42/);

    // Select xlsx while totalRows=60k (valid), then switch to posterior_mi (60k * 20 = 1.2M > Excel limit)
    fireEvent.click(screen.getByRole('button', { name: /Microsoft Excel \(\.xlsx\)/i }));
    expect(screen.getByTestId('export-dataset-btn').textContent).toContain('Export as XLSX');

    fireEvent.click(screen.getByRole('radio', { name: 'Posterior MI (M=20)' }));
    await waitFor(() => {
      expect(screen.getByTestId('export-dataset-btn').textContent).toContain('Export as PARQUET');
    });

    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    await waitFor(() => {
      expect(payloads[0]).toMatchObject({ export_type: 'posterior_mi', mi_imputations: 20, format: 'parquet' });
    });

    // Click "Apply now" button navigates to matching/predict
    fireEvent.click(screen.getByRole('button', { name: /Model v3 not applied/i }));
    expect(useUIStore.getState().activeStage).toBe('matching');
    expect(useUIStore.getState().activeSubStep.matching).toBe('predict');
  });

  it('handles Tauri save() cancel, save() rejection, submit failure (no jobId), and model-package error', async () => {
    let failExport = true;
    server.use(
      http.get('*/api/v1/outputs/model-package', () => new HttpResponse(null, { status: 500 })),
      http.post('*/api/v1/outputs/export', () =>
        failExport ? new HttpResponse(null, { status: 500 }) : HttpResponse.json({ job_id: 'job_ok' }),
      ),
    );

    renderWithProviders(<ExportPanel totalRows={100} activeModelVersion={1} clustersModelVersion={1} />);
    await waitFor(() => expect(screen.getByTestId('export-dataset-btn')).toBeInstanceOf(HTMLElement));
    isTauriSpy.mockReturnValue(true);

    // 1. save() returns null -> cancels cleanly
    saveDialogSpy.mockResolvedValueOnce(null);
    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    await waitFor(() => expect(saveDialogSpy).toHaveBeenCalledTimes(1));

    // 2. save() throws -> catches & re-enables button
    saveDialogSpy.mockRejectedValueOnce(new Error('Dialog unavailable'));
    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    await waitFor(() => expect(saveDialogSpy).toHaveBeenCalledTimes(2));

    // 3. non-Tauri submit fails before jobId is created
    isTauriSpy.mockReturnValue(false);
    failExport = true;
    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    await waitFor(() => expect(screen.getByTestId('export-dataset-btn').textContent).toContain('Export as PARQUET'));

    // 4. model package download failure
    fireEvent.click(screen.getByTestId('export-model-package-btn'));
    await waitFor(() => expect((screen.getByTestId('export-model-package-btn') as HTMLButtonElement).disabled).toBe(false));
  });
});
