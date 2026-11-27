import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, screen, waitFor, act } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { queryKeys } from '@/api/queryKeys';
import { showToast } from '@/lib/toast';
import { ExportPanel, IncrementalMatchingView, OutputsView } from './OutputsView';

const { saveDialogSpy, isTauriSpy } = vi.hoisted(() => ({
  saveDialogSpy: vi.fn<() => Promise<string | null>>(async () => null),
  isTauriSpy: vi.fn(() => false),
}));

vi.mock('@tauri-apps/api/core', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@tauri-apps/api/core')>()),
  isTauri: isTauriSpy,
}));
vi.mock('@tauri-apps/plugin-dialog', () => ({ open: vi.fn(async () => null), save: saveDialogSpy }));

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

describe('IncrementalMatchingView KPI increment and queries invalidation', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('does not inflate Directly Attached KPI when bridge resolve fails, and increments on success', async () => {
    let failResolve = true;
    server.use(
      http.get('*/api/v1/outputs/bridges', () => HttpResponse.json({
        directly_attached: 5,
        bridges: [{ id: 'br_1', record_id: 'rec_99', candidate_cluster_ids: ['C1', 'C2'], match_weights: { C1: 8.5, C2: 7.2 } }],
      })),
      http.post('*/api/v1/outputs/bridges/:id/resolve', () => (failResolve ? HttpResponse.json({ detail: 'Lock busy' }, { status: 500 }) : HttpResponse.json({ status: 'ok' }))),
    );

    const { queryClient } = renderWithProviders(<IncrementalMatchingView />);
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');
    const attachBtn = await screen.findByRole('button', { name: 'Attach to Cluster A' });
    expect(screen.getByText('5')).toBeInstanceOf(HTMLElement);

    fireEvent.click(attachBtn);
    await screen.findByText(/Incremental Matching Error:/i);
    expect(screen.getByText('5')).toBeInstanceOf(HTMLElement);
    expect(invSpy).not.toHaveBeenCalled();

    failResolve = false;
    fireEvent.click(await screen.findByRole('button', { name: 'Attach to Cluster A' }));
    await waitFor(() => {
      expect(screen.getByText('6')).toBeInstanceOf(HTMLElement);
    });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.charts.all });
  });

  it('triggers handleRun via Run Incremental Match button cleanly and invalidates outputs/dashboard/charts/predict queries', async () => {
    let calledIncremental = false;
    let bridgesCalls = 0;
    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesCalls += 1;
        return HttpResponse.json([]);
      }),
      http.post('*/api/v1/outputs/incremental', () => {
        calledIncremental = true;
        return HttpResponse.json({ job_id: 'job-inc-1', new_records_ingested: 3 });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done', new_records_ingested: 3 })),
    );

    const { queryClient } = renderWithProviders(<IncrementalMatchingView />);
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');
    const bridgeText = await screen.findByText('Ambiguous Bridge Records (0 pending)');
    expect(bridgeText).toBeInstanceOf(HTMLElement);
    await waitFor(() => expect(bridgesCalls).toBe(1));
    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'delta.parquet' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));

    await waitFor(() => {
      expect(calledIncremental).toBe(true);
      expect(bridgesCalls).toBe(2);
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.charts.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });
    });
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
      const { unmount } = renderWithProviders(<ExportPanel totalRows={50} activeModelVersion={2} clustersModelVersion={1} />);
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

  it('does not send fallback job polling GET or bridge requests after IncrementalMatchingView unmounts', async () => {
    let jobPollCount = 0;
    let bridgesCalls = 0;
    let resolvePoll1!: (r: Response) => void;
    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesCalls += 1;
        return HttpResponse.json([]);
      }),
      http.post('*/api/v1/outputs/incremental', () => HttpResponse.json({ job_id: 'job-inc-unmount', new_records_ingested: 1 })),
      http.get('*/api/v1/jobs/:id', () => {
        jobPollCount += 1;
        if (jobPollCount === 1) {
          return new Promise<Response>((r) => {
            resolvePoll1 = r;
          });
        }
        return HttpResponse.json({ status: 'running' });
      }),
    );

    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const { unmount } = renderWithProviders(<IncrementalMatchingView />);
      const bridgeText = await screen.findByText('Ambiguous Bridge Records (0 pending)');
      expect(bridgeText).toBeInstanceOf(HTMLElement);
      await waitFor(() => expect(bridgesCalls).toBe(1));
      fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'delta.parquet' } });
      fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));

      await waitFor(() => {
        expect(jobPollCount).toBe(1);
        expect(resolvePoll1).toBeTypeOf('function');
      });

      const recordedPolls = jobPollCount;
      unmount();

      await act(async () => {
        resolvePoll1(HttpResponse.json({ status: 'running' }));
        await vi.advanceTimersByTimeAsync(600);
      });
      expect(jobPollCount).toBe(recordedPolls);
      expect(bridgesCalls).toBe(1);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('ExportPanel pairwise links and project switch reloads', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('supports pairs exportType using scored_pairs_count for Excel limit, filename, and completion message', async () => {
    let exportBody: Record<string, unknown> | null = null;
    useUIStore.getState().setSelectedProject('proj_pairs', {
      id: 'proj_pairs',
      name: 'Pairs Export',
      path: 'C:/proj_pairs',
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
    useUIStore.getState().setActiveStage('outputs', 'export');

    server.use(
      http.get('*/api/v1/dashboard/cluster-metrics', () => HttpResponse.json({ total_clusters: 100, singletons: 10 })),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ total_records: 500 })),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ clusters_model_version: '2', scored_pairs_count: 1_500_000 })),
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 42, splink_version: '5.0.0', duckdb_version: '1.5.6' })),
      http.post('*/api/v1/outputs/export', async ({ request }) => {
        exportBody = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ job_id: 'job_pairs_1' });
      }),
      http.get('*/api/v1/jobs/job_pairs_1', () => HttpResponse.json({ status: 'done' })),
    );

    renderWithProviders(<OutputsView />);

    const excelBtn = (await screen.findByRole('button', { name: /Microsoft Excel \(\.xlsx\)/i })) as HTMLButtonElement;
    expect(excelBtn.disabled).toBe(false);

    fireEvent.click(screen.getByRole('radio', { name: 'Pairwise Links' }));
    const warning = await screen.findByTestId('excel-limit-warning');
    expect(warning).toBeInstanceOf(HTMLElement);
    expect((screen.getByRole('button', { name: /Microsoft Excel \(\.xlsx\)/i }) as HTMLButtonElement).disabled).toBe(true);

    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    await waitFor(() => expect(exportBody).toMatchObject({ export_type: 'pairs', destination_path: 'pairs_v2.parquet' }));
    const doneMsg = await screen.findByText(/Exported 1,500,000 rows to pairs_v2\.parquet/i);
    expect(doneMsg).toBeInstanceOf(HTMLElement);
  });

  it('resets and reloads IncrementalMatchingView bridges and stats when selectedProject changes', async () => {
    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        if (useUIStore.getState().selectedProject === 'proj_inc_b') {
          return HttpResponse.json({
            new_records_ingested: 2,
            directly_attached: 1,
            bridges: [{ id: 'br_b', record_id: 'rec_b', candidate_cluster_ids: ['B1', 'B2'], match_weights: { B1: 6.0, B2: 5.5 } }],
          });
        }
        return HttpResponse.json({
          new_records_ingested: 9,
          directly_attached: 4,
          bridges: [{ id: 'br_a', record_id: 'rec_a', candidate_cluster_ids: ['A1', 'A2'], match_weights: { A1: 8.0, A2: 7.5 } }],
        });
      }),
    );

    renderWithProviders(<IncrementalMatchingView />);
    const recA = await screen.findByText('rec_a');
    expect(recA).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('9')).toBeInstanceOf(HTMLElement);

    act(() => {
      useUIStore.getState().setSelectedProject('proj_inc_b', {
        id: 'proj_inc_b',
        name: 'Inc B',
        path: 'C:/proj_inc_b',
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
    });

    const recB = await screen.findByText('rec_b');
    expect(recB).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('rec_a')).toBeNull();
    expect(screen.getByText('2')).toBeInstanceOf(HTMLElement);
  });
});

describe('OutputsView export banners and error persistence', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('keeps ExportProgressBanner visible across step:null SSE job.progress when job kind is export', async () => {
    const jobId = '01930000-0000-7000-8000-000000000077';
    useJobStore.getState().resetJobStore();
    useJobProgressStore.getState().resetProgress();
    useUIStore.getState().setActiveStage('outputs', 'export');
    server.use(
      http.get('*/api/v1/dashboard/cluster-metrics', () => HttpResponse.json({ total_clusters: 10, singletons: 2 })),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ total_records: 50 })),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ clusters_model_version: '1' })),
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 42 })),
    );
    useJobStore.getState().handleJobEvent({
      event_type: 'job.queued',
      job_id: jobId,
      kind: 'export',
      progress: 0,
      timestamp: '2026-01-01T00:00:00Z',
    });
    useJobProgressStore.setState({
      activeJobId: jobId,
      step: 'export',
      status: 'queued',
      progress: 0,
      percentage: 0,
      message: null,
    });
    renderWithProviders(<OutputsView />);
    const banner = await screen.findByTestId('export-status-banner');
    expect(banner).toBeInstanceOf(HTMLElement);
    act(() => {
      useJobProgressStore.getState().updateProgress({
        jobId,
        progress: 0.45,
        step: null,
        message: null,
        status: 'running',
      });
    });
    expect(screen.getByTestId('export-status-banner').textContent).toContain('45%');
  });

  it.each(['job.failed', 'job.cancelled'] as const)(
    'keeps export-error-banner visible on %s with step:null and across tab remount',
    async (evType) => {
      const jobId = `01930000-0000-7000-8000-000000000088-${evType}`;
      useJobStore.getState().resetJobStore();
      useJobProgressStore.getState().resetProgress();
      useUIStore.getState().setActiveStage('outputs', 'export');
      server.use(
        http.get('*/api/v1/dashboard/cluster-metrics', () => HttpResponse.json({ total_clusters: 10, singletons: 2 })),
        http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ total_records: 50 })),
        http.get('*/api/v1/predict/status', () => HttpResponse.json({ clusters_model_version: '1' })),
        http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 42 })),
        http.get('*/api/v1/outputs/clusters', () => HttpResponse.json([])),
      );
      const termStatus = evType === 'job.failed' ? 'failed' : 'cancelled';
      useJobStore.getState().handleJobEvent({
        event_type: 'job.queued',
        job_id: jobId,
        kind: 'export',
        progress: 0,
        timestamp: '2026-01-01T00:00:00Z',
      });
      useJobStore.getState().handleJobEvent({
        event_type: evType,
        job_id: jobId,
        kind: 'export',
        step: null,
        error: 'Disk quota exceeded',
        message: 'Disk quota exceeded',
        timestamp: '2026-01-01T00:00:01Z',
      });
      useJobProgressStore.getState().updateProgress({
        jobId,
        progress: 0,
        step: null,
        message: 'Disk quota exceeded',
        status: termStatus,
      });

      renderWithProviders(<OutputsView />);
      const errBanner = await screen.findByTestId('export-error-banner');
      expect(errBanner.textContent).toContain('Disk quota exceeded');

      fireEvent.click(screen.getByRole('tab', { name: /Clusters & Graph/i }));
      fireEvent.click(screen.getByRole('tab', { name: /Export Datasets/i }));
      const remountBanner = await screen.findByTestId('export-error-banner');
      expect(remountBanner.textContent).toContain('Disk quota exceeded');
    },
  );
});

describe('IncrementalMatchingView project switch aborts and version normalization', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('aborts IncrementalMatchingView handleRun and handleResolve continuations when project switches mid-flight', async () => {
    let resolveRun!: (v: Response) => void;
    let resolveBridge!: (v: Response) => void;
    let bridgesGets = 0;
    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesGets += 1;
        return HttpResponse.json(
          useUIStore.getState().selectedProject === 'proj_b'
            ? { new_records_ingested: 1, directly_attached: 1, bridges: [] }
            : { new_records_ingested: 4, directly_attached: 2, bridges: [{ id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C1', 'C2'] }] },
        );
      }),
      http.post('*/api/v1/outputs/incremental', () => new Promise<Response>((r) => {
        resolveRun = r;
      })),
      http.post('*/api/v1/outputs/bridges/:id/resolve', () => new Promise<Response>((r) => {
        resolveBridge = r;
      })),
    );
    renderWithProviders(<IncrementalMatchingView />);
    const attachBtn = await screen.findByRole('button', { name: 'Attach to Cluster A' });
    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'delta.parquet' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));
    fireEvent.click(attachBtn);

    await waitFor(() => {
      expect(resolveRun).toBeTypeOf('function');
      expect(resolveBridge).toBeTypeOf('function');
    });
    act(() => {
      useUIStore.getState().setSelectedProject('proj_b', {
        id: 'proj_b',
        name: 'B',
        path: 'C:/b',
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
        totalRows: 10,
      });
    });
    await waitFor(() => expect(bridgesGets).toBe(2));
    await act(async () => {
      resolveRun(HttpResponse.json({ job_id: 'job_stale', new_records_ingested: 99 }));
      resolveBridge(HttpResponse.json({ detail: 'Stale error' }, { status: 500 }));
    });
    expect(screen.queryByText('99')).toBeNull();
    expect(screen.queryByText(/Stale error/i)).toBeNull();
    expect(bridgesGets).toBe(2);
  });

  it('normalizes zero-padded numeric model versions when comparing activeModelVersion and clustersModelVersion', async () => {
    let pkgCalls = 0;
    server.use(
      http.get('*/api/v1/outputs/model-package', () => {
        pkgCalls += 1;
        return HttpResponse.json({ seed: 42, splink_version: '5.0.0', duckdb_version: '1.5.6' });
      }),
    );

    const first = renderWithProviders(<ExportPanel totalRows={50} activeModelVersion={1} clustersModelVersion="v0001" />);
    const appliedMsg = await screen.findByText('Model v1 Applied');
    expect(appliedMsg).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/not applied/i)).toBeNull();
    await waitFor(() => expect(pkgCalls).toBe(1));
    first.unmount();

    const second = renderWithProviders(<ExportPanel totalRows={50} activeModelVersion="v0002" clustersModelVersion="v0001" />);
    const notAppliedMsg = await screen.findByText('Model v2 not applied · Apply now');
    expect(notAppliedMsg).toBeInstanceOf(HTMLElement);
    await waitFor(() => expect(pkgCalls).toBe(2));
    second.unmount();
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

describe('OutputsView fallback pairs total and model version passing', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('queries fallback /api/v1/predict/pairs total for Excel guard and row count when pairs export falls back to clusters_model_version', async () => {
    const pairsUrls: string[] = [];
    useUIStore.getState().setSelectedProject('proj_fallback_pairs', {
      id: 'proj_fallback_pairs',
      name: 'Fallback Pairs',
      path: 'C:/proj_fb',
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
      http.get('*/api/v1/predict/pairs', ({ request }) => {
        pairsUrls.push(request.url);
        return HttpResponse.json({ total: 1_500_000, rows: [] });
      }),
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 42 })),
      http.post('*/api/v1/outputs/export', () => HttpResponse.json({ job_id: 'job_fb_pairs' })),
      http.get('*/api/v1/jobs/job_fb_pairs', () => HttpResponse.json({ status: 'done' })),
    );
    renderWithProviders(<OutputsView />);
    fireEvent.click(await screen.findByRole('radio', { name: 'Pairwise Links' }));
    await waitFor(() => expect(pairsUrls.some((u) => u.includes('model_version=v0001') && u.includes('limit=1'))).toBe(true));
    const warning = await screen.findByTestId('excel-limit-warning');
    expect(warning).toBeInstanceOf(HTMLElement);
    expect((screen.getByRole('button', { name: /Microsoft Excel \(\.xlsx\)/i }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText(/1,500,000 pairs/)).toBeInstanceOf(HTMLElement);
    fireEvent.click(screen.getByTestId('export-dataset-btn'));
    const doneText = await screen.findByText(/Exported 1,500,000 rows to pairs_v1\.parquet/i);
    expect(doneText).toBeInstanceOf(HTMLElement);
  });

  it('passes clusters_model_version rather than activeModelVersion to cluster-metrics, kpis, and ClusterExplorer', async () => {
    const metricVers: Array<string | null> = [];
    const kpiVers: Array<string | null> = [];
    const clusterVers: Array<string | null> = [];
    useUIStore.getState().setSelectedProject('proj_cl_ver', {
      id: 'proj_cl_ver',
      name: 'Cluster Ver',
      path: 'C:/proj_cv',
      linkMode: 'dedupe_only',
      activeModelVersion: 2,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 0,
      totalRows: 50,
    });
    useUIStore.getState().setActiveStage('outputs', 'clusters');
    server.use(
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ clusters_model_version: 'v1' })),
      http.get('*/api/v1/dashboard/cluster-metrics', ({ request }) => {
        metricVers.push(new URL(request.url).searchParams.get('model_version'));
        return HttpResponse.json({ total_clusters: 42, singletons: 7 });
      }),
      http.get('*/api/v1/dashboard/kpis', ({ request }) => {
        kpiVers.push(new URL(request.url).searchParams.get('model_version'));
        return HttpResponse.json({ total_records: 50 });
      }),
      http.get('*/api/v1/outputs/clusters', ({ request }) => {
        clusterVers.push(new URL(request.url).searchParams.get('model_version'));
        return HttpResponse.json([{ cluster_id: 'CL_V1', size: 3, density: 0.9, is_oversized_hairball: false }]);
      }),
    );
    renderWithProviders(<OutputsView />);
    const clusterId = await screen.findByText('CL_V1');
    expect(clusterId).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(metricVers).toContain('v1');
      expect(kpiVers).toContain('v1');
      expect(clusterVers).toContain('v1');
    });
    expect(screen.getByText('42')).toBeInstanceOf(HTMLElement);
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

  it('omits fake bridge cluster IDs/sizes/weights and disables second-cluster actions when < 2 candidates exist', async () => {
    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([{ id: 'br_one', record_id: 'rec_one', candidate_cluster_ids: ['REAL_C1'], match_weights: {} }]),
      ),
    );
    renderWithProviders(<IncrementalMatchingView />);
    const cluster1 = await screen.findByText('Cluster REAL_C1');
    expect(cluster1).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/CL_A|CL_B|Weight:|members/)).toBeNull();
    expect((screen.getByRole('button', { name: 'Attach to Cluster A' }) as HTMLButtonElement).disabled).toBe(false);
    expect((screen.getByRole('button', { name: 'Attach to Cluster B' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: 'Merge Clusters A & B' }) as HTMLButtonElement).disabled).toBe(true);
  });
});

describe('IncrementalMatchingView multiple candidate actions and ExportPanel format reset', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('sends attach_b, merge, and new_cluster bridge resolve payloads and increments newSingletons', async () => {
    const resolvePayloads: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json({
          directly_attached: 1,
          new_singletons: 2,
          bridges: [
            { id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C1', 'C2'] },
            { id: 'br_2', record_id: 'rec_2', candidate_cluster_ids: ['C3', 'C4'] },
            { id: 'br_3', record_id: 'rec_3', candidate_cluster_ids: ['C5', 'C6'] },
          ],
        }),
      ),
      http.post('*/api/v1/outputs/bridges/:id/resolve', async ({ request }) => {
        resolvePayloads.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<IncrementalMatchingView />);
    const attachB = await screen.findAllByRole('button', { name: 'Attach to Cluster B' });
    const mergeBtns = screen.getAllByRole('button', { name: 'Merge Clusters A & B' });
    const newClusterBtns = screen.getAllByRole('button', { name: 'Create New Cluster' });

    fireEvent.click(attachB[0]!);
    fireEvent.click(mergeBtns[1]!);
    fireEvent.click(newClusterBtns[2]!);

    await waitFor(() => expect(resolvePayloads).toHaveLength(3));
    expect(resolvePayloads).toEqual([
      { action: 'attach', target_cluster_id: 'C2' },
      { action: 'merge' },
      { action: 'new_cluster' },
    ]);
    await waitFor(() => expect(screen.getAllByText('3').length).toBeGreaterThanOrEqual(2));
  });

  it('resets ExportPanel format from xlsx to parquet on >1,048,575 pairs and handles save() cancel/reject and pre-job POST failure', async () => {
    let exportPosts = 0;
    const toastSpy = vi.spyOn(showToast, 'error');
    server.use(
      http.get('*/api/v1/outputs/model-package', () => HttpResponse.json({ seed: 42 })),
      http.post('*/api/v1/outputs/export', () => {
        exportPosts += 1;
        return HttpResponse.json({ detail: 'Disk full' }, { status: 500 });
      }),
    );

    try {
      renderWithProviders(<ExportPanel totalRows={500} scoredPairsCount={1_500_000} activeModelVersion={1} clustersModelVersion={1} />);
      await screen.findByText(/UK RAP #42/);

      fireEvent.click(screen.getByRole('button', { name: /Microsoft Excel \(\.xlsx\)/i }));
      const exportBtn = screen.getByTestId('export-dataset-btn') as HTMLButtonElement;
      expect(exportBtn.textContent).toContain('Export as XLSX');

      fireEvent.click(screen.getByRole('radio', { name: 'Pairwise Links' }));
      await waitFor(() => expect(exportBtn.textContent).toContain('Export as PARQUET'));

      isTauriSpy.mockReturnValue(true);
      saveDialogSpy.mockResolvedValueOnce(null);
      fireEvent.click(exportBtn);
      await waitFor(() => expect(saveDialogSpy).toHaveBeenCalledTimes(1));
      expect(exportBtn.disabled).toBe(false);
      expect(exportBtn.textContent).toContain('Export as PARQUET');
      expect(exportPosts).toBe(0);

      saveDialogSpy.mockRejectedValueOnce(new Error('Dialog crashed'));
      fireEvent.click(exportBtn);
      await waitFor(() => expect(toastSpy).toHaveBeenCalledWith('Failed to open file picker.', 'Dialog crashed'));
      expect(exportBtn.disabled).toBe(false);
      expect(exportPosts).toBe(0);

      isTauriSpy.mockReturnValue(false);
      fireEvent.click(exportBtn);
      await waitFor(() => expect(toastSpy).toHaveBeenCalledWith('Export failed.', expect.stringContaining('Disk full')));
      expect(exportPosts).toBe(1);
      expect(exportBtn.disabled).toBe(false);
    } finally {
      toastSpy.mockRestore();
    }
  });
});
