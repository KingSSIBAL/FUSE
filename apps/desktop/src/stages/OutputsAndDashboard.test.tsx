import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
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
vi.mock('@tauri-apps/plugin-dialog', () => ({ save: saveDialogSpy }));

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

describe('ExportPanel model version normalization', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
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

describe('ExportPanel format reset and error handling', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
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
      renderWithProviders(
        <ExportPanel
          totalRows={500}
          scoredPairsCount={1_500_000}
          activeModelVersion={1}
          clustersModelVersion={1}
        />,
      );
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
      await waitFor(() => expect(toastSpy).toHaveBeenCalledWith('Failed to open file picker: Dialog crashed'));
      expect(exportBtn.disabled).toBe(false);
      expect(exportPosts).toBe(0);

      isTauriSpy.mockReturnValue(false);
      fireEvent.click(exportBtn);
      await waitFor(() => expect(toastSpy).toHaveBeenCalledWith('Export failed: Disk full'));
      expect(exportPosts).toBe(1);
      expect(exportBtn.disabled).toBe(false);
    } finally {
      toastSpy.mockRestore();
    }
  });
});
