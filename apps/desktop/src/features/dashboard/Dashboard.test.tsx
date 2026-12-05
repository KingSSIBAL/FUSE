import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, screen, waitFor, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import type {
  ScorePairRequest,
  SourceTruthColumnRequest,
} from '@/api/generated/model';
import {
  buildChartResponse,
  buildClusterDetailResponse,
  buildClusterItem,
  buildDashboardCurvesResponse,
  buildDashboardMetricsResponse,
  buildLabelImportResponse,
  buildModelVersionSummary,
  buildPagedModelsResponse,
  buildPairsPreviewResponse,
  buildProjectConfig,
  buildScoredPairPreviewItem,
  buildSourcePreviewResponse,
  getGetChartSpecApiV1ChartsKindGetMockHandler,
  getGetClusterDetailApiV1OutputsClustersClusterIdGetMockHandler,
  getGetDashboardCurvesApiV1DashboardCurvesGetMockHandler,
  getGetDashboardKpisApiV1DashboardKpisGetMockHandler,
  getGetProjectConfigApiV1ProjectsConfigGetMockHandler,
  getImportLabelsApiV1ReviewLabelsImportPostMockHandler,
  getListClustersApiV1OutputsClustersGetMockHandler,
  getListModelsApiV1TrainingModelsGetMockHandler,
  getPreviewScoredPairsApiV1PredictPairsGetMockHandler,
  getPreviewSourcePostApiV1SourcesPreviewPostMockHandler,
  getScorePairChartApiV1ChartsScorePairPostMockHandler,
  getUpdateSourceTruthColumnApiV1SourcesTruthColumnPutMockHandler,
  typedProblemResponse,
} from '@/test/mswTyped';
import { createTestQueryClient, renderWithProviders, TEST_ENDPOINT } from '@/test/utils';
import { createApiClient } from '@/api/client';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { showToast } from '@/lib/toast';
import { ClusterExplorer } from './ClusterExplorer';
import { AccuracyDashboard, PairwiseLabelImportModal, WaterfallChartViewer } from './AccuracyDashboard';

const { openDialogSpy, saveDialogSpy, isTauriSpy, embedSpy } = vi.hoisted(() => ({
  openDialogSpy: vi.fn<(opts?: unknown) => Promise<string | null>>(async () => null),
  saveDialogSpy: vi.fn<(opts?: unknown) => Promise<string | null>>(async () => null),
  isTauriSpy: vi.fn(() => false),
  embedSpy: vi.fn(),
}));

vi.mock('@tauri-apps/api/core', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@tauri-apps/api/core')>()),
  isTauri: isTauriSpy,
}));
vi.mock('@tauri-apps/plugin-dialog', () => ({ open: openDialogSpy, save: saveDialogSpy }));
vi.mock('vega-embed', () => ({
  default: (el: unknown, spec: unknown, opts: unknown) => {
    embedSpy(el, spec, opts);
    return Promise.resolve({ finalize: vi.fn(), view: { resize: () => ({ runAsync: () => Promise.resolve() }) } });
  },
}));
vi.mock('vega', () => ({ loader: () => ({ sanitize: (uri: string) => Promise.resolve({ href: uri }) }) }));

function setProject(id: string, activeModelVersion = 1): void {
  useUIStore.getState().setSelectedProject(id, {
    id,
    name: id,
    path: `C:/${id}`,
    linkMode: 'dedupe_only',
    activeModelVersion,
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

function resetDashboardEnv(): void {
  openDialogSpy.mockReset();
  openDialogSpy.mockResolvedValue(null);
  saveDialogSpy.mockReset();
  saveDialogSpy.mockResolvedValue(null);
  isTauriSpy.mockReturnValue(false);
  embedSpy.mockClear();
  useReviewStore.getState().resetReviewStore();
  useUIStore.getState().resetUIStore();
  setProject('proj_a');
}

describe('ClusterExplorer version scoping, hairballs, filters & bridge edges', () => {
  beforeEach(resetDashboardEnv);

  it('threads modelVersion into ClusterExplorer detail queryKey, renders hairballs & dotted columns, and passes axe', async () => {
    const user = userEvent.setup();
    const detailModelVers: Array<string | null> = [];
    server.use(
      getListClustersApiV1OutputsClustersGetMockHandler(({ request }) => {
        const ver = new URL(request.url).searchParams.get('model_version');
        return [
          buildClusterItem({ cluster_id: 'CL_1', size: ver === '2' ? 612 : 2, density: ver === '2' ? 0.004 : 0.9, is_oversized_hairball: ver === '2' }),
        ];
      }),
      getGetClusterDetailApiV1OutputsClustersClusterIdGetMockHandler(({ request }) => {
        const ver = new URL(request.url).searchParams.get('model_version');
        detailModelVers.push(ver);
        return buildClusterDetailResponse({
          records: [{ unique_id: ver === '2' ? 'rec_v2' : 'rec_v1', 'user.first_name': 'Alice' }],
        });
      }),
    );

    const qc = createTestQueryClient();
    qc.setDefaultOptions({ queries: { retry: false, gcTime: 60_000, staleTime: 60_000 } });
    const { container, rerender } = renderWithProviders(<ClusterExplorer modelVersion="1" />, { queryClient: qc });

    await user.click(await screen.findByText('CL_1'));
    expect(await screen.findByText('rec_v1')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Alice')).toBeInstanceOf(HTMLElement);
    expect(detailModelVers).toEqual(['1']);
    expect(await axe(container)).toHaveNoViolations();

    rerender(<ClusterExplorer modelVersion="2" clusterMetrics={{ total_clusters: 2, singletons: 0 }} />);
    await waitFor(() => expect(screen.getByText('rec_v2')).toBeInstanceOf(HTMLElement));
    expect((await screen.findByTestId('hairball-warning-badge')).textContent).toBe('Oversized Hairball');
    expect(screen.getByText('Large')).toBeInstanceOf(HTMLElement);
    expect(detailModelVers).toEqual(['1', '2']);
  });

  it('filters by minimum density, clarifies top-N scope, silences 404/409, alerts 500, and renders bridge edges', async () => {
    const user = userEvent.setup();
    const rows = [
      ...Array.from({ length: 25 }, (_, i) => buildClusterItem({ cluster_id: `CL_HI_${i + 1}`, size: 4, density: 0.9 })),
      ...Array.from({ length: 5 }, (_, i) => buildClusterItem({ cluster_id: `CL_LOW_${i + 1}`, size: 3, density: 0.2 })),
    ];
    let statusCode = 200;
    server.use(
      http.get('*/api/v1/outputs/clusters', () =>
        statusCode === 200 ? HttpResponse.json(rows) : typedProblemResponse({ status: statusCode, detail: `Err ${statusCode}` }),
      ),
      http.get('*/api/v1/outputs/clusters/:id', () =>
        typedProblemResponse({ status: 500, detail: 'Cluster corrupt' }),
      ),
    );
    const qc = createTestQueryClient();
    const { unmount } = renderWithProviders(<ClusterExplorer clusterMetrics={{ total_clusters: 1200, singletons: 400 }} />, { queryClient: qc });

    expect(await screen.findByText('CL_HI_1')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/largest clusters/i)).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Next page' }));
    expect(screen.getByText('Page 2 of 60')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByText('CL_HI_21'));
    expect((await screen.findByRole('alert')).textContent).toContain('Failed to load cluster member records');

    const densitySlider = screen.getByRole('slider', { name: 'Minimum cluster density filter' });
    densitySlider.focus();
    await user.keyboard('{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}');
    expect(screen.getByText('Page 1 of 2')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('CL_LOW_1')).toBeNull();

    for (const code of [404, 409]) {
      statusCode = code;
      act(() => {
        setProject(`proj_${code}`);
      });
      await waitFor(() => expect(qc.isFetching()).toBe(0));
      expect(screen.queryByText(/Outputs Error:/i)).toBeNull();
    }

    statusCode = 500;
    act(() => {
      setProject('proj_500');
    });
    expect(await screen.findByText(/Outputs Error:/i)).toBeInstanceOf(HTMLElement);
    unmount();

    const manyEdges = [
      { unique_id_l: 'customers:42', source_dataset_l: 'norm_customers', unique_id_r: '99', source_dataset_r: 'src_orders', match_weight: 4.5, match_probability: 0.958 },
      ...Array.from({ length: 149 }, (_, idx) => ({
        unique_id_l: `u_${String(idx)}`,
        unique_id_r: `v_${String(idx)}`,
        match_weight: 3.24,
        match_probability: 0.904,
      })),
    ];
    server.use(
      getListClustersApiV1OutputsClustersGetMockHandler(() => [buildClusterItem({ cluster_id: 'CL_BRIDGE', size: 1200, density: 0.4 })]),
      getGetClusterDetailApiV1OutputsClustersClusterIdGetMockHandler(() =>
        buildClusterDetailResponse({
          records: [{ unique_id: '42', first_name: 'Bob' }],
          edges: manyEdges,
        }),
      ),
    );
    const bridgeView = renderWithProviders(
      <ClusterExplorer
        clusterMetrics={{
          total_clusters: 1,
          singletons: 0,
          suspicious_clusters: [{ cluster_id: 'CL_BRIDGE', size: 1200, density: 0.4, reason: 'Critical bridge edge detected', bridge_edges: [['customers:42', 'orders:99']], is_oversized_hairball: false }],
        }}
      />,
    );
    expect(await screen.findByTestId('suspicious-clusters-section')).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('total-bridge-edges-badge').textContent).toBe('1 Bridge Edge');
    const suspBtn = screen.getByRole('button', { name: 'CL_BRIDGE' });
    expect(suspBtn.classList.contains('mantine-Button-root')).toBe(true);
    await user.click(suspBtn);
    const edgesSec = await screen.findByTestId('cluster-detail-edges-section');
    expect(edgesSec).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('detail-bridge-edge-badge').textContent).toBe('Bridge Edge');
    expect(edgesSec.querySelectorAll('tbody tr[role="row"]').length).toBeLessThanOrEqual(60);
    expect(document.body.innerHTML).not.toContain('mantine-color-grape');
    expect(await axe(bridgeView.container)).toHaveNoViolations();
  });
});

describe('PairwiseLabelImportModal form resets, column detection & submission guards', () => {
  beforeEach(resetDashboardEnv);

  it('resets form state on project switch and aborts stale dialog, preview, and import callbacks', async () => {
    let resolveDialog!: (v: string | null) => void;
    let resolvePreview!: (r: Response) => void;
    let resolveImport!: (r: Response) => void;
    server.use(
      http.post('*/api/v1/sources/preview', () => new Promise<Response>((r) => { resolvePreview = r; })),
      http.post('*/api/v1/review/labels/import', () => new Promise<Response>((r) => { resolveImport = r; })),
    );

    const qc = createTestQueryClient();
    const invalidateSpy = vi.spyOn(qc, 'invalidateQueries');
    const onClose = vi.fn();
    const onSuccess = vi.fn();
    const client = createApiClient(TEST_ENDPOINT);

    renderWithProviders(<PairwiseLabelImportModal open={true} onClose={onClose} client={client} onSuccess={onSuccess} />, { queryClient: qc });

    const pathInput = screen.getByTestId('import-file-path-input') as HTMLInputElement;
    const labelSetInput = screen.getByLabelText('Import label set name') as HTMLInputElement;
    const posCheckbox = screen.getByLabelText('Positive-only pairs') as HTMLInputElement;
    fireEvent.change(pathInput, { target: { value: 'C:/proj_a/labels.csv' } });
    fireEvent.change(labelSetInput, { target: { value: 'batch_2' } });
    fireEvent.click(posCheckbox);

    openDialogSpy.mockImplementation(() => new Promise<string | null>((r) => { resolveDialog = r; }));
    fireEvent.click(screen.getByRole('button', { name: 'Browse' }));
    fireEvent.click(screen.getByRole('button', { name: 'Detect Columns' }));
    fireEvent.click(screen.getByTestId('submit-import-labels-btn'));

    await waitFor(() => {
      expect(resolveDialog).toBeTypeOf('function');
      expect(resolvePreview).toBeTypeOf('function');
      expect(resolveImport).toBeTypeOf('function');
    });

    act(() => {
      setProject('proj_b');
    });
    await waitFor(() => expect(pathInput.value).toBe(''));
    expect(labelSetInput.value).toBe('imported_labels');
    expect(posCheckbox.checked).toBe(false);

    await act(async () => {
      resolveDialog('C:/proj_a/late_browse.csv');
      resolvePreview(HttpResponse.json(buildSourcePreviewResponse({ columns: ['stale_l', 'stale_r'] })));
      resolveImport(HttpResponse.json(buildLabelImportResponse({ imported_count: 10 })));
    });
    expect(pathInput.value).toBe('');
    expect(invalidateSpy).not.toHaveBeenCalled();
    expect(onClose).not.toHaveBeenCalled();
    expect(onSuccess).not.toHaveBeenCalled();
  });

  it('handles positive_only score_col nulling, column fallbacks, tsv filter, and error toasts', async () => {
    const importBodies: Array<Record<string, unknown>> = [];
    let failImport = true;
    const toastSpy = vi.spyOn(showToast, 'error');

    server.use(
      http.post('*/api/v1/sources/preview', () => typedProblemResponse({ status: 400, detail: 'Unreadable CSV' })),
      http.post('*/api/v1/review/labels/import', async ({ request }) => {
        importBodies.push((await request.json()) as Record<string, unknown>);
        if (failImport) return typedProblemResponse({ status: 422, detail: 'Invalid columns' });
        return HttpResponse.json(buildLabelImportResponse({ imported_count: 3, positive_count: 3 }));
      }),
    );

    const onClose = vi.fn();
    const onSuccess = vi.fn();
    const client = createApiClient(TEST_ENDPOINT);
    const { unmount } = renderWithProviders(<PairwiseLabelImportModal open={true} onClose={onClose} client={client} onSuccess={onSuccess} />);

    fireEvent.change(screen.getByTestId('import-file-path-input'), { target: { value: 'C:/proj_a/pos_labels.csv' } });
    fireEvent.click(screen.getByRole('button', { name: 'Detect Columns' }));
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        'Could not read file columns: Unreadable CSV',
        'Remediation: Inspect request parameters and retry.',
      ),
    );

    fireEvent.click(screen.getByLabelText('Positive-only pairs'));
    const submitBtn = screen.getByTestId('submit-import-labels-btn') as HTMLButtonElement;
    fireEvent.click(submitBtn);
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        'Labels import failed: Invalid columns',
        'Remediation: Inspect request parameters and retry.',
      ),
    );

    failImport = false;
    fireEvent.click(submitBtn);
    await waitFor(() => {
      expect(importBodies.at(-1)).toMatchObject({ score_col: null, positive_only: true });
      expect(onClose).toHaveBeenCalledTimes(1);
    });
    toastSpy.mockRestore();
    unmount();

    server.use(
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() => buildDashboardMetricsResponse({ labels_count: 0 })),
      getPreviewSourcePostApiV1SourcesPreviewPostMockHandler(() => buildSourcePreviewResponse({ columns: ['id_a', 'id_b'] })),
      getImportLabelsApiV1ReviewLabelsImportPostMockHandler(async ({ request }) => {
        importBodies.push((await request.json()) as unknown as Record<string, unknown>);
        return buildLabelImportResponse({ imported_count: 3 });
      }),
    );
    renderWithProviders(<AccuracyDashboard />);
    await screen.findByText(/No ground-truth labels available for this project/i);
    fireEvent.click(screen.getByRole('button', { name: 'Import Pairwise Labels' }));
    fireEvent.click(screen.getByRole('button', { name: 'Browse' }));
    const browseArg = openDialogSpy.mock.calls[0]?.[0] as { filters?: Array<{ extensions?: string[] }> } | undefined;
    expect(browseArg?.filters?.[0]?.extensions).toContain('tsv');

    fireEvent.change(screen.getByLabelText('Pairwise labels file path'), { target: { value: 'labels.tsv' } });
    fireEvent.click(screen.getByRole('button', { name: 'Detect Columns' }));
    await waitFor(() => {
      const matchScoreSelect = screen.getByLabelText('Match Score Column') as HTMLSelectElement;
      expect(Array.from(matchScoreSelect.options).map((opt) => opt.value)).toContain('clerical_match_score');
    });
  });
});

describe('WaterfallChartViewer pair selection, lookup & blind holdout quarantine', () => {
  beforeEach(resetDashboardEnv);

  it('resets pair index across project switches and avoids stale pair-1 score-pair dispatches', async () => {
    const scorePairBodies: ScorePairRequest[] = [];
    let scorePairDispatches = 0;
    server.use(
      getPreviewScoredPairsApiV1PredictPairsGetMockHandler(() =>
        buildPairsPreviewResponse(
          useUIStore.getState().selectedProject === 'proj_b'
            ? [
                buildScoredPairPreviewItem({ join_key_l: 'b1', join_key_r: 'b2', match_weight: 4.1 }),
                buildScoredPairPreviewItem({ join_key_l: 'b3', join_key_r: 'b4', match_weight: 2.2 }),
              ]
            : [
                buildScoredPairPreviewItem({ join_key_l: 'a1', join_key_r: 'a2', match_weight: 5.5 }),
                buildScoredPairPreviewItem({ join_key_l: 'a3', join_key_r: 'a4', match_weight: 3.1 }),
              ],
        ),
      ),
      getScorePairChartApiV1ChartsScorePairPostMockHandler(async ({ request }) => {
        scorePairDispatches += 1;
        const body = await request.json();
        scorePairBodies.push(body);
        return buildChartResponse({ spec: { mark: 'bar', data: { values: [{ col: `col_${String(body.uid_l)}`, w: 3.1 }] } } });
      }),
    );

    const qc = createTestQueryClient();
    qc.setDefaultOptions({ queries: { retry: false, gcTime: 60_000, staleTime: 60_000 } });
    setProject('proj_b');
    renderWithProviders(<WaterfallChartViewer />, { queryClient: qc });
    await waitFor(() => expect(scorePairBodies.some((b) => b.uid_l === 'b1')).toBe(true));

    act(() => {
      setProject('proj_a');
    });
    const select = (await screen.findByLabelText('Select candidate pair for waterfall breakdown')) as HTMLSelectElement;
    expect(select.classList.contains('mantine-NativeSelect-input')).toBe(true);
    await waitFor(() => expect(select.options[0]?.text).toContain('a1'));
    fireEvent.change(select, { target: { value: '1' } });
    await waitFor(() => expect(scorePairBodies.some((b) => b.uid_l === 'a3')).toBe(true));

    scorePairDispatches = 0;
    act(() => {
      setProject('proj_b');
    });
    await act(async () => {});
    await waitFor(() => {
      expect(qc.isFetching()).toBe(0);
      expect((screen.getByLabelText('Select candidate pair for waterfall breakdown') as HTMLSelectElement).value).toBe('0');
    });
    expect(scorePairDispatches).toBe(0);
  });

  it('supports on-demand (uid_l, uid_r) lookup and quarantines during blind holdout or 409 HOLDOUT_BLIND_LOCKED', async () => {
    const user = userEvent.setup();
    const scoreBodies: ScorePairRequest[] = [];
    server.use(
      getPreviewScoredPairsApiV1PredictPairsGetMockHandler(() => buildPairsPreviewResponse([])),
      getScorePairChartApiV1ChartsScorePairPostMockHandler(async ({ request }) => {
        const body = await request.json();
        scoreBodies.push(body);
        return buildChartResponse({ spec: { mark: 'bar', data: { values: [{ col: `pair_${String(body.uid_l)}_${String(body.uid_r)}`, w: 4.2 }] } } });
      }),
    );

    const { rerender, unmount } = renderWithProviders(<WaterfallChartViewer />);
    fireEvent.change(screen.getByLabelText('Lookup left record ID'), { target: { value: '101' } });
    fireEvent.change(screen.getByLabelText('Lookup right record ID'), { target: { value: '202' } });
    await user.click(screen.getByRole('button', { name: 'Inspect Pair' }));
    await waitFor(() => expect(scoreBodies.at(-1)).toMatchObject({ uid_l: '101', uid_r: '202' }));

    await user.click(screen.getByRole('button', { name: 'Clear' }));
    expect(screen.getByRole('status', { name: 'No pair selected for waterfall breakdown' })).toBeInstanceOf(HTMLElement);

    act(() => {
      useReviewStore.getState().setActiveRound('r_ho', 'ls_ho', ['default:::h1:::default:::h2'], 'holdout');
    });
    rerender(<WaterfallChartViewer uid_l="101" uid_r="202" />);
    expect(screen.getByRole('status', { name: 'No pair selected for waterfall breakdown' }).textContent).toContain('Blind holdout active');
    unmount();

    useReviewStore.getState().resetReviewStore();
    server.use(
      http.post('*/api/v1/charts/score-pair', () =>
        typedProblemResponse({ status: 409, title: 'Conflict', code: 'HOLDOUT_BLIND_LOCKED', detail: 'Quarantined' }),
      ),
    );
    renderWithProviders(<WaterfallChartViewer uid_l="101" uid_r="202" />);
    await waitFor(() =>
      expect(screen.getByRole('status', { name: 'No pair selected for waterfall breakdown' }).textContent).toContain('Blind holdout active'),
    );
  });
});

describe('AccuracyDashboard KPIs, Okabe-Ito color remapping, curves & multi-source truth columns', () => {
  beforeEach(resetDashboardEnv);

  it('renders KPIs, preserves data strings while remapping red/green encoding colors, and passes vitest-axe', async () => {
    const user = userEvent.setup();
    server.use(
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() =>
        buildDashboardMetricsResponse({
          precision: 0.94,
          recall: 0.9,
          f1: 0.92,
          f0_5: 0.932,
          f2: 0.908,
          mcc: 0.895,
          pr_auc: 0.961,
          b3_f1: 0.93,
          labels_count: 25,
          truth_col: 'cluster',
          source_columns: ['cluster', 'city'],
        }),
      ),
      getGetChartSpecApiV1ChartsKindGetMockHandler(() =>
        buildChartResponse({
          spec: {
            data: { values: [{ w: 1.5, c: 5 }] },
            encoding: { x: { field: 'w' } },
            layer: [{ mark: 'bar', encoding: { y: { field: 'c' } } }, { mark: 'line' }],
          },
        }),
      ),
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([buildModelVersionSummary({ applied: true, threshold_weight: 2.4 })]),
      ),
      getScorePairChartApiV1ChartsScorePairPostMockHandler(() =>
        buildChartResponse({
          spec: {
            data: { values: [{ column_name: 'color', value_l: 'red', value_r: 'green', note: 'gray status' }] },
            layer: [{ mark: { type: 'bar' }, encoding: { color: { condition: { test: '(datum.log2_bayes_factor < 0)', value: 'red' }, value: 'green' } } }],
          },
        }),
      ),
    );

    const { container, rerender } = renderWithProviders(<AccuracyDashboard inspectedPair={{ uid_l: '1', uid_r: '2', matchWeight: 4.1 }} />);
    expect(await screen.findByText('0.920')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('0.930')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('0.961')).toBeInstanceOf(HTMLElement);
    await waitFor(() => expect(embedSpy).toHaveBeenCalledTimes(1));
    const firstHistSpec = embedSpy.mock.calls[0]?.[1] as unknown;
    rerender(<AccuracyDashboard inspectedPair={{ uid_l: '1', uid_r: '2', matchWeight: 4.9 }} />);
    expect(embedSpy).toHaveBeenCalledTimes(1);
    expect(embedSpy.mock.calls[0]?.[1]).toBe(firstHistSpec);
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByRole('button', { name: 'F0.5' }));
    expect(screen.getByText('0.932')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('tab', { name: 'Bayesian Waterfall Breakdown' }));
    await waitFor(() => {
      const waterfallCall = embedSpy.mock.calls.find((call) =>
        Array.isArray(((call[1] as Record<string, unknown> | undefined)?.data as { values?: unknown[] })?.values) &&
        (((call[1] as Record<string, unknown>)?.data as { values: Array<Record<string, unknown>> }).values[0]?.value_l === 'red'),
      );
      expect(waterfallCall).toBeDefined();
      const spec = waterfallCall?.[1] as {
        data: { values: Array<Record<string, unknown>> };
        layer: Array<{ encoding: { color: { condition: { value: string }; value: string } } }>;
      };
      expect(spec.data.values[0]?.value_l).toBe('red');
      expect(spec.data.values[0]?.value_r).toBe('green');
      expect(spec.layer[0]?.encoding.color.condition.value).toBe('#C2410C');
      expect(spec.layer[0]?.encoding.color.value).toBe('#0072B2');
    });
  });
});

describe('AccuracyDashboard PR/ROC curves & multi-source truth columns', () => {
  beforeEach(resetDashboardEnv);

  it('renders PR/ROC/threshold curves via single /dashboard/curves request and sequences multi-source truth-column PUTs', async () => {
    const user = userEvent.setup();
    const truthPuts: SourceTruthColumnRequest[] = [];
    const curveModes: Array<string | null> = [];
    const scoreBodies: ScorePairRequest[] = [];
    let inFlightPuts = 0;
    let maxConcurrentPuts = 0;

    server.use(
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({
          sources: [
            { name: 'alpha', columns: ['unique_id', 'cluster', 'city'], truth_col: '__none__' },
            { name: 'beta', columns: ['unique_id', 'cluster'], truth_col: 'cluster' },
          ],
        }),
      ),
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() =>
        buildDashboardMetricsResponse({ truth_col: 'cluster', source_name: 'beta', source_columns: ['cluster', 'city'], labels_count: 10 }),
      ),
      getGetDashboardCurvesApiV1DashboardCurvesGetMockHandler(({ request }) => {
        curveModes.push(new URL(request.url).searchParams.get('evaluation_mode'));
        return buildDashboardCurvesResponse({
          precision_recall: [{ x: 0.8, y: 0.9, threshold: 1.0 }],
          roc: [{ x: 0.1, y: 0.8, threshold: 1.0 }],
          threshold_selection: [{ x: -2.0, y: 0.6, threshold: -2.0 }, { x: 1.5, y: 0.88, threshold: 1.5 }],
        });
      }),
      getUpdateSourceTruthColumnApiV1SourcesTruthColumnPutMockHandler(async ({ request }) => {
        inFlightPuts += 1;
        maxConcurrentPuts = Math.max(maxConcurrentPuts, inFlightPuts);
        await Promise.resolve();
        const payload = await request.json();
        truthPuts.push(payload);
        inFlightPuts -= 1;
        return { status: 'updated', source_name: payload.source_name, truth_col: payload.truth_col ?? null };
      }),
      getPreviewScoredPairsApiV1PredictPairsGetMockHandler(() => buildPairsPreviewResponse([])),
      getScorePairChartApiV1ChartsScorePairPostMockHandler(async ({ request }) => {
        scoreBodies.push(await request.json());
        return buildChartResponse({ spec: { mark: 'bar', data: { values: [{ col: 'name', w: 3.0 }] } } });
      }),
    );

    const qc = createTestQueryClient();
    const invalidateSpy = vi.spyOn(qc, 'invalidateQueries');
    renderWithProviders(<AccuracyDashboard />, { queryClient: qc });

    await user.click(await screen.findByRole('tab', { name: 'PR & ROC Curves' }));
    expect(await screen.findByTestId('pr-curve-panel')).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('roc-curve-panel')).toBeInstanceOf(HTMLElement);
    expect(await screen.findByTestId('threshold-curve-panel')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByTestId('eval-mode-holdout-btn'));
    await waitFor(() => expect(curveModes).toContain('holdout'));

    const srcSelect = (await screen.findByLabelText('Ground-truth source')) as HTMLSelectElement;
    const colSelect = screen.getByLabelText('Ground-truth cluster column') as HTMLSelectElement;
    fireEvent.change(colSelect, { target: { value: 'cluster' } });
    await waitFor(() => {
      expect(truthPuts).toEqual([{ source_name: 'alpha', truth_col: 'cluster' }, { source_name: 'beta', truth_col: 'cluster' }]);
      expect(maxConcurrentPuts).toBe(1);
      expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ['dashboard'] });
      expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ['charts'] });
    });

    fireEvent.change(srcSelect, { target: { value: 'alpha' } });
    await waitFor(() => expect(colSelect.value).toBe(''));

    await user.click(screen.getByRole('tab', { name: 'Bayesian Waterfall Breakdown' }));
    fireEvent.change(await screen.findByLabelText('Lookup left record ID'), { target: { value: '1' } });
    fireEvent.change(screen.getByLabelText('Lookup right record ID'), { target: { value: '1' } });
    await user.click(screen.getByRole('button', { name: 'Inspect Pair' }));
    await waitFor(() => expect(scoreBodies.at(-1)).toMatchObject({ uid_l: '1', uid_r: '1', src_l: 'alpha', src_r: 'beta' }));
  });
});

describe('AccuracyDashboard DSH-04 Error Analysis tab, DSH-07 Report Export & ClusterExplorer truncation alert', () => {
  beforeEach(resetDashboardEnv);

  it('mounts ModelDiffAndErrorsPanel in Error Analysis tab and exports HTML/Markdown evaluation reports via web blob & Tauri save()', async () => {
    const user = userEvent.setup();
    const reportQueries: Array<{ model_version: string | null; evaluation_mode: string | null; destination_path: string | null; format: string | null }> = [];
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    URL.createObjectURL = vi.fn(() => 'blob:eval-report');
    URL.revokeObjectURL = vi.fn();
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});

    server.use(
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() =>
        buildDashboardMetricsResponse({ precision: 0.92, recall: 0.89, f1: 0.905, labels_count: 15 }),
      ),
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([
          buildModelVersionSummary({ version: 'v2', applied: true }),
          buildModelVersionSummary({ version: 'v1', applied: false }),
        ]),
      ),
      http.get('*/api/v1/dashboard/errors', () =>
        HttpResponse.json({
          run_id: 'v2',
          total_errors: 1,
          errors: [{ left_id: '10', right_id: '20', src_l: 'default', src_r: 'default', error_type: 'false_positive', match_weight: 3.4, ground_truth: false }],
        }),
      ),
      http.get('*/api/v1/dashboard/report', ({ request }) => {
        const sp = new URL(request.url).searchParams;
        reportQueries.push({
          model_version: sp.get('model_version'),
          evaluation_mode: sp.get('evaluation_mode'),
          destination_path: sp.get('destination_path'),
          format: sp.get('format'),
        });
        return HttpResponse.json({
          generated_at: '2026-11-26T00:00:00Z',
          project_name: 'proj_a',
          link_mode: 'dedupe_only',
          kpis: buildDashboardMetricsResponse({ f1: 0.905 }),
          cluster_metrics: { total_clusters: 10, singletons: 2, multi_record_clusters: 8, max_cluster_size: 4, size_histogram: {}, suspicious_clusters: [], density_summary: { mean_density: 0.9, min_density: 0.5, max_density: 1.0 } },
          lineage: { standard: 'GUILD', uk_rap_standard: 'RAP', is_applied: true, threshold_weight: 2.4, threshold_probability: 0.84, settings_hash16: '0123456789abcdef', seed: 42, splink_version: '5.0.0', duckdb_version: '1.5.6' },
          markdown_report: '# FUSE Report\n',
          html_report: '<!DOCTYPE html><html><body><h1>FUSE Report</h1></body></html>',
        });
      }),
    );

    try {
      const { container } = renderWithProviders(<AccuracyDashboard />);
      await user.click(await screen.findByTestId('dashboard-errors-diff-tab'));
      expect(await screen.findByText('Model Version Parameter Diffs')).toBeInstanceOf(HTMLElement);
      expect(await screen.findByText('False Positive')).toBeInstanceOf(HTMLElement);
      expect(await axe(container)).toHaveNoViolations();

      await user.click(screen.getByTestId('export-eval-report-btn'));
      await waitFor(() => {
        expect(reportQueries[0]).toEqual({ model_version: '1', evaluation_mode: null, destination_path: null, format: null });
        expect(clickSpy).toHaveBeenCalledTimes(1);
      });

      isTauriSpy.mockReturnValue(true);
      saveDialogSpy.mockResolvedValue('C:/Exports/eval_holdout.md');
      await user.click(screen.getByTestId('eval-mode-holdout-btn'));
      fireEvent.change(screen.getByTestId('eval-report-format-select'), { target: { value: 'md' } });
      await user.click(screen.getByTestId('export-eval-report-btn'));

      await waitFor(() => {
        expect(saveDialogSpy).toHaveBeenCalledWith(expect.objectContaining({ defaultPath: 'fuse_evaluation_report_v1.md' }));
        expect(reportQueries[1]).toEqual({
          model_version: '1',
          evaluation_mode: 'holdout',
          destination_path: 'C:/Exports/eval_holdout.md',
          format: 'md',
        });
        expect(clickSpy).toHaveBeenCalledTimes(1);
      });
    } finally {
      clickSpy.mockRestore();
      URL.createObjectURL = origCreate;
      URL.revokeObjectURL = origRevoke;
    }
  });

  it('renders cluster-truncation-alert in ClusterExplorer modal when records_truncated or edges_truncated is true', async () => {
    const user = userEvent.setup();
    server.use(
      getListClustersApiV1OutputsClustersGetMockHandler(() => [
        buildClusterItem({ cluster_id: 'CL_BIG', size: 750, density: 0.12, is_oversized_hairball: true }),
      ]),
      getGetClusterDetailApiV1OutputsClustersClusterIdGetMockHandler(() =>
        buildClusterDetailResponse({
          cluster_id: 'CL_BIG',
          records: [{ unique_id: '1', first_name: 'Ada' }],
          edges: [{ unique_id_l: '1', unique_id_r: '2', match_weight: 5.0 }],
          total_records: 750,
          total_edges: 1840,
          records_truncated: true,
          edges_truncated: true,
        }),
      ),
    );

    const { container } = renderWithProviders(<ClusterExplorer />);
    await user.click(await screen.findByText('CL_BIG'));
    const truncAlert = await screen.findByTestId('cluster-truncation-alert');
    expect(truncAlert.textContent).toContain('750 total records');
    expect(truncAlert.textContent).toContain('1,840 total edges');
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('ClusterExplorer & AccuracyDashboard math and parity fixes (#18-UI, #20, #37)', () => {
  beforeEach(resetDashboardEnv);

  it('trusts backend is_oversized_hairball boolean, reads density_summary.mean_density, and shows bounded CI & auto HT badges', async () => {
    const user = userEvent.setup();
    setProject('proj_parity', 2);
    server.use(
      getListClustersApiV1OutputsClustersGetMockHandler(() => [
        buildClusterItem({ cluster_id: 'CL_EDGE_HB', size: 105, density: 0.99, is_oversized_hairball: true }),
        buildClusterItem({ cluster_id: 'CL_CUSTOM_OK', size: 620, density: 0.5, is_oversized_hairball: false }),
      ]),
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() =>
        buildDashboardMetricsResponse({
          f1: 0.96,
          f1_ci95: 0.085,
          ci_95: { lower: 0.875, upper: 1.0, half_width: 0.085 },
          evaluation_source: 'holdout',
          labels_count: 200,
        }),
      ),
      getGetDashboardCurvesApiV1DashboardCurvesGetMockHandler(() =>
        buildDashboardCurvesResponse({
          precision_recall: [{ x: 0.8, y: 0.95, threshold: 1.0 }],
          roc: [{ x: 0.05, y: 0.8, threshold: 1.0 }],
        }),
      ),
      getGetChartSpecApiV1ChartsKindGetMockHandler(() =>
        buildChartResponse({ spec: { mark: 'bar', data: { values: [{ splink_score_bin_low: -4, splink_score_bin_high: -2, count_rows: 10 }] }, encoding: { x: { field: 'splink_score_bin_low', type: 'quantitative' }, y: { field: 'count_rows', type: 'quantitative' } } } }),
      ),
      getListModelsApiV1TrainingModelsGetMockHandler(() =>
        buildPagedModelsResponse([
          buildModelVersionSummary({ version: 'v1', applied: true, threshold_weight: 2.4 }),
          buildModelVersionSummary({ version: 'v2', applied: false, threshold_weight: -1.5 }),
        ]),
      ),
    );

    const explorer = renderWithProviders(
      <ClusterExplorer
        clusterMetrics={{
          total_clusters: 1000,
          singletons: 900,
          density_summary: { mean_density: 0.967, min_density: 0.5, max_density: 1.0 },
        }}
      />,
    );
    expect(await screen.findByText('0.967')).toBeInstanceOf(HTMLElement);
    expect(await screen.findByText('CL_EDGE_HB')).toBeInstanceOf(HTMLElement);
    expect(screen.getAllByTestId('hairball-warning-badge')).toHaveLength(1);
    explorer.unmount();

    renderWithProviders(<AccuracyDashboard />);
    const htBadge = await screen.findByTestId('ht-unbiased-badge');
    expect(htBadge).toBeInstanceOf(HTMLElement);
    expect(htBadge.textContent).toBe('HT Weighted');
    expect((await screen.findByTestId('ht-f1-ci95')).textContent).toBe('[0.875, 1.000] (approx. 95% CI)');
    expect((await screen.findByTestId('holdout-estimator-scope')).textContent).toContain('ratio estimates');
    expect(await screen.findByText('Current Threshold: -1.5')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('tab', { name: 'PR & ROC Curves' }));
    expect((await screen.findByTestId('pr-curve-panel')).textContent).toContain('HT Weighted');
    expect(screen.getByTestId('roc-curve-panel').textContent).toContain('HT Weighted');
  });

  it('qualifies standalone holdout imports without sampling-design metadata as unweighted with unknown sampling scope', async () => {
    setProject('proj_standalone_ho', 1);
    server.use(
      getGetDashboardKpisApiV1DashboardKpisGetMockHandler(() =>
        buildDashboardMetricsResponse({
          evaluation_source: 'holdout',
          labels_count: 40,
          effective_sample_size: 40,
          f1: 0.88,
          precision: 0.9,
          recall: 0.86,
          f1_ci95: null,
          ci_95: null,
          round_history: [
            { round_id: 'r_aborted', round_number: 1, label_set_id: 'ls_1', is_holdout: true, status: 'aborted', model_in_version: 'v1', labeled_count: 10, started_at: '2026-01-01T00:00:00Z' },
            { round_id: 'r_empty', round_number: 2, label_set_id: 'ls_2', is_holdout: true, status: 'in_progress', model_in_version: 'v1', labeled_count: 0, started_at: '2026-01-02T00:00:00Z' },
          ],
        }),
      ),
    );
    renderWithProviders(<AccuracyDashboard />);
    const badge = await screen.findByTestId('ht-unbiased-badge');
    expect(badge.textContent).toBe('Holdout Sample (Unweighted)');
    const scope = (await screen.findByTestId('holdout-estimator-scope')).textContent ?? '';
    expect(scope).toContain('unit weights');
    expect(scope).toContain('unknown sampling scope');
  });

  it('renders asymmetric ci_95 when f1_ci95 is null, holdout-stale-alert when holdout_stale is true, and response_rate with n_unsure', async () => {
    setProject('proj_holdout_h1_h4', 2);
    server.use(
      http.get('*/api/v1/dashboard/kpis', () =>
        HttpResponse.json({
          ...buildDashboardMetricsResponse({
            evaluation_source: 'holdout',
            labels_count: 8,
            f1: 0.8889,
            precision: 0.8,
            recall: 1.0,
            f1_ci95: null,
            ci_95: { lower: 0.3826, upper: 0.9139, half_width: 0.2657 },
          }),
          response_rate: 0.8,
          n_unsure: 2,
          holdout_stale: true,
          holdout_stale_reason: 'Holdout sample is stale: blocking rules changed (holdout 11112222 vs model 99998888). Resample a fresh holdout set.',
        }),
      ),
    );
    const { container } = renderWithProviders(<AccuracyDashboard defaultEvalMode="holdout" />);
    const ciEl = await screen.findByTestId('ht-f1-ci95');
    expect(ciEl.textContent).toBe('[0.383, 0.914] (approx. 95% CI)');
    const staleAlert = await screen.findByTestId('holdout-stale-alert');
    expect(staleAlert).toBeInstanceOf(HTMLElement);
    expect(staleAlert.textContent).toContain('blocking rules changed');
    const respRate = await screen.findByTestId('holdout-response-rate');
    expect(respRate.textContent).toBe('Response rate: 80.0% (2 unsure)');
    expect(screen.queryByTestId('holdout-manski-bounds')).toBeNull();
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('AccuracyDashboard Manski Unsure bounds & Precision/Recall 95% CIs', () => {
  beforeEach(resetDashboardEnv);

  it('renders Manski Unsure bounds and Precision/Recall 95% CIs in holdout mode with axe compliance', async () => {
    setProject('proj_holdout_manski_ci', 3);
    server.use(
      http.get('*/api/v1/dashboard/kpis', () =>
        HttpResponse.json({
          ...buildDashboardMetricsResponse({
            evaluation_source: 'holdout',
            labels_count: 18,
            f1: 0.84,
            precision: 0.8,
            recall: 0.884,
            f1_ci95: null,
            ci_95: { lower: 0.72, upper: 0.94, half_width: 0.11 },
          }),
          response_rate: 0.9,
          n_unsure: 2,
          f1_manski_lower: 0.65,
          f1_manski_upper: 0.92,
          precision_ci_95: { lower: 0.71, upper: 0.89, half_width: 0.09 },
          recall_ci_95: { lower: 0.42, upper: 1.0, half_width: 0.29 },
        }),
      ),
    );
    const { container } = renderWithProviders(<AccuracyDashboard defaultEvalMode="holdout" />);
    expect((await screen.findByTestId('holdout-manski-bounds')).textContent).toBe('Manski Unsure bounds: [0.650, 0.920]');
    expect((await screen.findByTestId('ht-precision-ci95')).textContent).toBe('95% CI: [0.710, 0.890]');
    expect((await screen.findByTestId('ht-recall-ci95')).textContent).toBe('95% CI: [0.420, 1.000]');
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('ClusterExplorer >500 server pagination and min_density pagination', () => {
  beforeEach(resetDashboardEnv);

  it('paginates past 500 clusters via limit=20/offset, uses limit=21+min_density for density>0, and preserves oversizedCount across pages', async () => {
    const user = userEvent.setup();
    const requests: Array<{ limit: string | null; offset: string | null; minDensity: string | null }> = [];
    const allClusters = Array.from({ length: 650 }, (_, i) =>
      buildClusterItem({
        cluster_id: `CL_${String(i + 1).padStart(4, '0')}`,
        size: i === 0 ? 620 : 4,
        density: i < 25 ? 0.9 : 0.2,
        is_oversized_hairball: i === 0,
      }),
    );

    server.use(
      http.get('*/api/v1/outputs/clusters', ({ request }) => {
        const sp = new URL(request.url).searchParams;
        const limit = Number(sp.get('limit') ?? '20');
        const offset = Number(sp.get('offset') ?? '0');
        const minDensityRaw = sp.get('min_density');
        requests.push({ limit: sp.get('limit'), offset: sp.get('offset'), minDensity: minDensityRaw });
        const minD = minDensityRaw != null ? Number(minDensityRaw) : 0;
        const pool = minD > 0 ? allClusters.filter((c) => c.density >= minD) : allClusters;
        return HttpResponse.json(pool.slice(offset, offset + limit));
      }),
    );

    const { container } = renderWithProviders(
      <ClusterExplorer
        clusterMetrics={{
          total_clusters: 650,
          singletons: 100,
          suspicious_clusters: [{ cluster_id: 'CL_0001', size: 620, density: 0.9, reason: 'Oversized hairball', bridge_edges: [], is_oversized_hairball: true }],
        }}
      />,
    );

    expect(await screen.findByText('CL_0002')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Page 1 of 33')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/largest clusters/i)).toBeNull();
    expect(requests[0]).toEqual({ limit: '20', offset: '0', minDensity: null });

    await user.click(screen.getByRole('button', { name: 'Next page' }));
    expect(await screen.findByText('CL_0021')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Page 2 of 33')).toBeInstanceOf(HTMLElement);
    expect(requests[1]).toEqual({ limit: '20', offset: '20', minDensity: null });
    expect(screen.getByText('Large')).toBeInstanceOf(HTMLElement);

    const densitySlider = screen.getByRole('slider', { name: 'Minimum cluster density filter' });
    densitySlider.focus();
    await user.keyboard('{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}');

    expect(await screen.findByText('Page 1 of 2')).toBeInstanceOf(HTMLElement);
    expect(requests.at(-1)).toEqual({ limit: '21', offset: '0', minDensity: '0.5' });

    await user.click(screen.getByRole('button', { name: 'Next page' }));
    expect(await screen.findByText('CL_0021')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Page 2 of 2')).toBeInstanceOf(HTMLElement);
    expect(requests.at(-1)).toEqual({ limit: '21', offset: '20', minDensity: '0.5' });
    expect(await axe(container)).toHaveNoViolations();
  });
});
