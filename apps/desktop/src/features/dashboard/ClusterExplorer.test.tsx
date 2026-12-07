import { describe, it, expect, vi, beforeEach } from 'vitest';
import { screen, waitFor, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import {
  buildClusterDetailResponse,
  buildClusterItem,
  getGetClusterDetailApiV1OutputsClustersClusterIdGetMockHandler,
  getListClustersApiV1OutputsClustersGetMockHandler,
  typedProblemResponse,
} from '@/test/mswTyped';
import { createTestQueryClient, renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { ClusterExplorer } from './ClusterExplorer';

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

describe('ClusterExplorer version scoping, hairballs & density filters', () => {
  beforeEach(resetDashboardEnv);

  it('threads modelVersion into ClusterExplorer detail queryKey and renders hairballs', async () => {
    const user = userEvent.setup();
    const detailModelVers: Array<string | null> = [];
    server.use(
      getListClustersApiV1OutputsClustersGetMockHandler(({ request }) => {
        const ver = new URL(request.url).searchParams.get('model_version');
        return [
          buildClusterItem({
            cluster_id: 'CL_1',
            size: ver === '2' ? 612 : 2,
            density: ver === '2' ? 0.004 : 0.9,
            is_oversized_hairball: ver === '2',
          }),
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

  it('filters by minimum density, silences 404/409, and alerts 500', async () => {
    const user = userEvent.setup();
    const rows = [
      ...Array.from({ length: 25 }, (_, i) => buildClusterItem({ cluster_id: `CL_HI_${i + 1}`, size: 4, density: 0.9 })),
      ...Array.from({ length: 5 }, (_, i) => buildClusterItem({ cluster_id: `CL_LOW_${i + 1}`, size: 3, density: 0.2 })),
    ];
    let statusCode = 200;
    server.use(
      http.get('*/api/v1/outputs/clusters', () =>
        statusCode === 200
          ? HttpResponse.json(rows)
          : typedProblemResponse({ status: statusCode, detail: `Err ${statusCode}` }),
      ),
      http.get('*/api/v1/outputs/clusters/:id', () =>
        typedProblemResponse({ status: 500, detail: 'Cluster corrupt' }),
      ),
    );
    const qc = createTestQueryClient();
    const { unmount } = renderWithProviders(
      <ClusterExplorer clusterMetrics={{ total_clusters: 1200, singletons: 400 }} />,
      { queryClient: qc },
    );

    expect(await screen.findByText('CL_HI_1')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/largest clusters/i)).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Next page' }));
    expect(screen.getByText('Page 2 of 60')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByText('CL_HI_21'));
    expect((await screen.findByRole('alert')).textContent).toContain('Failed to load cluster member records');

    const densitySlider = screen.getByRole('slider', { name: 'Minimum cluster density filter' });
    densitySlider.focus();
    await user.keyboard(
      '{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}' +
        '{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}',
    );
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
  });
});

describe('ClusterExplorer bridge edges, truncation & hairball parity', () => {
  beforeEach(resetDashboardEnv);

  it('renders bridge edges, caps rendered edge rows, and avoids grape accents', async () => {
    const user = userEvent.setup();
    const manyEdges = [
      {
        unique_id_l: 'customers:42',
        source_dataset_l: 'norm_customers',
        unique_id_r: '99',
        source_dataset_r: 'src_orders',
        match_weight: 4.5,
        match_probability: 0.958,
      },
      ...Array.from({ length: 149 }, (_, idx) => ({
        unique_id_l: `u_${String(idx)}`,
        unique_id_r: `v_${String(idx)}`,
        match_weight: 3.24,
        match_probability: 0.904,
      })),
    ];
    server.use(
      getListClustersApiV1OutputsClustersGetMockHandler(() => [
        buildClusterItem({ cluster_id: 'CL_BRIDGE', size: 1200, density: 0.4 }),
      ]),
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
          suspicious_clusters: [
            {
              cluster_id: 'CL_BRIDGE',
              size: 1200,
              density: 0.4,
              reason: 'Critical bridge edge detected',
              bridge_edges: [['customers:42', 'orders:99']],
              is_oversized_hairball: false,
            },
          ],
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

  it('renders cluster-truncation-alert and trusts backend is_oversized_hairball & mean_density', async () => {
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

    const { container, unmount } = renderWithProviders(<ClusterExplorer />);
    await user.click(await screen.findByText('CL_BIG'));
    const truncAlert = await screen.findByTestId('cluster-truncation-alert');
    expect(truncAlert.textContent).toContain('750 total records');
    expect(truncAlert.textContent).toContain('1,840 total edges');
    expect(await axe(container)).toHaveNoViolations();
    unmount();

    setProject('proj_parity', 2);
    server.use(
      getListClustersApiV1OutputsClustersGetMockHandler(() => [
        buildClusterItem({ cluster_id: 'CL_EDGE_HB', size: 105, density: 0.99, is_oversized_hairball: true }),
        buildClusterItem({ cluster_id: 'CL_CUSTOM_OK', size: 620, density: 0.5, is_oversized_hairball: false }),
      ]),
    );
    renderWithProviders(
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
  });
});

describe('ClusterExplorer suspicious list virtualization', () => {
  beforeEach(resetDashboardEnv);

  it('virtualizes large suspicious cluster lists (>20 rows) without rendering all rows into the DOM', async () => {
    const manySuspicious = Array.from({ length: 80 }, (_, idx) => ({
      cluster_id: `CL_SUSP_${String(idx + 1)}`,
      size: 120 + idx,
      density: 0.25,
      reason: 'Bridge cluster',
      bridge_edges: [] as Array<[string, string]>,
      is_oversized_hairball: false,
    }));
    server.use(getListClustersApiV1OutputsClustersGetMockHandler(() => []));
    const { container } = renderWithProviders(
      <ClusterExplorer clusterMetrics={{ total_clusters: 80, singletons: 0, suspicious_clusters: manySuspicious }} />,
    );
    const section = await screen.findByTestId('suspicious-clusters-section');
    expect(section.textContent).toContain('80 Flagged');
    expect(section.textContent).toContain('CL_SUSP_1');
    expect(section.querySelectorAll('tbody tr').length).toBeLessThan(40);
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('ClusterExplorer >500 server pagination and min_density pagination', () => {
  beforeEach(resetDashboardEnv);

  it('paginates past 500 clusters via limit=20/offset and preserves oversizedCount across pages', async () => {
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
          suspicious_clusters: [
            {
              cluster_id: 'CL_0001',
              size: 620,
              density: 0.9,
              reason: 'Oversized hairball',
              bridge_edges: [],
              is_oversized_hairball: true,
            },
          ],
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
    await user.keyboard(
      '{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}' +
        '{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}{ArrowRight}',
    );

    expect(await screen.findByText('Page 1 of 2')).toBeInstanceOf(HTMLElement);
    expect(requests.at(-1)).toEqual({ limit: '21', offset: '0', minDensity: '0.5' });

    await user.click(screen.getByRole('button', { name: 'Next page' }));
    expect(await screen.findByText('CL_0021')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Page 2 of 2')).toBeInstanceOf(HTMLElement);
    expect(requests.at(-1)).toEqual({ limit: '21', offset: '20', minDensity: '0.5' });
    expect(await axe(container)).toHaveNoViolations();
  });
});
