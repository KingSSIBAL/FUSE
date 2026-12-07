import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, screen, waitFor, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import type { ScorePairRequest } from '@/api/generated/model';
import {
  buildChartResponse,
  buildDashboardMetricsResponse,
  buildLabelImportResponse,
  buildPairsPreviewResponse,
  buildScoredPairPreviewItem,
  buildSourcePreviewResponse,
  getGetDashboardKpisApiV1DashboardKpisGetMockHandler,
  getImportLabelsApiV1ReviewLabelsImportPostMockHandler,
  getPreviewScoredPairsApiV1PredictPairsGetMockHandler,
  getPreviewSourcePostApiV1SourcesPreviewPostMockHandler,
  getScorePairChartApiV1ChartsScorePairPostMockHandler,
  typedProblemResponse,
} from '@/test/mswTyped';
import { createTestQueryClient, renderWithProviders, TEST_ENDPOINT } from '@/test/utils';
import { createApiClient } from '@/api/client';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { showToast } from '@/lib/toast';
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

    renderWithProviders(
      <PairwiseLabelImportModal open={true} onClose={onClose} client={client} onSuccess={onSuccess} />,
      { queryClient: qc },
    );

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
    const { unmount } = renderWithProviders(
      <PairwiseLabelImportModal open={true} onClose={onClose} client={client} onSuccess={onSuccess} />,
    );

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
      getPreviewSourcePostApiV1SourcesPreviewPostMockHandler(() =>
        buildSourcePreviewResponse({ columns: ['id_a', 'id_b'] }),
      ),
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
        return buildChartResponse({
          spec: { mark: 'bar', data: { values: [{ col: `col_${String(body.uid_l)}`, w: 3.1 }] } },
        });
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
      expect(
        (screen.getByLabelText('Select candidate pair for waterfall breakdown') as HTMLSelectElement).value,
      ).toBe('0');
    });
    expect(scorePairDispatches).toBe(0);
  });

  it('supports on-demand (uid_l, uid_r) lookup and quarantines during blind holdout or 409', async () => {
    const user = userEvent.setup();
    const scoreBodies: ScorePairRequest[] = [];
    server.use(
      getPreviewScoredPairsApiV1PredictPairsGetMockHandler(() => buildPairsPreviewResponse([])),
      getScorePairChartApiV1ChartsScorePairPostMockHandler(async ({ request }) => {
        const body = await request.json();
        scoreBodies.push(body);
        return buildChartResponse({
          spec: {
            mark: 'bar',
            data: { values: [{ col: `pair_${String(body.uid_l)}_${String(body.uid_r)}`, w: 4.2 }] },
          },
        });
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
    expect(screen.getByRole('status', { name: 'No pair selected for waterfall breakdown' }).textContent).toContain(
      'Blind holdout active',
    );
    unmount();

    useReviewStore.getState().resetReviewStore();
    server.use(
      http.post('*/api/v1/charts/score-pair', () =>
        typedProblemResponse({ status: 409, title: 'Conflict', code: 'HOLDOUT_BLIND_LOCKED', detail: 'Quarantined' }),
      ),
    );
    renderWithProviders(<WaterfallChartViewer uid_l="101" uid_r="202" />);
    await waitFor(() =>
      expect(screen.getByRole('status', { name: 'No pair selected for waterfall breakdown' }).textContent).toContain(
        'Blind holdout active',
      ),
    );
  });
});

describe('WaterfallChartViewer multi-source & PairwiseLabelImportModal holdout round', () => {
  beforeEach(resetDashboardEnv);

  it('handles multi-source dataset selectors, custom lookup error alert, and holdout label import with roundId', async () => {
    const user = userEvent.setup();
    const importBodies: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json({ sources: [{ name: 'hospital_a' }, { name: 'hospital_b' }] }),
      ),
      getPreviewScoredPairsApiV1PredictPairsGetMockHandler(() => buildPairsPreviewResponse([])),
      http.post('*/api/v1/charts/score-pair', () =>
        typedProblemResponse({ status: 404, title: 'Not Found', detail: 'Pair not found in sources' }),
      ),
      http.post('*/api/v1/sources/preview', () =>
        HttpResponse.json(buildSourcePreviewResponse({ columns: ['unique_id_l', 'unique_id_r', 'clerical_match_score'] })),
      ),
      http.post('*/api/v1/review/labels/import', async ({ request }) => {
        importBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json(buildLabelImportResponse({ imported_count: 5, positive_count: 2, negative_count: 3 }));
      }),
    );

    const { unmount } = renderWithProviders(<WaterfallChartViewer />);
    const srcL = (await screen.findByLabelText('Left source dataset')) as HTMLSelectElement;
    const srcR = screen.getByLabelText('Right source dataset') as HTMLSelectElement;
    fireEvent.change(srcL, { target: { value: 'hospital_b' } });
    fireEvent.change(srcR, { target: { value: 'hospital_a' } });
    fireEvent.change(screen.getByLabelText('Lookup left record ID'), { target: { value: '900' } });
    fireEvent.change(screen.getByLabelText('Lookup right record ID'), { target: { value: '901' } });
    await user.click(screen.getByRole('button', { name: 'Inspect Pair' }));
    expect(await screen.findByRole('alert')).toBeInstanceOf(HTMLElement);
    unmount();

    // Holdout import with roundId and targetKind toggle
    const onClose = vi.fn();
    const client = createApiClient(TEST_ENDPOINT);
    renderWithProviders(
      <PairwiseLabelImportModal open={true} onClose={onClose} client={client} defaultKind="holdout" roundId="r_ho_7" />,
    );
    fireEvent.change(screen.getByTestId('import-file-path-input'), { target: { value: 'C:/ho.csv' } });
    await user.click(screen.getByRole('button', { name: 'Detect Columns' }));
    await waitFor(() => expect(screen.getByLabelText('Left ID Column').tagName).toBe('SELECT'));
    fireEvent.change(screen.getByTestId('import-target-kind-select'), { target: { value: 'imported' } });
    fireEvent.change(screen.getByTestId('import-target-kind-select'), { target: { value: 'holdout' } });
    await user.click(screen.getByTestId('submit-import-labels-btn'));
    await waitFor(() => {
      expect(importBodies[0]).toMatchObject({
        kind: 'holdout',
        round_id: 'r_ho_7',
        label_set_name: 'Holdout Measuring Set',
      });
    });
  });
});
