import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, renderHook, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { ApiClient } from '@/api/client';
import { showToast } from '@/lib/toast';
import { useUIStore } from '@/state/useUIStore';
import { AccuracyCurvesViewer, ScoreDistributionChart } from './AccuracyChartsAndKpis';
import { fmt, fmtCiRange, formatF1Ci95, useAccuracyKPIs } from './useAccuracyKPIs';

vi.mock('@/charts/VegaChart', () => ({
  VegaChart: ({ spec }: { spec: unknown }) => (
    <div data-testid="mock-vega-spec">{JSON.stringify(spec)}</div>
  ),
}));

const CLIENT = new ApiClient({
  port: 8001,
  token: 'tok',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
});

describe('AccuracyChartsAndKpis: ScoreDistributionChart & AccuracyCurvesViewer', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_charts', {
      id: 'p_charts',
      name: 'Charts',
      path: 'C:/p',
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
    });
  });
  afterEach(() => vi.restoreAllMocks());

  it('enhances layered and single-mark histogram specs with model threshold fallback', async () => {
    let specKind = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/charts/match_weights_histogram', () => {
        specKind += 1;
        if (specKind === 1) {
          return HttpResponse.json({
            kind: 'match_weights_histogram',
            spec: {
              data: { values: [{ x: 1, y: 2 }] },
              encoding: { x: { field: 'x' } },
              layer: [
                { mark: 'bar', encoding: { y: { field: 'y' } } },
                { mark: { type: 'bar' } },
                { mark: 'line' },
              ],
            },
          });
        }
        return HttpResponse.json({
          kind: 'match_weights_histogram',
          spec: {
            data: { values: [{ x: 1, y: 2 }] },
            mark: 'bar',
            encoding: { x: { field: 'x' } },
            params: [{ name: 'brush' }],
          },
        });
      }),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v2', applied: true, threshold_weight: 3.5 }] }),
      ),
    );

    const { unmount } = renderWithProviders(<ScoreDistributionChart />);
    await waitFor(() => expect(screen.getByTestId('mock-vega-spec').textContent).toContain('"rule"'));
    expect(screen.getByText(/Current Threshold:/i)).toBeInstanceOf(HTMLElement);
    unmount();

    renderWithProviders(<ScoreDistributionChart threshold={4.2} />);
    await waitFor(() => expect(screen.getByTestId('mock-vega-spec').textContent).toContain('4.2'));
  });

  it('renders empty states (auto vs holdout) and 3-column HT-weighted accuracy curves', async () => {
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/dashboard/curves', () =>
        HttpResponse.json({ precision_recall: [], roc: [], threshold_selection: [] }),
      ),
    );
    const { unmount } = renderWithProviders(<AccuracyCurvesViewer evalMode="holdout" />);
    await waitFor(() => expect(screen.getByText(/No holdout annotations/i)).toBeInstanceOf(HTMLElement));
    unmount();

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/dashboard/curves', () =>
        HttpResponse.json({
          precision_recall: [{ x: 0.9, y: 0.95, threshold: 2.0 }],
          roc: [{ x: 0.05, y: 0.9, threshold: 2.0 }],
          threshold_selection: [{ x: 2.0, y: 0.92 }],
        }),
      ),
    );
    renderWithProviders(<AccuracyCurvesViewer evalMode="training" isHtWeighted />);
    await waitFor(() => expect(screen.getByTestId('threshold-curve-panel')).toBeInstanceOf(HTMLElement));
    expect(screen.getAllByText('HT Weighted')).toHaveLength(3);
  });
});

describe('useAccuracyKPIs: formatting, multi-source selection & truth-column updates', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_kpi');
  });
  afterEach(() => vi.restoreAllMocks());

  it('formats CI ranges and updates truth columns across multi-source projects with error rollback', async () => {
    expect(fmt(false, 0.5)).toBe('—');
    expect(fmt(true, 0.5)).toContain('50');
    expect(fmtCiRange({ lower: -0.1, upper: 1.2 })).toBe('[0.000, 1.000]');
    expect(formatF1Ci95(0.9, null, null)).toBe('');
    expect(formatF1Ci95(0.9, null, { lower: 0.85, upper: 0.95 })).toContain('[0.850, 0.950]');
    expect(formatF1Ci95(0.98, 0.05, null)).toContain('[0.930, 1.000]');
    expect(formatF1Ci95(0.8, 0.04, null)).toContain('±');

    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('s1');
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('p1');
    let putCount = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/dashboard/kpis', () =>
        HttpResponse.json({
          precision: 0.9,
          recall: 0.85,
          f1: 0.87,
          f1_ci95: 0.02,
          ci_95: { lower: 0.85, upper: 0.89 },
          f1_manski_lower: 0.84,
          f1_manski_upper: 0.9,
          evaluation_source: 'holdout_ht',
          effective_sample_size: 180,
          response_rate: 0.95,
          n_unsure: 2,
          holdout_stale: true,
          holdout_stale_reason: 'Model updated',
          round_history: [{ id: 'rh', is_holdout: true, status: 'completed', labeled_count: 50 }],
          clusters_count: 10,
          clusters_distribution: { '1': 4 },
          labels_count: 50,
          source_name: 'src_a',
          source_columns: ['cluster'],
          oasis_metrics: {
            f1: 0.88,
            precision: 0.9,
            recall: 0.86,
            tp: 40,
            fp: 4,
            fn: 6,
            total_matches: 46,
            sample_size: 50,
            population_size: 1000,
          },
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () =>
        HttpResponse.json({
          sources: [
            { name: 'src_a', columns: ['id', 'cluster'], truth_col: 'cluster' },
            { name: 'src_b', columns: ['id', 'cluster'], truth_col: '__none__' },
          ],
        }),
      ),
      http.put('http://127.0.0.1:8001/api/v1/sources/truth-column', () => {
        putCount += 1;
        return putCount <= 4 ? HttpResponse.json({ ok: true }) : new HttpResponse(null, { status: 500 });
      }),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }) =>
      React.createElement(QueryClientProvider, { client: qc }, children);
    const { result } = renderHook(() => useAccuracyKPIs(CLIENT, 'holdout'), { wrapper });

    await waitFor(() => expect(result.current.metrics?.hasHoldoutRound).toBe(true));
    expect(result.current.metrics?.oasisMetrics?.f1).toBe(0.88);
    expect(result.current.targetSrc).toBe('__all__');
    expect(result.current.availColumns).toEqual(['id', 'cluster']);

    await act(async () => {
      await result.current.handleTruthColChange('cluster');
      await result.current.handleTruthColChange('');
    });
    expect(okSpy).toHaveBeenCalledTimes(2);

    act(() => result.current.setTargetSrc('src_b'));
    expect(result.current.targetSrc).toBe('src_b');
    await act(async () => {
      await result.current.handleTruthColChange('cluster');
    });
    expect(probSpy).toHaveBeenCalledWith('Failed to update truth column', expect.anything());
  });
});

describe('AccuracyChartsAndKpis & useAccuracyKPIs edge and fallback branches', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_edge', {
      id: 'p_edge',
      name: 'Edge',
      path: 'C:/e',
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
    });
  });
  afterEach(() => vi.restoreAllMocks());

  it('handles histogram errors, null layer items, missing mark/encoding, array models, and 2-col curves', async () => {
    let call = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/charts/match_weights_histogram', () => {
        call += 1;
        if (call === 1) return HttpResponse.json({ detail: 'No pairs' }, { status: 400 });
        if (call === 2) {
          return HttpResponse.json({
            spec: { data: { values: [{ x: 1 }] }, layer: [null, { mark: { type: 'bar', color: '#111' } }] },
          });
        }
        return HttpResponse.json({ spec: { data: { values: [{ x: 1 }] } } });
      }),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () =>
        HttpResponse.json([{ version: 1, applied: false, threshold_weight: null }]),
      ),
      http.get('http://127.0.0.1:8001/api/v1/dashboard/curves', () =>
        HttpResponse.json({ detail: 'No curves' }, { status: 400 }),
      ),
    );

    const a = renderWithProviders(<ScoreDistributionChart />);
    await waitFor(() => expect(call).toBe(1));
    expect(screen.getByText(/No scored pairs available/i)).toBeInstanceOf(HTMLElement);
    a.unmount();

    const b = renderWithProviders(<ScoreDistributionChart threshold={2.0} />);
    await waitFor(() => expect(screen.getByTestId('mock-vega-spec').textContent).toContain('#111'));
    b.unmount();

    const c = renderWithProviders(<ScoreDistributionChart threshold={2.0} />);
    await waitFor(() => expect(screen.getByTestId('mock-vega-spec').textContent).not.toContain('"rule"'));
    c.unmount();

    let curvesCalled = false;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/dashboard/curves', () => {
        curvesCalled = true;
        return HttpResponse.json({ detail: 'No curves' }, { status: 400 });
      }),
    );
    const d = renderWithProviders(<AccuracyCurvesViewer evalMode="auto" />);
    await waitFor(() => expect(curvesCalled).toBe(true));
    expect(await screen.findByText(/No labeled pairs available/i)).toBeInstanceOf(HTMLElement);
    d.unmount();
  });
});

describe('useAccuracyKPIs: null client, config/kpi errors & multi-source fallbacks', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_edge_kpi');
  });
  afterEach(() => vi.restoreAllMocks());

  it('handles null client, config/kpi failures, and single/multi-source empty-column fallbacks in useAccuracyKPIs', async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }) =>
      React.createElement(QueryClientProvider, { client: qc }, children);

    const nullHook = renderHook(() => useAccuracyKPIs(null, 'auto'), { wrapper });
    await act(async () => {
      await nullHook.result.current.handleTruthColChange('gt');
    });
    expect(nullHook.result.current.metrics).toBeNull();
    nullHook.unmount();

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/dashboard/kpis', () =>
        HttpResponse.json({ detail: 'KPI error' }, { status: 400 }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () =>
        HttpResponse.json({ detail: 'Config error' }, { status: 400 }),
      ),
    );
    const errHook = renderHook(() => useAccuracyKPIs(CLIENT, 'auto'), { wrapper });
    await waitFor(() => expect(errHook.result.current.error).not.toBeNull());
    errHook.unmount();

    // Multi-source with empty columns falling back to metrics.sourceColumns and unmatched newCol
    const putSources: string[] = [];
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/dashboard/kpis', () =>
        HttpResponse.json({ labels_count: 5, source_name: 's_fb', source_columns: ['gt_col'], truth_col: null }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () =>
        HttpResponse.json({
          sources: [
            { name: 's1', columns: [], truth_col: null },
            { name: 's2', columns: ['other_only'], truth_col: null },
          ],
        }),
      ),
      http.put('http://127.0.0.1:8001/api/v1/sources/truth-column', async ({ request }) => {
        const body = (await request.json()) as { source_name: string };
        putSources.push(body.source_name);
        return HttpResponse.json({ ok: true });
      }),
    );
    const qc2 = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper2 = ({ children }: { children: React.ReactNode }) =>
      React.createElement(QueryClientProvider, { client: qc2 }, children);
    const fbHook = renderHook(() => useAccuracyKPIs(CLIENT, 'auto'), { wrapper: wrapper2 });
    await waitFor(() => expect(fbHook.result.current.cfgSources).toHaveLength(2));
    act(() => fbHook.result.current.setTargetSrc('s1'));
    expect(fbHook.result.current.availColumns).toEqual(['gt_col']);
    act(() => fbHook.result.current.setTargetSrc('__all__'));
    await act(async () => {
      await fbHook.result.current.handleTruthColChange('unmatched_col');
    });
    expect(putSources).toEqual(['s1']);
  });
});
