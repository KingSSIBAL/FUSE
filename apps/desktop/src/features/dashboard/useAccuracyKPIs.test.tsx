import React from 'react';
import { beforeEach, describe, expect, it } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { ApiClient } from '@/api/client';
import { useUIStore } from '@/state/useUIStore';
import { fmt, fmtCiRange, formatF1Ci95, useAccuracyKPIs } from './useAccuracyKPIs';

const CLIENT = new ApiClient({
  port: 8001,
  token: 'tok',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
});

function createWrapper() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={qc}>{children}</QueryClientProvider>
  );
}

describe('useAccuracyKPIs: pure format helpers', () => {
  it('formats CI ranges, probability flags, and bounded vs symmetric F1 CI strings', () => {
    expect(fmtCiRange({ lower: -0.05, upper: 1.12 })).toBe('[0.000, 1.000]');
    expect(fmt(true, 0.75)).toBe('0.750');
    expect(fmt(false, 0.75)).toBe('—');

    expect(formatF1Ci95(0.8, null, null)).toBe('');
    expect(formatF1Ci95(0.8, null, { lower: 0.7, upper: 0.9 })).toBe('[0.700, 0.900] (approx. 95% CI)');
    expect(formatF1Ci95(0.95, 0.1, { lower: 0.85, upper: 1.0 })).toBe('[0.850, 1.000] (approx. 95% CI)');
    expect(formatF1Ci95(0.05, 0.1, null)).toBe('[0.000, 0.150] (approx. 95% CI)');
    expect(formatF1Ci95(0.8, 0.05, null)).toBe('±0.050 (approx. 95% CI)');
  });
});

describe('useAccuracyKPIs: null client, single-source fallback, and holdout metadata', () => {
  beforeEach(() => {
    useUIStore.setState({ selectedProject: 'p_kpi', projectMetadata: null });
  });

  it('handles null client cleanly and parses holdout/oasis/stale KPIs with config error fallback', async () => {
    const nullHook = renderHook(() => useAccuracyKPIs(null, 'auto'), { wrapper: createWrapper() });
    expect(nullHook.result.current.metrics).toBeNull();
    expect(nullHook.result.current.selectedTruthCol).toBe('');
    await act(async () => {
      await nullHook.result.current.handleTruthColChange('cluster');
    });
    expect(nullHook.result.current.selectedTruthCol).toBe('cluster');

    useUIStore.setState({
      selectedProject: 'p_kpi',
      projectMetadata: {
        id: 'p_kpi',
        name: 'KPI',
        path: 'C:/p',
        linkMode: 'dedupe_only',
        activeModelVersion: 'v3',
        isModelApplied: true,
        hasSources: true,
        isProfiled: true,
        isNormalized: true,
        hasModel: true,
        hasPredictions: true,
        hasClusters: true,
        labelCount: 25,
      },
    });

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => new HttpResponse(null, { status: 400 })),
      http.get('http://127.0.0.1:8001/api/v1/dashboard/kpis', ({ request }) => {
        const u = new URL(request.url);
        expect(u.searchParams.get('model_version')).toBe('v3');
        expect(u.searchParams.get('evaluation_mode')).toBe('holdout');
        return HttpResponse.json({
          precision: 0.9,
          recall: 0.8,
          f1: 0.847,
          f0_5: 0.88,
          f2: 0.82,
          f1_ci95: 0.03,
          ci_95: { lower: 0.81, upper: 0.88 },
          f1_manski_lower: 0.75,
          f1_manski_upper: 0.92,
          precision_ci_95: { lower: 0.85, upper: 0.95 },
          recall_ci_95: { lower: 0.74, upper: 0.86 },
          evaluation_source: 'holdout',
          effective_sample_size: 120,
          response_rate: 0.94,
          n_unsure: 4,
          holdout_stale: true,
          holdout_stale_reason: 'Blocking changed',
          round_history: [
            { round_id: 'r1', is_holdout: true, status: 'aborted', labeled_count: 10 },
            { round_id: 'r2', is_holdout: true, status: 'completed', labeled_count: 25 },
          ],
          mcc: 0.79,
          pr_auc: 0.91,
          b3_precision: 0.88,
          b3_recall: 0.85,
          b3_f1: 0.865,
          clusters_count: 42,
          clusters_distribution: { '1': 15, '2': 27 },
          labels_count: 25,
          truth_col: 'ground_truth',
          source_name: 'people',
          source_columns: ['first_name', 'ground_truth'],
          oasis_metrics: {
            precision: 0.91,
            recall: 0.84,
            f1: 0.874,
            tp: 80,
            fp: 8,
            fn: 15,
            total_matches: 95,
            sample_size: 103,
            population_size: 1000,
          },
        });
      }),
    );

    const { result } = renderHook(() => useAccuracyKPIs(CLIENT, 'holdout'), { wrapper: createWrapper() });
    await waitFor(() => expect(result.current.metrics?.pairwiseF1).toBe(0.847));
    expect(result.current.metrics?.hasHoldoutRound).toBe(true);
    expect(result.current.metrics?.holdoutStale).toBe(true);
    expect(result.current.metrics?.holdoutStaleReason).toBe('Blocking changed');
    expect(result.current.metrics?.oasisMetrics?.f1).toBe(0.874);
    expect(result.current.metrics?.totalSingletons).toBe(15);
    expect(result.current.availColumns).toEqual(['first_name', 'ground_truth']);
    expect(result.current.targetSrc).toBe('people');
    expect(result.current.selectedTruthCol).toBe('ground_truth');
    act(() => {
      result.current.loadKpis();
    });
  });
});

describe('useAccuracyKPIs: multi-source selection, truth column updates, and errors', () => {
  beforeEach(() => {
    useUIStore.setState({ selectedProject: 'p_multi', projectMetadata: null });
  });

  it('switches sources, updates truth columns across matching sources, clears, and rolls back on error', async () => {
    const putCalls: Array<{ source_name: string; truth_col: string | null }> = [];
    let failPut = false;

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/dashboard/kpis', () =>
        HttpResponse.json({
          precision: 0.5,
          recall: 0.5,
          f1: 0.5,
          source_name: 'src_a',
          source_columns: ['fallback_col'],
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () =>
        HttpResponse.json({
          sources: [
            { name: 'src_a', columns: ['id', 'cluster'], truth_col: '__none__' },
            { name: 'src_b', columns: ['id', 'other_col'], truth_col: null },
            { name: 'src_c', columns: [], truth_col: null },
          ],
        }),
      ),
      http.put('http://127.0.0.1:8001/api/v1/sources/truth-column', async ({ request }) => {
        const body = (await request.json()) as { source_name: string; truth_col: string | null };
        putCalls.push(body);
        if (failPut) return new HttpResponse(null, { status: 400 });
        return HttpResponse.json({ ok: true });
      }),
    );

    const { result } = renderHook(() => useAccuracyKPIs(CLIENT, 'auto'), { wrapper: createWrapper() });
    await waitFor(() => expect(result.current.cfgSources).toHaveLength(3));
    expect(result.current.targetSrc).toBe('__all__');
    expect(result.current.availColumns).toEqual(['id', 'cluster', 'other_col']);
    expect(result.current.selectedTruthCol).toBe('');

    // Update truth column under __all__ -> targets src_a (has 'cluster') and src_c (empty columns)
    await act(async () => {
      await result.current.handleTruthColChange('cluster');
    });
    expect(putCalls).toEqual([
      { source_name: 'src_a', truth_col: 'cluster' },
      { source_name: 'src_c', truth_col: 'cluster' },
    ]);

    // Clear truth column under __all__ -> targets all 3 sources
    putCalls.length = 0;
    await act(async () => {
      await result.current.handleTruthColChange('');
    });
    expect(putCalls.map((c) => c.source_name)).toEqual(['src_a', 'src_b', 'src_c']);

    // Switch to specific source with empty columns -> falls back to metrics.sourceColumns
    act(() => {
      result.current.setTargetSrc('src_c');
    });
    expect(result.current.targetSrc).toBe('src_c');
    expect(result.current.availColumns).toEqual(['fallback_col']);

    // Switch to src_b and fail PUT -> rolls back overrideCol
    act(() => {
      result.current.setTargetSrc('src_b');
    });
    expect(result.current.availColumns).toEqual(['id', 'other_col']);
    failPut = true;
    await act(async () => {
      await result.current.handleTruthColChange('other_col');
    });
    expect(result.current.isSavingTruth).toBe(false);
    expect(result.current.selectedTruthCol).toBe('');
  });

  it('surfaces query error message when KPIs endpoint fails', async () => {
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/dashboard/kpis', () =>
        HttpResponse.json({ detail: 'kpis unavailable' }, { status: 400 }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => HttpResponse.json({ sources: [] })),
    );

    const { result } = renderHook(() => useAccuracyKPIs(CLIENT, 'training'), { wrapper: createWrapper() });
    await waitFor(() => expect(result.current.error).not.toBeNull());
  });
});
