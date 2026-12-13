import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { ApiClient } from '@/api/client';
import type { CandidatePair } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { useReviewDiagnosticsLoader } from './useReviewDiagnosticsLoader';

const DIAG_TOKEN = 'diag-secret-tok';
const CLIENT = new ApiClient({
  port: 8001,
  token: DIAG_TOKEN,
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
});

function requireDiagAuth(request: Request): HttpResponse<Record<string, unknown>> | null {
  if (request.headers.get('authorization') !== `Bearer ${DIAG_TOKEN}`) {
    return HttpResponse.json({ detail: 'Unauthorized' }, { status: 401 });
  }
  return null;
}

type LoaderProps = Parameters<typeof useReviewDiagnosticsLoader>[0];

function makeProps(overrides: Partial<LoaderProps> = {}) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const wrapper = ({ children }: { children: React.ReactNode }) =>
    React.createElement(QueryClientProvider, { client: qc }, children);
  const props: LoaderProps = {
    client: CLIENT,
    qc,
    currentProjectId: 'proj_diag_1',
    refreshKey: 0,
    activeModelVer: 'v1',
    modelOutVersion: undefined,
    scoresVisible: true,
    isBlindLocked: false,
    totalPairs: 2,
    activePair: { uid_l: '1', uid_r: '2', src_l: 'crm', src_r: 'erp' },
    applyBetaInPreview: false,
    mountedRef: { current: true },
    seqRef: { current: 1 },
    ...overrides,
  };
  return { qc, wrapper, props };
}

function installPrimaryDiagHandlers() {
  const previewUrls: string[] = [];
  const scorePairBodies: Array<Record<string, unknown>> = [];
  let holdPreview = false;

  server.use(
    http.get('http://127.0.0.1:8001/api/v1/training/models', ({ request }) => {
      const err = requireDiagAuth(request);
      if (err) return err;
      return HttpResponse.json({
        rows: [
          {
            version: 'v1',
            kind: 'em',
            applied: true,
            metrics: {
              cleanlab_excluded_count: 4,
              beta_calibration: { a: 1.1, b: 0.9, c: -0.05 },
              bayes_factor_monotonicity: {
                is_monotonic: false,
                warning_count: 1,
                warnings: [{ comparison: 'email', higher_level_label: 'Exact', lower_level_label: 'Fuzzy' }],
              },
            },
          },
        ],
      });
    }),
    http.get('http://127.0.0.1:8001/api/v1/projects/config', ({ request }) => {
      const err = requireDiagAuth(request);
      if (err) return err;
      return HttpResponse.json({
        name: 'Diag Project',
        ltt: { enabled: true, lower_threshold: 0.2, upper_threshold: 0.8 },
      });
    }),
    http.get('http://127.0.0.1:8001/api/v1/predict/pairs', ({ request }) => {
      const err = requireDiagAuth(request);
      if (err) return err;
      previewUrls.push(request.url);
      if (holdPreview) return new Promise<Response>(() => {});
      const useBeta = new URL(request.url).searchParams.get('use_beta_calibration') === 'true';
      return HttpResponse.json({
        rows: [
          {
            join_key_l: '1',
            join_key_r: '2',
            source_dataset_l: 'crm',
            source_dataset_r: 'erp',
            match_weight: 1.0,
            match_probability: 0.61,
            calibrated_probability: useBeta ? 0.89 : null,
          },
        ],
      });
    }),
    http.post('http://127.0.0.1:8001/api/v1/predict/score-pair', async ({ request }) => {
      const err = requireDiagAuth(request);
      if (err) return err;
      scorePairBodies.push((await request.json()) as Record<string, unknown>);
      return HttpResponse.json({ match_weight: 2.0, match_probability: 0.77, calibrated_probability: 0.84 });
    }),
  );

  return {
    previewUrls,
    scorePairBodies,
    setHoldPreview: (v: boolean) => {
      holdPreview = v;
    },
  };
}

describe('useReviewDiagnosticsLoader: resolution, beta toggle & project reset', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_diag_1');
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('loads models/config/preview with auth client, toggles beta calibration, and resets all state on project switch', async () => {
    const { previewUrls, scorePairBodies, setHoldPreview } = installPrimaryDiagHandlers();

    const { wrapper, props } = makeProps();
    const { result, rerender } = renderHook((p: LoaderProps) => useReviewDiagnosticsLoader(p), {
      initialProps: props,
      wrapper,
    });

    await waitFor(() => expect(result.current.activePairProbability).toBe(0.61));
    expect(result.current.certifiedLtt).toEqual({ tauLo: 0.2, tauHi: 0.8, source: 'config' });
    expect(result.current.betaCalibration?.a).toBe(1.1);
    expect(result.current.bayesMonotonicity?.warningCount).toBe(1);
    expect(result.current.cleanlabExcludedCount).toBe(4);
    expect(previewUrls.some((u) => u.includes('model_version=v1'))).toBe(true);
    expect(scorePairBodies).toHaveLength(0);

    // Enabling applyBetaInPreview fetches calibrated preview
    rerender({ ...props, applyBetaInPreview: true });
    await waitFor(() => expect(result.current.activePairProbability).toBe(0.89));

    // Active pair missing from preview triggers POST /predict/score-pair fallback
    rerender({
      ...props,
      applyBetaInPreview: true,
      activePair: { uid_l: '99', uid_r: '100', src_l: 'crm', src_r: 'erp' },
    });
    await waitFor(() => expect(result.current.activePairProbability).toBe(0.84));
    expect(scorePairBodies[0]).toMatchObject({
      uid_l: '99',
      src_l: 'crm',
      uid_r: '100',
      src_r: 'erp',
      model_version: 'v1',
      use_beta_calibration: true,
    });

    // Switch to project B with client=null: all loaded state resets immediately
    act(() => {
      useUIStore.getState().setSelectedProject('proj_diag_2');
    });
    rerender({ ...props, currentProjectId: 'proj_diag_2', client: null, applyBetaInPreview: true });
    expect(result.current.certifiedLtt).toBeNull();
    expect(result.current.betaCalibration).toBeNull();
    expect(result.current.bayesMonotonicity).toBeNull();
    expect(result.current.cleanlabExcludedCount).toBe(0);
    expect(result.current.activePairProbability).toBeNull();

    // Switch back to project A while preview fetch is pending: previewLoadedKey was cleared so score-pair must NOT fire
    scorePairBodies.length = 0;
    setHoldPreview(true);
    act(() => {
      useUIStore.getState().setSelectedProject('proj_diag_1');
    });
    rerender({
      ...props,
      currentProjectId: 'proj_diag_1',
      client: CLIENT,
      applyBetaInPreview: true,
      activePair: { uid_l: '777', uid_r: '888', src_l: 'crm', src_r: 'erp' },
    });
    await waitFor(() => expect(result.current.certifiedLtt).not.toBeNull());
    expect(scorePairBodies).toHaveLength(0);
  });
});

describe('useReviewDiagnosticsLoader: error fallback & logit math', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_diag_1');
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('falls back to score-pair when preview endpoint errors, resets fallback prob on pair switch, and omits optional model_version when undefined', async () => {
    const previewUrls: string[] = [];
    const scorePairBodies: Array<Record<string, unknown>> = [];
    let scoreCall = 0;
    let resolveSecondScore: ((res: Response) => void) | undefined;

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => HttpResponse.json({ name: 'No LTT' })),
      http.get('http://127.0.0.1:8001/api/v1/predict/pairs', ({ request }) => {
        previewUrls.push(request.url);
        return HttpResponse.json({ detail: 'Preview unavailable' }, { status: 500 });
      }),
      http.post('http://127.0.0.1:8001/api/v1/predict/score-pair', async ({ request }) => {
        const err = requireDiagAuth(request);
        if (err) return err;
        scoreCall += 1;
        scorePairBodies.push((await request.json()) as Record<string, unknown>);
        if (scoreCall === 1) {
          return HttpResponse.json({ match_weight: 1.5, match_probability: 0.72, calibrated_probability: 0.81 });
        }
        return new Promise<Response>((res) => {
          resolveSecondScore = res;
        });
      }),
    );

    const { wrapper, props } = makeProps({
      qc: undefined,
      activeModelVer: undefined,
      applyBetaInPreview: true,
      activePair: { uid_l: '10', uid_r: '20', src_l: '', src_r: '' },
    });
    const { result, rerender } = renderHook((p: LoaderProps) => useReviewDiagnosticsLoader(p), {
      initialProps: props,
      wrapper,
    });

    await waitFor(() => expect(result.current.activePairProbability).toBe(0.81));
    expect(new URL(previewUrls[0] ?? 'http://localhost').searchParams.has('model_version')).toBe(false);
    expect(scorePairBodies[0]).toEqual({
      uid_l: '10',
      src_l: 'default',
      uid_r: '20',
      src_r: 'default',
      use_beta_calibration: true,
    });

    // Switching activePair immediately clears stale fallbackPairProb while new request is in flight
    rerender({
      ...props,
      qc: undefined,
      activeModelVer: undefined,
      applyBetaInPreview: true,
      activePair: { uid_l: '30', uid_r: '40', src_l: 'a', src_r: 'b' },
    });
    expect(result.current.activePairProbability).toBeNull();
    await waitFor(() => expect(typeof resolveSecondScore).toBe('function'));

    // Turning off applyBetaInPreview (with no certifiedLtt) cancels and keeps fallbackPairProb null
    rerender({
      ...props,
      qc: undefined,
      activeModelVer: undefined,
      applyBetaInPreview: false,
      activePair: { uid_l: '30', uid_r: '40', src_l: 'a', src_r: 'b' },
    });
    await act(async () => {
      resolveSecondScore?.(HttpResponse.json({ match_probability: 0.95, calibrated_probability: 0.99 }));
    });
    expect(result.current.activePairProbability).toBeNull();
  });
});

describe('useReviewDiagnosticsLoader: matchProbability & matchWeight logit math', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_diag_1');
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('resolves activePairProbability from pair matchProbability or matchWeight logit formula and obeys visibility/blind/synthetic guards', async () => {
    let previewCalls = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => HttpResponse.json({ name: 'Plain' })),
      http.get('http://127.0.0.1:8001/api/v1/predict/pairs', () => {
        previewCalls += 1;
        return HttpResponse.json({ rows: [] });
      }),
    );

    const pairWithProb: CandidatePair = {
      uid_l: '1',
      uid_r: '2',
      src_l: 'default',
      src_r: 'default',
      matchProbability: 0.73,
      matchWeight: 2,
    };
    const { wrapper, props } = makeProps({
      totalPairs: 0,
      applyBetaInPreview: false,
      activePair: pairWithProb,
    });
    const { result, rerender } = renderHook((p: LoaderProps) => useReviewDiagnosticsLoader(p), {
      initialProps: props,
      wrapper,
    });

    // Uses finite matchProbability directly; totalPairs=0 and no LTT/beta skips preview fetch
    expect(result.current.activePairProbability).toBe(0.73);
    expect(previewCalls).toBe(0);

    // Non-finite matchProbability falls through to finite matchWeight logit formula: 1 / (1 + 2^(-2)) = 0.8
    rerender({
      ...props,
      activePair: {
        uid_l: '1',
        uid_r: '2',
        matchProbability: Number.NaN,
        matchWeight: 2,
      },
    });
    expect(result.current.activePairProbability).toBeCloseTo(0.8, 6);

    // Non-finite matchWeight yields null
    rerender({
      ...props,
      activePair: {
        uid_l: '1',
        uid_r: '2',
        matchProbability: Number.POSITIVE_INFINITY,
        matchWeight: Number.POSITIVE_INFINITY,
      },
    });
    expect(result.current.activePairProbability).toBeNull();

    // Hidden scores, blind lock, null pair, and synthetic cluster pairs always return null
    rerender({ ...props, scoresVisible: false, activePair: pairWithProb });
    expect(result.current.activePairProbability).toBeNull();

    rerender({ ...props, scoresVisible: true, isBlindLocked: true, activePair: pairWithProb });
    expect(result.current.activePairProbability).toBeNull();

    rerender({ ...props, scoresVisible: true, isBlindLocked: false, activePair: null });
    expect(result.current.activePairProbability).toBeNull();

    rerender({
      ...props,
      scoresVisible: true,
      isBlindLocked: false,
      activePair: { ...pairWithProb, isClusterSynthetic: true },
    });
    expect(result.current.activePairProbability).toBeNull();
  });
});

describe('useReviewDiagnosticsLoader: stale guards & project-switch isolation', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_diag_1');
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('discards stale models/config/preview/score-pair responses on unmount, seqRef bump, project switch, and activeModelVer change', async () => {
    let resolveModels: ((res: Response) => void) | undefined;
    let resolveConfig: ((res: Response) => void) | undefined;
    let resolvePreview: ((res: Response) => void) | undefined;
    let rejectPreview: ((err: unknown) => void) | undefined;
    let previewReqNum = 0;
    let scorePairCalls = 0;

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => new Promise<Response>((res) => { resolveModels = res; })),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => new Promise<Response>((res) => { resolveConfig = res; })),
      http.get('http://127.0.0.1:8001/api/v1/predict/pairs', () => {
        previewReqNum += 1;
        if (previewReqNum === 1) {
          return new Promise<Response>((res, rej) => {
            resolvePreview = res;
            rejectPreview = rej;
          });
        }
        return new Promise<Response>(() => {});
      }),
      http.post('http://127.0.0.1:8001/api/v1/predict/score-pair', () => {
        scorePairCalls += 1;
        return HttpResponse.json({ match_probability: 0.99 });
      }),
    );

    const seqRef = { current: 1 };
    const mountedRef = { current: true };
    const { wrapper, props } = makeProps({
      qc: undefined,
      applyBetaInPreview: true,
      seqRef,
      mountedRef,
    });
    const { result, rerender, unmount } = renderHook((p: LoaderProps) => useReviewDiagnosticsLoader(p), {
      initialProps: props,
      wrapper,
    });

    await waitFor(() => {
      expect(typeof resolveModels).toBe('function');
      expect(typeof resolveConfig).toBe('function');
      expect(typeof resolvePreview).toBe('function');
    });

    // Bump seqRef -> stale responses for models/config/preview must be ignored
    seqRef.current = 2;
    await act(async () => {
      resolveModels?.(
        HttpResponse.json({
          rows: [{ version: 'v1', kind: 'em', applied: true, metrics: { cleanlab_excluded_count: 9 } }],
        }),
      );
      resolveConfig?.(HttpResponse.json({ ltt: { enabled: true, lower_threshold: 0.1, upper_threshold: 0.9 } }));
      rejectPreview?.(new Error('network fail'));
    });
    expect(result.current.cleanlabExcludedCount).toBe(0);
    expect(result.current.certifiedLtt).toBeNull();
    expect(scorePairCalls).toBe(0);

    // Changing scoresVisible to false clears previewLoadedKey; changing activeModelVer changes curPreviewKey
    rerender({ ...props, qc: undefined, applyBetaInPreview: true, scoresVisible: false, seqRef, mountedRef });
    rerender({ ...props, qc: undefined, applyBetaInPreview: true, scoresVisible: true, activeModelVer: 'v2', seqRef, mountedRef });
    expect(scorePairCalls).toBe(0);

    // mountedRef=false & unmount cleanup guard
    mountedRef.current = false;
    unmount();
    expect(scorePairCalls).toBe(0);
  });

  it('ignores stale preview resolution after project store switches before promise settles', async () => {
    let resolvePreview: ((res: Response) => void) | undefined;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => HttpResponse.json({ name: 'P' })),
      http.get('http://127.0.0.1:8001/api/v1/predict/pairs', () => new Promise<Response>((res) => { resolvePreview = res; })),
    );

    const { wrapper, props } = makeProps({ qc: undefined, applyBetaInPreview: true });
    const { result } = renderHook(() => useReviewDiagnosticsLoader(props), { wrapper });
    await waitFor(() => expect(typeof resolvePreview).toBe('function'));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_other_store');
    });
    await act(async () => {
      resolvePreview?.(
        HttpResponse.json({
          rows: [{ join_key_l: '1', join_key_r: '2', source_dataset_l: 'crm', source_dataset_r: 'erp', calibrated_probability: 0.95 }],
        }),
      );
    });
    expect(result.current.activePairProbability).toBeNull();
  });
});
