import React from 'react';
import { describe, it, expect, vi, afterEach } from 'vitest';
import { waitFor, renderHook, act } from '@testing-library/react';
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query';
import { notifications } from '@mantine/notifications';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import {
  buildHealthResponse,
  buildJobResponse,
  buildModelVersionSummary,
  buildPagedJobsResponse,
  buildPagedModelsResponse,
  getHealthCheckApiV1HealthGetMockHandler,
  getListJobsApiV1JobsGetMockHandler,
  getListModelsApiV1TrainingModelsGetMockHandler,
} from '@/test/mswTyped';
import { registerJobWatcher, orvalFetch } from './client';
import { queryKeys } from './queryKeys';
import { EngineProvider, useEngine } from '@/context/EngineContext';
import { useJobEventSync, syncActiveModelMetadata } from '@/hooks/useJobEventSync';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import { copyToClipboard } from '@/lib/clipboard';

type TauriListenCb = (ev: { payload: unknown }) => void;

const tauriMocks = vi.hoisted(() => ({
  isTauri: vi.fn<() => boolean>(() => false),
  listen: vi.fn<(evt: string, cb: TauriListenCb) => Promise<() => void>>(async () => () => {}),
  writeText: vi.fn<(text: string) => Promise<void>>(async () => {}),
  getEngineEndpoint: vi.fn<() => Promise<unknown>>(async () => ({ status: 'error', error: 'mocked' })),
  restartEngine: vi.fn<() => Promise<unknown>>(async () => ({ status: 'error', error: 'mocked' })),
}));

vi.mock('@tauri-apps/api/core', () => ({ isTauri: () => tauriMocks.isTauri() }));
vi.mock('@tauri-apps/api/event', () => ({
  listen: (evt: string, cb: TauriListenCb) => tauriMocks.listen(evt, cb),
}));
vi.mock('@tauri-apps/plugin-clipboard-manager', () => ({
  writeText: (text: string) => tauriMocks.writeText(text),
}));
vi.mock('../bindings', () => ({
  commands: {
    getEngineEndpoint: () => tauriMocks.getEngineEndpoint(),
    restartEngine: () => tauriMocks.restartEngine(),
  },
}));

const ENDPOINT = {
  port: 8001,
  token: 'secret-bearer-123',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
};

function cleanupClientTest(): void {
  vi.useRealTimers();
  vi.restoreAllMocks();
  tauriMocks.isTauri.mockReset().mockReturnValue(false);
  tauriMocks.listen.mockReset().mockImplementation(async () => () => {});
  tauriMocks.writeText.mockReset().mockImplementation(async () => {});
  tauriMocks.getEngineEndpoint.mockReset().mockImplementation(async () => ({ status: 'error', error: 'mocked' }));
  tauriMocks.restartEngine.mockReset().mockImplementation(async () => ({ status: 'error', error: 'mocked' }));
  useUIStore.getState().resetUIStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
  registerJobWatcher((jobId, onUpdate) => {
    const snap = (): void => {
      const j = useJobStore.getState().jobs[jobId];
      if (j) onUpdate({ status: j.status, error: j.error ?? j.message, data: j.data });
    };
    snap();
    return useJobStore.subscribe(snap);
  });
}

describe('Clipboard fallback', () => {
  afterEach(cleanupClientTest);

  it('copyToClipboard uses Tauri writeText, falls back to navigator.clipboard.writeText, and returns false', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    tauriMocks.isTauri.mockReturnValue(true);
    const navWrite = vi.fn(async () => {});
    vi.stubGlobal('navigator', { clipboard: { writeText: navWrite } });
    try {
      expect(await copyToClipboard('alpha')).toBe(true);
      expect(tauriMocks.writeText).toHaveBeenCalledWith('alpha');
      expect(navWrite).not.toHaveBeenCalled();

      tauriMocks.writeText.mockRejectedValueOnce(new Error('tauri unavailable'));
      expect(await copyToClipboard('beta')).toBe(true);
      expect(navWrite).toHaveBeenCalledWith('beta');

      tauriMocks.isTauri.mockReturnValue(false);
      navWrite.mockRejectedValueOnce(new Error('denied'));
      expect(await copyToClipboard('gamma')).toBe(false);

      vi.stubGlobal('navigator', {});
      expect(await copyToClipboard('delta')).toBe(false);
    } finally {
      warnSpy.mockRestore();
    }
  });
});

describe('EngineContext 503 reset & restart sequencing', () => {
  afterEach(cleanupClientTest);

  it('EngineContext resets endpoint/activeApiClient on 503', async () => {
    server.use(http.get('http://127.0.0.1:8001/api/v1/health', () => new HttpResponse(null, { status: 503 })));
    const failHook = renderHook(() => useEngine(), {
      wrapper: ({ children }: { children: React.ReactNode }) => React.createElement(EngineProvider, null, children),
    });
    await waitFor(() => expect(failHook.result.current.status).toBe('error'));
    expect(failHook.result.current.endpoint).toBeNull();
    expect(failHook.result.current.client).toBeNull();
    failHook.unmount();
  });

  it('EngineContext sequences connect vs engine-restarted races', async () => {
    let restartCb: ((ev: { payload: { port: number; token: string; pid: number } }) => void) | undefined;
    let releaseFirstOpen: (() => void) | undefined;
    const firstOpenGate = new Promise<void>((res) => {
      releaseFirstOpen = res;
    });
    let healthMode: 'ok' | 'fail' | 'slow-fail' = 'ok';
    let releaseSlowHealth: (() => void) | undefined;
    const seenTokens: Array<string | null> = [];
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', async () => {
        if (healthMode === 'fail') return new HttpResponse(null, { status: 503 });
        if (healthMode === 'slow-fail') {
          healthMode = 'ok';
          await new Promise<void>((r) => {
            releaseSlowHealth = r;
          });
          return new HttpResponse(null, { status: 503 });
        }
        return HttpResponse.json(buildHealthResponse());
      }),
      http.get('http://127.0.0.1:8001/api/v1/ping', ({ request }) => {
        const auth = request.headers.get('authorization');
        seenTokens.push(auth);
        return HttpResponse.json({ auth });
      }),
      http.post('http://127.0.0.1:8001/api/v1/projects/open', async ({ request }) => {
        if (request.headers.get('authorization') === 'Bearer t2') {
          await firstOpenGate;
          return new HttpResponse(null, { status: 500 });
        }
        return HttpResponse.json({ ok: true });
      }),
    );

    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.listen.mockImplementation(async (evt, cb) => {
      if (evt === 'engine-restarted') {
        restartCb = cb as (ev: { payload: { port: number; token: string; pid: number } }) => void;
      }
      return () => {};
    });
    tauriMocks.getEngineEndpoint.mockResolvedValue({ status: 'ok', data: { port: 8001, token: 't1', pid: 10 } });

    useUIStore.getState().setSelectedProject('p1', {
      id: 'p1',
      name: 'P1',
      path: 'C:/p1',
      linkMode: 'dedupe_only',
      activeModelVersion: null,
      isModelApplied: false,
      hasSources: false,
      isProfiled: false,
      isNormalized: false,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { result, unmount } = renderHook(
      () => {
        const eng = useEngine();
        const [ready, setReady] = React.useState(false);
        React.useEffect(() => {
          if (eng.client) setReady(true);
        }, [eng.client]);
        const q = useQuery({
          queryKey: ['restart-probe'],
          queryFn: () => orvalFetch<{ data: { auth: string | null } }>('/api/v1/ping'),
          enabled: ready,
        });
        return { q, eng };
      },
      { wrapper },
    );
    await waitFor(() => {
      expect(restartCb).toBeDefined();
      expect(result.current.q.data?.data).toEqual({ auth: 'Bearer t1' });
    });
    seenTokens.length = 0;
    restartCb?.({ payload: { port: 8001, token: 't2', pid: 11 } });
    restartCb?.({ payload: { port: 8001, token: 't3', pid: 12 } });
    await waitFor(() => expect(result.current.q.data?.data).toEqual({ auth: 'Bearer t3' }));
    expect(seenTokens).toEqual(['Bearer t3']);
    releaseFirstOpen?.();
    await Promise.resolve();
    expect(useUIStore.getState().selectedProject).toBe('p1');

    healthMode = 'slow-fail';
    let slowRetry!: Promise<void>;
    act(() => {
      slowRetry = result.current.eng.retryConnect();
    });
    await waitFor(() => expect(releaseSlowHealth).toBeDefined());
    await act(async () => {
      restartCb?.({ payload: { port: 8001, token: 't4', pid: 13 } });
    });
    await waitFor(() => expect(result.current.eng.endpoint?.token).toBe('t4'));
    releaseSlowHealth?.();
    await act(async () => {
      await slowRetry;
    });
    expect(result.current.eng.status).toBe('online');
    expect(result.current.eng.endpoint?.token).toBe('t4');
    unmount();
  });
});

describe('EngineContext watchdog circuit-breaker & IPC-3 restart_engine', () => {
  afterEach(cleanupClientTest);

  it('transitions EngineContext to error/disconnected state when engine-watchdog-tripped fires', async () => {
    let watchdogCb: ((ev: { payload: number }) => void) | undefined;
    server.use(getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()));

    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.listen.mockImplementation(async (evt, cb) => {
      if (evt === 'engine-watchdog-tripped') watchdogCb = cb as (ev: { payload: number }) => void;
      return () => {};
    });
    tauriMocks.getEngineEndpoint.mockResolvedValue({ status: 'ok', data: { port: 8001, token: 't1', pid: 20 } });

    const { result, unmount } = renderHook(() => useEngine(), {
      wrapper: ({ children }: { children: React.ReactNode }) => React.createElement(EngineProvider, null, children),
    });
    await waitFor(() => {
      expect(result.current.status).toBe('online');
      expect(watchdogCb).toBeDefined();
    });

    act(() => {
      watchdogCb?.({ payload: 5 });
    });
    expect(result.current.status).toBe('error');
    expect(result.current.endpoint).toBeNull();
    expect(result.current.client).toBeNull();
    expect(result.current.error?.message).toContain('5 restart attempts');
    unmount();
  });

  it('invokes IPC-3 commands.restartEngine on Tauri health failure and re-opens active workspace path', async () => {
    let restartCalls = 0;
    const reopenedPaths: string[] = [];
    let engineHealthy = false;
    let allowHealthyRestart = true;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', () =>
        engineHealthy ? HttpResponse.json(buildHealthResponse()) : new HttpResponse(null, { status: 503 }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/projects/open', async ({ request }) => {
        const b = (await request.json()) as { path: string };
        reopenedPaths.push(b.path);
        return HttpResponse.json({ path: b.path });
      }),
    );

    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.getEngineEndpoint.mockImplementation(async () => {
      engineHealthy = false;
      return { status: 'ok', data: { port: 8001, token: 'dead-tok', pid: 50 } };
    });
    tauriMocks.restartEngine.mockImplementation(async () => {
      restartCalls += 1;
      engineHealthy = allowHealthyRestart;
      return {
        status: 'ok',
        data: {
          port: 8001,
          token: 'revived-tok',
          pid: 51,
          base_url: 'http://127.0.0.1:8001/api/v1',
          version: '0.1.0',
        },
      };
    });

    useUIStore.getState().setSelectedProject('C:/Workspaces/active_er', {
      id: 'C:/Workspaces/active_er',
      name: 'Active ER',
      path: 'C:/Workspaces/active_er',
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
    const hook = renderHook(() => useEngine(), {
      wrapper: ({ children }: { children: React.ReactNode }) => React.createElement(EngineProvider, null, children),
    });
    await waitFor(() => {
      expect(hook.result.current.error).toBeNull();
      expect(hook.result.current.status).toBe('online');
      expect(hook.result.current.endpoint?.token).toBe('revived-tok');
    });
    expect(restartCalls).toBe(1);
    expect(reopenedPaths).toEqual(['C:/Workspaces/active_er']);

    allowHealthyRestart = false;
    await act(async () => {
      await hook.result.current.retryConnect();
    });
    expect(hook.result.current.status).toBe('error');
    hook.unmount();
  });
});

describe('useJobEventSync model metadata & chronological hydration', () => {
  afterEach(cleanupClientTest);

  it('syncs model metadata, chronological hydration, reconnectSeq, and engine.restarted', async () => {
    const toastSpy = vi.spyOn(notifications, 'show').mockReturnValue('t1');
    let modelFetches = 0;
    useUIStore.getState().setSelectedProject('proj_rt_sync', {
      id: 'proj_rt_sync',
      name: 'RT',
      path: 'C:/rt',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 2,
    });
    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_hyd_tr', kind: 'train_em', progress: 0.5 });
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() =>
        buildPagedJobsResponse([
          buildJobResponse({ id: 'j_hyd_tr', kind: 'train_em', status: 'completed', progress: 1 }),
        ]),
      ),
      getListModelsApiV1TrainingModelsGetMockHandler(() => {
        modelFetches += 1;
        return buildPagedModelsResponse([
          buildModelVersionSummary({ version: `v${modelFetches + 1}`, applied: true, threshold_weight: 4.2 }),
        ]);
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          'event: job.done\ndata: {"job_id":"j_rt_done","kind":"retrain_round"}\n\n' +
            'event: job.interrupted\ndata: {"job_id":"j_int","kind":"predict"}\n\n',
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => {
      expect(modelFetches).toBeGreaterThanOrEqual(2);
      expect(useUIStore.getState().projectMetadata).toMatchObject({
        activeModelVersion: 3,
        isModelApplied: true,
        decisionThreshold: 4.2,
      });
    });
    expect(toastSpy).toHaveBeenCalledWith(expect.objectContaining({ title: 'Task interrupted: Predict interrupted' }));
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });
    unmount();

    let res1!: (v: unknown) => void;
    let res2!: (v: unknown) => void;
    const p1 = syncActiveModelMetadata({
      requestRaw: async () => ({ data: await new Promise((r) => { res1 = r; }), status: 200, headers: new Headers() }),
    } as never);
    const p2 = syncActiveModelMetadata({
      requestRaw: async () => ({ data: await new Promise((r) => { res2 = r; }), status: 200, headers: new Headers() }),
    } as never);
    res2({ rows: [{ version: 'v5', applied: true, threshold_weight: 5.5 }] });
    await p2;
    res1({ rows: [{ version: 'v4', applied: true, threshold_weight: 1.1 }] });
    await p1;
    expect(useUIStore.getState().projectMetadata).toMatchObject({ activeModelVersion: 5, decisionThreshold: 5.5 });
  });
});
