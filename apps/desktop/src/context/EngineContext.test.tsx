import React from 'react';
import { ErrorBoundary } from 'react-error-boundary';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, renderHook, act, waitFor, screen } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { buildHealthResponse, typedProblemResponse } from '@/test/mswTyped';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { orvalFetch, setActiveApiClient } from '@/api/client';
import { EngineProvider, useEngine } from './EngineContext';

type TauriListenCb = (ev: { payload: unknown }) => void;

const tauriMocks = vi.hoisted(() => ({
  isTauri: vi.fn<() => boolean>(() => false),
  listen: vi.fn<(evt: string, cb: TauriListenCb) => Promise<() => void>>(async () => () => {}),
  getEngineEndpoint: vi.fn<() => Promise<unknown>>(async () => ({ status: 'error', error: 'mocked' })),
  restartEngine: vi.fn<() => Promise<unknown>>(async () => ({ status: 'error', error: 'mocked' })),
}));

vi.mock('@tauri-apps/api/core', () => ({ isTauri: () => tauriMocks.isTauri() }));
vi.mock('../bindings', () => ({
  commands: {
    getEngineEndpoint: () => tauriMocks.getEngineEndpoint(),
    restartEngine: () => tauriMocks.restartEngine(),
  },
  events: {
    engineRestarted: {
      listen: (cb: TauriListenCb) => tauriMocks.listen('engine-restarted', cb),
    },
    engineWatchdogTripped: {
      listen: (cb: TauriListenCb) => tauriMocks.listen('engine-watchdog-tripped', cb),
    },
  },
}));

function seedActiveWorkspaceAndJobs(): void {
  useUIStore.getState().setSelectedProject('proj_crash', {
    id: 'proj_crash',
    name: 'Locked Hospital ER',
    path: 'C:/Workspaces/locked_hospital',
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 2,
  });
  useReviewStore.getState().setActiveRound('r_active', 'ls_1', ['default:1:default:2']);
  useJobStore.getState().handleJobEvent({
    event_type: 'job.started',
    job_id: 'job_ghost_1',
    kind: 'predict_full',
    progress: 0.45,
  });
  useJobProgressStore.getState().updateProgress({
    jobId: 'job_ghost_1',
    progress: 0.45,
    status: 'running',
  });
}

type RestartPayload = { port: number; token: string; pid: number; base_url: string; version: string };

function resetAll(): void {
  vi.restoreAllMocks();
  tauriMocks.isTauri.mockReset().mockReturnValue(false);
  tauriMocks.listen.mockReset().mockImplementation(async () => () => {});
  tauriMocks.getEngineEndpoint.mockReset().mockImplementation(async () => ({ status: 'error', error: 'mocked' }));
  tauriMocks.restartEngine.mockReset().mockImplementation(async () => ({ status: 'error', error: 'mocked' }));
  useUIStore.getState().resetUIStore();
  useReviewStore.getState().resetReviewStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
}

describe('EngineContext sidecar-restart reopen failure recovery (PA1-A8-06 & PA2-A8-03)', () => {
  beforeEach(resetAll);
  afterEach(resetAll);

  it('clears ghost jobs, resets UI/review stores, and shows error toast when manual restartEngine fails to reopen workspace', async () => {
    const errToastSpy = vi.spyOn(showToast, 'error').mockReturnValue('toast-id');
    seedActiveWorkspaceAndJobs();

    let healthHealthy = false;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', () =>
        healthHealthy ? HttpResponse.json(buildHealthResponse()) : new HttpResponse(null, { status: 503 }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/projects/open', () =>
        typedProblemResponse({ status: 423, title: 'Workspace Locked', detail: 'Lockfile held by another process' }),
      ),
    );

    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.getEngineEndpoint.mockResolvedValue({
      status: 'ok',
      data: { port: 8001, token: 'stale-tok', pid: 100 },
    });
    tauriMocks.restartEngine.mockImplementation(async () => {
      healthHealthy = true;
      return {
        status: 'ok',
        data: { port: 8001, token: 'fresh-tok', pid: 101, base_url: 'http://127.0.0.1:8001/api/v1' },
      };
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    const { result, unmount } = renderHook(() => useEngine(), { wrapper });

    await waitFor(() => {
      expect(result.current.status).toBe('online');
      expect(result.current.endpoint?.token).toBe('fresh-tok');
    });

    expect(useUIStore.getState().selectedProject).toBeNull();
    expect(useUIStore.getState().activeStage).toBe('projects');
    expect(useReviewStore.getState().activeRoundId).toBeNull();
    expect(useJobStore.getState().jobs).toEqual({});
    expect(useJobStore.getState().recentJobIds).toEqual([]);
    expect(useJobProgressStore.getState().activeJobId).toBeNull();
    expect(errToastSpy).toHaveBeenCalledWith(
      'Failed to reopen workspace "Locked Hospital ER" after engine restart: Lockfile held by another process',
      'Remediation: Inspect request parameters and retry.',
    );
    unmount();
  });

  it('clears ghost jobs, resets UI/review stores, and shows error toast when watchdog engine-restarted fails to reopen workspace', async () => {
    const errToastSpy = vi.spyOn(showToast, 'error').mockReturnValue('toast-id');
    let onRestarted: ((ev: { payload: { port: number; token: string; pid: number } }) => void) | undefined;

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', () => HttpResponse.json(buildHealthResponse())),
      http.post('http://127.0.0.1:8001/api/v1/projects/open', () =>
        typedProblemResponse({ status: 404, title: 'Missing Project', detail: 'Project directory was moved' }),
      ),
    );

    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.getEngineEndpoint.mockResolvedValue({
      status: 'ok',
      data: { port: 8001, token: 'tok-initial', pid: 200 },
    });
    tauriMocks.listen.mockImplementation(async (evt, cb) => {
      if (evt === 'engine-restarted') {
        onRestarted = cb as (ev: { payload: { port: number; token: string; pid: number } }) => void;
      }
      return () => {};
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    const { result, unmount } = renderHook(() => useEngine(), { wrapper });
    await waitFor(() => {
      expect(result.current.status).toBe('online');
      expect(onRestarted).toBeTypeOf('function');
    });

    seedActiveWorkspaceAndJobs();

    await act(async () => {
      onRestarted?.({ payload: { port: 8001, token: 'tok-watchdog', pid: 201 } });
    });

    await waitFor(() => {
      expect(result.current.endpoint?.token).toBe('tok-watchdog');
      expect(useUIStore.getState().selectedProject).toBeNull();
    });

    expect(useUIStore.getState().activeStage).toBe('projects');
    expect(useReviewStore.getState().activeRoundId).toBeNull();
    expect(useJobStore.getState().jobs).toEqual({});
    expect(useJobStore.getState().recentJobIds).toEqual([]);
    expect(errToastSpy).toHaveBeenCalledWith(
      'Failed to reopen workspace "Locked Hospital ER" after engine restart: Project directory was moved',
      'Remediation: Inspect request parameters and retry.',
    );
    unmount();
  });
});

describe('EngineContext sidecar-restart deduplication & online sync (W3-S5-03)', () => {
  beforeEach(resetAll);
  afterEach(resetAll);

  it('deduplicates engine-restarted emitted before and after manual restartEngine resolves, and surfaces watchdog health failure (W3-S5-03)', async () => {
    seedActiveWorkspaceAndJobs();
    const origHandleJobEvent = useJobStore.getState().handleJobEvent;
    const seenJobEvents: string[] = [];
    useJobStore.setState({
      handleJobEvent: (ev) => {
        seenJobEvents.push(ev.event_type);
        origHandleJobEvent(ev);
      },
    });

    let onRestarted: ((ev: { payload: { port: number; token: string; pid: number } }) => void) | undefined;
    let resolveListenersReady!: () => void;
    const listenersReady = new Promise<void>((r) => {
      resolveListenersReady = r;
    });
    let healthHealthy = false;
    let openCalls = 0;

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', () =>
        healthHealthy ? HttpResponse.json(buildHealthResponse()) : new HttpResponse(null, { status: 503 }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/projects/open', () => {
        openCalls += 1;
        return HttpResponse.json({ id: 'proj_crash', path: 'C:/Workspaces/locked_hospital' });
      }),
    );

    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.listen.mockImplementation(async (evt, cb) => {
      if (evt === 'engine-restarted') {
        onRestarted = cb as (ev: { payload: { port: number; token: string; pid: number } }) => void;
        resolveListenersReady();
      }
      return () => {};
    });
    tauriMocks.getEngineEndpoint.mockImplementation(async () => {
      await listenersReady;
      return { status: 'ok', data: { port: 8001, token: 'dead-tok', pid: 300 } };
    });
    tauriMocks.restartEngine.mockImplementation(async () => {
      healthHealthy = true;
      // Fire Tauri engine-restarted BEFORE restartEngine() resolves (in-flight manual restart)
      onRestarted?.({ payload: { port: 8001, token: 'dedup-tok', pid: 301 } });
      return {
        status: 'ok',
        data: { port: 8001, token: 'dedup-tok', pid: 301, base_url: 'http://127.0.0.1:8001/api/v1' },
      };
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    try {
      const { result, unmount } = renderHook(() => useEngine(), { wrapper });

      await waitFor(() => {
        expect(result.current.status).toBe('online');
        expect(result.current.endpoint?.token).toBe('dedup-tok');
      });

      // Fire duplicate Tauri engine-restarted AFTER connect() finishes with identical endpoint key
      await act(async () => {
        onRestarted?.({ payload: { port: 8001, token: 'dedup-tok', pid: 301 } });
        await Promise.resolve();
      });

      expect(openCalls).toBe(1);
      expect(seenJobEvents.filter((t) => t === 'engine.restarted')).toHaveLength(1);
      expect(result.current.restartSeq).toBe(1);

      // Genuine watchdog engine-restarted with failing health probe sets status='error' and clears key for retry
      healthHealthy = false;
      await act(async () => {
        onRestarted?.({ payload: { port: 8001, token: 'watchdog-tok', pid: 302 } });
      });
      await waitFor(() => {
        expect(result.current.status).toBe('error');
        expect(result.current.endpoint).toBeNull();
      });

      healthHealthy = true;
      await act(async () => {
        onRestarted?.({ payload: { port: 8001, token: 'watchdog-tok', pid: 302 } });
      });
      await waitFor(() => {
        expect(result.current.status).toBe('online');
        expect(result.current.endpoint?.token).toBe('watchdog-tok');
      });
      expect(openCalls).toBe(2);
      expect(result.current.restartSeq).toBe(2);
      unmount();
    } finally {
      useJobStore.setState({ handleJobEvent: origHandleJobEvent });
    }
  });
});

describe('EngineContext provider binding, error guard, and newer-sidecar race (F-096)', () => {
  beforeEach(resetAll);
  afterEach(resetAll);

  it('sets activeApiClient before child useEffect hooks call orvalFetch on online transition', async () => {
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', () => HttpResponse.json(buildHealthResponse())),
      http.get('http://127.0.0.1:8001/api/v1/outputs/tombstones', () =>
        HttpResponse.json({ total: 0, items: [], drift_telemetry: null }),
      ),
    );
    const ChildCaller = (): React.JSX.Element => {
      const { client } = useEngine();
      const [state, setState] = React.useState('waiting');
      React.useEffect(() => {
        if (!client) return;
        void orvalFetch<{ data: { total: number }; status: number }>('/api/v1/outputs/tombstones', { method: 'GET' })
          .then((res) => setState(`ok:${String(res.data.total)}`))
          .catch((err: unknown) => setState(`err:${err instanceof Error ? err.message : String(err)}`));
      }, [client]);
      return React.createElement('div', { 'data-testid': 'child-orval-state' }, state);
    };
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      React.createElement(
        QueryClientProvider,
        { client: qc },
        React.createElement(EngineProvider, null, React.createElement(ChildCaller)),
      ),
    );
    await waitFor(() => {
      expect(screen.getByTestId('child-orval-state').textContent).toBe('ok:0');
    });
  });
});

describe('EngineContext pure render derivation (W1B)', () => {
  beforeEach(resetAll);
  afterEach(resetAll);

  it('does not leak activeApiClient during an uncommitted render phase and clears on unmount', async () => {
    setActiveApiClient(null);
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', () => HttpResponse.json(buildHealthResponse())),
      http.get('http://127.0.0.1:8001/api/v1/outputs/tombstones', () =>
        HttpResponse.json({ total: 0, items: [], drift_telemetry: null }),
      ),
    );
    const ThrowOnOnlineRender = (): null => {
      const { status } = useEngine();
      if (status === 'online') throw new Error('Abort render before commit');
      return null;
    };
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    try {
      const { unmount } = render(
        <ErrorBoundary fallback={<div data-testid="render-aborted">aborted</div>}>
          <QueryClientProvider client={qc}>
            <EngineProvider>
              <ThrowOnOnlineRender />
            </EngineProvider>
          </QueryClientProvider>
        </ErrorBoundary>,
      );
      expect(await screen.findByTestId('render-aborted')).toBeInstanceOf(HTMLElement);
      await expect(orvalFetch('/api/v1/outputs/tombstones', { method: 'GET' })).rejects.toThrow(
        'Engine client not initialized',
      );
      unmount();
    } finally {
      errSpy.mockRestore();
      setActiveApiClient(null);
    }
  });

  it('throws when useEngine is called outside EngineProvider', () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    expect(() => renderHook(() => useEngine())).toThrow('useEngine must be used within an EngineProvider');
    errSpy.mockRestore();
  });

  it('accepts watchdog engine-restarted for a newer sidecar while manual restart recovery is still in flight (F-096)', async () => {
    seedActiveWorkspaceAndJobs();
    let onRestarted: ((ev: { payload: RestartPayload }) => void) | undefined;
    let resolveListenersReady!: () => void;
    const listenersReady = new Promise<void>((r) => {
      resolveListenersReady = r;
    });
    let releaseE1Open!: () => void;
    const e1OpenGate = new Promise<void>((r) => {
      releaseE1Open = r;
    });
    let e1OpenStarted!: () => void;
    const e1OpenStartedPromise = new Promise<void>((r) => {
      e1OpenStarted = r;
    });
    let e1Restarted = false;

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', () =>
        e1Restarted ? HttpResponse.json(buildHealthResponse()) : new HttpResponse(null, { status: 503 }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/projects/open', async ({ request }) => {
        if (request.headers.get('authorization') === 'Bearer e1-tok') {
          e1OpenStarted();
          await e1OpenGate;
          return new HttpResponse(null, { status: 503 });
        }
        return HttpResponse.json({ id: 'proj_crash', path: 'C:/Workspaces/locked_hospital' });
      }),
    );

    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.listen.mockImplementation(async (evt, cb) => {
      if (evt === 'engine-restarted') {
        onRestarted = cb as (ev: { payload: RestartPayload }) => void;
        resolveListenersReady();
      }
      return () => {};
    });
    tauriMocks.getEngineEndpoint.mockImplementation(async () => {
      await listenersReady;
      return { status: 'ok', data: { port: 8001, token: 'dead-e0', pid: 400, base_url: 'http://127.0.0.1:8001/api/v1', version: '0.5.0' } };
    });
    tauriMocks.restartEngine.mockImplementation(async () => {
      e1Restarted = true;
      return {
        status: 'ok',
        data: { port: 8001, token: 'e1-tok', pid: 401, base_url: 'http://127.0.0.1:8001/api/v1', version: '0.5.0' },
      };
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    const { result, unmount } = renderHook(() => useEngine(), { wrapper });
    await e1OpenStartedPromise;

    await act(async () => {
      onRestarted?.({
        payload: { port: 8001, token: 'e2-tok', pid: 402, base_url: 'http://127.0.0.1:8001/api/v1', version: '0.5.0' },
      });
    });

    await waitFor(() => {
      expect(result.current.status).toBe('online');
      expect(result.current.endpoint?.token).toBe('e2-tok');
      expect(result.current.endpoint?.pid).toBe(402);
    });

    releaseE1Open();
    await act(async () => {
      await Promise.resolve();
    });

    expect(result.current.status).toBe('online');
    expect(result.current.endpoint?.token).toBe('e2-tok');
    expect(result.current.endpoint?.pid).toBe(402);
    expect(useUIStore.getState().selectedProject).toBe('proj_crash');
    unmount();
  });
});

describe('EngineContext listener error logging & watchdog events (F-045)', () => {
  beforeEach(resetAll);
  afterEach(resetAll);

  it('logs listener attach failures and handles typed engineWatchdogTripped events (F-045)', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    server.use(http.get('http://127.0.0.1:8001/api/v1/health', () => HttpResponse.json(buildHealthResponse())));
    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.getEngineEndpoint.mockResolvedValue({
      status: 'ok',
      data: { port: 8001, token: 'tok-f045', pid: 500, base_url: 'http://127.0.0.1:8001/api/v1', version: '0.5.0' },
    });
    tauriMocks.listen.mockRejectedValueOnce(new Error('ipc listen unavailable'));

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    const { unmount } = renderHook(() => useEngine(), { wrapper });
    await waitFor(() => {
      expect(errSpy).toHaveBeenCalledWith(
        '[EngineContext] Failed to attach Tauri sidecar lifecycle listeners:',
        expect.any(Error),
      );
    });
    unmount();

    let onTripped: ((ev: { payload: number }) => void) | undefined;
    tauriMocks.listen.mockImplementation(async (evt, cb) => {
      if (evt === 'engine-watchdog-tripped') {
        onTripped = cb as (ev: { payload: number }) => void;
      }
      return () => {};
    });
    const { result, unmount: unmount2 } = renderHook(() => useEngine(), { wrapper });
    await waitFor(() => {
      expect(result.current.status).toBe('online');
      expect(onTripped).toBeTypeOf('function');
    });
    await act(async () => {
      onTripped?.({ payload: 5 });
    });
    expect(result.current.status).toBe('error');
    expect(result.current.error?.message).toContain('5 restart attempts');
    unmount2();
    errSpy.mockRestore();
  });
});

describe('EngineContext query-param resolution, error states, and NaN watchdog payload', () => {
  beforeEach(resetAll);
  afterEach(() => {
    window.history.replaceState({}, '', '/');
    resetAll();
  });

  it('resolves non-Tauri endpoint from ?port= and ?token= query params and falls into error on health failure', async () => {
    window.history.replaceState({}, '', '/?port=8001&token=qp-tok');
    let healthOk = true;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', () =>
        healthOk ? HttpResponse.json(buildHealthResponse()) : new HttpResponse(null, { status: 503 }),
      ),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    const { result, unmount } = renderHook(() => useEngine(), { wrapper });
    await waitFor(() => {
      expect(result.current.status).toBe('online');
      expect(result.current.endpoint?.port).toBe(8001);
      expect(result.current.endpoint?.token).toBe('qp-tok');
    });

    // Retry while health fails -> transitions to error
    healthOk = false;
    await act(async () => {
      await result.current.retryConnect();
    });
    expect(result.current.status).toBe('error');
    expect(result.current.endpoint).toBeNull();
    unmount();
  });

  it('handles ?engine_url= ending with /api/v1, Tauri getEngineEndpoint+restartEngine error, and NaN watchdog payload', async () => {
    window.history.replaceState({}, '', '/?engine_url=http://127.0.0.1:8001/api/v1/');
    server.use(http.get('http://127.0.0.1:8001/api/v1/health', () => HttpResponse.json(buildHealthResponse())));
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    const first = renderHook(() => useEngine(), { wrapper });
    await waitFor(() => {
      expect(first.result.current.status).toBe('online');
      expect(first.result.current.endpoint?.baseUrl).toBe('http://127.0.0.1:8001/api/v1');
    });
    first.unmount();

    // Tauri mode: getEngineEndpoint returns error AND restartEngine returns error
    let onTripped: ((ev: { payload: number }) => void) | undefined;
    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.getEngineEndpoint.mockResolvedValue({ status: 'error', error: 'no sidecar' });
    tauriMocks.restartEngine.mockResolvedValue({ status: 'error', error: 'spawn failed' });
    tauriMocks.listen.mockImplementation(async (evt, cb) => {
      if (evt === 'engine-watchdog-tripped') onTripped = cb as (ev: { payload: number }) => void;
      return () => {};
    });

    const second = renderHook(() => useEngine(), { wrapper });
    await waitFor(() => {
      expect(second.result.current.status).toBe('error');
      expect(second.result.current.error?.message).toContain('spawn failed');
      expect(onTripped).toBeTypeOf('function');
    });

    // NaN payload defaults to 5 attempts
    await act(async () => {
      onTripped?.({ payload: Number.NaN });
    });
    expect(second.result.current.error?.message).toContain('5 restart attempts');
    second.unmount();
  });
});
