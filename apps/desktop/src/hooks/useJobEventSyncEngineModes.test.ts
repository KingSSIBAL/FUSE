import React from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { renderHook, act, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { buildJobResponse, buildPagedJobsResponse } from '@/test/mswTyped';
import { ApiClient, type EngineEndpoint } from '@/api/client';
import * as endpoints from '@/api/generated/endpoints';
import type { SSEConnectionStatus } from '@/api/sse';
import type { EngineContextValue } from '@/context/EngineContext';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import { useJobEventSync } from './useJobEventSync';

const ENDPOINT_8001: EngineEndpoint = {
  port: 8001,
  token: 'tok-8001',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
};
const ENDPOINT_ALT: EngineEndpoint = {
  port: 8002,
  token: 'tok-alt',
  baseUrl: 'http://127.0.0.1:8001/alt/api/v1',
  version: '0.1.0',
};

const mocks = vi.hoisted(() => ({
  useEngine: vi.fn<() => EngineContextValue>(),
  connectSSEOverride: null as
    | ((onStatus?: (s: SSEConnectionStatus) => void) => () => void)
    | null,
  fetchJobsOverride: null as (() => Promise<unknown[]>) | null,
}));

vi.mock('@/context/EngineContext', () => ({
  useEngine: (): EngineContextValue => mocks.useEngine(),
}));

vi.mock('@/api/sse', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/api/sse')>();
  return {
    ...actual,
    connectSSE: (
      baseUrlOrConfig: Parameters<typeof actual.connectSSE>[0],
      token?: string,
      onEvent?: Parameters<typeof actual.connectSSE>[2],
      options?: Parameters<typeof actual.connectSSE>[3],
    ): (() => void) => {
      if (mocks.connectSSEOverride) {
        return mocks.connectSSEOverride(options?.onStatusChange);
      }
      return actual.connectSSE(baseUrlOrConfig, token, onEvent, options);
    },
    fetchJobsSnapshot: (
      baseUrl: string,
      token?: string,
      signal?: AbortSignal,
    ) => {
      if (mocks.fetchJobsOverride) {
        return mocks.fetchJobsOverride() as ReturnType<typeof actual.fetchJobsSnapshot>;
      }
      return actual.fetchJobsSnapshot(baseUrl, token, signal);
    },
  };
});

function resetAll(): void {
  mocks.useEngine.mockReset();
  mocks.connectSSEOverride = null;
  mocks.fetchJobsOverride = null;
  useUIStore.getState().resetUIStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
}

function makeWrapper(qc: QueryClient) {
  return ({ children }: { children: React.ReactNode }): React.JSX.Element =>
    React.createElement(QueryClientProvider, { client: qc }, children);
}

describe('useJobEventSync endpointProp vs EngineContext & resolveClient port', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('skips SSE and hydration when engine status is connecting even if endpoint has baseUrl', async () => {
    useUIStore.getState().setSelectedProject('p_conn');
    let sseCalls = 0;
    let jobsCalls = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs', () => {
        jobsCalls += 1;
        return HttpResponse.json(buildPagedJobsResponse([]));
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () => {
        sseCalls += 1;
        return new HttpResponse(': ok\n\n', { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
      }),
    );
    mocks.useEngine.mockReturnValue({
      endpoint: ENDPOINT_8001,
      status: 'connecting',
      error: null,
      isTauriMode: false,
      restartSeq: 0,
      client: null,
      retryConnect: async () => {},
    });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const { unmount } = renderHook(() => useJobEventSync(), { wrapper: makeWrapper(qc) });
    await act(async () => {
      await Promise.resolve();
    });
    expect(sseCalls).toBe(0);
    expect(jobsCalls).toBe(0);
    unmount();
  });

  it('prefers endpointProp over offline EngineContext and isolates resolveClient from engineClient', async () => {
    useUIStore.getState().setSelectedProject('p_ep_iso');
    const engineClient8001 = new ApiClient(ENDPOINT_8001);
    const engineReqSpy = vi.spyOn(engineClient8001, 'requestRaw');
    const modelsSpy = vi.spyOn(endpoints, 'listModelsApiV1TrainingModelsGet');

    let ctrlAlt!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    let modelsAltCalls = 0;
    server.use(
      http.get('http://127.0.0.1:8001/alt/api/v1/jobs', () => HttpResponse.json(buildPagedJobsResponse([]))),
      http.get('http://127.0.0.1:8001/alt/api/v1/training/models', () => {
        modelsAltCalls += 1;
        return HttpResponse.json({ rows: [{ version: 3, applied: true }] });
      }),
      http.get('http://127.0.0.1:8001/alt/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({
            start(c) {
              ctrlAlt = c;
              c.enqueue(enc.encode(': ok\n\n'));
            },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );
    mocks.useEngine.mockReturnValue({
      endpoint: null,
      status: 'error',
      error: new Error('down'),
      isTauriMode: false,
      restartSeq: 0,
      client: engineClient8001,
      retryConnect: async () => {},
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT_ALT), { wrapper: makeWrapper(qc) });
    await waitFor(() => expect(ctrlAlt).toBeDefined());

    await act(async () => {
      ctrlAlt.enqueue(enc.encode('event: job.done\ndata: {"job_id":"j_alt","kind":"train"}\n\n'));
      await Promise.resolve();
    });
    await waitFor(() => expect(modelsAltCalls).toBe(1));
    expect(engineReqSpy).not.toHaveBeenCalled();
    const firstClientArg = modelsSpy.mock.calls[0]?.[1]?.client;
    expect(firstClientArg?.endpoint.port).toBe(8002);

    ctrlAlt.close();
    unmount();
  });
});

describe('useJobEventSync engineClientRef reuse', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('reuses engineClientRef.current when endpointProp is undefined', async () => {
    useUIStore.getState().setSelectedProject('p_reuse_client');
    const engineClient8001 = new ApiClient(ENDPOINT_8001);
    const engineReqSpy = vi.spyOn(engineClient8001, 'requestRaw');
    let ctrl8001!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs', () => HttpResponse.json(buildPagedJobsResponse([]))),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 5, applied: true }] }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({
            start(c) {
              ctrl8001 = c;
              c.enqueue(enc.encode(': ok\n\n'));
            },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );
    mocks.useEngine.mockReturnValue({
      endpoint: ENDPOINT_8001,
      status: 'online',
      error: null,
      isTauriMode: false,
      restartSeq: 0,
      client: engineClient8001,
      retryConnect: async () => {},
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const { unmount } = renderHook(() => useJobEventSync(), { wrapper: makeWrapper(qc) });
    await waitFor(() => expect(ctrl8001).toBeDefined());

    await act(async () => {
      ctrl8001.enqueue(enc.encode('event: job.done\ndata: {"job_id":"j_reuse","kind":"train"}\n\n'));
      await Promise.resolve();
    });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(5));
    expect(engineReqSpy).toHaveBeenCalledTimes(1);

    ctrl8001.close();
    unmount();
  });
});

describe('useJobEventSync Tauri retryConnect & disposed guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('calls retryConnect on SSE error only when endpointProp is undefined and isTauriMode is true', async () => {
    vi.useFakeTimers();
    let sseAttempts = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs', () => HttpResponse.json(buildPagedJobsResponse([]))),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () => {
        sseAttempts += 1;
        return new HttpResponse(null, { status: 401 });
      }),
    );

    const retryConnect = vi.fn(async () => {});
    mocks.useEngine.mockReturnValue({
      endpoint: ENDPOINT_8001,
      status: 'online',
      error: null,
      isTauriMode: true,
      restartSeq: 0,
      client: new ApiClient(ENDPOINT_8001),
      retryConnect,
    });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });

    const hWithProp = renderHook(() => useJobEventSync(ENDPOINT_8001), { wrapper: makeWrapper(qc) });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(sseAttempts).toBe(1);
    expect(retryConnect).not.toHaveBeenCalled();
    hWithProp.unmount();

    const hNoProp = renderHook(() => useJobEventSync(), { wrapper: makeWrapper(qc) });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(retryConnect).toHaveBeenCalledTimes(1);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2050);
    });
    expect(sseAttempts).toBe(3);
    hNoProp.unmount();
  });

  it('does not schedule reconnect after unmount while retryConnect is pending', async () => {
    vi.useFakeTimers();
    let sseAttempts = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs', () => HttpResponse.json(buildPagedJobsResponse([]))),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () => {
        sseAttempts += 1;
        return new HttpResponse(null, { status: 401 });
      }),
    );
    let resolveRetry!: () => void;
    const retryConnect = vi.fn(
      () =>
        new Promise<void>((r) => {
          resolveRetry = r;
        }),
    );
    mocks.useEngine.mockReturnValue({
      endpoint: ENDPOINT_8001,
      status: 'online',
      error: null,
      isTauriMode: true,
      restartSeq: 0,
      client: new ApiClient(ENDPOINT_8001),
      retryConnect,
    });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const { unmount } = renderHook(() => useJobEventSync(), { wrapper: makeWrapper(qc) });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(retryConnect).toHaveBeenCalledTimes(1);
    unmount();
    await act(async () => {
      resolveRetry();
      await Promise.resolve();
      await vi.advanceTimersByTimeAsync(3000);
    });
    expect(sseAttempts).toBe(1);
  });
});

describe('useJobEventSync restartSeq, job.progress skip & onStatusChange guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('re-hydrates on restartSeq increment without project change and skips handleJobEvent on job.progress', async () => {
    useUIStore.getState().setSelectedProject('p_rseq');
    const origHandleJobEvent = useJobStore.getState().handleJobEvent;
    const handleJobEventSpy = vi.fn(origHandleJobEvent);
    useJobStore.setState({ handleJobEvent: handleJobEventSpy });
    try {
      let jobsCalls = 0;
      let ctrl!: ReadableStreamDefaultController<Uint8Array>;
      const enc = new TextEncoder();
      server.use(
        http.get('http://127.0.0.1:8001/api/v1/jobs', () => {
          jobsCalls += 1;
          return HttpResponse.json(
            jobsCalls >= 2
              ? buildPagedJobsResponse([buildJobResponse({ id: 'j_rseq', kind: 'profile', status: 'interrupted', progress: 0.2 })])
              : buildPagedJobsResponse([]),
          );
        }),
        http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
          new HttpResponse(
            new ReadableStream<Uint8Array>({
              start(c) {
                ctrl = c;
                c.enqueue(enc.encode(': ok\n\n'));
              },
            }),
            { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
          ),
        ),
      );
      let rSeq = 0;
      mocks.useEngine.mockImplementation(() => ({
        endpoint: ENDPOINT_8001,
        status: 'online',
        error: null,
        isTauriMode: false,
        restartSeq: rSeq,
        client: new ApiClient(ENDPOINT_8001),
        retryConnect: async () => {},
      }));
      const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
      const { rerender, unmount } = renderHook(() => useJobEventSync(), { wrapper: makeWrapper(qc) });
      await waitFor(() => expect(ctrl).toBeDefined());
      await waitFor(() => expect(jobsCalls).toBe(1));

      await act(async () => {
        ctrl.enqueue(enc.encode('event: job.progress\ndata: {"job_id":"j_p_skip","progress":0.4}\n\n'));
        await Promise.resolve();
      });
      await waitFor(() => expect(useJobProgressStore.getState().activeJobId).toBe('j_p_skip'));
      expect(handleJobEventSpy).not.toHaveBeenCalled();

      rSeq = 1;
      rerender();
      await waitFor(() => expect(jobsCalls).toBeGreaterThanOrEqual(2));
      await waitFor(() => expect(useJobStore.getState().jobs['j_rseq']?.status).toBe('interrupted'));

      ctrl.close();
      unmount();
    } finally {
      useJobStore.setState({ handleJobEvent: origHandleJobEvent });
    }
  });

  it('deduplicates pending reconnect timers and ignores post-dispose onStatusChange callbacks', async () => {
    vi.useFakeTimers();
    let capturedOnStatusChange: ((s: SSEConnectionStatus) => void) | undefined;
    const fetchSpy = vi.fn(async () => [] as unknown[]);
    mocks.fetchJobsOverride = fetchSpy;
    mocks.connectSSEOverride = (onStatus) => {
      capturedOnStatusChange = onStatus;
      return () => {};
    };
    mocks.useEngine.mockReturnValue({
      endpoint: ENDPOINT_8001,
      status: 'online',
      error: null,
      isTauriMode: false,
      restartSeq: 0,
      client: new ApiClient(ENDPOINT_8001),
      retryConnect: async () => {},
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const setTimeoutSpy = vi.spyOn(globalThis, 'setTimeout');
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT_8001), { wrapper: makeWrapper(qc) });
    expect(capturedOnStatusChange).toBeTypeOf('function');

    setTimeoutSpy.mockClear();
    act(() => {
      capturedOnStatusChange?.('error');
      capturedOnStatusChange?.('error');
    });
    const reconnectCalls = setTimeoutSpy.mock.calls.filter((c) => c[1] === 2000);
    expect(reconnectCalls).toHaveLength(1);

    unmount();
    const callsBeforeDispose = fetchSpy.mock.calls.length;
    act(() => {
      capturedOnStatusChange?.('connected');
    });
    expect(fetchSpy.mock.calls.length).toBe(callsBeforeDispose);
  });
});

describe('useJobEventSync resolved fetchJobsSnapshot stale guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('guards resolved fetchJobsSnapshot by projectStateEpoch on A->B->A switch', async () => {
    const pending: Array<(rows: unknown[]) => void> = [];
    mocks.fetchJobsOverride = () => new Promise<unknown[]>((r) => { pending.push(r); });
    let capturedOnStatus: ((s: SSEConnectionStatus) => void) | undefined;
    mocks.connectSSEOverride = (onStatus) => { capturedOnStatus = onStatus; return () => {}; };
    mocks.useEngine.mockReturnValue({
      endpoint: ENDPOINT_8001, status: 'online', error: null, isTauriMode: false,
      restartSeq: 0, client: new ApiClient(ENDPOINT_8001), retryConnect: async () => {},
    });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const h1 = renderHook(() => useJobEventSync(ENDPOINT_8001), { wrapper: makeWrapper(qc) });
    act(() => {
      useUIStore.getState().setSelectedProject('proj_g_a');
      capturedOnStatus?.('connected');
    });
    expect(pending.length).toBe(2);

    act(() => {
      useUIStore.getState().setSelectedProject('proj_g_b');
      useUIStore.getState().setSelectedProject('proj_g_a');
    });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_ep_stale', kind: 'profile', progress: 0.1 });
    await act(async () => {
      pending.splice(0).forEach((r) => r([buildJobResponse({ id: 'j_ep_stale', kind: 'profile', status: 'completed', progress: 1 })]));
      await Promise.resolve();
    });
    h1.unmount();
    expect(useJobStore.getState().jobs['j_ep_stale']?.status).toBe('running');
  });

  it('guards resolved fetchJobsSnapshot by selectedProject without epoch change', async () => {
    const pending: Array<(rows: unknown[]) => void> = [];
    mocks.fetchJobsOverride = () => new Promise<unknown[]>((r) => { pending.push(r); });
    let capturedOnStatus: ((s: SSEConnectionStatus) => void) | undefined;
    mocks.connectSSEOverride = (onStatus) => { capturedOnStatus = onStatus; return () => {}; };
    mocks.useEngine.mockReturnValue({
      endpoint: ENDPOINT_8001, status: 'online', error: null, isTauriMode: false,
      restartSeq: 0, client: new ApiClient(ENDPOINT_8001), retryConnect: async () => {},
    });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const h1 = renderHook(() => useJobEventSync(ENDPOINT_8001), { wrapper: makeWrapper(qc) });
    act(() => {
      useUIStore.getState().setSelectedProject('proj_g_c');
      capturedOnStatus?.('connected');
    });
    expect(pending.length).toBe(2);
    const inflightResolvers = pending.splice(0);

    act(() => { useUIStore.setState({ selectedProject: 'proj_g_mutated' }); });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_sel_stale', kind: 'profile', progress: 0.1 });
    await act(async () => {
      inflightResolvers.forEach((r) => r([buildJobResponse({ id: 'j_sel_stale', kind: 'profile', status: 'completed', progress: 1 })]));
      await Promise.resolve();
    });
    h1.unmount();
    expect(useJobStore.getState().jobs['j_sel_stale']?.status).toBe('running');
  });

  it('guards resolved fetchJobsSnapshot by ctrl.signal.aborted on unmount', async () => {
    const pending: Array<(rows: unknown[]) => void> = [];
    mocks.fetchJobsOverride = () => new Promise<unknown[]>((r) => { pending.push(r); });
    let capturedOnStatus: ((s: SSEConnectionStatus) => void) | undefined;
    mocks.connectSSEOverride = (onStatus) => { capturedOnStatus = onStatus; return () => {}; };
    mocks.useEngine.mockReturnValue({
      endpoint: ENDPOINT_8001, status: 'online', error: null, isTauriMode: false,
      restartSeq: 0, client: new ApiClient(ENDPOINT_8001), retryConnect: async () => {},
    });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const h1 = renderHook(() => useJobEventSync(ENDPOINT_8001), { wrapper: makeWrapper(qc) });
    act(() => {
      useUIStore.getState().setSelectedProject('proj_g_unmount');
      capturedOnStatus?.('connected');
    });
    expect(pending.length).toBe(2);
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_unm_stale', kind: 'profile', progress: 0.1 });
    h1.unmount();
    await act(async () => {
      pending.splice(0).forEach((r) => r([buildJobResponse({ id: 'j_unm_stale', kind: 'profile', status: 'completed', progress: 1 })]));
      await Promise.resolve();
    });
    expect(useJobStore.getState().jobs['j_unm_stale']?.status).toBe('running');
  });
});
