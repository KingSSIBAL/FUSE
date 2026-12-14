import React from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { renderHook, act, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import {
  buildHealthResponse,
  buildJobResponse,
  buildPagedJobsResponse,
  getHealthCheckApiV1HealthGetMockHandler,
  getListJobsApiV1JobsGetMockHandler,
} from '@/test/mswTyped';
import { queryKeys } from '@/api/queryKeys';
import { EngineProvider } from '@/context/EngineContext';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import { useJobEventSync } from './useJobEventSync';

const ENDPOINT = {
  port: 8001,
  token: 'secret-bearer-123',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
};

function resetAll(): void {
  useUIStore.getState().resetUIStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
}

function makeWrapper(qc: QueryClient) {
  return ({ children }: { children: React.ReactNode }): React.JSX.Element =>
    React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
}

function buildTzSnapshot(jobsCall: number) {
  if (jobsCall === 1) {
    return buildPagedJobsResponse([
      buildJobResponse({
        id: 'j_tz_cl',
        kind: 'cluster',
        status: 'completed',
        progress: 1,
        finished_at: '2026-01-01T08:00:00Z',
      }),
      buildJobResponse({
        id: 'j_tz_tr',
        kind: 'train_em',
        status: 'completed',
        progress: 1,
        finished_at: '2026-01-01T10:00:00+05:00',
      }),
    ]);
  }
  return buildPagedJobsResponse([
    buildJobResponse({ id: 'j_prof_h', kind: 'profile', status: 'completed', progress: 1 }),
  ]);
}

describe('useJobEventSync chronological hydration & engine.restarted', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('handles chronological hydration ordering, engine.restarted hydration, and null endpoint', async () => {
    useUIStore.getState().setSelectedProject('p_chrono', {
      id: 'p_chrono',
      name: 'Chrono',
      path: 'C:/c',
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
    });
    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_train_first', kind: 'train_em', progress: 0.5 });
    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_cluster_second', kind: 'cluster', progress: 0.5 });

    let sseAttempts = 0;
    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    let jobsFetchCount = 0;

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 4, applied: true }] }),
      ),
      getListJobsApiV1JobsGetMockHandler(() => {
        jobsFetchCount += 1;
        if (jobsFetchCount === 1) {
          return buildPagedJobsResponse([
            buildJobResponse({
              id: 'j_cluster_second',
              kind: 'cluster',
              status: 'done',
              progress: 1,
              finished_at: '2026-11-01T00:00:02Z',
            }),
            buildJobResponse({
              id: 'j_train_first',
              kind: 'train_em',
              status: 'completed',
              progress: 1,
              finished_at: '2026-11-01T00:00:01Z',
            }),
          ]);
        }
        return buildPagedJobsResponse([
          buildJobResponse({
            id: 'j_after_restart',
            kind: 'profile',
            status: 'done',
            progress: 1,
            created_at: 'b_non_iso',
          }),
        ]);
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () => {
        sseAttempts += 1;
        if (sseAttempts === 1) {
          return new HttpResponse(
            new ReadableStream<Uint8Array>({
              start(c) {
                streamCtrl = c;
                c.enqueue(enc.encode(': open\n\n'));
              },
            }),
            { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
          );
        }
        return new HttpResponse(null, { status: 401 });
      }),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = makeWrapper(qc);

    const { rerender, unmount } = renderHook(({ ep }: { ep: typeof ENDPOINT | null }) => useJobEventSync(ep), {
      initialProps: { ep: null as typeof ENDPOINT | null },
      wrapper,
    });
    expect(sseAttempts).toBe(0);

    rerender({ ep: ENDPOINT });
    await waitFor(() => expect(jobsFetchCount).toBe(1));
    await waitFor(() => expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready'));
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(4));

    useJobProgressStore.getState().updateProgress({ jobId: 'j_x', progress: 0.5, status: 'running' });
    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_after_restart', kind: 'profile', progress: 0.2 });
    invSpy.mockClear();
    await act(async () => {
      streamCtrl.enqueue(enc.encode('event: engine.restarted\ndata: {}\n\n'));
      await Promise.resolve();
    });
    await waitFor(() => expect(jobsFetchCount).toBeGreaterThanOrEqual(2));
    expect(useJobProgressStore.getState().activeJobId).toBeNull();
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.status() });
    streamCtrl.close();
    unmount();
  });
});

describe('useJobEventSync SSE 401 reconnect timer', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('schedules 2000ms reconnect timer on SSE 401 and cancels it on unmount', async () => {
    let sseAttempts = 0;
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse([])),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () => {
        sseAttempts += 1;
        return new HttpResponse(null, { status: 401 });
      }),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = makeWrapper(qc);
    vi.useFakeTimers();
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(sseAttempts).toBe(1);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2050);
    });
    expect(sseAttempts).toBe(2);
    unmount();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(sseAttempts).toBe(2);
  });
});

describe('useJobEventSync failed-only hydration, non-ISO sort, offline engine & abort guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('skips offline engine and skips config/model sync on failed-only hydration', async () => {
    let sseCalls = 0;
    let modelCalls = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', () => new HttpResponse(null, { status: 503 })),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () => {
        sseCalls += 1;
        return new HttpResponse('', { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
      }),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = makeWrapper(qc);
    const { unmount: unmountOffline } = renderHook(() => useJobEventSync(), { wrapper });
    await act(async () => {
      await Promise.resolve();
    });
    expect(sseCalls).toBe(0);
    unmountOffline();

    useUIStore.getState().setSelectedProject('p_fail_hyd', {
      id: 'p_fail_hyd',
      name: 'FailHyd',
      path: 'C:/fh',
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
    });
    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_f_only', kind: 'train_em', progress: 0.2 });

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => {
        modelCalls += 1;
        return HttpResponse.json({ rows: [] });
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs', () =>
        HttpResponse.json(
          buildPagedJobsResponse([
            buildJobResponse({ id: 'j_f_only', kind: 'train_em', status: 'failed', progress: 0, error: 'Err' }),
          ]),
        ),
      ),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(': ok\n\n', { status: 200, headers: { 'Content-Type': 'text/event-stream' } }),
      ),
    );

    invSpy.mockClear();
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.detail('j_f_only') }));
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.status() });
    expect(invSpy).not.toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });
    expect(modelCalls).toBe(0);
    unmount();
  });
});

describe('useJobEventSync non-ISO timestamp sort & abort guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('sorts non-ISO timestamps and aborts in-flight fetchJobsSnapshot on unmount', async () => {
    let jobsMode: 'non_iso' | 'pending_abort' = 'non_iso';
    let abortObserved = false;
    let releaseAbortFetch!: () => void;
    useUIStore.getState().setSelectedProject('p_non_iso', {
      id: 'p_non_iso',
      name: 'NonIso',
      path: 'C:/ni',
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
    });
    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_ni_train', kind: 'train_em', progress: 0.3 });
    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_ni_cluster', kind: 'cluster', progress: 0.3 });

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('http://127.0.0.1:8001/api/v1/jobs', async ({ request }) => {
        if (jobsMode === 'non_iso') {
          return HttpResponse.json(
            buildPagedJobsResponse([
              buildJobResponse({
                id: 'j_ni_cluster',
                kind: 'cluster',
                status: 'completed',
                progress: 1,
                created_at: 'ts_2',
                finished_at: null,
              }),
              buildJobResponse({
                id: 'j_ni_train',
                kind: 'train_em',
                status: 'completed',
                progress: 1,
                created_at: 'ts_1',
                finished_at: null,
              }),
            ]),
          );
        }
        request.signal.addEventListener('abort', () => {
          abortObserved = true;
        });
        await new Promise<void>((r) => {
          releaseAbortFetch = r;
        });
        return HttpResponse.json(
          buildPagedJobsResponse([buildJobResponse({ id: 'j_aborted', kind: 'profile', status: 'completed', progress: 1 })]),
        );
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(': ok\n\n', { status: 200, headers: { 'Content-Type': 'text/event-stream' } }),
      ),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = makeWrapper(qc);
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(useJobStore.getState().jobs['j_ni_cluster']?.status).toBe('completed'));
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready');

    jobsMode = 'pending_abort';
    act(() => {
      useUIStore.getState().setSelectedProject('p_abort_proj');
    });
    await waitFor(() => expect(releaseAbortFetch).toBeDefined());
    unmount();
    expect(abortObserved).toBe(true);
    releaseAbortFetch();
    await Promise.resolve();
    expect(useJobStore.getState().jobs['j_aborted']).toBeUndefined();
  });
});

describe('useJobEventSync timezone chronological sort, profile-only hydration & reconnect cleanup', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('sorts timezone timestamps chronologically, skips model sync on profile hydration, and guards switch', async () => {
    useUIStore.getState().setSelectedProject('p_tz', {
      id: 'p_tz',
      name: 'TZ',
      path: 'C:/tz',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: false,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 0,
    });
    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_tz_tr', kind: 'train_em', progress: 0.5 });
    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_tz_cl', kind: 'cluster', progress: 0.5 });

    let jobsCall = 0;
    let modelCalls = 0;
    let ctrl!: ReadableStreamDefaultController<Uint8Array>;
    let releaseRestartJobs!: () => void;
    const enc = new TextEncoder();

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => {
        modelCalls += 1;
        return HttpResponse.json({ rows: [] });
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs', async () => {
        jobsCall += 1;
        if (jobsCall <= 2) {
          return HttpResponse.json(buildTzSnapshot(jobsCall));
        }
        await new Promise<void>((r) => {
          releaseRestartJobs = r;
        });
        return HttpResponse.json(
          buildPagedJobsResponse([
            buildJobResponse({ id: 'j_stale_restart', kind: 'profile', status: 'completed', progress: 1 }),
          ]),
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

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = makeWrapper(qc);
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });

    await waitFor(() => expect(jobsCall).toBe(1));
    await waitFor(() => expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready'));

    const modelsBefore = modelCalls;
    invSpy.mockClear();
    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_prof_h', kind: 'profile', progress: 0.5 });
    act(() => {
      useUIStore
        .getState()
        .setSelectedProject('p_prof_only', { ...useUIStore.getState().projectMetadata!, id: 'p_prof_only' });
    });
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.profile.all }));
    expect(modelCalls).toBe(modelsBefore);

    await act(async () => {
      ctrl.enqueue(enc.encode('event: engine.restarted\ndata: {}\n\n'));
      await Promise.resolve();
    });
    await waitFor(() => expect(releaseRestartJobs).toBeDefined());
    act(() => {
      useUIStore.getState().setSelectedProject('p_after_switch');
    });
    releaseRestartJobs();
    await Promise.resolve();
    expect(useJobStore.getState().jobs['j_stale_restart']).toBeUndefined();
    ctrl.close();
    unmount();
  });
});

describe('useJobEventSync reconnect timer cleanup on early unmount', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('clears reconnect timer on early unmount before 2000ms elapses', async () => {
    let sseCalls = 0;
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse([])),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () => {
        sseCalls += 1;
        return new HttpResponse(null, { status: 401 });
      }),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = makeWrapper(qc);
    vi.useFakeTimers();
    const { unmount: unmountEarly } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(sseCalls).toBe(1);
    const clearSpy = vi.spyOn(globalThis, 'clearTimeout');
    unmountEarly();
    expect(clearSpy).toHaveBeenCalled();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000);
    });
    expect(sseCalls).toBe(1);
  });
});

describe('useJobEventSync mixed ISO/non-ISO sort, resync/restarted invalidations & hydrateCtrls', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('sorts mixed ISO vs non-ISO timestamps deterministically and syncs models on uppercase TRAIN_EM', async () => {
    useUIStore.getState().setSelectedProject('p_mix', {
      id: 'p_mix', name: 'Mix', path: 'C:/m', linkMode: 'dedupe_only', activeModelVersion: 1,
      isModelApplied: true, hasSources: true, isProfiled: true, isNormalized: true,
      hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0,
    });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_mix_tr', kind: 'TRAIN_EM', progress: 0.2 });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_mix_cl', kind: 'cluster', progress: 0.2 });

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 6, applied: true }] }),
      ),
      getListJobsApiV1JobsGetMockHandler(() =>
        buildPagedJobsResponse([
          buildJobResponse({ id: 'j_mix_tr', kind: 'TRAIN_EM', status: 'completed', progress: 1, created_at: 'ts_non_iso', finished_at: null }),
          buildJobResponse({ id: 'j_mix_cl', kind: 'cluster', status: 'completed', progress: 1, created_at: '2026-01-01T00:00:00Z', finished_at: null }),
        ]),
      ),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(': ok\n\n', { status: 200, headers: { 'Content-Type': 'text/event-stream' } }),
      ),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper: makeWrapper(qc) });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(6));
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('stale');
    unmount();
  });

  it('invalidates exact keys on empty resync/restarted and tracks hydrateCtrls add/delete/abort', async () => {
    let ctrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    let jobsCall = 0;
    let completedResyncSignal!: AbortSignal;
    let abortObservedOnInflight = false;
    let releaseInflight!: () => void;

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      http.get('http://127.0.0.1:8001/api/v1/jobs', async ({ request }) => {
        jobsCall += 1;
        if (jobsCall === 2) completedResyncSignal = request.signal;
        if (jobsCall === 4) {
          request.signal.addEventListener('abort', () => { abortObservedOnInflight = true; });
          await new Promise<void>((r) => { releaseInflight = r; });
        }
        return HttpResponse.json(buildPagedJobsResponse([]));
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({
            start(c) { ctrl = c; c.enqueue(enc.encode(': ok\n\n')); },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper: makeWrapper(qc) });
    await waitFor(() => expect(jobsCall).toBe(1));

    invSpy.mockClear();
    await act(async () => {
      ctrl.enqueue(enc.encode('event: engine.resync\ndata: {}\n\n'));
      await Promise.resolve();
    });
    await waitFor(() => expect(jobsCall).toBe(2));
    expect(invSpy).toHaveBeenCalledTimes(2);
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.status() });

    invSpy.mockClear();
    await act(async () => {
      ctrl.enqueue(enc.encode('event: engine.restarted\ndata: {}\n\n'));
      await Promise.resolve();
    });
    await waitFor(() => expect(jobsCall).toBe(3));
    expect(invSpy).toHaveBeenCalledTimes(2);
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.status() });

    await act(async () => {
      ctrl.enqueue(enc.encode('event: engine.resync\ndata: {}\n\n'));
      await Promise.resolve();
    });
    await waitFor(() => expect(releaseInflight).toBeDefined());
    unmount();
    expect(completedResyncSignal.aborted).toBe(false);
    expect(abortObservedOnInflight).toBe(true);
    releaseInflight();
  });
});
