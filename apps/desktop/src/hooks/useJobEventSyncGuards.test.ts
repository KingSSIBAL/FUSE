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

describe('useJobEventSync SSE project-switch guard (T8-03)', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('ignores in-flight SSE connected snapshot when selectedProject switches mid-request (T8-03)', async () => {
    useUIStore.getState().setSelectedProject('proj_A', {
      id: 'proj_A',
      name: 'Proj A',
      path: 'C:/a',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });

    let releaseSnapshotA!: () => void;
    let jobsCalls = 0;
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      http.get('http://127.0.0.1:8001/api/v1/jobs', async () => {
        jobsCalls += 1;
        if (jobsCalls === 1) {
          await new Promise<void>((r) => {
            releaseSnapshotA = r;
          });
          return HttpResponse.json(
            buildPagedJobsResponse([
              buildJobResponse({ id: 'job_leaked_from_A', kind: 'profile', status: 'running', progress: 0.5 }),
            ]),
          );
        }
        return HttpResponse.json(buildPagedJobsResponse([]));
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(': connected\n\n', { status: 200, headers: { 'Content-Type': 'text/event-stream' } }),
      ),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(releaseSnapshotA).toBeTypeOf('function'));

    act(() => {
      useJobStore.getState().clearJobs();
      useUIStore.getState().setSelectedProject('proj_B', {
        id: 'proj_B',
        name: 'Proj B',
        path: 'C:/b',
        linkMode: 'dedupe_only',
        activeModelVersion: 1,
        isModelApplied: true,
        hasSources: true,
        isProfiled: true,
        isNormalized: true,
        hasModel: true,
        hasPredictions: false,
        hasClusters: false,
        labelCount: 0,
      });
    });

    releaseSnapshotA();
    await act(async () => {
      await Promise.resolve();
    });
    expect(useJobStore.getState().jobs['job_leaked_from_A']).toBeUndefined();
    unmount();
  });
});

describe('useJobEventSync retrain guidance & resumed job unlock (PA2-A8-02 & T8-01)', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('keeps retrained models unapplied until Apply Model and unlocks stages when resumed job finishes', async () => {
    useUIStore.getState().setSelectedProject('proj_rt_unapplied', {
      id: 'proj_rt_unapplied',
      name: 'Retrain Check',
      path: 'C:/rtu',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 4,
    });
    useUIStore.getState().setStageStatus('outputs', 'ready');
    useJobStore.getState().handleJobEvent({
      event_type: 'job.interrupted',
      job_id: 'j_resumed_cluster',
      kind: 'cluster',
      timestamp: '2026-11-01T00:00:01Z',
    });
    useUIStore.getState().updateProjectMetadata({ hasClusters: false });

    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() =>
        buildPagedJobsResponse([
          buildJobResponse({
            id: 'j_resumed_cluster',
            kind: 'cluster',
            status: 'completed',
            progress: 1,
            finished_at: '2026-11-01T00:00:10Z',
          }),
        ]),
      ),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () =>
        HttpResponse.json({
          rows: [
            { version: 2, kind: 'labels', parent_version: 'v1', applied: false, threshold_weight: 2.8 },
            { version: 1, kind: 'em', applied: true, threshold_weight: 2.0 },
          ],
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({
            start(c) {
              streamCtrl = c;
              c.enqueue(enc.encode(': ok\n\n'));
            },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(true));
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready');

    await act(async () => {
      streamCtrl.enqueue(enc.encode('event: job.done\ndata: {"job_id":"j_retrain_2","kind":"retrain_round"}\n\n'));
      await Promise.resolve();
    });

    await waitFor(() => {
      expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(false);
    });
    expect(useUIStore.getState().stageStatuses.outputs.reason).toContain('apply updated weights');
    expect(useUIStore.getState().getNextStepGuidance()).toMatchObject({
      actionLabel: 'Apply Model',
      targetStage: 'review',
      targetSubStep: 'rounds',
    });

    streamCtrl.close();
    unmount();
  });
});

describe('useJobEventSync project-id scoping (F-061) & engine.resync gap handling (F-064)', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('drops cross-project or closed SSE events, accepts matching project_id, and hydrates on engine.resync', async () => {
    useUIStore.getState().setSelectedProject('C:/work/proj_b', {
      id: 'C:/work/proj_b',
      name: 'ProjB',
      path: 'C:/work/proj_b',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: false,
      isNormalized: false,
      hasModel: true,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });

    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    let jobsFetchCount = 0;
    const enc = new TextEncoder();
    const push = (event: string, data: Record<string, unknown>): void => {
      streamCtrl.enqueue(enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
    };

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => {
        jobsFetchCount += 1;
        return buildPagedJobsResponse(
          jobsFetchCount >= 2
            ? [buildJobResponse({ id: 'j_resynced', kind: 'normalize', status: 'done', progress: 1 })]
            : [],
        );
      }),
      http.get(
        'http://127.0.0.1:8001/api/v1/jobs/events',
        () =>
          new HttpResponse(
            new ReadableStream<Uint8Array>({
              start(c) {
                streamCtrl = c;
                c.enqueue(enc.encode(': open\n\n'));
              },
            }),
            { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
          ),
      ),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });

    await waitFor(() => expect(jobsFetchCount).toBe(1));
    invSpy.mockClear();

    await act(async () => {
      push('job.done', { job_id: 'j_from_a', kind: 'profile', project_id: 'C:\\work\\proj_a' });
      await Promise.resolve();
    });
    expect(useJobStore.getState().jobs['j_from_a']).toBeUndefined();
    expect(useUIStore.getState().projectMetadata?.isProfiled).toBe(false);
    expect(invSpy).not.toHaveBeenCalled();

    await act(async () => {
      push('job.done', { job_id: 'j_from_b', kind: 'profile', project_id: 'c:\\work\\proj_b\\' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.isProfiled).toBe(true));
    expect(useJobStore.getState().jobs['j_from_b']?.status).toBe('completed');

    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_resynced', kind: 'normalize', progress: 0.3 });
    await act(async () => {
      push('engine.resync', { reason: 'replay_gap', project_id: 'C:/work/proj_b' });
      await Promise.resolve();
    });
    await waitFor(() => expect(jobsFetchCount).toBeGreaterThanOrEqual(2));
    await waitFor(() => expect(useJobStore.getState().jobs['j_resynced']?.status).toBe('done'));
    expect(useUIStore.getState().projectMetadata?.isNormalized).toBe(true);

    act(() => {
      useUIStore.getState().setSelectedProject(null);
    });
    await act(async () => {
      push('job.done', { job_id: 'j_after_close', kind: 'cluster', project_id: 'C:/work/proj_b' });
      await Promise.resolve();
    });
    expect(useJobStore.getState().jobs['j_after_close']).toBeUndefined();

    streamCtrl.close();
    unmount();
  });
});

describe('useJobEventSync A->B->A epoch guard (F-066)', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('drops stale hydrateNow snapshot on rapid A->B->A project switch via projectStateEpoch (F-066)', async () => {
    useUIStore.getState().setSelectedProject('proj_aba_a');
    let resolveSnapA!: (res: Response) => void;
    let snapCalls = 0;
    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      http.get('http://127.0.0.1:8001/api/v1/jobs', () => {
        snapCalls += 1;
        if (snapCalls === 1) {
          return new Promise<Response>((r) => {
            resolveSnapA = r;
          });
        }
        return HttpResponse.json(buildPagedJobsResponse([]));
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({
            start(c) {
              streamCtrl = c;
              c.enqueue(enc.encode(': ok\n\n'));
            },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );

    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_aba_stale', kind: 'profile', progress: 0.2 });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(resolveSnapA).toBeTypeOf('function'));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_aba_b');
      useUIStore.getState().setSelectedProject('proj_aba_a');
    });
    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'j_aba_fresh', kind: 'normalize', progress: 0.1 });

    await act(async () => {
      resolveSnapA(
        HttpResponse.json(
          buildPagedJobsResponse([buildJobResponse({ id: 'j_aba_stale', kind: 'profile', status: 'completed', progress: 1 })]),
        ),
      );
      await Promise.resolve();
    });
    expect(useJobStore.getState().jobs['j_aba_fresh']).toBeDefined();
    expect(useJobStore.getState().jobs['j_aba_stale']?.status).not.toBe('completed');

    streamCtrl.close();
    unmount();
  });
});

describe('useJobEventSync project_id whitespace/slash/case & stale hydrate guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('trims project_id, strips repeated trailing slashes, accepts blank project_id, and uses lowerCase', async () => {
    useUIStore.getState().setSelectedProject('proj_ss');
    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const push = (event: string, data: Record<string, unknown>): void => {
      streamCtrl.enqueue(enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
    };
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse([])),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({
            start(c) { streamCtrl = c; c.enqueue(enc.encode(': ok\n\n')); },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(streamCtrl).toBeDefined());

    await act(async () => {
      push('job.started', { job_id: 'j_sharp_s', kind: 'profile', project_id: 'proj_ß', progress: 0.1 });
      push('job.started', { job_id: 'j_blank_pid', kind: 'profile', project_id: '   ', progress: 0.1 });
      push('job.started', { job_id: 'j_trim_slash', kind: 'profile', project_id: '  PROJ_SS\\\\  ', progress: 0.1 });
      await Promise.resolve();
    });
    await waitFor(() => expect(useJobStore.getState().jobs['j_trim_slash']?.status).toBe('running'));
    expect(useJobStore.getState().jobs['j_blank_pid']?.status).toBe('running');
    expect(useJobStore.getState().jobs['j_sharp_s']).toBeUndefined();

    streamCtrl.close();
    unmount();
  });
});
