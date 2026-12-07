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
import { showToast } from '@/lib/toast';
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

describe('useJobEventSync telemetry preservation & stage unlocking', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('preserves step/eta/message on omitted SSE fields and preserves active progress on job.step', async () => {
    vi.useFakeTimers();
    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const pushSSE = (event: string, data: Record<string, unknown>): void => {
      streamCtrl.enqueue(enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
    };

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
      http.get(
        'http://127.0.0.1:8001/api/v1/jobs/events',
        () =>
          new HttpResponse(
            new ReadableStream<Uint8Array>({
              start(controller) {
                streamCtrl = controller;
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

    await act(async () => {
      await vi.advanceTimersByTimeAsync(50);
    });
    await act(async () => {
      pushSSE('job.started', {
        job_id: 'j_sync',
        kind: 'predict',
        progress: 0.1,
        step: 'block_slice',
        message: 'Blocking pairs',
        eta_s: 30,
      });
      await vi.advanceTimersByTimeAsync(260);
    });
    expect(useJobProgressStore.getState()).toMatchObject({
      activeJobId: 'j_sync',
      progress: 0.1,
      percentage: 10,
      step: 'block_slice',
      message: 'Blocking pairs',
      eta_s: 30,
      status: 'running',
    });

    await act(async () => {
      pushSSE('job.progress', { job_id: 'j_sync', progress: 0.55, eta_s: 12, step: null, message: '' });
      await vi.advanceTimersByTimeAsync(260);
    });
    expect(useJobProgressStore.getState()).toMatchObject({
      activeJobId: 'j_sync',
      progress: 0.55,
      percentage: 55,
      step: 'block_slice',
      message: 'Blocking pairs',
      eta_s: 12,
      status: 'running',
    });

    await act(async () => {
      pushSSE('job.step', { job_id: 'j_sync', step: 'score_chunk', progress: null, eta_s: null, message: '' });
      await vi.advanceTimersByTimeAsync(260);
    });
    expect(useJobProgressStore.getState()).toMatchObject({
      activeJobId: 'j_sync',
      progress: 0.55,
      percentage: 55,
      step: 'score_chunk',
      message: 'Blocking pairs',
      eta_s: 12,
      status: 'running',
    });

    await act(async () => {
      pushSSE('job.failed', { job_id: 'j_sync', step: null, error: 'Disk full' });
      await vi.advanceTimersByTimeAsync(10);
    });
    expect(useJobProgressStore.getState()).toMatchObject({
      activeJobId: null,
      status: 'failed',
      step: 'score_chunk',
      message: 'Disk full',
      progress: 0,
    });

    streamCtrl.close();
    unmount();
  });
});

describe('useJobEventSync hasClusters stage gating', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('requires hasClusters (and cluster/predict_full SSE jobs) to mark matching done', async () => {
    const ui = useUIStore.getState();
    ui.setSelectedProject('proj_gate', {
      id: 'proj_gate',
      name: 'Gate',
      path: 'C:/gate',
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
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');

    ui.updateProjectMetadata({ hasPredictions: true });
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('ready');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');

    ui.updateProjectMetadata({ hasPredictions: false, hasClusters: false });
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse('event: job.done\ndata: {"job_id":"j_sf","kind":"score_full"}\n\n', {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' },
        }),
      ),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });

    await waitFor(() => expect(useUIStore.getState().projectMetadata?.hasPredictions).toBe(true));
    expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(false);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');
    unmount();

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse('event: job.done\ndata: {"job_id":"j_pf","kind":"predict_full"}\n\n', {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' },
        }),
      ),
    );
    const { unmount: unmount2 } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(true));
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready');
    unmount2();
  });
});

describe('useJobEventSync hydration invalidations & boot_recover', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('invalidates job, project, and kind queries on hydration and routes profile/block/norm/export events', async () => {
    const jobToastSpy = vi.spyOn(showToast, 'job').mockReturnValue('jt');
    const warnToastSpy = vi.spyOn(showToast, 'warning').mockReturnValue('wt');
    useUIStore.getState().setSelectedProject('proj_hyd_qc', {
      id: 'proj_hyd_qc',
      name: 'HydQC',
      path: 'C:/hydqc',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: false,
      isProfiled: false,
      isNormalized: false,
      hasModel: true,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_hyd_cluster', kind: 'cluster', progress: 0.4 });
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'j_hyd_fail', kind: 'train', progress: 0 });

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() =>
        buildPagedJobsResponse([
          buildJobResponse({ id: 'j_hyd_cluster', kind: 'cluster', status: 'completed', progress: 1 }),
          buildJobResponse({ id: 'j_hyd_fail', kind: 'train', status: 'failed', progress: 0, error: 'OOM' }),
          buildJobResponse({ id: 'j_hyd_hist', kind: 'profile', status: 'completed', progress: 1 }),
        ]),
      ),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          'event: job.done\ndata: {"job_id":"j_prof","kind":"profile"}\n\n' +
            'event: job.done\ndata: {"job_id":"j_blk","kind":"blocking"}\n\n' +
            'event: job.done\ndata: {"job_id":"j_norm","kind":"normalize"}\n\n' +
            'event: job.done\ndata: {"job_id":"j_ing","kind":"ingest"}\n\n' +
            'event: job.done\ndata: {"job_id":"j_rev","kind":"review_auto"}\n\n' +
            'event: job.done\ndata: {"job_id":"j_exp","kind":"export"}\n\n' +
            'event: job.done\ndata: {"job_id":"j_misc","kind":"custom_op"}\n\n' +
            'event: job.cancelled\ndata: {"job_id":"j_can","kind":"predict"}\n\n' +
            'event: governor.low_memory\ndata: {}\n\n',
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });

    await waitFor(() => expect(warnToastSpy).toHaveBeenCalledWith('Memory Governor Alert', expect.any(String)));
    expect(useUIStore.getState().projectMetadata).toMatchObject({
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
    });
    for (const key of [
      queryKeys.jobs.all,
      queryKeys.jobs.detail('j_hyd_cluster'),
      queryKeys.jobs.detail('j_hyd_fail'),
      queryKeys.profile.all,
      queryKeys.blocking.all,
      queryKeys.normalize.all,
      queryKeys.tables.all,
      queryKeys.sources.all,
      queryKeys.review.all,
      queryKeys.outputs.all,
    ]) {
      expect(invSpy).toHaveBeenCalledWith({ queryKey: key });
    }
    expect(invSpy).not.toHaveBeenCalledWith({ queryKey: queryKeys.jobs.detail('j_hyd_hist') });
    expect(jobToastSpy).toHaveBeenCalledWith('j_can', 'cancelled', 'Predict cancelled by user', expect.any(Function));
    unmount();
  });

  it('hydrates interrupted boot_recover jobs from GET /api/v1/jobs when selectedProject opens', async () => {
    let jobsRequests = 0;
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => {
        jobsRequests += 1;
        const proj = useUIStore.getState().selectedProject;
        return proj === 'proj_reopened'
          ? buildPagedJobsResponse([
              buildJobResponse({ id: 'j_boot_int', kind: 'predict_full', status: 'interrupted', progress: 0.4 }),
            ])
          : buildPagedJobsResponse([]);
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse('', { status: 200, headers: { 'Content-Type': 'text/event-stream' } }),
      ),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });

    await waitFor(() => expect(jobsRequests).toBe(1));
    expect(useJobStore.getState().jobs['j_boot_int']).toBeUndefined();

    act(() => {
      useUIStore.getState().setSelectedProject('proj_reopened');
    });

    await waitFor(() => {
      expect(jobsRequests).toBeGreaterThanOrEqual(2);
      expect(useJobStore.getState().jobs['j_boot_int']?.status).toBe('interrupted');
    });
    expect(useJobStore.getState().recentJobIds).toContain('j_boot_int');
    unmount();
  });
});

describe('useJobEventSync progress activeId gating, score_pool & incremental_match', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('guards active progress, routes job.step/import/score_pool/incremental_match, and opens drawer on toast', async () => {
    const toastCalls: Array<{ id: string; status: string; msg: string; onClick?: (() => void) | undefined }> = [];
    vi.spyOn(showToast, 'job').mockImplementation((id, status, msg, onClick) => {
      toastCalls.push({ id, status, msg, onClick });
      return id;
    });

    useUIStore.getState().setSelectedProject('p_kinds', {
      id: 'p_kinds',
      name: 'Kinds',
      path: 'C:/k',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: false,
      hasSources: false,
      isProfiled: false,
      isNormalized: false,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });

    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const push = (event: string, data: Record<string, unknown>): void => {
      streamCtrl.enqueue(enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
    };

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 2, applied: true }] }),
      ),
      http.get(
        'http://127.0.0.1:8001/api/v1/jobs/events',
        () =>
          new HttpResponse(
            new ReadableStream<Uint8Array>({
              start(c) {
                streamCtrl = c;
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

    const { unmount } = renderHook(() => useJobEventSync(), { wrapper });
    await waitFor(() => expect(streamCtrl).toBeDefined());

    invSpy.mockClear();
    await act(async () => {
      push('job.progress', { job_id: 'j_prog_only', progress: 0.4 });
      await Promise.resolve();
    });
    await waitFor(() => expect(useJobProgressStore.getState().activeJobId).toBe('j_prog_only'));
    expect(useJobStore.getState().jobs['j_prog_only']).toBeUndefined();
    expect(invSpy).not.toHaveBeenCalled();

    await act(async () => {
      push('job.done', { job_id: 'j_import', kind: 'import' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.hasSources).toBe(true));
    expect(useJobProgressStore.getState().activeJobId).toBe('j_prog_only');
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.tables.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.sources.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.charts.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });
    const importToast = toastCalls.find((t) => t.id === 'j_import');
    expect(importToast?.msg).toBe('Source ingestion completed.');
    importToast?.onClick?.();
    expect(useJobStore.getState().isDrawerOpen).toBe(true);

    invSpy.mockClear();
    useJobProgressStore.getState().resetProgress();
    await act(async () => {
      push('job.step', { job_id: 'j_step_only', step: 's1' });
      await Promise.resolve();
    });
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.detail('j_step_only') }));
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.all });
    expect(invSpy).not.toHaveBeenCalledWith({ queryKey: queryKeys.projects.status() });
    expect(invSpy).not.toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });
    expect(useJobProgressStore.getState().progress).toBe(0);

    invSpy.mockClear();
    await act(async () => {
      push('job.done', { job_id: 'j_step_only', kind: 'score_pool' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useJobProgressStore.getState().status).toBe('done'));
    expect(useJobProgressStore.getState().progress).toBe(1);
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.review.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.charts.all });
    expect(invSpy).not.toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all });
    expect(toastCalls.find((t) => t.id === 'j_step_only')).toBeUndefined();

    invSpy.mockClear();
    await act(async () => {
      push('job.done', { job_id: 'j_inc', kind: 'incremental_match' });
      await Promise.resolve();
    });
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all }));
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.tables.all });
    expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(false);

    streamCtrl.close();
    unmount();
  });
});

describe('useJobEventSync cross-tab completion toasts', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('emits cross-tab completion toasts for train/predict/cluster/export when viewing another stage and deduplicates per job_id', async () => {
    const toastCalls: Array<{ id: string; status: string; msg: string }> = [];
    vi.spyOn(showToast, 'job').mockImplementation((id, status, msg) => {
      toastCalls.push({ id, status, msg });
      return id;
    });
    useUIStore.getState().setSelectedProject('p_xtab', {
      id: 'p_xtab',
      name: 'CrossTab',
      path: 'C:/xtab',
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
    useUIStore.getState().setActiveStage('review');

    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const push = (event: string, data: Record<string, unknown>): void => {
      streamCtrl.enqueue(enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
    };
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 1, applied: true }] }),
      ),
      http.get(
        'http://127.0.0.1:8001/api/v1/jobs/events',
        () =>
          new HttpResponse(
            new ReadableStream<Uint8Array>({
              start(c) {
                streamCtrl = c;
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
    await waitFor(() => expect(streamCtrl).toBeDefined());

    await act(async () => {
      push('job.done', { job_id: 'j_train_x', kind: 'train' });
      push('job.done', { job_id: 'j_train_x', kind: 'train' }); // duplicate replay
      push('job.done', { job_id: 'j_export_x', kind: 'export' });
      push('job.done', { job_id: 'j_retrain_same', kind: 'retrain_round' }); // same stage (review) -> suppressed
      await Promise.resolve();
    });
    await waitFor(() => expect(toastCalls.filter((t) => t.id === 'j_export_x')).toHaveLength(1));
    expect(toastCalls.filter((t) => t.id === 'j_train_x')).toHaveLength(1);
    expect(toastCalls.find((t) => t.id === 'j_retrain_same')).toBeUndefined();

    streamCtrl.close();
    unmount();
  });
});
