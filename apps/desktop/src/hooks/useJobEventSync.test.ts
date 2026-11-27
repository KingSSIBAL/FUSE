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
import { useGlobalHotkeys } from './useGlobalHotkeys';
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

  it('preserves step/eta/message on omitted SSE fields and preserves active progress when job.step omits progress', async () => {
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
      pushSSE('job.started', { job_id: 'j_sync', kind: 'predict', progress: 0.1, step: 'block_slice', message: 'Blocking pairs', eta_s: 30 });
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

describe('useJobEventSync query invalidations, toasts & useGlobalHotkeys branches', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('invalidates job, project, and kind queries on hydration and routes profile/block/norm/export/cancelled/low_memory events', async () => {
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

  it('hydrates interrupted boot_recover jobs from GET /api/v1/jobs immediately when selectedProject opens or switches', async () => {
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

describe('useGlobalHotkeys full keyboard contract', () => {
  beforeEach(resetAll);
  afterEach(resetAll);

  it('handles Escape priority, Ctrl/Meta+S, editable target suppression, F1/?/Ctrl+K/Ctrl+J/B, and modifier guards', () => {
    useUIStore.getState().setSelectedProject('proj_hk', {
      id: 'proj_hk',
      name: 'HK',
      path: 'C:/hk',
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
    const { unmount } = renderHook(() => useGlobalHotkeys());

    const prevented = new KeyboardEvent('keydown', { key: 'k', ctrlKey: true, cancelable: true });
    prevented.preventDefault();
    window.dispatchEvent(prevented);
    expect(useUIStore.getState().activeModal).toBeNull();

    let saveFired = 0;
    const onSave = (): void => {
      saveFired += 1;
    };
    window.addEventListener('fuse:save-active', onSave);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'S', metaKey: true, cancelable: true }));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 's', ctrlKey: true, altKey: true, cancelable: true }));
    expect(saveFired).toBe(1);
    window.removeEventListener('fuse:save-active', onSave);

    for (const tag of ['input', 'textarea', 'select']) {
      const el = document.createElement(tag);
      document.body.appendChild(el);
      el.dispatchEvent(new KeyboardEvent('keydown', { key: '?', bubbles: true, cancelable: true }));
      expect(useUIStore.getState().activeModal).toBeNull();
      el.remove();
    }

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'F1', cancelable: true }));
    expect(useUIStore.getState().activeModal).toBe('shortcuts');
    expect(useUIStore.getState().modalPayload).toEqual({ isContextHelp: true });

    useJobStore.getState().setDrawerOpen(true);
    useUIStore.getState().setFocusMode(true);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
    expect(useUIStore.getState().activeModal).toBeNull();
    expect(useJobStore.getState().isDrawerOpen).toBe(true);

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
    expect(useJobStore.getState().isDrawerOpen).toBe(false);
    expect(useUIStore.getState().isFocusMode).toBe(true);

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
    expect(useUIStore.getState().isFocusMode).toBe(false);

    window.dispatchEvent(new KeyboardEvent('keydown', { key: '?', ctrlKey: true, cancelable: true }));
    expect(useUIStore.getState().activeModal).toBeNull();
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '?', cancelable: true }));
    expect(useUIStore.getState().activeModal).toBe('shortcuts');
    useUIStore.getState().closeModal();

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true, cancelable: true }));
    expect(useUIStore.getState().activeModal).toBe('command_palette');
    useUIStore.getState().closeModal();

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'j', ctrlKey: true, cancelable: true }));
    expect(useJobStore.getState().isDrawerOpen).toBe(true);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'b', ctrlKey: true, cancelable: true }));
    expect(useJobStore.getState().isDrawerOpen).toBe(false);

    window.dispatchEvent(new KeyboardEvent('keydown', { key: '2', code: 'Digit2', ctrlKey: true, altKey: true, cancelable: true }));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '2', code: 'Digit2', ctrlKey: true, shiftKey: true, cancelable: true }));
    expect(useUIStore.getState().activeStage).toBe('ingest');

    for (const [digit, code, expected] of [
      ['1', 'Digit1', 'ingest'],
      ['2', 'Numpad2', 'matching'],
      ['3', 'Digit3', 'review'],
      ['4', 'Digit4', 'outputs'],
      ['0', 'Digit0', 'projects'],
      ['5', 'Digit5', 'outputs'],
    ] as const) {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: digit, code, altKey: true, cancelable: true }));
      expect(useUIStore.getState().activeStage).toBe(expected);
    }

    useUIStore.getState().openModal('shortcuts');
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '1', code: 'Digit1', ctrlKey: true, cancelable: true }));
    expect(useUIStore.getState().activeStage).toBe('outputs');
    unmount();
  });
});
