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
import { useJobEventSync, syncActiveModelMetadata } from './useJobEventSync';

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

describe('useJobEventSync syncActiveModelMetadata, invalidateByKind & SSE lifecycle', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('covers syncActiveModelMetadata array/rows parsing, ^v version fallback, cancellation, and project-switch guard', async () => {
    useUIStore.getState().setSelectedProject('p_sync', {
      id: 'p_sync', name: 'Sync', path: 'C:/s', linkMode: 'dedupe_only',
      activeModelVersion: null, isModelApplied: false, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: false, hasPredictions: false, hasClusters: false, labelCount: 0,
      decisionThreshold: 1.5,
    });

    // Array response: picks applied model over earlier unapplied item
    await syncActiveModelMetadata({ requestRaw: async () => ({ data: await (async () => [
        { version: 1, applied: false, threshold_weight: 0.5 },
        { version: 'v7', applied: true, threshold_weight: 3.25 },
      ])(), status: 200, headers: new Headers() }) } as never);
    expect(useUIStore.getState().projectMetadata).toMatchObject({
      activeModelVersion: 7,
      hasModel: true,
      isModelApplied: true,
      decisionThreshold: 3.25,
    });

    // Fallback to list[0] when none applied, mid-string '1v2' keeps ^v anchor (parses as 1, not 12), omitted applied -> true
    await syncActiveModelMetadata({ requestRaw: async () => ({ data: await (async () => ({ rows: [{ version: '1v2', threshold_weight: Number.NaN }] }))(), status: 200, headers: new Headers() }) } as never);
    expect(useUIStore.getState().projectMetadata).toMatchObject({
      activeModelVersion: 1,
      isModelApplied: true,
      decisionThreshold: 3.25,
    });

    // Omitted version on second applied item -> idx + 1 = 2; non-numeric version on second applied item -> idx + 1 = 2
    await syncActiveModelMetadata({ requestRaw: async () => ({ data: await (async () => ({ rows: [{ version: 1, applied: false }, { applied: true }] }))(), status: 200, headers: new Headers() }) } as never);
    expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(2);
    await syncActiveModelMetadata({ requestRaw: async () => ({ data: await (async () => ({ rows: [{ version: 1, applied: false }, { version: 'abc', applied: true }] }))(), status: 200, headers: new Headers() }) } as never);
    expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(2);

    // Cancelled guard ignores response
    await syncActiveModelMetadata(
      { requestRaw: async () => ({ data: await (async () => [{ version: 99, applied: true, threshold_weight: 9.9 }])(), status: 200, headers: new Headers() }) } as never,
      () => true,
    );
    expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(2);

    // Project switch during in-flight fetch ignores response
    let resolveFetch!: (v: unknown) => void;
    const inflight = syncActiveModelMetadata({
      requestRaw: async () => ({ data: await new Promise((r) => { resolveFetch = r; }), status: 200, headers: new Headers() }),
    } as never);
    useUIStore.getState().setSelectedProject('p_other');
    resolveFetch([{ version: 88, applied: true }]);
    await inflight;
    expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBeNull();
  });
});

describe('useJobEventSync invalidateByKind, progress gating & toasts', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('covers progress activeId gating, kind fallback, job.step/import/score_pool/incremental_match invalidations, and drawer toast callback', async () => {
    const toastCalls: Array<{ id: string; status: string; msg: string; onClick?: (() => void) | undefined }> = [];
    vi.spyOn(showToast, 'job').mockImplementation((id, status, msg, onClick) => {
      toastCalls.push({ id, status, msg, onClick });
      return id;
    });

    useUIStore.getState().setSelectedProject('p_kinds', {
      id: 'p_kinds', name: 'Kinds', path: 'C:/k', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: false, hasSources: false, isProfiled: false,
      isNormalized: false, hasModel: false, hasPredictions: false, hasClusters: false, labelCount: 0,
    });

    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const push = (event: string, data: Record<string, unknown>): void => {
      streamCtrl.enqueue(enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
    };

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 2, applied: true }] })),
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

    // Also test default endpointProp (from EngineContext)
    const { unmount } = renderHook(() => useJobEventSync(), { wrapper });
    await waitFor(() => expect(streamCtrl).toBeDefined());

    // job.progress must NOT mutate useJobStore or invalidate queries
    invSpy.mockClear();
    await act(async () => {
      push('job.progress', { job_id: 'j_prog_only', progress: 0.4 });
      await Promise.resolve();
    });
    await waitFor(() => expect(useJobProgressStore.getState().activeJobId).toBe('j_prog_only'));
    expect(useJobStore.getState().jobs['j_prog_only']).toBeUndefined();
    expect(invSpy).not.toHaveBeenCalled();

    // job.done for DIFFERENT job does NOT overwrite active progressStore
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

    // job.step invalidates jobs.all and jobs.detail ONLY (not projects.status or projects.config)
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

    // job.done for active job updates progressStore to 1 / done; explicit score_pool invalidates predict/review/dashboard/charts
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

    // incremental_match & match_incremental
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

describe('useJobEventSync train/score/match transitions & terminal toast messages', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('covers train, score_full, match_all stage updates and cancelled/interrupted/failed progress & toast messages', async () => {
    const toastCalls: Array<{ id: string; status: string; msg: string }> = [];
    vi.spyOn(showToast, 'job').mockImplementation((id, status, msg) => {
      toastCalls.push({ id, status, msg });
      return id;
    });
    useUIStore.getState().setSelectedProject('p_stages', {
      id: 'p_stages', name: 'Stages', path: 'C:/st', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: false, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: false, hasPredictions: true, hasClusters: true, labelCount: 0,
    });
    useUIStore.getState().setStageStatus('review', 'ready');
    useUIStore.getState().setStageStatus('outputs', 'ready');

    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const push = (event: string, data: Record<string, unknown>): void => {
      streamCtrl.enqueue(enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
    };
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 2, applied: true }] })),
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
    await waitFor(() => expect(streamCtrl).toBeDefined());

    invSpy.mockClear();
    await act(async () => {
      push('job.done', { job_id: 'j_tr', kind: 'train_em' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useUIStore.getState().stageStatuses.review.origin).toBe('train'));
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.training.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all });

    await act(async () => {
      push('job.done', { job_id: 'j_sc', kind: 'score_full' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useUIStore.getState().stageStatuses.review.status).toBe('ready'));

    useUIStore.getState().setStageStatus('matching', 'ready');
    useUIStore.getState().setStageStatus('outputs', 'stale');
    await act(async () => {
      push('job.done', { job_id: 'j_mt', kind: 'match_all' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready'));
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');

    invSpy.mockClear();
    useJobProgressStore.getState().resetProgress();
    await act(async () => {
      push('job.cancelled', { job_id: 'j_c2', kind: 'export', message: 'Aborted' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useJobProgressStore.getState().status).toBe('cancelled'));
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.status() });
    expect(invSpy).not.toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });
    expect(toastCalls.find((t) => t.id === 'j_c2')?.msg).toBe('Aborted');

    useJobProgressStore.getState().resetProgress();
    await act(async () => {
      push('job.interrupted', { job_id: 'j_i2', kind: 'profile' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useJobProgressStore.getState().status).toBe('interrupted'));
    expect(toastCalls.find((t) => t.id === 'j_i2')?.msg).toBe('Column profiling interrupted');

    useJobProgressStore.getState().resetProgress();
    await act(async () => {
      push('job.failed', { job_id: 'j_f2', kind: 'normalize' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useJobProgressStore.getState().status).toBe('failed'));
    expect(toastCalls.find((t) => t.id === 'j_f2')?.msg).toBe('Normalization failed with error');

    streamCtrl.close();
    unmount();
  });
});

describe('useJobEventSync chronological hydration, engine.restarted & reconnect scheduling', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('handles chronological hydration ordering, engine.restarted hydration, null endpoint, and SSE error reconnect scheduling', async () => {
    useUIStore.getState().setSelectedProject('p_chrono', {
      id: 'p_chrono', name: 'Chrono', path: 'C:/c', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0,
    });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_train_first', kind: 'train_em', progress: 0.5 });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_cluster_second', kind: 'cluster', progress: 0.5 });

    let sseAttempts = 0;
    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    let jobsFetchCount = 0;

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 4, applied: true }] })),
      getListJobsApiV1JobsGetMockHandler(() => {
        jobsFetchCount += 1;
        if (jobsFetchCount === 1) {
          // Return cluster BEFORE train_em in array, but train_em finished_at is EARLIER
          return buildPagedJobsResponse([
            buildJobResponse({ id: 'j_cluster_second', kind: 'cluster', status: 'done', progress: 1, finished_at: '2026-11-01T00:00:02Z' }),
            buildJobResponse({ id: 'j_train_first', kind: 'train_em', status: 'completed', progress: 1, finished_at: '2026-11-01T00:00:01Z' }),
          ]);
        }
        return buildPagedJobsResponse([
          buildJobResponse({ id: 'j_after_restart', kind: 'profile', status: 'done', progress: 1, created_at: 'b_non_iso' }),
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
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    // Null endpoint does not connect
    const { rerender, unmount } = renderHook(({ ep }: { ep: typeof ENDPOINT | null }) => useJobEventSync(ep), {
      initialProps: { ep: null as typeof ENDPOINT | null },
      wrapper,
    });
    expect(sseAttempts).toBe(0);

    // Online endpoint connects and hydrates chronologically (cluster runs after train_em -> outputs stays 'ready')
    rerender({ ep: ENDPOINT });
    await waitFor(() => expect(jobsFetchCount).toBe(1));
    await waitFor(() => expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready'));
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });

    // engine.restarted resets progressStore, invalidates jobs/status, and triggers hydrateNow
    useJobProgressStore.getState().updateProgress({ jobId: 'j_x', progress: 0.5, status: 'running' });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_after_restart', kind: 'profile', progress: 0.2 });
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

    // SSE 401 -> onStatusChange('error') schedules 2000ms reconnect timer and cleans up on unmount
    vi.useFakeTimers();
    const beforeAttempts = sseAttempts;
    const { unmount: unmountErr } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50);
    });
    expect(sseAttempts).toBe(beforeAttempts + 1);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2050);
    });
    expect(sseAttempts).toBe(beforeAttempts + 2);
    unmountErr();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(sseAttempts).toBe(beforeAttempts + 2);
  });
});

describe('useJobEventSync isolated per-kind invalidations, toast titles & activeId guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('asserts isolated invalidations and toast titles for profile, normalize, ingest, review, export, train, and cluster', async () => {
    const jobToasts: Array<[string, string, string]> = [];
    const warnSpy = vi.spyOn(showToast, 'warning').mockReturnValue('w');
    vi.spyOn(showToast, 'job').mockImplementation((id, st, msg) => {
      jobToasts.push([id, st, msg]);
      return id;
    });
    useUIStore.getState().setSelectedProject('p_iso', {
      id: 'p_iso', name: 'Iso', path: 'C:/iso', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: false, hasSources: true, isProfiled: false,
      isNormalized: false, hasModel: false, hasPredictions: false, hasClusters: false, labelCount: 0,
    });

    let ctrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const push = (ev: string, data: Record<string, unknown>): void => {
      ctrl.enqueue(enc.encode(`event: ${ev}\ndata: ${JSON.stringify(data)}\n\n`));
    };
    let modelFetches = 0;
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => {
        modelFetches += 1;
        return HttpResponse.json({ rows: [{ version: 2, applied: true }] });
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({ start(c) { ctrl = c; c.enqueue(enc.encode(': ok\n\n')); } }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(ctrl).toBeDefined());

    const fireAndExpect = async (id: string, kind: string, expectedKeys: readonly (readonly unknown[])[], absentKey?: readonly unknown[]) => {
      invSpy.mockClear();
      await act(async () => { push('job.done', { job_id: id, kind }); await Promise.resolve(); });
      await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.detail(id) }));
      for (const k of expectedKeys) expect(invSpy).toHaveBeenCalledWith({ queryKey: k });
      if (absentKey) expect(invSpy).not.toHaveBeenCalledWith({ queryKey: absentKey });
    };

    await fireAndExpect('j_p', 'profile', [queryKeys.profile.all, queryKeys.charts.all, queryKeys.projects.status(), queryKeys.projects.config()], queryKeys.training.all);
    expect(modelFetches).toBe(0);
    await fireAndExpect('j_n', 'normalize', [queryKeys.normalize.all, queryKeys.charts.all], queryKeys.profile.all);
    await fireAndExpect('j_in', 'ingest', [queryKeys.tables.all, queryKeys.sources.all, queryKeys.charts.all], queryKeys.profile.all);
    await fireAndExpect('j_rv', 'review_round', [queryKeys.review.all], queryKeys.predict.all);
    await fireAndExpect('j_ex', 'export', [queryKeys.outputs.all, queryKeys.charts.all], queryKeys.predict.all);
    await fireAndExpect('j_tr', 'train', [queryKeys.training.all, queryKeys.predict.all, queryKeys.dashboard.all]);
    expect(useUIStore.getState().projectMetadata).toMatchObject({ hasModel: true, isModelApplied: true });
    expect(modelFetches).toBe(1);

    // score_full when review is 'running' (not 'stale') must keep review 'running' and outputs 'locked'
    useUIStore.getState().updateProjectMetadata({ hasPredictions: false, hasClusters: false });
    useUIStore.getState().setStageStatus('review', 'running');
    await fireAndExpect('j_sc', 'score_full', [queryKeys.predict.all, queryKeys.dashboard.all]);
    expect(useUIStore.getState().stageStatuses.review.status).toBe('running');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');

    // cluster when hasPredictions was false sets both hasPredictions and hasClusters and unlocks outputs/matching
    useUIStore.getState().updateProjectMetadata({ hasPredictions: false, hasClusters: false });
    await fireAndExpect('j_cl', 'cluster', [queryKeys.predict.all, queryKeys.outputs.all]);
    expect(useUIStore.getState().projectMetadata).toMatchObject({ hasPredictions: true, hasClusters: true });
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready');

    // Exact toast titles + job.failed error priority + unrelated event does NOT warn
    expect(jobToasts).toContainEqual(['j_p', 'done', 'Column profiling completed.']);
    expect(jobToasts).toContainEqual(['j_n', 'done', 'Normalization completed.']);
    expect(jobToasts).toContainEqual(['j_in', 'done', 'Source ingestion completed.']);

    useJobProgressStore.getState().updateProgress({ jobId: 'j_keep_active', progress: 0.6, status: 'running' });
    invSpy.mockClear();
    await act(async () => {
      push('job.failed', { job_id: 'j_other_fail', kind: 'profile', error: 'Fatal OOM' });
      push('job.step', { job_id: 'j_other_step', step: 's2', progress: null });
      push('ping', { event_type: 'ping' });
      await Promise.resolve();
    });
    await waitFor(() => expect(jobToasts).toContainEqual(['j_other_fail', 'failed', 'Fatal OOM']));
    expect(useJobProgressStore.getState().activeJobId).toBe('j_other_step');
    expect(useJobProgressStore.getState().progress).toBe(0);
    expect(invSpy).not.toHaveBeenCalledWith({ queryKey: queryKeys.profile.all });
    expect(warnSpy).not.toHaveBeenCalled();

    ctrl.close();
    unmount();
  });
});

describe('useJobEventSync failed-only hydration, non-ISO sort, offline engine & abort guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('skips config/model sync on failed-only hydration, sorts non-ISO timestamps, skips offline engine, and aborts on unmount', async () => {
    // 1) Offline engine with endpointProp === undefined never opens SSE
    let sseCalls = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', () => new HttpResponse(null, { status: 503 })),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () => {
        sseCalls += 1;
        return new HttpResponse('', { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
      }),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount: unmountOffline } = renderHook(() => useJobEventSync(), { wrapper });
    await act(async () => { await Promise.resolve(); });
    expect(sseCalls).toBe(0);
    unmountOffline();

    // 2) Failed-only hydration does NOT invalidate projects.config or fetch models
    let modelCalls = 0;
    let jobsMode: 'failed' | 'non_iso' | 'pending_abort' = 'failed';
    let abortObserved = false;
    let releaseAbortFetch!: () => void;
    useUIStore.getState().setSelectedProject('p_fail_hyd', {
      id: 'p_fail_hyd', name: 'FailHyd', path: 'C:/fh', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0,
    });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_f_only', kind: 'train_em', progress: 0.2 });

    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => {
        modelCalls += 1;
        return HttpResponse.json({ rows: [] });
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs', async ({ request }) => {
        if (jobsMode === 'failed') {
          return HttpResponse.json(buildPagedJobsResponse([buildJobResponse({ id: 'j_f_only', kind: 'train_em', status: 'failed', progress: 0, error: 'Err' })]));
        }
        if (jobsMode === 'non_iso') {
          return HttpResponse.json(
            buildPagedJobsResponse([
              buildJobResponse({ id: 'j_ni_cluster', kind: 'cluster', status: 'completed', progress: 1, created_at: 'ts_2', finished_at: null }),
              buildJobResponse({ id: 'j_ni_train', kind: 'train_em', status: 'completed', progress: 1, created_at: 'ts_1', finished_at: null }),
            ]),
          );
        }
        request.signal.addEventListener('abort', () => { abortObserved = true; });
        await new Promise<void>((r) => { releaseAbortFetch = r; });
        return HttpResponse.json(buildPagedJobsResponse([buildJobResponse({ id: 'j_aborted', kind: 'profile', status: 'completed', progress: 1 })]));
      }),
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

    // 3) Switch project to trigger second useEffect with non-ISO timestamps (cluster ts_2 after train ts_1 -> outputs ready)
    jobsMode = 'non_iso';
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_ni_train', kind: 'train_em', progress: 0.3 });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_ni_cluster', kind: 'cluster', progress: 0.3 });
    act(() => { useUIStore.getState().setSelectedProject('p_non_iso', { ...useUIStore.getState().projectMetadata!, id: 'p_non_iso' }); });
    await waitFor(() => expect(useJobStore.getState().jobs['j_ni_cluster']?.status).toBe('completed'));
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready');

    // 4) Switch project then unmount while fetchJobsSnapshot is pending -> aborts signal and skips hydration
    jobsMode = 'pending_abort';
    act(() => { useUIStore.getState().setSelectedProject('p_abort_proj'); });
    await waitFor(() => expect(releaseAbortFetch).toBeDefined());
    unmount();
    expect(abortObserved).toBe(true);
    releaseAbortFetch();
    await Promise.resolve();
    expect(useJobStore.getState().jobs['j_aborted']).toBeUndefined();
  });
});

describe('useJobEventSync train metadata, fallback kind & active-job progress guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('updates model flags on train, preserves stale outputs on score_full, handles unknown kinds, and guards active progress across jobs', async () => {
    useUIStore.getState().setSelectedProject('p_p3', {
      id: 'p_p3', name: 'P3', path: 'C:/p3', linkMode: 'dedupe_only',
      activeModelVersion: null, isModelApplied: false, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: false, hasPredictions: true, hasClusters: true, labelCount: 0,
    });
    let ctrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const push = (ev: string, data: Record<string, unknown>): void => {
      ctrl.enqueue(enc.encode(`event: ${ev}\ndata: ${JSON.stringify(data)}\n\n`));
    };
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
      // Empty models list so syncActiveModelMetadata does not mask invalidateByKind setMeta
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({ start(c) { ctrl = c; c.enqueue(enc.encode(': ok\n\n')); } }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(ctrl).toBeDefined());

    // train sets hasModel=true & isModelApplied=true directly (models endpoint returns [])
    await act(async () => { push('job.done', { job_id: 'j_tr3', kind: 'train' }); await Promise.resolve(); });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.hasModel).toBe(true));
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);

    // score_full when outputs is unlocked & stale keeps outputs stale
    useUIStore.getState().setStageStatus('outputs', 'stale', 'Need cluster');
    await act(async () => { push('job.done', { job_id: 'j_sc3', kind: 'score_full' }); await Promise.resolve(); });
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.detail('j_sc3') }));
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('stale');

    // Unknown kind hits else branch (sources, training, profile, predict + downstream dashboard)
    invSpy.mockClear();
    await act(async () => { push('job.done', { job_id: 'j_unk3', kind: 'custom_misc' }); await Promise.resolve(); });
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.detail('j_unk3') }));
    for (const k of [queryKeys.sources.all, queryKeys.training.all, queryKeys.profile.all, queryKeys.predict.all, queryKeys.dashboard.all]) {
      expect(invSpy).toHaveBeenCalledWith({ queryKey: k });
    }

    // job.started writes to useJobStore and resets progress to 0 on null progress even when activeId matches
    useJobProgressStore.getState().resetProgress();
    useJobProgressStore.setState({ activeJobId: 'j_st3', progress: 0.5, percentage: 50, status: 'running' });
    await act(async () => { push('job.started', { job_id: 'j_st3', kind: 'profile', progress: null }); await Promise.resolve(); });
    await waitFor(() => expect(useJobStore.getState().jobs['j_st3']?.status).toBe('running'));
    expect(useJobProgressStore.getState().progress).toBe(0);

    // job.failed for DIFFERENT job leaves activeJobId & status untouched in progressStore
    useJobProgressStore.getState().updateProgress({ jobId: 'j_keep3', progress: 0.4, status: 'running' });
    await act(async () => { push('job.failed', { job_id: 'j_other3', kind: 'profile', error: 'nope' }); await Promise.resolve(); });
    await waitFor(() => expect(useJobStore.getState().jobs['j_other3']?.status).toBe('failed'));
    expect(useJobProgressStore.getState()).toMatchObject({ activeJobId: 'j_keep3', status: 'running', progress: 0.4 });

    ctrl.close();
    unmount();
  });
});

describe('useJobEventSync timezone chronological sort, profile-only hydration & reconnect cleanup', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('sorts timezone-offset timestamps chronologically, skips model sync on profile-only hydration, guards project switch on restart, and clears reconnect timer on unmount', async () => {
    useUIStore.getState().setSelectedProject('p_tz', {
      id: 'p_tz', name: 'TZ', path: 'C:/tz', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: false,
      isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0,
    });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_tz_tr', kind: 'train_em', progress: 0.5 });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_tz_cl', kind: 'cluster', progress: 0.5 });

    let jobsCall = 0;
    let modelCalls = 0;
    let sseCalls = 0;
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
        if (jobsCall === 1) {
          // 10:00+05:00 (=05:00Z) is EARLIER than 08:00Z, even though lexicographically '10' > '08'
          return HttpResponse.json(
            buildPagedJobsResponse([
              buildJobResponse({ id: 'j_tz_cl', kind: 'cluster', status: 'completed', progress: 1, finished_at: '2026-01-01T08:00:00Z' }),
              buildJobResponse({ id: 'j_tz_tr', kind: 'train_em', status: 'completed', progress: 1, finished_at: '2026-01-01T10:00:00+05:00' }),
            ]),
          );
        }
        if (jobsCall === 2) {
          return HttpResponse.json(
            buildPagedJobsResponse([
              buildJobResponse({ id: 'j_prof_h', kind: 'profile', status: 'completed', progress: 1 }),
            ]),
          );
        }
        await new Promise<void>((r) => { releaseRestartJobs = r; });
        return HttpResponse.json(
          buildPagedJobsResponse([
            buildJobResponse({ id: 'j_stale_restart', kind: 'profile', status: 'completed', progress: 1 }),
          ]),
        );
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () => {
        sseCalls += 1;
        if (sseCalls === 1) {
          return new HttpResponse(
            new ReadableStream<Uint8Array>({ start(c) { ctrl = c; c.enqueue(enc.encode(': ok\n\n')); } }),
            { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
          );
        }
        return new HttpResponse(null, { status: 401 });
      }),
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });

    await waitFor(() => expect(jobsCall).toBe(1));
    await waitFor(() => expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready'));

    // Profile-only hydration invalidates profile.all without calling /training/models again
    const modelsBefore = modelCalls;
    invSpy.mockClear();
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_prof_h', kind: 'profile', progress: 0.5 });
    act(() => { useUIStore.getState().setSelectedProject('p_prof_only', { ...useUIStore.getState().projectMetadata!, id: 'p_prof_only' }); });
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.profile.all }));
    expect(modelCalls).toBe(modelsBefore);

    // engine.restarted hydration aborted/ignored when project changes before response arrives
    await act(async () => { ctrl.enqueue(enc.encode('event: engine.restarted\ndata: {}\n\n')); await Promise.resolve(); });
    await waitFor(() => expect(releaseRestartJobs).toBeDefined());
    act(() => { useUIStore.getState().setSelectedProject('p_after_switch'); });
    releaseRestartJobs();
    await Promise.resolve();
    expect(useJobStore.getState().jobs['j_stale_restart']).toBeUndefined();
    ctrl.close();
    unmount();

    // Unmounting BEFORE 2000ms reconnect timer fires cancels the timer cleanly
    vi.useFakeTimers();
    const before = sseCalls;
    const { unmount: unmountEarly } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await act(async () => { await vi.advanceTimersByTimeAsync(50); });
    expect(sseCalls).toBe(before + 1);
    unmountEarly();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(sseCalls).toBe(before + 1);
  });
});

describe('useJobEventSync SSE project-switch guard (T8-03)', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('ignores in-flight SSE connected snapshot when selectedProject switches mid-request (T8-03)', async () => {
    useUIStore.getState().setSelectedProject('proj_A', {
      id: 'proj_A', name: 'Proj A', path: 'C:/a', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: false, hasClusters: false, labelCount: 0,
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
            buildPagedJobsResponse([buildJobResponse({ id: 'job_leaked_from_A', kind: 'profile', status: 'running', progress: 0.5 })]),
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
        id: 'proj_B', name: 'Proj B', path: 'C:/b', linkMode: 'dedupe_only',
        activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
        isNormalized: true, hasModel: true, hasPredictions: false, hasClusters: false, labelCount: 0,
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

  it('keeps retrained review models unapplied until Apply Model and unlocks stages when a resumed job completes on reconnect', async () => {
    useUIStore.getState().setSelectedProject('proj_rt_unapplied', {
      id: 'proj_rt_unapplied', name: 'Retrain Check', path: 'C:/rtu', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 4,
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

describe('syncActiveModelMetadata rollback vs review-retrain applied status', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.restoreAllMocks();
    resetAll();
  });

  it('keeps rolled-back v1 marked applied across reopen and train-origin rollback while flagging fresh review retrains', async () => {
    useUIStore.getState().setSelectedProject('proj_rb_sync', {
      id: 'proj_rb_sync', name: 'Rollback Sync', path: 'C:/rb', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 6,
    });
    useUIStore.getState().setStageStatus('outputs', 'ready');

    // 1. Rolled-back EM v2 (applied: false, kind: 'em') -> v1 stays isModelApplied: true on reopen
    await syncActiveModelMetadata({ requestRaw: async () => ({ data: await (async () => ({
        rows: [
          { version: 'v2', kind: 'em', parent_version: 'v1', applied: false, threshold_weight: 4.1 },
          { version: 'v1', kind: 'em', parent_version: null, applied: true, threshold_weight: 2.5 },
        ],
      }))(), status: 200, headers: new Headers() }) } as never);
    expect(useUIStore.getState().projectMetadata).toMatchObject({
      activeModelVersion: 1,
      isModelApplied: true,
      decisionThreshold: 2.5,
    });

    // 2. Fresh unapplied review retrain v2 (kind: 'labels', applied: false) -> v1 marked isModelApplied: false
    const labelsRows = {
      rows: [
        { version: 'v2', kind: 'labels', parent_version: 'v1', applied: false, threshold_weight: 3.3 },
        { version: 'v1', kind: 'em', parent_version: null, applied: true, threshold_weight: 2.5 },
      ],
    };
    await syncActiveModelMetadata({ requestRaw: async () => ({ data: await (async () => labelsRows)(), status: 200, headers: new Headers() }) } as never);
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(false);

    // 3. Explicit rollback to v1 in-session (outputs.origin === 'train') -> v1 stays isModelApplied: true
    useUIStore.getState().setStageStatus('outputs', 'stale', 'Model rolled back to version v1', 'train');
    await syncActiveModelMetadata({ requestRaw: async () => ({ data: await (async () => labelsRows)(), status: 200, headers: new Headers() }) } as never);
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);

    // 4. Reopened project where StalenessGraph restored rollback reason without origin -> v1 stays isModelApplied: true
    useUIStore.getState().setStageStatus('outputs', 'stale', 'Model version rolled back to v1');
    await syncActiveModelMetadata({ requestRaw: async () => ({ data: await (async () => labelsRows)(), status: 200, headers: new Headers() }) } as never);
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);
  });
});

describe('useJobEventSync project-id scoping (F-061) and engine.resync gap handling (F-064)', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('drops SSE events from other projects or when closed, accepts matching normalized project_id, and hydrates on engine.resync', async () => {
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

    // Cross-project event from Project A must be ignored completely
    await act(async () => {
      push('job.done', { job_id: 'j_from_a', kind: 'profile', project_id: 'C:\\work\\proj_a' });
      await Promise.resolve();
    });
    expect(useJobStore.getState().jobs['j_from_a']).toBeUndefined();
    expect(useUIStore.getState().projectMetadata?.isProfiled).toBe(false);
    expect(invSpy).not.toHaveBeenCalled();

    // Matching project_id (Windows backslashes + uppercase drive) must be accepted
    await act(async () => {
      push('job.done', { job_id: 'j_from_b', kind: 'profile', project_id: 'c:\\work\\proj_b\\' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.isProfiled).toBe(true));
    expect(useJobStore.getState().jobs['j_from_b']?.status).toBe('completed');

    // engine.resync on 256-event gap must trigger re-hydration via GET /api/v1/jobs and reconcile missed completion
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_resynced', kind: 'normalize', progress: 0.3 });
    await act(async () => {
      push('engine.resync', { reason: 'replay_gap', project_id: 'C:/work/proj_b' });
      await Promise.resolve();
    });
    await waitFor(() => expect(jobsFetchCount).toBeGreaterThanOrEqual(2));
    await waitFor(() => expect(useJobStore.getState().jobs['j_resynced']?.status).toBe('done'));
    expect(useUIStore.getState().projectMetadata?.isNormalized).toBe(true);

    // When project is closed (selectedProject === null), project-scoped events are dropped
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
          return new Promise<Response>((r) => { resolveSnapA = r; });
        }
        return HttpResponse.json(buildPagedJobsResponse([]));
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({ start(c) { streamCtrl = c; c.enqueue(enc.encode(': ok\n\n')); } }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );

    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_aba_stale', kind: 'profile', progress: 0.2 });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(resolveSnapA).toBeTypeOf('function'));

    // Rapid A -> B -> A switch before snapCalls===1 resolves
    act(() => {
      useUIStore.getState().setSelectedProject('proj_aba_b');
      useUIStore.getState().setSelectedProject('proj_aba_a');
    });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_aba_fresh', kind: 'normalize', progress: 0.1 });

    await act(async () => {
      resolveSnapA(HttpResponse.json(buildPagedJobsResponse([buildJobResponse({ id: 'j_aba_stale', kind: 'profile', status: 'completed', progress: 1 })])));
      await Promise.resolve();
    });
    expect(useJobStore.getState().jobs['j_aba_fresh']).toBeDefined();
    expect(useJobStore.getState().jobs['j_aba_stale']?.status).not.toBe('completed');

    streamCtrl.close();
    unmount();
  });
});
