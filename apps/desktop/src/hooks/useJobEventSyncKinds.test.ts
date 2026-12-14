import React from 'react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { renderHook, act, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import {
  buildHealthResponse,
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

describe('useJobEventSync train/score/match transitions & terminal toast messages', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('covers train, score_full, match_all stage updates and terminal toast messages', async () => {
    const toastCalls: Array<{ id: string; status: string; msg: string }> = [];
    vi.spyOn(showToast, 'job').mockImplementation((id, status, msg) => {
      toastCalls.push({ id, status, msg });
      return id;
    });
    useUIStore.getState().setSelectedProject('p_stages', {
      id: 'p_stages',
      name: 'Stages',
      path: 'C:/st',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: false,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 0,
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

describe('useJobEventSync isolated per-kind invalidations, toast titles & activeId guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('asserts isolated invalidations and toast titles across job kinds', async () => {
    const jobToasts: Array<[string, string, string]> = [];
    vi.spyOn(showToast, 'warning').mockReturnValue('w');
    vi.spyOn(showToast, 'job').mockImplementation((id, st, msg) => {
      jobToasts.push([id, st, msg]);
      return id;
    });
    useUIStore.getState().setSelectedProject('p_iso', {
      id: 'p_iso',
      name: 'Iso',
      path: 'C:/iso',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: false,
      hasSources: true,
      isProfiled: false,
      isNormalized: false,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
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
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(ctrl).toBeDefined());

    const fireAndExpect = async (
      id: string,
      kind: string,
      expectedKeys: readonly (readonly unknown[])[],
      absentKey?: readonly unknown[],
    ) => {
      invSpy.mockClear();
      await act(async () => {
        push('job.done', { job_id: id, kind });
        await Promise.resolve();
      });
      await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.detail(id) }));
      for (const k of expectedKeys) expect(invSpy).toHaveBeenCalledWith({ queryKey: k });
      if (absentKey) expect(invSpy).not.toHaveBeenCalledWith({ queryKey: absentKey });
    };

    await fireAndExpect(
      'j_p',
      'profile',
      [queryKeys.profile.all, queryKeys.charts.all, queryKeys.projects.status(), queryKeys.projects.config()],
      queryKeys.training.all,
    );
    expect(modelFetches).toBe(0);
    await fireAndExpect('j_n', 'normalize', [queryKeys.normalize.all, queryKeys.charts.all], queryKeys.profile.all);
    await fireAndExpect(
      'j_in',
      'ingest',
      [queryKeys.tables.all, queryKeys.sources.all, queryKeys.charts.all],
      queryKeys.profile.all,
    );
    await fireAndExpect('j_rv', 'review_round', [queryKeys.review.all], queryKeys.predict.all);
    await fireAndExpect('j_ex', 'export', [queryKeys.outputs.all, queryKeys.charts.all], queryKeys.predict.all);
    await fireAndExpect('j_tr', 'train', [queryKeys.training.all, queryKeys.predict.all, queryKeys.dashboard.all]);
    expect(useUIStore.getState().projectMetadata).toMatchObject({ hasModel: true, isModelApplied: true });
    expect(modelFetches).toBe(1);

    ctrl.close();
    unmount();
  });
});

describe('useJobEventSync score_full/cluster stage gates & non-active job.failed/step guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('preserves running review on score_full, unlocks on cluster, and ignores unrelated job.failed', async () => {
    const jobToasts: Array<[string, string, string]> = [];
    const warnSpy = vi.spyOn(showToast, 'warning').mockReturnValue('w');
    vi.spyOn(showToast, 'job').mockImplementation((id, st, msg) => {
      jobToasts.push([id, st, msg]);
      return id;
    });
    useUIStore.getState().setSelectedProject('p_iso2', {
      id: 'p_iso2',
      name: 'Iso2',
      path: 'C:/iso2',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });

    let ctrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const push = (ev: string, data: Record<string, unknown>): void => {
      ctrl.enqueue(enc.encode(`event: ${ev}\ndata: ${JSON.stringify(data)}\n\n`));
    };
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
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
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(ctrl).toBeDefined());

    useUIStore.getState().updateProjectMetadata({ hasPredictions: false, hasClusters: false });
    useUIStore.getState().setStageStatus('review', 'running');
    invSpy.mockClear();
    await act(async () => {
      push('job.done', { job_id: 'j_sc', kind: 'score_full' });
      await Promise.resolve();
    });
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.detail('j_sc') }));
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all });
    expect(useUIStore.getState().stageStatuses.review.status).toBe('running');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');

    useUIStore.getState().updateProjectMetadata({ hasPredictions: false, hasClusters: false });
    useUIStore.getState().setStageStatus('matching', 'stale', 'Stale matching');
    invSpy.mockClear();
    await act(async () => {
      push('job.done', { job_id: 'j_cl', kind: 'cluster' });
      await Promise.resolve();
    });
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.detail('j_cl') }));
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all });
    expect(useUIStore.getState().projectMetadata).toMatchObject({ hasPredictions: true, hasClusters: true });
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready');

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

describe('useJobEventSync train metadata, fallback kind & active-job progress guards', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('updates model flags on train, preserves stale outputs, handles unknown kinds, and guards active progress', async () => {
    useUIStore.getState().setSelectedProject('p_p3', {
      id: 'p_p3',
      name: 'P3',
      path: 'C:/p3',
      linkMode: 'dedupe_only',
      activeModelVersion: null,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: false,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 0,
    });
    let ctrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const push = (ev: string, data: Record<string, unknown>): void => {
      ctrl.enqueue(enc.encode(`event: ${ev}\ndata: ${JSON.stringify(data)}\n\n`));
    };
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => HttpResponse.json({ rows: [] })),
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
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(ctrl).toBeDefined());

    await act(async () => {
      push('job.done', { job_id: 'j_tr3', kind: 'train' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useUIStore.getState().projectMetadata?.hasModel).toBe(true));
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);

    useUIStore.getState().setStageStatus('outputs', 'stale', 'Need cluster');
    await act(async () => {
      push('job.done', { job_id: 'j_sc3', kind: 'score_full' });
      await Promise.resolve();
    });
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.detail('j_sc3') }));
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('stale');

    invSpy.mockClear();
    await act(async () => {
      push('job.done', { job_id: 'j_unk3', kind: 'custom_misc' });
      await Promise.resolve();
    });
    await waitFor(() => expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.jobs.detail('j_unk3') }));
    for (const k of [
      queryKeys.sources.all,
      queryKeys.training.all,
      queryKeys.profile.all,
      queryKeys.predict.all,
      queryKeys.dashboard.all,
    ]) {
      expect(invSpy).toHaveBeenCalledWith({ queryKey: k });
    }

    useJobProgressStore.getState().resetProgress();
    useJobProgressStore.setState({ activeJobId: 'j_st3', progress: 0.5, percentage: 50, status: 'running' });
    await act(async () => {
      push('job.started', { job_id: 'j_st3', kind: 'profile', progress: null });
      await Promise.resolve();
    });
    await waitFor(() => expect(useJobStore.getState().jobs['j_st3']?.status).toBe('running'));
    expect(useJobProgressStore.getState().progress).toBe(0);

    useJobProgressStore.getState().updateProgress({ jobId: 'j_keep3', progress: 0.4, status: 'running' });
    await act(async () => {
      push('job.failed', { job_id: 'j_other3', kind: 'profile', error: 'nope' });
      await Promise.resolve();
    });
    await waitFor(() => expect(useJobStore.getState().jobs['j_other3']?.status).toBe('failed'));
    expect(useJobProgressStore.getState()).toMatchObject({ activeJobId: 'j_keep3', status: 'running', progress: 0.4 });

    ctrl.close();
    unmount();
  });
});

describe('useJobEventSync cross-tab toasts, dedup & eviction', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('verifies cross-tab completion toasts, deduplication, bounded eviction, and terminal variants', async () => {
    const toasts: Array<[string, string, string]> = [];
    vi.spyOn(showToast, 'job').mockImplementation((id, st, msg) => {
      toasts.push([id, st, msg]);
      return id;
    });
    useUIStore.getState().setSelectedProject('p_toast', {
      id: 'p_toast', name: 'ToastProj', path: 'C:/toast', linkMode: 'dedupe_only', activeModelVersion: 1,
      isModelApplied: true, hasSources: true, isProfiled: true, isNormalized: true,
      hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 1,
    });
    useUIStore.getState().setActiveStage('ingest');

    let ctrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const push = (ev: string, data: Record<string, unknown>): void => {
      ctrl.enqueue(enc.encode(`event: ${ev}\ndata: ${JSON.stringify(data)}\n\n`));
    };
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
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
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => expect(ctrl).toBeDefined());

    const send = async (ev: string, data: Record<string, unknown>): Promise<void> => {
      await act(async () => { push(ev, data); await Promise.resolve(); });
    };

    await send('job.done', { job_id: 't_prof', kind: 'profile' });
    await send('job.done', { job_id: 't_norm', kind: 'normalize' });
    await send('job.done', { job_id: 't_ing', kind: 'ingest' });
    await send('job.done', { job_id: 't_pool', kind: 'score_pool' });
    await send('job.done', { job_id: 't_sfull', kind: 'score_full' });
    await send('job.done', { job_id: 't_misc', kind: 'custom_misc' });
    await waitFor(() => expect(useJobStore.getState().jobs['t_misc']?.status).toBe('completed'));
    expect(toasts).toEqual([
      ['t_prof', 'done', 'Column profiling completed.'],
      ['t_norm', 'done', 'Normalization completed.'],
      ['t_ing', 'done', 'Source ingestion completed.'],
      ['t_sfull', 'done', 'Score full completed.'],
    ]);

    toasts.length = 0;
    useUIStore.getState().setActiveStage('matching');
    await send('job.done', { job_id: 't_sfull_same', kind: 'score_full' });
    await send('job.done', { job_id: 't_exp_xtab', kind: 'export' });
    await waitFor(() => expect(useJobStore.getState().jobs['t_exp_xtab']?.status).toBe('completed'));
    expect(toasts).toEqual([['t_exp_xtab', 'done', 'Export completed.']]);

    toasts.length = 0;
    await send('job.failed', { job_id: 't_f_err', kind: 'train', error: 'BoomErr' });
    await send('job.failed', { job_id: 't_f_err', kind: 'train', error: 'BoomErr' });
    await send('job.failed', { job_id: 't_f_msg', kind: 'train', message: 'FallbackMsg' });
    await send('job.interrupted', { job_id: 't_int', kind: 'train', message: 'Halted' });
    await send('job.interrupted', { job_id: 't_int', kind: 'train', message: 'Halted' });
    await send('job.cancelled', { job_id: 't_can', kind: 'train', message: 'Stopped' });
    await send('job.cancelled', { job_id: 't_can', kind: 'train', message: 'Stopped' });
    await waitFor(() => expect(useJobStore.getState().jobs['t_can']?.status).toBe('cancelled'));
    expect(toasts).toEqual([
      ['t_f_err', 'failed', 'BoomErr'],
      ['t_f_msg', 'failed', 'FallbackMsg'],
      ['t_int', 'interrupted', 'Halted'],
      ['t_can', 'cancelled', 'Stopped'],
    ]);

    toasts.length = 0;
    const bulkSse = Array.from(
      { length: 247 },
      (_, i) => `event: job.cancelled\ndata: ${JSON.stringify({ job_id: `cap_${i}`, kind: 'train', message: 'c' })}\n\n`,
    ).join('');
    await act(async () => {
      ctrl.enqueue(enc.encode(bulkSse));
      await Promise.resolve();
    });
    await waitFor(() => expect(toasts).toHaveLength(247));
    toasts.length = 0;
    await send('job.done', { job_id: 't_prof', kind: 'profile' });
    await waitFor(() => expect(useJobStore.getState().jobs['t_prof']?.status).toBe('completed'));
    expect(toasts).toHaveLength(0);
    await send('job.cancelled', { job_id: 'cap_evict_trigger', kind: 'train', message: 'evict' });
    await waitFor(() => expect(toasts).toHaveLength(1));
    await send('job.done', { job_id: 't_prof', kind: 'profile' });
    await waitFor(() => expect(toasts).toHaveLength(2));
    expect(toasts[1]).toEqual(['t_prof', 'done', 'Column profiling completed.']);

    ctrl.close();
    unmount();
  });
});

describe('useJobEventSync late SSE progress guard (F-025)', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('ignores late/out-of-order job.progress and job.step events after terminal states (F-025)', async () => {
    vi.useFakeTimers();
    let ctrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const push = (ev: string, data: Record<string, unknown>): void => {
      ctrl.enqueue(enc.encode(`event: ${ev}\ndata: ${JSON.stringify(data)}\n\n`));
    };
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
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
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(50);
    });

    const cases: ReadonlyArray<readonly [string, string, 'done' | 'failed' | 'cancelled' | 'interrupted']> = [
      ['j_late_done', 'job.done', 'done'],
      ['j_late_fail', 'job.failed', 'failed'],
      ['j_late_cancel', 'job.cancelled', 'cancelled'],
      ['j_late_int', 'job.interrupted', 'interrupted'],
    ];

    for (const [jobId, terminalEvent, expectedStatus] of cases) {
      await act(async () => {
        push('job.started', { job_id: jobId, kind: 'predict', progress: 0.1 });
        await vi.advanceTimersByTimeAsync(260);
      });
      await act(async () => {
        push(terminalEvent, { job_id: jobId, kind: 'predict', error: 'err', message: 'msg' });
        await vi.advanceTimersByTimeAsync(260);
      });
      expect(useJobProgressStore.getState()).toMatchObject({ activeJobId: null, status: expectedStatus });

      await act(async () => {
        push('job.progress', { job_id: jobId, progress: 0.42, step: 'stale_step' });
        push('job.step', { job_id: jobId, step: 'stale_step', progress: 0.5 });
        await vi.advanceTimersByTimeAsync(300);
      });
      expect(useJobProgressStore.getState()).toMatchObject({ activeJobId: null, status: expectedStatus });
    }

    // Resuming a failed job via job.queued allows subsequent progress updates
    await act(async () => {
      push('job.queued', { job_id: 'j_late_fail', kind: 'predict' });
      push('job.progress', { job_id: 'j_late_fail', progress: 0.35 });
      await vi.advanceTimersByTimeAsync(300);
    });
    expect(useJobProgressStore.getState()).toMatchObject({
      activeJobId: 'j_late_fail',
      status: 'running',
      progress: 0.35,
    });

    ctrl.close();
    unmount();
  });
});
