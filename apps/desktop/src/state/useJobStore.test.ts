import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { ApiClient, waitForJob } from '@/api/client';
import { server } from '@/test/setup';
import { buildJobResponse, getGetJobApiV1JobsJobIdGetMockHandler } from '@/test/mswTyped';
import { useJobProgressStore } from './useJobProgressStore';
import { useJobStore, selectRunningCount, selectQueuedCount, selectFilteredJobs } from './useJobStore';
import { useReviewStore } from './useReviewStore';
import { useUIStore } from './useUIStore';

function resetStores(): void {
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useReviewStore.getState().resetReviewStore();
}

describe('useJobStore: lifecycle, governor, filters & 50-item eviction', () => {
  beforeEach(resetStores);

  it('tracks job lifecycle, governor.low_memory, engine.restarted, params, filters, and 50-item eviction', () => {
    const js = useJobStore.getState();
    js.handleJobEvent({
      event_type: 'job.queued',
      job_id: 'j_q_top',
      kind: 'predict',
      params: { threshold: 2.5 },
      data: { params: { threshold: 1.0 } },
    });
    expect(useJobStore.getState().jobs['j_q_top']?.params).toEqual({ threshold: 2.5 });
    expect(selectQueuedCount(useJobStore.getState())).toBe(1);

    js.handleJobEvent({
      event_type: 'job.queued',
      job_id: 'j_q_data',
      kind: 'predict',
      params: null,
      data: { params: { sample: 500 } },
    });
    expect(useJobStore.getState().jobs['j_q_data']?.params).toEqual({ sample: 500 });

    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_42', kind: 'predict', progress: 0.1 });
    expect(selectRunningCount(useJobStore.getState())).toBe(1);
    js.setJobCancelling('j_42', true);
    expect(useJobStore.getState().jobs['j_42']?.isCancelling).toBe(true);
    js.setJobResuming('j_42', true);
    expect(useJobStore.getState().jobs['j_42']?.isResuming).toBe(true);

    js.handleJobEvent({ event_type: 'governor.low_memory' });
    expect(useJobStore.getState().isLowMemory).toBe(true);
    js.dismissLowMemoryAlert();
    expect(useJobStore.getState().isLowMemory).toBe(false);
    js.handleJobEvent({ event_type: 'engine.restarted' });
    expect(useJobStore.getState().jobs['j_42']?.status).toBe('interrupted');

    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_done_1', kind: 'profile', progress: 1 });
    js.handleJobEvent({ event_type: 'job.failed', job_id: 'j_fail_1', kind: 'train', error: 'OOM' });
    js.setFilter('running');
    expect(selectFilteredJobs(useJobStore.getState())).toEqual([]);
    js.setFilter('completed');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id)).toEqual(['j_done_1']);
    js.setFilter('failed');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id)).toContain('j_fail_1');

    js.selectJob('j_done_1');
    js.clearCompletedJobs();
    expect(useJobStore.getState().jobs['j_done_1']).toBeUndefined();
    expect(useJobStore.getState().selectedJobId).toBeNull();

    for (let i = 0; i < 55; i += 1) {
      js.handleJobEvent({ event_type: 'job.done', job_id: `j_evict_${i}`, kind: 'profile', progress: 1 });
    }
    expect(useJobStore.getState().recentJobIds).toHaveLength(50);
    expect(useJobStore.getState().jobs['j_evict_0']).toBeUndefined();
    js.clearJobs();
    expect(useJobStore.getState().jobs).toEqual({});
  });
});

describe('useJobStore: telemetry copying & per-jobId watcher isolation', () => {
  beforeEach(resetStores);

  it('copies eta_s, units_done, units_total, and rows_out in handleJobEvent and isolates watcher per jobId', async () => {
    const js = useJobStore.getState();
    js.handleJobEvent({
      event_type: 'job.started',
      job_id: 'job_tel',
      kind: 'predict',
      progress: 0.2,
      eta_s: 45,
      units_done: 2,
      units_total: 10,
      rows_out: 500,
    });
    expect(useJobStore.getState().jobs['job_tel']).toMatchObject({
      eta_s: 45,
      unitsDone: 2,
      unitsTotal: 10,
      rowsOut: 500,
    });

    js.handleJobEvent({
      event_type: 'job.step',
      job_id: 'job_tel',
      kind: 'predict',
      progress: 0.6,
      step: 'score_chunk',
      eta_s: 15,
      units_done: 6,
      units_total: 10,
      rows_out: 1500,
    });
    expect(useJobStore.getState().jobs['job_tel']).toMatchObject({ eta_s: 15, unitsDone: 6, rowsOut: 1500 });

    js.handleJobEvent({
      event_type: 'job.done',
      job_id: 'job_tel',
      kind: 'predict',
      progress: 1,
      units_done: 10,
      units_total: 10,
      rows_out: 2500,
      data: { ok: true },
    });
    expect(useJobStore.getState().jobs['job_tel']).toMatchObject({ eta_s: 0, unitsDone: 10, rowsOut: 2500 });

    const client = new ApiClient({
      port: 8001,
      token: 't',
      baseUrl: 'http://127.0.0.1:8001/api/v1',
      version: '0.1.0',
    });
    let resolvePoll!: () => void;
    const pollDone = new Promise<void>((r) => {
      resolvePoll = r;
    });
    server.use(
      getGetJobApiV1JobsJobIdGetMockHandler(() => {
        resolvePoll();
        return buildJobResponse({ id: 'job_A', status: 'running' });
      }),
    );
    js.handleJobEvent({ event_type: 'job.started', job_id: 'job_A', kind: 'predict', progress: 0.1 });
    useJobProgressStore.getState().updateProgress({ jobId: 'job_A', progress: 0.1, status: 'running' });

    let settledA = false;
    const waitA = waitForJob(client, 'job_A').then((res) => {
      settledA = true;
      return res;
    });
    useJobProgressStore.getState().updateProgress({ jobId: 'job_B', progress: 1, status: 'done' });
    await pollDone;
    await Promise.resolve();
    expect(settledA).toBe(false);

    js.handleJobEvent({
      event_type: 'job.done',
      job_id: 'job_A',
      kind: 'predict',
      progress: 1,
      data: { doneA: true },
    });
    expect(await waitA).toEqual({ doneA: true });
  });
});

describe('useJobStore: drawer focus restore', () => {
  beforeEach(resetStores);
  afterEach(() => {
    document.body.innerHTML = '';
    vi.restoreAllMocks();
  });

  it('restores focus to job-bar-drawer-toggle on drawer close unless Focus Mode is active', () => {
    const toggleBtn = document.createElement('button');
    toggleBtn.setAttribute('data-testid', 'job-bar-drawer-toggle');
    const drawer = document.createElement('div');
    drawer.setAttribute('aria-label', 'Background Tasks Drawer');
    const innerBtn = document.createElement('button');
    drawer.appendChild(innerBtn);
    document.body.append(toggleBtn, drawer);

    const js = useJobStore.getState();
    innerBtn.focus();
    js.setDrawerOpen(false);
    expect(document.activeElement).toBe(innerBtn);

    js.setDrawerOpen(true);
    innerBtn.focus();
    js.setDrawerOpen(false);
    expect(document.activeElement).toBe(toggleBtn);

    js.toggleDrawer();
    expect(useJobStore.getState().isDrawerOpen).toBe(true);
    innerBtn.focus();
    js.toggleDrawer();
    expect(useJobStore.getState().isDrawerOpen).toBe(false);
    expect(document.activeElement).toBe(toggleBtn);

    useUIStore.getState().setFocusMode(true);
    js.setDrawerOpen(true);
    innerBtn.focus();
    js.setDrawerOpen(false);
    expect(document.activeElement).toBe(innerBtn);
  });
});

describe('useJobStore: clamping & terminal immutability', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('clamps progress, preserves telemetry, and enforces terminal immutability until re-queued', () => {
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'j1', kind: 'predict', progress: -5 });
    expect(useJobStore.getState().jobs['j1']).toMatchObject({
      status: 'queued',
      progress: 0,
      startedAt: null,
      isCancelling: false,
      isResuming: false,
    });
    expect(selectQueuedCount(useJobStore.getState())).toBe(1);

    js.handleJobEvent({
      event_type: 'job.started',
      job_id: 'j1',
      progress: 0.7,
      step: 's1',
      eta_s: 20,
      units_done: 3,
      units_total: 10,
      rows_out: 100,
    });
    expect(useJobStore.getState().jobs['j1']).toMatchObject({
      status: 'running',
      progress: 0.7,
      isCancelling: false,
      isResuming: false,
    });
    expect(useJobStore.getState().jobs['j1']?.startedAt).not.toBeNull();
    expect(selectQueuedCount(useJobStore.getState())).toBe(0);

    js.handleJobEvent({ event_type: 'job.step', job_id: 'j1', progress: 0.2, step: 's2' });
    expect(useJobStore.getState().jobs['j1']).toMatchObject({
      progress: 0.7,
      step: 's2',
      message: 'Step: s2',
      eta_s: 20,
      unitsDone: 3,
      unitsTotal: 10,
      rowsOut: 100,
    });

    js.handleJobEvent({ event_type: 'job.step', job_id: 'j1', progress: 2.5 });
    expect(useJobStore.getState().jobs['j1']?.progress).toBe(1);

    js.handleJobEvent({ event_type: 'job.started', job_id: 'j2', kind: 'profile', progress: 0.1 });
    expect(useJobStore.getState().activeJobId).toBe('j2');
    js.setJobCancelling('j1', true);
    js.setJobResuming('j1', true);
    js.handleJobEvent({ event_type: 'job.cancelled', job_id: 'j1' });
    expect(useJobStore.getState().jobs['j1']).toMatchObject({
      status: 'cancelled',
      message: 'Job cancelled by user',
      isCancelling: false,
      isResuming: false,
    });
    expect(useJobStore.getState().activeJobId).toBe('j2');

    js.handleJobEvent({ event_type: 'job.started', job_id: 'j1', progress: 0.5 });
    expect(useJobStore.getState().jobs['j1']?.status).toBe('cancelled');
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'j1' });
    expect(useJobStore.getState().jobs['j1']).toMatchObject({ status: 'queued', kind: 'predict', progress: 0 });
    expect(useJobStore.getState().recentJobIds).not.toContain('j1');
  });

  it('covers activeJobId fallback, filters, clearCompletedJobs, and restart eviction', () => {
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'j1', kind: 'predict' });
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j2', kind: 'profile', progress: 0.1 });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j2', kind: 'profile', progress: 1 });
    expect(useJobStore.getState().activeJobId).toBe('j1');

    js.handleJobEvent({ event_type: 'job.interrupted', job_id: 'j3', kind: 'train' });
    expect(useJobStore.getState().jobs['j3']).toMatchObject({ status: 'interrupted', message: 'Job interrupted' });
    js.handleJobEvent({ event_type: 'job.failed', job_id: 'j4', kind: 'train', message: 'msg-err' });
    expect(useJobStore.getState().jobs['j4']).toMatchObject({
      status: 'failed',
      error: 'msg-err',
      isCancelling: false,
      isResuming: false,
    });
    js.handleJobEvent({ event_type: 'job.cancelled', job_id: 'j5', kind: 'export' });
    js.handleJobEvent({ event_type: 'unknown.evt' });
    js.handleJobEvent({ event_type: 'unknown.evt', job_id: 'j9' });
    expect(useJobStore.getState().jobs['j9']).toBeUndefined();

    js.setFilter('all');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id)).toContain('j1');
    js.setFilter('running');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id)).toEqual(['j1']);
    js.setFilter('completed');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id)).toEqual(['j2']);
    js.setFilter('failed');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id).sort()).toEqual(['j3', 'j4', 'j5']);

    js.selectJob('j4');
    js.clearCompletedJobs();
    expect(useJobStore.getState().jobs['j2']).toBeUndefined();
    expect(useJobStore.getState().jobs['j5']).toBeUndefined();
    expect(useJobStore.getState().jobs['j1']).toBeDefined();
    expect(useJobStore.getState().jobs['j3']).toBeDefined();
    expect(useJobStore.getState().jobs['j4']).toBeDefined();
    expect(useJobStore.getState().activeJobId).toBe('j1');
    expect(useJobStore.getState().selectedJobId).toBe('j4');

    for (let i = 0; i < 52; i += 1) {
      js.handleJobEvent({ event_type: 'job.done', job_id: `j_old_${i}`, kind: 'profile', progress: 1 });
    }
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_live', kind: 'predict', progress: 0.3 });
    js.selectJob('j_live');
    js.handleJobEvent({ event_type: 'engine.restarted' });
    expect(useJobStore.getState().jobs['j_live']?.status).toBe('interrupted');
    expect(useJobStore.getState().activeJobIds).toEqual([]);
    expect(useJobStore.getState().recentJobIds).toHaveLength(50);
    expect(useJobStore.getState().selectedJobId).toBe('j_live');
  });
});

describe('useJobStore: eviction invariants, selectedJobId cleanup & watcher clearing', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('deduplicates recentJobIds, guards activeJobIds during eviction, and updates selectedJobId', () => {
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_base', kind: 'profile', progress: 0.2 });
    const baseJob = useJobStore.getState().jobs['j_base']!;

    useJobStore.setState({
      jobs: {
        j_rdup: { ...baseJob, id: 'j_rdup', status: 'running' },
        j_other: { ...baseJob, id: 'j_other', status: 'completed' },
      },
      activeJobIds: ['j_rdup'],
      recentJobIds: ['j_rdup', 'j_other'],
    });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_rdup', kind: 'profile', progress: 1 });
    expect(useJobStore.getState().recentJobIds).toEqual(['j_rdup', 'j_other']);

    useJobStore.setState({
      jobs: { j_dup_restart: { ...baseJob, id: 'j_dup_restart', status: 'running' } },
      activeJobIds: ['j_dup_restart'],
      recentJobIds: ['j_dup_restart'],
    });
    js.handleJobEvent({ event_type: 'engine.restarted' });
    expect(useJobStore.getState().recentJobIds).toEqual(['j_dup_restart']);

    const fillerIds = Array.from({ length: 49 }, (_, i) => `j_fill_${i}`);
    const fillerJobs = Object.fromEntries(
      fillerIds.map((id) => [id, { ...baseJob, id, status: 'completed' as const }]),
    );
    useJobStore.setState({
      jobs: {
        ...fillerJobs,
        j_ev_active: { ...baseJob, id: 'j_ev_active', status: 'running' },
        j_sel_evict: { ...baseJob, id: 'j_sel_evict', status: 'completed' },
      },
      activeJobIds: ['j_ev_active'],
      recentJobIds: [...fillerIds.slice(0, 48), 'j_ev_active', 'j_sel_evict'],
      selectedJobId: 'j_sel_evict',
    });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_new_1', kind: 'profile', progress: 1 });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_new_2', kind: 'profile', progress: 1 });
    expect(useJobStore.getState().jobs['j_ev_active']).toBeDefined();
    expect(useJobStore.getState().jobs['j_sel_evict']).toBeUndefined();
    expect(useJobStore.getState().selectedJobId).toBeNull();

    js.selectJob('j_new_2');
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_new_3', kind: 'profile', progress: 1 });
    expect(useJobStore.getState().selectedJobId).toBe('j_new_2');
  });

  it('resolves waitForJob on clearJobs for unseen jobs and on hydrateJobs drop after seen', async () => {
    let pollCount = 0;
    let resolveTwoPolls!: () => void;
    const twoPolls = new Promise<void>((r) => {
      resolveTwoPolls = r;
    });
    server.use(
      getGetJobApiV1JobsJobIdGetMockHandler(() => {
        pollCount += 1;
        if (pollCount >= 2) resolveTwoPolls();
        return buildJobResponse({ id: 'j_poll', status: 'running' });
      }),
    );
    const client = new ApiClient({
      port: 8001,
      token: 't',
      baseUrl: 'http://127.0.0.1:8001/api/v1',
      version: '0.1.0',
    });
    let cancelUnseen = false;
    let settledUnseen = false;
    let unseenVal: unknown = 'pending';
    const waitUnseen = waitForJob(client, 'j_unseen_clr', () => cancelUnseen).then((v) => {
      settledUnseen = true;
      unseenVal = v;
      return v;
    });
    useJobStore.getState().clearJobs();
    await Promise.resolve();
    expect(settledUnseen).toBe(true);
    expect(unseenVal).toBeUndefined();
    cancelUnseen = true;
    await waitUnseen;

    let cancelDrop = false;
    let settledDrop = false;
    let dropVal: unknown = 'pending';
    const waitDrop = waitForJob(client, 'j_drop_hyd', () => cancelDrop).then((v) => {
      settledDrop = true;
      dropVal = v;
      return v;
    });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_drop_hyd', kind: 'profile' });
    useJobStore.getState().hydrateJobs([]);
    await Promise.resolve();
    expect(settledDrop).toBe(true);
    expect(dropVal).toBeUndefined();
    cancelDrop = true;
    await waitDrop;
    await twoPolls;
  });
});
