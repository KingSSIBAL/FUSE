import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { ApiClient, waitForJob } from '@/api/client';
import { useJobProgressStore } from './useJobProgressStore';
import { useJobStore, selectFilteredJobs } from './useJobStore';
import { useReviewStore } from './useReviewStore';
import { useUIStore } from './useUIStore';

function resetStores(): void {
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useReviewStore.getState().resetReviewStore();
}

describe('useJobStore: hydrateJobs stage preservation & failure sync', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('preserves stale/locked stages on hydrateJobs and leaves stage gating to useJobEventSync', () => {
    const ui = useUIStore.getState();
    ui.setSelectedProject('proj_hyd', {
      id: 'proj_hyd',
      name: 'Hydrate',
      path: 'C:/hyd',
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

    const js = useJobStore.getState();
    js.hydrateJobs([
      { id: 'hist_cluster', kind: 'cluster', status: 'completed', progress: 1, created_at: '2026-11-01T00:00:00Z' },
    ]);
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');

    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_hyd_sf', kind: 'score_full', progress: 0.5 });
    useJobProgressStore.getState().updateProgress({ jobId: 'j_hyd_sf', progress: 0.5, status: 'running' });
    const termSf = js.hydrateJobs([
      { id: 'j_hyd_sf', kind: 'score_full', status: 'completed', progress: 1, created_at: '2026-11-01T00:00:00Z' },
    ]);
    expect(termSf).toEqual([{ id: 'j_hyd_sf', kind: 'score_full', status: 'completed', error: null }]);
    expect(useJobProgressStore.getState().activeJobId).toBeNull();
    expect(useUIStore.getState().stageStatuses.review.status).toBe('locked');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');

    ui.setStageStatus('matching', 'stale', 'Blocking edited');
    const kinds = ['score_pool', 'incremental_match', 'match_incremental', 'predict', 'score_full', 'score', 'cluster'];
    for (const kind of kinds) {
      js.handleJobEvent({ event_type: 'job.done', job_id: `j_${kind}`, kind, progress: 1 });
      expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');
    }
  });

  it('covers hydrateJobs retention, progressStore sync on failure, kind fallback, and 50-item eviction', () => {
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_keep_running', kind: 'profile', progress: 0.6 });
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_fail_hyd', kind: 'train', progress: 0.5 });
    js.handleJobEvent({
      event_type: 'job.done',
      job_id: 'j_already_done',
      kind: 'profile',
      progress: 1,
      message: 'KeepMe',
    });
    useJobProgressStore.getState().updateProgress({ jobId: 'j_fail_hyd', progress: 0.5, status: 'running' });

    const manyRecent = Array.from({ length: 52 }, (_, i) => ({
      id: `j_hist_${i}`,
      kind: 'profile',
      status: 'completed',
      progress: 1,
      created_at: '2026-11-01T00:00:00Z',
    }));

    const terminated = js.hydrateJobs([
      { id: 'j_already_done', kind: 'profile', status: 'completed', progress: 0.1, created_at: '2026-11-01T00:00:00Z' },
      {
        id: 'j_fail_hyd',
        kind: '',
        status: 'failed',
        progress: 0.2,
        error: 'Disk full',
        created_at: '2026-11-01T00:00:00Z',
      },
      { id: 'j_new_running', kind: 'normalize', status: 'running', progress: 0.3, created_at: '2026-11-01T00:00:00Z' },
      { id: 'j_keep_running', kind: 'profile', status: 'running', progress: 0.2, created_at: '2026-11-01T00:00:00Z' },
      ...manyRecent,
    ]);

    expect(terminated).toEqual([{ id: 'j_fail_hyd', kind: 'train', status: 'failed', error: 'Disk full' }]);
    expect(useJobStore.getState().jobs['j_already_done']?.message).toBe('KeepMe');
    expect(useJobStore.getState().jobs['j_keep_running']?.progress).toBe(0.6);
    expect(useJobStore.getState().activeJobIds).toEqual(['j_keep_running', 'j_new_running']);
    expect(useJobStore.getState().activeJobId).toBe('j_new_running');
    expect(useJobStore.getState().recentJobIds).toHaveLength(50);
    expect(useJobStore.getState().jobs['j_hist_51']).toBeUndefined();
    expect(useJobProgressStore.getState()).toMatchObject({
      status: 'failed',
      activeJobId: null,
      progress: 0,
      message: 'Disk full',
    });
  });
});

describe('useJobStore: activeJobIds/recentJobIds dedup & drawer focus guards', () => {
  beforeEach(resetStores);
  afterEach(() => {
    document.body.innerHTML = '';
    vi.restoreAllMocks();
  });

  it('guards focus restore when opening or outside drawer and deduplicates active/recent job IDs', () => {
    const toggleBtn = document.createElement('button');
    toggleBtn.setAttribute('data-testid', 'job-bar-drawer-toggle');
    const outsideBtn = document.createElement('button');
    const drawer = document.createElement('div');
    drawer.setAttribute('aria-label', 'Background Tasks Drawer');
    const insideBtn = document.createElement('button');
    drawer.appendChild(innerNode(insideBtn));
    document.body.append(toggleBtn, outsideBtn, drawer);

    const js = useJobStore.getState();
    insideBtn.focus();
    js.toggleDrawer();
    expect(document.activeElement).toBe(insideBtn);
    outsideBtn.focus();
    js.setDrawerOpen(false);
    expect(document.activeElement).toBe(outsideBtn);

    useUIStore.getState().setSelectedProject('p_js', {
      id: 'p_js',
      name: 'JS',
      path: 'C:/js',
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

    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_prof', kind: 'profile', progress: 1 });
    js.handleJobEvent({ event_type: 'job.failed', job_id: 'j_cl_fail', kind: 'cluster', error: 'err' });
    expect(useUIStore.getState().projectMetadata).toMatchObject({ hasPredictions: false, hasClusters: false });

    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_a', kind: 'cluster', progress: 0.1 });
    expect(useJobStore.getState().jobs['j_a']).toMatchObject({ isCancelling: false, isResuming: false });
    expect(useJobStore.getState().jobs['j_a']?.startedAt).not.toBeNull();

    js.handleJobEvent({ event_type: 'job.step', job_id: 'j_a', progress: 0.3 });
    expect(useJobStore.getState().activeJobIds).toEqual(['j_a']);
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'j_b', kind: 'profile' });
    expect(useJobStore.getState().activeJobIds).toEqual(['j_a', 'j_b']);
    expect(useJobStore.getState().activeJobId).toBe('j_a');
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_b', kind: 'profile', progress: 0.2 });
    expect(useJobStore.getState().activeJobId).toBe('j_b');
    js.setJobCancelling('j_a', true);
    js.setJobResuming('j_a', true);
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_a', kind: 'cluster', progress: 1 });
    expect(useJobStore.getState().jobs['j_a']).toMatchObject({ isCancelling: false, isResuming: false });
    expect(useJobStore.getState().activeJobIds).toEqual(['j_b']);
    expect(useJobStore.getState().activeJobId).toBe('j_b');
    expect(useUIStore.getState().projectMetadata).toMatchObject({ hasPredictions: false, hasClusters: false });
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');

    js.handleJobEvent({ event_type: 'job.queued', job_id: 'j_a', kind: 'profile' });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_a', kind: 'profile', progress: 1 });
    expect(useJobStore.getState().recentJobIds.filter((id) => id === 'j_a')).toHaveLength(1);

    js.clearCompletedJobs();
    expect(useJobStore.getState().activeJobIds).toEqual(['j_b']);
    expect(useJobStore.getState().recentJobIds).toEqual(['j_cl_fail']);

    js.clearJobs();
    expect(useJobStore.getState().activeJobIds).toEqual([]);
    expect(useJobStore.getState().recentJobIds).toEqual([]);
  });
});

describe('useJobStore: empty hydrateJobs, done-status sync & watcher snap', () => {
  beforeEach(resetStores);
  afterEach(() => {
    document.body.innerHTML = '';
    vi.restoreAllMocks();
  });

  it('covers empty hydrateJobs, done-status progressStore sync, unrelated activeJobId guard, and watcher snap', async () => {
    useUIStore.getState().setSelectedProject('p_h2', {
      id: 'p_h2',
      name: 'H2',
      path: 'C:/h2',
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
    const js = useJobStore.getState();
    expect(js.hydrateJobs([])).toEqual([]);
    expect(useJobStore.getState().recentJobIds).toEqual([]);
    expect(useJobStore.getState().selectedJobId).toBeNull();

    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_done_h', kind: 'cluster', progress: 0.4 });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_term_keep', kind: 'profile', progress: 1 });
    js.selectJob('j_term_keep');
    useJobProgressStore
      .getState()
      .updateProgress({ jobId: 'j_done_h', progress: 0.4, status: 'running', message: 'Scoring' });

    js.hydrateJobs([
      { id: 'j_term_keep', kind: 'profile', status: 'completed', progress: 1, created_at: '2026-11-01T00:00:00Z' },
      {
        id: 'j_done_h',
        kind: 'cluster',
        status: 'done',
        progress: 1,
        error: 'ignored-on-done',
        created_at: '2026-11-01T00:00:01Z',
      },
    ]);
    expect(useJobStore.getState().recentJobIds).toContain('j_term_keep');
    expect(useJobStore.getState().selectedJobId).toBe('j_term_keep');
    expect(useJobProgressStore.getState()).toMatchObject({ status: 'done', progress: 1, message: 'Scoring' });
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');

    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_bg_done', kind: 'profile', progress: 0.3 });
    useJobProgressStore.getState().updateProgress({ jobId: 'j_other_active', progress: 0.5, status: 'running' });
    js.selectJob('j_term_keep');
    js.hydrateJobs([
      { id: 'j_bg_done', kind: 'profile', status: 'done', progress: 1, created_at: '2026-11-01T00:00:02Z' },
    ]);
    expect(useJobProgressStore.getState().activeJobId).toBe('j_other_active');
    expect(useJobStore.getState().selectedJobId).toBeNull();

    js.setFilter('completed');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id)).toContain('j_bg_done');
    js.handleJobEvent({
      event_type: 'job.failed',
      job_id: 'j_msg_snap',
      kind: 'train',
      error: null,
      message: 'msg-only',
    });
    const client = new ApiClient({
      port: 8001,
      token: 't',
      baseUrl: 'http://127.0.0.1:8001/api/v1',
      version: '0.1.0',
    });
    await expect(waitForJob(client, 'j_msg_snap')).rejects.toThrow('msg-only');
  });
});

function innerNode(node: HTMLElement): HTMLElement {
  return node;
}

describe('useJobStore: stage gating, eviction, activeJobId precedence & error watcher', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('preserves stale outputs, initializes job.step, clears done jobs, and resolves activeJobId precedence', async () => {
    useUIStore.getState().setSelectedProject('p_j3', {
      id: 'p_j3',
      name: 'J3',
      path: 'C:/j3',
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
    const js = useJobStore.getState();

    useUIStore.getState().setStageStatus('outputs', 'stale', 'Need cluster');
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_sf3', kind: 'score_full', progress: 1 });
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('stale');

    js.handleJobEvent({ event_type: 'job.step', job_id: 'j_step_new', kind: 'profile', progress: 0.2, step: 's1' });
    expect(useJobStore.getState().jobs['j_step_new']).toMatchObject({ isCancelling: false, isResuming: false });
    expect(useJobStore.getState().jobs['j_step_new']?.startedAt).not.toBeNull();

    useJobStore.setState((s) => ({
      jobs: { ...s.jobs, j_done_raw: { ...s.jobs['j_step_new']!, id: 'j_done_raw', status: 'done' } },
      activeJobId: 'j_done_raw',
      activeJobIds: ['j_done_raw'],
      recentJobIds: ['j_done_raw'],
    }));
    js.clearCompletedJobs();
    expect(useJobStore.getState().jobs['j_done_raw']).toBeUndefined();
    expect(useJobStore.getState().activeJobIds).toEqual([]);
    expect(useJobStore.getState().activeJobId).toBeNull();

    useUIStore.getState().updateProjectMetadata({ hasClusters: false });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_term3', kind: 'profile', progress: 1 });
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_fail_cl3', kind: 'cluster', progress: 0.3 });
    js.hydrateJobs([
      { id: 'j_term3', kind: 'profile', status: 'running', progress: 0.1, created_at: '2026-11-01T00:00:00Z' },
      {
        id: 'j_fail_cl3',
        kind: 'cluster',
        status: 'failed',
        progress: 0,
        error: 'boom',
        created_at: '2026-11-01T00:00:01Z',
      },
    ]);
    expect(useJobStore.getState().jobs['j_term3']?.status).toBe('completed');
    expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(false);

    for (let i = 0; i < 52; i += 1) {
      js.handleJobEvent({ event_type: 'job.done', job_id: `j_ev3_${i}`, kind: 'profile', progress: 1 });
    }
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_ev3_live', kind: 'profile', progress: 0.2 });
    js.selectJob('j_ev3_2');
    js.handleJobEvent({ event_type: 'engine.restarted' });
    expect(useJobStore.getState().jobs['j_ev3_2']).toBeUndefined();
    expect(useJobStore.getState().selectedJobId).toBeNull();

    js.clearJobs();
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'ja1', kind: 'profile' });
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'ja2', kind: 'profile' });
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'ja3', kind: 'profile' });
    expect(useJobStore.getState().activeJobId).toBe('ja1');
    js.handleJobEvent({ event_type: 'job.done', job_id: 'ja2', kind: 'profile', progress: 1 });
    expect(useJobStore.getState().activeJobId).toBe('ja1');
    js.handleJobEvent({ event_type: 'job.done', job_id: 'ja1', kind: 'profile', progress: 1 });
    expect(useJobStore.getState().activeJobId).toBe('ja3');
    useJobStore.setState({ activeJobId: 'ghost', activeJobIds: ['ja3'], recentJobIds: ['ja2'] });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'ja_extra', kind: 'profile', progress: 1 });
    expect(useJobStore.getState().activeJobId).toBe('ja3');

    useJobStore.setState((s) => ({
      jobs: {
        ...s.jobs,
        j_err_only: { ...s.jobs['ja2']!, id: 'j_err_only', status: 'failed', error: 'err-only', message: null },
      },
    }));
    const client = new ApiClient({
      port: 8001,
      token: 't',
      baseUrl: 'http://127.0.0.1:8001/api/v1',
      version: '0.1.0',
    });
    await expect(waitForJob(client, 'j_err_only')).rejects.toThrow('err-only');
  });
});

describe('useJobStore: hydrateJobs resumable terminal transitions (T8-01)', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('transitions resumed terminal jobs while blocking stale pre-cancel snapshots', () => {
    const js = useJobStore.getState();
    js.handleJobEvent({
      event_type: 'job.interrupted',
      job_id: 'j_res_q',
      kind: 'predict_full',
      message: 'Interrupted on crash',
      timestamp: '2026-11-01T00:00:05Z',
    });
    js.setJobResuming('j_res_q', true);

    js.handleJobEvent({
      event_type: 'job.failed',
      job_id: 'j_res_done',
      kind: 'cluster',
      error: 'Old OOM',
      timestamp: '2026-11-01T00:00:05Z',
    });

    js.handleJobEvent({
      event_type: 'job.started',
      job_id: 'j_stale_run',
      kind: 'profile',
      timestamp: '2026-11-01T00:00:01Z',
    });
    js.handleJobEvent({
      event_type: 'job.cancelled',
      job_id: 'j_stale_run',
      kind: 'profile',
      timestamp: '2026-11-01T00:00:05Z',
    });

    const terminated = js.hydrateJobs([
      { id: 'j_res_q', kind: 'predict_full', status: 'queued', progress: 0, created_at: '2026-11-01T00:00:00Z' },
      {
        id: 'j_res_done',
        kind: 'cluster',
        status: 'completed',
        progress: 1,
        created_at: '2026-11-01T00:00:00Z',
        finished_at: '2026-11-01T00:00:12Z',
      },
      {
        id: 'j_stale_run',
        kind: 'profile',
        status: 'running',
        progress: 0.4,
        created_at: '2026-11-01T00:00:00Z',
        started_at: '2026-11-01T00:00:01Z',
      },
    ]);

    expect(terminated).toEqual([{ id: 'j_res_done', kind: 'cluster', status: 'completed', error: null }]);
    expect(useJobStore.getState().jobs['j_res_q']).toMatchObject({
      status: 'queued',
      progress: 0,
      error: null,
      finishedAt: null,
      isResuming: false,
    });
    expect(useJobStore.getState().activeJobIds).toContain('j_res_q');
    expect(useJobStore.getState().recentJobIds).not.toContain('j_res_q');
    expect(useJobStore.getState().jobs['j_res_done']).toMatchObject({ status: 'completed', progress: 1, error: null });
    expect(useJobStore.getState().jobs['j_stale_run']?.status).toBe('cancelled');

    const term2 = js.hydrateJobs([
      {
        id: 'j_stale_run',
        kind: 'profile',
        status: 'running',
        progress: 0.3,
        created_at: '2026-11-01T00:00:00Z',
        started_at: '2026-11-01T00:00:15Z',
      },
    ]);
    expect(term2).toEqual([]);
    expect(useJobStore.getState().jobs['j_stale_run']?.status).toBe('running');
  });
});

describe('useJobStore: hydrateJobs resumable revival edges', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('revives resumable jobs for queued, done/completed, and isResuming transitions', () => {
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.failed', job_id: 'j_rev_q', kind: 'profile', timestamp: '2026-11-01T00:00:10Z' });
    js.handleJobEvent({ event_type: 'job.failed', job_id: 'j_rev_comp', kind: 'profile', timestamp: '2026-11-01T00:00:10Z' });
    js.handleJobEvent({ event_type: 'job.failed', job_id: 'j_rev_done', kind: 'profile', error: 'Old fail', timestamp: '2026-11-01T00:00:10Z' });
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_rev_res', kind: 'profile', timestamp: '2026-11-01T00:00:01Z' });
    js.handleJobEvent({ event_type: 'job.interrupted', job_id: 'j_rev_res', kind: 'profile', timestamp: '2026-11-01T00:00:10Z' });
    js.setJobResuming('j_rev_res', true);

    const terminated = js.hydrateJobs([
      { id: 'j_rev_q', kind: 'profile', status: 'queued', progress: 0, created_at: '2026-11-01T00:00:00Z', started_at: '2026-11-01T00:00:01Z' },
      { id: 'j_rev_comp', kind: 'profile', status: 'completed', progress: 1, created_at: '2026-11-01T00:00:00Z' },
      { id: 'j_rev_done', kind: 'profile', status: 'done', progress: 0.4, created_at: '2026-11-01T00:00:00Z', finished_at: '2026-11-01T00:00:05Z' },
      { id: 'j_rev_res', kind: 'profile', status: 'running', progress: 0.2, created_at: '2026-11-01T00:00:00Z', started_at: '2026-11-01T00:00:01Z' },
    ]);

    const jobs = useJobStore.getState().jobs;
    expect(jobs['j_rev_q']?.status).toBe('queued');
    expect(jobs['j_rev_comp']?.status).toBe('completed');
    expect(jobs['j_rev_done']).toMatchObject({ status: 'done', progress: 1, error: null });
    expect(terminated.find((t) => t.id === 'j_rev_done')?.error).toBeNull();
    expect(jobs['j_rev_res']?.status).toBe('running');
  });

  it('guards non-newer started_at/finished_at and revives newer terminal states preserving error', () => {
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_blk_diff_start', kind: 'profile', timestamp: '2026-11-01T00:00:01Z' });
    js.handleJobEvent({ event_type: 'job.cancelled', job_id: 'j_blk_diff_start', kind: 'profile', timestamp: '2026-11-01T00:00:10Z' });
    useJobStore.setState((s) => ({
      jobs: {
        ...s.jobs,
        j_blk_null_fin: {
          ...s.jobs['j_blk_diff_start']!,
          id: 'j_blk_null_fin',
          status: 'cancelled',
          startedAt: '2026-11-01T00:00:10Z',
          finishedAt: null,
        },
      },
    }));
    js.handleJobEvent({ event_type: 'job.failed', job_id: 'j_rev_term', kind: 'train', error: 'Old err', timestamp: '2026-11-01T00:00:05Z' });
    js.handleJobEvent({ event_type: 'job.failed', job_id: 'j_blk_nonterm_fin', kind: 'train', timestamp: '2026-11-01T00:00:05Z' });

    js.hydrateJobs([
      { id: 'j_blk_diff_start', kind: 'profile', status: 'running', progress: 0.2, created_at: '2026-11-01T00:00:00Z', started_at: '2026-11-01T00:00:05Z' },
      { id: 'j_blk_null_fin', kind: 'profile', status: 'running', progress: 0.2, created_at: '2026-11-01T00:00:00Z', started_at: '2026-11-01T00:00:10Z' },
      { id: 'j_rev_term', kind: 'train', status: 'interrupted', progress: 0.3, created_at: '2026-11-01T00:00:00Z', finished_at: '2026-11-01T00:00:15Z' },
      { id: 'j_blk_nonterm_fin', kind: 'train', status: 'running', progress: 0.3, created_at: '2026-11-01T00:00:00Z', started_at: '2026-11-01T00:00:01Z', finished_at: '2026-11-01T00:00:15Z' },
    ]);

    const jobs = useJobStore.getState().jobs;
    expect(jobs['j_blk_diff_start']?.status).toBe('cancelled');
    expect(jobs['j_blk_null_fin']?.status).toBe('cancelled');
    expect(jobs['j_rev_term']).toMatchObject({ status: 'interrupted', error: 'Old err' });
    expect(jobs['j_blk_nonterm_fin']?.status).toBe('failed');
  });
});

describe('useJobStore: hydrateJobs field retention & progressStore null-error guard', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('preserves currentStep, params, flags, default kind, and progress message when error is null', () => {
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'j_keep_flags', kind: 'predict', params: { k: 1 } });
    js.handleJobEvent({ event_type: 'job.step', job_id: 'j_keep_flags', progress: 0.3, step: 'score_chunk' });
    js.setJobCancelling('j_keep_flags', true);
    js.setJobResuming('j_keep_flags', true);

    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_null_err', kind: 'train', progress: 0.4 });
    useJobProgressStore.getState().updateProgress({
      jobId: 'j_null_err',
      progress: 0.4,
      status: 'running',
      message: 'Working...',
    });

    js.hydrateJobs([
      { id: 'j_empty_kind', kind: '', status: 'queued', progress: 0, params: { n: 2 }, created_at: '2026-11-01T00:00:00Z' },
      { id: 'j_keep_flags', kind: 'predict', status: 'running', progress: 0.5, created_at: '2026-11-01T00:00:00Z' },
      { id: 'j_null_err', kind: 'train', status: 'failed', progress: 0.4, error: null, created_at: '2026-11-01T00:00:00Z' },
    ]);

    const jobs = useJobStore.getState().jobs;
    expect(jobs['j_empty_kind']).toMatchObject({ kind: 'task', params: { n: 2 } });
    expect(jobs['j_keep_flags']).toMatchObject({
      currentStep: 'score_chunk',
      params: { k: 1 },
      isCancelling: true,
      isResuming: true,
    });
    expect(useJobProgressStore.getState()).toMatchObject({ status: 'failed', message: 'Working...' });

    js.hydrateJobs([
      { id: 'j_keep_flags', kind: 'predict', status: 'failed', progress: 0.5, created_at: '2026-11-01T00:00:00Z' },
    ]);
    expect(useJobStore.getState().jobs['j_keep_flags']).toMatchObject({
      status: 'failed',
      isCancelling: false,
      isResuming: false,
    });
  });
});
