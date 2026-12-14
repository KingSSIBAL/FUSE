// @vitest-environment node
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { useJobProgressStore } from './useJobProgressStore';

const T0 = new Date('2026-11-01T00:00:00.000Z');

function progress(): ReturnType<typeof useJobProgressStore.getState> {
  return useJobProgressStore.getState();
}

describe('useJobProgressStore resetProgress & monotonic lastUpdated', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(T0);
    useJobProgressStore.getState().resetProgress();
  });
  afterEach(() => {
    useJobProgressStore.getState().resetProgress();
    vi.useRealTimers();
  });

  it('resetProgress restores INITIAL state and cancels a pending coalesced update', () => {
    progress().updateProgress({ jobId: 'j_reset', progress: 0.4, status: 'running', message: 'Scoring' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j_reset', progress: 0.6, status: 'running' });
    expect(progress().percentage).toBe(40);

    progress().resetProgress();
    expect(progress()).toMatchObject({
      activeJobId: null,
      progress: 0,
      percentage: 0,
      status: 'idle',
      message: null,
      lastUpdated: 0,
    });

    vi.advanceTimersByTime(500);
    expect(progress().activeJobId).toBeNull();
    expect(progress().percentage).toBe(0);
  });

  it('strictly increases lastUpdated even when two writes share the same wall-clock millisecond', () => {
    progress().setStatus('queued');
    const first = progress().lastUpdated;
    expect(first).toBe(T0.getTime());
    progress().setStatus('queued');
    expect(progress().lastUpdated).toBe(first + 1);
  });
});

describe('useJobProgressStore coalescing bypass, field merging & pending-timer cancellation', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(T0);
    useJobProgressStore.getState().resetProgress();
  });
  afterEach(() => {
    useJobProgressStore.getState().resetProgress();
    vi.useRealTimers();
  });

  it('applies status=done immediately (even below 100%) and cancels any pending running update', () => {
    progress().updateProgress({ jobId: 'j_done', progress: 0.1, status: 'running' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j_done', progress: 0.3, status: 'running' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j_done', progress: 0.4, status: 'done' });
    expect(progress()).toMatchObject({ status: 'done', activeJobId: null, percentage: 40 });

    vi.advanceTimersByTime(500);
    expect(progress()).toMatchObject({ status: 'done', activeJobId: null, percentage: 40 });
  });

  it('applies an update immediately when exactly 250 ms have elapsed since the last emission', () => {
    progress().updateProgress({ jobId: 'j_edge', progress: 0.1, status: 'running' });
    vi.advanceTimersByTime(250);
    progress().updateProgress({ jobId: 'j_edge', progress: 0.5, status: 'running' });
    expect(progress().percentage).toBe(50);
  });

  it('drops a stale pending update when a later write lands after the 250 ms window', () => {
    progress().updateProgress({ jobId: 'j_jump', progress: 0.1, status: 'running' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j_jump', progress: 0.2, status: 'running' });
    vi.setSystemTime(T0.getTime() + 300);
    progress().updateProgress({ jobId: 'j_jump', progress: 0.6, status: 'running' });
    expect(progress().percentage).toBe(60);

    vi.advanceTimersByTime(500);
    expect(progress().percentage).toBe(60);
  });

  it('merges defined optional fields and monotonic progress across bursty updates within the 250 ms window', () => {
    progress().updateProgress({ jobId: 'j_burst', progress: 0.1, status: 'running', step: 'init', message: 'Starting' });
    vi.advanceTimersByTime(40);
    progress().updateProgress({
      jobId: 'j_burst',
      progress: 0.55,
      status: 'running',
      step: 'block_slice',
      message: 'Blocking slice 2',
      eta_s: 14,
      unitsDone: 2,
      unitsTotal: 4,
    });
    vi.advanceTimersByTime(40);
    progress().updateProgress({
      jobId: 'j_burst',
      progress: 0.3,
      status: 'running',
      step: undefined,
      message: undefined,
      eta_s: undefined,
      unitsDone: undefined,
      unitsTotal: undefined,
    });

    vi.advanceTimersByTime(200);
    expect(progress()).toMatchObject({
      activeJobId: 'j_burst',
      progress: 0.55,
      percentage: 55,
      step: 'block_slice',
      message: 'Blocking slice 2',
      eta_s: 14,
      unitsDone: 2,
      unitsTotal: 4,
      status: 'running',
    });

    vi.advanceTimersByTime(30);
    progress().updateProgress({ jobId: 'j_burst', progress: 0.6, status: 'running', step: 'score_chunk' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j_burst', progress: 0, status: 'failed', message: 'Disk full', step: undefined });
    expect(progress()).toMatchObject({
      activeJobId: null,
      progress: 0,
      status: 'failed',
      step: 'score_chunk',
      message: 'Disk full',
    });
  });
});

describe('useJobProgressStore setStatus pending handling & activeJobId retention', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(T0);
    useJobProgressStore.getState().resetProgress();
  });
  afterEach(() => {
    useJobProgressStore.getState().resetProgress();
    vi.useRealTimers();
  });

  it('keeps the pending update alive on setStatus(running)', () => {
    progress().updateProgress({ jobId: 'j_keep', progress: 0.1, status: 'running' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j_keep', progress: 0.7, status: 'running' });
    progress().setStatus('running');
    vi.advanceTimersByTime(300);
    expect(progress().percentage).toBe(70);
  });

  it('cancels the pending update on setStatus(done)', () => {
    progress().updateProgress({ jobId: 'j_stop', progress: 0.1, status: 'running' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j_stop', progress: 0.7, status: 'running' });
    progress().setStatus('done');
    vi.advanceTimersByTime(300);
    expect(progress()).toMatchObject({ status: 'done', activeJobId: null, percentage: 10 });
  });

  it('retains activeJobId and ETA on non-terminal setStatus(queued)', () => {
    progress().updateProgress({ jobId: 'j_q', progress: 0.4, status: 'running', eta_s: 5, unitsDone: 2, unitsTotal: 4 });
    progress().setStatus('queued');
    expect(progress()).toMatchObject({ status: 'queued', activeJobId: 'j_q', eta_s: 5, unitsDone: 2, unitsTotal: 4 });
  });
});

describe('useJobProgressStore timer cleanup & mergePending overwrite semantics', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(T0);
    useJobProgressStore.getState().resetProgress();
  });
  afterEach(() => {
    useJobProgressStore.getState().resetProgress();
    vi.useRealTimers();
  });

  it('cancels active coalescing timer on clearPending and does not overwrite timer in same window', () => {
    progress().updateProgress({ jobId: 'j1', progress: 0.1, status: 'running' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j1', progress: 0.2, status: 'running' });
    expect(vi.getTimerCount()).toBe(1);
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j1', progress: 0.3, status: 'done' });
    expect(vi.getTimerCount()).toBe(0);

    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j2', progress: 0.4, status: 'running' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j2', progress: 0.8, status: 'running' });
    progress().updateProgress({ jobId: 'j2', progress: 0.85, status: 'running' });
    expect(vi.getTimerCount()).toBe(1);

    vi.advanceTimersByTime(220);
    expect(progress().percentage).toBe(40);
    vi.advanceTimersByTime(20);
    expect(progress().percentage).toBe(85);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('keeps lower progress for done/queued and overwrites defined telemetry across two pending updates', () => {
    progress().updateProgress({ jobId: 'j_keep_done', progress: 0.1, status: 'running' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j_keep_done', progress: 0.6, status: 'running' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({ jobId: 'j_keep_done', progress: 0.4, status: 'done' });
    expect(progress()).toMatchObject({ status: 'done', percentage: 40 });

    progress().updateProgress({ jobId: 'j_keep_q', progress: 0.1, status: 'running' });
    vi.advanceTimersByTime(10);
    progress().updateProgress({
      jobId: 'j_keep_q',
      progress: 0.6,
      status: 'running',
      eta_s: 100,
      step: 's1',
      unitsDone: 1,
      unitsTotal: 10,
    });
    vi.advanceTimersByTime(10);
    progress().updateProgress({
      jobId: 'j_keep_q',
      progress: 0.1,
      status: 'queued',
      eta_s: 50,
      step: 's2',
      unitsDone: 4,
      unitsTotal: 20,
    });
    vi.advanceTimersByTime(250);
    expect(progress()).toMatchObject({
      status: 'queued',
      percentage: 10,
      eta_s: 50,
      step: 's2',
      unitsDone: 4,
      unitsTotal: 20,
    });
  });
});
