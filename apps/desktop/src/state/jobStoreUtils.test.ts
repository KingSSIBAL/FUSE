// @vitest-environment node
import { describe, it, expect, beforeEach } from 'vitest';
import {
  isNewerTs,
  nextJobItem,
  restoreBarFocus,
  selectFilteredJobs,
  INITIAL_JOB_STATE,
  type JobItemState,
  type JobStoreState,
} from './jobStoreUtils';
import { useUIStore } from './useUIStore';

function makeJob(overrides: Partial<JobItemState>): JobItemState {
  return {
    id: 'j1',
    kind: 'profile',
    status: 'queued',
    progress: 0,
    currentStep: null,
    step: null,
    message: null,
    error: null,
    eta_s: null,
    createdAt: '2026-11-01T00:00:00Z',
    startedAt: null,
    finishedAt: null,
    ...overrides,
  };
}

describe('jobStoreUtils: isNewerTs comparisons & fallbacks', () => {
  it('handles nullish/empty inputs and timezone-aware timestamp comparisons', () => {
    expect(isNewerTs(null, '2026-11-01T00:00:00Z')).toBe(false);
    expect(isNewerTs(undefined, '2026-11-01T00:00:00Z')).toBe(false);
    expect(isNewerTs('', '2026-11-01T00:00:00Z')).toBe(false);
    expect(isNewerTs(null, null)).toBe(false);

    expect(isNewerTs('2026-11-01T00:00:00Z', null)).toBe(true);
    expect(isNewerTs('2026-11-01T00:00:00Z', undefined)).toBe(true);
    expect(isNewerTs('2026-11-01T00:00:00Z', '')).toBe(true);

    expect(isNewerTs('2026-11-01T01:00:00+02:00', '2026-11-01T00:00:00Z')).toBe(false);
    expect(isNewerTs('2026-11-01T00:00:00-02:00', '2026-11-01T01:00:00Z')).toBe(true);
    expect(isNewerTs('2026-11-01T00:00:00Z', '2026-11-01T00:00:05Z')).toBe(false);
    expect(isNewerTs('2026-11-01T00:00:05Z', '2026-11-01T00:00:05Z')).toBe(false);
  });

  it('falls back to lexicographical ordering when one or both timestamps are unparseable', () => {
    expect(isNewerTs('z-invalid', '2026-11-01T00:00:00Z')).toBe(true);
    expect(isNewerTs('t2', 't1')).toBe(true);
    expect(isNewerTs('t1', 't2')).toBe(false);
    expect(isNewerTs('t1', 't1')).toBe(false);
  });
});

describe('jobStoreUtils: nextJobItem, restoreBarFocus & selectFilteredJobs', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
  });

  it('preserves existing rowsOut when incoming event carries explicit null rows_out', () => {
    const existing = makeJob({ id: 'j_rows', status: 'running', rowsOut: 500 });
    const next = nextJobItem(
      existing,
      { event_type: 'job.step', job_id: 'j_rows', progress: 0.5, rows_out: null },
      '2026-11-01T00:00:05Z',
    );
    expect(next?.rowsOut).toBe(500);
  });

  it('returns safely from restoreBarFocus in non-DOM environments', () => {
    expect(typeof document).toBe('undefined');
    expect(() => restoreBarFocus()).not.toThrow();
  });

  it('includes both running and queued jobs for the running filter', () => {
    const state: JobStoreState = {
      ...INITIAL_JOB_STATE,
      activeFilter: 'running',
      activeJobIds: ['j_run', 'j_queue'],
      recentJobIds: ['j_done'],
      jobs: {
        j_run: makeJob({ id: 'j_run', status: 'running' }),
        j_queue: makeJob({ id: 'j_queue', status: 'queued' }),
        j_done: makeJob({ id: 'j_done', status: 'completed' }),
      },
    };
    expect(selectFilteredJobs(state).map((j) => j.id)).toEqual(['j_run', 'j_queue']);
  });
});
