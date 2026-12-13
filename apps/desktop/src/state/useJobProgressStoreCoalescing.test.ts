// @vitest-environment node
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import fc from 'fast-check';
import { useJobProgressStore } from './useJobProgressStore';
import { useJobStore } from './useJobStore';
import { useReviewStore } from './useReviewStore';
import { useUIStore } from './useUIStore';

function resetStores(): void {
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useReviewStore.getState().resetReviewStore();
}

describe('useJobProgressStore: 4 Hz (250 ms) progress coalescing & isolation (P-18)', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.useRealTimers();
  });

  it('isolates 4 Hz (250 ms) progress updates without mutating useUIStore and supports string status overload', () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-11-01T12:00:00.000Z'));

    let uiRenderCount = 0;
    const unsubUI = useUIStore.subscribe(() => {
      uiRenderCount += 1;
    });

    const prog = useJobProgressStore.getState();
    prog.updateProgress({ jobId: 'job_1', progress: 0.2, status: 'running', step: 'score_chunk' });
    expect(useJobProgressStore.getState().percentage).toBe(20);

    vi.advanceTimersByTime(60);
    prog.updateProgress({ jobId: 'job_1', progress: 0.4, status: 'running' });
    prog.updateProgress({ jobId: 'job_1', progress: 0.75, status: 'running' });
    expect(useJobProgressStore.getState().percentage).toBe(20);

    vi.advanceTimersByTime(190);
    expect(useJobProgressStore.getState().percentage).toBe(75);

    prog.updateProgress('running', 0.85, 9, 'cluster');
    vi.advanceTimersByTime(250);
    expect(useJobProgressStore.getState().percentage).toBe(85);
    expect(useJobProgressStore.getState().eta_s).toBe(9);
    expect(useJobProgressStore.getState().step).toBe('cluster');

    prog.setStatus('done');
    expect(useJobProgressStore.getState().status).toBe('done');
    expect(useJobProgressStore.getState().activeJobId).toBeNull();
    expect(useJobProgressStore.getState().eta_s).toBeNull();

    prog.updateProgress({ jobId: 'job_2', progress: 0.5, status: 'running', eta_s: 10, unitsDone: 1, unitsTotal: 2 });
    prog.setStatus('failed');
    expect(useJobProgressStore.getState()).toMatchObject({
      status: 'failed',
      activeJobId: null,
      progress: 0,
      percentage: 0,
      eta_s: null,
      unitsDone: null,
      unitsTotal: null,
    });
    expect(uiRenderCount).toBe(0);
    unsubUI();
  });
});

describe('useJobProgressStore: terminal status cleanup & cross-job isolation', () => {
  beforeEach(resetStores);

  it('clears unitsDone/unitsTotal on done/failed/cancelled and prevents cross-job telemetry leak', () => {
    const prog = useJobProgressStore.getState();

    prog.updateProgress({
      jobId: 'job_prev',
      progress: 0.5,
      eta_s: 42,
      message: 'Scoring chunk 1',
      step: 'score_chunk',
      unitsDone: 5,
      unitsTotal: 10,
      status: 'running',
    });
    prog.updateProgress({ jobId: 'job_prev', progress: 0.8, status: 'running' });
    expect(useJobProgressStore.getState()).toMatchObject({
      activeJobId: 'job_prev',
      eta_s: 42,
      message: 'Scoring chunk 1',
      step: 'score_chunk',
      unitsDone: 5,
      unitsTotal: 10,
    });

    prog.updateProgress({ jobId: 'job_prev', progress: 1, status: 'done' });
    expect(useJobProgressStore.getState()).toMatchObject({
      activeJobId: null,
      status: 'done',
      eta_s: null,
      unitsDone: null,
      unitsTotal: null,
    });

    prog.updateProgress({ jobId: 'job_next', progress: 0.1, status: 'running' });
    expect(useJobProgressStore.getState()).toMatchObject({
      activeJobId: 'job_next',
      status: 'running',
      eta_s: null,
      message: null,
      step: null,
      unitsDone: null,
      unitsTotal: null,
    });

    prog.updateProgress({
      jobId: 'job_next',
      progress: 0.4,
      message: 'Working',
      step: 'cluster',
      unitsDone: 2,
      unitsTotal: 5,
      status: 'running',
    });
    prog.updateProgress({ jobId: 'job_next', progress: 0, status: 'failed' });
    expect(useJobProgressStore.getState()).toMatchObject({
      activeJobId: null,
      status: 'failed',
      unitsDone: null,
      unitsTotal: null,
    });

    prog.updateProgress({ jobId: 'job_after_fail', progress: 0.2, status: 'queued' });
    expect(useJobProgressStore.getState()).toMatchObject({
      activeJobId: 'job_after_fail',
      status: 'queued',
      eta_s: null,
      message: null,
      step: null,
      unitsDone: null,
      unitsTotal: null,
    });

    prog.updateProgress({ jobId: 'job_after_fail', progress: 1.0, status: 'running' });
    expect(useJobProgressStore.getState().percentage).toBe(100);

    prog.updateProgress({ jobId: 'job_nan', progress: Number.NaN, message: 'Kept', step: 's1', status: 'running' });
    expect(useJobProgressStore.getState().progress).toBe(0);
    prog.updateProgress({ jobId: 'job_nan', progress: 0.5, status: 'cancelled' });
    expect(useJobProgressStore.getState()).toMatchObject({
      status: 'cancelled',
      activeJobId: null,
      message: 'Kept',
      step: 's1',
    });

    prog.updateProgress({ jobId: 'job_int', progress: 0.5, message: 'IntMsg', step: 's2', status: 'running' });
    prog.updateProgress({ jobId: 'job_other_bad', progress: 0.3, status: 'interrupted' });
    expect(useJobProgressStore.getState()).toMatchObject({
      status: 'interrupted',
      activeJobId: null,
      message: null,
      step: null,
    });

    prog.updateProgress('queued');
    expect(useJobProgressStore.getState()).toMatchObject({ activeJobId: 'active', status: 'queued', progress: 0 });
    prog.setStatus('cancelled');
    expect(useJobProgressStore.getState()).toMatchObject({ status: 'cancelled', activeJobId: null });
    prog.setStatus('interrupted');
    expect(useJobProgressStore.getState()).toMatchObject({ status: 'interrupted', activeJobId: null });
  });
});

describe('useJobProgressStore: fast-check 4 Hz emission bound property', () => {
  beforeEach(() => {
    useJobProgressStore.getState().resetProgress();
    useUIStore.getState().resetUIStore();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('property: 4 Hz coalescing strictly bounds store emissions to <= floor(totalMs / 250) + 2', () => {
    vi.useFakeTimers();

    const stepArb = fc.array(
      fc.record({
        dtMs: fc.integer({ min: 0, max: 350 }),
        progress: fc.double({ min: -1.5, max: 0.99, noDefaultInfinity: false }),
      }),
      { minLength: 1, maxLength: 30 },
    );

    fc.assert(
      fc.property(stepArb, (events) => {
        useJobProgressStore.getState().resetProgress();
        vi.setSystemTime(new Date('2026-11-01T00:00:00.000Z'));

        let emissions = 0;
        let prevUpdated = 0;
        let uiMutations = 0;
        const unsubProg = useJobProgressStore.subscribe((state) => {
          emissions += 1;
          expect(state.lastUpdated).toBeGreaterThan(prevUpdated);
          prevUpdated = state.lastUpdated;
          expect(state.progress).toBeGreaterThanOrEqual(0);
          expect(state.progress).toBeLessThanOrEqual(1);
          expect(state.percentage).toBe(Math.round(state.progress * 100));
        });
        const unsubUI = useUIStore.subscribe(() => {
          uiMutations += 1;
        });

        let totalElapsedMs = 0;
        for (const ev of events) {
          if (ev.dtMs > 0) {
            vi.advanceTimersByTime(ev.dtMs);
            totalElapsedMs += ev.dtMs;
          }
          useJobProgressStore.getState().updateProgress({
            jobId: 'job_prop_4hz',
            progress: ev.progress,
            status: 'running',
          });
        }

        vi.advanceTimersByTime(250);
        totalElapsedMs += 250;

        unsubProg();
        unsubUI();
        expect(uiMutations).toBe(0);
        expect(emissions).toBeLessThanOrEqual(Math.floor(totalElapsedMs / 250) + 2);
      }),
      { numRuns: 200 },
    );
  });
});
