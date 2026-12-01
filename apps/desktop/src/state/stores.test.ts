import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { QueryClient } from '@tanstack/react-query';
import fc from 'fast-check';
import { queryKeys } from '@/api/queryKeys';
import { server } from '@/test/setup';
import { buildJobResponse, getGetJobApiV1JobsJobIdGetMockHandler } from '@/test/mswTyped';
import { markDownstreamStale, getRegisteredProjectId } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from './useJobProgressStore';
import { useUIStore, clampSeed, persistLinkModeChange, persistSeedChange } from './useUIStore';
import { useJobStore, selectRunningCount, selectQueuedCount, selectFilteredJobs } from './useJobStore';
import {
  useReviewStore,
  isHoldoutRound,
  resolveRoundStabilization,
  generatePairKey,
  formatTicketRecordId,
  isSamePair,
  derivePairsFromRecordIds,
} from './useReviewStore';

function resetStores(): void {
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useReviewStore.getState().resetReviewStore();
}

describe('useUIStore: themePreference ("Follow Windows") & fitToScreenZoom adaptation', () => {
  beforeEach(resetStores);

  it('resolves system theme via matchMedia, reacts to OS scheme changes, and stops listening when overridden', () => {
    const schemeListeners: Array<(ev: MediaQueryListEvent) => void> = [];
    let systemDark = true;
    const origMatchMedia = window.matchMedia;
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: query === '(prefers-color-scheme: dark)' ? systemDark : false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: (_type: string, cb: (ev: MediaQueryListEvent) => void) => {
        if (query === '(prefers-color-scheme: dark)') schemeListeners.push(cb);
      },
      removeEventListener: (_type: string, cb: (ev: MediaQueryListEvent) => void) => {
        if (query !== '(prefers-color-scheme: dark)') return;
        const idx = schemeListeners.indexOf(cb);
        if (idx >= 0) schemeListeners.splice(idx, 1);
      },
      dispatchEvent: vi.fn(),
    }));

    try {
      useUIStore.getState().setTheme('system');
      expect(useUIStore.getState().themePreference).toBe('system');
      expect(useUIStore.getState().theme).toBe('dark');
      expect(localStorage.getItem('fuse_theme')).toBe('system');

      systemDark = false;
      schemeListeners[0]?.({ matches: false } as MediaQueryListEvent);
      expect(useUIStore.getState().theme).toBe('light');
      expect(useUIStore.getState().themePreference).toBe('system');

      useUIStore.getState().setThemePreference('system');
      useUIStore.getState().resetUIStore();
      expect(useUIStore.getState().themePreference).toBe('system');

      useUIStore.getState().setTheme('dark');
      expect(useUIStore.getState().themePreference).toBe('dark');
      expect(useUIStore.getState().theme).toBe('dark');
      expect(schemeListeners).toHaveLength(0);
    } finally {
      window.matchMedia = origMatchMedia;
    }
  });

  it('auto-applies 0.85 fitToScreenZoom on 1366x768 @ 125% displays with one-time notice and opt-out persistence', () => {
    const origScreen = Object.getOwnPropertyDescriptor(window, 'screen');
    const origDpr = Object.getOwnPropertyDescriptor(window, 'devicePixelRatio');
    const origInnerW = Object.getOwnPropertyDescriptor(window, 'innerWidth');

    Object.defineProperty(window, 'screen', { value: { width: 1366, height: 768 }, configurable: true });
    Object.defineProperty(window, 'devicePixelRatio', { value: 1.25, configurable: true });
    Object.defineProperty(window, 'innerWidth', { value: 1093, configurable: true });

    try {
      useUIStore.getState().hydrateDisplayPreferences();
      expect(useUIStore.getState().fitToScreenZoom).toBe(true);
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(true);
      expect(document.documentElement.style.zoom).toBe('0.85');

      useUIStore.getState().dismissFitToScreenNotice();
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(false);
      expect(localStorage.getItem('fuse_fit_zoom_notice_dismissed')).toBe('true');

      useUIStore.getState().hydrateDisplayPreferences();
      expect(useUIStore.getState().fitToScreenZoom).toBe(true);
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(false);

      useUIStore.getState().setFitToScreenZoom(false);
      expect(useUIStore.getState().fitToScreenZoom).toBe(false);
      expect(document.documentElement.style.zoom).toBe('');
      expect(localStorage.getItem('fuse_fit_to_screen_zoom')).toBe('false');

      useUIStore.getState().hydrateDisplayPreferences();
      expect(useUIStore.getState().fitToScreenZoom).toBe(false);
    } finally {
      if (origScreen) Object.defineProperty(window, 'screen', origScreen);
      if (origDpr) Object.defineProperty(window, 'devicePixelRatio', origDpr);
      if (origInnerW) Object.defineProperty(window, 'innerWidth', origInnerW);
      document.documentElement.style.zoom = '';
    }
  });
});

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
    expect(useJobProgressStore.getState()).toMatchObject({ status: 'cancelled', activeJobId: null, message: 'Kept', step: 's1' });

    prog.updateProgress({ jobId: 'job_int', progress: 0.5, message: 'IntMsg', step: 's2', status: 'running' });
    prog.updateProgress({ jobId: 'job_other_bad', progress: 0.3, status: 'interrupted' });
    expect(useJobProgressStore.getState()).toMatchObject({ status: 'interrupted', activeJobId: null, message: null, step: null });

    prog.updateProgress('queued');
    expect(useJobProgressStore.getState()).toMatchObject({ activeJobId: 'active', status: 'queued', progress: 0 });
    prog.setStatus('cancelled');
    expect(useJobProgressStore.getState()).toMatchObject({ status: 'cancelled', activeJobId: null });
    prog.setStatus('interrupted');
    expect(useJobProgressStore.getState()).toMatchObject({ status: 'interrupted', activeJobId: null });
  });
});

describe('useJobProgressStore: fast-check 4 Hz emission bound property', () => {
  beforeEach(resetStores);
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

describe('useUIStore: staleness propagation, project scoping & next-step guidance', () => {
  beforeEach(resetStores);

  it('propagates markDownstreamStale across unlocked stages and guards locked stages', async () => {
    const ui = useUIStore.getState();
    ui.setSelectedProject('proj_1', {
      id: 'proj_1',
      name: 'Demo',
      path: 'C:/proj_1',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 5,
    });

    expect(useUIStore.getState().isStageUnlocked('outputs')).toBe(true);
    markDownstreamStale('blocking', 'Blocking rules modified');
    const afterBlocking = useUIStore.getState().stageStatuses;
    expect(afterBlocking.matching.status).toBe('stale');
    expect(afterBlocking.matching.origin).toBe('blocking');
    expect(afterBlocking.review.status).toBe('stale');
    expect(afterBlocking.outputs.status).toBe('stale');

    useUIStore.getState().setManualThresholdProject('proj_1');
    expect(useUIStore.getState().manualThresholdProject).toBe('proj_1');
    useUIStore.getState().updateProjectMetadata({ activeModelVersion: 2 });
    expect(useUIStore.getState().manualThresholdProject).toBeNull();
    useUIStore.getState().setManualThresholdProject('proj_1');
    useUIStore.getState().updateProjectMetadata({ isModelApplied: false });
    expect(useUIStore.getState().manualThresholdProject).toBe('proj_1');
    useUIStore.getState().updateProjectMetadata({ isModelApplied: true });
    expect(useUIStore.getState().manualThresholdProject).toBeNull();

    useUIStore.getState().setStageStatus('matching', 'done');
    useUIStore.getState().setStageStatus('review', 'done');
    useUIStore.getState().setStageStatus('outputs', 'done');
    markDownstreamStale('train', 'Trained new EM parameters');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('stale');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('stale');

    ui.setSelectedProject('proj_locked', {
      id: 'proj_locked',
      name: 'Locked',
      path: 'C:/proj_locked',
      linkMode: 'dedupe_only',
      activeModelVersion: null,
      isModelApplied: false,
      hasSources: true,
      isProfiled: false,
      isNormalized: false,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });
    expect(ui.setActiveStage('outputs')).toBe(false);
    markDownstreamStale('blocking', 'edited');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('locked');

    const putSpy = vi.fn(async () => ({}));
    await persistLinkModeChange({ put: putSpy } as never, 'dedupe_only');
    expect(putSpy).not.toHaveBeenCalled();

    useUIStore.getState().updateProjectMetadata({ isNormalized: true });
    await persistLinkModeChange(null, 'link_only');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('locked');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');
  });
});

describe('useUIStore: project switching & focus mode resets', () => {
  beforeEach(resetStores);

  it('resets focus mode, pendingAction, and activeSubStep on project switch and namespaces column cache', () => {
    const ui = useUIStore.getState();
    expect(getRegisteredProjectId()).toBeNull();
    ui.toggleTheme();
    expect(useUIStore.getState().theme).toBe('dark');
    ui.toggleTheme();
    expect(useUIStore.getState().theme).toBe('light');
    ui.toggleSidebar();
    expect(useUIStore.getState().sidebarCollapsed).toBe(true);
    ui.setSidebarCollapsed(true);
    expect(useUIStore.getState().sidebarCollapsed).toBe(true);

    ui.setSelectedProject('proj_a', {
      id: 'proj_a',
      name: 'A',
      path: 'C:/a',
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
    expect(getRegisteredProjectId()).toBe('proj_a');
    ui.setActiveStage('review', 'rounds');
    ui.setFocusMode(true);
    ui.setPendingAction('predict');

    ui.setSelectedProject('proj_a', {
      id: 'proj_a',
      name: 'A renamed',
      path: 'C:/a',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 1,
    });
    expect(useUIStore.getState().isFocusMode).toBe(true);
    expect(useUIStore.getState().pendingAction).toBe('predict');
    expect(useUIStore.getState().activeSubStep.review).toBe('rounds');

    ui.setActiveStage('matching');
    expect(useUIStore.getState().isFocusMode).toBe(false);

    ui.setSelectedProject('proj_b');
    expect(useUIStore.getState().pendingAction).toBeNull();
    expect(useUIStore.getState().activeSubStep).toEqual({
      projects: 'list',
      ingest: 'sources',
      matching: 'blocking',
      review: 'queue',
      outputs: 'clusters',
    });

    ui.setSelectedProject(null);
    expect(getRegisteredProjectId()).toBeNull();
    expect(useUIStore.getState().getNextStepGuidance()).toBeNull();
  });
});

describe('useUIStore: persistLinkModeChange sequencing & getNextStepGuidance', () => {
  beforeEach(resetStores);

  it('skips persistLinkModeChange rollback on superseded sequence and walks getNextStepGuidance progression', async () => {
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('ok');
    const errSpy = vi.spyOn(showToast, 'error').mockReturnValue('err');
    const meta = {
      id: 'p_a',
      name: 'A',
      path: 'C:/a',
      linkMode: 'dedupe_only' as const,
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: false,
      isProfiled: false,
      isNormalized: false,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    };
    const ui = useUIStore.getState();
    ui.setSelectedProject('p_a', meta);
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Import Source');
    ui.updateProjectMetadata({ hasSources: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Profile Columns');
    ui.updateProjectMetadata({ isProfiled: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Configure Normalization');
    ui.updateProjectMetadata({ isNormalized: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Train Model');
    ui.updateProjectMetadata({ hasModel: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Predict & Cluster');
    ui.updateProjectMetadata({ hasPredictions: true, hasClusters: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Start Review Round');
    markDownstreamStale('train', 'Model trained — re-run Predict & Cluster to update clusters.');
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Predict & Cluster');
    ui.setStageStatus('outputs', 'ready');
    ui.updateProjectMetadata({ labelCount: 3, isModelApplied: false });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Apply Model');
    ui.updateProjectMetadata({ isModelApplied: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Export Results');

    let rej1!: (e: Error) => void;
    let rej3!: (e: Error) => void;
    const p1 = persistLinkModeChange({ put: () => new Promise((_, r) => { rej1 = r; }) } as never, 'link_only');
    await persistLinkModeChange({ put: async () => ({}) } as never, 'link_and_dedupe');
    rej1(new Error('superseded'));
    await p1;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_and_dedupe');
    expect(errSpy).not.toHaveBeenCalled();
    expect(okSpy).toHaveBeenCalledTimes(1);

    const p3 = persistLinkModeChange({ put: () => new Promise((_, r) => { rej3 = r; }) } as never, 'dedupe_only');
    ui.setSelectedProject('p_b', { ...meta, id: 'p_b', hasSources: true, isProfiled: true, isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, linkMode: 'link_only' });
    rej3(new Error('switched'));
    await p3;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');

    await persistLinkModeChange({ put: async () => { throw new Error('boom'); } } as never, 'dedupe_only');
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');
    expect(errSpy).toHaveBeenCalledWith('Failed to update link mode: boom');
    okSpy.mockRestore();
    errSpy.mockRestore();
  });
});

describe('useUIStore: clampSeed & persistSeedChange sequencing, invalidation & rollback', () => {
  beforeEach(resetStores);

  it('clamps seeds, marks unlocked downstream stages stale, invalidates config query, guards races, and rolls back on failure', async () => {
    expect(clampSeed(42.9)).toBe(42);
    expect(clampSeed(-15)).toBe(0);
    expect(clampSeed(3_000_000_000)).toBe(2147483647);
    expect(clampSeed(Number.NaN)).toBe(42);
    expect(clampSeed(Number.POSITIVE_INFINITY)).toBe(42);

    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('ok');
    const errSpy = vi.spyOn(showToast, 'error').mockReturnValue('err');
    const ui = useUIStore.getState();
    ui.setSelectedProject('p_default_meta');
    expect(useUIStore.getState().projectMetadata?.seed).toBe(42);

    const noopPut = vi.fn(async () => ({}));
    await persistSeedChange({ put: noopPut } as never, 42.7);
    expect(noopPut).not.toHaveBeenCalled();

    ui.setSelectedProject('p_seed', {
      id: 'p_seed',
      name: 'Seed Workspace',
      path: 'C:/seed',
      linkMode: 'dedupe_only',
      seed: 42,
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: false,
      labelCount: 0,
    });

    const qc = new QueryClient();
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const putPayloads: Array<Record<string, unknown>> = [];
    await persistSeedChange(
      {
        put: async (_url: string, body: Record<string, unknown>) => {
          putPayloads.push(body);
          return {};
        },
      } as never,
      99.8,
      qc,
    );
    expect(putPayloads).toEqual([{ seed: 99 }]);
    expect(useUIStore.getState().projectMetadata?.seed).toBe(99);
    expect(useUIStore.getState().stageStatuses.matching).toEqual({ status: 'stale', reason: 'Random seed changed to 99' });
    expect(useUIStore.getState().stageStatuses.review).toEqual({ status: 'stale', reason: 'Random seed changed to 99' });
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.charts.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.profile.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all });
    expect(okSpy).toHaveBeenCalledWith('Random seed updated to 99.');

    let rejStale!: (e: Error) => void;
    const pStale = persistSeedChange({ put: () => new Promise((_, r) => { rejStale = r; }) } as never, 101);
    await persistSeedChange({ put: async () => ({}) } as never, 202);
    rejStale(new Error('superseded'));
    await pStale;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(202);
    expect(errSpy).not.toHaveBeenCalled();

    ui.setStageStatus('matching', 'done');
    ui.setStageStatus('review', 'ready');
    await persistSeedChange({ put: async () => { throw new Error('disk locked'); } } as never, 303);
    expect(useUIStore.getState().projectMetadata?.seed).toBe(202);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('ready');
    expect(errSpy).toHaveBeenCalledWith('Failed to update random seed: disk locked');

    okSpy.mockRestore();
    errSpy.mockRestore();
  });
});

describe('useJobStore: job events, hydration, selectors & watcher isolation', () => {
  beforeEach(resetStores);

  it('tracks job lifecycle, governor.low_memory, engine.restarted, params, filters, and 50-item eviction', () => {
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'j_q_top', kind: 'predict', params: { threshold: 2.5 }, data: { params: { threshold: 1.0 } } });
    expect(useJobStore.getState().jobs['j_q_top']?.params).toEqual({ threshold: 2.5 });
    expect(selectQueuedCount(useJobStore.getState())).toBe(1);

    js.handleJobEvent({ event_type: 'job.queued', job_id: 'j_q_data', kind: 'predict', params: null, data: { params: { sample: 500 } } });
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

  it('preserves stale/locked stages on hydrateJobs and unlocks stages when live score_full/cluster completes', () => {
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
    js.hydrateJobs([{ id: 'hist_cluster', kind: 'cluster', status: 'completed', progress: 1, created_at: '2026-11-01T00:00:00Z' }]);
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');

    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_hyd_sf', kind: 'score_full', progress: 0.5 });
    useJobProgressStore.getState().updateProgress({ jobId: 'j_hyd_sf', progress: 0.5, status: 'running' });
    const termSf = js.hydrateJobs([{ id: 'j_hyd_sf', kind: 'score_full', status: 'completed', progress: 1, created_at: '2026-11-01T00:00:00Z' }]);
    expect(termSf).toEqual([{ id: 'j_hyd_sf', kind: 'score_full', status: 'completed', error: null }]);
    expect(useJobProgressStore.getState().activeJobId).toBeNull();
    expect(useUIStore.getState().stageStatuses.review.status).toBe('ready');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');

    ui.setStageStatus('matching', 'stale', 'Blocking edited');
    for (const kind of ['score_pool', 'incremental_match', 'match_incremental', 'predict', 'score_full', 'score']) {
      js.handleJobEvent({ event_type: 'job.done', job_id: `j_${kind}`, kind, progress: 1 });
      expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');
    }

    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_cluster', kind: 'cluster', progress: 1 });
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('ready');
  });
});

describe('useJobStore: telemetry copying & per-jobId watcher isolation', () => {
  beforeEach(resetStores);

  it('copies eta_s, units_done, units_total, and rows_out in handleJobEvent and isolates watcher per jobId', async () => {
    const { ApiClient, waitForJob } = await import('@/api/client');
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
    expect(useJobStore.getState().jobs['job_tel']).toMatchObject({ eta_s: 45, unitsDone: 2, unitsTotal: 10, rowsOut: 500 });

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

    const client = new ApiClient({ port: 8001, token: 't', baseUrl: 'http://127.0.0.1:8001/api/v1', version: '0.1.0' });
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

    js.handleJobEvent({ event_type: 'job.done', job_id: 'job_A', kind: 'predict', progress: 1, data: { doneA: true } });
    expect(await waitA).toEqual({ doneA: true });
  });
});

describe('useReviewStore: pair parsing, clerical decisions & retry resilience', () => {
  beforeEach(resetStores);

  it('validates pair formatting, symmetric matching, holdout detection, and navigation bounds', () => {
    expect(isHoldoutRound({ label_set_kind: 'holdout' })).toBe(true);
    expect(isHoldoutRound({ metrics_delta: { kind: 'holdout_4band' } })).toBe(true);
    expect(isHoldoutRound({ label_set_kind: 'human' })).toBe(false);
    expect(generatePairKey('1', '2')).toBe('default:::1:::default:::2');
    expect(formatTicketRecordId({ uid_l: '1', uid_r: '2' })).toBe('default:1:default:2');
    expect(formatTicketRecordId({ uid_l: 'a:1', uid_r: '2', src_l: 's1', src_r: 's2' })).toBe('s1:::a:1:::s2:::2');
    expect(isSamePair({ uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'b' }, { uid_l: '2', uid_r: '1', src_l: 'b', src_r: 'a' })).toBe(true);
    expect(isSamePair({ uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'b' }, { uid_l: '2', uid_r: '1', src_l: 'a', src_r: 'b' })).toBe(false);

    const parsed = derivePairsFromRecordIds([
      'alpha:::10:::beta:::20',
      'crm:org:1:crm:org:2',
      'src_a:urn:3:src_b:201',
      'srcA:100:srcB:200',
      '500:600',
      '999',
    ]);
    expect(parsed).toEqual([
      { src_l: 'alpha', uid_l: '10', src_r: 'beta', uid_r: '20' },
      { src_l: 'crm', uid_l: 'org:1', src_r: 'crm', uid_r: 'org:2' },
      { src_l: 'src_a', uid_l: 'urn:3', src_r: 'src_b', uid_r: '201' },
      { src_l: 'srcA', uid_l: '100', src_r: 'srcB', uid_r: '200' },
      { src_l: 'default', uid_l: '500', src_r: 'default', uid_r: '600' },
      { src_l: 'default', uid_l: '999', src_r: 'default', uid_r: '' },
    ]);

    const rs = useReviewStore.getState();
    rs.setActiveRound('r1', 'ls1', ['default:1:default:2', 'default:3:default:4']);
    expect(rs.prevPair()).toBe(false);
    expect(rs.nextPair()).toBe(true);
    expect(rs.nextPair()).toBe(false);
    expect(rs.prevPair()).toBe(true);
    rs.toggleHideScores();
    expect(useReviewStore.getState().hideScores).toBe(false);
  });

  it('records clerical decisions, retries failed submissions without blocking remaining items, and clears on project switch', async () => {
    const ui = useUIStore.getState();
    ui.setSelectedProject('proj_alpha');
    useReviewStore.setState({ reviewerId: 'alice', hideScores: false });

    const rs = useReviewStore.getState();
    rs.setActiveRound('round_1', 'set_1', ['default:1:default:2', 'default:3:default:4']);
    const pairs = [
      { uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default' },
      { uid_l: '3', uid_r: '4', src_l: 'default', src_r: 'default' },
    ];
    rs.setCandidatePairs(pairs);

    const e1 = rs.recordDecision(pairs[0]!, 'match', 'Note 1');
    const e2 = rs.recordDecision(pairs[1]!, 'non_match', 'Note 2');
    expect(e1.clerical_match_score).toBe(1.0);
    expect(e2.clerical_match_score).toBe(0.0);
    expect(useReviewStore.getState().labelledCount).toBe(2);

    const pk1 = rs.getPairKey('1', '2', 'default', 'default');
    const pk2 = rs.getPairKey('3', '4', 'default', 'default');
    rs.markSubmissionFailed(pk1, 'Initial error 1', e1.timestamp);
    rs.markSubmissionFailed(pk2, 'Initial error 2', e2.timestamp);

    const submitFn = vi.fn(async (entry: { uid_l: string }) => {
      if (entry.uid_l === '1') throw new Error('Network timeout on item 1');
      useReviewStore.getState().markSubmissionPersisted(pk2, 'lbl_success');
    });

    await useReviewStore.getState().retryFailedSubmissions(submitFn);
    expect(submitFn).toHaveBeenCalledTimes(2);
    expect(useReviewStore.getState().pendingSubmissions[pk1]?.errorMessage).toBe('Network timeout on item 1');
    expect(useReviewStore.getState().pendingSubmissions[pk2]).toBeUndefined();

    ui.setSelectedProject('proj_beta');
    const next = useReviewStore.getState();
    expect(next.activeProjectId).toBe('proj_beta');
    expect(next.labelledCount).toBe(0);
    expect(next.candidatePairs).toEqual([]);
    expect(next.labelsByPairKey).toEqual({});
    expect(next.notesByPairKey).toEqual({});
    expect(next.pendingSubmissions).toEqual({});
    expect(next.reviewerId).toBe('alice');
    expect(next.hideScores).toBe(false);
  });

  it('guards retryFailedSubmissions against concurrent calls, stale entries, and mid-retry project switches', async () => {
    const ui = useUIStore.getState();
    ui.setSelectedProject('proj_alpha');
    const rs = useReviewStore.getState();
    rs.setActiveRound('round_1', 'set_alpha', ['default:1:default:2', 'default:3:default:4', 'default:5:default:6']);
    const p1 = { uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default' };
    const p2 = { uid_l: '3', uid_r: '4', src_l: 'default', src_r: 'default' };
    const p3 = { uid_l: '5', uid_r: '6', src_l: 'default', src_r: 'default' };
    const e1 = rs.recordDecision(p1, 'match');
    const e2 = rs.recordDecision(p2, 'non_match');
    const e3 = rs.recordDecision(p3, 'match');
    rs.markSubmissionFailed(rs.getPairKey('1', '2'), 'err1', e1.timestamp);
    rs.markSubmissionFailed(rs.getPairKey('3', '4'), 'err2', e2.timestamp);
    rs.markSubmissionFailed(rs.getPairKey('5', '6'), 'err3', e3.timestamp);

    let releaseFirst!: () => void;
    const posted: string[] = [];
    const persister = vi.fn(async (entry: { uid_l: string }) => {
      posted.push(`${String(useReviewStore.getState().activeLabelSetId)}:${entry.uid_l}`);
      if (entry.uid_l === '1') {
        await new Promise<void>((r) => {
          releaseFirst = r;
        });
        useReviewStore.getState().recordDecision(p2, 'match');
        ui.setSelectedProject('proj_beta');
        useReviewStore.getState().setActiveRound('round_2', 'set_beta', ['default:9:default:10']);
      }
    });

    const firstRun = useReviewStore.getState().retryFailedSubmissions(persister);
    await useReviewStore.getState().retryFailedSubmissions(persister);
    expect(persister).toHaveBeenCalledTimes(1);
    releaseFirst();
    await firstRun;
    expect(posted).toEqual(['set_alpha:1']);
    expect(useReviewStore.getState().isPersisting).toBe(false);
  });
});

describe('derivePairsFromRecordIds cross-source colon UID parsing', () => {
  beforeEach(resetStores);

  it('splits cross-source colon UIDs cleanly using knownSources and src_*/norm_* case-insensitive prefixes', () => {
    const crossSourceColonParsed = derivePairsFromRecordIds(
      [
        'crm:cust:100:erp:vend:200',
        'src_crm:acct:9:norm_erp:inv:42',
        'SALES_A:ord:1:sales_b:ord:2',
      ],
      ['crm', 'erp', 'Sales_A', 'Sales_B'],
    );
    expect(crossSourceColonParsed).toEqual([
      { src_l: 'crm', uid_l: 'cust:100', src_r: 'erp', uid_r: 'vend:200' },
      { src_l: 'src_crm', uid_l: 'acct:9', src_r: 'norm_erp', uid_r: 'inv:42' },
      { src_l: 'SALES_A', uid_l: 'ord:1', src_r: 'sales_b', uid_r: 'ord:2' },
    ]);
  });

  it('filters resolveRoundStabilization to retrained rounds with measured flip rates (#7-UI)', () => {
    const withUnretrainedGap = [
      { id: 'r3', round_number: 3, status: 'completed', model_out_version: 'v3', pool_flip_rate: 0.003, started_at: '2026-01-03T00:00:00Z' },
      { id: 'r2_unretrained', round_number: 2, status: 'completed', model_out_version: null, pool_flip_rate: null, started_at: '2026-01-02T00:00:00Z' },
      { id: 'r1', round_number: 1, status: 'completed', model_out_version: 'v2', pool_flip_rate: 0.004, started_at: '2026-01-01T00:00:00Z' },
    ];
    expect(resolveRoundStabilization(withUnretrainedGap, 'r3', 0.003)).toEqual({
      prevPoolFlipRate: 0.004,
      convergedFlipRate: 0.003,
    });

    const missingModelOut = [
      { id: 'r2', round_number: 2, status: 'completed', model_out_version: null, pool_flip_rate: 0.0, started_at: '2026-01-02T00:00:00Z' },
      { id: 'r1', round_number: 1, status: 'completed', model_out_version: null, pool_flip_rate: 0.0, started_at: '2026-01-01T00:00:00Z' },
    ];
    expect(resolveRoundStabilization(missingModelOut, 'r2', 0.0)).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });
  });
});
