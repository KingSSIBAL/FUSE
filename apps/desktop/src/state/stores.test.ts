import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { QueryClient } from '@tanstack/react-query';
import fc from 'fast-check';
import { ApiClient, waitForJob } from '@/api/client';
import { queryKeys } from '@/api/queryKeys';
import { server } from '@/test/setup';
import { buildJobResponse, getGetJobApiV1JobsJobIdGetMockHandler } from '@/test/mswTyped';
import { markDownstreamStale, getRegisteredProjectId } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from './useJobProgressStore';
import { useUIStore, clampSeed, closeActiveWorkspace, detectCompactScaledScreen, invalidateMatchingCaches, persistLinkModeChange, persistSeedChange, setActiveQueryClient } from './useUIStore';
import { useJobStore, selectRunningCount, selectQueuedCount, selectFilteredJobs } from './useJobStore';
import {
  useReviewStore,
  isHoldoutRound,
  isLowFlipRate,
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

const mockReqClient = (fn: (path: string, body: never) => Promise<unknown>) =>
  ({
    requestRaw: async (url: string, opts?: RequestInit) => ({
      data: typeof opts?.body === 'string' ? await fn(url, JSON.parse(opts.body) as never) : await (fn as (path: string) => Promise<unknown>)(url),
      status: 200,
      headers: new Headers(),
    }),
  }) as never;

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
    await persistLinkModeChange(mockReqClient(putSpy), 'dedupe_only');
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
    const p1 = persistLinkModeChange(mockReqClient(() => new Promise((_, r) => { rej1 = r; })), 'link_only');
    await persistLinkModeChange(mockReqClient(async () => ({})), 'link_and_dedupe');
    rej1(new Error('superseded'));
    await p1;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_and_dedupe');
    expect(errSpy).not.toHaveBeenCalled();
    expect(okSpy).toHaveBeenCalledTimes(1);

    const p3 = persistLinkModeChange(mockReqClient(() => new Promise((_, r) => { rej3 = r; })), 'dedupe_only');
    ui.setSelectedProject('p_b', { ...meta, id: 'p_b', hasSources: true, isProfiled: true, isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, linkMode: 'link_only' });
    rej3(new Error('switched'));
    await p3;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');

    await persistLinkModeChange(mockReqClient(async () => { throw new Error('boom'); }), 'dedupe_only');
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
    await persistSeedChange(mockReqClient(noopPut), 42.7);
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
      mockReqClient(async (_url: string, body: Record<string, unknown>) => {
          putPayloads.push(body);
          return {};
        },),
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
    const pStale = persistSeedChange(mockReqClient(() => new Promise((_, r) => { rejStale = r; })), 101);
    await persistSeedChange(mockReqClient(async () => ({})), 202);
    rejStale(new Error('superseded'));
    await pStale;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(202);
    expect(errSpy).not.toHaveBeenCalled();

    ui.setStageStatus('matching', 'done');
    ui.setStageStatus('review', 'ready');
    await persistSeedChange(mockReqClient(async () => { throw new Error('disk locked'); }), 303);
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
    // PA1-A8-03: useJobStore no longer duplicates useJobEventSync stage transitions via syncDone
    expect(useUIStore.getState().stageStatuses.review.status).toBe('locked');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');

    ui.setStageStatus('matching', 'stale', 'Blocking edited');
    for (const kind of ['score_pool', 'incremental_match', 'match_incremental', 'predict', 'score_full', 'score', 'cluster']) {
      js.handleJobEvent({ event_type: 'job.done', job_id: `j_${kind}`, kind, progress: 1 });
      expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');
    }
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

  it('filters resolveRoundStabilization to retrained rounds with measured flip rates, active label_set_id scope, and min-label floor (#7-UI, R5)', () => {
    const okMeta = { positive_labels: 5, negative_labels: 5 };
    const withUnretrainedGap = [
      { id: 'r3', label_set_id: 'set_1', round_number: 3, status: 'completed', model_out_version: 'v3', pool_flip_rate: 0.003, started_at: '2026-01-03T00:00:00Z', metrics_delta: okMeta },
      { id: 'r2_unretrained', label_set_id: 'set_1', round_number: 2, status: 'completed', model_out_version: null, pool_flip_rate: null, started_at: '2026-01-02T00:00:00Z' },
      { id: 'r1', label_set_id: 'set_1', round_number: 1, status: 'completed', model_out_version: 'v2', pool_flip_rate: 0.004, started_at: '2026-01-01T00:00:00Z', metrics_delta: okMeta },
    ];
    expect(resolveRoundStabilization(withUnretrainedGap, 'r3', 0.003)).toEqual({
      prevPoolFlipRate: 0.004,
      convergedFlipRate: 0.003,
    });

    const missingModelOut = [
      { id: 'r2', label_set_id: 'set_1', round_number: 2, status: 'completed', model_out_version: null, pool_flip_rate: 0.0, started_at: '2026-01-02T00:00:00Z', metrics_delta: okMeta },
      { id: 'r1', label_set_id: 'set_1', round_number: 1, status: 'completed', model_out_version: null, pool_flip_rate: 0.0, started_at: '2026-01-01T00:00:00Z', metrics_delta: okMeta },
    ];
    expect(resolveRoundStabilization(missingModelOut, 'r2', 0.0)).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });

    // R5: Different label sets must not combine to claim convergence
    const mixedSets = [
      { id: 'rs_b', label_set_id: 'set_2', round_number: 2, status: 'completed', model_out_version: 'v3', pool_flip_rate: 0.002, started_at: '2026-01-02T00:00:00Z', metrics_delta: okMeta },
      { id: 'rs_a', label_set_id: 'set_1', round_number: 1, status: 'completed', model_out_version: 'v2', pool_flip_rate: 0.003, started_at: '2026-01-01T00:00:00Z', metrics_delta: okMeta },
    ];
    expect(resolveRoundStabilization(mixedSets, 'rs_b', 0.002, false, false, 'set_2')).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });

    // R5: Minimum label floor requires pos >= 5 and neg >= 5 (gates both prevPoolFlipRate and convergedFlipRate)
    const lowPos = [
      { id: 'lp_2', label_set_id: 'set_1', round_number: 2, status: 'completed', model_out_version: 'v3', pool_flip_rate: 0.002, started_at: '2026-01-02T00:00:00Z', metrics_delta: { positive_labels: 4, negative_labels: 8 } },
      { id: 'lp_1', label_set_id: 'set_1', round_number: 1, status: 'completed', model_out_version: 'v2', pool_flip_rate: 0.003, started_at: '2026-01-01T00:00:00Z', metrics_delta: { positive_labels: 4, negative_labels: 5 } },
    ];
    expect(resolveRoundStabilization(lowPos, 'lp_2', 0.002, false, false, 'set_1')).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });
    const lowNeg = [
      { id: 'ln_2', label_set_id: 'set_1', round_number: 2, status: 'completed', model_out_version: 'v3', pool_flip_rate: 0.002, started_at: '2026-01-02T00:00:00Z', metrics_delta: { positive_labels: 8, negative_labels: 4 } },
      { id: 'ln_1', label_set_id: 'set_1', round_number: 1, status: 'completed', model_out_version: 'v2', pool_flip_rate: 0.003, started_at: '2026-01-01T00:00:00Z', metrics_delta: { positive_labels: 5, negative_labels: 4 } },
    ];
    expect(resolveRoundStabilization(lowNeg, 'ln_2', 0.002, false, false, 'set_1')).toEqual({
      prevPoolFlipRate: null,
      convergedFlipRate: null,
    });
    expect(resolveRoundStabilization(lowNeg, 'ln_2', 0.002, false, false, 'set_1', { positive: 5, negative: 5 })).toEqual({
      prevPoolFlipRate: 0.003,
      convergedFlipRate: 0.002,
    });
  });
});

describe('useUIStore: display preferences, modals, caches, workspace close & rollback', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
    document.documentElement.style.zoom = '';
  });

  it('enforces detectCompactScaledScreen bounds, stored zoom states, system theme reset, and storage persistence', () => {
    const origScreen = Object.getOwnPropertyDescriptor(window, 'screen');
    const origDpr = Object.getOwnPropertyDescriptor(window, 'devicePixelRatio');
    const origInnerW = Object.getOwnPropertyDescriptor(window, 'innerWidth');
    const origMatchMedia = window.matchMedia;
    const setItemSpy = vi.spyOn(Storage.prototype, 'setItem');

    try {
      Object.defineProperty(window, 'screen', { value: undefined, configurable: true });
      expect(detectCompactScaledScreen()).toBe(false);

      Object.defineProperty(window, 'screen', { value: { width: 0, height: 768 }, configurable: true });
      Object.defineProperty(window, 'devicePixelRatio', { value: 1.2, configurable: true });
      Object.defineProperty(window, 'innerWidth', { value: 1199, configurable: true });
      expect(detectCompactScaledScreen()).toBe(false);

      Object.defineProperty(window, 'screen', { value: { width: 1400, height: 768 }, configurable: true });
      expect(detectCompactScaledScreen()).toBe(true);

      Object.defineProperty(window, 'innerWidth', { value: 1200, configurable: true });
      expect(detectCompactScaledScreen()).toBe(false);

      Object.defineProperty(window, 'innerWidth', { value: 1199, configurable: true });
      Object.defineProperty(window, 'devicePixelRatio', { value: 1.19, configurable: true });
      expect(detectCompactScaledScreen()).toBe(false);

      Object.defineProperty(window, 'devicePixelRatio', { value: 1.2, configurable: true });
      Object.defineProperty(window, 'screen', { value: { width: 1401, height: 768 }, configurable: true });
      expect(detectCompactScaledScreen()).toBe(false);

      localStorage.setItem('fuse_fit_to_screen_zoom', 'true');
      useUIStore.getState().hydrateDisplayPreferences();
      expect(useUIStore.getState().fitToScreenZoom).toBe(true);
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(false);
      expect(document.documentElement.style.zoom).toBe('0.85');

      localStorage.setItem('fuse_fit_to_screen_zoom', 'false');
      useUIStore.getState().resetUIStore();
      expect(useUIStore.getState().fitToScreenZoom).toBe(false);
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(false);
      expect(document.documentElement.style.zoom).toBe('');

      localStorage.removeItem('fuse_fit_zoom_notice_dismissed');
      useUIStore.setState({ fitToScreenNoticeOpen: true });
      useUIStore.getState().setFitToScreenZoom(true);
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(true);
      expect(localStorage.getItem('fuse_fit_zoom_notice_dismissed')).toBeNull();
      useUIStore.getState().setFitToScreenZoom(false);
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(false);
      expect(localStorage.getItem('fuse_fit_zoom_notice_dismissed')).toBe('true');

      // System theme listener, reset without persisting, and missing matchMedia fallback
      const listeners: Array<(ev: MediaQueryListEvent) => void> = [];
      window.matchMedia = vi.fn().mockImplementation(() => ({
        matches: true,
        media: '(prefers-color-scheme: dark)',
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: (_t: string, cb: (ev: MediaQueryListEvent) => void) => listeners.push(cb),
        removeEventListener: (_t: string, cb: (ev: MediaQueryListEvent) => void) => {
          const i = listeners.indexOf(cb);
          if (i >= 0) listeners.splice(i, 1);
        },
        dispatchEvent: vi.fn(),
      }));

      useUIStore.getState().setThemePreference('dark');
      expect(localStorage.getItem('fuse_theme')).toBe('dark');
      useUIStore.getState().toggleTheme();
      expect(localStorage.getItem('fuse_theme')).toBe('light');

      localStorage.setItem('fuse_theme', 'system');
      setItemSpy.mockClear();
      useUIStore.getState().resetUIStore();
      expect(useUIStore.getState().theme).toBe('dark');
      expect(useUIStore.getState().themePreference).toBe('system');
      expect(setItemSpy).not.toHaveBeenCalled();
      expect(listeners).toHaveLength(1);

      useUIStore.setState({ themePreference: 'light', theme: 'light' });
      listeners[0]?.({ matches: true } as MediaQueryListEvent);
      expect(useUIStore.getState().theme).toBe('light');

      Object.defineProperty(window, 'matchMedia', { value: undefined, configurable: true, writable: true });
      useUIStore.getState().resetUIStore();
      expect(useUIStore.getState().theme).toBe('light');
    } finally {
      if (origScreen) Object.defineProperty(window, 'screen', origScreen);
      if (origDpr) Object.defineProperty(window, 'devicePixelRatio', origDpr);
      if (origInnerW) Object.defineProperty(window, 'innerWidth', origInnerW);
      window.matchMedia = origMatchMedia;
    }
  });
});

describe('useUIStore: modals, sidebar, subSteps, staleness & guidance flags', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('verifies modal/palette/sidebar/subStep controls, stage unlock/staleness rules, and guidance flags', () => {
    const ui = useUIStore.getState();
    expect(ui.isStageUnlocked('projects')).toBe(true);
    expect(ui.isStageUnlocked('ingest')).toBe(false);
    expect(ui.setActiveStage('ingest')).toBe(false);

    ui.openModal('command_palette', { q: 'test' });
    expect(useUIStore.getState().commandPaletteOpen).toBe(true);
    expect(useUIStore.getState().activeModal).toBe('command_palette');
    ui.openModal('about');
    expect(useUIStore.getState().commandPaletteOpen).toBe(false);
    ui.setCommandPaletteOpen(false);
    expect(useUIStore.getState().activeModal).toBe('about');
    ui.setCommandPaletteOpen(true);
    expect(useUIStore.getState().activeModal).toBe('command_palette');
    expect(useUIStore.getState().commandPaletteOpen).toBe(true);
    ui.setCommandPaletteOpen(false);
    expect(useUIStore.getState().activeModal).toBeNull();

    ui.openModal('command_palette');
    ui.closeModal();
    expect(useUIStore.getState().commandPaletteOpen).toBe(false);
    expect(useUIStore.getState().activeModal).toBeNull();

    ui.openModal('command_palette');
    ui.resetUIStore();
    expect(useUIStore.getState().commandPaletteOpen).toBe(false);

    let sidebarNotifies = 0;
    const unsub = useUIStore.subscribe(() => {
      sidebarNotifies += 1;
    });
    ui.setSidebarCollapsed(false);
    expect(sidebarNotifies).toBe(0);
    ui.setSidebarCollapsed(true);
    expect(sidebarNotifies).toBe(1);
    expect(useUIStore.getState().sidebarCollapsed).toBe(true);
    ui.setSidebarCollapsed(false);
    expect(sidebarNotifies).toBe(2);
    expect(useUIStore.getState().sidebarCollapsed).toBe(false);
    unsub();

    ui.setSelectedProject('proj_meta_defaults');
    expect(useUIStore.getState().projectMetadata).toEqual({
      id: 'proj_meta_defaults',
      name: 'Untitled Project',
      path: '',
      linkMode: 'dedupe_only',
      seed: 42,
      activeModelVersion: null,
      isModelApplied: false,
      hasSources: false,
      isProfiled: false,
      isNormalized: false,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });
    expect(ui.isStageUnlocked('ingest')).toBe(true);
    expect(ui.setActiveStage('ingest', 'profile')).toBe(true);
    expect(useUIStore.getState().activeSubStep.ingest).toBe('profile');
    ui.setActiveSubStep('outputs', 'export');
    expect(useUIStore.getState().activeSubStep.outputs).toBe('export');

    // normVer ^v anchoring + already-applied model preserves manualThresholdProject
    ui.updateProjectMetadata({
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: false,
      activeModelVersion: 'v2',
      isModelApplied: true,
    });
    expect(ui.getNextStepGuidance()).toMatchObject({ actionLabel: 'Predict & Cluster', runsAction: true });

    ui.setManualThresholdProject('proj_meta_defaults');
    ui.updateProjectMetadata({ activeModelVersion: '2', isModelApplied: true });
    expect(useUIStore.getState().manualThresholdProject).toBe('proj_meta_defaults');
    ui.updateProjectMetadata({ activeModelVersion: 'rev2' });
    expect(useUIStore.getState().manualThresholdProject).toBeNull();

    // updateProjectMetadata preserves stale/running unless stage becomes locked
    ui.updateProjectMetadata({ hasClusters: true });
    ui.setStageStatus('matching', 'running');
    ui.setStageStatus('review', 'stale', 'Need rescore');
    ui.updateProjectMetadata({ labelCount: 1 });
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('running');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('stale');

    // markDownstreamStale('review') marks ONLY outputs stale; 'normalize' clears isNormalized
    ui.setStageStatus('matching', 'done');
    ui.setStageStatus('review', 'ready');
    ui.setStageStatus('outputs', 'ready');
    markDownstreamStale('review', 'New labels');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('ready');
    expect(useUIStore.getState().stageStatuses.outputs).toEqual({ status: 'stale', reason: 'New labels', origin: 'review' });
    expect(ui.getNextStepGuidance()).toMatchObject({ actionLabel: 'Predict & Cluster', runsAction: true });

    markDownstreamStale('normalize', 'Macro edited');
    expect(useUIStore.getState().projectMetadata?.isNormalized).toBe(false);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('locked');

    // Guidance runsAction flags on Train Model and Start Review Round
    ui.updateProjectMetadata({ isNormalized: true, hasModel: false, hasPredictions: false, hasClusters: false, labelCount: 0 });
    expect(ui.getNextStepGuidance()).toMatchObject({ actionLabel: 'Train Model', runsAction: true });
    ui.updateProjectMetadata({ hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0 });
    ui.setStageStatus('outputs', 'ready');
    expect(ui.getNextStepGuidance()).toMatchObject({ actionLabel: 'Start Review Round', runsAction: true });
  });
});

describe('useUIStore: caches, closeActiveWorkspace & settings race guards', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('exercises invalidateMatchingCaches, closeActiveWorkspace, and persistLinkModeChange/persistSeedChange race guards', async () => {
    const infoSpy = vi.spyOn(showToast, 'info').mockReturnValue('info');
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('ok');
    const errSpy = vi.spyOn(showToast, 'error').mockReturnValue('err');

    invalidateMatchingCaches(null);
    const qc = new QueryClient();
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    invalidateMatchingCaches(qc);
    for (const key of [queryKeys.training.all, queryKeys.charts.all, queryKeys.dashboard.all, queryKeys.outputs.all, queryKeys.predict.all]) {
      expect(invSpy).toHaveBeenCalledWith({ queryKey: key });
    }

    // closeActiveWorkspace success (named & unnamed) + error
    useUIStore.getState().setSelectedProject('p_close', {
      id: 'p_close', name: 'Hospital', path: 'C:/h', linkMode: 'dedupe_only', seed: 42,
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true, isNormalized: true,
      hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 2,
    });
    useUIStore.getState().openModal('about');
    useReviewStore.getState().setActiveRound('r1', 'ls1', ['default:1:default:2']);
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_c', kind: 'profile', progress: 0.5 });
    useJobProgressStore.getState().updateProgress({ jobId: 'j_c', progress: 0.5, status: 'running' });

    const postSpy = vi.fn(async () => ({}));
    invSpy.mockClear();
    expect(await closeActiveWorkspace(mockReqClient(postSpy), qc)).toBe(true);
    expect(postSpy).toHaveBeenCalledWith('/api/v1/projects/close');
    expect(useUIStore.getState().selectedProject).toBeNull();
    expect(useUIStore.getState().activeModal).toBeNull();
    expect(useReviewStore.getState().activeRoundId).toBeNull();
    expect(useJobStore.getState().jobs).toEqual({});
    expect(useJobProgressStore.getState().activeJobId).toBeNull();
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.list() });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.status() });
    expect(infoSpy).toHaveBeenCalledWith('Closed workspace "Hospital".');

    expect(await closeActiveWorkspace(null, null)).toBe(true);
    expect(infoSpy).toHaveBeenCalledWith('Closed active workspace.');

    expect(await closeActiveWorkspace(mockReqClient(async () => { throw new Error('busy'); }), qc)).toBe(false);
    expect(errSpy).toHaveBeenCalledWith('Failed to close workspace: busy');

    // persistLinkModeChange: verify payload, rollback restores stageStatuses, superseded success skips toast, and resetUIStore invalidates seq
    useUIStore.getState().setSelectedProject('p_lm', {
      id: 'p_lm', name: 'LM', path: 'C:/lm', linkMode: 'dedupe_only', seed: 42,
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true, isNormalized: true,
      hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0,
    });
    useUIStore.getState().setStageStatus('matching', 'done');
    useUIStore.getState().setStageStatus('review', 'ready');
    useUIStore.getState().setStageStatus('outputs', 'ready');

    let resolveSuperseded!: () => void;
    const putCalls: unknown[] = [];
    const pSup = persistLinkModeChange(
      mockReqClient((_u: string, b: unknown) => {
          putCalls.push(b);
          return new Promise<void>((r) => {
            resolveSuperseded = r;
          });
        },),
      'link_only',
    );
    expect(putCalls).toEqual([{ link_mode: 'link_only' }]);
    useUIStore.getState().setSelectedProject(null);
    resolveSuperseded();
    await pSup;
    expect(okSpy).not.toHaveBeenCalled();

    useUIStore.getState().setSelectedProject('p_lm2', {
      id: 'p_lm2', name: 'LM2', path: 'C:/lm2', linkMode: 'dedupe_only', seed: 42,
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true, isNormalized: true,
      hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0,
    });
    useUIStore.getState().setStageStatus('matching', 'done');
    await persistLinkModeChange(mockReqClient(async () => { throw new Error('fail-lm'); }), 'link_only');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');

    // persistSeedChange: project switch during in-flight request skips toast & invalidation
    let resolveSeed!: () => void;
    invSpy.mockClear();
    okSpy.mockClear();
    const pSeedSwitched = persistSeedChange(
      mockReqClient(() =>
          new Promise<void>((r) => {
            resolveSeed = r;
          }),),
      777,
      qc,
    );
    useUIStore.getState().setSelectedProject('p_other');
    resolveSeed();
    await pSeedSwitched;
    expect(okSpy).not.toHaveBeenCalled();
    expect(invSpy).not.toHaveBeenCalled();
  });
});

describe('useJobStore: drawer focus restore, hydration edge cases, terminal immutability & selectors', () => {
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

describe('useJobStore: clamping, terminal immutability, selectors & hydration edge cases', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('covers clamping, nextItem transitions, terminal immutability, activeJobId fallback, clearCompletedJobs, and selectors', () => {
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

    js.handleJobEvent({ event_type: 'job.started', job_id: 'j1', progress: 0.7, step: 's1', eta_s: 20, units_done: 3, units_total: 10, rows_out: 100 });
    expect(useJobStore.getState().jobs['j1']).toMatchObject({
      status: 'running',
      progress: 0.7,
      isCancelling: false,
      isResuming: false,
    });
    expect(useJobStore.getState().jobs['j1']?.startedAt).not.toBeNull();
    expect(selectQueuedCount(useJobStore.getState())).toBe(0);

    // Monotonic progress + preservation of telemetry when omitted + Step fallback message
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

    // Clamp > 1
    js.handleJobEvent({ event_type: 'job.step', job_id: 'j1', progress: 2.5 });
    expect(useJobStore.getState().jobs['j1']?.progress).toBe(1);

    // Second job starts -> activeJobId becomes j2; j1 cancelled -> activeJobId stays j2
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

    // Terminal immutability: job.started/job.step ignored on cancelled j1, but job.queued re-queues it preserving kind
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j1', progress: 0.5 });
    expect(useJobStore.getState().jobs['j1']?.status).toBe('cancelled');
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'j1' });
    expect(useJobStore.getState().jobs['j1']).toMatchObject({ status: 'queued', kind: 'predict', progress: 0 });
    expect(useJobStore.getState().recentJobIds).not.toContain('j1');

    // j2 finishes -> activeJobId falls back to j1; j3 interrupted; unknown event no-op
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j2', kind: 'profile', progress: 1 });
    expect(useJobStore.getState().activeJobId).toBe('j1');
    js.handleJobEvent({ event_type: 'job.interrupted', job_id: 'j3', kind: 'train' });
    expect(useJobStore.getState().jobs['j3']).toMatchObject({ status: 'interrupted', message: 'Job interrupted' });
    js.handleJobEvent({ event_type: 'job.failed', job_id: 'j4', kind: 'train', message: 'msg-err' });
    expect(useJobStore.getState().jobs['j4']).toMatchObject({ status: 'failed', error: 'msg-err', isCancelling: false, isResuming: false });
    js.handleJobEvent({ event_type: 'job.cancelled', job_id: 'j5', kind: 'export' });
    js.handleJobEvent({ event_type: 'unknown.evt' });
    js.handleJobEvent({ event_type: 'unknown.evt', job_id: 'j9' });
    expect(useJobStore.getState().jobs['j9']).toBeUndefined();

    // selectFilteredJobs across all 4 filters
    js.setFilter('all');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id)).toContain('j1');
    js.setFilter('running');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id)).toEqual(['j1']);
    js.setFilter('completed');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id)).toEqual(['j2']);
    js.setFilter('failed');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id).sort()).toEqual(['j3', 'j4', 'j5']);

    // clearCompletedJobs removes completed & cancelled, keeps running/queued/failed/interrupted & selectedJobId
    js.selectJob('j4');
    js.clearCompletedJobs();
    expect(useJobStore.getState().jobs['j2']).toBeUndefined();
    expect(useJobStore.getState().jobs['j5']).toBeUndefined();
    expect(useJobStore.getState().jobs['j1']).toBeDefined();
    expect(useJobStore.getState().jobs['j3']).toBeDefined();
    expect(useJobStore.getState().jobs['j4']).toBeDefined();
    expect(useJobStore.getState().activeJobId).toBe('j1');
    expect(useJobStore.getState().selectedJobId).toBe('j4');

    // engine.restarted interrupts active jobs and enforces 50-item eviction cap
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

describe('useJobStore: hydrateJobs retention, failure sync & eviction', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('covers hydrateJobs retention, progressStore sync on failure, kind fallback, and 50-item eviction', () => {
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_keep_running', kind: 'profile', progress: 0.6 });
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_fail_hyd', kind: 'train', progress: 0.5 });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_already_done', kind: 'profile', progress: 1, message: 'KeepMe' });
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
      { id: 'j_fail_hyd', kind: '', status: 'failed', progress: 0.2, error: 'Disk full', created_at: '2026-11-01T00:00:00Z' },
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

describe('useReviewStore: stabilization, pair matching, bridge inspection, timestamps & submission guards', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('verifies isHoldoutRound, isLowFlipRate boundaries, resolveRoundStabilization sorting/modes, and isSamePair fields', () => {
    expect(isHoldoutRound(null)).toBe(false);
    expect(isHoldoutRound({ is_holdout: true })).toBe(true);
    expect(isHoldoutRound({ is_holdout: false, metrics_delta: null })).toBe(false);

    expect(isLowFlipRate(0)).toBe(true);
    expect(isLowFlipRate(0.0099)).toBe(true);
    expect(isLowFlipRate(0.01)).toBe(false);
    expect(isLowFlipRate(-0.001)).toBe(false);
    expect(isLowFlipRate(Number.NaN)).toBe(false);
    expect(isLowFlipRate(null)).toBe(false);

    const okLabels = { positive_labels: 6, negative_labels: 6 };
    const rounds = [
      { id: 'r_hold', status: 'completed', is_holdout: true, model_out_version: 'v4', pool_flip_rate: 0.001, metrics_delta: okLabels },
      { id: 'r_b', status: 'retrained', model_out_version: 'v3', pool_flip_rate: 0.002, started_at: '2026-01-02T00:00:00Z', metrics_delta: okLabels },
      { id: 'r_a', status: 'finished', model_out_version: 'v2', pool_flip_rate: 0.003, started_at: '2026-01-01T00:00:00Z', metrics_delta: okLabels },
    ];
    expect(resolveRoundStabilization(rounds, 'r_b', 0.002, true, false)).toEqual({ prevPoolFlipRate: null, convergedFlipRate: null });
    expect(resolveRoundStabilization(rounds, 'r_b', 0.002, false, true)).toEqual({ prevPoolFlipRate: 0.003, convergedFlipRate: null });
    expect(resolveRoundStabilization(rounds, 'r_a', 0.003, false, false)).toEqual({ prevPoolFlipRate: null, convergedFlipRate: 0.003 });
    expect(resolveRoundStabilization(rounds, 'r_b', 0.05, false, false)).toEqual({ prevPoolFlipRate: 0.003, convergedFlipRate: null });
    expect(resolveRoundStabilization(rounds, undefined, null, false, false)).toEqual({ prevPoolFlipRate: null, convergedFlipRate: 0.002 });

    // Reverse index tie-breaker when round_number and started_at are absent
    const tied = [
      { id: 'newest', status: 'completed', model_out_version: 'v2', pool_flip_rate: 0.001, metrics_delta: okLabels },
      { id: 'oldest', status: 'completed', model_out_version: 'v1', pool_flip_rate: 0.005, metrics_delta: okLabels },
    ];
    expect(resolveRoundStabilization(tied, 'newest', null)).toEqual({ prevPoolFlipRate: 0.005, convergedFlipRate: 0.001 });

    // isSamePair field-by-field checks (same order & swapped order)
    const base = { uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'b' };
    expect(isSamePair(base, { uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'b' })).toBe(true);
    expect(isSamePair(base, { uid_l: 'X', uid_r: '2', src_l: 'a', src_r: 'b' })).toBe(false);
    expect(isSamePair(base, { uid_l: '1', uid_r: 'X', src_l: 'a', src_r: 'b' })).toBe(false);
    expect(isSamePair(base, { uid_l: '1', uid_r: '2', src_l: 'X', src_r: 'b' })).toBe(false);
    expect(isSamePair(base, { uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'X' })).toBe(false);
    expect(isSamePair(base, { uid_l: '2', uid_r: '1', src_l: 'b', src_r: 'a' })).toBe(true);
    expect(isSamePair(base, { uid_l: '2', uid_r: 'X', src_l: 'b', src_r: 'a' })).toBe(false);
    expect(isSamePair(base, { uid_l: '2', uid_r: '1', src_l: 'X', src_r: 'a' })).toBe(false);
    expect(isSamePair(base, { uid_l: '2', uid_r: '1', src_l: 'b', src_r: 'X' })).toBe(false);
    expect(generatePairKey('1', '2', '', '')).toBe('default:::1:::default:::2');

    // derivePairsFromRecordIds edge cases: longest known prefix first, empty source trimming, filtering empty uid_l
    expect(
      derivePairsFromRecordIds(
        ['crm_v2:u1:crm:u2', 'default:a:b:crm:c', 'a::::::b:::c', 's1:u1:s2:u2:s1'],
        ['  ', 'crm', 'crm_v2'],
      ),
    ).toEqual([
      { src_l: 'crm_v2', uid_l: 'u1', src_r: 'crm', uid_r: 'u2' },
      { src_l: 'default', uid_l: 'a:b', src_r: 'crm', uid_r: 'c' },
      { src_l: 's1', uid_l: 'u1', src_r: 's2', uid_r: 'u2:s1' },
    ]);
  });
});

describe('useReviewStore: bridge inspection, monotonic timestamps & submission guards', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('covers startBridgeInspection, getActivePair, index clamping, monotonic recordDecision, and stale submission guards', async () => {
    const rs = useReviewStore.getState();
    expect(rs.getActivePair()).toBeNull();

    rs.setActiveProjectId('proj_r');
    rs.setActiveRound('r1', 'ls1', ['default:1:default:2', 'default:3:default:4'], 'uncertain', 99);
    expect(useReviewStore.getState().activePairIndex).toBe(1);
    expect(useReviewStore.getState().getActivePair()).toEqual({ src_l: 'default', uid_l: '3', src_r: 'default', uid_r: '4' });
    expect(rs.prevPair()).toBe(true);
    expect(useReviewStore.getState().activePairIndex).toBe(0);

    rs.setCandidatePairs([{ uid_l: '10', uid_r: '20', src_l: 's', src_r: 's' }], -5);
    expect(useReviewStore.getState().activePairIndex).toBe(0);
    expect(useReviewStore.getState().getActivePair()).toEqual({ uid_l: '10', uid_r: '20', src_l: 's', src_r: 's' });

    // Same projectId is a no-op
    rs.setActiveProjectId('proj_r');
    expect(useReviewStore.getState().candidatePairs).toHaveLength(1);

    // Bridge inspection resets round state and preserves/overrides labelSetId
    rs.startBridgeInspection({
      bridgeId: 'br_1',
      pairs: [{ uid_l: 'b1', uid_r: 'b2', src_l: 'a', src_r: 'b' }],
    });
    expect(useReviewStore.getState()).toMatchObject({
      activeRoundId: null,
      activeBridgeId: 'br_1',
      activeLabelSetId: 'ls1',
      queueSource: 'bridge',
      activePairIndex: 0,
      labelledCount: 0,
    });
    rs.startBridgeInspection({
      bridgeId: 'br_2',
      labelSetId: 'ls_bridge',
      pairs: [{ uid_l: 'b1', uid_r: 'b2', src_l: 'a', src_r: 'b' }],
    });
    expect(useReviewStore.getState().activeLabelSetId).toBe('ls_bridge');

    // Monotonic timestamps with frozen Date.now, localStorage reviewer, unsure score, scores_visible, and note carry-over
    vi.spyOn(Date, 'now').mockReturnValue(1_700_000_000_000);
    localStorage.setItem('fuse_reviewer_name', 'carol');
    const pair = { uid_l: 'b1', uid_r: 'b2', src_l: 'a', src_r: 'b' };
    const first = useReviewStore.getState().recordDecision(pair, 'unsure', 'First note');
    const second = useReviewStore.getState().recordDecision(pair, 'match');
    expect(first.clerical_match_score).toBeNull();
    expect(first.reviewer).toBe('carol');
    expect(first.scores_visible).toBe(false);
    expect(second.timestamp).toBeGreaterThan(first.timestamp);
    expect(second.note).toBe('First note');
    expect(useReviewStore.getState().labelledCount).toBe(1);

    const pk = generatePairKey('b1', 'b2', 'a', 'b');
    // Stale expectedTimestamp ignored on markSubmissionFailed and markSubmissionPersisted
    useReviewStore.getState().markSubmissionFailed(pk, 'stale-err', first.timestamp);
    expect(useReviewStore.getState().pendingSubmissions[pk]?.status).toBe('pending');
    useReviewStore.getState().markSubmissionPersisted(pk, 'lbl_stale', first.timestamp);
    expect(useReviewStore.getState().pendingSubmissions[pk]?.status).toBe('pending');

    // Fail 52 times -> retryCount increments and submissionErrors capped at 50
    for (let i = 0; i < 52; i += 1) {
      useReviewStore.getState().markSubmissionFailed(pk, `err_${i}`, second.timestamp);
    }
    expect(useReviewStore.getState().pendingSubmissions[pk]?.retryCount).toBe(52);
    expect(useReviewStore.getState().submissionErrors).toHaveLength(50);

    // Persisted restores missing labelsByPairKey entry and removes only matching pairKey from submissionErrors
    const otherPk = generatePairKey('x', 'y', 'a', 'b');
    useReviewStore.setState((s) => ({
      labelsByPairKey: {},
      labelledCount: 0,
      submissionErrors: [...s.submissionErrors.slice(-1), { pairKey: otherPk, error: 'keep', timestamp: 1 }],
    }));
    useReviewStore.getState().markSubmissionPersisted(pk, 'lbl_ok', second.timestamp);
    expect(useReviewStore.getState().labelsByPairKey[pk]).toBeDefined();
    expect(useReviewStore.getState().labelledCount).toBe(1);
    expect(useReviewStore.getState().submissionErrors).toEqual([{ pairKey: otherPk, error: 'keep', timestamp: 1 }]);

    // retryFailedSubmissions no-op when only pending submissions exist
    useReviewStore.getState().recordDecision({ uid_l: 'p', uid_r: 'q', src_l: 'a', src_r: 'b' }, 'match');
    const persister = vi.fn(async () => {});
    await useReviewStore.getState().retryFailedSubmissions(persister);
    expect(persister).not.toHaveBeenCalled();
    expect(useReviewStore.getState().isPersisting).toBe(false);

    // resetReviewStore clears state back to INITIAL
    useReviewStore.getState().resetReviewStore();
    expect(useReviewStore.getState().activeBridgeId).toBeNull();
    expect(useReviewStore.getState().candidatePairs).toEqual([]);
    expect(useReviewStore.getState().getActivePair()).toBeNull();
  });
});

describe('useJobStore: activeJobIds/recentJobIds dedup, done hydration, focus guards & watcher fallback', () => {
  beforeEach(resetStores);
  afterEach(() => {
    document.body.innerHTML = '';
    vi.restoreAllMocks();
  });

  it('guards focus restore when opening or outside drawer, verifies syncDone, activeJobId/recentJobIds dedup, and clearJobs arrays', () => {
    const toggleBtn = document.createElement('button');
    toggleBtn.setAttribute('data-testid', 'job-bar-drawer-toggle');
    const outsideBtn = document.createElement('button');
    const drawer = document.createElement('div');
    drawer.setAttribute('aria-label', 'Background Tasks Drawer');
    const insideBtn = document.createElement('button');
    drawer.appendChild(insideBtn);
    document.body.append(toggleBtn, outsideBtn, drawer);

    const js = useJobStore.getState();
    insideBtn.focus();
    js.toggleDrawer();
    expect(document.activeElement).toBe(insideBtn);
    outsideBtn.focus();
    js.setDrawerOpen(false);
    expect(document.activeElement).toBe(outsideBtn);

    useUIStore.getState().setSelectedProject('p_js', {
      id: 'p_js', name: 'JS', path: 'C:/js', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: false, hasClusters: false, labelCount: 0,
    });

    // Non-predict job.done and cluster job.failed must NOT trigger syncDone
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_prof', kind: 'profile', progress: 1 });
    js.handleJobEvent({ event_type: 'job.failed', job_id: 'j_cl_fail', kind: 'cluster', error: 'err' });
    expect(useUIStore.getState().projectMetadata).toMatchObject({ hasPredictions: false, hasClusters: false });

    // Brand-new job.started sets startedAt != null and isCancelling/isResuming false
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_a', kind: 'cluster', progress: 0.1 });
    expect(useJobStore.getState().jobs['j_a']).toMatchObject({ isCancelling: false, isResuming: false });
    expect(useJobStore.getState().jobs['j_a']?.startedAt).not.toBeNull();

    // activeJobIds deduplication & activeJobId precedence (queued keeps existing activeJobId, started switches, done falls back)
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

    // Re-queue & re-complete j_a does not duplicate recentJobIds
    js.handleJobEvent({ event_type: 'job.queued', job_id: 'j_a', kind: 'profile' });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_a', kind: 'profile', progress: 1 });
    expect(useJobStore.getState().recentJobIds.filter((id) => id === 'j_a')).toHaveLength(1);

    // clearCompletedJobs clears recentJobIds entries and keeps running j_b
    js.clearCompletedJobs();
    expect(useJobStore.getState().activeJobIds).toEqual(['j_b']);
    expect(useJobStore.getState().recentJobIds).toEqual(['j_cl_fail']);

    // clearJobs empties both activeJobIds and recentJobIds
    js.clearJobs();
    expect(useJobStore.getState().activeJobIds).toEqual([]);
    expect(useJobStore.getState().recentJobIds).toEqual([]);
  });

  it('covers empty hydrateJobs, done-status sync/progressStore, unrelated activeJobId guard, selectedJobId eviction, and watcher snap', async () => {
    const { ApiClient, waitForJob } = await import('@/api/client');
    useUIStore.getState().setSelectedProject('p_h2', {
      id: 'p_h2', name: 'H2', path: 'C:/h2', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: false, hasClusters: false, labelCount: 0,
    });
    const js = useJobStore.getState();
    expect(js.hydrateJobs([])).toEqual([]);
    expect(useJobStore.getState().recentJobIds).toEqual([]);
    expect(useJobStore.getState().selectedJobId).toBeNull();

    // status === 'done' in hydrateJobs updates progressStore to progress=1 without setting error message, and unlocks outputs
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_done_h', kind: 'cluster', progress: 0.4 });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_term_keep', kind: 'profile', progress: 1 });
    js.selectJob('j_term_keep');
    useJobProgressStore.getState().updateProgress({ jobId: 'j_done_h', progress: 0.4, status: 'running', message: 'Scoring' });

    js.hydrateJobs([
      { id: 'j_term_keep', kind: 'profile', status: 'completed', progress: 1, created_at: '2026-11-01T00:00:00Z' },
      { id: 'j_done_h', kind: 'cluster', status: 'done', progress: 1, error: 'ignored-on-done', created_at: '2026-11-01T00:00:01Z' },
    ]);
    expect(useJobStore.getState().recentJobIds).toContain('j_term_keep');
    expect(useJobStore.getState().selectedJobId).toBe('j_term_keep');
    expect(useJobProgressStore.getState()).toMatchObject({ status: 'done', progress: 1, message: 'Scoring' });
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');

    // Unrelated activeJobId in progressStore is NOT touched by hydrateJobs; evicted selectedJobId becomes null
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_bg_done', kind: 'profile', progress: 0.3 });
    useJobProgressStore.getState().updateProgress({ jobId: 'j_other_active', progress: 0.5, status: 'running' });
    js.selectJob('j_term_keep');
    js.hydrateJobs([{ id: 'j_bg_done', kind: 'profile', status: 'done', progress: 1, created_at: '2026-11-01T00:00:02Z' }]);
    expect(useJobProgressStore.getState().activeJobId).toBe('j_other_active');
    expect(useJobStore.getState().selectedJobId).toBeNull();

    // selectFilteredJobs with status='done' + watcher immediate snap() & message fallback
    js.setFilter('completed');
    expect(selectFilteredJobs(useJobStore.getState()).map((j) => j.id)).toContain('j_bg_done');
    js.handleJobEvent({ event_type: 'job.failed', job_id: 'j_msg_snap', kind: 'train', error: null, message: 'msg-only' });
    const client = new ApiClient({ port: 8001, token: 't', baseUrl: 'http://127.0.0.1:8001/api/v1', version: '0.1.0' });
    await expect(waitForJob(client, 'j_msg_snap')).rejects.toThrow('msg-only');
  });
});

describe('useReviewStore: parser boundaries, timestamp ordering, retry guards & getActivePair bounds', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('covers stabilization tie-breakers, isSamePair swapped mismatch, and derivePairsFromRecordIds boundaries', () => {
    expect(isHoldoutRound({ metrics_delta: { kind: 'other' } })).toBe(false);
    expect(isHoldoutRound({ metrics_delta: 'text' })).toBe(false);

    // Filter out in_progress & NaN; sort tie on same round_number via started_at, and missing started_at via reverse index
    const okLabels = { positive_labels: 6, negative_labels: 6 };
    const tieRounds = [
      { id: 'in_prog', status: 'in_progress', round_number: 3, model_out_version: 'v3', pool_flip_rate: 0.001, metrics_delta: okLabels },
      { id: 'nan_r', status: 'completed', round_number: 4, model_out_version: 'v4', pool_flip_rate: Number.NaN, metrics_delta: okLabels },
      { id: 'r_late', status: 'completed', round_number: 1, model_out_version: 'v2', pool_flip_rate: 0.002, started_at: '2026-01-02T00:00:00Z', metrics_delta: okLabels },
      { id: 'r_early', status: 'completed', round_number: 1, model_out_version: 'v1', pool_flip_rate: 0.004, started_at: '2026-01-01T00:00:00Z', metrics_delta: okLabels },
    ];
    expect(resolveRoundStabilization(tieRounds, 'r_late', null)).toEqual({ prevPoolFlipRate: 0.004, convergedFlipRate: 0.002 });
    expect(resolveRoundStabilization(tieRounds, 'r_early', null)).toEqual({ prevPoolFlipRate: null, convergedFlipRate: 0.002 });
    expect(resolveRoundStabilization([tieRounds[2]!], 'r_late', 0.002)).toEqual({ prevPoolFlipRate: null, convergedFlipRate: null });

    const mixedStarted = [
      { id: 'r_null_s', status: 'completed', model_out_version: 'v2', pool_flip_rate: 0.001, started_at: null, metrics_delta: okLabels },
      { id: 'r_has_s', status: 'completed', model_out_version: 'v1', pool_flip_rate: 0.006, started_at: '2026-01-01T00:00:00Z', metrics_delta: okLabels },
    ];
    expect(resolveRoundStabilization(mixedStarted, 'r_null_s', null)).toEqual({ prevPoolFlipRate: 0.006, convergedFlipRate: 0.001 });

    // Swapped uid mismatch (a.uid_l === b.uid_r but a.uid_r !== b.uid_l)
    expect(isSamePair({ uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'b' }, { uid_l: 'X', uid_r: '1', src_l: 'b', src_r: 'a' })).toBe(false);

    // derivePairsFromRecordIds knownSources & fallback edge cases
    expect(derivePairsFromRecordIds(['crm:u1:u2:norm_crm:u3', 'crm_long:a:b:crm_long:c', 'crm:a:crm:'], ['  crm  ', 'crm_long', 'src_', 'my_src_x'])).toEqual([
      { src_l: 'crm', uid_l: 'u1:u2', src_r: 'norm_crm', uid_r: 'u3' },
      { src_l: 'crm_long', uid_l: 'a:b', src_r: 'crm_long', uid_r: 'c' },
      { src_l: 'crm', uid_l: 'a', src_r: 'crm', uid_r: '' },
    ]);
    expect(
      derivePairsFromRecordIds([
        'src_a:u1:src_b:u2:u3',
        'foo:u1:src_b:u2:u3',
        'src_a:u1:u2:u3:src_b',
        'a:b:c:a',
      ]),
    ).toEqual([
      { src_l: 'src_a', uid_l: 'u1', src_r: 'src_b', uid_r: 'u2:u3' },
      { src_l: 'foo', uid_l: 'u1', src_r: 'src_b', uid_r: 'u2:u3' },
      { src_l: 'src_a', uid_l: 'u1', src_r: 'u2', uid_r: 'u3:src_b' },
      { src_l: 'a', uid_l: 'b', src_r: 'c', uid_r: 'a' },
    ]);
  });

  it('covers backward clock monotonicity, newer-label timestamp guard, mixed pending/failed retry, project-switch throw, and getActivePair bounds', async () => {
    const rs = useReviewStore.getState();
    rs.setActiveRound('r0', 'ls0', [], 'uncertain', 5);
    expect(useReviewStore.getState().activePairIndex).toBe(0);
    rs.setCandidatePairs([], 5);
    expect(useReviewStore.getState().activePairIndex).toBe(0);
    rs.setCandidatePairs([{ uid_l: '1', uid_r: '2' }, { uid_l: '3', uid_r: '4' }], 99);
    expect(useReviewStore.getState().activePairIndex).toBe(1);
    useReviewStore.setState({ activePairIndex: -1 });
    expect(useReviewStore.getState().getActivePair()).toBeNull();
    useReviewStore.setState({ activePairIndex: 2 });
    expect(useReviewStore.getState().getActivePair()).toBeNull();

    // Backward wall clock keeps timestamp strictly increasing
    const nowSpy = vi.spyOn(Date, 'now');
    nowSpy.mockReturnValueOnce(5_000_000_000_000);
    const p1 = { uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default' };
    const e1 = useReviewStore.getState().recordDecision(p1, 'match');
    nowSpy.mockReturnValueOnce(1_000);
    const e2 = useReviewStore.getState().recordDecision(p1, 'non_match');
    expect(e2.timestamp).toBe(e1.timestamp + 1);

    // Newer label in labelsByPairKey (ex.timestamp > expectedTs) blocks markSubmissionPersisted & markSubmissionFailed
    const pk1 = generatePairKey('1', '2');
    useReviewStore.setState((s) => ({
      pendingSubmissions: {
        ...s.pendingSubmissions,
        [pk1]: { ...s.pendingSubmissions[pk1]!, timestamp: e1.timestamp },
      },
    }));
    useReviewStore.getState().markSubmissionPersisted(pk1, 'l1', e1.timestamp);
    expect(useReviewStore.getState().pendingSubmissions[pk1]).toBeDefined();
    useReviewStore.getState().markSubmissionFailed(pk1, 'blocked', e1.timestamp);
    expect(useReviewStore.getState().pendingSubmissions[pk1]?.status).toBe('pending');

    // Mix of pending + failed: retryFailedSubmissions only retries failed; skips entries whose status changed mid-loop
    useUIStore.getState().setSelectedProject('p_retry_mix');
    const p2 = { uid_l: '3', uid_r: '4', src_l: 'default', src_r: 'default' };
    const p3 = { uid_l: '5', uid_r: '6', src_l: 'default', src_r: 'default' };
    const d1 = useReviewStore.getState().recordDecision(p1, 'match');
    const d2 = useReviewStore.getState().recordDecision(p2, 'match');
    useReviewStore.getState().recordDecision(p3, 'match');
    useReviewStore.getState().markSubmissionFailed(generatePairKey('1', '2'), 'e1', d1.timestamp);
    useReviewStore.getState().markSubmissionFailed(generatePairKey('3', '4'), 'e2', d2.timestamp);

    const seen: string[] = [];
    await useReviewStore.getState().retryFailedSubmissions(async (entry, ts) => {
      seen.push(entry.uid_l);
      useReviewStore.getState().markSubmissionPersisted(generatePairKey('1', '2'), 'ok1', ts);
      useReviewStore.getState().markSubmissionPersisted(generatePairKey('3', '4'), 'ok2', d2.timestamp);
    });
    expect(seen).toEqual(['1']);
    expect(useReviewStore.getState().isPersisting).toBe(false);

    // Project switch during throwing persister stops loop and skips marking failed on new project
    const d4 = useReviewStore.getState().recordDecision(p1, 'match');
    const d5 = useReviewStore.getState().recordDecision(p2, 'match');
    useReviewStore.getState().markSubmissionFailed(generatePairKey('1', '2'), 'e4', d4.timestamp);
    useReviewStore.getState().markSubmissionFailed(generatePairKey('3', '4'), 'e5', d5.timestamp);
    const seenThrow: string[] = [];
    await useReviewStore.getState().retryFailedSubmissions(async (entry) => {
      seenThrow.push(entry.uid_l);
      useUIStore.getState().setSelectedProject('p_switched_throw');
      throw new Error('aborted');
    });
    expect(seenThrow).toEqual(['1']);
    expect(useReviewStore.getState().submissionErrors).toEqual([]);
    expect(useReviewStore.getState().isPersisting).toBe(false);
  });
});

describe('useUIStore: remaining normVer, stored theme, predict staleness & lock transitions', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('covers 1v2 normVer anchor, dark/invalid stored theme, preserve subStep, stale->locked transition, and predict staleness', () => {
    localStorage.setItem('fuse_theme', 'dark');
    useUIStore.getState().resetUIStore();
    expect(useUIStore.getState().themePreference).toBe('dark');
    expect(useUIStore.getState().theme).toBe('dark');

    localStorage.setItem('fuse_theme', 'unknown');
    useUIStore.getState().resetUIStore();
    expect(useUIStore.getState().themePreference).toBe('light');

    const ui = useUIStore.getState();
    ui.setSelectedProject('p_u2', {
      id: 'p_u2', name: 'U2', path: 'C:/u2', linkMode: 'dedupe_only',
      activeModelVersion: '1v2', isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 1,
    });
    ui.setManualThresholdProject('p_u2');
    ui.updateProjectMetadata({ activeModelVersion: '12' });
    expect(useUIStore.getState().manualThresholdProject).toBeNull();

    ui.setActiveSubStep('review', 'rounds');
    expect(ui.setActiveStage('review')).toBe(true);
    expect(useUIStore.getState().activeSubStep.review).toBe('rounds');

    // markDownstreamStale('predict') marks review & outputs stale, keeping matching done
    ui.setStageStatus('matching', 'done');
    ui.setStageStatus('review', 'ready');
    ui.setStageStatus('outputs', 'ready');
    markDownstreamStale('predict', 'Predictions updated');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('stale');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('stale');

    // Derived 'locked' overrides existing 'stale' status
    ui.setStageStatus('matching', 'stale', 'Edited');
    ui.updateProjectMetadata({ hasSources: false });
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('locked');
  });
});

describe('useJobStore: stage gating, eviction, activeJobId precedence & error watcher', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('preserves stale outputs on score_full, initializes brand-new job.step, clears done jobs, evicts on restart, and preserves activeJobId precedence', async () => {
    const { ApiClient, waitForJob } = await import('@/api/client');
    useUIStore.getState().setSelectedProject('p_j3', {
      id: 'p_j3', name: 'J3', path: 'C:/j3', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0,
    });
    const js = useJobStore.getState();

    // score_full when outputs is unlocked & stale must keep outputs stale
    useUIStore.getState().setStageStatus('outputs', 'stale', 'Need cluster');
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_sf3', kind: 'score_full', progress: 1 });
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('stale');

    // Brand-new job.step sets startedAt != null & isCancelling/isResuming false
    js.handleJobEvent({ event_type: 'job.step', job_id: 'j_step_new', kind: 'profile', progress: 0.2, step: 's1' });
    expect(useJobStore.getState().jobs['j_step_new']).toMatchObject({ isCancelling: false, isResuming: false });
    expect(useJobStore.getState().jobs['j_step_new']?.startedAt).not.toBeNull();

    // clearCompletedJobs removes 'done' status and clears activeJobId when only done job was active
    useJobStore.setState((s) => ({
      jobs: { ...s.jobs, j_done_raw: { ...s.jobs['j_step_new']!, id: 'j_done_raw', status: 'done' } },
      activeJobId: 'j_done_raw',
      activeJobIds: ['j_done_raw'],
      recentJobIds: ['j_done_raw'],
    }));
    js.clearCompletedJobs();
    expect(useJobStore.getState().jobs['j_done_raw']).toBeUndefined();
    expect(useJobStore.getState().activeJobId).toBeNull();

    // hydrateJobs: already-terminal job ignores running snapshot; failed cluster does NOT unlock outputs
    useUIStore.getState().updateProjectMetadata({ hasClusters: false });
    js.handleJobEvent({ event_type: 'job.done', job_id: 'j_term3', kind: 'profile', progress: 1 });
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_fail_cl3', kind: 'cluster', progress: 0.3 });
    js.hydrateJobs([
      { id: 'j_term3', kind: 'profile', status: 'running', progress: 0.1, created_at: '2026-11-01T00:00:00Z' },
      { id: 'j_fail_cl3', kind: 'cluster', status: 'failed', progress: 0, error: 'boom', created_at: '2026-11-01T00:00:01Z' },
    ]);
    expect(useJobStore.getState().jobs['j_term3']?.status).toBe('completed');
    expect(useUIStore.getState().projectMetadata?.hasClusters).toBe(false);

    // engine.restarted evicts >50 terminal jobs and clears evicted selectedJobId
    for (let i = 0; i < 52; i += 1) {
      js.handleJobEvent({ event_type: 'job.done', job_id: `j_ev3_${i}`, kind: 'profile', progress: 1 });
    }
    js.handleJobEvent({ event_type: 'job.started', job_id: 'j_ev3_live', kind: 'profile', progress: 0.2 });
    js.selectJob('j_ev3_2');
    js.handleJobEvent({ event_type: 'engine.restarted' });
    expect(useJobStore.getState().jobs['j_ev3_2']).toBeUndefined();
    expect(useJobStore.getState().selectedJobId).toBeNull();

    // activeJobId precedence & non-duplicate recentJobIds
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

    // Watcher error-only (message: null)
    useJobStore.setState((s) => ({
      jobs: { ...s.jobs, j_err_only: { ...s.jobs['ja2']!, id: 'j_err_only', status: 'failed', error: 'err-only', message: null } },
    }));
    const client = new ApiClient({ port: 8001, token: 't', baseUrl: 'http://127.0.0.1:8001/api/v1', version: '0.1.0' });
    await expect(waitForJob(client, 'j_err_only')).rejects.toThrow('err-only');
  });
});

describe('useReviewStore: started_at ordering, prefix bounds, forward clock & stale retry guards', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('orders stabilization by started_at, enforces prefix boundaries, tracks forward wall-clock timestamps, and skips re-recorded retries', async () => {
    // started_at ascending vs reverse-index tie-breaker (early BEFORE late in input array!)
    const okLabels = { positive_labels: 6, negative_labels: 6 };
    const orderedByStarted = [
      { id: 'r_early', status: 'completed', model_out_version: 'v1', pool_flip_rate: 0.004, started_at: '2026-01-01T00:00:00Z', metrics_delta: okLabels },
      { id: 'r_late', status: 'completed', model_out_version: 'v2', pool_flip_rate: 0.002, started_at: '2026-01-02T00:00:00Z', metrics_delta: okLabels },
    ];
    expect(resolveRoundStabilization(orderedByStarted, 'r_late', null)).toEqual({ prevPoolFlipRate: 0.004, convergedFlipRate: 0.002 });
    expect(resolveRoundStabilization(orderedByStarted, 'missing_id', null)).toEqual({ prevPoolFlipRate: null, convergedFlipRate: 0.002 });

    // Prefix parser: ^src_ anchor, longest-prefix-first sort, trailing colon length guard, sameSrcIdx i===2
    expect(derivePairsFromRecordIds(['foo_bar:a:b:foo_bar:c'], ['foo_src_bar'])).toEqual([
      { src_l: 'foo_bar', uid_l: 'a:b', src_r: 'foo_bar', uid_r: 'c' },
    ]);
    expect(derivePairsFromRecordIds(['a:b:u1:a:b:u2'], ['a', 'a:b'])).toEqual([
      { src_l: 'a:b', uid_l: 'u1', src_r: 'a:b', uid_r: 'u2' },
    ]);
    expect(derivePairsFromRecordIds(['crm:a:b:erp:'], ['crm', 'erp'])).toEqual([
      { src_l: 'crm', uid_l: 'a', src_r: 'b', uid_r: 'erp:' },
    ]);
    expect(derivePairsFromRecordIds(['a:u1:a:u2:u3', 'a:a:b:c'])).toEqual([
      { src_l: 'a', uid_l: 'u1', src_r: 'a', uid_r: 'u2:u3' },
      { src_l: 'a', uid_l: 'a', src_r: 'b', uid_r: 'c' },
    ]);

    // Forward wall clock advances lastTs to Date.now()
    vi.spyOn(Date, 'now').mockReturnValue(9_000_000_000_000);
    const pair = { uid_l: '1', uid_r: '2', src_l: 's', src_r: 's' };
    const rec = useReviewStore.getState().recordDecision(pair, 'match', 'KeepNote');
    expect(rec.timestamp).toBe(9_000_000_000_000);
    const pk = generatePairKey('1', '2', 's', 's');

    // Missing labelsByPairKey + wrong expectedTs still rejected; correct expectedTs restores note
    useReviewStore.setState({ labelsByPairKey: {}, labelledCount: 0 });
    useReviewStore.getState().markSubmissionPersisted(pk, 'l_bad', rec.timestamp - 1);
    expect(useReviewStore.getState().pendingSubmissions[pk]).toBeDefined();
    useReviewStore.getState().markSubmissionFailed(pk, 'bad', rec.timestamp - 1);
    expect(useReviewStore.getState().pendingSubmissions[pk]?.status).toBe('pending');
    useReviewStore.getState().markSubmissionPersisted(pk, 'l_ok', rec.timestamp);
    expect(useReviewStore.getState().labelsByPairKey[pk]?.note).toBe('KeepNote');

    // markSubmissionFailed without expectedTs succeeds; retryFailedSubmissions with only pending emits 0 store writes
    const p2 = { uid_l: '3', uid_r: '4', src_l: 's', src_r: 's' };
    useReviewStore.getState().recordDecision(p2, 'match');
    let writes = 0;
    const unsub = useReviewStore.subscribe(() => { writes += 1; });
    await useReviewStore.getState().retryFailedSubmissions(async () => {});
    unsub();
    expect(writes).toBe(0);

    const pk2 = generatePairKey('3', '4', 's', 's');
    useReviewStore.getState().markSubmissionFailed(pk2, 'no-ts-err');
    expect(useReviewStore.getState().pendingSubmissions[pk2]?.status).toBe('failed');

    // Re-recording & re-failing entry #2 during entry #1 retry changes timestamp -> entry #2 skipped
    const p3 = { uid_l: '5', uid_r: '6', src_l: 's', src_r: 's' };
    const r3 = useReviewStore.getState().recordDecision(p3, 'match');
    const pk3 = generatePairKey('5', '6', 's', 's');
    useReviewStore.getState().markSubmissionFailed(pk3, 'err3', r3.timestamp);
    const retried: string[] = [];
    await useReviewStore.getState().retryFailedSubmissions(async (entry) => {
      retried.push(entry.uid_l);
      if (entry.uid_l === '3') {
        vi.spyOn(Date, 'now').mockReturnValue(9_000_000_000_500);
        const newer = useReviewStore.getState().recordDecision(p3, 'non_match');
        useReviewStore.getState().markSubmissionFailed(pk3, 'newer-err', newer.timestamp);
      }
    });
    expect(retried).toEqual(['3']);
  });
});

describe('useJobStore: hydrateJobs resumable terminal transitions (T8-01)', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('transitions resumed interrupted/failed/cancelled jobs to queued, running, completed, or newer failed while blocking stale pre-cancel snapshots', () => {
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

describe('workspacePersistence: cache eviction, linkMode invalidation & rapid rollback baselines (PA1-A8-01, PA2-A8-01, P2-A8-02)', () => {
  beforeEach(resetStores);
  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('cancels and removes project-scoped caches in closeActiveWorkspace while keeping shell caches and respecting close errors', async () => {
    const qc = new QueryClient();
    qc.setQueryData(queryKeys.projects.config(), { name: 'OldProj' });
    qc.setQueryData(queryKeys.tables.all, [{ name: 'raw_a' }]);
    qc.setQueryData(queryKeys.outputs.all, [{ cluster_id: 'c1' }]);
    qc.setQueryData(['get', '/api/v1/comparisons', undefined], [{ column: 'first_name' }]);
    qc.setQueryData(queryKeys.system.info(), { version: '0.4.0' });
    qc.setQueryData(queryKeys.projects.list(), []);
    qc.setQueryData(['get', '/api/v1/projects/datasets', undefined], [{ id: 'fake_1000' }]);

    const cancelSpy = vi.spyOn(qc, 'cancelQueries');
    const removeSpy = vi.spyOn(qc, 'removeQueries');
    vi.spyOn(showToast, 'info').mockReturnValue('i');
    vi.spyOn(showToast, 'error').mockReturnValue('e');

    useUIStore.getState().setSelectedProject('p_mem', {
      id: 'p_mem', name: 'MemProj', path: 'C:/mem', linkMode: 'dedupe_only',
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0,
    });

    expect(await closeActiveWorkspace(mockReqClient(async () => { throw new Error('locked'); }), qc)).toBe(false);
    expect(qc.getQueryData(queryKeys.tables.all)).toEqual([{ name: 'raw_a' }]);

    expect(await closeActiveWorkspace(mockReqClient(async () => ({})), qc)).toBe(true);
    expect(cancelSpy).toHaveBeenCalled();
    expect(removeSpy).toHaveBeenCalled();
    expect(qc.getQueryData(queryKeys.projects.config())).toBeUndefined();
    expect(qc.getQueryData(queryKeys.tables.all)).toBeUndefined();
    expect(qc.getQueryData(queryKeys.outputs.all)).toBeUndefined();
    expect(qc.getQueryData(['get', '/api/v1/comparisons', undefined])).toBeUndefined();
    expect(qc.getQueryData(queryKeys.system.info())).toEqual({ version: '0.4.0' });
    expect(qc.getQueryData(['get', '/api/v1/projects/datasets', undefined])).toEqual([{ id: 'fake_1000' }]);
  });

  it('invalidates config & matching caches in persistLinkModeChange and preserves confirmed rollback baseline across rapid toggles', async () => {
    vi.spyOn(showToast, 'success').mockReturnValue('ok');
    vi.spyOn(showToast, 'error').mockReturnValue('err');
    const qc = new QueryClient();
    setActiveQueryClient(qc);
    const invSpy = vi.spyOn(qc, 'invalidateQueries');

    useUIStore.getState().setSelectedProject('p_rapid', {
      id: 'p_rapid', name: 'Rapid', path: 'C:/r', linkMode: 'dedupe_only', seed: 42,
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0,
    });
    useUIStore.getState().setStageStatus('matching', 'done');

    await persistLinkModeChange(mockReqClient(async () => ({})), 'link_only');
    for (const key of [queryKeys.projects.config(), queryKeys.training.all, queryKeys.charts.all, queryKeys.dashboard.all, queryKeys.outputs.all, queryKeys.predict.all]) {
      expect(invSpy).toHaveBeenCalledWith({ queryKey: key });
    }

    // Confirmed baseline is now link_only + matching='stale'; set matching='done' to verify status restoration too
    useUIStore.getState().setStageStatus('matching', 'done');
    let rejectFirstLm!: (e: Error) => void;
    const pLm1 = persistLinkModeChange(mockReqClient(() => new Promise((_, r) => { rejectFirstLm = r; })), 'link_and_dedupe');
    const pLm2 = persistLinkModeChange(mockReqClient(async () => { throw new Error('fail-c'); }), 'dedupe_only');
    await pLm2;
    rejectFirstLm(new Error('late-b'));
    await pLm1;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');

    // Same rapid A -> B -> C test for persistSeedChange (42 -> 100 pending -> 200 fails => rolls back to confirmed 42)
    let rejectFirstSeed!: (e: Error) => void;
    const pSd1 = persistSeedChange(mockReqClient(() => new Promise((_, r) => { rejectFirstSeed = r; })), 100, qc);
    const pSd2 = persistSeedChange(mockReqClient(async () => { throw new Error('fail-seed-c'); }), 200, qc);
    await pSd2;
    rejectFirstSeed(new Error('late-seed-b'));
    await pSd1;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(42);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
  });
});

describe('useUIStore: single store write on system theme resetUIStore (PA2-A8-05)', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('commits a single Zustand state update when resetUIStore restores system theme preference', () => {
    localStorage.setItem('fuse_theme', 'system');
    let updates = 0;
    const unsub = useUIStore.subscribe(() => {
      updates += 1;
    });
    useUIStore.getState().resetUIStore();
    unsub();
    expect(updates).toBe(1);
    expect(useUIStore.getState().themePreference).toBe('system');
  });
});

describe('workspacePersistence: out-of-order PUT failure then older PUT success', () => {
  beforeEach(resetStores);
  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('restores seq 1 state, marks downstream stale, updates baseline, and invalidates caches when seq 2 fails before seq 1 succeeds', async () => {
    vi.spyOn(showToast, 'success').mockReturnValue('ok');
    vi.spyOn(showToast, 'error').mockReturnValue('err');
    const qc = new QueryClient();
    setActiveQueryClient(qc);
    const invSpy = vi.spyOn(qc, 'invalidateQueries');

    useUIStore.getState().setSelectedProject('p_ooo', {
      id: 'p_ooo', name: 'OutOfOrder', path: 'C:/ooo', linkMode: 'dedupe_only', seed: 42,
      activeModelVersion: 1, isModelApplied: true, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0,
    });
    useUIStore.getState().setStageStatus('matching', 'done');
    useUIStore.getState().setStageStatus('outputs', 'ready');

    let resolveLm1!: (v: unknown) => void;
    let rejectLm2!: (e: Error) => void;
    const pLm1 = persistLinkModeChange(mockReqClient(() => new Promise((r) => { resolveLm1 = r; })), 'link_only', qc);
    const pLm2 = persistLinkModeChange(mockReqClient(() => new Promise((_, r) => { rejectLm2 = r; })), 'link_and_dedupe', qc);

    // seq 2 (B -> C) fails first -> rolls back to A ('dedupe_only') & restores 'done'/'ready'
    rejectLm2(new Error('fail-seq2'));
    await pLm2;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('dedupe_only');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(invSpy).not.toHaveBeenCalled();

    // seq 1 (A -> B) succeeds later -> applies B ('link_only'), marks downstream stale, invalidates caches
    resolveLm1({});
    await pLm1;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('stale');
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });

    // Subsequent failure (B -> C) rolls back to confirmed B ('link_only'), not A
    await persistLinkModeChange(mockReqClient(async () => { throw new Error('fail-seq3'); }), 'link_and_dedupe', qc);
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');

    // Same out-of-order seq 2 fail -> seq 1 succeed verification for persistSeedChange
    invSpy.mockClear();
    useUIStore.getState().setStageStatus('matching', 'done');
    let resolveSd1!: (v: unknown) => void;
    let rejectSd2!: (e: Error) => void;
    const pSd1 = persistSeedChange(mockReqClient(() => new Promise((r) => { resolveSd1 = r; })), 777, qc);
    const pSd2 = persistSeedChange(mockReqClient(() => new Promise((_, r) => { rejectSd2 = r; })), 999, qc);
    rejectSd2(new Error('fail-seed-seq2'));
    await pSd2;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(42);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');

    resolveSd1({});
    await pSd1;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(777);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });
  });

  it('drops absent ghost active jobs in hydrateJobs (F-065) and blocks A->B->A retryFailedSubmissions race (F-066)', async () => {
    // F-065: Ghost running job from previous project absent in snapshot is pruned
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.started', job_id: 'ghost_prev_proj', kind: 'profile', progress: 0.4 });
    expect(useJobStore.getState().activeJobIds).toContain('ghost_prev_proj');
    js.hydrateJobs([
      { id: 'cur_active', kind: 'normalize', status: 'running', progress: 0.2, created_at: '2026-11-01T00:00:00Z' },
    ]);
    expect(useJobStore.getState().activeJobIds).toEqual(['cur_active']);
    expect(useJobStore.getState().jobs['ghost_prev_proj']).toBeUndefined();

    // F-066: A -> B -> A switch during retryFailedSubmissions aborts via projectStateEpoch
    useUIStore.getState().setSelectedProject('proj_a');
    useReviewStore.getState().setCandidatePairs([
      { uid_l: '1', uid_r: '2', src_l: 'src', src_r: 'src' },
      { uid_l: '3', uid_r: '4', src_l: 'src', src_r: 'src' },
    ]);
    useReviewStore.getState().recordDecision({ uid_l: '1', uid_r: '2', src_l: 'src', src_r: 'src' }, 'match');
    useReviewStore.getState().recordDecision({ uid_l: '3', uid_r: '4', src_l: 'src', src_r: 'src' }, 'match');
    useReviewStore.getState().markSubmissionFailed(generatePairKey('1', '2', 'src', 'src'), 'offline');
    useReviewStore.getState().markSubmissionFailed(generatePairKey('3', '4', 'src', 'src'), 'offline');
    let persistedCount = 0;
    let releaseFirst!: () => void;
    let markFirstStarted!: () => void;
    const firstStarted = new Promise<void>((r) => { markFirstStarted = r; });
    const persistFn = async () => {
      persistedCount += 1;
      if (persistedCount === 1) {
        markFirstStarted();
        await new Promise<void>((r) => { releaseFirst = r; });
      }
    };
    const retryPromise = useReviewStore.getState().retryFailedSubmissions(persistFn);
    await firstStarted;

    // Switch A -> B -> A while first item is in flight
    useUIStore.getState().setSelectedProject('proj_b');
    useUIStore.getState().setSelectedProject('proj_a');
    releaseFirst();
    await retryPromise;
    expect(persistedCount).toBe(1);

    // F-088: useJobStore.clearJobs() settles active waitForJob watcher cleanly via storeClearSeq
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'job_clear_wait', kind: 'profile', progress: 0.1 });
    const dummyClient = new ApiClient({ port: 8001, baseUrl: 'http://127.0.0.1:8001/api/v1', token: 't' });
    const clearWait = waitForJob(dummyClient, 'job_clear_wait', () => false, 60_000);
    useJobStore.getState().clearJobs();
    await expect(clearWait).resolves.toBeUndefined();
  });
});
