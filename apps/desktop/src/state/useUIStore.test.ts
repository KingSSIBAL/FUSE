import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { markDownstreamStale, getRegisteredProjectId } from '@/lib/columnUtils';
import { useJobProgressStore } from './useJobProgressStore';
import { useJobStore } from './useJobStore';
import { useReviewStore } from './useReviewStore';
import { useUIStore, getProjectStateEpoch, persistLinkModeChange } from './useUIStore';

function resetStores(): void {
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useReviewStore.getState().resetReviewStore();
}

const mockReqClient = (fn: (path: string, body: never) => Promise<unknown>) =>
  ({
    requestRaw: async (url: string, opts?: RequestInit) => ({
      data:
        typeof opts?.body === 'string'
          ? await fn(url, JSON.parse(opts.body) as never)
          : await (fn as (path: string) => Promise<unknown>)(url),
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
      expect(schemeListeners).toHaveLength(1);

      localStorage.setItem('fuse_theme', 'light');
      useUIStore.getState().resetUIStore();
      expect(useUIStore.getState().themePreference).toBe('light');
      expect(useUIStore.getState().theme).toBe('light');
      expect(schemeListeners).toHaveLength(0);

      useUIStore.getState().setTheme('system');
      expect(schemeListeners).toHaveLength(1);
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
      expect(document.documentElement.style.fontSize).toBe('85%');
      expect(document.documentElement.style.zoom).toBe('');

      useUIStore.getState().dismissFitToScreenNotice();
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(false);
      expect(localStorage.getItem('fuse_fit_zoom_notice_dismissed')).toBe('true');

      useUIStore.getState().hydrateDisplayPreferences();
      expect(useUIStore.getState().fitToScreenZoom).toBe(true);
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(false);

      useUIStore.getState().setFitToScreenZoom(false);
      expect(useUIStore.getState().fitToScreenZoom).toBe(false);
      expect(document.documentElement.style.fontSize).toBe('');
      expect(document.documentElement.style.zoom).toBe('');
      expect(localStorage.getItem('fuse_fit_to_screen_zoom')).toBe('false');

      useUIStore.getState().hydrateDisplayPreferences();
      expect(useUIStore.getState().fitToScreenZoom).toBe(false);
    } finally {
      if (origScreen) Object.defineProperty(window, 'screen', origScreen);
      if (origDpr) Object.defineProperty(window, 'devicePixelRatio', origDpr);
      if (origInnerW) Object.defineProperty(window, 'innerWidth', origInnerW);
      document.documentElement.style.zoom = '';
      document.documentElement.style.fontSize = '';
    }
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
    ui.setIncrementalSession({
      projectId: 'proj_a',
      bridges: [],
      stats: { newRecordsIngested: 1, directlyAttached: 1, newSingletons: 0, bridgeItemsQueued: 0 },
      filePath: 'C:/inc.csv',
      sourceName: 'src_inc',
      modelVersion: 'v1',
      userPickedModel: false,
      hasRunStats: true,
    });
    expect(useUIStore.getState().incrementalSession?.sourceName).toBe('src_inc');

    const epochBeforeSameSelect = getProjectStateEpoch();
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
    expect(getProjectStateEpoch()).toBe(epochBeforeSameSelect);
    expect(useUIStore.getState().isFocusMode).toBe(true);
    expect(useUIStore.getState().pendingAction).toBe('predict');
    expect(useUIStore.getState().activeSubStep.review).toBe('rounds');
    expect(useUIStore.getState().incrementalSession?.sourceName).toBe('src_inc');

    ui.setActiveStage('review', 'queue');
    expect(useUIStore.getState().isFocusMode).toBe(true);

    ui.setActiveStage('matching');
    expect(useUIStore.getState().isFocusMode).toBe(false);

    ui.setSelectedProject('proj_b');
    expect(getProjectStateEpoch()).toBe(epochBeforeSameSelect + 1);
    expect(useUIStore.getState().pendingAction).toBeNull();
    expect(useUIStore.getState().incrementalSession).toBeNull();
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

describe('useUIStore: single store write on system theme resetUIStore (PA2-A8-05)', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('commits a single Zustand state update and increments projectStateEpoch when resetUIStore restores system theme preference', () => {
    localStorage.setItem('fuse_theme', 'system');
    const epochBefore = getProjectStateEpoch();
    let updates = 0;
    const unsub = useUIStore.subscribe(() => {
      updates += 1;
    });
    useUIStore.getState().resetUIStore();
    unsub();
    expect(updates).toBe(1);
    expect(getProjectStateEpoch()).toBe(epochBefore + 1);
    expect(useUIStore.getState().themePreference).toBe('system');
  });
});
