import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { markDownstreamStale } from '@/lib/columnUtils';
import { useJobProgressStore } from './useJobProgressStore';
import { useJobStore } from './useJobStore';
import { useReviewStore } from './useReviewStore';
import { useUIStore, detectCompactScaledScreen } from './useUIStore';
import { applyDocumentZoom } from './uiDisplayPrefs';

function resetStores(): void {
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useReviewStore.getState().resetReviewStore();
}

describe('useUIStore: compact scaled screen bounds & stored zoom/theme preferences', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
    document.documentElement.style.zoom = '';
    document.documentElement.style.fontSize = '';
  });

  it('enforces detectCompactScaledScreen bounds and stored zoom states', () => {
    const origScreen = Object.getOwnPropertyDescriptor(window, 'screen');
    const origDpr = Object.getOwnPropertyDescriptor(window, 'devicePixelRatio');
    const origInnerW = Object.getOwnPropertyDescriptor(window, 'innerWidth');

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
      expect(document.documentElement.style.fontSize).toBe('85%');
      expect(document.documentElement.style.zoom).toBe('');

      localStorage.setItem('fuse_fit_to_screen_zoom', 'false');
      useUIStore.getState().resetUIStore();
      expect(useUIStore.getState().fitToScreenZoom).toBe(false);
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(false);
      expect(document.documentElement.style.fontSize).toBe('');
      expect(document.documentElement.style.zoom).toBe('');

      localStorage.removeItem('fuse_fit_zoom_notice_dismissed');
      useUIStore.setState({ fitToScreenNoticeOpen: true });
      useUIStore.getState().setFitToScreenZoom(true);
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(true);
      expect(localStorage.getItem('fuse_fit_zoom_notice_dismissed')).toBeNull();
      useUIStore.getState().setFitToScreenZoom(false);
      expect(useUIStore.getState().fitToScreenNoticeOpen).toBe(false);
      expect(localStorage.getItem('fuse_fit_zoom_notice_dismissed')).toBe('true');
    } finally {
      if (origScreen) Object.defineProperty(window, 'screen', origScreen);
      if (origDpr) Object.defineProperty(window, 'devicePixelRatio', origDpr);
      if (origInnerW) Object.defineProperty(window, 'innerWidth', origInnerW);
    }
  });

  it('persists theme preference without redundant localStorage writes on reset', () => {
    const origMatchMedia = window.matchMedia;
    const setItemSpy = vi.spyOn(Storage.prototype, 'setItem');
    const listeners: Array<(ev: MediaQueryListEvent) => void> = [];

    try {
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
      window.matchMedia = origMatchMedia;
    }
  });
});

describe('useUIStore: modals, command palette & sidebar controls', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('verifies modal, command palette, and sidebar state transitions', () => {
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
  });
});

describe('useUIStore: subSteps, normVer anchoring, staleness & guidance flags', () => {
  beforeEach(resetStores);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('verifies stage unlock defaults, subStep selection, normVer anchor, and guidance flags', () => {
    const ui = useUIStore.getState();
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

    ui.updateProjectMetadata({ hasClusters: true });
    ui.setStageStatus('matching', 'running');
    ui.setStageStatus('review', 'stale', 'Need rescore');
    ui.updateProjectMetadata({ labelCount: 1 });
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('running');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('stale');

    ui.setStageStatus('matching', 'done');
    ui.setStageStatus('review', 'ready');
    ui.setStageStatus('outputs', 'ready');
    markDownstreamStale('review', 'New labels');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('ready');
    expect(useUIStore.getState().stageStatuses.outputs).toEqual({
      status: 'stale',
      reason: 'New labels',
      origin: 'review',
    });
    expect(ui.getNextStepGuidance()).toMatchObject({ actionLabel: 'Predict & Cluster', runsAction: true });

    markDownstreamStale('normalize', 'Macro edited');
    expect(useUIStore.getState().projectMetadata?.isNormalized).toBe(false);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('locked');

    ui.updateProjectMetadata({
      isNormalized: true,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });
    expect(ui.getNextStepGuidance()).toMatchObject({ actionLabel: 'Train Model', runsAction: true });
    ui.updateProjectMetadata({ hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 0 });
    ui.setStageStatus('outputs', 'ready');
    expect(ui.getNextStepGuidance()).toMatchObject({ actionLabel: 'Start Review Round', runsAction: true });
  });

  it('covers 1v2 normVer anchor, dark/invalid stored theme, preserve subStep, and predict staleness', () => {
    localStorage.setItem('fuse_theme', 'dark');
    useUIStore.getState().resetUIStore();
    expect(useUIStore.getState().themePreference).toBe('dark');
    expect(useUIStore.getState().theme).toBe('dark');

    localStorage.setItem('fuse_theme', 'unknown');
    useUIStore.getState().resetUIStore();
    expect(useUIStore.getState().themePreference).toBe('light');

    const ui = useUIStore.getState();
    ui.setSelectedProject('p_u2', {
      id: 'p_u2',
      name: 'U2',
      path: 'C:/u2',
      linkMode: 'dedupe_only',
      activeModelVersion: '1v2',
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 1,
    });
    ui.setManualThresholdProject('p_u2');
    ui.updateProjectMetadata({ activeModelVersion: '12' });
    expect(useUIStore.getState().manualThresholdProject).toBeNull();

    ui.setActiveSubStep('review', 'rounds');
    expect(ui.setActiveStage('review')).toBe(true);
    expect(useUIStore.getState().activeSubStep.review).toBe('rounds');

    ui.setStageStatus('matching', 'done');
    ui.setStageStatus('review', 'ready');
    ui.setStageStatus('outputs', 'ready');
    markDownstreamStale('predict', 'Predictions updated');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('stale');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('stale');

    ui.setStageStatus('matching', 'stale', 'Edited');
    ui.updateProjectMetadata({ hasSources: false });
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('locked');
  });
});

describe('applyDocumentZoom root font-size scaling', () => {
  afterEach(() => {
    const rootStyle = document.documentElement.style as CSSStyleDeclaration & { zoom: string };
    rootStyle.zoom = '';
    rootStyle.fontSize = '';
  });

  it('uses root font-size scaling (85%) and clears CSS zoom', () => {
    const rootStyle = document.documentElement.style as CSSStyleDeclaration & { zoom: string };
    rootStyle.zoom = '0.85';
    applyDocumentZoom(true);
    expect(rootStyle.zoom).toBe('');
    expect(rootStyle.fontSize).toBe('85%');
    applyDocumentZoom(false);
    expect(rootStyle.zoom).toBe('');
    expect(rootStyle.fontSize).toBe('');
  });

  it('initializes defaults, zoom, and columnUtils registrations on fresh module import', async () => {
    const origScreen = Object.getOwnPropertyDescriptor(window, 'screen');
    const origDpr = Object.getOwnPropertyDescriptor(window, 'devicePixelRatio');
    const origInnerW = Object.getOwnPropertyDescriptor(window, 'innerWidth');
    Object.defineProperty(window, 'screen', { value: { width: 1366, height: 768 }, configurable: true });
    Object.defineProperty(window, 'devicePixelRatio', { value: 1.25, configurable: true });
    Object.defineProperty(window, 'innerWidth', { value: 1093, configurable: true });

    try {
      vi.resetModules();
      const { useUIStore: freshUI } = await import('./useUIStore');
      const { markDownstreamStale: freshMarkStale, getRegisteredProjectId: freshGetProjId } = await import(
        '@/lib/columnUtils'
      );

      expect(freshUI.getState().commandPaletteOpen).toBe(false);
      expect(freshUI.getState().sidebarCollapsed).toBe(false);
      expect(document.documentElement.style.fontSize).toBe('85%');
      expect(freshGetProjId()).toBeNull();

      freshUI.getState().setSelectedProject('proj_fresh', {
        id: 'proj_fresh',
        name: 'Fresh',
        path: 'C:/fresh',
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
      expect(freshGetProjId()).toBe('proj_fresh');
      freshMarkStale('blocking', 'Fresh edit');
      expect(freshUI.getState().stageStatuses.matching.status).toBe('stale');
    } finally {
      vi.resetModules();
      if (origScreen) Object.defineProperty(window, 'screen', origScreen);
      if (origDpr) Object.defineProperty(window, 'devicePixelRatio', origDpr);
      if (origInnerW) Object.defineProperty(window, 'innerWidth', origInnerW);
    }
  });
});
