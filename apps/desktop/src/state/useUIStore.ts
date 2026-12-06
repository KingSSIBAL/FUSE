import { create } from 'zustand';
import { registerStaleHandler, registerProjectIdGetter } from '@/lib/columnUtils';
import { useReviewStore } from './useReviewStore';
import {
  applyDocumentZoom,
  bindSystemThemeListener,
  CLEARED,
  clearSystemThemeListener,
  computeDisplayZoomState,
  deriveStatuses,
  detectCompactScaledScreen,
  FUSE_FIT_ZOOM_KEY,
  FUSE_FIT_ZOOM_NOTICE_KEY,
  FUSE_THEME_KEY,
  makeMeta,
  normVer,
  readStoredThemePreference,
  resolveNextStepGuidance,
  SUB_STEPS,
  writeStorage,
} from './uiDisplayPrefs';
import type {
  DocsModalPayload,
  IncrementalBridgeClusterSnap,
  IncrementalBridgeItemSnap,
  IncrementalSessionSnapshot,
  IncrementalStatsSnap,
  IngestSubStep,
  LinkMode,
  MatchingSubStep,
  ModalType,
  NextStepGuidance,
  OutputsSubStep,
  PipelineStage,
  PipelineSubStep,
  ProjectMetadata,
  ProjectsSubStep,
  ReviewSubStep,
  StageStatus,
  StageStatusRecord,
  ThemeMode,
  ThemePreference,
  UIState,
} from './uiStoreTypes';

export type {
  DocsModalPayload,
  IncrementalBridgeClusterSnap,
  IncrementalBridgeItemSnap,
  IncrementalSessionSnapshot,
  IncrementalStatsSnap,
  IngestSubStep,
  LinkMode,
  MatchingSubStep,
  ModalType,
  NextStepGuidance,
  OutputsSubStep,
  PipelineStage,
  PipelineSubStep,
  ProjectMetadata,
  ProjectsSubStep,
  ReviewSubStep,
  StageStatus,
  StageStatusRecord,
  ThemeMode,
  ThemePreference,
  UIState,
};
export { detectCompactScaledScreen };

let projectStateEpoch = 0;
export const getProjectStateEpoch = (): number => projectStateEpoch;

const initialPref = readStoredThemePreference();
const initialZoom = computeDisplayZoomState();
applyDocumentZoom(initialZoom.fitToScreenZoom);

export const useUIStore = create<UIState>()((set, get) => {
  const syncSystemScheme = (dark: boolean): void => {
    if (get().themePreference === 'system') set({ theme: dark ? 'dark' : 'light' });
  };

  const applyThemePreference = (pref: ThemePreference, persist: boolean): void => {
    if (persist) writeStorage(FUSE_THEME_KEY, pref);
    if (pref === 'system') {
      const resolved = bindSystemThemeListener(syncSystemScheme);
      set({ themePreference: 'system', theme: resolved });
      return;
    }
    clearSystemThemeListener();
    set({ themePreference: pref, theme: pref });
  };

  const initialEffectiveTheme: ThemeMode =
    initialPref === 'system' ? bindSystemThemeListener(syncSystemScheme) : initialPref;

  return {
    ...CLEARED,
    activeModal: null,
    modalPayload: null,
    commandPaletteOpen: false,
    sidebarCollapsed: false,
    theme: initialEffectiveTheme,
    themePreference: initialPref,
    fitToScreenZoom: initialZoom.fitToScreenZoom,
    fitToScreenNoticeOpen: initialZoom.fitToScreenNoticeOpen,
    setTheme: (pref) => applyThemePreference(pref, true),
    setThemePreference: (pref) => applyThemePreference(pref, true),
    toggleTheme: () => applyThemePreference(get().theme === 'dark' ? 'light' : 'dark', true),
    setFitToScreenZoom: (enabled) => {
      writeStorage(FUSE_FIT_ZOOM_KEY, String(enabled));
      if (!enabled) writeStorage(FUSE_FIT_ZOOM_NOTICE_KEY, 'true');
      applyDocumentZoom(enabled);
      set({ fitToScreenZoom: enabled, ...(enabled ? {} : { fitToScreenNoticeOpen: false }) });
    },
    dismissFitToScreenNotice: () => {
      writeStorage(FUSE_FIT_ZOOM_NOTICE_KEY, 'true');
      set({ fitToScreenNoticeOpen: false });
    },
    hydrateDisplayPreferences: () => {
      const nextZoom = computeDisplayZoomState();
      applyDocumentZoom(nextZoom.fitToScreenZoom);
      set(nextZoom);
    },
    isStageUnlocked: (st) => {
      const { selectedProject, projectMetadata: m } = get();
      if (st === 'projects') return true;
      if (!selectedProject || !m) return false;
      if (st === 'ingest') return true;
      if (st === 'matching') return m.hasSources && m.isNormalized;
      if (st === 'review') return m.hasPredictions;
      return m.hasClusters;
    },
    setActiveStage: (stage, subStep) => {
      if (!get().isStageUnlocked(stage)) return false;
      set((s) => ({
        activeStage: stage,
        activeSubStep: subStep ? { ...s.activeSubStep, [stage]: subStep } : s.activeSubStep,
        isFocusMode: stage === 'review' ? s.isFocusMode : false,
      }));
      return true;
    },
    setActiveSubStep: (stage, subStep) => set((s) => ({ activeSubStep: { ...s.activeSubStep, [stage]: subStep } })),
    setSelectedProject: (id, metadata) => {
      if (!id) {
        projectStateEpoch += 1;
        set(CLEARED);
        return;
      }
      const switched = id !== get().selectedProject;
      if (switched) projectStateEpoch += 1;
      const m = metadata ?? makeMeta(id);
      const reset = switched
        ? {
            isFocusMode: false,
            pendingAction: null,
            manualThresholdProject: null,
            activeSubStep: SUB_STEPS,
            incrementalSession: null,
          }
        : {};
      set({
        selectedProject: id,
        currentProjectId: id,
        projectMetadata: m,
        activeStage: 'ingest',
        stageStatuses: deriveStatuses(m),
        ...reset,
      });
    },
    updateProjectMetadata: (partial) =>
      set((s) => {
        if (!s.projectMetadata) return s;
        const meta = { ...s.projectMetadata, ...partial };
        const derived = deriveStatuses(meta);
        const next = { ...s.stageStatuses };
        for (const st of Object.keys(derived) as PipelineStage[]) {
          if (derived[st].status === 'locked' || (next[st].status !== 'stale' && next[st].status !== 'running')) {
            next[st] = derived[st];
          }
        }
        const prevVer = s.projectMetadata.activeModelVersion;
        const nextVer = meta.activeModelVersion;
        const clearManual =
          (prevVer != null && nextVer != null && normVer(nextVer) !== normVer(prevVer)) ||
          (!s.projectMetadata.isModelApplied && meta.isModelApplied);
        return { projectMetadata: meta, stageStatuses: next, ...(clearManual ? { manualThresholdProject: null } : {}) };
      }),
    setStageStatus: (stage, status, reason, origin) =>
      set((s) => ({
        stageStatuses: {
          ...s.stageStatuses,
          [stage]: { status, reason, ...(origin ? { origin } : {}) },
        },
      })),
    setManualThresholdProject: (manualThresholdProject) => set({ manualThresholdProject }),
    openModal: (modalId, payload = null) =>
      set({
        activeModal: modalId,
        modalPayload: payload,
        commandPaletteOpen: modalId === 'command_palette',
      }),
    closeModal: () => set({ activeModal: null, modalPayload: null, commandPaletteOpen: false }),
    setCommandPaletteOpen: (open) =>
      set((s) => ({
        commandPaletteOpen: open,
        activeModal: open ? 'command_palette' : s.activeModal === 'command_palette' ? null : s.activeModal,
      })),
    setSidebarCollapsed: (collapsed) => {
      if (get().sidebarCollapsed !== collapsed) set({ sidebarCollapsed: collapsed });
    },
    toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
    setFocusMode: (isFocusMode) => set({ isFocusMode }),
    setPendingAction: (pendingAction) => set({ pendingAction }),
    setIncrementalSession: (incrementalSession) => set({ incrementalSession }),
    resetUIStore: () => {
      projectStateEpoch += 1;
      clearSystemThemeListener();
      const pref = readStoredThemePreference();
      const resolvedTheme = pref === 'system' ? bindSystemThemeListener(syncSystemScheme) : pref;
      const zoomState = computeDisplayZoomState();
      applyDocumentZoom(zoomState.fitToScreenZoom);
      set({
        ...CLEARED,
        activeModal: null,
        modalPayload: null,
        commandPaletteOpen: false,
        sidebarCollapsed: false,
        themePreference: pref,
        theme: resolvedTheme,
        ...zoomState,
      });
    },
    getNextStepGuidance: () => {
      const { selectedProject, projectMetadata, stageStatuses } = get();
      return resolveNextStepGuidance(
        selectedProject,
        projectMetadata,
        stageStatuses.outputs,
        useReviewStore.getState().labelledCount,
      );
    },
  };
});

registerStaleHandler((stage, reason) => {
  if (stage === 'normalize') useUIStore.getState().updateProjectMetadata({ isNormalized: false });
  const targets: readonly PipelineStage[] =
    stage === 'review'
      ? ['outputs']
      : stage === 'train' || stage === 'predict'
        ? ['review', 'outputs']
        : ['matching', 'review', 'outputs'];
  for (const st of targets) {
    if (useUIStore.getState().isStageUnlocked(st)) useUIStore.getState().setStageStatus(st, 'stale', reason, stage);
  }
});

registerProjectIdGetter(() => useUIStore.getState().selectedProject);

export {
  clampSeed,
  closeActiveWorkspace,
  invalidateMatchingCaches,
  persistLinkModeChange,
  persistSeedChange,
  setActiveQueryClient,
} from './workspacePersistence';
