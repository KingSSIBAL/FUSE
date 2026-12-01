import { create } from 'zustand';
import type { QueryClient } from '@tanstack/react-query';
import type { ApiClient } from '@/api/client';
import { queryKeys } from '@/api/queryKeys';
import { registerStaleHandler, registerProjectIdGetter, type StaleOriginStage } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from './useJobProgressStore';
import { useJobStore } from './useJobStore';
import { useReviewStore } from './useReviewStore';

export type PipelineStage = 'projects' | 'ingest' | 'matching' | 'review' | 'outputs';
export type StageStatus = 'not_started' | 'ready' | 'done' | 'stale' | 'running' | 'locked';
export type ThemeMode = 'light' | 'dark';
export type ThemePreference = 'light' | 'dark' | 'system';
export type ModalType = 'intro' | 'new_project' | 'splink_preset' | 'shortcuts' | 'command_palette' | 'sql_console' | 'about' | 'docs';
export interface DocsModalPayload {
  tab?: 'quickstart' | 'stages' | 'glossary' | 'sql' | undefined;
  stage?: PipelineStage | undefined;
  term?: string | undefined;
}
export type IngestSubStep = 'sources' | 'mapping' | 'profile' | 'macros' | 'diff' | 'libraries';
export type MatchingSubStep = 'blocking' | 'comparisons' | 'training' | 'diagnostics' | 'predict';
export type ReviewSubStep = 'queue' | 'rounds' | 'dashboard';
export type OutputsSubStep = 'clusters' | 'graph' | 'export' | 'incremental';
export type ProjectsSubStep = 'recent' | 'settings' | 'list';
export type PipelineSubStep = IngestSubStep | MatchingSubStep | ReviewSubStep | OutputsSubStep | ProjectsSubStep;
export type LinkMode = 'dedupe_only' | 'link_only' | 'link_and_dedupe';
export interface StageStatusRecord { status: StageStatus; reason?: string | undefined; origin?: StaleOriginStage | undefined; }
export interface NextStepGuidance { message: string; actionLabel: string; targetStage: PipelineStage; targetSubStep?: PipelineSubStep | undefined; runsAction?: boolean | undefined; }
export interface ProjectMetadata { id: string; name: string; path: string; linkMode: LinkMode; seed?: number | undefined; activeModelVersion: string | number | null; isModelApplied: boolean; hasSources: boolean; isProfiled: boolean; isNormalized: boolean; hasModel: boolean; hasPredictions: boolean; hasClusters: boolean; labelCount: number; totalRows?: number | undefined; decisionThreshold?: number | undefined; }

export interface UIState {
  activeStage: PipelineStage;
  activeSubStep: Record<PipelineStage, string> & { [key: string]: string };
  stageStatuses: Record<PipelineStage, StageStatusRecord>;
  selectedProject: string | null;
  currentProjectId: string | null;
  projectMetadata: ProjectMetadata | null;
  activeModal: ModalType | null;
  modalPayload: unknown;
  commandPaletteOpen: boolean;
  sidebarCollapsed: boolean;
  isFocusMode: boolean;
  pendingAction: PipelineSubStep | null;
  manualThresholdProject: string | null;
  theme: ThemeMode;
  themePreference: ThemePreference;
  fitToScreenZoom: boolean;
  fitToScreenNoticeOpen: boolean;
  setTheme: (theme: ThemePreference) => void;
  setThemePreference: (pref: ThemePreference) => void;
  toggleTheme: () => void;
  setFitToScreenZoom: (enabled: boolean) => void;
  dismissFitToScreenNotice: () => void;
  hydrateDisplayPreferences: () => void;
  setActiveStage: (stage: PipelineStage, subStep?: string) => boolean;
  setActiveSubStep: (stage: PipelineStage, subStep: string) => void;
  setSelectedProject: (projectId: string | null, metadata?: ProjectMetadata | null) => void;
  updateProjectMetadata: (metadata: Partial<ProjectMetadata>) => void;
  setStageStatus: (stage: PipelineStage, status: StageStatus, reason?: string, origin?: StaleOriginStage) => void;
  setManualThresholdProject: (project: string | null) => void;
  openModal: (modalId: ModalType, payload?: unknown) => void;
  closeModal: () => void;
  setCommandPaletteOpen: (open: boolean) => void;
  setSidebarCollapsed: (collapsed: boolean) => void;
  toggleSidebar: () => void;
  setFocusMode: (active: boolean) => void;
  setPendingAction: (action: PipelineSubStep | null) => void;
  resetUIStore: () => void;
  isStageUnlocked: (stage: PipelineStage) => boolean;
  getNextStepGuidance: () => NextStepGuidance | null;
}

const FUSE_THEME_KEY = 'fuse_theme';
const FUSE_FIT_ZOOM_KEY = 'fuse_fit_to_screen_zoom';
const FUSE_FIT_ZOOM_NOTICE_KEY = 'fuse_fit_zoom_notice_dismissed';

const SUB_STEPS: Record<PipelineStage, string> = { projects: 'list', ingest: 'sources', matching: 'blocking', review: 'queue', outputs: 'clusters' };
const LOCKED_STATUSES: Record<PipelineStage, StageStatusRecord> = { projects: { status: 'ready' }, ingest: { status: 'locked', reason: 'Open or create a project first' }, matching: { status: 'locked', reason: 'Complete data ingestion and normalization first' }, review: { status: 'locked', reason: 'Train a model and score candidate pairs first' }, outputs: { status: 'locked', reason: 'Execute clustering at threshold first' } };
const CLEARED = { selectedProject: null, currentProjectId: null, projectMetadata: null, activeStage: 'projects' as PipelineStage, stageStatuses: LOCKED_STATUSES, isFocusMode: false, pendingAction: null, manualThresholdProject: null as string | null, activeSubStep: SUB_STEPS };
const normVer = (v: string | number): string => String(v).replace(/^v/i, '') || '1';
let linkModeSeq = 0;
let seedSeq = 0;
let systemThemeCleanup: (() => void) | null = null;

export const clampSeed = (v: number): number => (Number.isFinite(v) ? Math.max(0, Math.min(2147483647, Math.floor(v))) : 42);
const makeMeta = (id: string): ProjectMetadata => ({ id, name: 'Untitled Project', path: '', linkMode: 'dedupe_only', seed: 42, activeModelVersion: null, isModelApplied: false, hasSources: false, isProfiled: false, isNormalized: false, hasModel: false, hasPredictions: false, hasClusters: false, labelCount: 0 });
const deriveStatuses = (m: ProjectMetadata): Record<PipelineStage, StageStatusRecord> => { const mr = m.hasSources && m.isNormalized; return { projects: { status: 'done' }, ingest: { status: m.hasSources ? (m.isNormalized ? 'done' : 'ready') : 'ready' }, matching: { status: mr ? (m.hasClusters ? 'done' : 'ready') : 'locked', reason: mr ? undefined : 'Complete ingestion first' }, review: { status: m.hasPredictions ? 'ready' : 'locked', reason: m.hasPredictions ? undefined : 'Score candidate pairs first' }, outputs: { status: m.hasClusters ? 'ready' : 'locked', reason: m.hasClusters ? undefined : 'Run clustering first' } }; };

function readStorage(key: string): string | null {
  try {
    return typeof localStorage !== 'undefined' ? localStorage.getItem(key) : null;
  } catch {
    return null;
  }
}

function writeStorage(key: string, value: string): void {
  try {
    if (typeof localStorage !== 'undefined') localStorage.setItem(key, value);
  } catch {
    /* ignore restricted storage */
  }
}

function resolveSystemTheme(): ThemeMode {
  return typeof window !== 'undefined' && typeof window.matchMedia === 'function' && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function readStoredThemePreference(): ThemePreference {
  const raw = readStorage(FUSE_THEME_KEY);
  return raw === 'dark' || raw === 'light' || raw === 'system' ? raw : 'light';
}

function bindSystemThemeListener(onChange: (isDark: boolean) => void): ThemeMode {
  systemThemeCleanup?.();
  systemThemeCleanup = null;
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return 'light';
  const mql = window.matchMedia('(prefers-color-scheme: dark)');
  const handler = (ev: MediaQueryListEvent): void => {
    onChange(ev.matches);
  };
  mql.addEventListener('change', handler);
  systemThemeCleanup = () => {
    mql.removeEventListener('change', handler);
  };
  return mql.matches ? 'dark' : 'light';
}

export function detectCompactScaledScreen(): boolean {
  if (typeof window === 'undefined' || !window.screen) return false;
  return window.screen.width > 0 && window.screen.width <= 1400 && window.devicePixelRatio >= 1.2 && window.innerWidth < 1200;
}

function applyDocumentZoom(enabled: boolean): void {
  if (typeof document !== 'undefined') {
    (document.documentElement.style as CSSStyleDeclaration & { zoom: string }).zoom = enabled ? '0.85' : '';
  }
}

function computeDisplayZoomState(): { fitToScreenZoom: boolean; fitToScreenNoticeOpen: boolean } {
  const stored = readStorage(FUSE_FIT_ZOOM_KEY);
  if (stored === 'true') return { fitToScreenZoom: true, fitToScreenNoticeOpen: false };
  if (stored === 'false') return { fitToScreenZoom: false, fitToScreenNoticeOpen: false };
  const autoZoom = detectCompactScaledScreen();
  const dismissed = readStorage(FUSE_FIT_ZOOM_NOTICE_KEY) === 'true';
  return { fitToScreenZoom: autoZoom, fitToScreenNoticeOpen: autoZoom && !dismissed };
}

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
    systemThemeCleanup?.();
    systemThemeCleanup = null;
    set({ themePreference: pref, theme: pref });
  };

  const initialEffectiveTheme: ThemeMode = initialPref === 'system' ? bindSystemThemeListener(syncSystemScheme) : initialPref;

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
    isStageUnlocked: (st) => { const { selectedProject, projectMetadata: m } = get(); return st === 'projects' ? true : !selectedProject || !m ? false : st === 'ingest' ? true : st === 'matching' ? m.hasSources && m.isNormalized : st === 'review' ? m.hasPredictions : m.hasClusters; },
    setActiveStage: (stage, subStep) => { if (!get().isStageUnlocked(stage)) return false; set((s) => ({ activeStage: stage, activeSubStep: subStep ? { ...s.activeSubStep, [stage]: subStep } : s.activeSubStep, isFocusMode: stage === 'review' ? s.isFocusMode : false })); return true; },
    setActiveSubStep: (stage, subStep) => set((s) => ({ activeSubStep: { ...s.activeSubStep, [stage]: subStep } })),
    setSelectedProject: (id, metadata) => { if (!id) { linkModeSeq += 1; seedSeq += 1; set(CLEARED); return; } const switched = id !== get().selectedProject; if (switched) { linkModeSeq += 1; seedSeq += 1; } const m = metadata ?? makeMeta(id), reset = switched ? { isFocusMode: false, pendingAction: null, manualThresholdProject: null, activeSubStep: SUB_STEPS } : {}; set({ selectedProject: id, currentProjectId: id, projectMetadata: m, activeStage: 'ingest', stageStatuses: deriveStatuses(m), ...reset }); },
    updateProjectMetadata: (partial) => set((s) => {
      if (!s.projectMetadata) return s;
      const meta = { ...s.projectMetadata, ...partial }, derived = deriveStatuses(meta), next = { ...s.stageStatuses };
      for (const st of Object.keys(derived) as PipelineStage[]) if (derived[st].status === 'locked' || (next[st].status !== 'stale' && next[st].status !== 'running')) next[st] = derived[st];
      const prevVer = s.projectMetadata.activeModelVersion, nextVer = meta.activeModelVersion;
      const clearManual = (prevVer != null && nextVer != null && normVer(nextVer) !== normVer(prevVer)) || (!s.projectMetadata.isModelApplied && meta.isModelApplied);
      return { projectMetadata: meta, stageStatuses: next, ...(clearManual ? { manualThresholdProject: null } : {}) };
    }),
    setStageStatus: (stage, status, reason, origin) => set((s) => ({ stageStatuses: { ...s.stageStatuses, [stage]: { status, reason, ...(origin ? { origin } : {}) } } })),
    setManualThresholdProject: (manualThresholdProject) => set({ manualThresholdProject }),
    openModal: (modalId, payload = null) => set({ activeModal: modalId, modalPayload: payload, commandPaletteOpen: modalId === 'command_palette' }),
    closeModal: () => set({ activeModal: null, modalPayload: null, commandPaletteOpen: false }),
    setCommandPaletteOpen: (open) => set((s) => ({ commandPaletteOpen: open, activeModal: open ? 'command_palette' : (s.activeModal === 'command_palette' ? null : s.activeModal) })),
    setSidebarCollapsed: (collapsed) => { if (get().sidebarCollapsed !== collapsed) set({ sidebarCollapsed: collapsed }); },
    toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
    setFocusMode: (isFocusMode) => set({ isFocusMode }),
    setPendingAction: (pendingAction) => set({ pendingAction }),
    resetUIStore: () => {
      linkModeSeq += 1;
      seedSeq += 1;
      systemThemeCleanup?.();
      systemThemeCleanup = null;
      const pref = readStoredThemePreference();
      const resolvedTheme = pref === 'system' ? resolveSystemTheme() : pref;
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
      if (pref === 'system') applyThemePreference('system', false);
    },
    getNextStepGuidance: () => {
      const { selectedProject, projectMetadata: m } = get();
      if (!selectedProject || !m) return null;
      if (!m.hasSources) return { message: 'Add your first CSV, Excel, or Parquet dataset to begin linkage.', actionLabel: 'Import Source', targetStage: 'ingest', targetSubStep: 'sources' };
      if (!m.isProfiled) return { message: 'Source imported. Profile columns to detect distinct values and null rates.', actionLabel: 'Profile Columns', targetStage: 'ingest', targetSubStep: 'profile' };
      if (!m.isNormalized) return { message: 'Column profiles ready. Configure cleaning macros and synonym rules.', actionLabel: 'Configure Normalization', targetStage: 'ingest', targetSubStep: 'macros' };
      if (!m.hasModel) return { message: 'Data normalized. Configure blocking rules and train initial Splink model.', actionLabel: 'Train Model', targetStage: 'matching', targetSubStep: 'training', runsAction: true };
      if (!m.hasPredictions || !m.hasClusters) return { message: 'Model trained. Run pre-flight checks and score candidate record pairs.', actionLabel: 'Predict & Cluster', targetStage: 'matching', targetSubStep: 'predict', runsAction: true };
      if (m.isModelApplied && get().stageStatuses.outputs.status === 'stale') return { message: get().stageStatuses.outputs.reason || 'Model updated. Re-run Predict & Cluster to update clusters.', actionLabel: 'Predict & Cluster', targetStage: 'matching', targetSubStep: 'predict', runsAction: true };
      if (Math.max(m.labelCount, useReviewStore.getState().labelledCount) === 0) return { message: 'Candidate pairs scored. Review high-uncertainty pairs in Focus Mode.', actionLabel: 'Start Review Round', targetStage: 'review', targetSubStep: 'queue', runsAction: true };
      if (!m.isModelApplied) return { message: 'Review round completed. Retrain model parameters and apply updated weights.', actionLabel: 'Apply Model', targetStage: 'review', targetSubStep: 'rounds' };
      return m.hasClusters ? { message: 'Entity clusters resolved. Export cluster tables and model package.', actionLabel: 'Export Results', targetStage: 'outputs', targetSubStep: 'export' } : null;
    },
  };
});

registerStaleHandler((stage, reason) => {
  if (stage === 'normalize') useUIStore.getState().updateProjectMetadata({ isNormalized: false });
  const targets: readonly PipelineStage[] = stage === 'review' ? ['outputs'] : stage === 'train' || stage === 'predict' ? ['review', 'outputs'] : ['matching', 'review', 'outputs'];
  for (const st of targets) {
    if (useUIStore.getState().isStageUnlocked(st)) useUIStore.getState().setStageStatus(st, 'stale', reason, stage);
  }
});

registerProjectIdGetter(() => useUIStore.getState().selectedProject);

export function invalidateMatchingCaches(qc?: QueryClient | null): void {
  if (!qc) return;
  for (const queryKey of [queryKeys.training.all, queryKeys.charts.all, queryKeys.dashboard.all, queryKeys.outputs.all, queryKeys.predict.all]) {
    void qc.invalidateQueries({ queryKey });
  }
}

export async function closeActiveWorkspace(client: ApiClient | null, queryClient?: QueryClient | null): Promise<boolean> {
  const prevName = useUIStore.getState().projectMetadata?.name;
  try {
    if (client) await client.post('/api/v1/projects/close');
    useUIStore.getState().closeModal();
    useUIStore.getState().setSelectedProject(null);
    useReviewStore.getState().resetReviewStore();
    useJobStore.getState().clearJobs();
    useJobProgressStore.getState().resetProgress();
    if (queryClient) {
      await queryClient.invalidateQueries({ queryKey: queryKeys.projects.list() });
      void queryClient.invalidateQueries({ queryKey: queryKeys.projects.status() });
    }
    showToast.info(prevName ? `Closed workspace "${prevName}".` : 'Closed active workspace.');
    return true;
  } catch (err: unknown) {
    showToast.error(`Failed to close workspace: ${err instanceof Error ? err.message : String(err)}`);
    return false;
  }
}

export async function persistLinkModeChange(client: ApiClient | null, newMode: LinkMode): Promise<void> {
  const s = useUIStore.getState(), prevMode = s.projectMetadata?.linkMode;
  if (newMode === prevMode) return;
  const reqProject = s.selectedProject, seq = ++linkModeSeq, prev = { ...s.stageStatuses };
  s.updateProjectMetadata({ linkMode: newMode });
  (['matching', 'review', 'outputs'] as PipelineStage[]).forEach((st) => {
    if (useUIStore.getState().isStageUnlocked(st)) useUIStore.getState().setStageStatus(st, 'stale', `Link mode changed to ${newMode}`);
  });
  if (!client) return;
  const isStale = () => seq !== linkModeSeq || useUIStore.getState().selectedProject !== reqProject;
  try {
    await client.put('/api/v1/projects/settings', { link_mode: newMode });
    if (!isStale()) showToast.success(`Link mode updated to ${newMode}.`);
  } catch (err: unknown) {
    if (isStale()) return;
    if (prevMode !== undefined) useUIStore.getState().updateProjectMetadata({ linkMode: prevMode });
    (['matching', 'review', 'outputs'] as PipelineStage[]).forEach((st) => useUIStore.getState().setStageStatus(st, prev[st].status, prev[st].reason, prev[st].origin));
    showToast.error(`Failed to update link mode: ${err instanceof Error ? err.message : String(err)}`);
  }
}

export async function persistSeedChange(client: ApiClient | null, newSeed: number, queryClient?: QueryClient | null): Promise<void> {
  const s = useUIStore.getState(), cleanSeed = clampSeed(newSeed), prevSeed = s.projectMetadata?.seed ?? 42;
  if (cleanSeed === prevSeed) return;
  const reqProject = s.selectedProject, seq = ++seedSeq, prev = { ...s.stageStatuses };
  s.updateProjectMetadata({ seed: cleanSeed });
  (['matching', 'review', 'outputs'] as PipelineStage[]).forEach((st) => {
    if (useUIStore.getState().isStageUnlocked(st)) useUIStore.getState().setStageStatus(st, 'stale', `Random seed changed to ${String(cleanSeed)}`);
  });
  if (!client) return;
  const isStale = () => seq !== seedSeq || useUIStore.getState().selectedProject !== reqProject;
  try {
    await client.put('/api/v1/projects/settings', { seed: cleanSeed });
    if (isStale()) return;
    if (queryClient) {
      for (const key of [queryKeys.projects.config(), queryKeys.charts.all, queryKeys.profile.all, queryKeys.outputs.all, queryKeys.dashboard.all]) {
        void queryClient.invalidateQueries({ queryKey: key });
      }
    }
    showToast.success(`Random seed updated to ${String(cleanSeed)}.`);
  } catch (err: unknown) {
    if (isStale()) return;
    useUIStore.getState().updateProjectMetadata({ seed: prevSeed });
    (['matching', 'review', 'outputs'] as PipelineStage[]).forEach((st) => {
      useUIStore.getState().setStageStatus(st, prev[st].status, prev[st].reason, prev[st].origin);
    });
    showToast.error(`Failed to update random seed: ${err instanceof Error ? err.message : String(err)}`);
  }
}
