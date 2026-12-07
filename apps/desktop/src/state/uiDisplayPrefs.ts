import type {
  IncrementalSessionSnapshot,
  NextStepGuidance,
  PipelineStage,
  ProjectMetadata,
  StageStatusRecord,
  ThemeMode,
  ThemePreference,
} from './uiStoreTypes';

export const FUSE_THEME_KEY = 'fuse_theme';
export const FUSE_FIT_ZOOM_KEY = 'fuse_fit_to_screen_zoom';
export const FUSE_FIT_ZOOM_NOTICE_KEY = 'fuse_fit_zoom_notice_dismissed';

export const SUB_STEPS: Record<PipelineStage, string> = {
  projects: 'list',
  ingest: 'sources',
  matching: 'blocking',
  review: 'queue',
  outputs: 'clusters',
};

export const LOCKED_STATUSES: Record<PipelineStage, StageStatusRecord> = {
  projects: { status: 'ready' },
  ingest: { status: 'locked', reason: 'Open or create a project first' },
  matching: { status: 'locked', reason: 'Complete data ingestion and normalization first' },
  review: { status: 'locked', reason: 'Train a model and score candidate pairs first' },
  outputs: { status: 'locked', reason: 'Execute clustering at threshold first' },
};

export const CLEARED = {
  selectedProject: null,
  currentProjectId: null,
  projectMetadata: null,
  activeStage: 'projects' as PipelineStage,
  stageStatuses: LOCKED_STATUSES,
  isFocusMode: false,
  pendingAction: null,
  manualThresholdProject: null as string | null,
  activeSubStep: SUB_STEPS,
  incrementalSession: null as IncrementalSessionSnapshot | null,
};

export const normVer = (v: string | number): string => String(v).replace(/^v/i, '') || '1';

export const makeMeta = (id: string): ProjectMetadata => ({
  id,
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

export const deriveStatuses = (m: ProjectMetadata): Record<PipelineStage, StageStatusRecord> => {
  const mr = m.hasSources && m.isNormalized;
  return {
    projects: { status: 'done' },
    ingest: { status: m.hasSources ? (m.isNormalized ? 'done' : 'ready') : 'ready' },
    matching: {
      status: mr ? (m.hasClusters ? 'done' : 'ready') : 'locked',
      reason: mr ? undefined : 'Complete ingestion first',
    },
    review: { status: m.hasPredictions ? 'ready' : 'locked', reason: m.hasPredictions ? undefined : 'Score candidate pairs first' },
    outputs: { status: m.hasClusters ? 'ready' : 'locked', reason: m.hasClusters ? undefined : 'Run clustering first' },
  };
};

export function readStorage(key: string): string | null {
  try {
    return typeof localStorage !== 'undefined' ? localStorage.getItem(key) : null;
  } catch {
    return null;
  }
}

export function writeStorage(key: string, value: string): void {
  try {
    if (typeof localStorage !== 'undefined') localStorage.setItem(key, value);
  } catch {
    /* ignore restricted storage */
  }
}

export function readStoredThemePreference(): ThemePreference {
  const raw = readStorage(FUSE_THEME_KEY);
  return raw === 'dark' || raw === 'light' || raw === 'system' ? raw : 'light';
}

let systemThemeCleanup: (() => void) | null = null;

export function clearSystemThemeListener(): void {
  systemThemeCleanup?.();
  systemThemeCleanup = null;
}

export function bindSystemThemeListener(onChange: (isDark: boolean) => void): ThemeMode {
  clearSystemThemeListener();
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return 'light';
  const mql = window.matchMedia('(prefers-color-scheme: dark)');
  const handler = (ev: MediaQueryListEvent): void => onChange(ev.matches);
  mql.addEventListener('change', handler);
  systemThemeCleanup = () => mql.removeEventListener('change', handler);
  return mql.matches ? 'dark' : 'light';
}

export function detectCompactScaledScreen(): boolean {
  if (typeof window === 'undefined' || !window.screen) return false;
  return (
    window.screen.width > 0 &&
    window.screen.width <= 1400 &&
    window.devicePixelRatio >= 1.2 &&
    window.innerWidth < 1200
  );
}

/**
 * Apply 85% compact scaling via root `font-size` (`85%`) instead of CSS `zoom`.
 * CSS `zoom` scales `getBoundingClientRect()` without scaling `scrollTop`/`clientHeight`,
 * causing `@tanstack/react-virtual` scroll drift and Mantine Popover portal misalignment.
 * Tailwind and Mantine v7 spacing/typography use `rem` units, so root `font-size` scales
 * cleanly while preserving 1:1 CSS pixel coordinates for virtualizers and portals.
 */
export function applyDocumentZoom(enabled: boolean): void {
  if (typeof document !== 'undefined') {
    const rootStyle = document.documentElement.style as CSSStyleDeclaration & { zoom: string };
    rootStyle.zoom = '';
    rootStyle.fontSize = enabled ? '85%' : '';
  }
}

export function computeDisplayZoomState(): { fitToScreenZoom: boolean; fitToScreenNoticeOpen: boolean } {
  const stored = readStorage(FUSE_FIT_ZOOM_KEY);
  if (stored === 'true') return { fitToScreenZoom: true, fitToScreenNoticeOpen: false };
  if (stored === 'false') return { fitToScreenZoom: false, fitToScreenNoticeOpen: false };
  const autoZoom = detectCompactScaledScreen();
  const dismissed = readStorage(FUSE_FIT_ZOOM_NOTICE_KEY) === 'true';
  return { fitToScreenZoom: autoZoom, fitToScreenNoticeOpen: autoZoom && !dismissed };
}

export function resolveNextStepGuidance(
  selectedProject: string | null,
  m: ProjectMetadata | null,
  outputsStatus: StageStatusRecord,
  labelledCount: number,
): NextStepGuidance | null {
  if (!selectedProject || !m) return null;
  if (!m.hasSources) {
    return {
      message: 'Add your first CSV, Excel, or Parquet dataset to begin linkage.',
      actionLabel: 'Import Source',
      targetStage: 'ingest',
      targetSubStep: 'sources',
    };
  }
  if (!m.isProfiled) {
    return {
      message: 'Source imported. Profile columns to detect distinct values and null rates.',
      actionLabel: 'Profile Columns',
      targetStage: 'ingest',
      targetSubStep: 'profile',
    };
  }
  if (!m.isNormalized) {
    return {
      message: 'Column profiles ready. Configure cleaning macros and synonym rules.',
      actionLabel: 'Configure Normalization',
      targetStage: 'ingest',
      targetSubStep: 'macros',
    };
  }
  if (!m.hasModel) {
    return {
      message: 'Data normalized. Configure blocking rules and train initial Splink model.',
      actionLabel: 'Train Model',
      targetStage: 'matching',
      targetSubStep: 'training',
      runsAction: true,
    };
  }
  if (!m.hasPredictions || !m.hasClusters) {
    return {
      message: 'Model trained. Run pre-flight checks and score candidate record pairs.',
      actionLabel: 'Predict & Cluster',
      targetStage: 'matching',
      targetSubStep: 'predict',
      runsAction: true,
    };
  }
  if (m.isModelApplied && outputsStatus.status === 'stale') {
    return {
      message: outputsStatus.reason || 'Model updated. Re-run Predict & Cluster to update clusters.',
      actionLabel: 'Predict & Cluster',
      targetStage: 'matching',
      targetSubStep: 'predict',
      runsAction: true,
    };
  }
  if (Math.max(m.labelCount, labelledCount) === 0) {
    return {
      message: 'Candidate pairs scored. Review high-uncertainty pairs in Focus Mode.',
      actionLabel: 'Start Review Round',
      targetStage: 'review',
      targetSubStep: 'queue',
      runsAction: true,
    };
  }
  if (!m.isModelApplied) {
    return {
      message: 'Review round completed. Retrain model parameters and apply updated weights.',
      actionLabel: 'Apply Model',
      targetStage: 'review',
      targetSubStep: 'rounds',
    };
  }
  return m.hasClusters
    ? {
        message: 'Entity clusters resolved. Export cluster tables and model package.',
        actionLabel: 'Export Results',
        targetStage: 'outputs',
        targetSubStep: 'export',
      }
    : null;
}
