import type { StaleOriginStage } from '@/lib/columnUtils';

export type PipelineStage = 'projects' | 'ingest' | 'matching' | 'review' | 'outputs';
export type StageStatus = 'not_started' | 'ready' | 'done' | 'stale' | 'running' | 'locked';
export type ThemeMode = 'light' | 'dark';
export type ThemePreference = 'light' | 'dark' | 'system';
export type ModalType =
  | 'intro'
  | 'new_project'
  | 'splink_preset'
  | 'shortcuts'
  | 'command_palette'
  | 'sql_console'
  | 'about'
  | 'docs';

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

export interface StageStatusRecord {
  status: StageStatus;
  reason?: string | undefined;
  origin?: StaleOriginStage | undefined;
}

export interface NextStepGuidance {
  message: string;
  actionLabel: string;
  targetStage: PipelineStage;
  targetSubStep?: PipelineSubStep | undefined;
  runsAction?: boolean | undefined;
}

export interface ProjectMetadata {
  id: string;
  name: string;
  path: string;
  linkMode: LinkMode;
  seed?: number | undefined;
  activeModelVersion: string | number | null;
  isModelApplied: boolean;
  hasSources: boolean;
  isProfiled: boolean;
  isNormalized: boolean;
  hasModel: boolean;
  hasPredictions: boolean;
  hasClusters: boolean;
  labelCount: number;
  totalRows?: number | undefined;
  decisionThreshold?: number | undefined;
}

export interface IncrementalBridgeClusterSnap {
  id: string;
  matchWeight?: number | undefined;
}

export interface IncrementalBridgeItemSnap {
  id: string;
  incomingRecordId: string;
  sourceDataset: string;
  recordSummary: string;
  candidateClusters: IncrementalBridgeClusterSnap[];
  status: 'pending' | 'resolved';
  resolution?: string | undefined;
  modelVersion?: string | undefined;
}

export interface IncrementalStatsSnap {
  newRecordsIngested: number;
  directlyAttached: number;
  newSingletons: number;
  bridgeItemsQueued: number;
}

export interface IncrementalSessionSnapshot {
  projectId: string | null;
  bridges: IncrementalBridgeItemSnap[];
  stats: IncrementalStatsSnap;
  filePath: string;
  sourceName: string;
  modelVersion: string;
  userPickedModel: boolean;
  hasRunStats: boolean;
}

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
  incrementalSession: IncrementalSessionSnapshot | null;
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
  setIncrementalSession: (snap: IncrementalSessionSnapshot | null) => void;
  resetUIStore: () => void;
  isStageUnlocked: (stage: PipelineStage) => boolean;
  getNextStepGuidance: () => NextStepGuidance | null;
}
