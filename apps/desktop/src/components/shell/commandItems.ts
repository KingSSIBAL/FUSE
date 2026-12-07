import {
  Activity,
  Archive,
  Award,
  BookOpen,
  CheckSquare,
  Cpu,
  Database,
  Download,
  FolderOpen,
  GitBranch,
  HelpCircle,
  Info,
  Layers,
  LogOut,
  Maximize2,
  Play,
  PlusCircle,
  Sliders,
  Terminal,
  Upload,
  type LucideIcon,
} from 'lucide-react';
import { exportSupportBundle } from '@/lib/diagnosticsBundle';
import type { ModalType, PipelineStage, PipelineSubStep } from '@/state/useUIStore';

export interface CommandItem {
  id: string;
  category: 'Stages' | 'Sub-Steps' | 'Actions';
  title: string;
  subtitle?: string | undefined;
  icon: LucideIcon;
  shortcut?: string | undefined;
  requiredStage?: PipelineStage | undefined;
  disabled?: boolean | undefined;
  action: () => void;
}

export interface CommandContext {
  navigateStage: (stage: PipelineStage, subStep?: PipelineSubStep) => boolean;
  handleClose: () => void;
  openModal: (modal: ModalType, payload?: unknown) => void;
  toggleJobDrawer: () => void;
  isFocusMode: boolean;
  setFocusMode: (focus: boolean) => void;
  hasProject: boolean;
  activeStage: PipelineStage;
  onCloseWorkspace: () => void;
}

const NAV: ReadonlyArray<[string, 'Stages' | 'Sub-Steps', string, string, LucideIcon, PipelineStage, PipelineSubStep, string?]> = [
  ['stage-projects', 'Stages', 'Stage 0: Projects & Workspaces', 'Open, switch, or inspect workspaces', FolderOpen, 'projects', 'recent', 'Ctrl+0'],
  ['stage-ingest', 'Stages', 'Stage 1: Ingestion & Profiling', 'Sources, mapping, profiling, and macros', Upload, 'ingest', 'sources', 'Ctrl+1'],
  ['stage-matching', 'Stages', 'Stage 2: Probabilistic Matching', 'Blocking, comparisons, EM training, and scoring', Cpu, 'matching', 'blocking', 'Ctrl+2'],
  ['stage-review', 'Stages', 'Stage 3: Clerical Review', 'Boundary pair queue, active learning, KPIs', CheckSquare, 'review', 'queue', 'Ctrl+3'],
  ['stage-outputs', 'Stages', 'Stage 4: Outputs & Clustering', 'Connected components, graph, and exports', Download, 'outputs', 'clusters', 'Ctrl+4'],
  ['sub-sources', 'Sub-Steps', 'Ingest: Source Datasets', 'Import CSV, Excel, or Parquet tables', Database, 'ingest', 'sources'],
  ['sub-profile', 'Sub-Steps', 'Ingest: Column Profiling', 'Null rates and distinct value ratios', Activity, 'ingest', 'profile'],
  ['sub-macros', 'Sub-Steps', 'Ingest: Normalization Macros', 'Phonetics, regex, and synonym rules', Sliders, 'ingest', 'macros'],
  ['sub-blocking', 'Sub-Steps', 'Matching: Blocking Rules', 'Equality filters and array explode rules', Layers, 'matching', 'blocking'],
  ['sub-comparisons', 'Sub-Steps', 'Matching: Comparison Level Editor', 'Multi-threshold string distance metrics', Sliders, 'matching', 'comparisons'],
  ['sub-training', 'Sub-Steps', 'Matching: Fellegi-Sunter EM Training', 'Estimate m and u parameters', Cpu, 'matching', 'training'],
  ['sub-predict', 'Sub-Steps', 'Matching: Predict & Cluster', 'Score pairs and partition clusters', Play, 'matching', 'predict'],
  ['sub-review-queue', 'Sub-Steps', 'Review: Interactive Queue', 'Clerical labelling in Focus Mode', CheckSquare, 'review', 'queue'],
  ['sub-review-dashboard', 'Sub-Steps', 'Review: Accuracy Dashboard', 'Precision/recall and cluster metrics', Activity, 'review', 'dashboard'],
  ['sub-export', 'Sub-Steps', 'Outputs: Export Tables', 'Stream clusters to CSV, Excel, or Parquet', Download, 'outputs', 'export'],
  ['sub-incremental', 'Sub-Steps', 'Outputs: Incremental Matching', 'Match new records against existing clusters', GitBranch, 'outputs', 'incremental'],
];

export function createCommandItems(ctx: CommandContext): CommandItem[] {
  const {
    navigateStage: nav,
    handleClose: close,
    openModal: modal,
    toggleJobDrawer,
    isFocusMode,
    setFocusMode,
    hasProject,
    activeStage,
    onCloseWorkspace,
  } = ctx;

  return [
    ...NAV.map(([id, category, title, subtitle, icon, st, sub, shortcut]): CommandItem => ({
      id,
      category,
      title,
      subtitle,
      icon,
      shortcut,
      requiredStage: st,
      action: () => {
        nav(st, sub);
      },
    })),
    {
      id: 'action-splink-preset',
      category: 'Actions',
      title: 'Try a Splink 5 Dataset Preset',
      subtitle: 'Load fake_1000, febrl3, febrl4, historical_50k, or transactions',
      icon: Award,
      action: () => {
        if (nav('projects', 'list')) modal('splink_preset');
      },
    },
    {
      id: 'action-new-project',
      category: 'Actions',
      title: 'New Project Workspace',
      subtitle: 'Create a new deduplication or linkage project',
      icon: PlusCircle,
      action: () => {
        if (nav('projects', 'list')) modal('new_project');
      },
    },
    {
      id: 'action-docs',
      category: 'Actions',
      title: 'Documentation & Splink Glossary',
      subtitle: 'Stage guides, SQL views, and Splink/B³ definitions',
      icon: BookOpen,
      action: () => {
        close();
        modal('docs', { tab: 'stages', stage: activeStage });
      },
    },
    {
      id: 'action-about',
      category: 'Actions',
      title: 'About FUSE & Attribution',
      subtitle: 'Creator attribution, BibTeX citation, runtime stack, and licenses',
      icon: Info,
      action: () => {
        close();
        modal('about');
      },
    },
    {
      id: 'action-sql-console',
      category: 'Actions',
      title: 'Open Read-Only SQL Console',
      subtitle: 'Execute read-only DuckDB SELECT queries on workspace views',
      icon: Terminal,
      disabled: !hasProject,
      action: () => {
        close();
        modal('sql_console');
      },
    },
    {
      id: 'action-close-workspace',
      category: 'Actions',
      title: 'Close Workspace',
      subtitle: 'Release .fuse.lock and return to workspace list',
      icon: LogOut,
      disabled: !hasProject,
      action: () => {
        close();
        onCloseWorkspace();
      },
    },
    {
      id: 'action-shortcuts',
      category: 'Actions',
      title: 'Keyboard Shortcuts Reference',
      subtitle: 'View keyboard navigation and review shortcuts',
      icon: HelpCircle,
      shortcut: '?',
      action: () => {
        close();
        modal('shortcuts');
      },
    },
    {
      id: 'action-jobs-drawer',
      category: 'Actions',
      title: 'Toggle Background Jobs Drawer',
      subtitle: 'Inspect running tasks and progress',
      icon: Activity,
      shortcut: 'Ctrl+J',
      action: () => {
        close();
        toggleJobDrawer();
      },
    },
    {
      id: 'action-focus-mode',
      category: 'Actions',
      title: isFocusMode ? 'Exit Review Focus Mode' : 'Enter Review Focus Mode',
      subtitle: 'Maximize workspace during clerical review',
      icon: Maximize2,
      requiredStage: isFocusMode ? undefined : 'review',
      action: () => {
        if (isFocusMode) {
          setFocusMode(false);
          close();
        } else if (nav('review', 'queue')) {
          setFocusMode(true);
        }
      },
    },
    {
      id: 'action-support-bundle',
      category: 'Actions',
      title: 'Export Support Bundle (.zip)',
      subtitle: 'Save PII-redacted logs and diagnostics',
      icon: Archive,
      action: () => {
        close();
        void exportSupportBundle();
      },
    },
  ];
}
