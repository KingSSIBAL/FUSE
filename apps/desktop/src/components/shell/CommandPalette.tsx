import React, { useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { QueryClientContext } from '@tanstack/react-query';
import { Badge, Modal, TextInput, UnstyledButton } from '@mantine/core';
import {
  Search,
  FolderOpen,
  Upload,
  Cpu,
  CheckSquare,
  Download,
  Database,
  Activity,
  Sliders,
  Layers,
  Play,
  GitBranch,
  PlusCircle,
  HelpCircle,
  Award,
  Maximize2,
  Archive,
  Terminal,
  LogOut,
  BookOpen,
  Info,
  type LucideIcon
} from 'lucide-react';
import { useEngine } from '@/context/EngineContext';
import { exportSupportBundle } from '@/lib/diagnosticsBundle';
import {
  closeActiveWorkspace,
  useUIStore,
  type ModalType,
  type PipelineStage,
  type PipelineSubStep
} from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { OVERLAY_SHADOW } from '@/theme';

interface CommandItem {
  id: string;
  category: 'Stages' |
  'Sub-Steps' |
  'Actions';
  title: string;
  subtitle?: string |
  undefined;
  icon: LucideIcon;
  shortcut?: string |
  undefined;
  requiredStage?: PipelineStage |
  undefined;
  disabled?: boolean |
  undefined;
  action: () => void;
}
interface CommandContext {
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
export interface CommandPaletteProps { isOpen?: boolean | undefined; onClose?: (() => void) | undefined; }

const NAV: ReadonlyArray<[string, 'Stages' |
  'Sub-Steps', string, string, LucideIcon, PipelineStage, PipelineSubStep, string?]> = [
    [
      'stage-projects',
      'Stages',
      'Stage 0: Projects & Workspaces',
      'Open, switch, or inspect workspaces',
      FolderOpen,
      'projects',
      'recent',
      'Ctrl+0'
    ],
    [
      'stage-ingest',
      'Stages',
      'Stage 1: Ingestion & Profiling',
      'Sources, mapping, profiling, and macros',
      Upload,
      'ingest',
      'sources',
      'Ctrl+1'
    ],
    [
      'stage-matching',
      'Stages',
      'Stage 2: Probabilistic Matching',
      'Blocking, comparisons, EM training, and scoring',
      Cpu,
      'matching',
      'blocking',
      'Ctrl+2'
    ],
    [
      'stage-review',
      'Stages',
      'Stage 3: Clerical Review',
      'Boundary pair queue, active learning, KPIs',
      CheckSquare,
      'review',
      'queue',
      'Ctrl+3'
    ],
    [
      'stage-outputs',
      'Stages',
      'Stage 4: Outputs & Clustering',
      'Connected components, graph, and exports',
      Download,
      'outputs',
      'clusters',
      'Ctrl+4'
    ],
    [
      'sub-sources',
      'Sub-Steps',
      'Ingest: Source Datasets',
      'Import CSV, Excel, or Parquet tables',
      Database,
      'ingest',
      'sources'
    ],
    [
      'sub-profile',
      'Sub-Steps',
      'Ingest: Column Profiling',
      'Null rates and distinct value ratios',
      Activity,
      'ingest',
      'profile'
    ],
    [
      'sub-macros',
      'Sub-Steps',
      'Ingest: Normalization Macros',
      'Phonetics, regex, and synonym rules',
      Sliders,
      'ingest',
      'macros'
    ],
    [
      'sub-blocking',
      'Sub-Steps',
      'Matching: Blocking Rules',
      'Equality filters and array explode rules',
      Layers,
      'matching',
      'blocking'
    ],
    [
      'sub-comparisons',
      'Sub-Steps',
      'Matching: Comparison Level Editor',
      'Multi-threshold string distance metrics',
      Sliders,
      'matching',
      'comparisons'
    ],
    [
      'sub-training',
      'Sub-Steps',
      'Matching: Fellegi-Sunter EM Training',
      'Estimate m and u parameters',
      Cpu,
      'matching',
      'training'
    ],
    [
      'sub-predict',
      'Sub-Steps',
      'Matching: Predict & Cluster',
      'Score pairs and partition clusters',
      Play,
      'matching',
      'predict'
    ],
    [
      'sub-review-queue',
      'Sub-Steps',
      'Review: Interactive Queue',
      'Clerical labelling in Focus Mode',
      CheckSquare,
      'review',
      'queue'
    ],
    [
      'sub-review-dashboard',
      'Sub-Steps',
      'Review: Accuracy Dashboard',
      'Precision/recall and cluster metrics',
      Activity,
      'review',
      'dashboard'
    ],
    [
      'sub-export',
      'Sub-Steps',
      'Outputs: Export Tables',
      'Stream clusters to CSV, Excel, or Parquet',
      Download,
      'outputs',
      'export'
    ],
    [
      'sub-incremental',
      'Sub-Steps',
      'Outputs: Incremental Matching',
      'Match new records against existing clusters',
      GitBranch,
      'outputs',
      'incremental'
    ],
  ];

function createCommandItems(ctx: CommandContext): CommandItem[] {
  const {
    navigateStage: nav,
    handleClose: close,
    openModal: modal,
    toggleJobDrawer,
    isFocusMode,
    setFocusMode,
    hasProject,
    activeStage,
    onCloseWorkspace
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
        nav(
          st,
          sub
        );
      }
    })),
    {
      id: 'action-splink-preset',
      category: 'Actions',
      title: 'Try a Splink 5 Dataset Preset',
      subtitle: 'Load fake_1000, febrl3, febrl4, historical_50k, or transactions',
      icon: Award,
      action: () => {
        if (nav(
          'projects',
          'list'
        ))
          modal('splink_preset');
      }
    },
    {
      id: 'action-new-project',
      category: 'Actions',
      title: 'New Project Workspace',
      subtitle: 'Create a new deduplication or linkage project',
      icon: PlusCircle,
      action: () => {
        if (nav(
          'projects',
          'list'
        ))
          modal('new_project');
      }
    },
    {
      id: 'action-docs',
      category: 'Actions',
      title: 'Documentation & Splink Glossary',
      subtitle: 'Stage guides, SQL views, and Splink/B³ definitions',
      icon: BookOpen,
      action: () => {
        close();
        modal(
          'docs',
          {
            tab: 'stages',
            stage: activeStage
          }
        );
      }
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
      }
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
      }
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
      }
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
      }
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
      }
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
      }
    },
  ];
}

export function CommandPalette({
  isOpen: propOpen,
  onClose: propClose
}: CommandPaletteProps): React.JSX.Element |
  null {
  const { client } = useEngine();
  const queryClient = useContext(QueryClientContext);
  const activeModal = useUIStore((s) => s.activeModal);
  const commandPaletteOpen = useUIStore((s) => s.commandPaletteOpen);
  const closeModal = useUIStore((s) => s.closeModal);
  const openModal = useUIStore((s) => s.openModal);
  const setActiveStage = useUIStore((s) => s.setActiveStage);
  const setFocusMode = useUIStore((s) => s.setFocusMode);
  const isFocusMode = useUIStore((s) => s.isFocusMode);
  const isStageUnlocked = useUIStore((s) => s.isStageUnlocked);
  const selectedProject = useUIStore((s) => s.selectedProject);
  const activeStage = useUIStore((s) => s.activeStage);
  const toggleJobDrawer = useJobStore((s) => s.toggleDrawer);
  const [query, setQuery] = useState(''), [idx, setIdx] = useState(0);
  const listRef = useRef<HTMLDivElement>(null);
  const isOpen = propOpen ?? (commandPaletteOpen || activeModal === 'command_palette');
  const handleClose = useCallback(
    () => {
      setQuery('');
      setIdx(0);
      (propClose ??
        closeModal)();
    },
    [
      propClose,
      closeModal
    ]
  );
  const navigateStage = useCallback((st: PipelineStage, sub?: PipelineSubStep): boolean => {
    const ok = setActiveStage(st, sub);
    if (ok) handleClose();
    return ok;
  }, [setActiveStage, handleClose]);
  const onCloseWorkspace = useCallback(() => {
    void closeActiveWorkspace(client, queryClient);
  }, [client, queryClient]);
  const commands = useMemo(
    () => createCommandItems({
      navigateStage,
      handleClose,
      openModal,
      toggleJobDrawer,
      isFocusMode,
      setFocusMode,
      hasProject: Boolean(selectedProject),
      activeStage,
      onCloseWorkspace
    }),
    [
      navigateStage,
      handleClose,
      openModal,
      toggleJobDrawer,
      isFocusMode,
      setFocusMode,
      selectedProject,
      activeStage,
      onCloseWorkspace
    ]
  );
  const filtered = useMemo(
    () => {
      const q = query.trim().toLowerCase();
      return q
        ? commands.filter((c) => `${c.title} ${c.subtitle ??
          ''} ${c.category}`.toLowerCase().includes(q))
        : commands;
    },
    [
      commands,
      query
    ]
  );
  const clamped = Math.min(idx, Math.max(0, filtered.length - 1));
  const activeOption = filtered[clamped];
  const isItemDisabled = (cmd: CommandItem): boolean => Boolean(cmd.disabled ||
    (cmd.requiredStage &&
      !isStageUnlocked(cmd.requiredStage)));

  useEffect(() => {
    if (!isOpen) { setQuery(''); setIdx(0); }
  }, [isOpen]);

  useEffect(() => {
    if (!isOpen) return;
    const el = listRef.current?.querySelector<HTMLElement>('[data-selected="true"]');
    el?.scrollIntoView?.({ block: 'nearest' });
  }, [clamped, isOpen]);

  if (!isOpen) return null;

  return (
    <Modal.Root
      opened={isOpen}
      onClose={handleClose}
      size="lg"
      padding={0}
      transitionProps={{
        duration: 150,
        timingFunction: 'ease-out'
      }}
    >
      <Modal.Overlay />
      <Modal.Content aria-label="Command Palette" style={{ boxShadow: OVERLAY_SHADOW }}>
        <Modal.Body style={{ padding: 0 }}>
          <div className="bg-card text-foreground">
            <div className="p-3 border-b border-border">
              <TextInput
                data-autofocus
                role="combobox"
                aria-label="Search commands or stages"
                aria-expanded={isOpen}
                aria-controls="command-palette-listbox"
                aria-autocomplete="list"
                aria-activedescendant={activeOption ? `cmd-opt-${activeOption.id}` : undefined}
                placeholder="Type a command or jump to stage..."
                value={query}
                onChange={(e) => { setQuery(e.currentTarget.value); setIdx(0); }}
                leftSection={<Search className="w-4 h-4" />}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowDown') {
                    e.preventDefault();
                    setIdx((i) => Math.min(
                      filtered.length - 1,
                      i + 1
                    ));
                  }
                  else if (e.key === 'ArrowUp') { e.preventDefault(); setIdx((i) => Math.max(0, i - 1)); }
                  else if (e.key === 'Enter' &&
                    activeOption &&
                    !isItemDisabled(activeOption)) {
                    e.preventDefault();
                    activeOption.action();
                  }
                }}
              />
            </div>
            <div
              ref={listRef}
              id="command-palette-listbox"
              role="listbox"
              aria-label="Command palette results"
              className="max-h-[60vh] overflow-y-auto p-2 space-y-1"
            >
              {filtered.length === 0 ? <div className="py-8 text-center text-xs text-muted-foreground">No matching commands found.</div> : filtered.map((
                cmd,
                i
              ) => {
                const Icon = cmd.icon;
                const isSelected = i === clamped;
                const itemDisabled = isItemDisabled(cmd);
                return (
                  <UnstyledButton
                    key={cmd.id}
                    id={`cmd-opt-${cmd.id}`}
                    role="option"
                    tabIndex={-1}
                    aria-selected={isSelected}
                    aria-disabled={itemDisabled ? true : undefined}
                    disabled={itemDisabled}
                    data-selected={isSelected}
                    onClick={() => { if (!itemDisabled) cmd.action(); }}
                    className={`w-full flex items-center justify-between p-2.5 rounded-lg text-left ${itemDisabled
                      ? 'opacity-50 cursor-not-allowed text-muted-foreground'
                      : isSelected
                        ? 'bg-primary-tint text-foreground'
                        : 'text-muted-foreground hover:bg-muted'}`}
                  >
                    <div className="flex items-center space-x-2.5 min-w-0">
                      <Icon className="w-4 h-4 shrink-0" />
                      <div className="min-w-0">
                        <div className="text-xs font-semibold truncate">{cmd.title}</div>
                        {cmd.subtitle && <div className="text-xs text-muted-foreground truncate">{cmd.subtitle}</div>}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0 ml-2">
                      {itemDisabled && <Badge size="xs" variant="light" color="gray">Locked</Badge>}
                      {cmd.shortcut &&
                        <kbd className="px-1.5 py-0.5 rounded bg-card border border-border font-mono text-xs text-primary">
                          {cmd.shortcut}
                        </kbd>}
                    </div>
                  </UnstyledButton>
                );
              })}
            </div>
          </div>
        </Modal.Body>
      </Modal.Content>
    </Modal.Root>
  );
}
