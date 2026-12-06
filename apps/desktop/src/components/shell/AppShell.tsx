import React, { Suspense, useEffect } from 'react';
import { ErrorBoundary } from 'react-error-boundary';
import { ActionIcon, Badge, Button, Modal, Popover, SegmentedControl, Switch, Tooltip } from '@mantine/core';
import { useWindowEvent } from '@mantine/hooks';
import {
  HelpCircle, Sun, Moon, Monitor, Archive, ArrowRight, Sparkles, AlertTriangle, RefreshCw,
  Keyboard, Compass, Info, FolderOpen, Upload, Cpu, CheckSquare, Download, X, Check, Terminal, BookOpen, type LucideIcon,
} from 'lucide-react';
import { StageSidebar } from './StageSidebar';
import { JobBar } from './JobBar';
import { JobDrawer } from './JobDrawer';
import { CommandPalette } from './CommandPalette';

const LazySqlConsoleModal = React.lazy(() => import('./SqlConsoleModal'));
const LazyDocumentationDrawer = React.lazy(() => import('./DocumentationDrawer'));
const LazyAboutModal = React.lazy(() => import('./AboutModal'));
import { StageErrorFallback } from '@/components/ui/StageErrorFallback';
import { useEngine } from '@/context/EngineContext';
import { exportSupportBundle } from '@/lib/diagnosticsBundle';
import type { StaleOriginStage } from '@/lib/columnUtils';
import {
  useUIStore,
  type PipelineStage,
  type PipelineSubStep,
  type ProjectMetadata,
  type StageStatusRecord,
  type ThemePreference,
} from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useReviewStore } from '@/state/useReviewStore';
import { useGlobalHotkeys } from '@/hooks/useGlobalHotkeys';
import { useJobEventSync } from '@/hooks/useJobEventSync';
import { OVERLAY_SHADOW } from '@/theme';

function FuseBinaryOrbitLogo(): React.JSX.Element {
  return (
    <svg
      width="20"
      height="20"
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      focusable="false"
      className="w-5 h-5"
    >
      <path d="M12 4.2A7.8 7.8 0 0 1 19.13 15.17" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" />
      <path d="M12 19.8A7.8 7.8 0 0 1 4.87 8.83" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" />
      <circle cx="12" cy="12" r="3.4" fill="currentColor" />
    </svg>
  );
}

export function TopBar(): React.JSX.Element {
  const { endpoint } = useEngine();
  const activeStage = useUIStore((s) => s.activeStage);
  const selectedProject = useUIStore((s) => s.selectedProject);
  const projectMetadata = useUIStore((s) => s.projectMetadata);
  const openModal = useUIStore((s) => s.openModal);
  const theme = useUIStore((s) => s.theme);
  const themePreference = useUIStore((s) => s.themePreference);
  const setTheme = useUIStore((s) => s.setTheme);
  const toggleTheme = useUIStore((s) => s.toggleTheme);
  const fitToScreenZoom = useUIStore((s) => s.fitToScreenZoom);
  const setFitToScreenZoom = useUIStore((s) => s.setFitToScreenZoom);
  const versionStr = endpoint?.version || '0.4.0';

  return (
    <header className="flex items-center justify-between px-6 py-3 border-b border-border bg-card sticky top-0 z-40 select-none">
      <div className="flex items-center space-x-4">
        <div data-tour="header-branding" className="flex items-center space-x-2.5">
          <div className="p-1.5 rounded-lg bg-primary-tint text-primary border border-primary/30">
            <FuseBinaryOrbitLogo />
          </div>
          <div className="flex items-center space-x-2">
            <span className="text-base font-bold tracking-tight text-foreground">FUSE</span>
            <Tooltip label="About FUSE" withinPortal={false}>
              <button
                type="button"
                data-testid="topbar-version-about-btn"
                aria-label={`About FUSE v${versionStr}`}
                onClick={() => openModal('about')}
                className="min-h-[28px] min-w-[28px] inline-flex items-center px-2 py-0.5 rounded bg-muted text-muted-foreground hover:text-foreground hover:border-input border border-border text-xs font-mono tabular-nums transition-colors duration-150 ease-out"
              >
                v{versionStr}
              </button>
            </Tooltip>
          </div>
        </div>
        <div className="h-4 w-px bg-border" />
        {selectedProject && projectMetadata ? (
          <div className="flex items-center space-x-2">
            <span className="text-xs font-semibold text-foreground">{projectMetadata.name}</span>
            <Badge variant="outline" size="xs" className="font-mono">{projectMetadata.linkMode}</Badge>
            <Badge
              variant="outline"
              size="xs"
              className="font-mono"
              data-testid="topbar-seed-badge"
            >Seed #{String(projectMetadata.seed ??
              42)}</Badge>
            {projectMetadata.activeModelVersion !== null && projectMetadata.activeModelVersion !== undefined && (
              <Badge
                variant="light"
                size="xs"
                color={projectMetadata.isModelApplied
                  ? 'teal'
                  : 'yellow'}
              >Model v{projectMetadata.activeModelVersion}{!projectMetadata.isModelApplied &&
                ' (Unapplied)'}</Badge>
            )}
          </div>
        ) : <span className="text-xs text-muted-foreground italic">No project loaded</span>}
      </div>
      <div className="flex items-center space-x-2">
        <Tooltip
          label={selectedProject
            ? 'Read-Only SQL Console'
            : 'Open a project to run SQL queries'}
          withinPortal={false}
        >
          <ActionIcon
            variant="subtle"
            size="md"
            data-testid="open-sql-console-btn"
            disabled={!selectedProject}
            onClick={() => openModal('sql_console')}
            aria-label="Open Read-Only SQL Console"
          >
            <Terminal className="w-4 h-4" />
          </ActionIcon>
        </Tooltip>
        <Tooltip
          label={theme === 'dark'
            ? 'Switch to light theme'
            : 'Switch to dark theme'}
          withinPortal={false}
        >
          <ActionIcon
            variant="subtle"
            size="md"
            onClick={toggleTheme}
            aria-label="Toggle light/dark theme"
          >
            {theme === 'dark'
              ? <Sun className="w-4 h-4 text-stale" />
              : <Moon className="w-4 h-4 text-primary" />}
          </ActionIcon>
        </Tooltip>
        <Popover
          position="bottom-end"
          width={288}
          trapFocus
          withinPortal={false}
          styles={{ dropdown: { boxShadow: OVERLAY_SHADOW } }}
        >
          <Popover.Target>
            <ActionIcon
              variant="subtle"
              size="md"
              data-testid="display-settings-menu-btn"
              title="Display and theme options"
              aria-label="Display and theme options"
            >
              <Monitor className="w-4 h-4" />
            </ActionIcon>
          </Popover.Target>
          <Popover.Dropdown
            aria-label="Display and theme settings"
            className="bg-card border border-border p-3 space-y-3"
          >
            <div className="space-y-1.5">
              <div className="text-xs font-semibold text-foreground">Theme</div>
              <SegmentedControl
                fullWidth
                size="xs"
                aria-label="Color theme"
                value={themePreference}
                onChange={(val) => setTheme(val as ThemePreference)}
                data={[
                  { value: 'light', label: 'Light' },
                  { value: 'dark', label: 'Dark' },
                  { value: 'system', label: 'Follow Windows' },
                ]}
              />
            </div>
            <div className="pt-2 border-t border-border">
              <Switch
                size="xs"
                label="Fit to screen (85% zoom)"
                checked={fitToScreenZoom}
                onChange={(e) => setFitToScreenZoom(e.currentTarget.checked)}
              />
            </div>
          </Popover.Dropdown>
        </Popover>
        <Tooltip
          label="Export PII-redacted Support Bundle (.zip)"
          withinPortal={false}
        >
          <ActionIcon
            variant="subtle"
            size="md"
            onClick={() => void exportSupportBundle()}
            aria-label="Export PII-redacted support bundle"
          >
            <Archive className="w-4 h-4" />
          </ActionIcon>
        </Tooltip>
        <Tooltip
          label="Documentation & Glossary"
          withinPortal={false}
        >
          <ActionIcon
            variant="subtle"
            size="md"
            data-testid="open-docs-btn"
            onClick={() => openModal(
              'docs',
              {
                tab: 'stages',
                stage: activeStage
              }
            )}
            aria-label="Documentation and glossary"
          >
            <BookOpen className="w-4 h-4" />
          </ActionIcon>
        </Tooltip>
        <Tooltip
          label="What is this? (F1)"
          withinPortal={false}
        >
          <ActionIcon
            variant="subtle"
            size="md"
            data-tour="tour-trigger"
            onClick={() => openModal('shortcuts')}
            aria-label="Help and shortcuts (F1)"
          >
            <HelpCircle className="w-4 h-4" />
          </ActionIcon>
        </Tooltip>
      </div>
    </header>
  );
}

function DisplayZoomNotice(): React.JSX.Element | null {
  const isFocusMode = useUIStore((s) => s.isFocusMode);
  const noticeOpen = useUIStore((s) => s.fitToScreenNoticeOpen);
  const setFitToScreenZoom = useUIStore((s) => s.setFitToScreenZoom);
  const dismissNotice = useUIStore((s) => s.dismissFitToScreenNotice);
  if (isFocusMode || !noticeOpen) return null;
  return (
    <div
      role="region"
      aria-label="Display scaling notice"
      className="mx-6 mt-3 px-4 py-2.5 rounded-lg bg-primary-tint border border-primary/30 flex items-center justify-between text-xs text-foreground"
    >
      <div className="flex items-center space-x-2.5">
        <Monitor className="w-4 h-4 text-primary shrink-0" aria-hidden="true" />
        <span>Fit-to-screen zoom (85%) is active for compact scaled displays. You can turn this off in Display and theme options.</span>
      </div>
      <div className="flex items-center space-x-2 shrink-0 ml-4">
        <Button variant="subtle" size="compact-xs" onClick={() => setFitToScreenZoom(false)}>Turn off zoom</Button>
        <Button
          variant="default"
          size="compact-xs"
          onClick={dismissNotice}
          aria-label="Dismiss display zoom notice"
        >Dismiss</Button>
      </div>
    </div>
  );
}

export function NextStepBanner(): React.JSX.Element | null {
  const isFocusMode = useUIStore((s) => s.isFocusMode);
  const getNextStepGuidance = useUIStore((s) => s.getNextStepGuidance);
  const selectedProject = useUIStore((s) => s.selectedProject);
  const projectMetadata = useUIStore((s) => s.projectMetadata);
  const setActiveStage = useUIStore((s) => s.setActiveStage);
  const setActiveSubStep = useUIStore((s) => s.setActiveSubStep);
  const activeStage = useUIStore((s) => s.activeStage);
  const activeSubStep = useUIStore((s) => s.activeSubStep);
  const setPendingAction = useUIStore((s) => s.setPendingAction);
  useUIStore((s) => s.stageStatuses.outputs.status);
  useReviewStore((s) => s.labelledCount);
  const hasOpenRound = useReviewStore((s) => s.candidatePairs.length > 0),
    isJobRunning = useJobProgressStore((s) => s.status === 'running');
  const isActiveQueueRound = activeStage === 'review' && (activeSubStep.review || 'queue') === 'queue' && hasOpenRound;
  const g = selectedProject && projectMetadata ? getNextStepGuidance() : null;
  if (isFocusMode ||
    activeStage === 'projects' ||
    !g ||
    (activeStage === g.targetStage &&
      (!g.targetSubStep ||
        activeSubStep[g.targetStage] === g.targetSubStep)) ||
    isJobRunning ||
    (g.targetSubStep === 'queue' &&
      hasOpenRound) ||
    isActiveQueueRound)
    return null;
  return (
    <div
      role="region"
      aria-label="Recommended next step"
      className="mx-6 mt-4 p-3 rounded-lg bg-primary-tint border border-primary/30 flex items-center justify-between shadow-sm"
    >
      <div className="flex items-center space-x-2.5 text-xs text-foreground">
        <Sparkles className="w-4 h-4 text-primary shrink-0" />
        <span className="leading-snug">
          {g.message}
        </span>
      </div>
      <Button
        size="compact-xs"
        onClick={() => {
          setActiveStage(
            g.targetStage,
            g.targetSubStep
          );
          if (g.targetSubStep) {
            setActiveSubStep(
              g.targetStage,
              g.targetSubStep
            );
            if (g.runsAction)
              setPendingAction(g.targetSubStep);
          }
        }}
        rightSection={<ArrowRight className="w-3.5 h-3.5" />}
        className="shrink-0 ml-4"
      >
        {g.actionLabel}
      </Button>
    </div>
  );
}

const STALE_ORIGIN_ROUTES: Record<StaleOriginStage, readonly [PipelineStage, PipelineSubStep]> = {
  ingest: ['ingest', 'profile'],
  normalize: ['ingest', 'macros'],
  comparisons: ['matching', 'training'],
  blocking: ['matching', 'predict'],
  train: ['matching', 'predict'],
  predict: ['matching', 'predict'],
  review: ['matching', 'predict'],
};

function resolveStalenessRoute(
  stage: PipelineStage,
  rec: StageStatusRecord,
  metadata: ProjectMetadata | null,
): readonly [PipelineStage, PipelineSubStep] {
  if (!metadata?.hasSources) return ['ingest', 'sources'];
  if (!metadata.isNormalized) return ['ingest', 'macros'];
  let target: readonly [PipelineStage, PipelineSubStep];
  if (rec.origin) {
    target = STALE_ORIGIN_ROUTES[rec.origin];
  } else {
    const r = (rec.reason ?? '').toLowerCase();
    if (/ground-truth/.test(r)) target = ['review', 'dashboard'];
    else if (/\bmaterialized\b/.test(r)) target = ['matching', 'training'];
    else if (/source|mapping|designation|semantic|unique id|ingest/.test(r)) target = ['ingest', 'profile'];
    else if (/macro|normaliz|synonym|librar/.test(r)) target = ['ingest', 'macros'];
    else if (/predict|retrained|rolled back|\bapplied\b|activated|bridge resolution|incremental matching/.test(r))
      target = [
        'matching',
        'predict'
      ];
    else if (/comparison|link mode|seed|training|review round|\blabel/.test(r)) target = ['matching', 'training'];
    else if (/blocking/.test(r)) target = ['matching', 'predict'];
    else target = stage === 'projects'
      ? [
        'ingest',
        'sources'
      ]
      : stage === 'ingest'
        ? [
          'ingest',
          'profile'
        ]
        : [
          'matching',
          'predict'
        ];
  }
  return target[0] === 'matching' && target[1] === 'predict' && !metadata.hasModel ? ['matching', 'training'] : target;
}

export interface StalenessBannerProps {
  className?: string | undefined;
  stageOverride?: PipelineStage | undefined;
  onRecompute?: (() => void) | undefined;
}
export function StalenessBanner({
  className = '',
  stageOverride,
  onRecompute
}: StalenessBannerProps): React.JSX.Element |
  null {
  const activeStage = useUIStore((s) => s.activeStage);
  const stageStatuses = useUIStore((s) => s.stageStatuses);
  const setActiveStage = useUIStore((s) => s.setActiveStage);
  const isFocusMode = useUIStore((s) => s.isFocusMode);
  const m = useUIStore((s) => s.projectMetadata);
  const stage = stageOverride ?? activeStage, rec = stageStatuses[stage];
  if (isFocusMode || rec?.status !== 'stale') return null;
  const reason = rec.reason ||
    'Upstream sources or model configuration have changed. Downstream predictions and clusters are stale.';
  const handleRecompute = (): void => {
    if (onRecompute) { onRecompute(); return; }
    const [targetStage, targetSubStep] = resolveStalenessRoute(stage, rec, m);
    setActiveStage(targetStage, targetSubStep);
  };
  return (
    <div
      role="alert"
      aria-live="polite"
      className={`mx-6 mt-3 px-4 py-2.5 rounded-lg bg-stale-tint border border-stale/40 flex items-center justify-between shadow-sm ${className}`}
    >
      <div className="flex items-center space-x-2.5 text-xs text-stale">
        <AlertTriangle className="w-4 h-4 shrink-0" />
        <div>
          <span className="font-semibold mr-1.5">Downstream Artifacts Stale:</span>
          <span>
            {reason}
          </span>
        </div>
      </div>
      <Button
        size="compact-xs"
        color="orange"
        onClick={handleRecompute}
        leftSection={<RefreshCw className="w-3 h-3" />}
        rightSection={<ArrowRight className="w-3 h-3" />}
        className="shrink-0 ml-4"
      >Recompute Artifacts</Button>
    </div>
  );
}

const STAGE_GUIDES: Record<PipelineStage, [string, LucideIcon, string, string[]]> = {
  projects: [
    'Stage 0: Projects & Workspaces',
    FolderOpen,
    'Manage local project workspaces, monitor hardware governor metrics, and configure environment options.',
    [
      'Recent workspaces',
      'Host environment & governor',
      'New workspace wizard'
    ]
  ],
  ingest: [
    'Stage 1: Ingestion & Profiling',
    Upload,
    'Import tabular datasets (CSV, Excel, Parquet), inspect column distributions and null rates, and apply cleaning macros.',
    [
      'Source datasets',
      'Column schema mapping',
      'Profiling metrics',
      'Normalization macros',
      'Domain synonym libraries'
    ]
  ],
  matching: [
    'Stage 2: Probabilistic Matching',
    Cpu,
    'Define Cartesian blocking rules, build multi-threshold comparison functions, train Fellegi-Sunter parameters, and score pairs.',
    [
      'Blocking rules',
      'Comparison level editor',
      'EM parameter training',
      'Model diagnostics',
      'Predict & cluster scoring'
    ]
  ],
  review: [
    'Stage 3: Clerical Review',
    CheckSquare,
    'Evaluate high-uncertainty candidate record pairs in Focus Mode and update model weights with active learning.',
    [
      'Interactive queue',
      'Review rounds history',
      'Accuracy dashboard',
      '4-Line benchmark lab'
    ]
  ],
  outputs: [
    'Stage 4: Outputs & Clustering',
    Download,
    'Cluster resolved predictions into canonical entity IDs, inspect graph topology, and stream exports to disk.',
    [
      'Entity cluster viewer',
      'Graph density & hairballs',
      'Export tables (CSV/Parquet)',
      'Incremental linkage'
    ]
  ],
};
type ShortcutRow = [string, string, LucideIcon?, string?, string?];
const SHORTCUT_GROUPS: ReadonlyArray<[string, ReadonlyArray<ShortcutRow>]> = [
  [
    'Global Navigation',
    [
      [
        'Ctrl + 0 / Alt + 0',
        'Jump to Stage 0: Projects & Workspaces'
      ],
      [
        'Ctrl + 1 / Alt + 1',
        'Jump to Stage 1: Ingestion & Profiling'
      ],
      [
        'Ctrl + 2 / Alt + 2',
        'Jump to Stage 2: Matching & Model Training'
      ],
      [
        'Ctrl + 3 / Alt + 3',
        'Jump to Stage 3: Clerical Review'
      ],
      [
        'Ctrl + 4 / Alt + 4',
        'Jump to Stage 4: Outputs & Clusters'
      ]
    ]
  ],
  [
    'Actions & Utilities',
    [
      [
        'Ctrl + K',
        'Command Palette / Navigation Search'
      ],
      [
        'Ctrl + S',
        'Save active configuration or project settings'
      ],
      [
        'Ctrl + J',
        'Toggle background tasks Job Drawer'
      ],
      [
        'F1',
        'Open current screen guide & keyboard shortcuts'
      ],
      [
        '?',
        'Show keyboard shortcuts reference'
      ],
      [
        'Esc',
        'Close open dialog or drawer'
      ]
    ]
  ],
  [
    'Review Queue Controls',
    [
      [
        'M / Y / 1',
        'Mark active candidate pair as Match',
        Check,
        'text-match',
        'text-match bg-match-tint border-match/30'
      ],
      [
        'N / 2',
        'Mark active candidate pair as Non-Match',
        X,
        'text-nonmatch',
        'text-nonmatch bg-nonmatch-tint border-nonmatch/30'
      ],
      [
        'U / 3',
        'Mark active candidate pair as Unsure',
        HelpCircle,
        'text-muted-foreground',
        'text-muted-foreground bg-muted border-border'
      ],
      [
        'B',
        'Toggle blind review mode (hide match weights)'
      ],
      [
        '← / → / Backspace / Ctrl + Z',
        'Navigate previous / next candidate pair'
      ],
      [
        'R',
        'Retrain model from completed review round'
      ]
    ]
  ],
];

export function KeyboardShortcutsModal(): React.JSX.Element | null {
  const isOpen = useUIStore((s) => s.activeModal === 'shortcuts');
  const closeModal = useUIStore((s) => s.closeModal);
  const activeStage = useUIStore((s) => s.activeStage);
  if (!isOpen) return null;
  const [guideName, GuideIcon, summary, substeps] = STAGE_GUIDES[activeStage] ?? STAGE_GUIDES.projects;
  return (
    <Modal
      opened
      onClose={closeModal}
      size="lg"
      styles={{ content: { boxShadow: OVERLAY_SHADOW } }}
      title={<span className="inline-flex items-center space-x-2 text-sm font-semibold">
        <Keyboard className="w-4 h-4 text-primary" />
        <span>Keyboard Shortcuts &amp; Screen Guide</span>
      </span>}
    >
      <div className="space-y-4">
        <div className="p-3.5 rounded-xl bg-primary-tint border border-primary/30 space-y-2">
          <div className="flex items-center space-x-2 text-xs font-semibold text-primary">
            <GuideIcon className="w-4 h-4" />
            <span>Current Screen: {guideName}</span>
          </div>
          <p className="text-xs text-muted-foreground leading-relaxed">{summary}</p>
          <div className="flex flex-wrap items-center gap-1.5 pt-1">
            <span className="text-xs text-muted-foreground flex items-center mr-1"><Info className="w-3 h-3 mr-1 text-primary" />Available views:</span>
            {substeps.map((sub) => <span
              key={sub}
              className="px-2 py-0.5 rounded-md bg-primary-tint border border-primary/30 text-xs text-primary"
            >
              {sub}
            </span>)}
          </div>
        </div>
        {SHORTCUT_GROUPS.map(([title, rows]) => (
          <div key={title} className="space-y-1.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">{title}</h3>
            {rows.map(([key, desc, RowIcon, iconCls, pillCls]) => (
              <div
                key={key}
                className="flex items-center justify-between py-1.5 px-2.5 rounded-lg hover:bg-muted text-xs"
              >
                <span className="text-muted-foreground flex items-center space-x-1.5">
                  {RowIcon &&
                    <RowIcon className={`w-3.5 h-3.5 shrink-0 ${iconCls ??
                      ''}`} />}
                  <span>
                    {desc}
                  </span>
                </span>
                <kbd className={`px-2 py-0.5 rounded font-mono text-xs border ml-3 shrink-0 ${pillCls ??
                  'bg-card border-border text-primary'}`}>
                  {key}
                </kbd>
              </div>
            ))}
          </div>
        ))}
        <div className="pt-3 border-t border-border flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="light"
              size="xs"
              leftSection={<Compass className="w-3.5 h-3.5" />}
              onClick={() => {
                closeModal();
                try {
                  localStorage.removeItem('fuse_intro_completed');
                } catch { /* ignore */ }
                useUIStore.getState().setActiveStage('projects');
                useUIStore.getState().openModal('intro');
              }}
            >Restart Product Tour</Button>
            <Button
              variant="subtle"
              size="xs"
              leftSection={<BookOpen className="w-3.5 h-3.5" />}
              onClick={() => useUIStore.getState().openModal(
                'docs',
                {
                  tab: 'stages',
                  stage: activeStage
                }
              )}
            >Open documentation</Button>
            <Button
              variant="subtle"
              size="xs"
              leftSection={<Info className="w-3.5 h-3.5" />}
              onClick={() => useUIStore.getState().openModal('about')}
            >About FUSE</Button>
          </div>
          <Button variant="default" size="xs" onClick={closeModal}>Close</Button>
        </div>
      </div>
    </Modal>
  );
}

const isEditableTarget = (el: EventTarget | null): boolean =>
  el instanceof HTMLElement && (['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName) || el.isContentEditable);

function OfflineHelpHotkeys(): null {
  useWindowEvent('keydown', (e: KeyboardEvent) => {
    if (e.defaultPrevented || typeof e.key !== 'string') return;
    const ui = useUIStore.getState(), jobs = useJobStore.getState(), mod = e.ctrlKey || e.metaKey;
    if (e.key === 'Escape') {
      if (ui.activeModal) { e.preventDefault(); ui.closeModal(); }
      else if (jobs.isDrawerOpen) { e.preventDefault(); jobs.setDrawerOpen(false); }
      return;
    }
    if (isEditableTarget(e.target)) return;
    if (e.key === 'F1') { e.preventDefault(); ui.openModal('shortcuts', { isContextHelp: true }); return; }
    if (!mod && !e.altKey && e.key === '?') { e.preventDefault(); ui.openModal('shortcuts'); }
  });
  return null;
}

function OnlineHotkeys(): null {
  useGlobalHotkeys();
  return null;
}

export interface AppShellProps { children: React.ReactNode; }
export function AppShell({ children }: AppShellProps): React.JSX.Element {
  const { status } = useEngine();
  const activeStage = useUIStore((s) => s.activeStage);
  const sqlConsoleOpen = useUIStore((s) => s.activeModal === 'sql_console');
  const docsOpen = useUIStore((s) => s.activeModal === 'docs');
  const aboutOpen = useUIStore((s) => s.activeModal === 'about');
  const openModal = useUIStore((s) => s.openModal);
  const closeModal = useUIStore((s) => s.closeModal);
  const isFocusMode = useUIStore((s) => s.isFocusMode);
  const setSidebarCollapsed = useUIStore((s) => s.setSidebarCollapsed);
  const isLowMemory = useJobStore((s) => s.isLowMemory);
  const hideChrome = isFocusMode && status !== 'error';
  useJobEventSync();

  useEffect(
    () => {
      if (typeof document !== 'undefined')
        document.documentElement.classList.toggle(
          'reduce-motion',
          isLowMemory
        );
    },
    [isLowMemory]
  );
  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mql = window.matchMedia('(max-width: 1439px)');
    const onChange = (e: MediaQueryListEvent | MediaQueryList): void => setSidebarCollapsed(e.matches);
    onChange(mql); mql.addEventListener('change', onChange);
    return () => mql.removeEventListener('change', onChange);
  }, [setSidebarCollapsed]);

  return (
    <div className="flex flex-col h-screen overflow-hidden bg-background text-foreground selection:bg-primary selection:text-primary-foreground">
      {!hideChrome && <TopBar />}
      <div className="flex flex-1 overflow-hidden">
        {!hideChrome && <StageSidebar />}
        <main className="flex-1 flex flex-col overflow-y-auto bg-background scroll-smooth scroll-pt-16 scroll-pb-12">
          <DisplayZoomNotice />{status !== 'error' && <><NextStepBanner /><StalenessBanner /></>}
          <div
            key={activeStage}
            className="flex-1 p-6 max-w-7xl w-full mx-auto transition-opacity duration-150 ease-out"
          >
            <ErrorBoundary FallbackComponent={StageErrorFallback}>{children}</ErrorBoundary>
          </div>
        </main>
      </div>
      {!hideChrome && <JobBar />}<JobDrawer />
      <KeyboardShortcutsModal />
      {docsOpen && (
        <Suspense fallback={null}>
          <LazyDocumentationDrawer />
        </Suspense>
      )}
      {aboutOpen && (
        <Suspense fallback={null}>
          <LazyAboutModal
            opened
            onClose={closeModal}
            onOpenDocs={() => openModal('docs', { tab: 'stages', stage: activeStage })}
          />
        </Suspense>
      )}
      {status === 'error' && <OfflineHelpHotkeys />}
      {status === 'online' && (
        <>
          <OnlineHotkeys />
          <CommandPalette />
          {sqlConsoleOpen && (
            <Suspense fallback={null}>
              <LazySqlConsoleModal />
            </Suspense>
          )}
        </>
      )}
    </div>
  );
}
