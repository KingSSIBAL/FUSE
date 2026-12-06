import React from 'react';
import { Button, Modal } from '@mantine/core';
import {
  BookOpen,
  Check,
  CheckSquare,
  Compass,
  Cpu,
  Download,
  FolderOpen,
  HelpCircle,
  Info,
  Keyboard,
  Upload,
  X,
  type LucideIcon,
} from 'lucide-react';
import { useUIStore, type PipelineStage } from '@/state/useUIStore';
import { OVERLAY_SHADOW } from '@/theme';

const STAGE_GUIDES: Record<PipelineStage, [string, LucideIcon, string, string[]]> = {
  projects: [
    'Stage 0: Projects & Workspaces',
    FolderOpen,
    'Manage local project workspaces, monitor hardware governor metrics, and configure environment options.',
    ['Recent workspaces', 'Host environment & governor', 'New workspace wizard'],
  ],
  ingest: [
    'Stage 1: Ingestion & Profiling',
    Upload,
    'Import tabular datasets (CSV, Excel, Parquet), inspect column distributions and null rates, and apply cleaning macros.',
    ['Source datasets', 'Column schema mapping', 'Profiling metrics', 'Normalization macros', 'Domain synonym libraries'],
  ],
  matching: [
    'Stage 2: Probabilistic Matching',
    Cpu,
    'Define Cartesian blocking rules, build multi-threshold comparison functions, train Fellegi-Sunter parameters, and score pairs.',
    ['Blocking rules', 'Comparison level editor', 'EM parameter training', 'Model diagnostics', 'Predict & cluster scoring'],
  ],
  review: [
    'Stage 3: Clerical Review',
    CheckSquare,
    'Evaluate high-uncertainty candidate record pairs in Focus Mode and update model weights with active learning.',
    ['Interactive queue', 'Review rounds history', 'Accuracy dashboard', '4-Line benchmark lab'],
  ],
  outputs: [
    'Stage 4: Outputs & Clustering',
    Download,
    'Cluster resolved predictions into canonical entity IDs, inspect graph topology, and stream exports to disk.',
    ['Entity cluster viewer', 'Graph density & hairballs', 'Export tables (CSV/Parquet)', 'Incremental linkage'],
  ],
};

type ShortcutRow = [string, string, LucideIcon?, string?, string?];
const SHORTCUT_GROUPS: ReadonlyArray<[string, ReadonlyArray<ShortcutRow>]> = [
  [
    'Global Navigation',
    [
      ['Ctrl + 0 / Alt + 0', 'Jump to Stage 0: Projects & Workspaces'],
      ['Ctrl + 1 / Alt + 1', 'Jump to Stage 1: Ingestion & Profiling'],
      ['Ctrl + 2 / Alt + 2', 'Jump to Stage 2: Matching & Model Training'],
      ['Ctrl + 3 / Alt + 3', 'Jump to Stage 3: Clerical Review'],
      ['Ctrl + 4 / Alt + 4', 'Jump to Stage 4: Outputs & Clusters'],
    ],
  ],
  [
    'Actions & Utilities',
    [
      ['Ctrl + K', 'Command Palette / Navigation Search'],
      ['Ctrl + S', 'Save active configuration or project settings'],
      ['Ctrl + J', 'Toggle background tasks Job Drawer'],
      ['F1', 'Open current screen guide & keyboard shortcuts'],
      ['?', 'Show keyboard shortcuts reference'],
      ['Esc', 'Close open dialog or drawer'],
    ],
  ],
  [
    'Review Queue Controls',
    [
      ['M / Y / 1', 'Mark active candidate pair as Match', Check, 'text-match', 'text-match bg-match-tint border-match/30'],
      [
        'N / 2',
        'Mark active candidate pair as Non-Match',
        X,
        'text-nonmatch',
        'text-nonmatch bg-nonmatch-tint border-nonmatch/30',
      ],
      ['U / 3', 'Mark active candidate pair as Unsure', HelpCircle, 'text-muted-foreground', 'text-muted-foreground bg-muted border-border'],
      ['B', 'Toggle blind review mode (hide match weights)'],
      ['← / → / Backspace / Ctrl + Z', 'Navigate previous / next candidate pair'],
      ['R', 'Retrain model from completed review round'],
    ],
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
      title={
        <span className="inline-flex items-center space-x-2 text-sm font-semibold">
          <Keyboard className="w-4 h-4 text-primary" />
          <span>Keyboard Shortcuts &amp; Screen Guide</span>
        </span>
      }
    >
      <div className="space-y-4">
        <div className="p-3.5 rounded-xl bg-primary-tint border border-primary/30 space-y-2">
          <div className="flex items-center space-x-2 text-xs font-semibold text-primary">
            <GuideIcon className="w-4 h-4" />
            <span>Current Screen: {guideName}</span>
          </div>
          <p className="text-xs text-muted-foreground leading-relaxed">{summary}</p>
          <div className="flex flex-wrap items-center gap-1.5 pt-1">
            <span className="text-xs text-muted-foreground flex items-center mr-1">
              <Info className="w-3 h-3 mr-1 text-primary" />
              Available views:
            </span>
            {substeps.map((sub) => (
              <span
                key={sub}
                className="px-2 py-0.5 rounded-md bg-primary-tint border border-primary/30 text-xs text-primary"
              >
                {sub}
              </span>
            ))}
          </div>
        </div>
        {SHORTCUT_GROUPS.map(([title, rows]) => (
          <div key={title} className="space-y-1.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">{title}</h3>
            {rows.map(([key, desc, RowIcon, iconCls, pillCls]) => (
              <div key={key} className="flex items-center justify-between py-1.5 px-2.5 rounded-lg hover:bg-muted text-xs">
                <span className="text-muted-foreground flex items-center space-x-1.5">
                  {RowIcon && <RowIcon className={`w-3.5 h-3.5 shrink-0 ${iconCls ?? ''}`} />}
                  <span>{desc}</span>
                </span>
                <kbd
                  className={`px-2 py-0.5 rounded font-mono text-xs border ml-3 shrink-0 ${
                    pillCls ?? 'bg-card border-border text-primary'
                  }`}
                >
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
                } catch {
                  /* ignore */
                }
                useUIStore.getState().setActiveStage('projects');
                useUIStore.getState().openModal('intro');
              }}
            >
              Restart Product Tour
            </Button>
            <Button
              variant="subtle"
              size="xs"
              leftSection={<BookOpen className="w-3.5 h-3.5" />}
              onClick={() => useUIStore.getState().openModal('docs', { tab: 'stages', stage: activeStage })}
            >
              Open documentation
            </Button>
            <Button
              variant="subtle"
              size="xs"
              leftSection={<Info className="w-3.5 h-3.5" />}
              onClick={() => useUIStore.getState().openModal('about')}
            >
              About FUSE
            </Button>
          </div>
          <Button variant="default" size="xs" onClick={closeModal}>
            Close
          </Button>
        </div>
      </div>
    </Modal>
  );
}
