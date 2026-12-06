import type React from 'react';
import { Tooltip } from '@mantine/core';
import {
  FolderKanban, Database, GitMerge, CheckSquare, DownloadCloud, PanelLeftClose, PanelLeft,
  CheckCircle2, AlertTriangle, Loader2, Lock, Circle, CircleDot, type LucideIcon,
} from 'lucide-react';
import { useUIStore, type PipelineStage, type StageStatus } from '@/state/useUIStore';
import { cn } from '@/lib/utils';

const BADGE_CONFIGS: Record<StageStatus, [string, LucideIcon, string]> = {
  not_started: ['Not started', Circle, 'bg-muted text-muted-foreground border-border'],
  ready: ['Ready', CircleDot, 'bg-primary-tint text-primary border-primary/30'],
  done: ['Done', CheckCircle2, 'bg-done-tint text-done border-done/30'],
  stale: ['Stale', AlertTriangle, 'bg-stale-tint text-stale border-stale/30'],
  running: ['Running', Loader2, 'bg-primary-tint text-primary border-primary/30 animate-pulse'],
  locked: ['Locked', Lock, 'bg-muted text-muted-foreground border-border'],
};

function StatusBadge({ status }: { status: StageStatus }): React.JSX.Element {
  const [label, Icon, classes] = BADGE_CONFIGS[status] ?? BADGE_CONFIGS.not_started;
  return (
    <span className={`inline-flex items-center space-x-1.5 font-medium rounded-full border transition-colors duration-150 ease-out px-2 py-0.5 text-xs ${classes}`}>
      <Icon className={`w-3 h-3 ${status === 'running' ? 'animate-spin' : ''}`} />
      <span>{label}</span>
    </span>
  );
}

const ITEMS: ReadonlyArray<{ id: PipelineStage; label: string; icon: LucideIcon; shortcut: string }> = [
  { id: 'projects', label: 'Projects', icon: FolderKanban, shortcut: '0' },
  { id: 'ingest', label: '1 Ingest', icon: Database, shortcut: '1' },
  { id: 'matching', label: '2 Matching', icon: GitMerge, shortcut: '2' },
  { id: 'review', label: '3 Review', icon: CheckSquare, shortcut: '3' },
  { id: 'outputs', label: '4 Export', icon: DownloadCloud, shortcut: '4' },
];

export function StageSidebar(): React.JSX.Element {
  const activeStage = useUIStore((s) => s.activeStage);
  const isCollapsed = useUIStore((s) => s.sidebarCollapsed);
  const toggleSidebar = useUIStore((s) => s.toggleSidebar);
  const setActiveStage = useUIStore((s) => s.setActiveStage);
  const stageStatuses = useUIStore((s) => s.stageStatuses);

  return (
    <aside
      aria-label="Pipeline stages"
      className={cn(
        'relative flex flex-col bg-card border-r border-border transition-[width] duration-150 ease-out select-none shrink-0 scroll-pb-12',
        isCollapsed
          ? 'w-14'
          : 'w-[220px]'
      )}
    >
      <div className="flex items-center justify-between h-10 px-3 border-b border-border">
        {!isCollapsed && <span className="text-xs font-semibold text-muted-foreground">Pipeline stages</span>}
        <button
          type="button"
          onClick={toggleSidebar}
          className="p-1 rounded text-muted-foreground hover:text-foreground hover:bg-muted transition-colors duration-150 ease-out ml-auto min-w-[28px] min-h-[28px] flex items-center justify-center"
          title={isCollapsed
            ? 'Expand sidebar'
            : 'Collapse sidebar'}
          aria-label={isCollapsed
            ? 'Expand sidebar'
            : 'Collapse sidebar'}
        >
          {isCollapsed
            ? <PanelLeft className="w-4 h-4" />
            : <PanelLeftClose className="w-4 h-4" />}
        </button>
      </div>
      <nav className="flex-1 overflow-y-auto p-2 space-y-1">
        {ITEMS.map((item) => {
          const Icon = item.icon,
            isActive = activeStage === item.id,
            rec = stageStatuses[item.id] ??
              { status: 'not_started' },
            isLocked = rec.status === 'locked';
          const statusLabel = (BADGE_CONFIGS[rec.status] ?? BADGE_CONFIGS.not_started)[0];
          const stageLabel = `${item.label} (Ctrl+${item.shortcut}) — ${statusLabel}${rec.reason
            ? `: ${rec.reason}`
            : ''}`;
          return (
            <Tooltip key={item.id} label={rec.reason ?? ''} disabled={!rec.reason} withinPortal={false}>
              <span className="block">
                <button
                  type="button"
                  data-testid={`stage-nav-${item.id}`}
                  aria-current={isActive
                    ? 'step'
                    : undefined}
                  aria-disabled={isLocked}
                  disabled={isLocked}
                  onClick={() => setActiveStage(item.id)}
                  title={stageLabel}
                  aria-label={stageLabel}
                  className={cn(
                    'w-full flex items-center justify-between px-2.5 py-2 rounded-lg text-xs font-medium transition-colors duration-150 ease-out group min-h-[32px]',
                    isActive
                      ? 'bg-primary text-primary-foreground shadow-sm'
                      : 'text-muted-foreground hover:bg-muted hover:text-foreground',
                    isLocked &&
                    'opacity-50 cursor-not-allowed'
                  )}
                >
                  <div className="flex items-center space-x-2.5 truncate">
                    <Icon className={cn(
                      'w-4 h-4 shrink-0',
                      isActive
                        ? 'text-primary-foreground'
                        : 'text-muted-foreground group-hover:text-foreground'
                    )} />
                    {!isCollapsed &&
                      <span className="truncate">
                        {item.label}
                      </span>}
                  </div>
                  {!isCollapsed &&
                    <div className="flex items-center space-x-1.5 shrink-0 ml-1">
                      <StatusBadge status={rec.status} />
                      <kbd className="hidden group-hover:inline-block px-1 py-0.5 rounded bg-card border border-border text-xs text-muted-foreground font-mono">^{item.shortcut}</kbd>
                    </div>}
                </button>
              </span>
            </Tooltip>
          );
        })}
      </nav>
    </aside>
  );
}
