import React from 'react';
import {
  Database,
  Wand2,
  Filter,
  Sliders,
  CheckSquare,
  GitMerge,
  DownloadCloud,
  CheckCircle2,
  Clock,
  Loader2,
  AlertTriangle,
  Lock,
  ChevronRight
} from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useUIStore, type PipelineStage, type StageStatus } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { cn } from '@/lib/utils';

interface StageConfig {
  id: string;
  stage: PipelineStage;
  subStep?: string |
  undefined;
  title: string;
  subtitle: string;
  icon: 'Database' |
  'Wand2' |
  'Filter' |
  'Sliders' |
  'CheckSquare' |
  'GitMerge' |
  'DownloadCloud';
}
export interface PipelineVisualizerProps {
  activeStage?: PipelineStage |
  undefined;
  className?: string |
  undefined;
  onStageSelect?: ((stage: PipelineStage) => void) |
  undefined;
}

const STAGE_CONFIGS: StageConfig[] = [
  {
    id: 'sources',
    stage: 'ingest',
    subStep: 'sources',
    title: 'Ingest Sources',
    subtitle: 'Raw CSV, Parquet & Excel datasets',
    icon: 'Database'
  },
  {
    id: 'macros',
    stage: 'ingest',
    subStep: 'macros',
    title: 'Normalization Macros',
    subtitle: 'Cleaning UDFs & standardizations',
    icon: 'Wand2'
  },
  {
    id: 'blocking',
    stage: 'matching',
    subStep: 'blocking',
    title: 'Blocking Buckets',
    subtitle: 'Cartesian pair reduction rules',
    icon: 'Filter'
  },
  {
    id: 'comparisons',
    stage: 'matching',
    subStep: 'comparisons',
    title: 'Comparison Vectors',
    subtitle: 'Splink 5 waterfall similarity scoring',
    icon: 'Sliders'
  },
  {
    id: 'review',
    stage: 'review',
    subStep: 'queue',
    title: 'Review',
    subtitle: 'Active-learning clerical review and threshold calibration',
    icon: 'CheckSquare'
  },
  {
    id: 'clustering',
    stage: 'outputs',
    subStep: 'clusters',
    title: 'Clustering & Resolution',
    subtitle: 'Disjoint entity connected components',
    icon: 'GitMerge'
  },
  {
    id: 'outputs',
    stage: 'outputs',
    subStep: 'export',
    title: 'Output Exports',
    subtitle: 'Excel workbooks & Parquet distributions',
    icon: 'DownloadCloud'
  },
];

function handlePipelineKeyDown(e: React.KeyboardEvent<HTMLButtonElement>, isLocked: boolean): void {
  if (isLocked && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); return; }
  if (e.key === 'ArrowRight' || e.key === 'ArrowDown' || e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
    e.preventDefault();
    const p = e.currentTarget.parentElement, forward = e.key === 'ArrowRight' || e.key === 'ArrowDown';
    const target = forward
      ? (e.currentTarget.nextElementSibling ??
        p?.firstElementChild)
      : (e.currentTarget.previousElementSibling ??
        p?.lastElementChild);
    (target as HTMLElement | null)?.focus();
  }
}

const ICONS = { Database, Wand2, Filter, Sliders, CheckSquare, GitMerge, DownloadCloud };
const JOB_KEYWORDS: Record<string, string[]> = {
  sources: [
    'sources',
    'import',
    'profile',
    'ingest'
  ],
  macros: [
    'macros',
    'norm',
    'macro',
    'clean'
  ],
  blocking: [
    'blocking',
    'block'
  ],
  comparisons: [
    'comparisons',
    'train_em',
    'train_u',
    'train_guided',
    'train_prior',
    'train_full',
    'train_initial',
    'em_training',
    'score',
    'predict',
    'compar',
    'u_estimation'
  ],
  review: [
    'retrain',
    'review',
    'auto_label',
    'train_labels',
    'oracle'
  ],
  clustering: [
    'clustering',
    'cluster'
  ],
  outputs: [
    'outputs',
    'export',
    'output',
    'incremental'
  ]
};
const SUB_GROUPS: Record<string, string[]> = {
  sources: [
    'sources',
    'mapping',
    'profile'
  ],
  macros: [
    'macros',
    'diff',
    'libraries'
  ],
  blocking: ['blocking'],
  comparisons: [
    'comparisons',
    'training',
    'diagnostics',
    'predict'
  ],
  review: [
    'queue',
    'rounds',
    'dashboard'
  ],
  clustering: [
    'clusters',
    'graph'
  ],
  outputs: [
    'export',
    'incremental'
  ]
};

export const PipelineVisualizer: React.FC<PipelineVisualizerProps> = ({
  activeStage: propStage,
  className = '',
  onStageSelect
}) => {
  const {
    activeStage: storeStage,
    activeSubStep,
    stageStatuses,
    setActiveStage,
    setActiveSubStep,
  } = useUIStore(
    useShallow((s) => ({
      activeStage: s.activeStage,
      activeSubStep: s.activeSubStep,
      stageStatuses: s.stageStatuses,
      setActiveStage: s.setActiveStage,
      setActiveSubStep: s.setActiveSubStep,
    })),
  );
  const jobs = useJobStore((s) => s.jobs);
  const activeJobIds = useJobStore((s) => s.activeJobIds);
  const curStage = propStage || storeStage;

  const getStatus = (cfg: StageConfig): StageStatus | 'pending' => {
    const st = stageStatuses[cfg.stage]?.status;
    if (st === 'locked') return 'locked';
    const stageKey = cfg.id;
    const subGroup = SUB_GROUPS[stageKey] ?? SUB_GROUPS[cfg.stage] ?? [];
    const curSub = activeSubStep[cfg.stage];
    const keys = Array.from(new Set([
      ...(JOB_KEYWORDS[stageKey] ?? [stageKey]),
      ...subGroup,
      ...(cfg.subStep ? [cfg.subStep] : []),
    ]));
    if (activeJobIds.some((id) => {
      const j = jobs[id];
      if (!j || j.status !== 'running') return false;
      const kind = (j.kind || '').toLowerCase();
      const step = (j.step || j.currentStep || '').toLowerCase();
      const target = kind && kind !== 'task' ? kind : step;
      if (!target) return false;
      const matchesKey = keys.some((k) => target.includes(k.toLowerCase()));
      const matchesSubStage = Boolean(curSub && subGroup.includes(curSub) && target.includes(cfg.stage.toLowerCase()));
      return matchesKey || matchesSubStage;
    })) return 'running';
    if (st === 'running') {
      return !curSub ||
        curSub === cfg.subStep ||
        curSub === stageKey ||
        subGroup.includes(curSub)
        ? 'running'
        : 'pending';
    }
    return st || 'pending';
  };

  return (
    <nav aria-label="Workspace pipeline overview" className={cn('p-4 h-full flex flex-col justify-center', className)}>
      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-7 gap-3" role="group" aria-label="Pipeline steps">
        {STAGE_CONFIGS.map((cfg, idx) => {
          const Icon = ICONS[cfg.icon] ||
            Database,
            status = getStatus(cfg),
            isLocked = status === 'locked',
            curSub = activeSubStep[cfg.stage];
          const isActive = cfg.stage === curStage &&
            (!cfg.subStep ||
              !curSub ||
              cfg.subStep === curSub ||
              (SUB_GROUPS[cfg.id]?.includes(curSub) ??
                true));
          const statusIcon = status === 'done' ? <CheckCircle2 className="w-3.5 h-3.5 text-done" aria-hidden="true" />
            : status === 'running' ? <Loader2 className="w-3.5 h-3.5 text-primary animate-spin" aria-hidden="true" />
              : status === 'stale' ? <AlertTriangle className="w-3.5 h-3.5 text-stale" aria-hidden="true" />
                : status === 'locked' ? <Lock className="w-3.5 h-3.5 text-muted-foreground" aria-hidden="true" />
                  : <Clock className="w-3.5 h-3.5 text-muted-foreground" aria-hidden="true" />;
          return (
            <button
              key={cfg.id}
              type="button"
              aria-current={isActive
                ? 'step'
                : undefined}
              aria-label={`${cfg.title} - Status: ${status}`}
              aria-disabled={isLocked
                ? true
                : undefined}
              aria-describedby={`stage-desc-${cfg.id}`}
              onClick={() => {
                if (isLocked)
                  return;
                if (onStageSelect) {
                  onStageSelect(cfg.stage);
                  if (cfg.subStep &&
                    useUIStore.getState().isStageUnlocked(cfg.stage))
                    setActiveSubStep(
                      cfg.stage,
                      cfg.subStep
                    );
                } else {
                  setActiveStage(
                    cfg.stage,
                    cfg.subStep
                  );
                }
              }}
              onKeyDown={(e) => handlePipelineKeyDown(
                e,
                isLocked
              )}
              className={cn(
                'p-3 rounded-lg border text-left transition-colors flex flex-col justify-between space-y-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-ring',
                isLocked
                  ? 'opacity-50 cursor-not-allowed bg-muted/40 border-border'
                  : isActive
                    ? 'bg-primary-tint border-primary/60 ring-1 ring-ring/30'
                    : 'bg-card border-border hover:border-input hover:bg-muted'
              )}
            >
              <div className="flex items-center justify-between">
                <div className="p-1.5 rounded-md bg-muted text-primary">
                  <Icon
                    className="w-4 h-4"
                    aria-hidden="true"
                  />
                </div>
                <div className="flex items-center space-x-1">
                  <span
                    className="inline-flex items-center"
                    title={`Status: ${status}`}
                  >
                    {statusIcon}
                    <span className="sr-only">Status: {status}</span>
                  </span>
                  {idx < STAGE_CONFIGS.length - 1 &&
                    <ChevronRight
                      className="w-3 h-3 text-muted-foreground hidden lg:inline"
                      aria-hidden="true"
                    />}
                </div>
              </div>
              <div>
                <p className={`text-xs font-semibold ${isActive
                  ? 'text-primary'
                  : 'text-foreground'}`}>
                  {cfg.title}
                </p>
                <p
                  id={`stage-desc-${cfg.id}`}
                  className="text-xs text-muted-foreground line-clamp-1 mt-0.5"
                >
                  {cfg.subtitle}
                </p>
              </div>
            </button>
          );
        })}
      </div>
    </nav>
  );
};
