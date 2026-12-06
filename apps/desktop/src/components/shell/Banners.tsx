import React from 'react';
import { Button } from '@mantine/core';
import { AlertTriangle, ArrowRight, Monitor, RefreshCw, Sparkles } from 'lucide-react';
import type { StaleOriginStage } from '@/lib/columnUtils';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useReviewStore } from '@/state/useReviewStore';
import {
  useUIStore,
  type PipelineStage,
  type PipelineSubStep,
  type ProjectMetadata,
  type StageStatusRecord,
} from '@/state/useUIStore';

export function DisplayZoomNotice(): React.JSX.Element | null {
  const isFocusMode = useUIStore((s) => s.isFocusMode);
  const noticeOpen = useUIStore((s) => s.fitToScreenNoticeOpen);
  const setFitToScreenZoom = useUIStore((s) => s.setFitToScreenZoom);
  const dismissNotice = useUIStore((s) => s.dismissFitToScreenNotice);
  if (isFocusMode || !noticeOpen) return null;
  return (
    <div
      role="region"
      aria-label="Display scaling notice"
      className={
        'mx-6 mt-3 px-4 py-2.5 rounded-lg bg-primary-tint border border-primary/30 ' +
        'flex items-center justify-between text-xs text-foreground'
      }
    >
      <div className="flex items-center space-x-2.5">
        <Monitor className="w-4 h-4 text-primary shrink-0" aria-hidden="true" />
        <span>
          Fit-to-screen zoom (85%) is active for compact scaled displays. You can turn this off in Display and theme
          options.
        </span>
      </div>
      <div className="flex items-center space-x-2 shrink-0 ml-4">
        <Button variant="subtle" size="compact-xs" onClick={() => setFitToScreenZoom(false)}>
          Turn off zoom
        </Button>
        <Button variant="default" size="compact-xs" onClick={dismissNotice} aria-label="Dismiss display zoom notice">
          Dismiss
        </Button>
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
  const hasOpenRound = useReviewStore((s) => s.candidatePairs.length > 0);
  const isJobRunning = useJobProgressStore((s) => s.status === 'running');
  const isActiveQueueRound = activeStage === 'review' && (activeSubStep.review || 'queue') === 'queue' && hasOpenRound;
  const g = selectedProject && projectMetadata ? getNextStepGuidance() : null;
  if (
    isFocusMode ||
    activeStage === 'projects' ||
    !g ||
    (activeStage === g.targetStage && (!g.targetSubStep || activeSubStep[g.targetStage] === g.targetSubStep)) ||
    isJobRunning ||
    (g.targetSubStep === 'queue' && hasOpenRound) ||
    isActiveQueueRound
  ) {
    return null;
  }
  return (
    <div
      role="region"
      aria-label="Recommended next step"
      className={
        'mx-6 mt-4 p-3 rounded-lg bg-primary-tint border border-primary/30 ' +
        'flex items-center justify-between shadow-sm'
      }
    >
      <div className="flex items-center space-x-2.5 text-xs text-foreground">
        <Sparkles className="w-4 h-4 text-primary shrink-0" />
        <span className="leading-snug">{g.message}</span>
      </div>
      <Button
        size="compact-xs"
        onClick={() => {
          setActiveStage(g.targetStage, g.targetSubStep);
          if (g.targetSubStep) {
            setActiveSubStep(g.targetStage, g.targetSubStep);
            if (g.runsAction) setPendingAction(g.targetSubStep);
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
    else if (/predict|retrained|rolled back|\bapplied\b|activated|bridge resolution|incremental matching/.test(r)) {
      target = ['matching', 'predict'];
    } else if (/comparison|link mode|seed|training|review round|\blabel/.test(r)) {
      target = ['matching', 'training'];
    } else if (/blocking/.test(r)) {
      target = ['matching', 'predict'];
    } else {
      target = stage === 'projects' ? ['ingest', 'sources'] : stage === 'ingest' ? ['ingest', 'profile'] : ['matching', 'predict'];
    }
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
  onRecompute,
}: StalenessBannerProps): React.JSX.Element | null {
  const activeStage = useUIStore((s) => s.activeStage);
  const stageStatuses = useUIStore((s) => s.stageStatuses);
  const setActiveStage = useUIStore((s) => s.setActiveStage);
  const isFocusMode = useUIStore((s) => s.isFocusMode);
  const m = useUIStore((s) => s.projectMetadata);
  const stage = stageOverride ?? activeStage;
  const rec = stageStatuses[stage];
  if (isFocusMode || rec?.status !== 'stale') return null;
  const reason =
    rec.reason || 'Upstream sources or model configuration have changed. Downstream predictions and clusters are stale.';
  const handleRecompute = (): void => {
    if (onRecompute) {
      onRecompute();
      return;
    }
    const [targetStage, targetSubStep] = resolveStalenessRoute(stage, rec, m);
    setActiveStage(targetStage, targetSubStep);
  };
  return (
    <div
      role="alert"
      aria-live="polite"
      className={
        `mx-6 mt-3 px-4 py-2.5 rounded-lg bg-stale-tint border border-stale/40 ` +
        `flex items-center justify-between shadow-sm ${className}`
      }
    >
      <div className="flex items-center space-x-2.5 text-xs text-stale">
        <AlertTriangle className="w-4 h-4 shrink-0" />
        <div>
          <span className="font-semibold mr-1.5">Downstream Artifacts Stale:</span>
          <span>{reason}</span>
        </div>
      </div>
      <Button
        size="compact-xs"
        color="orange"
        onClick={handleRecompute}
        leftSection={<RefreshCw className="w-3 h-3" />}
        rightSection={<ArrowRight className="w-3 h-3" />}
        className="shrink-0 ml-4"
      >
        Recompute Artifacts
      </Button>
    </div>
  );
}
