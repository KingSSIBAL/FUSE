import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Drawer } from '@mantine/core';
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Clock,
  Copy,
  Inbox,
  PauseCircle,
  PlayCircle,
  RefreshCw,
  Trash2,
  X,
  XCircle
} from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import {
  useJobStore,
  selectFilteredJobs,
  selectRunningCount,
  selectQueuedCount,
  type JobDrawerFilter,
  type JobItemState
} from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { cancelJobApiV1JobsJobIdCancelPost, resumeJobApiV1JobsJobIdResumePost } from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { copyToClipboard } from '@/lib/clipboard';
import { scrubDiagnosticText } from '@/lib/diagnosticsBundle';
import { showToast } from '@/lib/toast';

const DRAWER_SHADOW = '0 4px 16px rgb(15 23 42 / 0.08)';
const fmtDur = (sec: number): string => {
  if (!Number.isFinite(sec) ||
    sec < 0)
    return '0s';
  const m = Math.floor(sec / 60),
    s = Math.floor(sec % 60);
  return m === 0
    ? `${s}s`
    : `${m}m ${s.toString().padStart(
      2,
      '0'
    )}s`;
};
const TRAIN = [
  'Model Train',
  'bg-primary-tint text-primary border-primary/30'
] as const,
  SCORE = [
    'Scoring',
    'bg-match-tint text-match border-match/30'
  ] as const;
const INCREMENTAL = [
  'Incremental Match',
  'bg-match-tint text-match border-match/30'
] as const,
  RETRAIN = [
    'Retrain Round',
    'bg-primary-tint text-primary border-primary/30'
  ] as const;
const KINDS: Record<string, readonly [string, string]> = {
  import: [
    'Import',
    'bg-primary-tint text-primary border-primary/30'
  ],
  profile: [
    'Profiling',
    'bg-primary-tint text-primary border-primary/30'
  ],
  normalize: [
    'Macro Clean',
    'bg-primary-tint text-primary border-primary/30'
  ],
  train: TRAIN,
  train_u: TRAIN,
  train_em: TRAIN,
  train_labels: TRAIN,
  train_guided: [
    'Guided Train',
    'bg-primary-tint text-primary border-primary/30'
  ],
  train_retrain_round: RETRAIN,
  score_full: SCORE,
  score_pool: SCORE,
  predict: SCORE,
  incremental_match: INCREMENTAL,
  match_incremental: INCREMENTAL,
  cluster: [
    'Clustering',
    'bg-done-tint text-done border-done/30'
  ],
  retrain_round: RETRAIN,
  benchmark: [
    'Benchmark',
    'bg-stale-tint text-stale border-stale/40'
  ],
  export: [
    'Export',
    'bg-muted text-muted-foreground border-border'
  ]
};
const STATUSES: Record<string, [React.ReactNode, string, string]> = {
  running: [
    <RefreshCw
      key="r"
      className="w-3 h-3 animate-spin"
    />,
    'Running',
    'text-primary'
  ],
  queued: [
    <Clock
      key="q"
      className="w-3 h-3"
    />,
    'Queued',
    'text-stale'
  ],
  completed: [
    <CheckCircle2
      key="c"
      className="w-3.5 h-3.5"
    />,
    'Done',
    'text-done'
  ],
  done: [
    <CheckCircle2
      key="d"
      className="w-3.5 h-3.5"
    />,
    'Done',
    'text-done'
  ],
  failed: [
    <AlertCircle
      key="f"
      className="w-3.5 h-3.5"
    />,
    'Failed',
    'text-destructive'
  ],
  cancelled: [
    <XCircle
      key="x"
      className="w-3.5 h-3.5"
    />,
    'Cancelled',
    'text-muted-foreground'
  ],
  interrupted: [
    <PauseCircle
      key="i"
      className="w-3.5 h-3.5"
    />,
    'Interrupted',
    'text-stale'
  ]
};

function barTone(status: string): string {
  if (status === 'completed' || status === 'done') return 'bg-done';
  if (status === 'failed') return 'bg-destructive';
  if (status === 'cancelled' || status === 'interrupted') return 'bg-stale';
  return 'bg-primary';
}

const JobItem: React.FC<{ job: JobItemState }> = React.memo(({ job }) => {
  const { client } = useEngine();
  const setJobCancelling = useJobStore((s) => s.setJobCancelling),
    setJobResuming = useJobStore((s) => s.setJobResuming);
  const [elapsed, setElapsed] = useState(0), [copied, setCopied] = useState(false);
  const copyTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => { if (copyTimer.current) clearTimeout(copyTimer.current); }, []);
  useEffect(() => {
    const calc = () => {
      const st = Date.parse(job.startedAt ||
        job.createdAt);
      return Number.isNaN(st)
        ? 0
        : Math.max(
          0,
          ((job.finishedAt
            ? Date.parse(job.finishedAt)
            : Date.now()) - st) / 1000
        );
    };
    setElapsed(calc());
    if (job.status !== 'running' && job.status !== 'queued') return undefined;
    const id = setInterval(() => setElapsed(calc()), 1000);
    return () => clearInterval(id);
  }, [job.startedAt, job.createdAt, job.finishedAt, job.status]);

  const runAction = async (kind: 'cancel' | 'resume') => {
    if (!client || (kind === 'cancel' ? job.isCancelling : job.isResuming)) return;
    const toggle = kind === 'cancel' ? setJobCancelling : setJobResuming;
    toggle(job.id, true);
    try {
      if (kind === 'cancel')
        await cancelJobApiV1JobsJobIdCancelPost(
          job.id,
          { client }
        ); else
        await resumeJobApiV1JobsJobIdResumePost(
          job.id,
          { client }
        );
    }
    catch (err) { showToast.problem(`Failed to ${kind} job`, err); }
    finally { toggle(job.id, false); }
  };

  const percent = useJobProgressStore((s) => {
    const raw = s.activeJobId === job.id
      ? s.percentage
      : (job.progress ??
        0) * 100;
    return Number.isFinite(raw)
      ? Math.max(
        0,
        Math.min(
          100,
          Math.round(raw)
        )
      )
      : 0;
  });
  const liveEta = useJobProgressStore((s) => (s.activeJobId === job.id ? s.eta_s : job.eta_s));
  const unitsDone = useJobProgressStore((s) => (s.activeJobId === job.id &&
    s.unitsDone !== null
    ? s.unitsDone
    : job.unitsDone));
  const unitsTotal = useJobProgressStore((s) => (s.activeJobId === job.id &&
    s.unitsTotal !== null
    ? s.unitsTotal
    : job.unitsTotal));
  const rawUnit = (job as {
    unit?: string |
    null;
    units?: string |
    null
  }).unit ??
    (job as {
      unit?: string |
      null;
      units?: string |
      null
    }).units ??
    (job.data?.unit as string |
      null |
      undefined) ??
    (job.params?.unit as string |
      null |
      undefined);
  const unitStr = typeof rawUnit === 'string' && rawUnit.trim() ? rawUnit.trim() : 'items';
  const [kindLabel, kindCls] = KINDS[job.kind] ?? [job.kind, 'bg-muted text-muted-foreground border-border'];
  const statusInfo = STATUSES[job.status],
    canCancel = job.status === 'running' ||
      job.status === 'queued',
    canResume = job.status === 'interrupted' ||
      job.status === 'failed' ||
      job.status === 'cancelled';

  return (
    <div className="p-4 rounded-lg bg-card/80 border border-border text-xs space-y-3 transition-colors duration-150 ease-out hover:border-input">
      <div className="flex items-center justify-between">
        <div className="flex items-center space-x-2">
          <span className={`px-2 py-0.5 rounded text-xs font-medium border ${kindCls}`}>{kindLabel}</span>
          {statusInfo &&
            <span className={`flex items-center space-x-1 font-medium ${statusInfo[2]}`}>
              {statusInfo[0]}
              <span>
                {statusInfo[1]}
              </span>
            </span>}
        </div>
        <div className="flex items-center space-x-3 text-muted-foreground">
          <span className="font-mono tabular-nums">{fmtDur(elapsed)}</span>
          <button
            type="button"
            aria-label="Copy job ID"
            title={`Copy Job ID: ${job.id}`}
            onClick={() => void copyToClipboard(job.id).then((ok) => {
              if (ok) {
                setCopied(true);
                showToast.success('Job ID copied to clipboard');
                if (copyTimer.current)
                  clearTimeout(copyTimer.current);
                copyTimer.current = setTimeout(
                  () => setCopied(false),
                  2000
                );
              } else {
                showToast.error('Failed to copy job ID to clipboard');
              }
            })}
            className="p-1.5 min-h-[28px] min-w-[28px] inline-flex items-center justify-center rounded hover:text-foreground"
          >
            <Copy className="w-3 h-3" />
          </button>
          {copied && <span className="text-xs text-done">Copied</span>}
        </div>
      </div>
      <div className="space-y-1">
        <div className="flex justify-between items-center text-xs">
          <span className="text-muted-foreground font-medium truncate max-w-[240px]">
            {job.currentStep ||
              job.step
              ? `Step: ${job.currentStep ||
              job.step}`
              : job.message ||
              'Processing...'}
          </span>
          <span className="font-mono tabular-nums text-muted-foreground">{percent}%</span>
        </div>
        <div
          role="progressbar"
          aria-valuenow={percent}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label={job.currentStep ||
            job.step ||
            job.message ||
            `${kindLabel} progress`}
          className="w-full bg-card rounded-full h-1.5 overflow-hidden border border-border"
        >
          <div
            className={`h-full w-full origin-left transition-transform duration-150 ease-out ${barTone(job.status)}`}
            style={{ transform: `scaleX(${percent / 100})` }}
          />
        </div>
      </div>
      <div className="flex justify-between items-center text-xs text-muted-foreground pt-0.5 tabular-nums">
        <div>
          {unitsDone != null &&
            unitsTotal != null &&
            <span>{unitsDone.toLocaleString()} / {unitsTotal.toLocaleString()} {unitStr}</span>}
          {job.rowsOut !== undefined &&
            job.rowsOut > 0 &&
            <span className="ml-2 font-mono">({job.rowsOut.toLocaleString()} rows)</span>}
        </div>
        {job.status === 'running' &&
          liveEta !== null &&
          liveEta !== undefined &&
          <span>ETA: <span className="font-mono">~{fmtDur(liveEta)}</span></span>}
      </div>
      {job.error &&
        <div className="p-2.5 rounded bg-destructive-tint border border-destructive/40 text-destructive text-xs font-mono whitespace-pre-wrap break-all">
          {job.error}
        </div>}
      {(canCancel || canResume) && (
        <div className="flex justify-end items-center space-x-2 pt-1 border-t border-border">
          {job.status === 'failed' && (
            <button
              type="button"
              onClick={() => {
                const rawStep = job.currentStep || job.step;
                const payload = {
                  job_id: job.id,
                  kind: job.kind,
                  status: job.status,
                  step: rawStep ? scrubDiagnosticText(rawStep) : null,
                  error: job.error ? scrubDiagnosticText(job.error) : null,
                  message: job.message ? scrubDiagnosticText(job.message) : null,
                  created_at: job.createdAt,
                  finished_at: job.finishedAt,
                };
                void copyToClipboard(JSON.stringify(payload, null, 2)).then((ok) => {
                  if (ok) showToast.success('Job diagnostic JSON copied to clipboard');
                  else showToast.error('Failed to copy job diagnostic JSON to clipboard');
                });
              }}
              className="px-2.5 py-1 min-h-[28px] inline-flex items-center rounded bg-muted text-foreground border border-border space-x-1"
            >
              <Copy className="w-3 h-3" />
              <span>Copy Diagnostic JSON</span>
            </button>
          )}
          {canCancel &&
            <button
              type="button"
              onClick={() => void runAction('cancel')}
              disabled={job.isCancelling}
              className="px-2.5 py-1 min-h-[28px] inline-flex items-center rounded bg-destructive-tint text-destructive border border-destructive/40 space-x-1"
            >
              <XCircle className="w-3 h-3" />
              <span>
                {job.isCancelling
                  ? 'Cancelling...'
                  : 'Cancel Task'}
              </span>
            </button>}
          {canResume &&
            <button
              type="button"
              onClick={() => void runAction('resume')}
              disabled={job.isResuming}
              className="px-2.5 py-1 min-h-[28px] inline-flex items-center rounded bg-done-tint text-done border border-done/30 space-x-1"
            >
              <PlayCircle className="w-3 h-3" />
              <span>
                {job.isResuming
                  ? 'Resuming...'
                  : 'Resume Task'}
              </span>
            </button>}
        </div>
      )}
    </div>
  );
});
JobItem.displayName = 'JobItem';

export const JobDrawer: React.FC = () => {
  const isDrawerOpen = useJobStore((s) => s.isDrawerOpen);
  const setDrawerOpen = useJobStore((s) => s.setDrawerOpen);
  const activeFilter = useJobStore((s) => s.activeFilter);
  const setFilter = useJobStore((s) => s.setFilter);
  const clearCompletedJobs = useJobStore((s) => s.clearCompletedJobs);
  const isLowMemory = useJobStore((s) => s.isLowMemory);
  const dismissLowMemoryAlert = useJobStore((s) => s.dismissLowMemoryAlert);
  const filteredJobs = useJobStore(useShallow((s) => (!isDrawerOpen ? [] : selectFilteredJobs(s))));
  const activeTotal = useJobStore(selectRunningCount) + useJobStore(selectQueuedCount);

  const handleClose = useCallback((): void => {
    setDrawerOpen(false);
    if (typeof document !== 'undefined') {
      document.querySelector<HTMLElement>('[data-testid="job-bar-drawer-toggle"]')?.focus();
    }
  }, [setDrawerOpen]);

  if (!isDrawerOpen) return null;

  return (
    <Drawer
      opened={isDrawerOpen}
      onClose={handleClose}
      position="right"
      size="md"
      trapFocus
      returnFocus={false}
      withinPortal={false}
      withCloseButton={false}
      title="Background Tasks"
      aria-label="Background Tasks"
      transitionProps={{ duration: 150, exitDuration: 0, timingFunction: 'ease-out' }}
      styles={{
        header: { display: 'none' },
        body: { padding: 0, height: '100%', display: 'flex', flexDirection: 'column' },
        content: {
          boxShadow: DRAWER_SHADOW,
          backgroundColor: 'rgb(var(--card))',
          borderLeft: '1px solid rgb(var(--border))',
          display: 'flex',
          flexDirection: 'column',
        },
      }}
    >
      <div
        role="region"
        aria-label="Background Tasks Drawer"
        className="flex flex-col h-full overflow-hidden bg-card text-foreground"
      >
        <div className="h-12 px-4 flex items-center justify-between gap-2 border-b border-border bg-card/80 shrink-0 select-none">
          <span className="flex items-center space-x-2.5">
            <Activity
              className="w-4 h-4 text-primary"
              aria-hidden="true"
            /><span className="text-xs font-semibold text-foreground">Background Tasks</span>
            {activeTotal > 0 &&
              <span className="px-2 py-0.5 rounded-full text-xs font-bold bg-primary-tint text-primary border border-primary/30 tabular-nums">{activeTotal} active</span>}
          </span>
          <button
            type="button"
            onClick={handleClose}
            title="Minimize to status bar"
            aria-label="Close background tasks drawer"
            className="p-1 min-h-[28px] min-w-[28px] inline-flex items-center justify-center rounded text-muted-foreground hover:text-foreground hover:bg-muted"
          >
            <ChevronDown className="w-4 h-4" />
          </button>
        </div>
        <div className="flex-1 flex flex-col overflow-hidden bg-card">
          {isLowMemory &&
            <div className="p-2.5 mx-3 mt-3 rounded-lg bg-stale-tint border border-stale/40 text-stale text-xs flex items-center justify-between">
              <div className="flex items-center space-x-2">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span>Low host memory. Concurrency throttled by governor.</span>
              </div>
              <button
                type="button"
                onClick={dismissLowMemoryAlert}
                aria-label="Dismiss low host memory alert"
                className="p-0.5 min-h-[28px] min-w-[28px] inline-flex items-center justify-center rounded"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>}
          <div className="px-3 py-2 flex items-center justify-between border-b border-border text-xs shrink-0">
            <div className="flex items-center space-x-1">
              {([
                'all',
                'running',
                'completed',
                'failed'
              ] as JobDrawerFilter[]).map((f) => <button
                key={f}
                type="button"
                onClick={() => setFilter(f)}
                aria-pressed={activeFilter === f}
                className={`px-2 py-0.5 min-h-[28px] min-w-[28px] inline-flex items-center justify-center rounded capitalize transition-colors duration-150 ease-out ${activeFilter === f
                  ? 'bg-muted text-foreground font-semibold'
                  : 'text-muted-foreground hover:text-foreground hover:bg-muted'}`}
              >
                {f}
              </button>)}
            </div>
            <button
              type="button"
              onClick={clearCompletedJobs}
              className="text-muted-foreground hover:text-foreground min-h-[28px] inline-flex items-center space-x-1"
            >
              <Trash2 className="w-3 h-3" />
              <span>Clear Done</span>
            </button>
          </div>
          <div className="flex-1 overflow-y-auto p-3 space-y-2">
            {filteredJobs.length === 0
              ? <div className="py-12 flex flex-col items-center justify-center text-muted-foreground space-y-2">
                <Inbox className="w-8 h-8 opacity-40" />
                <span className="text-xs">No tasks in this view</span>
              </div>
              : filteredJobs.map((job) => <JobItem
                key={job.id}
                job={job}
              />)}
          </div>
        </div>
      </div>
    </Drawer>
  );
};
