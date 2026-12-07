import React from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Activity, CheckCircle2, AlertCircle, ChevronDown, ChevronUp, Loader2, StopCircle } from 'lucide-react';
import { unwrap } from '@/api/client';
import { cancelJobApiV1JobsJobIdCancelPost, systemInfoApiV1SystemInfoGet } from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useEngine } from '@/context/EngineContext';
import { showToast } from '@/lib/toast';

const fmtEta = (s: number | null): string => {
  if (s === null || !Number.isFinite(s)) return '';
  const total = Math.round(s);
  if (total <= 0) return '';
  return total < 60 ? `ETA ${total}s` : `ETA ${Math.floor(total / 60)}m ${total % 60}s`;
};

function formatStatusAnnouncement(status: string, step: string | null, message: string | null): string {
  if (status === 'running') return `Job running${step ? `, step: ${step}` : ''}`;
  if (status === 'done') return `Job completed successfully: ${message || 'Done'}`;
  if (status === 'failed') return `Job failed: ${message || 'Error occurred'}`;
  if (status === 'queued') return 'Job queued';
  if (status === 'cancelled') return `Job cancelled: ${message || 'Cancelled'}`;
  if (status === 'interrupted') return `Job interrupted: ${message || 'Interrupted'}`;
  return 'Engine idle: No active jobs';
}

export function JobBar(): React.JSX.Element {
  const percentage = useJobProgressStore((s) => s.percentage);
  const status = useJobProgressStore((s) => s.status);
  const message = useJobProgressStore((s) => s.message);
  const eta_s = useJobProgressStore((s) => s.eta_s);
  const step = useJobProgressStore((s) => s.step);
  const activeJobId = useJobProgressStore((s) => s.activeJobId);
  const isDrawerOpen = useJobStore((s) => s.isDrawerOpen);
  const toggleDrawer = useJobStore((s) => s.toggleDrawer);
  const setJobCancelling = useJobStore((s) => s.setJobCancelling);
  const storeCancelling = useJobStore((s) => (activeJobId ? Boolean(s.jobs[activeJobId]?.isCancelling) : false));
  const engine = useEngine();

  const { data: sys } = useQuery({
    queryKey: queryKeys.system.info(),
    queryFn: async ({ signal }) => unwrap(await systemInfoApiV1SystemInfoGet({
      client: engine.client ??
        undefined,
      signal
    })),
    enabled: engine.status === 'online' && Boolean(engine.client),
    refetchInterval: 15000,
  });
  const cancelJob = useMutation({
    mutationFn: async (jobId: string) => unwrap(await cancelJobApiV1JobsJobIdCancelPost(
      jobId,
      {
        client: engine.client ??
          undefined
      }
    )),
  });
  const [cancelling, setCancelling] = React.useState(false);
  const isCancelling = cancelling || storeCancelling || cancelJob.isPending;
  const ramPct = sys &&
    sys.ram_total_bytes > 0
    ? Math.round((1 - sys.ram_available_bytes / sys.ram_total_bytes) * 100)
    : null;
  const isRunning = status === 'running',
    isDone = status === 'done',
    isFailed = status === 'failed',
    pct = Math.min(
      100,
      Math.max(
        0,
        Math.round(percentage ||
          0)
      )
    );
  const etaText = fmtEta(eta_s);
  const statusAnnouncement = formatStatusAnnouncement(status, step, message);

  return (
    <div
      role="region"
      aria-label="Job progress status bar"
      className="h-9 px-4 bg-card border-t border-border text-muted-foreground flex items-center justify-between text-xs select-none relative overflow-hidden"
    >
      {isRunning && (
        <div
          role="progressbar"
          aria-valuenow={pct}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuetext={`${pct}% complete`}
          aria-label="Job progress"
          className="absolute top-0 inset-x-0 h-[2px] overflow-hidden"
        >
          <div
            className="h-full w-full bg-primary origin-left transition-transform duration-150 ease-out"
            style={{ transform: `scaleX(${pct / 100})` }}
          />
        </div>
      )}
      <div role="status" aria-live="polite" aria-atomic="true" className="sr-only">{statusAnnouncement}</div>
      <button
        type="button"
        onClick={toggleDrawer}
        aria-expanded={isDrawerOpen}
        className="flex items-center space-x-2.5 truncate pr-4 min-h-[28px] text-left hover:text-foreground transition-colors duration-150 ease-out cursor-pointer rounded py-1"
      >
        {isRunning
          ? <Loader2 className="w-3.5 h-3.5 text-primary animate-spin shrink-0" />
          : isDone
            ? <CheckCircle2 className="w-3.5 h-3.5 text-primary shrink-0" />
            : isFailed
              ? <AlertCircle className="w-3.5 h-3.5 text-destructive shrink-0" />
              : <Activity className="w-3.5 h-3.5 text-muted-foreground shrink-0" />}
        <span className="font-medium text-foreground truncate">
          {message ||
            (isRunning
              ? 'Processing background task...'
              : 'Idle — No active jobs')}
        </span>
        {step &&
          <span className="text-xs text-muted-foreground font-mono hidden sm:inline truncate">
            {`[${step}]`}
          </span>}
      </button>
      <div className="flex items-center space-x-3 shrink-0">
        {isRunning && (
          <>
            <span className="tabular-nums font-semibold text-primary text-xs">{pct}%</span>
            {etaText && <span className="text-muted-foreground text-xs tabular-nums hidden md:inline">{etaText}</span>}
            <button
              type="button"
              disabled={isCancelling}
              onClick={(e) => {
                e.stopPropagation();
                if (!activeJobId ||
                  !engine.client ||
                  isCancelling)
                  return;
                setCancelling(true);
                setJobCancelling(
                  activeJobId,
                  true
                );
                cancelJob.mutate(
                  activeJobId,
                  {
                    onError: (err) => {
                      showToast.problem(
                        'Failed to cancel job',
                        err
                      );
                    },
                    onSettled: () => {
                      setCancelling(false);
                      setJobCancelling(
                        activeJobId,
                        false
                      );
                    }
                  }
                );
              }}
              title={isCancelling
                ? 'Cancelling Job...'
                : 'Cancel Job'}
              aria-label="Cancel active job"
              className="p-1 min-h-[28px] min-w-[28px] inline-flex items-center justify-center rounded text-muted-foreground hover:text-destructive hover:bg-destructive-tint disabled:opacity-50 disabled:pointer-events-none"
            >
              <StopCircle className="w-3.5 h-3.5" />
            </button>
          </>
        )}
        <button
          type="button"
          data-testid="job-bar-drawer-toggle"
          onClick={toggleDrawer}
          aria-expanded={isDrawerOpen}
          title={isDrawerOpen
            ? 'Close Job Drawer'
            : 'Open Job Drawer'}
          aria-label={isDrawerOpen
            ? 'Close job drawer'
            : 'Open job drawer'}
          className="p-1 min-h-[28px] min-w-[28px] inline-flex items-center justify-center rounded text-muted-foreground hover:text-foreground hover:bg-muted"
        >
          {isDrawerOpen
            ? <ChevronDown className="w-3.5 h-3.5" />
            : <ChevronUp className="w-3.5 h-3.5" />}
        </button>
        <span
          className="flex items-center space-x-1.5 pl-3 border-l border-border tabular-nums"
          title={engine.status === 'online'
            ? 'Engine online'
            : `Engine ${engine.status}`}
        >
          <span
            aria-hidden="true"
            data-status-dot=""
            className={`status-dot w-2 h-2 rounded-full ${engine.status === 'online'
              ? 'bg-done'
              : engine.status === 'connecting'
                ? 'bg-stale'
                : 'bg-destructive'}`}
          />
          <span className="text-muted-foreground">
            {engine.status === 'online'
              ? 'Engine'
              : `Engine ${engine.status}`}
            {ramPct !== null &&
              ` · RAM ${ramPct}%`}
          </span>
        </span>
      </div>
    </div>
  );
}
