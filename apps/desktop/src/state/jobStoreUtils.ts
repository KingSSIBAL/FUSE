import type { JobEventEnvelope } from '../api/sse';
import { useUIStore } from './useUIStore';

export type { JobEventEnvelope };
export type JobStatus = 'queued' | 'running' | 'completed' | 'done' | 'failed' | 'cancelled' | 'interrupted';
export type JobDrawerFilter = 'all' | 'running' | 'completed' | 'failed';

export interface JobItemState {
  id: string;
  kind: string;
  status: JobStatus;
  progress: number;
  currentStep: string | null;
  step: string | null;
  message: string | null;
  error: string | null;
  eta_s: number | null;
  createdAt: string;
  startedAt: string | null;
  finishedAt: string | null;
  unitsDone?: number | undefined;
  unitsTotal?: number | undefined;
  rowsOut?: number | undefined;
  params?: Record<string, unknown> | undefined;
  data?: Record<string, unknown> | undefined;
  isCancelling?: boolean | undefined;
  isResuming?: boolean | undefined;
}

export interface JobStoreState {
  jobs: Record<string, JobItemState>;
  activeJobId: string | null;
  activeJobIds: string[];
  recentJobIds: string[];
  isDrawerOpen: boolean;
  activeFilter: JobDrawerFilter;
  selectedJobId: string | null;
  isLowMemory: boolean;
}

export type HydratedJobInput = {
  id: string;
  kind: string;
  status: string;
  progress: number;
  eta_s?: number | null | undefined;
  error?: string | null | undefined;
  created_at: string;
  started_at?: string | null | undefined;
  finished_at?: string | null | undefined;
  params?: Record<string, unknown> | undefined;
};

export interface HydratedTerminatedJob {
  id: string;
  kind: string;
  status: JobStatus;
  error: string | null;
}

export interface JobStoreActions {
  handleJobEvent: (event: JobEventEnvelope) => void;
  hydrateJobs: (jobs: HydratedJobInput[]) => HydratedTerminatedJob[];
  setDrawerOpen: (open: boolean) => void;
  toggleDrawer: () => void;
  setFilter: (filter: JobDrawerFilter) => void;
  selectJob: (jobId: string | null) => void;
  setJobCancelling: (jobId: string, cancelling: boolean) => void;
  setJobResuming: (jobId: string, resuming: boolean) => void;
  clearJobs: () => void;
  clearCompletedJobs: () => void;
  dismissLowMemoryAlert: () => void;
  resetJobStore: () => void;
}

export const JOB_EVENTS = new Set([
  'job.queued',
  'job.started',
  'job.step',
  'job.done',
  'job.failed',
  'job.cancelled',
  'job.interrupted',
]);

export const isTerm = (s: JobStatus): boolean =>
  s === 'completed' || s === 'done' || s === 'failed' || s === 'cancelled' || s === 'interrupted';

export const isResumableTerm = (s: JobStatus): boolean =>
  s === 'failed' || s === 'cancelled' || s === 'interrupted';

export const clamp = (v: unknown, fb = 0): number =>
  Math.min(1, Math.max(0, typeof v === 'number' && Number.isFinite(v) ? v : fb));

export const isNewerTs = (nextTs?: string | null, prevTs?: string | null): boolean => {
  if (!nextTs) return false;
  if (!prevTs) return true;
  const a = Date.parse(nextTs);
  const b = Date.parse(prevTs);
  return Number.isFinite(a) && Number.isFinite(b) ? a > b : nextTs > prevTs;
};

export const INITIAL_JOB_STATE: JobStoreState = {
  jobs: {},
  activeJobId: null,
  activeJobIds: [],
  recentJobIds: [],
  isDrawerOpen: false,
  activeFilter: 'all',
  selectedJobId: null,
  isLowMemory: false,
};

export function nextJobItem(ex: JobItemState | undefined, ev: JobEventEnvelope, ts: string): JobItemState | null {
  if (!ev.job_id || !JOB_EVENTS.has(ev.event_type)) return null;
  const b: JobItemState = ex
    ? { ...ex }
    : {
        id: ev.job_id,
        kind: ev.kind || 'task',
        status: 'queued',
        progress: 0,
        currentStep: null,
        step: null,
        message: null,
        error: null,
        eta_s: null,
        createdAt: ts,
        startedAt: ev.event_type === 'job.queued' ? null : ts,
        finishedAt: null,
        isCancelling: false,
        isResuming: false,
      };
  const prog = ex ? Math.max(ex.progress, clamp(ev.progress, ex.progress)) : clamp(ev.progress, 0);
  const st = ev.step ?? ex?.step ?? null;
  const eta = ev.eta_s !== undefined ? ev.eta_s : (ex?.eta_s ?? null);
  const unitsDone = ev.units_done !== undefined ? ev.units_done : ex?.unitsDone;
  const unitsTotal = ev.units_total !== undefined ? ev.units_total : ex?.unitsTotal;
  const rowsOut = ev.rows_out !== undefined && ev.rows_out !== null ? ev.rows_out : ex?.rowsOut;

  if (ev.event_type === 'job.queued') {
    return {
      ...b,
      id: ev.job_id,
      kind: ev.kind || ex?.kind || 'task',
      status: 'queued',
      progress: 0,
      currentStep: ev.step ?? null,
      step: ev.step ?? null,
      message: ev.message ?? 'Job queued',
      error: null,
      eta_s: ev.eta_s ?? null,
      unitsDone: ev.units_done,
      unitsTotal: ev.units_total,
      rowsOut: ev.rows_out ?? undefined,
      createdAt: ts,
      startedAt: null,
      finishedAt: null,
      params: (ev.params ?? ev.data?.['params']) as Record<string, unknown> | undefined,
      data: ev.data,
      isCancelling: false,
      isResuming: false,
    };
  }
  if (ev.event_type === 'job.started') {
    return {
      ...b,
      status: 'running',
      progress: prog,
      currentStep: st,
      step: st,
      message: ev.message ?? 'Job started',
      error: null,
      startedAt: ts,
      finishedAt: null,
      isCancelling: false,
      isResuming: false,
      eta_s: eta,
      unitsDone,
      unitsTotal,
      rowsOut,
    };
  }
  if (ev.event_type === 'job.step') {
    return {
      ...b,
      status: 'running',
      progress: prog,
      currentStep: st,
      step: st,
      message: ev.message ?? (st ? `Step: ${st}` : null),
      eta_s: eta,
      unitsDone,
      unitsTotal,
      rowsOut,
    };
  }
  if (ev.event_type === 'job.done') {
    return {
      ...b,
      status: 'completed',
      progress: 1,
      eta_s: 0,
      unitsDone,
      unitsTotal,
      rowsOut,
      message: ev.message ?? 'Completed successfully',
      error: null,
      finishedAt: ts,
      data: ev.data ?? ex?.data,
      isCancelling: false,
      isResuming: false,
    };
  }
  if (ev.event_type === 'job.failed') {
    return {
      ...b,
      status: 'failed',
      error: ev.error ?? ev.message ?? 'Job failed with error',
      message: ev.message ?? 'Failed',
      eta_s: null,
      unitsDone,
      unitsTotal,
      rowsOut,
      finishedAt: ts,
      isCancelling: false,
      isResuming: false,
    };
  }
  const c = ev.event_type === 'job.cancelled';
  return {
    ...b,
    status: c ? 'cancelled' : 'interrupted',
    message: ev.message ?? (c ? 'Job cancelled by user' : 'Job interrupted'),
    eta_s: null,
    unitsDone,
    unitsTotal,
    rowsOut,
    finishedAt: ts,
    isCancelling: false,
    isResuming: false,
  };
}

export const restoreBarFocus = () => {
  if (typeof document === 'undefined' || useUIStore.getState().isFocusMode) return;
  if (document.querySelector('[aria-label="Background Tasks Drawer"]')?.contains(document.activeElement)) {
    document.querySelector<HTMLButtonElement>('[data-testid="job-bar-drawer-toggle"]')?.focus();
  }
};

export const selectRunningCount = (s: JobStoreState): number =>
  s.activeJobIds.filter((id) => s.jobs[id]?.status === 'running').length;

export const selectQueuedCount = (s: JobStoreState): number =>
  s.activeJobIds.filter((id) => s.jobs[id]?.status === 'queued').length;

export const selectFilteredJobs = (s: JobStoreState): JobItemState[] => {
  const u = Array.from(
    new Map(
      [...s.activeJobIds, ...s.recentJobIds]
        .map((id) => s.jobs[id])
        .filter((j): j is JobItemState => Boolean(j))
        .map((j) => [j.id, j]),
    ).values(),
  );
  return s.activeFilter === 'running'
    ? u.filter((j) => j.status === 'running' || j.status === 'queued')
    : s.activeFilter === 'completed'
      ? u.filter((j) => j.status === 'completed' || j.status === 'done')
      : s.activeFilter === 'failed'
        ? u.filter((j) => j.status === 'failed' || j.status === 'cancelled' || j.status === 'interrupted')
        : u;
};
