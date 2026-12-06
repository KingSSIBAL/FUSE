import { create } from 'zustand';
import { registerJobWatcher } from '../api/client';
import type { JobEventEnvelope } from '../api/sse';
import { useJobProgressStore } from './useJobProgressStore';
import { useUIStore } from './useUIStore';

export type { JobEventEnvelope };
export type JobStatus = 'queued' | 'running' | 'completed' | 'done' | 'failed' | 'cancelled' | 'interrupted';
export type JobDrawerFilter = 'all' | 'running' | 'completed' | 'failed';
export interface JobItemState {
  id: string;
  kind: string;
  status: JobStatus;
  progress: number;
  currentStep: string |
  null;
  step: string |
  null;
  message: string |
  null;
  error: string |
  null;
  eta_s: number |
  null;
  createdAt: string;
  startedAt: string |
  null;
  finishedAt: string |
  null;
  unitsDone?: number |
  undefined;
  unitsTotal?: number |
  undefined;
  rowsOut?: number |
  undefined;
  params?: Record<string, unknown> |
  undefined;
  data?: Record<string, unknown> |
  undefined;
  isCancelling?: boolean |
  undefined;
  isResuming?: boolean |
  undefined;
}
export interface JobStoreState {
  jobs: Record<string, JobItemState>;
  activeJobId: string |
  null;
  activeJobIds: string[];
  recentJobIds: string[];
  isDrawerOpen: boolean;
  activeFilter: JobDrawerFilter;
  selectedJobId: string |
  null;
  isLowMemory: boolean;
}
type HydratedJobInput = {
  id: string;
  kind: string;
  status: string;
  progress: number;
  eta_s?: number |
  null |
  undefined;
  error?: string |
  null |
  undefined;
  created_at: string;
  started_at?: string |
  null |
  undefined;
  finished_at?: string |
  null |
  undefined;
  params?: Record<string, unknown> |
  undefined
};
export interface HydratedTerminatedJob { id: string; kind: string; status: JobStatus; error: string | null; }
export interface JobStoreActions {
  handleJobEvent: (event: JobEventEnvelope) => void;
  hydrateJobs: (jobs: HydratedJobInput[]) => HydratedTerminatedJob[];
  setDrawerOpen: (open: boolean) => void;
  toggleDrawer: () => void;
  setFilter: (filter: JobDrawerFilter) => void;
  selectJob: (jobId: string |
    null) => void;
  setJobCancelling: (jobId: string, cancelling: boolean) => void;
  setJobResuming: (jobId: string, resuming: boolean) => void;
  clearJobs: () => void;
  clearCompletedJobs: () => void;
  dismissLowMemoryAlert: () => void;
  resetJobStore: () => void;
}

const EVENTS = new Set([
  'job.queued',
  'job.started',
  'job.step',
  'job.done',
  'job.failed',
  'job.cancelled',
  'job.interrupted'
]);
const isTerm = (s: JobStatus) => s === 'completed' ||
  s === 'done' ||
  s === 'failed' ||
  s === 'cancelled' ||
  s === 'interrupted';
const isResumableTerm = (s: JobStatus) => s === 'failed' || s === 'cancelled' || s === 'interrupted';
const clamp = (v: unknown, fb = 0) => Math.min(1, Math.max(0, typeof v === 'number' && Number.isFinite(v) ? v : fb));
const isNewerTs = (nextTs?: string | null, prevTs?: string | null): boolean => {
  if (!nextTs) return false;
  if (!prevTs) return true;
  const a = Date.parse(nextTs), b = Date.parse(prevTs);
  return Number.isFinite(a) && Number.isFinite(b) ? a > b : nextTs > prevTs;
};
const INITIAL: JobStoreState = {
  jobs: {},
  activeJobId: null,
  activeJobIds: [],
  recentJobIds: [],
  isDrawerOpen: false,
  activeFilter: 'all',
  selectedJobId: null,
  isLowMemory: false
};
let storeClearSeq = 0;

function nextItem(ex: JobItemState | undefined, ev: JobEventEnvelope, ts: string): JobItemState | null {
  if (!ev.job_id || !EVENTS.has(ev.event_type)) return null;
  const b: JobItemState = ex
    ? { ...ex }
    : {
      id: ev.job_id,
      kind: ev.kind ||
        'task',
      status: 'queued',
      progress: 0,
      currentStep: null,
      step: null,
      message: null,
      error: null,
      eta_s: null,
      createdAt: ts,
      startedAt: ev.event_type === 'job.queued'
        ? null
        : ts,
      finishedAt: null,
      isCancelling: false,
      isResuming: false
    };
  const prog = ex
    ? Math.max(
      ex.progress,
      clamp(
        ev.progress,
        ex.progress
      )
    )
    : clamp(
      ev.progress,
      0
    ),
    st = ev.step ??
      ex?.step ??
      null;
  const eta = ev.eta_s !== undefined ? ev.eta_s : (ex?.eta_s ?? null);
  const unitsDone = ev.units_done !== undefined ? ev.units_done : ex?.unitsDone;
  const unitsTotal = ev.units_total !== undefined ? ev.units_total : ex?.unitsTotal;
  const rowsOut = ev.rows_out !== undefined && ev.rows_out !== null ? ev.rows_out : ex?.rowsOut;
  if (ev.event_type === 'job.queued')
    return {
      ...b,
      id: ev.job_id,
      kind: ev.kind ||
        ex?.kind ||
        'task',
      status: 'queued',
      progress: 0,
      currentStep: ev.step ??
        null,
      step: ev.step ??
        null,
      message: ev.message ??
        'Job queued',
      error: null,
      eta_s: ev.eta_s ??
        null,
      unitsDone: ev.units_done,
      unitsTotal: ev.units_total,
      rowsOut: ev.rows_out ??
        undefined,
      createdAt: ts,
      startedAt: null,
      finishedAt: null,
      params: (ev.params ??
        ev.data?.['params']) as Record<string, unknown> |
        undefined,
      data: ev.data,
      isCancelling: false,
      isResuming: false
    };
  if (ev.event_type === 'job.started')
    return {
      ...b,
      status: 'running',
      progress: prog,
      currentStep: st,
      step: st,
      message: ev.message ??
        'Job started',
      error: null,
      startedAt: ts,
      finishedAt: null,
      isCancelling: false,
      isResuming: false,
      eta_s: eta,
      unitsDone,
      unitsTotal,
      rowsOut
    };
  if (ev.event_type === 'job.step')
    return {
      ...b,
      status: 'running',
      progress: prog,
      currentStep: st,
      step: st,
      message: ev.message ??
        (st
          ? `Step: ${st}`
          : null),
      eta_s: eta,
      unitsDone,
      unitsTotal,
      rowsOut
    };
  if (ev.event_type === 'job.done')
    return {
      ...b,
      status: 'completed',
      progress: 1,
      eta_s: 0,
      unitsDone,
      unitsTotal,
      rowsOut,
      message: ev.message ??
        'Completed successfully',
      error: null,
      finishedAt: ts,
      data: ev.data ??
        ex?.data,
      isCancelling: false,
      isResuming: false
    };
  if (ev.event_type === 'job.failed')
    return {
      ...b,
      status: 'failed',
      error: ev.error ??
        ev.message ??
        'Job failed with error',
      message: ev.message ??
        'Failed',
      eta_s: null,
      unitsDone,
      unitsTotal,
      rowsOut,
      finishedAt: ts,
      isCancelling: false,
      isResuming: false
    };
  const c = ev.event_type === 'job.cancelled';
  return {
    ...b,
    status: c
      ? 'cancelled'
      : 'interrupted',
    message: ev.message ??
      (c
        ? 'Job cancelled by user'
        : 'Job interrupted'),
    eta_s: null,
    unitsDone,
    unitsTotal,
    rowsOut,
    finishedAt: ts,
    isCancelling: false,
    isResuming: false
  };
}

const restoreBarFocus = () => {
  if (typeof document === 'undefined' || useUIStore.getState().isFocusMode) return;
  if (document.querySelector('[aria-label="Background Tasks Drawer"]')?.contains(document.activeElement)) {
    document.querySelector<HTMLButtonElement>('[data-testid="job-bar-drawer-toggle"]')?.focus();
  }
};

export const useJobStore = create<JobStoreState & JobStoreActions>()((set, get) => ({
  ...INITIAL,
  setDrawerOpen: (isDrawerOpen) => {
    if (!isDrawerOpen &&
      get().isDrawerOpen)
      restoreBarFocus();
    set({ isDrawerOpen });
  },
  toggleDrawer: () => { if (get().isDrawerOpen) restoreBarFocus(); set((s) => ({ isDrawerOpen: !s.isDrawerOpen })); },
  setFilter: (activeFilter) => set({ activeFilter }), selectJob: (selectedJobId) => set({ selectedJobId }), dismissLowMemoryAlert: () => set({ isLowMemory: false }),
  resetJobStore: () => { storeClearSeq += 1; set(INITIAL); },
  clearJobs: () => {
    storeClearSeq += 1;
    set({
      jobs: {},
      activeJobId: null,
      activeJobIds: [],
      recentJobIds: [],
      selectedJobId: null
    });
  },
  setJobCancelling: (
    id,
    v
  ) => set((s) => (s.jobs[id]
    ? {
      jobs: {
        ...s.jobs,
        [id]: {
          ...s.jobs[id],
          isCancelling: v
        }
      }
    }
    : s)),
  setJobResuming: (
    id,
    v
  ) => set((s) => (s.jobs[id]
    ? {
      jobs: {
        ...s.jobs,
        [id]: {
          ...s.jobs[id],
          isResuming: v
        }
      }
    }
    : s)),
  clearCompletedJobs: () => set((s) => {
    const jobs = Object.fromEntries(Object.entries(s.jobs).filter(([, j]) => j.status !== 'completed' &&
      j.status !== 'done' &&
      j.status !== 'cancelled'));
    return {
      jobs,
      activeJobIds: s.activeJobIds.filter((id) => id in jobs),
      recentJobIds: s.recentJobIds.filter((id) => id in jobs),
      activeJobId: s.activeJobId &&
        s.activeJobId in jobs
        ? s.activeJobId
        : null,
      selectedJobId: s.selectedJobId &&
        s.selectedJobId in jobs
        ? s.selectedJobId
        : null
    };
  }),
  hydrateJobs: (rawJobs) => {
    const newlyTerminated: HydratedTerminatedJob[] = [];
    set((s) => {
      const jobs: Record<string, JobItemState> = {}, activeJobIds: string[] = [], recent: string[] = [];
      const rawIds = new Set(rawJobs.map((r) => r.id));
      for (const [id, ex] of Object.entries(s.jobs)) {
        if (!isTerm(ex.status) && rawIds.has(id)) {
          jobs[id] = ex;
          activeJobIds.push(id);
        }
      }
      for (const r of rawJobs) {
        const ex = s.jobs[r.id], status = (r.status as JobStatus) || 'queued';
        const wasTerm = Boolean(ex && isTerm(ex.status));
        if (ex && wasTerm) {
          const canRevive =
            isResumableTerm(ex.status) &&
            (status === 'queued' ||
              status === 'completed' ||
              status === 'done' ||
              (!isTerm(status) &&
                (Boolean(ex.isResuming) ||
                  !r.started_at ||
                  (r.started_at !== ex.startedAt &&
                    isNewerTs(
                      r.started_at,
                      ex.finishedAt
                    )))) ||
              (isTerm(status) && isNewerTs(r.finished_at, ex.finishedAt)));
          if (!canRevive) {
            jobs[r.id] = ex;
            recent.push(r.id);
            continue;
          }
        }
        const prev = wasTerm ? undefined : ex;
        const doneStatus = status === 'completed' || status === 'done';
        jobs[r.id] = {
          id: r.id,
          kind: r.kind || ex?.kind || 'task',
          status,
          progress: wasTerm
            ? (doneStatus
              ? 1
              : clamp(r.progress))
            : (prev
              ? Math.max(
                prev.progress,
                clamp(r.progress)
              )
              : clamp(r.progress)),
          currentStep: prev?.currentStep ?? null,
          step: prev?.step ?? null,
          message: prev?.message ?? null,
          error: doneStatus || !isTerm(status) ? (r.error ?? null) : (r.error ?? ex?.error ?? null),
          eta_s: r.eta_s ?? prev?.eta_s ?? null,
          createdAt: r.created_at,
          startedAt: r.started_at ?? prev?.startedAt ?? null,
          finishedAt: isTerm(status) ? (r.finished_at ?? null) : null,
          params: r.params ?? ex?.params,
          unitsDone: prev?.unitsDone,
          unitsTotal: prev?.unitsTotal,
          rowsOut: prev?.rowsOut,
          isCancelling: isTerm(status) || wasTerm ? false : prev?.isCancelling,
          isResuming: isTerm(status) || wasTerm ? false : prev?.isResuming,
        };
        if (isTerm(status)) {
          recent.push(r.id);
          const activeIdx = activeJobIds.indexOf(r.id);
          if (activeIdx !== -1) activeJobIds.splice(activeIdx, 1);
          if (ex) {
            const kind = r.kind || ex.kind;
            newlyTerminated.push({ id: r.id, kind, status, error: doneStatus ? null : (r.error ?? ex.error ?? null) });
          }
        } else if (!activeJobIds.includes(r.id)) {
          activeJobIds.push(r.id);
        }
      }
      const recentJobIds = recent.slice(0, 50), keep = new Set([...activeJobIds, ...recentJobIds]);
      for (const id of Object.keys(jobs)) if (!keep.has(id)) delete jobs[id];
      return {
        jobs,
        activeJobId: activeJobIds[activeJobIds.length - 1] ??
          null,
        activeJobIds,
        recentJobIds,
        selectedJobId: s.selectedJobId &&
          jobs[s.selectedJobId]
          ? s.selectedJobId
          : null
      };
    });
    const prog = useJobProgressStore.getState();
    for (const tj of newlyTerminated) {
      if (prog.activeJobId === tj.id) {
        const ps = tj.status === 'done' ||
          tj.status === 'completed'
          ? 'done'
          : (tj.status as 'failed' |
            'cancelled' |
            'interrupted');
        prog.updateProgress({
          jobId: tj.id,
          progress: ps === 'done'
            ? 1
            : 0,
          status: ps,
          ...(ps !== 'done' &&
            tj.error
            ? { message: tj.error }
            : {})
        });
      }
    }
    return newlyTerminated;
  },
  handleJobEvent: (ev) => {
    set((s) => {
      const ts = ev.timestamp || new Date().toISOString();
      if (ev.event_type === 'governor.low_memory') return { isLowMemory: true };
      if (!ev.job_id) {
        if (ev.event_type !== 'engine.restarted') return s;
        const jobs = { ...s.jobs }, recent = [...s.recentJobIds];
        for (const id of s.activeJobIds)
          if (jobs[id]) {
            jobs[id] = {
              ...jobs[id],
              status: 'interrupted',
              error: 'Terminated during engine restart',
              finishedAt: ts
            };
            if (!recent.includes(id))
              recent.unshift(id);
          }
        const recentJobIds = recent.slice(0, 50), keep = new Set(recentJobIds);
        for (const [id, j] of Object.entries(jobs)) if (isTerm(j.status) && !keep.has(id)) delete jobs[id];
        return {
          jobs,
          activeJobId: null,
          activeJobIds: [],
          recentJobIds,
          selectedJobId: s.selectedJobId &&
            jobs[s.selectedJobId]
            ? s.selectedJobId
            : null
        };
      }
      const ex = s.jobs[ev.job_id];
      if (ex && isTerm(ex.status) && ev.event_type !== 'job.queued') return s;
      const updated = nextItem(ex, ev, ts);
      if (!updated) return s;
      const term = isTerm(updated.status),
        activeJobIds = term
          ? s.activeJobIds.filter((id) => id !== ev.job_id)
          : [
            ...s.activeJobIds.filter((id) => id !== ev.job_id),
            ev.job_id
          ];
      const rawRecent = term
        ? [
          ev.job_id,
          ...s.recentJobIds.filter((id) => id !== ev.job_id)
        ]
        : s.recentJobIds.filter((id) => id !== ev.job_id),
        recentJobIds = rawRecent.slice(
          0,
          50
        );
      const jobs = { ...s.jobs, [ev.job_id]: updated };
      for (const evicted of rawRecent.slice(50)) if (!activeJobIds.includes(evicted)) delete jobs[evicted];
      const fb = activeJobIds[activeJobIds.length - 1] ?? null;
      return {
        jobs,
        activeJobIds,
        recentJobIds,
        activeJobId: ev.event_type === 'job.started'
          ? ev.job_id
          : term &&
            (s.activeJobId === ev.job_id ||
              (s.activeJobId &&
                !activeJobIds.includes(s.activeJobId)))
            ? fb
            : (s.activeJobId ??
              fb),
        selectedJobId: s.selectedJobId &&
          jobs[s.selectedJobId]
          ? s.selectedJobId
          : null
      };
    });
  },
}));
export const selectRunningCount = (s: JobStoreState): number => s.activeJobIds.filter((id) => s.jobs[id]?.status === 'running').length;
export const selectQueuedCount = (s: JobStoreState): number => s.activeJobIds.filter((id) => s.jobs[id]?.status === 'queued').length;
export const selectFilteredJobs = (s: JobStoreState): JobItemState[] => {
  const u = Array.from(new Map([
    ...s.activeJobIds,
    ...s.recentJobIds
  ].map((id) => s.jobs[id]).filter((j): j is JobItemState => Boolean(j)).map((j) => [
    j.id,
    j
  ])).values());
  return s.activeFilter === 'running'
    ? u.filter((j) => j.status === 'running' ||
      j.status === 'queued')
    : s.activeFilter === 'completed'
      ? u.filter((j) => j.status === 'completed' ||
        j.status === 'done')
      : s.activeFilter === 'failed'
        ? u.filter((j) => j.status === 'failed' ||
          j.status === 'cancelled' ||
          j.status === 'interrupted')
        : u;
};

registerJobWatcher((jobId, onUpdate) => {
  let wasSeen = Boolean(useJobStore.getState().jobs[jobId]);
  let lastClearSeq = storeClearSeq;
  const snap = () => {
    if (storeClearSeq !== lastClearSeq) {
      lastClearSeq = storeClearSeq;
      onUpdate({ cleared: true });
      return;
    }
    const j = useJobStore.getState().jobs[jobId];
    if (j) {
      wasSeen = true;
      onUpdate({ status: j.status, error: j.error ?? j.message, data: j.data });
    } else if (wasSeen) {
      onUpdate({ cleared: true });
    }
  };
  snap();
  return useJobStore.subscribe(snap);
});
