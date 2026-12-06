import { create } from 'zustand';
import { registerJobWatcher } from '../api/client';
import type { JobEventEnvelope } from '../api/sse';
import { useJobProgressStore } from './useJobProgressStore';
import {
  clamp,
  type HydratedJobInput,
  type HydratedTerminatedJob,
  INITIAL_JOB_STATE,
  isNewerTs,
  isResumableTerm,
  isTerm,
  type JobDrawerFilter,
  type JobItemState,
  type JobStatus,
  type JobStoreActions,
  type JobStoreState,
  nextJobItem,
  restoreBarFocus,
  selectFilteredJobs,
  selectQueuedCount,
  selectRunningCount,
} from './jobStoreUtils';

export type {
  HydratedTerminatedJob,
  JobDrawerFilter,
  JobEventEnvelope,
  JobItemState,
  JobStatus,
  JobStoreActions,
  JobStoreState,
};
export { selectFilteredJobs, selectQueuedCount, selectRunningCount };

let storeClearSeq = 0;

export const useJobStore = create<JobStoreState & JobStoreActions>()((set, get) => ({
  ...INITIAL_JOB_STATE,
  setDrawerOpen: (isDrawerOpen) => {
    if (!isDrawerOpen && get().isDrawerOpen) restoreBarFocus();
    set({ isDrawerOpen });
  },
  toggleDrawer: () => {
    if (get().isDrawerOpen) restoreBarFocus();
    set((s) => ({ isDrawerOpen: !s.isDrawerOpen }));
  },
  setFilter: (activeFilter) => set({ activeFilter }),
  selectJob: (selectedJobId) => set({ selectedJobId }),
  dismissLowMemoryAlert: () => set({ isLowMemory: false }),
  resetJobStore: () => {
    storeClearSeq += 1;
    set(INITIAL_JOB_STATE);
  },
  clearJobs: () => {
    storeClearSeq += 1;
    set({ jobs: {}, activeJobId: null, activeJobIds: [], recentJobIds: [], selectedJobId: null });
  },
  setJobCancelling: (id: string, v: boolean) =>
    set((s) => (s.jobs[id] ? { jobs: { ...s.jobs, [id]: { ...s.jobs[id], isCancelling: v } } } : s)),
  setJobResuming: (id: string, v: boolean) =>
    set((s) => (s.jobs[id] ? { jobs: { ...s.jobs, [id]: { ...s.jobs[id], isResuming: v } } } : s)),
  clearCompletedJobs: () =>
    set((s) => {
      const jobs = Object.fromEntries(
        Object.entries(s.jobs).filter(([, j]) => j.status !== 'completed' && j.status !== 'done' && j.status !== 'cancelled'),
      );
      return {
        jobs,
        activeJobIds: s.activeJobIds.filter((id) => id in jobs),
        recentJobIds: s.recentJobIds.filter((id) => id in jobs),
        activeJobId: s.activeJobId && s.activeJobId in jobs ? s.activeJobId : null,
        selectedJobId: s.selectedJobId && s.selectedJobId in jobs ? s.selectedJobId : null,
      };
    }),
  hydrateJobs: (rawJobs: HydratedJobInput[]) => {
    const newlyTerminated: HydratedTerminatedJob[] = [];
    set((s) => {
      const jobs: Record<string, JobItemState> = {};
      const activeJobIds: string[] = [];
      const recent: string[] = [];
      const rawIds = new Set(rawJobs.map((r) => r.id));
      for (const [id, ex] of Object.entries(s.jobs)) {
        if (!isTerm(ex.status) && rawIds.has(id)) {
          jobs[id] = ex;
          activeJobIds.push(id);
        }
      }
      for (const r of rawJobs) {
        const ex = s.jobs[r.id];
        const status = (r.status as JobStatus) || 'queued';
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
                  (r.started_at !== ex.startedAt && isNewerTs(r.started_at, ex.finishedAt)))) ||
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
            ? doneStatus
              ? 1
              : clamp(r.progress)
            : prev
              ? Math.max(prev.progress, clamp(r.progress))
              : clamp(r.progress),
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
      const recentJobIds = recent.slice(0, 50);
      const keep = new Set([...activeJobIds, ...recentJobIds]);
      for (const id of Object.keys(jobs)) if (!keep.has(id)) delete jobs[id];
      return {
        jobs,
        activeJobId: activeJobIds[activeJobIds.length - 1] ?? null,
        activeJobIds,
        recentJobIds,
        selectedJobId: s.selectedJobId && jobs[s.selectedJobId] ? s.selectedJobId : null,
      };
    });
    const prog = useJobProgressStore.getState();
    for (const tj of newlyTerminated) {
      if (prog.activeJobId === tj.id) {
        const ps =
          tj.status === 'done' || tj.status === 'completed'
            ? 'done'
            : (tj.status as 'failed' | 'cancelled' | 'interrupted');
        prog.updateProgress({
          jobId: tj.id,
          progress: ps === 'done' ? 1 : 0,
          status: ps,
          ...(ps !== 'done' && tj.error ? { message: tj.error } : {}),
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
        const jobs = { ...s.jobs };
        const recent = [...s.recentJobIds];
        for (const id of s.activeJobIds) {
          if (jobs[id]) {
            jobs[id] = { ...jobs[id], status: 'interrupted', error: 'Terminated during engine restart', finishedAt: ts };
            if (!recent.includes(id)) recent.unshift(id);
          }
        }
        const recentJobIds = recent.slice(0, 50);
        const keep = new Set(recentJobIds);
        for (const [id, j] of Object.entries(jobs)) if (isTerm(j.status) && !keep.has(id)) delete jobs[id];
        return {
          jobs,
          activeJobId: null,
          activeJobIds: [],
          recentJobIds,
          selectedJobId: s.selectedJobId && jobs[s.selectedJobId] ? s.selectedJobId : null,
        };
      }
      const ex = s.jobs[ev.job_id];
      if (ex && isTerm(ex.status) && ev.event_type !== 'job.queued') return s;
      const updated = nextJobItem(ex, ev, ts);
      if (!updated) return s;
      const term = isTerm(updated.status);
      const activeJobIds = term
        ? s.activeJobIds.filter((id) => id !== ev.job_id)
        : [...s.activeJobIds.filter((id) => id !== ev.job_id), ev.job_id];
      const rawRecent = term
        ? [ev.job_id, ...s.recentJobIds.filter((id) => id !== ev.job_id)]
        : s.recentJobIds.filter((id) => id !== ev.job_id);
      const recentJobIds = rawRecent.slice(0, 50);
      const jobs = { ...s.jobs, [ev.job_id]: updated };
      for (const evicted of rawRecent.slice(50)) if (!activeJobIds.includes(evicted)) delete jobs[evicted];
      const fb = activeJobIds[activeJobIds.length - 1] ?? null;
      return {
        jobs,
        activeJobIds,
        recentJobIds,
        activeJobId:
          ev.event_type === 'job.started'
            ? ev.job_id
            : term && (s.activeJobId === ev.job_id || (s.activeJobId && !activeJobIds.includes(s.activeJobId)))
              ? fb
              : (s.activeJobId ?? fb),
        selectedJobId: s.selectedJobId && jobs[s.selectedJobId] ? s.selectedJobId : null,
      };
    });
  },
}));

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
