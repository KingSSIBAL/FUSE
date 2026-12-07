import { create } from 'zustand';

export type JobProgressStatus = 'idle' | 'queued' | 'running' | 'done' | 'failed' | 'cancelled' | 'interrupted';
export interface JobProgressPayload {
  jobId: string;
  progress: number;
  eta_s?: number |
  null |
  undefined;
  message?: string |
  null |
  undefined;
  step?: string |
  null |
  undefined;
  unitsDone?: number |
  undefined;
  unitsTotal?: number |
  undefined;
  status?: JobProgressStatus |
  undefined;
}
export interface JobProgressState {
  activeJobId: string |
  null;
  progress: number;
  percentage: number;
  eta_s: number |
  null;
  message: string |
  null;
  step: string |
  null;
  unitsDone: number |
  null;
  unitsTotal: number |
  null;
  status: JobProgressStatus;
  lastUpdated: number;
  updateProgress: (payloadOrStatus: JobProgressPayload |
    JobProgressStatus, progress?: number, eta_s?: number |
      null, step?: string |
        null) => void;
  setStatus: (status: JobProgressStatus) => void;
  resetProgress: () => void;
}

const INITIAL = {
  activeJobId: null,
  progress: 0,
  percentage: 0,
  eta_s: null,
  message: null,
  step: null,
  unitsDone: null,
  unitsTotal: null,
  status: 'idle' as JobProgressStatus,
  lastUpdated: 0
};
let timer: ReturnType<typeof setTimeout> | null = null, lastTs = 0, pending: JobProgressPayload | null = null;
const clearPending = () => { if (timer) { clearTimeout(timer); timer = null; } pending = null; };
const isBad = (s?: JobProgressStatus) => s === 'cancelled' || s === 'interrupted' || s === 'failed';
const mono = (prev: number) => Math.max(Date.now(), prev + 1);

function mergePending(prev: JobProgressPayload | null, next: JobProgressPayload): JobProgressPayload {
  if (!prev || prev.jobId !== next.jobId) return next;
  const keepNextProg = next.status === 'queued' || next.status === 'done' || isBad(next.status);
  return {
    jobId: next.jobId,
    progress: keepNextProg
      ? next.progress
      : Math.max(
        Number.isFinite(prev.progress)
          ? prev.progress
          : 0,
        Number.isFinite(next.progress)
          ? next.progress
          : 0
      ),
    eta_s: next.eta_s !== undefined ? next.eta_s : prev.eta_s,
    message: next.message !== undefined ? next.message : prev.message,
    step: next.step !== undefined ? next.step : prev.step,
    unitsDone: next.unitsDone !== undefined ? next.unitsDone : prev.unitsDone,
    unitsTotal: next.unitsTotal !== undefined ? next.unitsTotal : prev.unitsTotal,
    status: next.status !== undefined ? next.status : prev.status,
  };
}

export const useJobProgressStore = create<JobProgressState>((set, get) => {
  const apply = (p: JobProgressPayload) => {
    const prog = Math.max(0, Math.min(1, Number.isFinite(p.progress) ? p.progress : 0));
    if (isBad(p.status)) {
      set((s) => {
        const sameJob = s.activeJobId === p.jobId;
        return {
          activeJobId: null,
          progress: 0,
          percentage: 0,
          eta_s: null,
          unitsDone: null,
          unitsTotal: null,
          message: p.message !== undefined
            ? p.message
            : (sameJob
              ? s.message
              : null),
          step: p.step !== undefined
            ? p.step
            : (sameJob
              ? s.step
              : null),
          status: p.status ??
            s.status,
          lastUpdated: mono(s.lastUpdated)
        };
      });
      return;
    }
    set((s) => {
      const sameJob = s.activeJobId === p.jobId, done = p.status === 'done';
      return {
        activeJobId: done ? null : p.jobId, progress: prog, percentage: Math.round(prog * 100),
        eta_s: done ? null : (p.eta_s !== undefined ? p.eta_s : (sameJob ? s.eta_s : null)),
        message: p.message !== undefined ? p.message : (sameJob ? s.message : null),
        step: p.step !== undefined ? p.step : (sameJob ? s.step : null),
        unitsDone: done ? null : (p.unitsDone !== undefined ? p.unitsDone : (sameJob ? s.unitsDone : null)),
        unitsTotal: done ? null : (p.unitsTotal !== undefined ? p.unitsTotal : (sameJob ? s.unitsTotal : null)),
        status: p.status !== undefined ? p.status : (sameJob ? s.status : 'running'),
        lastUpdated: mono(s.lastUpdated),
      };
    });
  };
  return {
    ...INITIAL,
    updateProgress: (payloadOrStatus, progress, eta_s, step) => {
      const curId = get().activeJobId,
        raw: JobProgressPayload = typeof payloadOrStatus === 'string'
          ? {
            jobId: curId ||
              'active',
            status: payloadOrStatus,
            progress: progress ??
              0,
            eta_s,
            step
          }
          : payloadOrStatus;
      if (raw.jobId !== curId) { clearPending(); lastTs = 0; }
      const p = mergePending(pending, raw);
      if (p.status === 'done' ||
        isBad(p.status) ||
        p.progress >= 1.0) {
        clearPending();
        lastTs = Date.now();
        apply(p);
        return;
      }
      const elapsed = Date.now() - lastTs;
      if (elapsed >= 250) { clearPending(); lastTs = Date.now(); apply(p); return; }
      pending = p;
      if (!timer)
        timer = setTimeout(
          () => {
            timer = null;
            if (pending) {
              const next = pending;
              pending = null;
              lastTs = Date.now();
              apply(next);
            }
          },
          250 - elapsed
        );
    },
    setStatus: (status) => {
      if (status !== 'running')
        clearPending();
      set((s) => (isBad(status)
        ? {
          status,
          activeJobId: null,
          progress: 0,
          percentage: 0,
          eta_s: null,
          unitsDone: null,
          unitsTotal: null,
          lastUpdated: mono(s.lastUpdated)
        }
        : {
          status,
          ...(status === 'done'
            ? {
              activeJobId: null,
              eta_s: null,
              unitsDone: null,
              unitsTotal: null
            }
            : {}),
          lastUpdated: mono(s.lastUpdated)
        }));
    },
    resetProgress: () => { clearPending(); lastTs = 0; set(INITIAL); },
  };
});
