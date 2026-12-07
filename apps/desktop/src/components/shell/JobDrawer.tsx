import React, { useCallback, useState } from 'react';
import { Drawer } from '@mantine/core';
import { Activity, AlertTriangle, ChevronDown, Inbox, Trash2, X, XCircle } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { cancelJobApiV1JobsJobIdCancelPost } from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { showToast } from '@/lib/toast';
import {
  selectFilteredJobs,
  selectQueuedCount,
  selectRunningCount,
  useJobStore,
  type JobDrawerFilter,
} from '@/state/useJobStore';
import { JobItemCard } from './JobItemCard';

const DRAWER_SHADOW = '0 4px 16px rgb(15 23 42 / 0.08)';

export const JobDrawer: React.FC = () => {
  const { client } = useEngine();
  const isDrawerOpen = useJobStore((s) => s.isDrawerOpen);
  const setDrawerOpen = useJobStore((s) => s.setDrawerOpen);
  const activeFilter = useJobStore((s) => s.activeFilter);
  const setFilter = useJobStore((s) => s.setFilter);
  const clearCompletedJobs = useJobStore((s) => s.clearCompletedJobs);
  const isLowMemory = useJobStore((s) => s.isLowMemory);
  const dismissLowMemoryAlert = useJobStore((s) => s.dismissLowMemoryAlert);
  const filteredJobs = useJobStore(useShallow((s) => (!isDrawerOpen ? [] : selectFilteredJobs(s))));
  const activeTotal = useJobStore(selectRunningCount) + useJobStore(selectQueuedCount);
  const failedOrCancelledCount = useJobStore((s) =>
    Object.values(s.jobs).filter(
      (j) => j.status === 'failed' || j.status === 'cancelled' || j.status === 'interrupted',
    ).length,
  );
  const [cancellingAll, setCancellingAll] = useState(false);

  const handleCancelAll = useCallback(async (): Promise<void> => {
    if (!client || cancellingAll) return;
    const state = useJobStore.getState();
    const activeIds = state.activeJobIds.filter((id) => {
      const job = state.jobs[id];
      return job && (job.status === 'running' || job.status === 'queued') && !job.isCancelling;
    });
    if (activeIds.length === 0) return;
    setCancellingAll(true);
    activeIds.forEach((id) => state.setJobCancelling(id, true));
    try {
      const results = await Promise.allSettled(
        activeIds.map((id) => cancelJobApiV1JobsJobIdCancelPost(id, { client })),
      );
      const rejected = results.filter((r) => r.status === 'rejected').length;
      if (rejected > 0) {
        showToast.warning(`Failed to cancel ${rejected} of ${activeIds.length} active jobs.`);
      } else {
        showToast.info(`Cancellation requested for ${activeIds.length} active job${activeIds.length === 1 ? '' : 's'}.`);
      }
    } finally {
      activeIds.forEach((id) => useJobStore.getState().setJobCancelling(id, false));
      setCancellingAll(false);
    }
  }, [client, cancellingAll]);

  const handleClearFailed = useCallback((): void => {
    useJobStore.setState((s) => {
      const jobs = Object.fromEntries(
        Object.entries(s.jobs).filter(
          ([, j]) => j.status !== 'failed' && j.status !== 'cancelled' && j.status !== 'interrupted',
        ),
      );
      return {
        jobs,
        activeJobIds: s.activeJobIds.filter((id) => id in jobs),
        recentJobIds: s.recentJobIds.filter((id) => id in jobs),
        activeJobId: s.activeJobId && s.activeJobId in jobs ? s.activeJobId : null,
        selectedJobId: s.selectedJobId && s.selectedJobId in jobs ? s.selectedJobId : null,
      };
    });
  }, []);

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
      <div role="region" aria-label="Background Tasks Drawer" className="flex flex-col h-full overflow-hidden bg-card text-foreground">
        <div className="h-12 px-4 flex items-center justify-between gap-2 border-b border-border bg-card/80 shrink-0 select-none">
          <span className="flex items-center space-x-2.5">
            <Activity className="w-4 h-4 text-primary" aria-hidden="true" />
            <span className="text-xs font-semibold text-foreground">Background Tasks</span>
            {activeTotal > 0 && (
              <span className="px-2 py-0.5 rounded-full text-xs font-bold bg-primary-tint text-primary border border-primary/30 tabular-nums">
                {activeTotal} active
              </span>
            )}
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
          {isLowMemory && (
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
            </div>
          )}
          <div className="px-3 py-2 flex flex-wrap items-center justify-between gap-2 border-b border-border text-xs shrink-0">
            <div className="flex items-center space-x-1">
              {(['all', 'running', 'completed', 'failed'] as JobDrawerFilter[]).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setFilter(f)}
                  aria-pressed={activeFilter === f}
                  className={`px-2 py-0.5 min-h-[28px] min-w-[28px] inline-flex items-center justify-center rounded capitalize transition-colors duration-150 ease-out ${
                    activeFilter === f
                      ? 'bg-muted text-foreground font-semibold'
                      : 'text-muted-foreground hover:text-foreground hover:bg-muted'
                  }`}
                >
                  {f}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                aria-label="Cancel all active jobs"
                disabled={activeTotal === 0 || !client || cancellingAll}
                onClick={() => void handleCancelAll()}
                className="text-destructive hover:underline disabled:opacity-40 disabled:no-underline min-h-[28px] inline-flex items-center space-x-1"
              >
                <XCircle className="w-3 h-3" aria-hidden="true" />
                <span>{cancellingAll ? 'Cancelling...' : 'Cancel All'}</span>
              </button>
              <button
                type="button"
                aria-label="Clear failed and cancelled jobs"
                disabled={failedOrCancelledCount === 0}
                onClick={handleClearFailed}
                className="text-muted-foreground hover:text-foreground disabled:opacity-40 min-h-[28px] inline-flex items-center space-x-1"
              >
                <Trash2 className="w-3 h-3" aria-hidden="true" />
                <span>Clear Failed</span>
              </button>
              <button
                type="button"
                onClick={clearCompletedJobs}
                className="text-muted-foreground hover:text-foreground min-h-[28px] inline-flex items-center space-x-1"
              >
                <Trash2 className="w-3 h-3" aria-hidden="true" />
                <span>Clear Done</span>
              </button>
            </div>
          </div>
          <div className="flex-1 overflow-y-auto p-3 space-y-2">
            {filteredJobs.length === 0 ? (
              <div className="py-12 flex flex-col items-center justify-center text-muted-foreground space-y-2">
                <Inbox className="w-8 h-8 opacity-40" />
                <span className="text-xs">No tasks in this view</span>
              </div>
            ) : (
              filteredJobs.map((job) => <JobItemCard key={job.id} job={job} />)
            )}
          </div>
        </div>
      </div>
    </Drawer>
  );
};
