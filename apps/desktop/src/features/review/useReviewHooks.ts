import { useCallback, useContext, useEffect, useRef, useState } from 'react';
import { QueryClientContext, useMutation } from '@tanstack/react-query';
import { waitForJob } from '@/api/client';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { syncActiveModelMetadata } from '@/hooks/useJobEventSync';
import { markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';

export function useProjectGuard(onProjectChange: () => void) {
  const currentProjectId = useUIStore((s) => s.currentProjectId);
  const mountedRef = useRef(true);
  const seqRef = useRef(0);
  const cbRef = useRef(onProjectChange);
  cbRef.current = onProjectChange;
  useEffect(() => {
    mountedRef.current = true;
    const unsub = useUIStore.subscribe((s, p) => {
      if (s.currentProjectId !== p.currentProjectId) {
        seqRef.current += 1;
        cbRef.current();
      }
    });
    return () => {
      mountedRef.current = false;
      seqRef.current += 1;
      unsub();
    };
  }, []);
  useEffect(() => { cbRef.current(); }, [currentProjectId]);
  return { currentProjectId, mountedRef, seqRef };
}

export function useReviewTicket({
  recordId,
  modelVersion,
  roundId,
  queueSource,
  bridgeId,
  scoresVisible = false,
  currentProjectId,
  enabled = true,
}: {
  recordId: string | null;
  modelVersion?: string | null | undefined;
  roundId?: string | null | undefined;
  queueSource?: string | undefined;
  bridgeId?: string | null | undefined;
  scoresVisible?: boolean | undefined;
  currentProjectId?: string | null | undefined;
  enabled?: boolean | undefined;
}) {
  const { client, status: engineStatus } = useEngine();
  const [st, setSt] = useState<{ iframeUrl: string | null; nonce: string | null; error: string | null }>({
    iframeUrl: null,
    nonce: null,
    error: null,
  });
  const seqRef = useRef(0), mountedRef = useRef(true), prevProjectRef = useRef(currentProjectId), scoresVisRef = useRef(scoresVisible);
  scoresVisRef.current = scoresVisible;
  useEffect(() => { mountedRef.current = true; return () => { mountedRef.current = false; }; }, []);
  const refreshTicket = useCallback(async () => {
    const seq = ++seqRef.current, reqProject = currentProjectId ?? useUIStore.getState().currentProjectId;
    const projChanged = prevProjectRef.current !== currentProjectId;
    prevProjectRef.current = currentProjectId;
    if (!enabled || !recordId || engineStatus === 'connecting') {
      if (mountedRef.current) setSt({ iframeUrl: null, nonce: null, error: null });
      return;
    }
    if (!client || engineStatus !== 'online') {
      if (mountedRef.current) setSt({ iframeUrl: null, nonce: null, error: 'Review engine is offline. Cannot acquire review ticket.' });
      return;
    }
    setSt((s) => (projChanged ? { iframeUrl: null, nonce: null, error: null } : { ...s, error: null }));
    try {
      const res = await client.get<{ ticket_id: string; nonce?: string; url: string }>('/api/v1/review/tool-ticket', {
        record_id: recordId,
        model_version: modelVersion || undefined,
        round_id: roundId || undefined,
        scores_visible: scoresVisRef.current,
        ...(queueSource ? { queue_source: queueSource } : {}),
        ...(bridgeId ? { bridge_id: bridgeId } : {}),
      });
      if (mountedRef.current && seq === seqRef.current && useUIStore.getState().currentProjectId === reqProject) {
        setSt({ iframeUrl: client.buildUrl(res.url), nonce: res.nonce ?? null, error: null });
      }
    } catch (err: unknown) {
      if (mountedRef.current && seq === seqRef.current && useUIStore.getState().currentProjectId === reqProject) {
        setSt({ iframeUrl: null, nonce: null, error: err instanceof Error && err.message ? err.message : 'Failed to acquire sandboxed review ticket.' });
      }
    }
  }, [client, enabled, recordId, modelVersion, roundId, queueSource, bridgeId, currentProjectId, engineStatus]);
  useEffect(() => { void refreshTicket(); return () => { seqRef.current += 1; }; }, [refreshTicket]);
  return { ...st, refreshTicket };
}

export function useRetrainRound(onComplete?: () => void) {
  const { client } = useEngine(), qc = useContext(QueryClientContext);
  const setDrawerOpen = useJobStore((s) => s.setDrawerOpen), selectJob = useJobStore((s) => s.selectJob);
  const [isPolling, setIsPolling] = useState(false);
  const cancelledRef = useRef(false), seqRef = useRef(0), cbRef = useRef(onComplete), resetRef = useRef<() => void>(() => {});
  cbRef.current = onComplete;
  useEffect(() => {
    cancelledRef.current = false;
    const unsub = useUIStore.subscribe((s, p) => {
      if (s.selectedProject !== p.selectedProject || s.currentProjectId !== p.currentProjectId) {
        seqRef.current += 1;
        setIsPolling(false);
        resetRef.current();
      }
    });
    return () => { cancelledRef.current = true; seqRef.current += 1; unsub(); };
  }, []);
  const m = useMutation({
    mutationFn: async (roundId: string) => {
      if (!client) throw new Error('FUSE Engine is not connected');
      const seq = ++seqRef.current, reqProject = useUIStore.getState().selectedProject;
      const isStaleOrCancelled = (): boolean => cancelledRef.current || seq !== seqRef.current || useUIStore.getState().selectedProject !== reqProject;
      let job_id: string;
      try { ({ job_id } = await client.post<{ job_id: string }>(`/api/v1/review/rounds/${encodeURIComponent(roundId)}/retrain`)); }
      catch (err: unknown) { if (isStaleOrCancelled()) return; throw err; }
      if (isStaleOrCancelled()) return;
      setDrawerOpen(true); selectJob(job_id);
      if (!job_id) return;
      setIsPolling(true);
      useJobProgressStore.getState().updateProgress({ jobId: job_id, progress: 0, status: 'queued' });
      try {
        await waitForJob(client, job_id, isStaleOrCancelled);
        if (isStaleOrCancelled()) return;
        useJobProgressStore.getState().updateProgress({ jobId: job_id, progress: 1, status: 'done' });
        setDrawerOpen(false);
        for (const queryKey of [queryKeys.training.all, queryKeys.dashboard.all, queryKeys.charts.all, queryKeys.predict.all, queryKeys.outputs.all]) {
          void qc?.invalidateQueries({ queryKey });
        }
        await syncActiveModelMetadata(client, isStaleOrCancelled);
        if (isStaleOrCancelled()) return;
        markDownstreamStale('review', 'Model retrained — re-run Predict & Cluster to update clusters.');
        showToast.success('Model retrained with clerical labels.');
        cbRef.current?.();
      } catch (err: unknown) {
        if (isStaleOrCancelled()) return;
        const st = (err as { status?: string } | null)?.status;
        useJobProgressStore.getState().updateProgress({ jobId: job_id, progress: 0, status: st === 'cancelled' || st === 'interrupted' ? st : 'failed' });
      } finally {
        if (!cancelledRef.current && seq === seqRef.current) setIsPolling(false);
      }
    },
    onError: (e: unknown) => {
      setIsPolling(false);
      showToast.error('Retraining failed to start', e instanceof Error ? e.message : String(e));
    },
  });
  resetRef.current = m.reset;
  return { ...m, isPolling };
}
