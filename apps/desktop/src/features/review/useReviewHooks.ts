import { useCallback, useContext, useEffect, useRef, useState } from 'react';
import { QueryClientContext, useMutation } from '@tanstack/react-query';
import { unwrap, waitForJob } from '@/api/client';
import {
  issueToolTicketApiV1ReviewToolTicketGet,
  retrainRoundApiV1ReviewRoundsRoundIdRetrainPost
} from '@/api/generated/endpoints';
import type { IssueToolTicketApiV1ReviewToolTicketGetQueueSource, JobSubmitResponse } from '@/api/generated/model';
import { useEngine } from '@/context/EngineContext';
import { syncActiveModelMetadata } from '@/hooks/useJobEventSync';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { invalidateMatchingCaches, useUIStore } from '@/state/useUIStore';

export function useReviewTicket({
  recordId,
  modelVersion,
  roundId,
  queueSource,
  bridgeId,
  scoresVisible = false,
  currentProjectId,
  enabled = true,
  remountKey = '',
}: {
  recordId: string | null;
  modelVersion?: string | null | undefined;
  roundId?: string | null | undefined;
  queueSource?: string | undefined;
  bridgeId?: string | null | undefined;
  scoresVisible?: boolean | undefined;
  currentProjectId?: string | null | undefined;
  enabled?: boolean | undefined;
  remountKey?: string | undefined;
}) {
  const { client, status: engineStatus } = useEngine();
  const mountContextKey = `${currentProjectId ?? ''}|${remountKey}|${enabled ? '1' : '0'}`;
  const [st, setSt] = useState<{
    iframeUrl: string |
    null;
    nonce: string |
    null;
    error: string |
    null;
    issuedForMountKey: string
  }>({
    iframeUrl: null,
    nonce: null,
    error: null,
    issuedForMountKey: '',
  });
  const seqRef = useRef(0),
    mountedRef = useRef(true),
    prevProjectRef = useRef(currentProjectId),
    scoresVisRef = useRef(scoresVisible);
  scoresVisRef.current = scoresVisible;
  useEffect(() => { mountedRef.current = true; return () => { mountedRef.current = false; }; }, []);
  const refreshTicket = useCallback(async () => {
    const seq = ++seqRef.current, reqProject = currentProjectId ?? useUIStore.getState().currentProjectId;
    const projChanged = prevProjectRef.current !== currentProjectId;
    prevProjectRef.current = currentProjectId;
    if (!enabled || !recordId || engineStatus === 'connecting') {
      if (mountedRef.current) setSt({ iframeUrl: null, nonce: null, error: null, issuedForMountKey: mountContextKey });
      return;
    }
    if (!client || engineStatus !== 'online') {
      if (mountedRef.current)
        setSt({
          iframeUrl: null,
          nonce: null,
          error: 'Review engine is offline. Cannot acquire review ticket.',
          issuedForMountKey: mountContextKey
        });
      return;
    }
    setSt((s) => (projChanged ||
      s.issuedForMountKey !== mountContextKey
      ? {
        iframeUrl: null,
        nonce: null,
        error: null,
        issuedForMountKey: mountContextKey
      }
      : {
        ...s,
        error: null
      }));
    try {
      const res = unwrap(await issueToolTicketApiV1ReviewToolTicketGet({
        record_id: recordId,
        ...(modelVersion ? { model_version: modelVersion } : {}),
        ...(roundId ? { round_id: roundId } : {}),
        scores_visible: scoresVisRef.current,
        ...(queueSource ? { queue_source: queueSource as IssueToolTicketApiV1ReviewToolTicketGetQueueSource } : {}),
        ...(bridgeId ? { bridge_id: bridgeId } : {}),
      }, { client }));
      if (mountedRef.current && seq === seqRef.current && useUIStore.getState().currentProjectId === reqProject) {
        setSt({
          iframeUrl: client.buildUrl(res.url),
          nonce: res.nonce ??
            null,
          error: null,
          issuedForMountKey: mountContextKey
        });
      }
    } catch (err: unknown) {
      if (mountedRef.current && seq === seqRef.current && useUIStore.getState().currentProjectId === reqProject) {
        setSt({
          iframeUrl: null,
          nonce: null,
          error: err instanceof Error &&
            err.message
            ? err.message
            : 'Failed to acquire sandboxed review ticket.',
          issuedForMountKey: mountContextKey
        });
      }
    }
  }, [
    client,
    enabled,
    recordId,
    modelVersion,
    roundId,
    queueSource,
    bridgeId,
    currentProjectId,
    engineStatus,
    mountContextKey
  ]);
  useEffect(() => { void refreshTicket(); return () => { seqRef.current += 1; }; }, [refreshTicket]);
  const isStaleForMount = st.issuedForMountKey !== mountContextKey;
  return {
    iframeUrl: isStaleForMount ? null : st.iframeUrl,
    nonce: isStaleForMount ? null : st.nonce,
    error: isStaleForMount ? null : st.error,
    refreshTicket,
  };
}

export function useRetrainRound(onComplete?: () => void) {
  const { client } = useEngine(), qc = useContext(QueryClientContext);
  const clientRef = useRef(client);
  clientRef.current = client;
  const setDrawerOpen = useJobStore((s) => s.setDrawerOpen), selectJob = useJobStore((s) => s.selectJob);
  const [isPolling, setIsPolling] = useState(false);
  const inFlightEpochRef = useRef(-1),
    runSeqRef = useRef(0),
    cbRef = useRef(onComplete),
    resetRef = useRef<() => void>(() => { });
  cbRef.current = onComplete;
  const { seqRef: projEpochRef, mountedRef, captureGuard } = useProjectGuard(() => {
    runSeqRef.current += 1;
    inFlightEpochRef.current = -1;
    setIsPolling(false);
    resetRef.current();
  });
  useEffect(() => () => {
    inFlightEpochRef.current = -1;
    runSeqRef.current += 1;
  }, []);
  const m = useMutation({
    mutationFn: async (arg: string | { roundId: string; excludeSuspectedMislabels?: boolean }) => {
      const roundId = typeof arg === 'string' ? arg : arg.roundId;
      const excludeSuspected = typeof arg === 'string' ? false : Boolean(arg.excludeSuspectedMislabels);
      const activeClient = clientRef.current;
      if (!activeClient) throw new Error('FUSE Engine is not connected');
      const startEpoch = projEpochRef.current;
      if (inFlightEpochRef.current === startEpoch) return;
      inFlightEpochRef.current = startEpoch;
      const isProjectStale = captureGuard();
      const seq = ++runSeqRef.current;
      const isStaleOrCancelled = (): boolean => isProjectStale() || seq !== runSeqRef.current;
      try {
        let job_id: string;
        try {
          ({ job_id } = excludeSuspected
            ? unwrap(
                await activeClient.requestRaw<JobSubmitResponse>(
                  `/api/v1/review/rounds/${encodeURIComponent(roundId)}/retrain`,
                  { method: 'POST', params: { exclude_suspected_mislabels: true } },
                ),
              )
            : unwrap(await retrainRoundApiV1ReviewRoundsRoundIdRetrainPost(roundId, { client: activeClient })));
        }
        catch (err: unknown) { if (isStaleOrCancelled()) return; throw err; }
        if (isStaleOrCancelled()) return;
        setDrawerOpen(true);
        selectJob(job_id);
        if (!job_id) return;
        setIsPolling(true);
        useJobProgressStore.getState().updateProgress({ jobId: job_id, progress: 0, status: 'queued' });
        try {
          await waitForJob(clientRef.current ?? activeClient, job_id, isStaleOrCancelled);
          if (isStaleOrCancelled()) return;
          useJobProgressStore.getState().updateProgress({ jobId: job_id, progress: 1, status: 'done' });
          setDrawerOpen(false);
          invalidateMatchingCaches(qc);
          await syncActiveModelMetadata(clientRef.current ?? activeClient, isStaleOrCancelled);
          if (isStaleOrCancelled()) return;
          markDownstreamStale('review', 'Model retrained — re-run Predict & Cluster to update clusters.');
          showToast.success('Model retrained with clerical labels.');
          cbRef.current?.();
        } catch (err: unknown) {
          if (isStaleOrCancelled()) return;
          const st = (err as { status?: string } | null)?.status;
          const termStatus = st === 'cancelled' || st === 'interrupted' ? st : 'failed';
          useJobProgressStore.getState().updateProgress({ jobId: job_id, progress: 0, status: termStatus });
          if (termStatus === 'failed') {
            showToast.problem('Model retraining failed', err);
          }
        }
      } finally {
        if (seq === runSeqRef.current && inFlightEpochRef.current === startEpoch) {
          inFlightEpochRef.current = -1;
          if (mountedRef.current) setIsPolling(false);
        }
      }
    },
    onError: (e: unknown) => {
      setIsPolling(false);
      showToast.problem('Retraining failed to start', e);
    },
  });
  resetRef.current = m.reset;
  return { ...m, isPolling };
}
