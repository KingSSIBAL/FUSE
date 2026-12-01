import type React from 'react';
import { useCallback, useEffect, useRef, useState } from 'react';
import type { QueryClient } from '@tanstack/react-query';
import { waitForJob, type ApiClient, type LabelSetSummarySchema } from '@/api/client';
import { queryKeys } from '@/api/queryKeys';
import type { EngineStatus } from '@/context/EngineContext';
import type { ValidatedLabelEntry } from '@/features/review/labelValidator';
import { markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { generatePairKey, isSamePair, useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import {
  countCompletedPairs,
  getExistingLabel,
  priorLabeledByRound,
  resumedIdxByRound,
  resumeKey,
  type ActiveRoundData,
} from './reviewHelpers';

export interface ReviewLabelActionsParams {
  client: ApiClient | null;
  qc: QueryClient | undefined;
  engineStatus: EngineStatus;
  currentProjectId: string | null;
  iframeRef: React.RefObject<HTMLIFrameElement | null>;
  nonce: string | null;
  activePairKey: string | null;
  activeModelVer: string | undefined;
  activeRoundData: ActiveRoundData | null;
  totalPairs: number;
  isBlindLocked: boolean;
  hideScores: boolean;
  triggerRefresh: () => void;
  setRoundsError: (msg: string | null) => void;
  resumedIdxRef: React.MutableRefObject<number>;
  priorLabeledRef: React.MutableRefObject<number | null>;
  decidedIdxRef: React.MutableRefObject<ReadonlySet<number> | null>;
  syncRoundRef: React.MutableRefObject<((roundId: string | null, currentIndex: number, labeledCount: number) => void) | null>;
}

export function useReviewLabelActions(p: ReviewLabelActionsParams) {
  const {
    client, qc, engineStatus, currentProjectId, iframeRef, nonce, activePairKey,
    activeModelVer, activeRoundData, totalPairs, isBlindLocked, hideScores, triggerRefresh,
    setRoundsError, resumedIdxRef, priorLabeledRef, decidedIdxRef, syncRoundRef,
  } = p;

  const mountedRef = useRef(true), autoLabelingRef = useRef(false), applyingRef = useRef(false);
  const applySeqRef = useRef(0), autoLabelSeqRef = useRef(0);
  const [isAutoLabeling, setIsAutoLabeling] = useState(false), [isApplying, setIsApplying] = useState(false);

  useEffect(() => {
    mountedRef.current = true;
    const unsub = useUIStore.subscribe((s, prev) => {
      if (s.currentProjectId !== prev.currentProjectId) {
        applySeqRef.current += 1; autoLabelSeqRef.current += 1;
        applyingRef.current = false; setIsApplying(false); autoLabelingRef.current = false; setIsAutoLabeling(false);
      }
    });
    return () => { mountedRef.current = false; applySeqRef.current += 1; autoLabelSeqRef.current += 1; unsub(); };
  }, []);

  useEffect(() => {
    autoLabelingRef.current = false; setIsAutoLabeling(false); applyingRef.current = false; setIsApplying(false);
  }, [currentProjectId]);

  const syncCursor = useCallback((payload?: { current_index: number; status?: string }) => {
    const st = useReviewStore.getState();
    if (client && st.activeRoundId) {
      void client.put(`/api/v1/review/rounds/${encodeURIComponent(st.activeRoundId)}/cursor`, payload ?? { current_index: st.activePairIndex }).catch(() => {});
    }
  }, [client]);

  const tryCompleteRound = useCallback((roundId: string | null) => {
    const latest = useReviewStore.getState();
    const total = latest.candidatePairs.length;
    if (roundId && latest.activeRoundId === roundId && total > 0 && latest.labelledCount >= total && Object.keys(latest.pendingSubmissions).length === 0) {
      const rk = resumeKey(useUIStore.getState().currentProjectId, roundId);
      resumedIdxByRound.delete(rk); priorLabeledByRound.delete(rk);
      syncCursor({ current_index: total, status: 'completed' });
      void qc?.invalidateQueries({ queryKey: queryKeys.dashboard.all });
      void qc?.invalidateQueries({ queryKey: queryKeys.charts.all });
    }
  }, [qc, syncCursor]);

  const handleNoteChange = useCallback((val: string) => {
    if (!activePairKey) return;
    useReviewStore.setState((cur) => {
      const nextNotes = { ...cur.notesByPairKey };
      if (val.length === 0 && !cur.labelsByPairKey[activePairKey]?.note) delete nextNotes[activePairKey];
      else nextNotes[activePairKey] = val.slice(0, 1000);
      return { notesByPairKey: nextNotes };
    });
  }, [activePairKey]);

  const advanceNext = () => {
    if (!useReviewStore.getState().nextPair()) tryCompleteRound(useReviewStore.getState().activeRoundId);
    else syncCursor();
  };
  const advancePrev = () => { if (useReviewStore.getState().prevPair()) syncCursor(); };

  const persistEntry = useCallback(async (e: ValidatedLabelEntry, ts?: number) => {
    const reqProject = useUIStore.getState().currentProjectId;
    const state = useReviewStore.getState(), holdoutNow = state.queueSource === 'holdout', bridgeNow = state.queueSource === 'bridge', blindNow = holdoutNow || isBlindLocked;
    let labelSetId = state.activeLabelSetId;
    const pk = state.getPairKey(e.uid_l, e.uid_r, e.src_l || 'default', e.src_r || 'default');
    if (!labelSetId && bridgeNow && client && engineStatus === 'online') {
      try {
        const sets = await client.get<LabelSetSummarySchema[]>('/api/v1/review/label-sets');
        labelSetId = Array.isArray(sets) ? (sets.find((s) => s.kind === 'human') ?? sets.find((s) => !s.kind || (s.kind !== 'holdout' && s.kind !== 'imported')))?.id ?? null : null;
        if (!labelSetId) labelSetId = (await client.post<{ id: string }>('/api/v1/review/label-sets', { name: 'Default Review Set', kind: 'human' })).id;
        if (labelSetId && useUIStore.getState().currentProjectId === reqProject) useReviewStore.setState({ activeLabelSetId: labelSetId });
      } catch { /* handled below */ }
    }
    if (!client || engineStatus !== 'online' || !labelSetId) { state.markSubmissionFailed(pk, 'Offline or missing label_set_id', ts); return; }
    try {
      const res = await client.post<{ label_id: string }>('/api/v1/review/labels', {
        label_set_id: labelSetId, round_id: state.activeRoundId, uid_l: e.uid_l, src_l: e.src_l || 'default', uid_r: e.uid_r, src_r: e.src_r || 'default',
        clerical_match_score: e.clerical_match_score, reviewer: e.reviewer, queue_source: holdoutNow ? 'holdout' : bridgeNow ? 'bridge' : e.queue_source, scores_visible: blindNow ? false : (e.scores_visible ?? !state.hideScores), model_version: activeModelVer, note: e.note,
      });
      if (useUIStore.getState().currentProjectId === reqProject) {
        useReviewStore.getState().markSubmissionPersisted(pk, res.label_id, ts);
        const cur = useReviewStore.getState();
        syncRoundRef.current?.(state.activeRoundId, cur.activePairIndex, cur.labelledCount);
        void qc?.invalidateQueries({ queryKey: queryKeys.dashboard.all });
        void qc?.invalidateQueries({ queryKey: queryKeys.review.rounds() });
      }
    } catch (err) {
      if (useUIStore.getState().currentProjectId === reqProject) {
        useReviewStore.getState().markSubmissionFailed(pk, err instanceof Error ? err.message : String(err), ts);
      }
    }
  }, [client, engineStatus, qc, activeModelVer, isBlindLocked, syncRoundRef]);

  const handleIframeLabels = useCallback((rows: ValidatedLabelEntry[]) => {
    const reqProject = useUIStore.getState().currentProjectId;
    const stStart = useReviewStore.getState(), roundIdAtStart = stStart.activeRoundId, curActivePair = stStart.getActivePair();
    const persistPromises: Array<Promise<void>> = [];
    let labeledActivePair = false;
    for (const row of rows) {
      const dec = row.clerical_match_score === 1.0 ? 'match' : row.clerical_match_score === 0.0 ? 'non_match' : 'unsure';
      const sL = row.src_l || 'default', sR = row.src_r || 'default', cur = useReviewStore.getState();
      const ex = getExistingLabel(cur, row.uid_l, row.uid_r, sL, sR);
      if (ex && ex.decision === dec && (ex.note ?? null) === (row.note ?? null)) continue;
      if (curActivePair && isSamePair(row, curActivePair)) labeledActivePair = true;
      const target = ex ? { uid_l: ex.uid_l, src_l: ex.src_l, uid_r: ex.uid_r, src_r: ex.src_r } : (cur.candidatePairs.find((pair) => isSamePair(pair, row)) ?? { uid_l: row.uid_l, src_l: sL, uid_r: row.uid_r, src_r: sR });
      const st = cur.recordDecision(target, dec, row.note ?? undefined);
      persistPromises.push(persistEntry({ ...row, uid_l: target.uid_l, src_l: target.src_l || 'default', uid_r: target.uid_r, src_r: target.src_r || 'default' }, st.timestamp));
    }
    if (persistPromises.length === 0) return;
    const syncedCount = countCompletedPairs(useReviewStore.getState().candidatePairs, resumedIdxRef.current, priorLabeledRef.current ?? activeRoundData?.labeled_count ?? null, decidedIdxRef.current);
    useReviewStore.setState({ labelledCount: syncedCount });
    if (labeledActivePair) {
      const stAfter = useReviewStore.getState(), count = stAfter.candidatePairs.length;
      if (count > 0 && syncedCount >= count) stAfter.nextPair();
      else { stAfter.nextPair(); syncCursor(); }
    }
    void Promise.all(persistPromises).then(() => {
      if (mountedRef.current && useUIStore.getState().currentProjectId === reqProject) tryCompleteRound(roundIdAtStart);
    });
  }, [persistEntry, syncCursor, tryCompleteRound, activeRoundData?.labeled_count, resumedIdxRef, priorLabeledRef, decidedIdxRef]);

  const handleDecision = (dec: 'match' | 'non_match' | 'unsure') => {
    const reqProject = useUIStore.getState().currentProjectId;
    const storeNow = useReviewStore.getState(), pair = storeNow.getActivePair();
    if (!pair || pair.isClusterSynthetic) return;
    const roundIdAtStart = storeNow.activeRoundId, pairKey = generatePairKey(pair.uid_l, pair.uid_r, pair.src_l, pair.src_r);
    const rawDraftNote = storeNow.notesByPairKey[pairKey], trimmedNote = rawDraftNote !== undefined ? rawDraftNote.trim() : undefined;
    const st = storeNow.recordDecision(pair, dec, trimmedNote && trimmedNote.length > 0 ? trimmedNote : undefined);
    const normalizedSt = rawDraftNote !== undefined && (!trimmedNote || trimmedNote.length === 0) ? { ...st, note: null } : st;
    const syncedCount = countCompletedPairs(useReviewStore.getState().candidatePairs, resumedIdxRef.current, priorLabeledRef.current ?? activeRoundData?.labeled_count ?? null, decidedIdxRef.current);
    useReviewStore.setState({ labelledCount: syncedCount });
    if (iframeRef.current?.contentWindow && nonce) {
      try {
        iframeRef.current.contentWindow.postMessage({ type: 'FUSE.decision', nonce, uid_l: pair.uid_l, uid_r: pair.uid_r, src_l: pair.src_l || 'default', src_r: pair.src_r || 'default', decision: dec, clerical_match_score: normalizedSt.clerical_match_score, scores_visible: isBlindLocked ? false : (normalizedSt.scores_visible ?? !hideScores) }, '*');
      } catch { /* ignore */ }
    }
    const persistPromise = persistEntry(normalizedSt, normalizedSt.timestamp);
    if (syncedCount >= totalPairs) useReviewStore.getState().nextPair();
    else advanceNext();
    void persistPromise.then(() => {
      if (mountedRef.current && useUIStore.getState().currentProjectId === reqProject) tryCompleteRound(roundIdAtStart);
    });
  };

  const handleApplyModel = async (openClusters = false) => {
    if (!mountedRef.current || applyingRef.current) return;
    const seq = ++applySeqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current || seq !== applySeqRef.current || useUIStore.getState().currentProjectId !== reqProject;
    const ver = String(activeRoundData?.model_out_version ?? activeRoundData?.model_in_version ?? useUIStore.getState().projectMetadata?.activeModelVersion ?? '1').replace(/^v/i, '') || '1';
    let predJobId: string | null = null, clustJobId: string | null = null;
    const cancelJobs = () => { for (const id of [clustJobId, predJobId]) if (id && client) void client.post(`/api/v1/jobs/${id}/cancel`).catch(() => {}); };
    applyingRef.current = true; setIsApplying(true);
    try {
      const res = client ? await client.post<{ threshold_weight?: number | null }>(`/api/v1/training/models/v${ver}/apply`) : null;
      if (isStale()) return;
      const rawTw = res?.threshold_weight ?? useUIStore.getState().projectMetadata?.decisionThreshold;
      const cleanTw = typeof rawTw === 'number' && Number.isFinite(rawTw) ? (Math.max(-60, Math.min(60, Number(rawTw.toFixed(1)))) || 0) : undefined;
      useUIStore.getState().updateProjectMetadata({ activeModelVersion: Number(ver) || 1, isModelApplied: true, ...(cleanTw !== undefined ? { decisionThreshold: cleanTw } : {}) });
      markDownstreamStale('review', `Model v${ver} applied from clerical review`);
      if (client) {
        const th = cleanTw ?? 2.4, method = useUIStore.getState().projectMetadata?.linkMode === 'link_only' ? 'single_best_links' : 'connected_components';
        const pred = await client.post<{ job_id: string }>('/api/v1/predict', { model_version: `v${ver}`, mode: 'full', threshold_match_weight: th });
        predJobId = pred.job_id;
        if (isStale()) { cancelJobs(); return; }
        useJobStore.getState().selectJob(pred.job_id);
        useJobProgressStore.getState().updateProgress({ jobId: pred.job_id, progress: 0, status: 'queued' });
        await waitForJob(client, pred.job_id, isStale);
        if (isStale()) { cancelJobs(); return; }
        const clust = await client.post<{ job_id: string }>('/api/v1/predict/cluster', { model_version: `v${ver}`, threshold_match_weight: th, auto_threshold: false, method, ties_method: 'lowest_id', hairball_node_cutoff: 500 });
        clustJobId = clust.job_id;
        if (isStale()) { cancelJobs(); return; }
        useJobStore.getState().selectJob(clust.job_id);
        useJobProgressStore.getState().updateProgress({ jobId: clust.job_id, progress: 0, status: 'queued' });
        await waitForJob(client, clust.job_id, isStale);
        if (isStale()) { cancelJobs(); return; }
        useJobProgressStore.getState().updateProgress({ jobId: clust.job_id, progress: 1, status: 'done' });
        useUIStore.getState().updateProjectMetadata({ hasPredictions: true, hasClusters: true, ...(cleanTw !== undefined ? { decisionThreshold: cleanTw } : {}) });
        useUIStore.getState().setStageStatus('matching', 'done');
        if (useUIStore.getState().isStageUnlocked('outputs')) useUIStore.getState().setStageStatus('outputs', 'ready');
        showToast.success(`Model v${ver} scored and clustered.`);
        if (openClusters) useUIStore.getState().setActiveStage('outputs', 'clusters');
      }
      for (const queryKey of [queryKeys.training.all, queryKeys.dashboard.all, queryKeys.charts.all, queryKeys.predict.all, queryKeys.outputs.all]) void qc?.invalidateQueries({ queryKey });
    } catch (e: unknown) {
      cancelJobs();
      const activeId = clustJobId ?? predJobId;
      if (activeId) useJobProgressStore.getState().updateProgress({ jobId: activeId, progress: 0, status: 'failed' });
      if (!isStale()) setRoundsError(e instanceof Error ? e.message : String(e));
    } finally {
      if (seq === applySeqRef.current && useUIStore.getState().currentProjectId === reqProject) { applyingRef.current = false; if (mountedRef.current) setIsApplying(false); }
    }
  };

  const handleAutoLabel = () => {
    const roundId = useReviewStore.getState().activeRoundId;
    if (!client || !roundId || !mountedRef.current || autoLabelingRef.current) return;
    const seq = ++autoLabelSeqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current || seq !== autoLabelSeqRef.current || useUIStore.getState().currentProjectId !== reqProject || useReviewStore.getState().activeRoundId !== roundId;
    autoLabelingRef.current = true; setIsAutoLabeling(true);
    void client.post<{ labeled_count?: number | null }>(`/api/v1/review/rounds/${encodeURIComponent(roundId)}/auto-label`).then((res) => {
      if (isStale()) return;
      const total = useReviewStore.getState().candidatePairs.length;
      const count = typeof res?.labeled_count === 'number' && res.labeled_count >= 0 ? res.labeled_count : total;
      useReviewStore.setState({ labelledCount: count, activePairIndex: Math.max(0, total - 1), pendingSubmissions: {}, submissionErrors: [] });
      void qc?.invalidateQueries({ queryKey: queryKeys.dashboard.all });
      void qc?.invalidateQueries({ queryKey: queryKeys.charts.all });
      triggerRefresh();
    }).catch((e: unknown) => { if (!isStale()) setRoundsError(e instanceof Error ? e.message : String(e)); }).finally(() => {
      if (seq === autoLabelSeqRef.current && useUIStore.getState().currentProjectId === reqProject) {
        autoLabelingRef.current = false;
        if (mountedRef.current) setIsAutoLabeling(false);
      }
    });
  };

  return {
    handleNoteChange,
    advanceNext,
    advancePrev,
    persistEntry,
    handleIframeLabels,
    handleDecision,
    handleApplyModel,
    handleAutoLabel,
    tryCompleteRound,
    isAutoLabeling,
    isApplying,
  };
}
