import { useCallback, type MutableRefObject } from 'react';
import type { QueryClient } from '@tanstack/react-query';
import { unwrap, type ApiClient } from '@/api/client';
import {
  activateModelApiV1TrainingModelsVersionApplyPost,
  autoLabelRoundApiV1ReviewRoundsRoundIdAutoLabelPost,
  createLabelSetApiV1ReviewLabelSetsPost,
  createReviewRoundApiV1ReviewRoundsPost,
  listLabelSetsApiV1ReviewLabelSetsGet,
  submitLabelApiV1ReviewLabelsPost,
  updateRoundCursorApiV1ReviewRoundsRoundIdCursorPut,
} from '@/api/generated/endpoints';
import type {
  ReviewCursorUpdateRequestStatus,
  ReviewLabelSubmitRequestQueueSource,
  ReviewRoundDetailResponse,
} from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import type { EngineStatus } from '@/context/EngineContext';
import type { SltDecisionPayload } from '@/features/review/SltIframeBridge';
import type { ValidatedLabelEntry } from '@/features/review/labelValidator';
import { markDownstreamStale } from '@/lib/columnUtils';
import { roundThreshold } from '@/lib/format';
import { showToast } from '@/lib/toast';
import { PredictClusterJobError, runPredictAndClusterPipeline } from '@/stages/matching/predictClusterPipeline';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { generatePairKey, isSamePair, useReviewStore } from '@/state/useReviewStore';
import { invalidateMatchingCaches, useUIStore } from '@/state/useUIStore';
import {
  countCompletedPairs,
  getExistingLabel,
  resumeKey,
  type ActiveRoundData,
} from './reviewSessionHelpers';

export function useReviewMutations(p: {
  client: ApiClient | null;
  engineStatus: EngineStatus;
  qc: QueryClient | undefined;
  mountedRef: MutableRefObject<boolean>;
  seqRef: MutableRefObject<number>;
  startingRoundRef: MutableRefObject<boolean>;
  autoLabelingRef: MutableRefObject<boolean>;
  applyingRef: MutableRefObject<boolean>;
  startRoundSeqRef: MutableRefObject<number>;
  applyModelSeqRef: MutableRefObject<number>;
  autoLabelSeqRef: MutableRefObject<number>;
  preferredRoundIdRef: MutableRefObject<string | null>;
  preferHoldoutRef: MutableRefObject<boolean>;
  resumedIdxRef: MutableRefObject<number>;
  priorLabeledRef: MutableRefObject<number | null>;
  decidedIdxRef: MutableRefObject<ReadonlySet<number> | null>;
  activeRoundData: ActiveRoundData | null;
  activeModelVer: string | undefined;
  isBlindLocked: boolean;
  hideScores: boolean;
  totalPairs: number;
  activePairKey: string | null;
  samplingStrategy?: 'cte' | 'oasis' | undefined;
  lttClericalOnly?: boolean | undefined;
  onPostDecision?: ((payload: SltDecisionPayload) => void) | undefined;
  setRoundsError: (err: string | null) => void;
  setIsStartingRound: (v: boolean) => void;
  setIsAutoLabeling: (v: boolean) => void;
  setIsApplying: (v: boolean) => void;
  triggerRefresh: () => void;
  syncRoundProgress: (roundId: string | null, currentIndex: number, labeledCount: number) => void;
}) {
  const {
    client,
    engineStatus,
    qc,
    mountedRef,
    seqRef,
    startingRoundRef,
    autoLabelingRef,
    applyingRef,
    startRoundSeqRef,
    applyModelSeqRef,
    autoLabelSeqRef,
    preferredRoundIdRef,
    preferHoldoutRef,
    resumedIdxRef,
    priorLabeledRef,
    decidedIdxRef,
    activeRoundData,
    activeModelVer,
    isBlindLocked,
    hideScores,
    totalPairs,
    activePairKey,
    samplingStrategy = 'cte',
    lttClericalOnly = false,
    onPostDecision,
    setRoundsError,
    setIsStartingRound,
    setIsAutoLabeling,
    setIsApplying,
    triggerRefresh,
    syncRoundProgress,
  } = p;

  const handleStartRound = useCallback(
    async (opts?: { samplingStrategy?: 'cte' | 'oasis'; lttClericalOnly?: boolean }) => {
      if (!client || !mountedRef.current || startingRoundRef.current) return;
      const effStrategy = opts?.samplingStrategy ?? samplingStrategy;
      const effLttOnly = opts?.lttClericalOnly ?? lttClericalOnly;
      const guard = seqRef.current;
      const act = ++startRoundSeqRef.current;
      const reqProject = useUIStore.getState().currentProjectId;
      const isStale = () =>
        !mountedRef.current ||
        guard !== seqRef.current ||
        act !== startRoundSeqRef.current ||
        useUIStore.getState().currentProjectId !== reqProject;
      startingRoundRef.current = true;
      setIsStartingRound(true);
      try {
        setRoundsError(null);
        const sets = unwrap(await listLabelSetsApiV1ReviewLabelSetsGet({ client }));
        if (isStale()) return;
        let setId = Array.isArray(sets)
          ? (sets.find((s) => s.kind === 'human') ?? sets.find((s) => !s.kind || (s.kind !== 'holdout' && s.kind !== 'imported')))?.id
          : undefined;
        if (!setId) {
          const created = unwrap(
            await createLabelSetApiV1ReviewLabelSetsPost({ name: 'Default Review Set', kind: 'human' }, { client }),
          );
          if (isStale()) return;
          setId = created.id;
        }
        const useOptInPayload = effStrategy !== 'cte' || effLttOnly;
        const createdRound = useOptInPayload
          ? unwrap(
              await client.requestRaw<ReviewRoundDetailResponse>('/api/v1/review/rounds', {
                method: 'POST',
                body: JSON.stringify({
                  label_set_id: setId,
                  ...(effStrategy === 'oasis' ? { sampling_strategy: 'oasis' } : {}),
                  ...(effLttOnly ? { ltt_clerical_only: true } : {}),
                }),
              }),
            )
          : unwrap(await createReviewRoundApiV1ReviewRoundsPost({ label_set_id: setId }, { client }));
        if (isStale()) return;
        preferredRoundIdRef.current = createdRound?.id ?? null;
        preferHoldoutRef.current = false;
        const prevRoundId = useReviewStore.getState().activeRoundId;
        if (prevRoundId) useReviewStore.getState().clearRoundResumeState(resumeKey(reqProject, prevRoundId));
        resumedIdxRef.current = 0;
        priorLabeledRef.current = null;
        decidedIdxRef.current = null;
        useReviewStore.getState().resetReviewStore();
        triggerRefresh();
      } catch (e: unknown) {
        if (!isStale()) setRoundsError(e instanceof Error ? e.message : String(e));
      } finally {
        if (
          guard === seqRef.current &&
          act === startRoundSeqRef.current &&
          useUIStore.getState().currentProjectId === reqProject
        ) {
          startingRoundRef.current = false;
          if (mountedRef.current) setIsStartingRound(false);
        }
      }
    },
    [
      client,
      mountedRef,
      seqRef,
      startingRoundRef,
      startRoundSeqRef,
      preferredRoundIdRef,
      preferHoldoutRef,
      resumedIdxRef,
      priorLabeledRef,
      decidedIdxRef,
      samplingStrategy,
      lttClericalOnly,
      setRoundsError,
      setIsStartingRound,
      triggerRefresh,
    ],
  );

  const syncCursor = useCallback(
    (payload?: { current_index: number; status?: ReviewCursorUpdateRequestStatus }) => {
      const st = useReviewStore.getState();
      if (client && st.activeRoundId) {
        void updateRoundCursorApiV1ReviewRoundsRoundIdCursorPut(
          st.activeRoundId,
          payload ?? { current_index: st.activePairIndex },
          { client },
        ).catch(() => {});
      }
    },
    [client],
  );

  const tryCompleteRound = useCallback(
    (roundId: string | null) => {
      const latest = useReviewStore.getState();
      const total = latest.candidatePairs.length;
      if (
        roundId &&
        latest.activeRoundId === roundId &&
        total > 0 &&
        latest.labelledCount >= total &&
        Object.keys(latest.pendingSubmissions).length === 0
      ) {
        useReviewStore.getState().clearRoundResumeState(resumeKey(useUIStore.getState().currentProjectId, roundId));
        syncCursor({ current_index: total, status: 'completed' });
        void qc?.invalidateQueries({ queryKey: queryKeys.dashboard.all });
        void qc?.invalidateQueries({ queryKey: queryKeys.charts.all });
      }
    },
    [qc, syncCursor],
  );

  const handleNoteChange = useCallback(
    (val: string) => {
      if (!activePairKey) return;
      useReviewStore.setState((cur) => {
        const nextNotes = { ...cur.notesByPairKey };
        if (val.length === 0 && !cur.labelsByPairKey[activePairKey]?.note) delete nextNotes[activePairKey];
        else nextNotes[activePairKey] = val.slice(0, 1000);
        return { notesByPairKey: nextNotes };
      });
    },
    [activePairKey],
  );

  const advanceNext = () => {
    if (!useReviewStore.getState().nextPair()) tryCompleteRound(useReviewStore.getState().activeRoundId);
    else syncCursor();
  };

  const advancePrev = () => {
    if (useReviewStore.getState().prevPair()) syncCursor();
  };

  const persistEntry = useCallback(
    async (
      e: Omit<ValidatedLabelEntry, 'scores_visible'> & { scores_visible?: boolean | undefined },
      ts?: number,
    ) => {
      const reqProject = useUIStore.getState().currentProjectId;
      const state = useReviewStore.getState();
      const holdoutNow = state.queueSource === 'holdout';
      const bridgeNow = state.queueSource === 'bridge';
      const blindNow = holdoutNow || isBlindLocked;
      let labelSetId = state.activeLabelSetId;
      const pk = state.getPairKey(e.uid_l, e.uid_r, e.src_l || 'default', e.src_r || 'default');
      if (!labelSetId && bridgeNow && client && engineStatus === 'online') {
        try {
          const sets = unwrap(await listLabelSetsApiV1ReviewLabelSetsGet({ client }));
          if (useUIStore.getState().currentProjectId !== reqProject) return;
          labelSetId = Array.isArray(sets)
            ? (
                sets.find((s) => s.kind === 'human') ??
                sets.find((s) => !s.kind || (s.kind !== 'holdout' && s.kind !== 'imported'))
              )?.id ?? null
            : null;
          if (!labelSetId) {
            const created = unwrap(
              await createLabelSetApiV1ReviewLabelSetsPost({ name: 'Default Review Set', kind: 'human' }, { client }),
            );
            if (useUIStore.getState().currentProjectId !== reqProject) return;
            labelSetId = created.id;
          }
          if (labelSetId) useReviewStore.setState({ activeLabelSetId: labelSetId });
        } catch {
          /* handled below */
        }
      }
      if (useUIStore.getState().currentProjectId !== reqProject) return;
      if (!client || engineStatus !== 'online' || !labelSetId) {
        useReviewStore.getState().markSubmissionFailed(pk, 'Offline or missing label_set_id', ts);
        return;
      }
      try {
        const res = unwrap(
          await submitLabelApiV1ReviewLabelsPost(
            {
              label_set_id: labelSetId,
              round_id: state.activeRoundId,
              uid_l: e.uid_l,
              src_l: e.src_l || 'default',
              uid_r: e.uid_r,
              src_r: e.src_r || 'default',
              clerical_match_score: e.clerical_match_score,
              reviewer: e.reviewer,
              queue_source: (holdoutNow
                ? 'holdout'
                : bridgeNow
                  ? 'bridge'
                  : e.queue_source) as ReviewLabelSubmitRequestQueueSource,
              scores_visible: blindNow ? false : (e.scores_visible ?? !state.hideScores),
              ...(activeModelVer !== undefined ? { model_version: activeModelVer } : {}),
              ...(e.note !== undefined ? { note: e.note } : {}),
            },
            { client },
          ),
        );
        if (useUIStore.getState().currentProjectId === reqProject) {
          useReviewStore.getState().markSubmissionPersisted(pk, String(res.label_id), ts);
          const cur = useReviewStore.getState();
          syncRoundProgress(state.activeRoundId, cur.activePairIndex, cur.labelledCount);
          void qc?.invalidateQueries({ queryKey: queryKeys.dashboard.all });
          void qc?.invalidateQueries({ queryKey: queryKeys.review.rounds() });
        }
      } catch (err) {
        if (useUIStore.getState().currentProjectId === reqProject) {
          useReviewStore.getState().markSubmissionFailed(pk, err instanceof Error ? err.message : String(err), ts);
        }
      }
    },
    [client, engineStatus, qc, activeModelVer, isBlindLocked, syncRoundProgress],
  );

  const handleIframeLabels = useCallback(
    (rows: ValidatedLabelEntry[]) => {
      const reqProject = useUIStore.getState().currentProjectId;
      const stStart = useReviewStore.getState();
      const roundIdAtStart = stStart.activeRoundId;
      const curActivePair = stStart.getActivePair();
      const persistPromises: Array<Promise<void>> = [];
      let labeledActivePair = false;
      for (const row of rows) {
        const dec = row.clerical_match_score === 1.0 ? 'match' : row.clerical_match_score === 0.0 ? 'non_match' : 'unsure';
        const sL = row.src_l || 'default';
        const sR = row.src_r || 'default';
        const cur = useReviewStore.getState();
        const ex = getExistingLabel(cur, row.uid_l, row.uid_r, sL, sR);
        if (ex && ex.decision === dec && (ex.note ?? null) === (row.note ?? null)) continue;
        if (curActivePair && isSamePair(row, curActivePair)) labeledActivePair = true;
        const target = ex
          ? { uid_l: ex.uid_l, src_l: ex.src_l, uid_r: ex.uid_r, src_r: ex.src_r }
          : (cur.candidatePairs.find((pair) => isSamePair(pair, row)) ?? {
              uid_l: row.uid_l,
              src_l: sL,
              uid_r: row.uid_r,
              src_r: sR,
            });
        const st = cur.recordDecision(target, dec, row.note ?? undefined);
        persistPromises.push(
          persistEntry(
            {
              ...row,
              uid_l: target.uid_l,
              src_l: target.src_l || 'default',
              uid_r: target.uid_r,
              src_r: target.src_r || 'default',
            },
            st.timestamp,
          ),
        );
      }
      if (persistPromises.length === 0) return;
      const syncedCount = countCompletedPairs(
        useReviewStore.getState().candidatePairs,
        resumedIdxRef.current,
        priorLabeledRef.current ?? activeRoundData?.labeled_count ?? null,
        decidedIdxRef.current,
      );
      useReviewStore.setState({ labelledCount: syncedCount });
      if (labeledActivePair) {
        const stAfter = useReviewStore.getState();
        const count = stAfter.candidatePairs.length;
        if (count > 0 && syncedCount >= count) stAfter.nextPair();
        else {
          stAfter.nextPair();
          syncCursor();
        }
      }
      void Promise.all(persistPromises).then(() => {
        if (mountedRef.current && useUIStore.getState().currentProjectId === reqProject) {
          tryCompleteRound(roundIdAtStart);
        }
      });
    },
    [
      persistEntry,
      syncCursor,
      tryCompleteRound,
      activeRoundData?.labeled_count,
      mountedRef,
      resumedIdxRef,
      priorLabeledRef,
      decidedIdxRef,
    ],
  );

  const handleDecision = (dec: 'match' | 'non_match' | 'unsure') => {
    const reqProject = useUIStore.getState().currentProjectId;
    const storeNow = useReviewStore.getState();
    const pair = storeNow.getActivePair();
    if (!pair || pair.isClusterSynthetic) return;
    const roundIdAtStart = storeNow.activeRoundId;
    const pairKey = generatePairKey(pair.uid_l, pair.uid_r, pair.src_l, pair.src_r);
    const rawDraftNote = storeNow.notesByPairKey[pairKey];
    const trimmedNote = rawDraftNote !== undefined ? rawDraftNote.trim() : undefined;
    const st = storeNow.recordDecision(pair, dec, trimmedNote && trimmedNote.length > 0 ? trimmedNote : undefined);
    const normalizedSt =
      rawDraftNote !== undefined && (!trimmedNote || trimmedNote.length === 0) ? { ...st, note: null } : st;
    const syncedCount = countCompletedPairs(
      useReviewStore.getState().candidatePairs,
      resumedIdxRef.current,
      priorLabeledRef.current ?? activeRoundData?.labeled_count ?? null,
      decidedIdxRef.current,
    );
    useReviewStore.setState({ labelledCount: syncedCount });
    onPostDecision?.({
      uid_l: pair.uid_l,
      uid_r: pair.uid_r,
      src_l: pair.src_l || 'default',
      src_r: pair.src_r || 'default',
      decision: dec,
      clerical_match_score: normalizedSt.clerical_match_score,
      scores_visible: isBlindLocked ? false : (normalizedSt.scores_visible ?? !hideScores),
    });
    const persistPromise = persistEntry(normalizedSt, normalizedSt.timestamp);
    if (syncedCount >= totalPairs) useReviewStore.getState().nextPair();
    else advanceNext();
    void persistPromise.then(() => {
      if (mountedRef.current && useUIStore.getState().currentProjectId === reqProject) tryCompleteRound(roundIdAtStart);
    });
  };

  const handleApplyModel = async (openClusters = false) => {
    if (!mountedRef.current || applyingRef.current) return;
    const guard = seqRef.current;
    const act = ++applyModelSeqRef.current;
    const reqProject = useUIStore.getState().currentProjectId;
    const isStale = () =>
      !mountedRef.current ||
      guard !== seqRef.current ||
      act !== applyModelSeqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject;
    const ver =
      String(
        activeRoundData?.model_out_version ??
          activeRoundData?.model_in_version ??
          useUIStore.getState().projectMetadata?.activeModelVersion ??
          '1',
      ).replace(/^v/i, '') || '1';
    applyingRef.current = true;
    setIsApplying(true);
    try {
      const res = client ? unwrap(await activateModelApiV1TrainingModelsVersionApplyPost(`v${ver}`, { client })) : null;
      if (isStale()) return;
      const rawTw = res?.threshold_weight ?? useUIStore.getState().projectMetadata?.decisionThreshold;
      const cleanTw = typeof rawTw === 'number' && Number.isFinite(rawTw) ? roundThreshold(rawTw) : undefined;
      useUIStore.getState().updateProjectMetadata({
        activeModelVersion: Number(ver) || 1,
        isModelApplied: true,
        ...(cleanTw !== undefined ? { decisionThreshold: cleanTw } : {}),
      });
      markDownstreamStale('review', `Model v${ver} applied from clerical review`);
      if (client) {
        const th = cleanTw ?? 2.4;
        const method =
          useUIStore.getState().projectMetadata?.linkMode === 'link_only' ? 'single_best_links' : 'connected_components';
        const result = await runPredictAndClusterPipeline({
          client,
          modelVersion: `v${ver}`,
          threshold: th,
          autoThreshold: false,
          clusterMethod: method,
          tiesMethod: 'lowest_id',
          hairballNodeCutoff: 500,
          selectJobsInStore: true,
          markClusterDoneInProgress: true,
          isStale,
        });
        if (result.cancelled || isStale()) return;
        useUIStore.getState().updateProjectMetadata({
          hasPredictions: true,
          hasClusters: true,
          ...(cleanTw !== undefined ? { decisionThreshold: cleanTw } : {}),
        });
        useUIStore.getState().setStageStatus('matching', 'done');
        if (useUIStore.getState().isStageUnlocked('outputs')) useUIStore.getState().setStageStatus('outputs', 'ready');
        showToast.success(`Model v${ver} scored and clustered.`);
        if (openClusters) useUIStore.getState().setActiveStage('outputs', 'clusters');
      }
      invalidateMatchingCaches(qc);
    } catch (e: unknown) {
      if (!isStale()) {
        const jobErr = e instanceof PredictClusterJobError ? e : null;
        const activeId = jobErr?.jobId ?? null;
        const st = jobErr?.jobStatus ?? (e as { status?: string } | null)?.status;
        const termStatus = st === 'cancelled' || st === 'interrupted' ? st : 'failed';
        if (activeId) {
          useJobProgressStore.getState().updateProgress({ jobId: activeId, progress: 0, status: termStatus });
        }
        setRoundsError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (
        guard === seqRef.current &&
        act === applyModelSeqRef.current &&
        useUIStore.getState().currentProjectId === reqProject
      ) {
        applyingRef.current = false;
        if (mountedRef.current) setIsApplying(false);
      }
    }
  };

  const handleAutoLabel = () => {
    const roundId = useReviewStore.getState().activeRoundId;
    if (!client || !roundId || !mountedRef.current || autoLabelingRef.current) return;
    const guard = seqRef.current;
    const act = ++autoLabelSeqRef.current;
    const reqProject = useUIStore.getState().currentProjectId;
    const isStale = () =>
      !mountedRef.current ||
      guard !== seqRef.current ||
      act !== autoLabelSeqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject ||
      useReviewStore.getState().activeRoundId !== roundId;
    autoLabelingRef.current = true;
    setIsAutoLabeling(true);
    void autoLabelRoundApiV1ReviewRoundsRoundIdAutoLabelPost(roundId, { client })
      .then(unwrap)
      .then((res) => {
        if (isStale()) return;
        const total = useReviewStore.getState().candidatePairs.length;
        const count = typeof res?.labeled_count === 'number' && res.labeled_count >= 0 ? res.labeled_count : total;
        useReviewStore.setState({
          labelledCount: count,
          activePairIndex: Math.max(0, total - 1),
          pendingSubmissions: {},
          submissionErrors: [],
        });
        void qc?.invalidateQueries({ queryKey: queryKeys.dashboard.all });
        void qc?.invalidateQueries({ queryKey: queryKeys.charts.all });
        triggerRefresh();
      })
      .catch((e: unknown) => {
        if (!isStale()) setRoundsError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (
          guard === seqRef.current &&
          act === autoLabelSeqRef.current &&
          useUIStore.getState().currentProjectId === reqProject
        ) {
          autoLabelingRef.current = false;
          if (mountedRef.current) setIsAutoLabeling(false);
        }
      });
  };

  return {
    handleStartRound,
    syncCursor,
    tryCompleteRound,
    handleNoteChange,
    advanceNext,
    advancePrev,
    persistEntry,
    handleIframeLabels,
    handleDecision,
    handleApplyModel,
    handleAutoLabel,
  };
}
