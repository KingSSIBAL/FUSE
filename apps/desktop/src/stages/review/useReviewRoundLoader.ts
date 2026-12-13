import { useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { QueryClientContext } from '@tanstack/react-query';
import { useShallow } from 'zustand/react/shallow';
import { unwrap, type ApiClient, type EngineEndpoint } from '@/api/client';
import { listReviewRoundsApiV1ReviewRoundsGet } from '@/api/generated/endpoints';
import type { ReviewRoundDetailResponse } from '@/api/generated/model';
import type { EngineStatus } from '@/context/EngineContext';
import type { SltDecisionPayload } from '@/features/review/SltIframeBridge';
import { useRetrainRound, useReviewTicket } from '@/features/review/useReviewHooks';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { normalizeModelVer } from '@/lib/format';
import { useJobStore } from '@/state/useJobStore';
import {
  formatTicketRecordId,
  generatePairKey,
  isHoldoutRound,
  resolveRoundStabilization,
  useReviewStore,
} from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import {
  countCompletedPairs,
  getExistingLabel,
  resumeKey,
  type ActiveRoundData,
} from './reviewSessionHelpers';
import { useReviewDiagnosticsLoader } from './useReviewDiagnosticsLoader';
import { useReviewMutations } from './useReviewMutations';
import { useReviewRoundsEffect } from './useReviewRoundsQuery';

export { countCompletedPairs, type ActiveRoundData };

export function useReviewSession(p: {
  client: ApiClient | null;
  endpoint: EngineEndpoint | null;
  engineStatus: EngineStatus;
  onPostDecision?: ((payload: SltDecisionPayload) => void) | undefined;
  isFocusMode: boolean;
  currentTab: string;
}) {
  const { client, endpoint, engineStatus, onPostDecision, isFocusMode, currentTab } = p;
  const qc = useContext(QueryClientContext);
  const { pendingAction, projMeta, outputsStatus } = useUIStore(
    useShallow((s) => ({
      pendingAction: s.pendingAction,
      projMeta: s.projectMetadata,
      outputsStatus: s.stageStatuses.outputs.status,
    })),
  );
  const {
    activeRoundId,
    activeBridgeId,
    activeLabelSetId,
    queueSource,
    candidatePairs,
    activePairIndex,
    labelledCount,
    hideScores,
    toggleHideScores,
  } = useReviewStore(
    useShallow((s) => ({
      activeRoundId: s.activeRoundId,
      activeBridgeId: s.activeBridgeId,
      activeLabelSetId: s.activeLabelSetId,
      queueSource: s.queueSource,
      candidatePairs: s.candidatePairs,
      activePairIndex: s.activePairIndex,
      labelledCount: s.labelledCount,
      hideScores: s.hideScores,
      toggleHideScores: s.toggleHideScores,
    })),
  );
  const failedCount = useReviewStore(
    (s) => Object.values(s.pendingSubmissions).filter((sub) => sub.status === 'failed').length,
  );
  const hasPendingSubmissions = useReviewStore((s) => Object.keys(s.pendingSubmissions).length > 0);
  const lastSubmissionError = useReviewStore((s) =>
    s.submissionErrors.length > 0 ? (s.submissionErrors[s.submissionErrors.length - 1]?.error ?? 'Unknown') : null,
  );

  const initKey = resumeKey(useUIStore.getState().currentProjectId, activeRoundId);
  const initSaved = useReviewStore.getState().roundResumeByKey[initKey];
  const resumedIdxRef = useRef(initSaved?.resumedIdx ?? 0);
  const priorLabeledRef = useRef<number | null>(initSaved?.priorLabeled ?? null);
  const decidedIdxRef = useRef<ReadonlySet<number> | null>(
    initSaved?.decidedIdx ? new Set(initSaved.decidedIdx) : null,
  );
  const prevProjRef = useRef(useUIStore.getState().currentProjectId);
  const preferredRoundIdRef = useRef<string | null>(null);
  const preferHoldoutRef = useRef(false);
  const startingRoundRef = useRef(false);
  const autoLabelingRef = useRef(false);
  const applyingRef = useRef(false);
  const loadSeqRef = useRef(0);
  const startRoundSeqRef = useRef(0);
  const applyModelSeqRef = useRef(0);
  const autoLabelSeqRef = useRef(0);

  const [roundsError, setRoundsError] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const [activeRoundData, setActiveRoundData] = useState<ActiveRoundData | null>(null);
  const [roundsList, setRoundsList] = useState<ReviewRoundDetailResponse[]>([]);
  const [isStartingRound, setIsStartingRound] = useState(false);
  const [isAutoLabeling, setIsAutoLabeling] = useState(false);
  const [isApplying, setIsApplying] = useState(false);
  const [truthCol, setTruthCol] = useState<string | null | undefined>(undefined);
  const [samplingStrategy, setSamplingStrategy] = useState<'cte' | 'oasis'>('cte');
  const [lttClericalOnly, setLttClericalOnly] = useState(false);
  const [excludeSuspectedOnRetrain, setExcludeSuspectedOnRetrain] = useState(false);
  const [applyBetaInPreview, setApplyBetaInPreview] = useState(false);

  const { currentProjectId, mountedRef, seqRef } = useProjectGuard(() => {
    const curProj = useUIStore.getState().currentProjectId;
    startRoundSeqRef.current += 1;
    applyModelSeqRef.current += 1;
    autoLabelSeqRef.current += 1;
    startingRoundRef.current = false;
    autoLabelingRef.current = false;
    applyingRef.current = false;
    setIsStartingRound(false);
    setIsAutoLabeling(false);
    setIsApplying(false);
    if (prevProjRef.current === curProj) return;
    useReviewStore
      .getState()
      .clearRoundResumeState(resumeKey(prevProjRef.current, useReviewStore.getState().activeRoundId));
    prevProjRef.current = curProj;
    preferredRoundIdRef.current = null;
    preferHoldoutRef.current = false;
    resumedIdxRef.current = 0;
    priorLabeledRef.current = null;
    decidedIdxRef.current = null;
    useReviewStore.getState().resetReviewStore();
    setActiveRoundData(null);
    setRoundsList([]);
    setRoundsError(null);
    setTruthCol(undefined);
    setSamplingStrategy('cte');
    setLttClericalOnly(false);
    setExcludeSuspectedOnRetrain(false);
    setApplyBetaInPreview(false);
  });

  useEffect(
    () => () => {
      startRoundSeqRef.current += 1;
      applyModelSeqRef.current += 1;
      autoLabelSeqRef.current += 1;
      startingRoundRef.current = false;
      autoLabelingRef.current = false;
      applyingRef.current = false;
    },
    [],
  );

  const triggerRefresh = useCallback(() => setRefreshKey((k) => k + 1), []);
  const selectRound = useCallback((roundId: string | null, preferHoldout = false) => {
    preferredRoundIdRef.current = roundId;
    preferHoldoutRef.current = preferHoldout;
    resumedIdxRef.current = 0;
    priorLabeledRef.current = null;
    decidedIdxRef.current = null;
    useReviewStore.getState().resetReviewStore();
    setRefreshKey((k) => k + 1);
  }, []);

  const syncRoundProgress = useCallback((roundId: string | null, currentIndex: number, labeledCount: number) => {
    if (!roundId) return;
    setRoundsList((prev) =>
      prev.map((r) => (r.id === roundId ? { ...r, current_index: currentIndex, labeled_count: labeledCount } : r)),
    );
  }, []);

  useReviewRoundsEffect({
    client,
    qc,
    refreshKey,
    currentProjectId,
    mountedRef,
    seqRef,
    loadSeqRef,
    preferredRoundIdRef,
    preferHoldoutRef,
    resumedIdxRef,
    priorLabeledRef,
    decidedIdxRef,
    setRoundsError,
    setRoundsList,
    setActiveRoundData,
    setTruthCol,
  });

  const totalPairs = candidatePairs.length;
  const activePair = totalPairs > 0 ? (candidatePairs[activePairIndex] ?? candidatePairs[0] ?? null) : null;
  const activePairKey = activePair
    ? generatePairKey(activePair.uid_l, activePair.uid_r, activePair.src_l, activePair.src_r)
    : null;
  const currentDecision = useReviewStore((s) =>
    !activePair
      ? null
      : (getExistingLabel(s, activePair.uid_l, activePair.uid_r, activePair.src_l, activePair.src_r)?.decision ?? null),
  );
  const activeNote = useReviewStore((s) =>
    !activePairKey || !activePair
      ? ''
      : (s.notesByPairKey[activePairKey] ??
        getExistingLabel(s, activePair.uid_l, activePair.uid_r, activePair.src_l, activePair.src_r)?.note ??
        ''),
  );
  const retrain = useRetrainRound(triggerRefresh);
  const isRetrainJob = useJobStore((s) =>
    Object.values(s.jobs).some((j) => j.kind === 'retrain_round' && (j.status === 'running' || j.status === 'queued')),
  );
  const hasInProgressHoldout = useMemo(
    () => roundsList.some((r) => isHoldoutRound(r) && (r.status ?? 'in_progress') === 'in_progress'),
    [roundsList],
  );
  const isHoldout = Boolean(activeRoundData?.is_holdout) || queueSource === 'holdout';
  const isBlindLocked = isHoldout || hasInProgressHoldout;
  const isBridgeMode = queueSource === 'bridge';
  const scoresVisible = !isBlindLocked && !hideScores;
  const activeModelVer =
    activeRoundData?.model_out_version ??
    activeRoundData?.model_in_version ??
    (projMeta?.activeModelVersion ? `v${String(projMeta.activeModelVersion).replace(/^v/i, '')}` : undefined);

  const {
    certifiedLtt,
    betaCalibration,
    bayesMonotonicity,
    cleanlabExcludedCount,
    activePairProbability,
  } = useReviewDiagnosticsLoader({
    client,
    qc,
    currentProjectId,
    refreshKey,
    activeModelVer,
    modelOutVersion: activeRoundData?.model_out_version,
    scoresVisible,
    isBlindLocked,
    totalPairs,
    activePair,
    applyBetaInPreview,
    mountedRef,
    seqRef,
  });

  useEffect(() => {
    if (isBlindLocked && !hideScores) useReviewStore.setState({ hideScores: true });
  }, [isBlindLocked, hideScores]);

  const ticketRecordId = !activePair
    ? null
    : isBridgeMode && activePair.isClusterSynthetic
      ? activePair.src_l && activePair.src_l !== 'default'
        ? `${activePair.src_l}:${activePair.uid_l}`
        : activePair.uid_l
      : formatTicketRecordId(activePair);

  const { iframeUrl, nonce, error: ticketError, refreshTicket } = useReviewTicket({
    recordId: ticketRecordId,
    modelVersion: activeModelVer,
    roundId: activeRoundId,
    queueSource: isBridgeMode ? 'bridge' : undefined,
    bridgeId: isBridgeMode ? activeBridgeId : undefined,
    scoresVisible,
    currentProjectId,
    remountKey: isFocusMode ? 'focus' : `inline:${currentTab}`,
    enabled:
      (isFocusMode || currentTab === 'queue') &&
      (isBridgeMode || Boolean(roundsError) || !activeRoundId || activeRoundData?.id === activeRoundId),
  });

  const expectedOrigin = useMemo(() => {
    const base = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
    for (const c of [endpoint?.baseUrl, iframeUrl]) {
      if (c) {
        try {
          return new URL(c, base).origin;
        } catch {
          /* ignore */
        }
      }
    }
    return base;
  }, [endpoint?.baseUrl, iframeUrl]);

  const mutations = useReviewMutations({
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
    samplingStrategy,
    lttClericalOnly,
    onPostDecision,
    setRoundsError,
    setIsStartingRound,
    setIsAutoLabeling,
    setIsApplying,
    triggerRefresh,
    syncRoundProgress,
  });

  const { handleStartRound } = mutations;
  useEffect(() => {
    if (!client || useUIStore.getState().pendingAction !== 'queue') return;
    const guard = seqRef.current;
    const reqProject = useUIStore.getState().currentProjectId;
    useUIStore.getState().setPendingAction(null);
    void listReviewRoundsApiV1ReviewRoundsGet(undefined, { client })
      .then(unwrap)
      .then((r) => {
        if (!mountedRef.current || guard !== seqRef.current || useUIStore.getState().currentProjectId !== reqProject) {
          return;
        }
        if (!r.some((x) => !isHoldoutRound(x) && (x.status === 'in_progress' || x.status === 'ready_to_retrain'))) {
          void handleStartRound();
        }
      })
      .catch(() => {});
  }, [client, pendingAction, currentProjectId, handleStartRound, mountedRef, seqRef]);

  const isOutApplied = Boolean(
    activeRoundData?.model_out_version &&
      projMeta?.isModelApplied &&
      projMeta.activeModelVersion != null &&
      normalizeModelVer(projMeta.activeModelVersion) === normalizeModelVer(activeRoundData.model_out_version),
  );
  const hasFreshClusters = Boolean(isOutApplied && projMeta?.hasClusters && outputsStatus !== 'stale');
  const effLabelSetId = activeRoundData?.label_set_id ?? activeLabelSetId;
  const { prevPoolFlipRate: prevCompletedFlipRate, convergedFlipRate } = useMemo(
    () =>
      resolveRoundStabilization(
        roundsList,
        activeRoundData?.id,
        activeRoundData?.pool_flip_rate,
        isHoldout,
        isBridgeMode,
        effLabelSetId,
      ),
    [roundsList, activeRoundData?.id, activeRoundData?.pool_flip_rate, isHoldout, isBridgeMode, effLabelSetId],
  );

  return {
    currentProjectId,
    activeRoundId,
    activeBridgeId,
    activePairIndex,
    labelledCount,
    hideScores,
    toggleHideScores,
    failedCount,
    hasPendingSubmissions,
    lastSubmissionError,
    totalPairs,
    activePair,
    currentDecision,
    activeNote,
    roundsError,
    setRoundsError,
    activeRoundData,
    roundsList,
    truthCol,
    triggerRefresh,
    selectRound,
    isStartingRound,
    retrain,
    isRetrainJob,
    isHoldout,
    isBlindLocked,
    isBridgeMode,
    scoresVisible,
    activeModelVer,
    iframeUrl,
    nonce,
    ticketError,
    refreshTicket,
    expectedOrigin,
    isOutApplied,
    hasFreshClusters,
    prevCompletedFlipRate,
    convergedFlipRate,
    isAutoLabeling,
    isApplying,
    samplingStrategy,
    setSamplingStrategy,
    lttClericalOnly,
    setLttClericalOnly,
    excludeSuspectedOnRetrain,
    setExcludeSuspectedOnRetrain,
    applyBetaInPreview,
    setApplyBetaInPreview,
    certifiedLtt,
    betaCalibration,
    bayesMonotonicity,
    cleanlabExcludedCount,
    activePairProbability,
    ...mutations,
  };
}
