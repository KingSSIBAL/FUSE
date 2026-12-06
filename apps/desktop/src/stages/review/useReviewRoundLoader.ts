import { useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { QueryClientContext } from '@tanstack/react-query';
import { useShallow } from 'zustand/react/shallow';
import { unwrap, type ApiClient, type EngineEndpoint } from '@/api/client';
import {
  activateModelApiV1TrainingModelsVersionApplyPost,
  autoLabelRoundApiV1ReviewRoundsRoundIdAutoLabelPost,
  createLabelSetApiV1ReviewLabelSetsPost,
  createReviewRoundApiV1ReviewRoundsPost,
  getDashboardKpisApiV1DashboardKpisGet,
  getProjectConfigApiV1ProjectsConfigGet,
  listLabelSetsApiV1ReviewLabelSetsGet,
  listModelsApiV1TrainingModelsGet,
  listReviewRoundsApiV1ReviewRoundsGet,
  previewScoredPairsApiV1PredictPairsGet,
  submitLabelApiV1ReviewLabelsPost,
  updateRoundCursorApiV1ReviewRoundsRoundIdCursorPut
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
import { useRetrainRound, useReviewTicket } from '@/features/review/useReviewHooks';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { markDownstreamStale } from '@/lib/columnUtils';
import { normalizeModelVer, roundThreshold } from '@/lib/format';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import {
  derivePairsFromRecordIds,
  formatTicketRecordId,
  generatePairKey,
  isHoldoutRound,
  isSamePair,
  resolveRoundStabilization,
  useReviewStore,
  type CandidatePair,
} from '@/state/useReviewStore';
import { invalidateMatchingCaches, useUIStore } from '@/state/useUIStore';
import { PredictClusterJobError, runPredictAndClusterPipeline } from '@/stages/matching/predictClusterPipeline';

type ReviewRoundItem = ReviewRoundDetailResponse &
{
  round_number?: number |
  undefined;
  current_f1?: number |
  undefined
};
interface CiBounds { lower: number; upper: number; half_width?: number | undefined; }
const parseCiBounds = (raw: CiBounds | null | undefined): { lower: number; upper: number } | null => (
  raw &&
    typeof raw.lower === 'number' &&
    Number.isFinite(raw.lower) &&
    typeof raw.upper === 'number' &&
    Number.isFinite(raw.upper)
    ? { lower: raw.lower, upper: raw.upper }
    : null
);

export interface ActiveRoundData {
  id: string;
  label_set_id?: string |
  null |
  undefined;
  round_number?: number |
  undefined;
  is_holdout?: boolean |
  undefined;
  n_per_band?: number |
  undefined;
  f1_ci95?: number | null | undefined;
  ci_95?: { lower: number; upper: number } | null | undefined;
  n_unsure?: number |
  undefined;
  f1_manski_lower?: number |
  null |
  undefined;
  f1_manski_upper?: number |
  null |
  undefined;
  precision_ci_95?: {
    lower: number;
    upper: number
  } |
  null |
  undefined;
  recall_ci_95?: {
    lower: number;
    upper: number
  } |
  null |
  undefined;
  status?: string | undefined;
  current_index?: number | undefined;
  labeled_count?: number | null | undefined;
  model_in_version?: string | null | undefined;
  model_out_version?: string | null | undefined;
  pool_pair_flips?: number | null | undefined;
  pool_flip_rate?: number | null | undefined;
  current_f1?: number | undefined;
  delta_f1?: number | undefined;
  threshold_weight_drift?: number | undefined;
}

interface ModelSummaryItem {
  version?: string |
  number |
  undefined;
  parent_version?: string |
  null |
  undefined;
  applied?: boolean |
  null |
  undefined;
  threshold_weight?: number | null | undefined;
  metrics?: Record<string, unknown> | null | undefined;
  metrics_json?: Record<string, unknown> | null | undefined;
  f1?: number | null | undefined;
}
type ModelsPayload = ModelSummaryItem[] |
{
  rows?: ModelSummaryItem[] |
  undefined;
  items?: ModelSummaryItem[] |
  undefined
};

const toId = (v: unknown): string => (typeof v === 'string' || typeof v === 'number' ? String(v) : '');
const extractModelF1 = (m: ModelSummaryItem | undefined): number | undefined => {
  if (!m) return undefined;
  const raw = m as Record<string, unknown>, isUnlabelledEm = raw['kind'] === 'em' && !raw['label_count'];
  const metrics = m.metrics ?? m.metrics_json;
  const cm = metrics &&
    typeof metrics.cluster_metrics === 'object' &&
    metrics.cluster_metrics !== null
    ? (metrics.cluster_metrics as Record<string, unknown>)
    : undefined;
  for (const v of [
    metrics?.f1,
    cm?.f1,
    m.f1
  ])
    if (typeof v === 'number' &&
      Number.isFinite(v) &&
      !(isUnlabelledEm &&
        v === 0))
      return v;
  return undefined;
};
const getExistingLabel = (
  st: ReturnType<typeof useReviewStore.getState>,
  uL: string,
  uR: string,
  sL?: string,
  sR?: string
) =>
  st.labelsByPairKey[generatePairKey(uL, uR, sL, sR)] ?? st.labelsByPairKey[generatePairKey(uR, uL, sR, sL)];

const resumeKey = (
  projectId: string |
    null |
    undefined,
  roundId: string |
    null |
    undefined
): string => `${projectId ??
''}:${roundId ??
''}`;

export const countCompletedPairs = (
  pairs: readonly CandidatePair[],
  resumedIdx: number,
  priorLabeled?: number |
    null,
  decidedIdx?: ReadonlySet<number> |
    null
): number => {
  const st = useReviewStore.getState();
  if (decidedIdx)
    return pairs.filter((
      p,
      i
    ) => decidedIdx.has(i) ||
      Boolean(getExistingLabel(
        st,
        p.uid_l,
        p.uid_r,
        p.src_l,
        p.src_r
      ))).length;
  if (priorLabeled == null)
    return pairs.filter((
      p,
      i
    ) => i < resumedIdx ||
      Boolean(getExistingLabel(
        st,
        p.uid_l,
        p.uid_r,
        p.src_l,
        p.src_r
      ))).length;
  let before = 0, after = 0;
  pairs.forEach((
    p,
    i
  ) => {
    if (getExistingLabel(
      st,
      p.uid_l,
      p.uid_r,
      p.src_l,
      p.src_r
    )) {
      if (i < resumedIdx)
        before += 1; else
        after += 1;
    }
  });
  return Math.min(
    pairs.length,
    Math.max(
      priorLabeled,
      Math.min(
        resumedIdx,
        Math.min(
          priorLabeled,
          resumedIdx
        ) + before
      )
    ) + after
  );
};

export function useReviewSession(p: {
  client: ApiClient | null; endpoint: EngineEndpoint | null; engineStatus: EngineStatus;
  onPostDecision?: ((payload: SltDecisionPayload) => void) | undefined;
  isFocusMode: boolean; currentTab: string;
}) {
  const { client, endpoint, engineStatus, onPostDecision, isFocusMode, currentTab } = p;
  const qc = useContext(QueryClientContext);
  const { pendingAction, projMeta, outputsStatus } = useUIStore(
    useShallow((s) => ({
      pendingAction: s.pendingAction,
      projMeta: s.projectMetadata,
      outputsStatus: s.stageStatuses.outputs.status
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
    toggleHideScores
  } = useReviewStore(
    useShallow((s) => ({
      activeRoundId: s.activeRoundId, activeBridgeId: s.activeBridgeId, activeLabelSetId: s.activeLabelSetId, queueSource: s.queueSource, candidatePairs: s.candidatePairs,
      activePairIndex: s.activePairIndex, labelledCount: s.labelledCount, hideScores: s.hideScores, toggleHideScores: s.toggleHideScores,
    })),
  );
  const failedCount = useReviewStore((s) => Object.values(s.pendingSubmissions).filter((sub) => sub.status === 'failed').length);
  const hasPendingSubmissions = useReviewStore((s) => Object.keys(s.pendingSubmissions).length > 0);
  const lastSubmissionError = useReviewStore((s) => (s.submissionErrors.length > 0
    ? (s.submissionErrors[s.submissionErrors.length - 1]?.error ??
      'Unknown')
    : null));

  const initKey = resumeKey(useUIStore.getState().currentProjectId, activeRoundId);
  const initSaved = useReviewStore.getState().roundResumeByKey[initKey];
  const resumedIdxRef = useRef(initSaved?.resumedIdx ?? 0);
  const priorLabeledRef = useRef<number | null>(initSaved?.priorLabeled ?? null);
  const decidedIdxRef = useRef<ReadonlySet<number> |
    null>(initSaved?.decidedIdx
      ? new Set(initSaved.decidedIdx)
      : null);
  const prevProjRef = useRef(useUIStore.getState().currentProjectId);
  const preferredRoundIdRef = useRef<string | null>(null), preferHoldoutRef = useRef(false);
  const startingRoundRef = useRef(false), autoLabelingRef = useRef(false), applyingRef = useRef(false);
  const loadSeqRef = useRef(0), startRoundSeqRef = useRef(0), applyModelSeqRef = useRef(0), autoLabelSeqRef = useRef(0);

  const [roundsError, setRoundsError] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const [activeRoundData, setActiveRoundData] = useState<ActiveRoundData | null>(null);
  const [roundsList, setRoundsList] = useState<ReviewRoundDetailResponse[]>([]);
  const [isStartingRound, setIsStartingRound] = useState(false);
  const [isAutoLabeling, setIsAutoLabeling] = useState(false);
  const [isApplying, setIsApplying] = useState(false);
  const [truthCol, setTruthCol] = useState<string | null | undefined>(undefined);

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
    useReviewStore.getState().clearRoundResumeState(resumeKey(
      prevProjRef.current,
      useReviewStore.getState().activeRoundId
    ));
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
  });

  useEffect(() => () => {
    startRoundSeqRef.current += 1; applyModelSeqRef.current += 1; autoLabelSeqRef.current += 1;
    startingRoundRef.current = false; autoLabelingRef.current = false; applyingRef.current = false;
  }, []);

  const triggerRefresh = useCallback(() => setRefreshKey((k) => k + 1), []);
  const selectRound = useCallback((roundId: string | null, preferHoldout = false) => {
    preferredRoundIdRef.current = roundId; preferHoldoutRef.current = preferHoldout;
    resumedIdxRef.current = 0; priorLabeledRef.current = null; decidedIdxRef.current = null;
    useReviewStore.getState().resetReviewStore(); setRefreshKey((k) => k + 1);
  }, []);

  const syncRoundProgress = useCallback((roundId: string | null, currentIndex: number, labeledCount: number) => {
    if (!roundId) return;
    setRoundsList((prev) => prev.map((r) => (r.id === roundId
      ? {
        ...r,
        current_index: currentIndex,
        labeled_count: labeledCount
      }
      : r)));
  }, []);

  const handleStartRound = useCallback(async () => {
    if (!client || !mountedRef.current || startingRoundRef.current) return;
    const guard = seqRef.current, act = ++startRoundSeqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current ||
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
        ? (sets.find((s) => s.kind === 'human') ??
          sets.find((s) => !s.kind ||
            (s.kind !== 'holdout' &&
              s.kind !== 'imported')))?.id
        : undefined;
      if (!setId) {
        const created = unwrap(await createLabelSetApiV1ReviewLabelSetsPost(
          {
            name: 'Default Review Set',
            kind: 'human'
          },
          { client }
        ));
        if (isStale()) return;
        setId = created.id;
      }
      const createdRound = unwrap(await createReviewRoundApiV1ReviewRoundsPost({ label_set_id: setId }, { client }));
      if (isStale()) return;
      preferredRoundIdRef.current = createdRound?.id ?? null;
      preferHoldoutRef.current = false;
      const prevRoundId = useReviewStore.getState().activeRoundId;
      if (prevRoundId) useReviewStore.getState().clearRoundResumeState(resumeKey(reqProject, prevRoundId));
      resumedIdxRef.current = 0;
      priorLabeledRef.current = null;
      decidedIdxRef.current = null;
      useReviewStore.getState().resetReviewStore();
      setRefreshKey((k) => k + 1);
    } catch (e: unknown) { if (!isStale()) setRoundsError(e instanceof Error ? e.message : String(e)); }
    finally {
      if (guard === seqRef.current &&
        act === startRoundSeqRef.current &&
        useUIStore.getState().currentProjectId === reqProject) {
        startingRoundRef.current = false;
        if (mountedRef.current) setIsStartingRound(false);
      }
    }
  }, [client, mountedRef, seqRef]);

  useEffect(() => {
    let sub = true;
    const guard = seqRef.current, seq = ++loadSeqRef.current, reqProject = currentProjectId;
    const isStale = () => !sub ||
      !mountedRef.current ||
      guard !== seqRef.current ||
      seq !== loadSeqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject;
    const load = async () => {
      if (!client || isStale()) return;
      try {
        setRoundsError(null);
        const fn = () => listReviewRoundsApiV1ReviewRoundsGet(
          undefined,
          { client }
        ).then((r) => unwrap(r) as unknown as ReviewRoundItem[]);
        const rounds = qc
          ? await qc.fetchQuery({
            queryKey: [
              ...queryKeys.review.rounds(),
              currentProjectId
            ] as const,
            queryFn: fn,
            staleTime: 0
          })
          : await fn();
        if (isStale() || !Array.isArray(rounds)) return;
        setRoundsList(rounds);
        const anyInProgressHo = rounds.some((r) => isHoldoutRound(r) && (r.status ?? 'in_progress') === 'in_progress');
        const stBefore = useReviewStore.getState();
        if (stBefore.queueSource === 'bridge' &&
          stBefore.candidatePairs.length > 0 &&
          !preferredRoundIdRef.current &&
          !preferHoldoutRef.current) {
          if (anyInProgressHo && !stBefore.hideScores) useReviewStore.setState({ hideScores: true });
          const humanSetId = !stBefore.activeLabelSetId
            ? rounds.find((r) => !isHoldoutRound(r) &&
              r.label_set_kind !== 'imported' &&
              r.label_set_id)?.label_set_id
            : undefined;
          if (humanSetId) useReviewStore.setState({ activeLabelSetId: humanSetId });
          setActiveRoundData(null);
          return;
        }
        if (!rounds.length) { setActiveRoundData(null); return; }
        const pref = preferredRoundIdRef.current ? rounds.find((r) => r.id === preferredRoundIdRef.current) : undefined;
        const nonAborted = rounds.filter((r) => r.status !== 'aborted');
        const hoPref = !pref && preferHoldoutRef.current ? nonAborted.find((r) => isHoldoutRound(r)) : undefined;
        const active = pref ??
          hoPref ??
          nonAborted.find((r) => r.status === 'in_progress' ||
            r.status === 'ready_to_retrain') ??
          nonAborted[0];
        if (!active) { setActiveRoundData(null); return; }
        const activeHoldout = isHoldoutRound(active);
        const rawDelta = active.metrics_delta;
        const nPerBand = typeof rawDelta?.['n_per_band'] === 'number' &&
          rawDelta['n_per_band'] > 0
          ? rawDelta['n_per_band']
          : undefined;
        const modelInVer = typeof active.model_in_version === 'string' &&
          active.model_in_version
          ? active.model_in_version
          : typeof active.model_in_version === 'number'
            ? String(active.model_in_version)
            : null;
        const modelOutVer = typeof active.model_out_version === 'string' &&
          active.model_out_version
          ? active.model_out_version
          : typeof active.model_out_version === 'number'
            ? String(active.model_out_version)
            : null;
        const targetModelVer = modelOutVer ?? modelInVer ?? undefined;
        const rawLabeled = typeof active.labeled_count === 'number' &&
          active.labeled_count >= 0
          ? active.labeled_count
          : null;
        setActiveRoundData((prev) => ({
          id: active.id, label_set_id: active.label_set_id ??
            null, is_holdout: activeHoldout, ...(nPerBand !== undefined
              ? { n_per_band: nPerBand }
              : {}),
          round_number: typeof active.round_number === 'number'
            ? active.round_number
            : rounds.filter((r) => (r.started_at ??
              '') <= (active.started_at ??
                '')).length,
          status: active.status, current_index: active.current_index, labeled_count: rawLabeled,
          model_in_version: modelInVer, model_out_version: modelOutVer, pool_pair_flips: active.pool_pair_flips ??
            null, pool_flip_rate: active.pool_flip_rate ??
              null,
          current_f1: typeof active.current_f1 === 'number'
            ? active.current_f1
            : (prev &&
              prev.id === active.id &&
              (prev.current_f1 ??
                -1) > 0
              ? prev.current_f1
              : -1),
          f1_ci95: prev &&
            prev.id === active.id
            ? prev.f1_ci95
            : null, ci_95: prev &&
              prev.id === active.id
              ? prev.ci_95
              : null,
          n_unsure: prev && prev.id === active.id ? prev.n_unsure : 0,
          f1_manski_lower: prev && prev.id === active.id ? prev.f1_manski_lower : null,
          f1_manski_upper: prev && prev.id === active.id ? prev.f1_manski_upper : null,
          precision_ci_95: prev && prev.id === active.id ? prev.precision_ci_95 : null,
          recall_ci_95: prev && prev.id === active.id ? prev.recall_ci_95 : null,
          threshold_weight_drift: 0,
        }));
        const kParams = activeHoldout
          ? {
            ...(targetModelVer
              ? { model_version: targetModelVer }
              : {}),
            evaluation_mode: 'holdout' as const,
            holdout_round_id: active.id
          }
          : (targetModelVer
            ? { model_version: targetModelVer }
            : undefined);
        const kKey = activeHoldout
          ? ([
            ...queryKeys.dashboard.kpis(targetModelVer),
            currentProjectId,
            'holdout',
            active.id
          ] as const)
          : ([
            ...queryKeys.dashboard.kpis(targetModelVer),
            currentProjectId
          ] as const);
        const kFn = () => getDashboardKpisApiV1DashboardKpisGet(kParams, { client }).then(unwrap);
        const kPromise = Promise.resolve(qc
          ? qc.fetchQuery({
            queryKey: kKey,
            queryFn: kFn,
            staleTime: 0
          })
          : kFn()).catch(() => null);
        void kPromise.then((k) => {
          if (isStale() || !k) return;
          if ('truth_col' in k) setTruthCol(typeof k.truth_col === 'string' && k.truth_col ? k.truth_col : null);
          if (typeof k.f1 === 'number' && Number.isFinite(k.f1)) {
            const kF1 = k.f1,
              kCi = typeof k.f1_ci95 === 'number' &&
                Number.isFinite(k.f1_ci95)
                ? k.f1_ci95
                : null,
              kCi95 = parseCiBounds(k.ci_95);
            const kUnsure = typeof k.n_unsure === 'number' && Number.isFinite(k.n_unsure) ? k.n_unsure : 0;
            const kMLo = typeof k.f1_manski_lower === 'number' &&
              Number.isFinite(k.f1_manski_lower)
              ? k.f1_manski_lower
              : null;
            const kMHi = typeof k.f1_manski_upper === 'number' &&
              Number.isFinite(k.f1_manski_upper)
              ? k.f1_manski_upper
              : null;
            const kPrecCi = parseCiBounds(k.precision_ci_95), kRecCi = parseCiBounds(k.recall_ci_95);
            setActiveRoundData((prev) => (prev && prev.id === active.id && (kF1 > 0 || (prev.current_f1 ?? -1) < 0)
              ? {
                ...prev,
                current_f1: kF1,
                f1_ci95: kCi,
                ci_95: kCi95,
                n_unsure: kUnsure,
                f1_manski_lower: kMLo,
                f1_manski_upper: kMHi,
                precision_ci_95: kPrecCi,
                recall_ci_95: kRecCi
              }
              : prev));
          }
        });
        if (modelOutVer && !activeHoldout) {
          const mFn = () => listModelsApiV1TrainingModelsGet(
            undefined,
            { client }
          ).then((r) => unwrap(r) as unknown as ModelsPayload);
          void Promise.resolve(qc
            ? qc.fetchQuery({
              queryKey: [
                ...queryKeys.training.models(),
                currentProjectId
              ] as const,
              queryFn: mFn,
              staleTime: 0
            })
            : mFn())
            .then(async (mRes) => {
              if (isStale() || !mRes) return;
              const list = Array.isArray(mRes) ? mRes : (mRes.rows ?? mRes.items ?? []);
              const outM = list.find((m) => m.version != null &&
                normalizeModelVer(m.version) === normalizeModelVer(modelOutVer));
              const effInVer = modelInVer ??
                (typeof outM?.parent_version === 'string' &&
                  outM.parent_version
                  ? outM.parent_version
                  : null);
              const inM = effInVer
                ? list.find((m) => m.version != null &&
                  normalizeModelVer(m.version) === normalizeModelVer(effInVer))
                : undefined;
              const appliedM = list.find((m) => Boolean(m.applied) &&
                m.version != null &&
                normalizeModelVer(m.version) !== normalizeModelVer(modelOutVer));
              const baseTw = (typeof appliedM?.threshold_weight === 'number' &&
                Number.isFinite(appliedM.threshold_weight)
                ? appliedM.threshold_weight
                : undefined) ??
                (typeof inM?.threshold_weight === 'number' &&
                  Number.isFinite(inM.threshold_weight)
                  ? inM.threshold_weight
                  : undefined);
              const drift = typeof outM?.threshold_weight === 'number' &&
                Number.isFinite(outM.threshold_weight) &&
                baseTw !== undefined
                ? outM.threshold_weight - baseTw
                : undefined;
              let outF1 = extractModelF1(outM);
              const rawBaseF1 = (outM?.metrics ?? outM?.metrics_json)?.['baseline_f1'];
              const inF1 = (typeof rawBaseF1 === 'number' &&
                Number.isFinite(rawBaseF1)
                ? rawBaseF1
                : undefined) ??
                extractModelF1(inM);
              if (outF1 === undefined && inF1 !== undefined) {
                const k = await kPromise;
                if (isStale()) return;
                if (k && typeof k.f1 === 'number' && Number.isFinite(k.f1)) outF1 = k.f1;
              }
              const deltaF1 = outF1 !== undefined && inF1 !== undefined ? outF1 - inF1 : undefined;
              setActiveRoundData((prev) => (!prev || prev.id !== active.id ? prev : {
                ...prev,
                ...((prev.current_f1 ?? -1) <= 0 && outF1 !== undefined ? { current_f1: outF1 } : {}),
                ...(deltaF1 !== undefined ? { delta_f1: deltaF1 } : {}),
                ...(drift !== undefined ? { threshold_weight_drift: drift } : {}),
              }));
            })
            .catch(() => { });
        }
        const {
          candidatePairs: curPairs,
          activeRoundId: curRoundId,
          activePairIndex: curIdx,
          roundResumeByKey
        } = useReviewStore.getState();
        const rKey = resumeKey(currentProjectId, active.id);
        const savedResume = roundResumeByKey[rKey];
        if (savedResume) {
          resumedIdxRef.current = savedResume.resumedIdx;
          priorLabeledRef.current = savedResume.priorLabeled;
          decidedIdxRef.current = savedResume.decidedIdx ? new Set(savedResume.decidedIdx) : null;
        }
        const rawDecList = (active.metrics_delta as Record<string, unknown> | null | undefined)?.['decided_indices'];
        const rawDec = Array.isArray(rawDecList)
          ? new Set(rawDecList.filter((x): x is number => typeof x === 'number'))
          : null;
        if (curRoundId === active.id && curPairs.length > 0) {
          if (rawLabeled !== null || rawDec !== null) {
            const nextPrior = rawLabeled !== null
              ? Math.max(
                priorLabeledRef.current ??
                0,
                Math.min(
                  rawLabeled,
                  curPairs.length
                )
              )
              : (priorLabeledRef.current ??
                0);
            if (typeof active.current_index === 'number' && active.current_index > resumedIdxRef.current) {
              resumedIdxRef.current = Math.min(active.current_index, curPairs.length);
            }
            priorLabeledRef.current = nextPrior;
            if (rawDec !== null) decidedIdxRef.current = rawDec;
            const effDec = rawDec ?? decidedIdxRef.current;
            useReviewStore.getState().setRoundResumeState(rKey, {
              resumedIdx: resumedIdxRef.current,
              priorLabeled: nextPrior,
              decidedIdx: effDec ? Array.from(effDec) : null,
            });
            const moveCur = effDec?.has(curIdx) &&
              typeof active.current_index === 'number'
              ? {
                activePairIndex: Math.min(
                  active.current_index,
                  curPairs.length - 1
                )
              }
              : {};
            useReviewStore.setState({
              ...moveCur,
              labelledCount: countCompletedPairs(
                curPairs,
                resumedIdxRef.current,
                nextPrior,
                effDec
              )
            });
          }
          return;
        }
        if (!Array.isArray(active.record_ids) || !active.record_ids.length) return;
        const rawIds = active.record_ids.map(String), pairs: CandidatePair[] = [], nonColon: string[] = [];
        const cfgFn = () => getProjectConfigApiV1ProjectsConfigGet({ client }).then(unwrap);
        const cfg = rawIds.some((id) => !id.includes(':::') &&
          id.split(':').length > 4)
          ? await Promise.resolve(qc
            ? qc.fetchQuery({
              queryKey: [...queryKeys.projects.config(currentProjectId ??
                undefined)] as const,
              queryFn: cfgFn
            })
            : cfgFn()).catch(() => null)
          : null;
        if (isStale()) return;
        const knownSources = Array.isArray(cfg?.sources)
          ? cfg.sources.map((s) => (typeof s?.name === 'string'
            ? s.name.trim()
            : '')).filter(Boolean)
          : [];
        for (const id of rawIds) {
          if (id.includes(':'))
            pairs.push(...derivePairsFromRecordIds(
              [id],
              knownSources
            ).filter((x) => x.uid_l &&
              x.uid_r)); else
            nonColon.push(id);
        }
        if (nonColon.length) {
          try {
            const pr = unwrap(await previewScoredPairsApiV1PredictPairsGet({ limit: 200 }, { client }));
            if (isStale()) return;
            const set = new Set(nonColon);
            pairs.push(...(pr.rows ?? []).map((r) => {
              const row = r as typeof r &
              {
                unique_id_l?: string |
                number |
                null |
                undefined;
                unique_id_r?: string |
                number |
                null |
                undefined
              };
              return {
                uid_l: toId(row.unique_id_l ??
                  row.join_key_l),
                uid_r: toId(row.unique_id_r ??
                  row.join_key_r),
                src_l: row.source_dataset_l ||
                  'default',
                src_r: row.source_dataset_r ||
                  'default'
              };
            }).filter((x) => Boolean(x.uid_l && x.uid_r && (set.has(x.uid_l) || set.has(x.uid_r)))));
          } catch { /* fallback */ }
        }
        if (isStale()) return;
        const rawIdx = typeof active.current_index === 'number' && active.current_index >= 0 ? active.current_index : 0;
        const idx = Math.min(rawIdx, Math.max(0, pairs.length - 1));
        resumedIdxRef.current = Math.min(rawIdx, pairs.length);
        priorLabeledRef.current = rawLabeled !== null ? Math.min(rawLabeled, pairs.length) : null;
        decidedIdxRef.current = rawDec;
        useReviewStore.getState().setRoundResumeState(rKey, {
          resumedIdx: resumedIdxRef.current,
          priorLabeled: priorLabeledRef.current,
          decidedIdx: rawDec ? Array.from(rawDec) : null,
        });
        if ((activeHoldout ||
          anyInProgressHo) &&
          !useReviewStore.getState().hideScores)
          useReviewStore.setState({ hideScores: true });
        useReviewStore.getState().setActiveRound(
          active.id,
          active.label_set_id,
          rawIds,
          activeHoldout
            ? 'holdout'
            : 'uncertain',
          idx,
          knownSources
        );
        useReviewStore.getState().setCandidatePairs(pairs, idx);
        useReviewStore.setState({
          labelledCount: countCompletedPairs(
            pairs,
            resumedIdxRef.current,
            priorLabeledRef.current,
            rawDec
          )
        });
      } catch (e: unknown) { if (!isStale()) setRoundsError(e instanceof Error ? e.message : String(e)); }
    };
    void load();
    return () => { sub = false; loadSeqRef.current += 1; };
  }, [client, qc, refreshKey, currentProjectId, mountedRef, seqRef]);

  useEffect(() => {
    if (!client || useUIStore.getState().pendingAction !== 'queue') return;
    const guard = seqRef.current, reqProject = useUIStore.getState().currentProjectId;
    useUIStore.getState().setPendingAction(null);
    void listReviewRoundsApiV1ReviewRoundsGet(undefined, { client }).then(unwrap).then((r) => {
      if (!mountedRef.current ||
        guard !== seqRef.current ||
        useUIStore.getState().currentProjectId !== reqProject)
        return;
      if (!r.some((x) => !isHoldoutRound(x) &&
        (x.status === 'in_progress' ||
          x.status === 'ready_to_retrain')))
        void handleStartRound();
    }).catch(() => { });
  }, [client, pendingAction, currentProjectId, handleStartRound, mountedRef, seqRef]);

  const totalPairs = candidatePairs.length;
  const activePair = totalPairs > 0 ? (candidatePairs[activePairIndex] ?? candidatePairs[0] ?? null) : null;
  const activePairKey = activePair
    ? generatePairKey(
      activePair.uid_l,
      activePair.uid_r,
      activePair.src_l,
      activePair.src_r
    )
    : null;
  const currentDecision = useReviewStore((s) => (!activePair
    ? null
    : (getExistingLabel(
      s,
      activePair.uid_l,
      activePair.uid_r,
      activePair.src_l,
      activePair.src_r
    )?.decision ??
      null)));
  const activeNote = useReviewStore((s) => (!activePairKey ||
    !activePair
    ? ''
    : (s.notesByPairKey[activePairKey] ??
      getExistingLabel(
        s,
        activePair.uid_l,
        activePair.uid_r,
        activePair.src_l,
        activePair.src_r
      )?.note ??
      '')));
  const retrain = useRetrainRound(triggerRefresh);
  const isRetrainJob = useJobStore((s) => Object.values(s.jobs).some((j) => j.kind === 'retrain_round' &&
    (j.status === 'running' ||
      j.status === 'queued')));
  const hasInProgressHoldout = useMemo(
    () => roundsList.some((r) => isHoldoutRound(r) &&
      (r.status ??
        'in_progress') === 'in_progress'),
    [roundsList]
  );
  const isHoldout = Boolean(activeRoundData?.is_holdout) || queueSource === 'holdout';
  const isBlindLocked = isHoldout || hasInProgressHoldout;
  const isBridgeMode = queueSource === 'bridge';
  const scoresVisible = !isBlindLocked && !hideScores;
  const activeModelVer = activeRoundData?.model_out_version ??
    activeRoundData?.model_in_version ??
    (projMeta?.activeModelVersion
      ? `v${String(projMeta.activeModelVersion).replace(
        /^v/i,
        ''
      )}`
      : undefined);
  useEffect(
    () => {
      if (isBlindLocked &&
        !hideScores)
        useReviewStore.setState({ hideScores: true });
    },
    [
      isBlindLocked,
      hideScores
    ]
  );

  const ticketRecordId = !activePair
    ? null
    : (isBridgeMode &&
      activePair.isClusterSynthetic
      ? (activePair.src_l &&
        activePair.src_l !== 'default'
        ? `${activePair.src_l}:${activePair.uid_l}`
        : activePair.uid_l)
      : formatTicketRecordId(activePair));
  const { iframeUrl, nonce, error: ticketError, refreshTicket } = useReviewTicket({
    recordId: ticketRecordId, modelVersion: activeModelVer, roundId: activeRoundId,
    queueSource: isBridgeMode ? 'bridge' : undefined, bridgeId: isBridgeMode ? activeBridgeId : undefined,
    scoresVisible, currentProjectId,
    remountKey: isFocusMode ? 'focus' : `inline:${currentTab}`,
    enabled: (isFocusMode ||
      currentTab === 'queue') &&
      (isBridgeMode ||
        Boolean(roundsError) ||
        !activeRoundId ||
        activeRoundData?.id === activeRoundId),
  });
  const expectedOrigin = useMemo(() => {
    const base = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
    for (const c of [
      endpoint?.baseUrl,
      iframeUrl
    ])
      if (c)
        try {
          return new URL(
            c,
            base
          ).origin;
        } catch { /* ignore */ }
    return base;
  }, [endpoint?.baseUrl, iframeUrl]);

  const syncCursor = useCallback((payload?: { current_index: number; status?: ReviewCursorUpdateRequestStatus }) => {
    const st = useReviewStore.getState();
    if (client &&
      st.activeRoundId)
      void updateRoundCursorApiV1ReviewRoundsRoundIdCursorPut(
        st.activeRoundId,
        payload ??
        { current_index: st.activePairIndex },
        { client }
      ).catch(() => { });
  }, [client]);

  const tryCompleteRound = useCallback((roundId: string | null) => {
    const latest = useReviewStore.getState(), total = latest.candidatePairs.length;
    if (roundId &&
      latest.activeRoundId === roundId &&
      total > 0 &&
      latest.labelledCount >= total &&
      Object.keys(latest.pendingSubmissions).length === 0) {
      useReviewStore.getState().clearRoundResumeState(resumeKey(useUIStore.getState().currentProjectId, roundId));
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
    if (!useReviewStore.getState().nextPair())
      tryCompleteRound(useReviewStore.getState().activeRoundId); else
      syncCursor();
  };
  const advancePrev = () => { if (useReviewStore.getState().prevPair()) syncCursor(); };

  const persistEntry = useCallback(
    async (
      e: Omit<ValidatedLabelEntry, 'scores_visible'> &
      {
        scores_visible?: boolean |
        undefined
      },
      ts?: number
    ) => {
      const reqProject = useUIStore.getState().currentProjectId;
      const state = useReviewStore.getState(),
        holdoutNow = state.queueSource === 'holdout',
        bridgeNow = state.queueSource === 'bridge',
        blindNow = holdoutNow ||
          isBlindLocked;
      let labelSetId = state.activeLabelSetId;
      const pk = state.getPairKey(e.uid_l, e.uid_r, e.src_l || 'default', e.src_r || 'default');
      if (!labelSetId && bridgeNow && client && engineStatus === 'online') {
        try {
          const sets = unwrap(await listLabelSetsApiV1ReviewLabelSetsGet({ client }));
          if (useUIStore.getState().currentProjectId !== reqProject) return;
          labelSetId = Array.isArray(sets)
            ? (sets.find((s) => s.kind === 'human') ??
              sets.find((s) => !s.kind ||
                (s.kind !== 'holdout' &&
                  s.kind !== 'imported')))?.id ??
            null
            : null;
          if (!labelSetId) {
            const created = unwrap(await createLabelSetApiV1ReviewLabelSetsPost(
              {
                name: 'Default Review Set',
                kind: 'human'
              },
              { client }
            ));
            if (useUIStore.getState().currentProjectId !== reqProject) return;
            labelSetId = created.id;
          }
          if (labelSetId) useReviewStore.setState({ activeLabelSetId: labelSetId });
        } catch { /* handled below */ }
      }
      if (useUIStore.getState().currentProjectId !== reqProject) return;
      if (!client ||
        engineStatus !== 'online' ||
        !labelSetId) {
        useReviewStore.getState().markSubmissionFailed(
          pk,
          'Offline or missing label_set_id',
          ts
        );
        return;
      }
      try {
        const res = unwrap(await submitLabelApiV1ReviewLabelsPost({
          label_set_id: labelSetId, round_id: state.activeRoundId, uid_l: e.uid_l, src_l: e.src_l ||
            'default', uid_r: e.uid_r, src_r: e.src_r ||
              'default',
          clerical_match_score: e.clerical_match_score, reviewer: e.reviewer, queue_source: (holdoutNow
            ? 'holdout'
            : bridgeNow
              ? 'bridge'
              : e.queue_source) as ReviewLabelSubmitRequestQueueSource,
          scores_visible: blindNow
            ? false
            : (e.scores_visible ??
              !state.hideScores), ...(activeModelVer !== undefined
                ? { model_version: activeModelVer }
                : {}), ...(e.note !== undefined
                  ? { note: e.note }
                  : {}),
        }, { client }));
        if (useUIStore.getState().currentProjectId === reqProject) {
          useReviewStore.getState().markSubmissionPersisted(pk, String(res.label_id), ts);
          const cur = useReviewStore.getState();
          syncRoundProgress(state.activeRoundId, cur.activePairIndex, cur.labelledCount);
          void qc?.invalidateQueries({ queryKey: queryKeys.dashboard.all });
          void qc?.invalidateQueries({ queryKey: queryKeys.review.rounds() });
        }
      } catch (err) {
        if (useUIStore.getState().currentProjectId === reqProject)
          useReviewStore.getState().markSubmissionFailed(
            pk,
            err instanceof Error
              ? err.message
              : String(err),
            ts
          );
      }
    },
    [client, engineStatus, qc, activeModelVer, isBlindLocked, syncRoundProgress]
  );

  const handleIframeLabels = useCallback((rows: ValidatedLabelEntry[]) => {
    const reqProject = useUIStore.getState().currentProjectId;
    const stStart = useReviewStore.getState(),
      roundIdAtStart = stStart.activeRoundId,
      curActivePair = stStart.getActivePair();
    const persistPromises: Array<Promise<void>> = [];
    let labeledActivePair = false;
    for (const row of rows) {
      const dec = row.clerical_match_score === 1.0
        ? 'match'
        : row.clerical_match_score === 0.0
          ? 'non_match'
          : 'unsure';
      const sL = row.src_l || 'default', sR = row.src_r || 'default', cur = useReviewStore.getState();
      const ex = getExistingLabel(cur, row.uid_l, row.uid_r, sL, sR);
      if (ex && ex.decision === dec && (ex.note ?? null) === (row.note ?? null)) continue;
      if (curActivePair && isSamePair(row, curActivePair)) labeledActivePair = true;
      const target = ex
        ? {
          uid_l: ex.uid_l,
          src_l: ex.src_l,
          uid_r: ex.uid_r,
          src_r: ex.src_r
        }
        : (cur.candidatePairs.find((pair) => isSamePair(
          pair,
          row
        )) ??
        {
          uid_l: row.uid_l,
          src_l: sL,
          uid_r: row.uid_r,
          src_r: sR
        });
      const st = cur.recordDecision(target, dec, row.note ?? undefined);
      persistPromises.push(persistEntry(
        {
          ...row,
          uid_l: target.uid_l,
          src_l: target.src_l ||
            'default',
          uid_r: target.uid_r,
          src_r: target.src_r ||
            'default'
        },
        st.timestamp
      ));
    }
    if (persistPromises.length === 0) return;
    const syncedCount = countCompletedPairs(
      useReviewStore.getState().candidatePairs,
      resumedIdxRef.current,
      priorLabeledRef.current ??
      activeRoundData?.labeled_count ??
      null,
      decidedIdxRef.current
    );
    useReviewStore.setState({ labelledCount: syncedCount });
    if (labeledActivePair) {
      const stAfter = useReviewStore.getState(), count = stAfter.candidatePairs.length;
      if (count > 0 && syncedCount >= count) stAfter.nextPair();
      else { stAfter.nextPair(); syncCursor(); }
    }
    void Promise.all(persistPromises).then(() => {
      if (mountedRef.current &&
        useUIStore.getState().currentProjectId === reqProject)
        tryCompleteRound(roundIdAtStart);
    });
  }, [persistEntry, syncCursor, tryCompleteRound, activeRoundData?.labeled_count, mountedRef]);

  const handleDecision = (dec: 'match' | 'non_match' | 'unsure') => {
    const reqProject = useUIStore.getState().currentProjectId,
      storeNow = useReviewStore.getState(),
      pair = storeNow.getActivePair();
    if (!pair || pair.isClusterSynthetic) return;
    const roundIdAtStart = storeNow.activeRoundId,
      pairKey = generatePairKey(
        pair.uid_l,
        pair.uid_r,
        pair.src_l,
        pair.src_r
      );
    const rawDraftNote = storeNow.notesByPairKey[pairKey],
      trimmedNote = rawDraftNote !== undefined
        ? rawDraftNote.trim()
        : undefined;
    const st = storeNow.recordDecision(pair, dec, trimmedNote && trimmedNote.length > 0 ? trimmedNote : undefined);
    const normalizedSt = rawDraftNote !== undefined &&
      (!trimmedNote ||
        trimmedNote.length === 0)
      ? {
        ...st,
        note: null
      }
      : st;
    const syncedCount = countCompletedPairs(
      useReviewStore.getState().candidatePairs,
      resumedIdxRef.current,
      priorLabeledRef.current ??
      activeRoundData?.labeled_count ??
      null,
      decidedIdxRef.current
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
      if (mountedRef.current &&
        useUIStore.getState().currentProjectId === reqProject)
        tryCompleteRound(roundIdAtStart);
    });
  };

  const handleApplyModel = async (openClusters = false) => {
    if (!mountedRef.current || applyingRef.current) return;
    const guard = seqRef.current, act = ++applyModelSeqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current ||
      guard !== seqRef.current ||
      act !== applyModelSeqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject;
    const ver = String(activeRoundData?.model_out_version ??
      activeRoundData?.model_in_version ??
      useUIStore.getState().projectMetadata?.activeModelVersion ??
      '1').replace(
        /^v/i,
        ''
      ) ||
      '1';
    applyingRef.current = true;
    setIsApplying(true);
    try {
      const res = client ? unwrap(await activateModelApiV1TrainingModelsVersionApplyPost(`v${ver}`, { client })) : null;
      if (isStale()) return;
      const rawTw = res?.threshold_weight ?? useUIStore.getState().projectMetadata?.decisionThreshold;
      const cleanTw = typeof rawTw === 'number' && Number.isFinite(rawTw) ? roundThreshold(rawTw) : undefined;
      useUIStore.getState().updateProjectMetadata({
        activeModelVersion: Number(ver) ||
          1,
        isModelApplied: true,
        ...(cleanTw !== undefined
          ? { decisionThreshold: cleanTw }
          : {})
      });
      markDownstreamStale('review', `Model v${ver} applied from clerical review`);
      if (client) {
        const th = cleanTw ??
          2.4,
          method = useUIStore.getState().projectMetadata?.linkMode === 'link_only'
            ? 'single_best_links'
            : 'connected_components';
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
          ...(cleanTw !== undefined
            ? { decisionThreshold: cleanTw }
            : {})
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
        if (activeId)
          useJobProgressStore.getState().updateProgress({
            jobId: activeId,
            progress: 0,
            status: termStatus
          });
        setRoundsError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (guard === seqRef.current &&
        act === applyModelSeqRef.current &&
        useUIStore.getState().currentProjectId === reqProject) {
        applyingRef.current = false;
        if (mountedRef.current) setIsApplying(false);
      }
    }
  };

  const handleAutoLabel = () => {
    const roundId = useReviewStore.getState().activeRoundId;
    if (!client || !roundId || !mountedRef.current || autoLabelingRef.current) return;
    const guard = seqRef.current, act = ++autoLabelSeqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current ||
      guard !== seqRef.current ||
      act !== autoLabelSeqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject ||
      useReviewStore.getState().activeRoundId !== roundId;
    autoLabelingRef.current = true;
    setIsAutoLabeling(true);
    void autoLabelRoundApiV1ReviewRoundsRoundIdAutoLabelPost(roundId, { client }).then(unwrap).then((res) => {
      if (isStale()) return;
      const total = useReviewStore.getState().candidatePairs.length;
      const count = typeof res?.labeled_count === 'number' && res.labeled_count >= 0 ? res.labeled_count : total;
      useReviewStore.setState({
        labelledCount: count,
        activePairIndex: Math.max(
          0,
          total - 1
        ),
        pendingSubmissions: {},
        submissionErrors: []
      });
      void qc?.invalidateQueries({ queryKey: queryKeys.dashboard.all });
      void qc?.invalidateQueries({ queryKey: queryKeys.charts.all });
      triggerRefresh();
    }).catch((e: unknown) => {
      if (!isStale())
        setRoundsError(e instanceof Error
          ? e.message
          : String(e));
    }).finally(() => {
      if (guard === seqRef.current &&
        act === autoLabelSeqRef.current &&
        useUIStore.getState().currentProjectId === reqProject) {
        autoLabelingRef.current = false;
        if (mountedRef.current) setIsAutoLabeling(false);
      }
    });
  };

  const isOutApplied = Boolean(activeRoundData?.model_out_version &&
    projMeta?.isModelApplied &&
    projMeta.activeModelVersion != null &&
    normalizeModelVer(projMeta.activeModelVersion) === normalizeModelVer(activeRoundData.model_out_version));
  const hasFreshClusters = Boolean(isOutApplied && projMeta?.hasClusters && outputsStatus !== 'stale');
  const effLabelSetId = activeRoundData?.label_set_id ?? activeLabelSetId;
  const { prevPoolFlipRate: prevCompletedFlipRate, convergedFlipRate } = useMemo(
    () => resolveRoundStabilization(
      roundsList,
      activeRoundData?.id,
      activeRoundData?.pool_flip_rate,
      isHoldout,
      isBridgeMode,
      effLabelSetId
    ),
    [roundsList, activeRoundData?.id, activeRoundData?.pool_flip_rate, isHoldout, isBridgeMode, effLabelSetId],
  );

  return {
    currentProjectId, activeRoundId, activeBridgeId, activePairIndex, labelledCount, hideScores, toggleHideScores,
    failedCount, hasPendingSubmissions, lastSubmissionError, totalPairs, activePair, currentDecision, activeNote,
    roundsError, setRoundsError, activeRoundData, roundsList, truthCol, triggerRefresh, selectRound, handleStartRound,
    isStartingRound, retrain, isRetrainJob, isHoldout, isBlindLocked, isBridgeMode, scoresVisible, activeModelVer,
    iframeUrl, nonce, ticketError, refreshTicket, expectedOrigin, isOutApplied, hasFreshClusters, prevCompletedFlipRate,
    convergedFlipRate, handleNoteChange, advanceNext, advancePrev, persistEntry, handleIframeLabels, handleDecision,
    handleApplyModel, handleAutoLabel, tryCompleteRound, isAutoLabeling, isApplying,
  };
}
