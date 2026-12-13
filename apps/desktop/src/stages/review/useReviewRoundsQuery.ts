import { useEffect, type MutableRefObject } from 'react';
import type { QueryClient } from '@tanstack/react-query';
import { unwrap, type ApiClient } from '@/api/client';
import {
  getDashboardKpisApiV1DashboardKpisGet,
  getProjectConfigApiV1ProjectsConfigGet,
  listModelsApiV1TrainingModelsGet,
  listReviewRoundsApiV1ReviewRoundsGet,
  previewScoredPairsApiV1PredictPairsGet,
} from '@/api/generated/endpoints';
import type { ReviewRoundDetailResponse } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { derivePairsFromRecordIds, isHoldoutRound, useReviewStore, type CandidatePair } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import {
  buildInitialActiveRoundData,
  countCompletedPairs,
  extractModelRows,
  parseCiBounds,
  readDecidedIndices,
  resolveModelPairMetrics,
  resumeKey,
  toId,
  type ActiveRoundData,
} from './reviewSessionHelpers';

async function resolveRoundPairs(params: {
  client: ApiClient;
  qc: QueryClient | undefined;
  currentProjectId: string | null;
  rawIds: string[];
  isStale: () => boolean;
}): Promise<{ pairs: CandidatePair[]; knownSources: string[] } | null> {
  const { client, qc, currentProjectId, rawIds, isStale } = params;
  const pairs: CandidatePair[] = [];
  const nonColon: string[] = [];
  const cfgFn = () => getProjectConfigApiV1ProjectsConfigGet({ client }).then(unwrap);
  const needsCfg = rawIds.some((id) => !id.includes(':::') && id.split(':').length > 4);
  const cfg = needsCfg
    ? await Promise.resolve(
        qc
          ? qc.fetchQuery({
              queryKey: [...queryKeys.projects.config(currentProjectId ?? undefined)] as const,
              queryFn: cfgFn,
            })
          : cfgFn(),
      ).catch(() => null)
    : null;
  if (isStale()) return null;
  const knownSources = Array.isArray(cfg?.sources)
    ? cfg.sources.map((s) => (typeof s?.name === 'string' ? s.name.trim() : '')).filter(Boolean)
    : [];
  for (const id of rawIds) {
    if (id.includes(':')) {
      pairs.push(...derivePairsFromRecordIds([id], knownSources).filter((x) => x.uid_l && x.uid_r));
    } else {
      nonColon.push(id);
    }
  }
  if (nonColon.length) {
    try {
      const pr = unwrap(await previewScoredPairsApiV1PredictPairsGet({ limit: 200 }, { client }));
      if (isStale()) return null;
      const set = new Set(nonColon);
      pairs.push(
        ...(pr.rows ?? [])
          .map((r) => {
            const row = r as typeof r & {
              unique_id_l?: string | number | null | undefined;
              unique_id_r?: string | number | null | undefined;
            };
            return {
              uid_l: toId(row.unique_id_l ?? row.join_key_l),
              uid_r: toId(row.unique_id_r ?? row.join_key_r),
              src_l: row.source_dataset_l || 'default',
              src_r: row.source_dataset_r || 'default',
              ...(typeof row.match_weight === 'number' && Number.isFinite(row.match_weight)
                ? { matchWeight: row.match_weight }
                : {}),
              ...(typeof row.match_probability === 'number' && Number.isFinite(row.match_probability)
                ? { matchProbability: row.match_probability }
                : {}),
            };
          })
          .filter((x) => Boolean(x.uid_l && x.uid_r && (set.has(x.uid_l) || set.has(x.uid_r)))),
      );
    } catch {
      /* fallback */
    }
  }
  return isStale() ? null : { pairs, knownSources };
}

export function useReviewRoundsEffect(params: {
  client: ApiClient | null;
  qc: QueryClient | undefined;
  refreshKey: number;
  currentProjectId: string | null;
  mountedRef: MutableRefObject<boolean>;
  seqRef: MutableRefObject<number>;
  loadSeqRef: MutableRefObject<number>;
  preferredRoundIdRef: MutableRefObject<string | null>;
  preferHoldoutRef: MutableRefObject<boolean>;
  resumedIdxRef: MutableRefObject<number>;
  priorLabeledRef: MutableRefObject<number | null>;
  decidedIdxRef: MutableRefObject<ReadonlySet<number> | null>;
  setRoundsError: (err: string | null) => void;
  setRoundsList: (rounds: ReviewRoundDetailResponse[]) => void;
  setActiveRoundData: React.Dispatch<React.SetStateAction<ActiveRoundData | null>>;
  setTruthCol: React.Dispatch<React.SetStateAction<string | null | undefined>>;
}): void {
  const {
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
  } = params;

  useEffect(() => {
    let sub = true;
    const guard = seqRef.current;
    const seq = ++loadSeqRef.current;
    const reqProject = currentProjectId;
    const isStale = () =>
      !sub ||
      !mountedRef.current ||
      guard !== seqRef.current ||
      seq !== loadSeqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject;

    const load = async () => {
      if (!client || isStale()) return;
      try {
        setRoundsError(null);
        const fn = () => listReviewRoundsApiV1ReviewRoundsGet(undefined, { client }).then(unwrap);
        const rounds = qc
          ? await qc.fetchQuery({
              queryKey: [...queryKeys.review.rounds(), currentProjectId] as const,
              queryFn: fn,
              staleTime: 0,
            })
          : await fn();
        if (isStale() || !Array.isArray(rounds)) return;
        setRoundsList(rounds);
        const anyInProgressHo = rounds.some((r) => isHoldoutRound(r) && (r.status ?? 'in_progress') === 'in_progress');
        const stBefore = useReviewStore.getState();
        if (
          stBefore.queueSource === 'bridge' &&
          stBefore.candidatePairs.length > 0 &&
          !preferredRoundIdRef.current &&
          !preferHoldoutRef.current
        ) {
          if (anyInProgressHo && !stBefore.hideScores) useReviewStore.setState({ hideScores: true });
          const humanSetId = !stBefore.activeLabelSetId
            ? rounds.find((r) => !isHoldoutRound(r) && r.label_set_kind !== 'imported' && r.label_set_id)?.label_set_id
            : undefined;
          if (humanSetId) useReviewStore.setState({ activeLabelSetId: humanSetId });
          setActiveRoundData(null);
          return;
        }
        if (!rounds.length) {
          setActiveRoundData(null);
          return;
        }
        const pref = preferredRoundIdRef.current
          ? rounds.find((r) => r.id === preferredRoundIdRef.current)
          : undefined;
        const nonAborted = rounds.filter((r) => r.status !== 'aborted');
        const hoPref = !pref && preferHoldoutRef.current ? nonAborted.find((r) => isHoldoutRound(r)) : undefined;
        const active =
          pref ??
          hoPref ??
          nonAborted.find((r) => r.status === 'in_progress' || r.status === 'ready_to_retrain') ??
          nonAborted[0];
        if (!active) {
          setActiveRoundData(null);
          return;
        }
        const activeHoldout = isHoldoutRound(active);
        let initMeta: ReturnType<typeof buildInitialActiveRoundData> | null = null;
        setActiveRoundData((prev) => {
          initMeta = buildInitialActiveRoundData(active, rounds, activeHoldout, prev);
          return initMeta.data;
        });
        const meta = initMeta ?? buildInitialActiveRoundData(active, rounds, activeHoldout, null);
        const { targetModelVer, modelInVer, modelOutVer, rawLabeled } = meta;

        const kParams = activeHoldout
          ? {
              ...(targetModelVer ? { model_version: targetModelVer } : {}),
              evaluation_mode: 'holdout' as const,
              holdout_round_id: active.id,
            }
          : targetModelVer
            ? { model_version: targetModelVer }
            : undefined;
        const kKey = activeHoldout
          ? ([...queryKeys.dashboard.kpis(targetModelVer), currentProjectId, 'holdout', active.id] as const)
          : ([...queryKeys.dashboard.kpis(targetModelVer), currentProjectId] as const);
        const kFn = () => getDashboardKpisApiV1DashboardKpisGet(kParams, { client }).then(unwrap);
        const kPromise = Promise.resolve(
          qc ? qc.fetchQuery({ queryKey: kKey, queryFn: kFn, staleTime: 0 }) : kFn(),
        ).catch(() => null);
        void kPromise.then((k) => {
          if (isStale() || !k) return;
          if ('truth_col' in k) setTruthCol(typeof k.truth_col === 'string' && k.truth_col ? k.truth_col : null);
          if (typeof k.f1 === 'number' && Number.isFinite(k.f1)) {
            const kF1 = k.f1;
            const kCi = typeof k.f1_ci95 === 'number' && Number.isFinite(k.f1_ci95) ? k.f1_ci95 : null;
            const kCi95 = parseCiBounds(k.ci_95);
            const kUnsure = typeof k.n_unsure === 'number' && Number.isFinite(k.n_unsure) ? k.n_unsure : 0;
            const kMLo =
              typeof k.f1_manski_lower === 'number' && Number.isFinite(k.f1_manski_lower) ? k.f1_manski_lower : null;
            const kMHi =
              typeof k.f1_manski_upper === 'number' && Number.isFinite(k.f1_manski_upper) ? k.f1_manski_upper : null;
            const kPrecCi = parseCiBounds(k.precision_ci_95);
            const kRecCi = parseCiBounds(k.recall_ci_95);
            setActiveRoundData((prev) =>
              prev && prev.id === active.id && (kF1 > 0 || (prev.current_f1 ?? -1) < 0)
                ? {
                    ...prev,
                    current_f1: kF1,
                    f1_ci95: kCi,
                    ci_95: kCi95,
                    n_unsure: kUnsure,
                    f1_manski_lower: kMLo,
                    f1_manski_upper: kMHi,
                    precision_ci_95: kPrecCi,
                    recall_ci_95: kRecCi,
                  }
                : prev,
            );
          }
        });

        if (modelOutVer && !activeHoldout) {
          const mFn = () => listModelsApiV1TrainingModelsGet(undefined, { client }).then(unwrap);
          void Promise.resolve(
            qc
              ? qc.fetchQuery({
                  queryKey: [...queryKeys.training.models(), currentProjectId] as const,
                  queryFn: mFn,
                  staleTime: 0,
                })
              : mFn(),
          )
            .then(async (mRes) => {
              if (isStale() || !mRes) return;
              const list = extractModelRows(mRes);
              const { outF1: resolvedOut, inF1, drift } = resolveModelPairMetrics(list, modelOutVer, modelInVer);
              let outF1 = resolvedOut;
              if (outF1 === undefined && inF1 !== undefined) {
                const k = await kPromise;
                if (isStale()) return;
                if (k && typeof k.f1 === 'number' && Number.isFinite(k.f1)) outF1 = k.f1;
              }
              const deltaF1 = outF1 !== undefined && inF1 !== undefined ? outF1 - inF1 : undefined;
              setActiveRoundData((prev) =>
                !prev || prev.id !== active.id
                  ? prev
                  : {
                      ...prev,
                      ...((prev.current_f1 ?? -1) <= 0 && outF1 !== undefined ? { current_f1: outF1 } : {}),
                      ...(deltaF1 !== undefined ? { delta_f1: deltaF1 } : {}),
                      ...(drift !== undefined ? { threshold_weight_drift: drift } : {}),
                    },
              );
            })
            .catch(() => {});
        }

        const {
          candidatePairs: curPairs,
          activeRoundId: curRoundId,
          activePairIndex: curIdx,
          roundResumeByKey,
        } = useReviewStore.getState();
        const rKey = resumeKey(currentProjectId, active.id);
        const savedResume = roundResumeByKey[rKey];
        if (savedResume) {
          resumedIdxRef.current = savedResume.resumedIdx;
          priorLabeledRef.current = savedResume.priorLabeled;
          decidedIdxRef.current = savedResume.decidedIdx ? new Set(savedResume.decidedIdx) : null;
        }
        const rawDec = readDecidedIndices(active);
        if (curRoundId === active.id && curPairs.length > 0) {
          if (rawLabeled !== null || rawDec !== null) {
            const nextPrior =
              rawLabeled !== null
                ? Math.max(priorLabeledRef.current ?? 0, Math.min(rawLabeled, curPairs.length))
                : (priorLabeledRef.current ?? 0);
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
            const moveCur =
              effDec?.has(curIdx) && typeof active.current_index === 'number'
                ? { activePairIndex: Math.min(active.current_index, curPairs.length - 1) }
                : {};
            useReviewStore.setState({
              ...moveCur,
              labelledCount: countCompletedPairs(curPairs, resumedIdxRef.current, nextPrior, effDec),
            });
          }
          return;
        }
        if (!Array.isArray(active.record_ids) || !active.record_ids.length) return;
        const rawIds = active.record_ids.map(String);
        const resolved = await resolveRoundPairs({ client, qc, currentProjectId, rawIds, isStale });
        if (!resolved || isStale()) return;
        const { pairs, knownSources } = resolved;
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
        if ((activeHoldout || anyInProgressHo) && !useReviewStore.getState().hideScores) {
          useReviewStore.setState({ hideScores: true });
        }
        useReviewStore
          .getState()
          .setActiveRound(
            active.id,
            active.label_set_id,
            rawIds,
            activeHoldout ? 'holdout' : 'uncertain',
            idx,
            knownSources,
          );
        useReviewStore.getState().setCandidatePairs(pairs, idx);
        useReviewStore.setState({
          labelledCount: countCompletedPairs(pairs, resumedIdxRef.current, priorLabeledRef.current, rawDec),
        });
      } catch (e: unknown) {
        if (!isStale()) setRoundsError(e instanceof Error ? e.message : String(e));
      }
    };
    void load();
    return () => {
      sub = false;
      loadSeqRef.current += 1;
    };
  }, [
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
  ]);
}
