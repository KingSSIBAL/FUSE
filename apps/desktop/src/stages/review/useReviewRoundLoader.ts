import type React from 'react';
import { useCallback, useContext, useEffect, useRef, useState } from 'react';
import { QueryClientContext } from '@tanstack/react-query';
import type { ApiClient, DashboardMetricsSchema, LabelSetSummarySchema, PairsPreviewSchema, ReviewRoundSchema } from '@/api/client';
import { queryKeys } from '@/api/queryKeys';
import { derivePairsFromRecordIds, isHoldoutRound, useReviewStore, type CandidatePair } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import {
  countCompletedPairs,
  decidedIdxByRound,
  extractModelF1,
  normalizeModelVer,
  priorLabeledByRound,
  resumedIdxByRound,
  resumeKey,
  toId,
  type ActiveRoundData,
  type ModelsPayload,
  type ReviewRoundItem,
} from './reviewHelpers';

export function useReviewRoundLoader(
  client: ApiClient | null,
  resumedIdxRef: React.MutableRefObject<number>,
  priorLabeledRef: React.MutableRefObject<number | null>,
  decidedIdxRef: React.MutableRefObject<ReadonlySet<number> | null>,
) {
  const qc = useContext(QueryClientContext), currentProjectId = useUIStore((s) => s.currentProjectId);
  const prevProj = useRef(currentProjectId), mountedRef = useRef(true), startingRoundRef = useRef(false);
  const startSeqRef = useRef(0), loadSeqRef = useRef(0), preferredRoundIdRef = useRef<string | null>(null), preferHoldoutRef = useRef(false);
  const [roundsError, setRoundsError] = useState<string | null>(null), [refreshKey, setRefreshKey] = useState(0), [activeRoundData, setActiveRoundData] = useState<ActiveRoundData | null>(null);
  const [roundsList, setRoundsList] = useState<ReviewRoundSchema[]>([]), [isStartingRound, setIsStartingRound] = useState(false), [truthCol, setTruthCol] = useState<string | null | undefined>(undefined);

  useEffect(() => {
    mountedRef.current = true;
    const unsub = useUIStore.subscribe((s, p) => {
      if (s.currentProjectId !== p.currentProjectId) {
        startSeqRef.current += 1; loadSeqRef.current += 1; preferredRoundIdRef.current = null; preferHoldoutRef.current = false;
        startingRoundRef.current = false; setIsStartingRound(false);
      }
    });
    return () => { mountedRef.current = false; startSeqRef.current += 1; loadSeqRef.current += 1; unsub(); };
  }, []);

  useEffect(() => {
    if (prevProj.current !== currentProjectId) {
      const oldKey = resumeKey(prevProj.current, useReviewStore.getState().activeRoundId);
      resumedIdxByRound.delete(oldKey); priorLabeledByRound.delete(oldKey); decidedIdxByRound.delete(oldKey); prevProj.current = currentProjectId;
      preferredRoundIdRef.current = null; preferHoldoutRef.current = false;
      resumedIdxRef.current = 0; priorLabeledRef.current = null; decidedIdxRef.current = null; startingRoundRef.current = false; setIsStartingRound(false);
      useReviewStore.getState().resetReviewStore(); setActiveRoundData(null); setRoundsList([]); setRoundsError(null); setTruthCol(undefined);
    }
  }, [currentProjectId, resumedIdxRef, priorLabeledRef, decidedIdxRef]);

  const triggerRefresh = useCallback(() => setRefreshKey((k) => k + 1), []);
  const selectRound = useCallback((roundId: string | null, preferHoldout = false) => {
    preferredRoundIdRef.current = roundId; preferHoldoutRef.current = preferHoldout;
    resumedIdxRef.current = 0; priorLabeledRef.current = null; decidedIdxRef.current = null;
    useReviewStore.getState().resetReviewStore(); setRefreshKey((k) => k + 1);
  }, [resumedIdxRef, priorLabeledRef, decidedIdxRef]);

  const handleStartRound = useCallback(async () => {
    if (!client || !mountedRef.current || startingRoundRef.current) return;
    const seq = ++startSeqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current || seq !== startSeqRef.current || useUIStore.getState().currentProjectId !== reqProject;
    startingRoundRef.current = true; setIsStartingRound(true);
    try {
      setRoundsError(null);
      const sets = await client.get<LabelSetSummarySchema[]>('/api/v1/review/label-sets');
      if (isStale()) return;
      let setId = Array.isArray(sets) ? (sets.find((s) => s.kind === 'human') ?? sets.find((s) => !s.kind || (s.kind !== 'holdout' && s.kind !== 'imported')))?.id : undefined;
      if (!setId) {
        const created = await client.post<{ id: string }>('/api/v1/review/label-sets', { name: 'Default Review Set', kind: 'human' });
        if (isStale()) return;
        setId = created.id;
      }
      const createdRound = await client.post<ReviewRoundSchema>('/api/v1/review/rounds', { label_set_id: setId });
      if (isStale()) return;
      preferredRoundIdRef.current = createdRound?.id ?? null; preferHoldoutRef.current = false;
      const prevRoundId = useReviewStore.getState().activeRoundId;
      if (prevRoundId) { const pk = resumeKey(reqProject, prevRoundId); resumedIdxByRound.delete(pk); priorLabeledByRound.delete(pk); decidedIdxByRound.delete(pk); }
      resumedIdxRef.current = 0; priorLabeledRef.current = null; decidedIdxRef.current = null; useReviewStore.getState().resetReviewStore(); setRefreshKey((k) => k + 1);
    } catch (e: unknown) { if (!isStale()) setRoundsError(e instanceof Error ? e.message : String(e)); }
    finally {
      if (seq === startSeqRef.current && useUIStore.getState().currentProjectId === reqProject) { startingRoundRef.current = false; if (mountedRef.current) setIsStartingRound(false); }
    }
  }, [client, resumedIdxRef, priorLabeledRef, decidedIdxRef]);

  useEffect(() => {
    let sub = true;
    const seq = ++loadSeqRef.current, reqProject = currentProjectId;
    const isStale = () => !sub || !mountedRef.current || seq !== loadSeqRef.current || useUIStore.getState().currentProjectId !== reqProject;
    const load = async () => {
      if (!client || isStale()) return;
      try {
        setRoundsError(null);
        const fn = () => client.get<ReviewRoundItem[]>('/api/v1/review/rounds');
        const rounds = qc ? await qc.fetchQuery({ queryKey: [...queryKeys.review.rounds(), currentProjectId] as const, queryFn: fn, staleTime: 0 }) : await fn();
        if (isStale() || !Array.isArray(rounds)) return;
        setRoundsList(rounds);
        const anyInProgressHo = rounds.some((r) => isHoldoutRound(r) && (r.status ?? 'in_progress') === 'in_progress');
        const stBefore = useReviewStore.getState();
        if (stBefore.queueSource === 'bridge' && stBefore.candidatePairs.length > 0 && !preferredRoundIdRef.current && !preferHoldoutRef.current) {
          if (anyInProgressHo && !stBefore.hideScores) useReviewStore.setState({ hideScores: true });
          const humanSetId = !stBefore.activeLabelSetId ? rounds.find((r) => !isHoldoutRound(r) && r.label_set_kind !== 'imported' && r.label_set_id)?.label_set_id : undefined;
          if (humanSetId) useReviewStore.setState({ activeLabelSetId: humanSetId });
          setActiveRoundData(null);
          return;
        }
        if (!rounds.length) { setActiveRoundData(null); return; }
        const pref = preferredRoundIdRef.current ? rounds.find((r) => r.id === preferredRoundIdRef.current) : undefined;
        const nonAborted = rounds.filter((r) => r.status !== 'aborted');
        const hoPref = !pref && preferHoldoutRef.current ? nonAborted.find((r) => isHoldoutRound(r)) : undefined;
        const active = pref ?? hoPref ?? nonAborted.find((r) => r.status === 'in_progress' || r.status === 'ready_to_retrain') ?? nonAborted[0];
        if (!active) { setActiveRoundData(null); return; }
        const activeHoldout = isHoldoutRound(active);
        const rawDelta = active.metrics_delta;
        const nPerBand = typeof rawDelta?.['n_per_band'] === 'number' && rawDelta['n_per_band'] > 0 ? rawDelta['n_per_band'] : undefined;
        const modelInVer = typeof active.model_in_version === 'string' && active.model_in_version ? active.model_in_version : typeof active.model_in_version === 'number' ? String(active.model_in_version) : null;
        const modelOutVer = typeof active.model_out_version === 'string' && active.model_out_version ? active.model_out_version : typeof active.model_out_version === 'number' ? String(active.model_out_version) : null;
        const targetModelVer = modelOutVer ?? modelInVer ?? undefined;
        const rawLabeled = typeof active.labeled_count === 'number' && active.labeled_count >= 0 ? active.labeled_count : null;
        setActiveRoundData((prev) => ({
          id: active.id, is_holdout: activeHoldout, ...(nPerBand !== undefined ? { n_per_band: nPerBand } : {}), round_number: typeof active.round_number === 'number' ? active.round_number : rounds.filter((r) => (r.started_at ?? '') <= (active.started_at ?? '')).length, status: active.status, current_index: active.current_index, labeled_count: rawLabeled,
          model_in_version: modelInVer, model_out_version: modelOutVer, pool_pair_flips: active.pool_pair_flips ?? null, pool_flip_rate: active.pool_flip_rate ?? null,
          current_f1: typeof active.current_f1 === 'number' ? active.current_f1 : (prev && prev.id === active.id && (prev.current_f1 ?? -1) > 0 ? prev.current_f1 : -1), f1_ci95: prev && prev.id === active.id ? prev.f1_ci95 : null, ci_95: prev && prev.id === active.id ? prev.ci_95 : null, threshold_weight_drift: 0,
        }));
        const kParams = activeHoldout ? { ...(targetModelVer ? { model_version: targetModelVer } : {}), evaluation_mode: 'holdout', holdout_round_id: active.id } : (targetModelVer ? { model_version: targetModelVer } : undefined);
        const kKey = activeHoldout ? ([...queryKeys.dashboard.kpis(targetModelVer), currentProjectId, 'holdout', active.id] as const) : ([...queryKeys.dashboard.kpis(targetModelVer), currentProjectId] as const);
        const kFn = () => client.get<DashboardMetricsSchema>('/api/v1/dashboard/kpis', kParams);
        const kPromise = Promise.resolve(qc ? qc.fetchQuery({ queryKey: kKey, queryFn: kFn, staleTime: 0 }) : kFn()).catch(() => null);
        void kPromise.then((k) => {
          if (isStale() || !k) return;
          if ('truth_col' in k) setTruthCol(typeof k.truth_col === 'string' && k.truth_col ? k.truth_col : null);
          if (typeof k.f1 === 'number' && Number.isFinite(k.f1)) {
            const kF1 = k.f1, kCi = typeof k.f1_ci95 === 'number' && Number.isFinite(k.f1_ci95) ? k.f1_ci95 : null, kCi95 = k.ci_95 && typeof k.ci_95.lower === 'number' && typeof k.ci_95.upper === 'number' ? { lower: k.ci_95.lower, upper: k.ci_95.upper } : null;
            setActiveRoundData((p) => (p && p.id === active.id && (kF1 > 0 || (p.current_f1 ?? -1) < 0) ? { ...p, current_f1: kF1, f1_ci95: kCi, ci_95: kCi95 } : p));
          }
        });
        if (modelOutVer && !activeHoldout) {
          const mFn = () => client.get<ModelsPayload>('/api/v1/training/models');
          void Promise.resolve(qc ? qc.fetchQuery({ queryKey: [...queryKeys.training.models(), currentProjectId] as const, queryFn: mFn, staleTime: 0 }) : mFn())
            .then(async (mRes) => {
              if (isStale() || !mRes) return;
              const list = Array.isArray(mRes) ? mRes : (mRes.rows ?? mRes.items ?? []);
              const outM = list.find((m) => m.version != null && normalizeModelVer(m.version) === normalizeModelVer(modelOutVer));
              const effInVer = modelInVer ?? (typeof outM?.parent_version === 'string' && outM.parent_version ? outM.parent_version : null);
              const inM = effInVer ? list.find((m) => m.version != null && normalizeModelVer(m.version) === normalizeModelVer(effInVer)) : undefined;
              const appliedM = list.find((m) => Boolean(m.applied) && m.version != null && normalizeModelVer(m.version) !== normalizeModelVer(modelOutVer));
              const baseTw = (typeof appliedM?.threshold_weight === 'number' && Number.isFinite(appliedM.threshold_weight) ? appliedM.threshold_weight : undefined) ?? (typeof inM?.threshold_weight === 'number' && Number.isFinite(inM.threshold_weight) ? inM.threshold_weight : undefined);
              const drift = typeof outM?.threshold_weight === 'number' && Number.isFinite(outM.threshold_weight) && baseTw !== undefined ? outM.threshold_weight - baseTw : undefined;
              let outF1 = extractModelF1(outM);
              const rawBaseF1 = (outM?.metrics ?? outM?.metrics_json)?.['baseline_f1'];
              const inF1 = (typeof rawBaseF1 === 'number' && Number.isFinite(rawBaseF1) ? rawBaseF1 : undefined) ?? extractModelF1(inM);
              if (outF1 === undefined && inF1 !== undefined) {
                const k = await kPromise;
                if (isStale()) return;
                if (k && typeof k.f1 === 'number' && Number.isFinite(k.f1)) outF1 = k.f1;
              }
              const deltaF1 = outF1 !== undefined && inF1 !== undefined ? outF1 - inF1 : undefined;
              setActiveRoundData((p) => (!p || p.id !== active.id ? p : {
                ...p,
                ...((p.current_f1 ?? -1) <= 0 && outF1 !== undefined ? { current_f1: outF1 } : {}),
                ...(deltaF1 !== undefined ? { delta_f1: deltaF1 } : {}),
                ...(drift !== undefined ? { threshold_weight_drift: drift } : {}),
              }));
            })
            .catch(() => {});
        }
        const { candidatePairs, activeRoundId, activePairIndex } = useReviewStore.getState();
        const rKey = resumeKey(currentProjectId, active.id);
        const savedIdx = resumedIdxByRound.get(rKey), savedPrior = priorLabeledByRound.get(rKey), savedDec = decidedIdxByRound.get(rKey);
        if (savedIdx !== undefined) resumedIdxRef.current = savedIdx;
        if (savedPrior !== undefined) priorLabeledRef.current = savedPrior;
        if (savedDec !== undefined) decidedIdxRef.current = savedDec;
        const rawDecList = (active.metrics_delta as Record<string, unknown> | null | undefined)?.['decided_indices'];
        const rawDec = Array.isArray(rawDecList) ? new Set(rawDecList.filter((x): x is number => typeof x === 'number')) : null;
        if (activeRoundId === active.id && candidatePairs.length > 0) {
          if (rawLabeled !== null || rawDec !== null) {
            const nextPrior = rawLabeled !== null ? Math.max(priorLabeledRef.current ?? 0, Math.min(rawLabeled, candidatePairs.length)) : (priorLabeledRef.current ?? 0);
            if (typeof active.current_index === 'number' && active.current_index > resumedIdxRef.current) { resumedIdxRef.current = Math.min(active.current_index, candidatePairs.length); resumedIdxByRound.set(rKey, resumedIdxRef.current); }
            priorLabeledRef.current = nextPrior; priorLabeledByRound.set(rKey, nextPrior);
            if (rawDec !== null) { decidedIdxRef.current = rawDec; decidedIdxByRound.set(rKey, rawDec); }
            const effDec = rawDec ?? decidedIdxRef.current;
            const moveCur = effDec?.has(activePairIndex) && typeof active.current_index === 'number' ? { activePairIndex: Math.min(active.current_index, candidatePairs.length - 1) } : {};
            useReviewStore.setState({ ...moveCur, labelledCount: countCompletedPairs(candidatePairs, resumedIdxRef.current, nextPrior, effDec) });
          }
          return;
        }
        if (!Array.isArray(active.record_ids) || !active.record_ids.length) return;
        const rawIds = active.record_ids.map(String), pairs: CandidatePair[] = [], nonColon: string[] = [];
        const cfgFn = () => client.get<{ sources?: Array<{ name?: unknown }> }>('/api/v1/projects/config');
        const cfg = rawIds.some((id) => !id.includes(':::') && id.split(':').length > 4) ? await Promise.resolve(qc ? qc.fetchQuery({ queryKey: [...queryKeys.projects.config(currentProjectId ?? undefined)] as const, queryFn: cfgFn }) : cfgFn()).catch(() => null) : null;
        if (isStale()) return;
        const knownSources = Array.isArray(cfg?.sources) ? cfg.sources.map((s) => (typeof s?.name === 'string' ? s.name.trim() : '')).filter(Boolean) : [];
        for (const id of rawIds) { if (id.includes(':')) pairs.push(...derivePairsFromRecordIds([id], knownSources).filter((p) => p.uid_l && p.uid_r)); else nonColon.push(id); }
        if (nonColon.length) {
          try {
            const pr = await client.get<PairsPreviewSchema>('/api/v1/predict/pairs', { limit: 200 });
            if (isStale()) return;
            const set = new Set(nonColon);
            pairs.push(...(pr.rows ?? []).map((r) => {
              const row = r as typeof r & { unique_id_l?: string | number | null | undefined; unique_id_r?: string | number | null | undefined };
              return { uid_l: toId(row.unique_id_l ?? row.join_key_l), uid_r: toId(row.unique_id_r ?? row.join_key_r), src_l: row.source_dataset_l || 'default', src_r: row.source_dataset_r || 'default' };
            }).filter((p) => Boolean(p.uid_l && p.uid_r && (set.has(p.uid_l) || set.has(p.uid_r)))));
          } catch { /* fallback */ }
        }
        if (isStale()) return;
        const rawIdx = typeof active.current_index === 'number' && active.current_index >= 0 ? active.current_index : 0;
        const idx = Math.min(rawIdx, Math.max(0, pairs.length - 1));
        resumedIdxRef.current = Math.min(rawIdx, pairs.length);
        priorLabeledRef.current = rawLabeled !== null ? Math.min(rawLabeled, pairs.length) : null;
        decidedIdxRef.current = rawDec;
        resumedIdxByRound.set(rKey, resumedIdxRef.current); priorLabeledByRound.set(rKey, priorLabeledRef.current); decidedIdxByRound.set(rKey, rawDec);
        if ((activeHoldout || anyInProgressHo) && !useReviewStore.getState().hideScores) useReviewStore.setState({ hideScores: true });
        useReviewStore.getState().setActiveRound(active.id, active.label_set_id, rawIds, activeHoldout ? 'holdout' : 'uncertain', idx, knownSources);
        useReviewStore.getState().setCandidatePairs(pairs, idx);
        useReviewStore.setState({ labelledCount: countCompletedPairs(pairs, resumedIdxRef.current, priorLabeledRef.current, rawDec) });
      } catch (e: unknown) { if (!isStale()) setRoundsError(e instanceof Error ? e.message : String(e)); }
    };
    void load(); return () => { sub = false; loadSeqRef.current += 1; };
  }, [client, qc, refreshKey, currentProjectId, resumedIdxRef, priorLabeledRef, decidedIdxRef]);

  const syncRoundProgress = useCallback((roundId: string | null, currentIndex: number, labeledCount: number) => {
    if (!roundId) return;
    setRoundsList((prev) => prev.map((r) => (r.id === roundId ? { ...r, current_index: currentIndex, labeled_count: labeledCount } : r)));
  }, []);

  return { roundsError, setRoundsError, activeRoundData, roundsList, truthCol, triggerRefresh, selectRound, syncRoundProgress, handleStartRound, isStartingRound };
}
