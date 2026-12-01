import React, { useState, useRef, useEffect, useCallback, useMemo, useContext } from 'react';
import { Alert, Badge, Button, Group, Paper, Stack, Tabs, Text, Title } from '@mantine/core';
import { useHotkeys } from '@mantine/hooks';
import { QueryClientContext } from '@tanstack/react-query';
import { useShallow } from 'zustand/react/shallow';
import { ArrowRight, CheckSquare, Activity, History, AlertCircle, Sparkles, Award, PlusCircle, FileUp } from 'lucide-react';
import { waitForJob, type ApiClient, type DashboardMetricsSchema, type LabelSetSummarySchema, type PairsPreviewSchema, type ReviewRoundSchema } from '@/api/client';
import { queryKeys } from '@/api/queryKeys';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore, derivePairsFromRecordIds, formatTicketRecordId, generatePairKey, isHoldoutRound, isSamePair, resolveRoundStabilization, type CandidatePair } from '@/state/useReviewStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useEngine } from '@/context/EngineContext';
import { markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { SltIframeBridge } from '@/features/review/SltIframeBridge';
import { BridgeInspectionBanner, FocusReviewSplit, FocusShortcutStrip, HoldoutRoundBanner, HoldoutSampleButton, PriorRoundsTable, ReviewActionsBar, ReviewHeaderBar, RoundSummaryCard, useRetrainRound, useReviewTicket } from '@/features/review/ReviewRoundControls';
import type { ValidatedLabelEntry } from '@/features/review/labelValidator';
import { AccuracyDashboard, PairwiseLabelImportModal, WaterfallChartViewer } from '@/features/dashboard/AccuracyDashboard';

type ReviewRoundItem = ReviewRoundSchema & { round_number?: number | undefined; current_f1?: number | undefined };
interface ActiveRoundData { id: string; round_number?: number | undefined; is_holdout?: boolean | undefined; n_per_band?: number | undefined; f1_ci95?: number | null | undefined; ci_95?: { lower: number; upper: number } | null | undefined; status?: string | undefined; current_index?: number | undefined; labeled_count?: number | null | undefined; model_in_version?: string | null | undefined; model_out_version?: string | null | undefined; pool_pair_flips?: number | null | undefined; pool_flip_rate?: number | null | undefined; current_f1?: number | undefined; delta_f1?: number | undefined; threshold_weight_drift?: number | undefined; }
interface ModelSummaryItem { version?: string | number | undefined; parent_version?: string | null | undefined; applied?: boolean | null | undefined; threshold_weight?: number | null | undefined; metrics?: Record<string, unknown> | null | undefined; metrics_json?: Record<string, unknown> | null | undefined; f1?: number | null | undefined; }
type ModelsPayload = ModelSummaryItem[] | { rows?: ModelSummaryItem[] | undefined; items?: ModelSummaryItem[] | undefined };
const toId = (v: unknown): string => (typeof v === 'string' || typeof v === 'number' ? String(v) : '');
const normalizeModelVer = (raw: string | number): string => { const s = String(raw).trim(), m = /^v?0*(\d+)$/i.exec(s); return m?.[1] ?? s.replace(/^v/i, '').toLowerCase(); };
const extractModelF1 = (m: ModelSummaryItem | undefined): number | undefined => {
  if (!m) return undefined;
  const raw = m as Record<string, unknown>, isUnlabelledEm = raw['kind'] === 'em' && !raw['label_count'], metrics = m.metrics ?? m.metrics_json;
  const cm = metrics && typeof metrics.cluster_metrics === 'object' && metrics.cluster_metrics !== null ? (metrics.cluster_metrics as Record<string, unknown>) : undefined;
  for (const v of [metrics?.f1, cm?.f1, m.f1]) if (typeof v === 'number' && Number.isFinite(v) && !(isUnlabelledEm && v === 0)) return v;
  return undefined;
};
const getExistingLabel = (st: ReturnType<typeof useReviewStore.getState>, uL: string, uR: string, sL?: string, sR?: string) => st.labelsByPairKey[generatePairKey(uL, uR, sL, sR)] ?? st.labelsByPairKey[generatePairKey(uR, uL, sR, sL)];
const resumedIdxByRound = new Map<string, number>(), priorLabeledByRound = new Map<string, number | null>(), decidedIdxByRound = new Map<string, ReadonlySet<number> | null>();
const resumeKey = (projectId: string | null | undefined, roundId: string | null | undefined): string => `${projectId ?? ''}:${roundId ?? ''}`;
useUIStore.subscribe((state, prev) => { if (state.currentProjectId !== prev.currentProjectId) { resumedIdxByRound.clear(); priorLabeledByRound.clear(); decidedIdxByRound.clear(); } });
useReviewStore.subscribe((state, prev) => {
  if (prev.activeRoundId && state.activeRoundId !== prev.activeRoundId) { const rk = resumeKey(useUIStore.getState().currentProjectId, prev.activeRoundId); resumedIdxByRound.delete(rk); priorLabeledByRound.delete(rk); decidedIdxByRound.delete(rk); }
});
const countCompletedPairs = (pairs: readonly CandidatePair[], resumedIdx: number, priorLabeled?: number | null, decidedIdx?: ReadonlySet<number> | null): number => {
  const st = useReviewStore.getState();
  if (decidedIdx) return pairs.filter((p, i) => decidedIdx.has(i) || Boolean(getExistingLabel(st, p.uid_l, p.uid_r, p.src_l, p.src_r))).length;
  if (priorLabeled == null) return pairs.filter((p, i) => i < resumedIdx || Boolean(getExistingLabel(st, p.uid_l, p.uid_r, p.src_l, p.src_r))).length;
  let before = 0, after = 0;
  pairs.forEach((p, i) => { if (getExistingLabel(st, p.uid_l, p.uid_r, p.src_l, p.src_r)) { if (i < resumedIdx) before += 1; else after += 1; } });
  return Math.min(pairs.length, Math.max(priorLabeled, Math.min(resumedIdx, Math.min(priorLabeled, resumedIdx) + before)) + after);
};

function useReviewRoundLoader(client: ApiClient | null, resumedIdxRef: React.MutableRefObject<number>, priorLabeledRef: React.MutableRefObject<number | null>, decidedIdxRef: React.MutableRefObject<ReadonlySet<number> | null>) {
  const qc = useContext(QueryClientContext), currentProjectId = useUIStore((s) => s.currentProjectId), prevProj = useRef(currentProjectId), mountedRef = useRef(true), startingRoundRef = useRef(false);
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

export function ReviewView(): React.JSX.Element {
  const { currentTab, setActiveSubStep, isFocusMode, setFocusMode, currentProjectId, pendingAction, projMeta, outputsStatus } = useUIStore(
    useShallow((s) => ({
      currentTab: s.activeSubStep.review || 'queue', setActiveSubStep: s.setActiveSubStep, isFocusMode: s.isFocusMode, setFocusMode: s.setFocusMode,
      currentProjectId: s.currentProjectId, pendingAction: s.pendingAction, projMeta: s.projectMetadata, outputsStatus: s.stageStatuses.outputs.status,
    })),
  );
  const { activeRoundId, activeBridgeId, queueSource, candidatePairs, activePairIndex, labelledCount, hideScores, toggleHideScores } = useReviewStore(
    useShallow((s) => ({
      activeRoundId: s.activeRoundId, activeBridgeId: s.activeBridgeId, queueSource: s.queueSource, candidatePairs: s.candidatePairs,
      activePairIndex: s.activePairIndex, labelledCount: s.labelledCount, hideScores: s.hideScores, toggleHideScores: s.toggleHideScores,
    })),
  );
  const failedCount = useReviewStore((s) => Object.values(s.pendingSubmissions).filter((sub) => sub.status === 'failed').length);
  const hasPendingSubmissions = useReviewStore((s) => Object.keys(s.pendingSubmissions).length > 0);
  const lastSubmissionError = useReviewStore((s) => (s.submissionErrors.length > 0 ? (s.submissionErrors[s.submissionErrors.length - 1]?.error ?? 'Unknown') : null));

  const { client, endpoint, status: engineStatus } = useEngine(), qc = useContext(QueryClientContext), iframeRef = useRef<HTMLIFrameElement | null>(null);
  const mountedRef = useRef(true), autoLabelingRef = useRef(false), applyingRef = useRef(false), applySeqRef = useRef(0), autoLabelSeqRef = useRef(0), queueSeqRef = useRef(0);
  const resumedIdxRef = useRef(resumedIdxByRound.get(resumeKey(currentProjectId, activeRoundId)) ?? 0);
  const priorLabeledRef = useRef<number | null>(priorLabeledByRound.get(resumeKey(currentProjectId, activeRoundId)) ?? null);
  const decidedIdxRef = useRef<ReadonlySet<number> | null>(decidedIdxByRound.get(resumeKey(currentProjectId, activeRoundId)) ?? null);
  const syncRoundRef = useRef<((roundId: string | null, currentIndex: number, labeledCount: number) => void) | null>(null);
  const [allCols, setAllCols] = useState<string[]>([]), [visCols, setVisCols] = useState<string[] | null>(null), [importOpen, setImportOpen] = useState(false), [importKind, setImportKind] = useState<'imported' | 'holdout'>('imported'), [dashDefaultMode, setDashDefaultMode] = useState<'auto' | 'holdout'>('auto'), [isAutoLabeling, setIsAutoLabeling] = useState(false), [isApplying, setIsApplying] = useState(false);

  useEffect(() => {
    mountedRef.current = true;
    const unsub = useUIStore.subscribe((s, p) => {
      if (s.currentProjectId !== p.currentProjectId) {
        applySeqRef.current += 1; autoLabelSeqRef.current += 1; queueSeqRef.current += 1;
        applyingRef.current = false; setIsApplying(false); autoLabelingRef.current = false; setIsAutoLabeling(false);
      }
    });
    return () => { mountedRef.current = false; applySeqRef.current += 1; autoLabelSeqRef.current += 1; queueSeqRef.current += 1; unsub(); };
  }, []);
  useEffect(() => { setAllCols([]); setVisCols(null); setImportKind('imported'); setDashDefaultMode('auto'); autoLabelingRef.current = false; setIsAutoLabeling(false); applyingRef.current = false; setIsApplying(false); }, [currentProjectId]);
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

  const totalPairs = candidatePairs.length, activePair = totalPairs > 0 ? (candidatePairs[activePairIndex] ?? candidatePairs[0] ?? null) : null;
  const activePairKey = activePair ? generatePairKey(activePair.uid_l, activePair.uid_r, activePair.src_l, activePair.src_r) : null;
  const currentDecision = useReviewStore((s) => (!activePair ? null : (getExistingLabel(s, activePair.uid_l, activePair.uid_r, activePair.src_l, activePair.src_r)?.decision ?? null)));
  const activeNote = useReviewStore((s) => (!activePairKey || !activePair ? '' : (s.notesByPairKey[activePairKey] ?? getExistingLabel(s, activePair.uid_l, activePair.uid_r, activePair.src_l, activePair.src_r)?.note ?? '')));
  const handleNoteChange = useCallback((val: string) => {
    if (!activePairKey) return;
    useReviewStore.setState((cur) => {
      const nextNotes = { ...cur.notesByPairKey };
      if (val.length === 0 && !cur.labelsByPairKey[activePairKey]?.note) delete nextNotes[activePairKey];
      else nextNotes[activePairKey] = val.slice(0, 1000);
      return { notesByPairKey: nextNotes };
    });
  }, [activePairKey]);

  const advanceNext = () => { if (!useReviewStore.getState().nextPair()) tryCompleteRound(useReviewStore.getState().activeRoundId); else syncCursor(); };
  const advancePrev = () => { if (useReviewStore.getState().prevPair()) syncCursor(); };
  const { roundsError, setRoundsError, activeRoundData, roundsList, truthCol, triggerRefresh, selectRound, syncRoundProgress, handleStartRound, isStartingRound } = useReviewRoundLoader(client, resumedIdxRef, priorLabeledRef, decidedIdxRef);
  syncRoundRef.current = syncRoundProgress;
  const retrain = useRetrainRound(triggerRefresh);
  const isRetrainJob = useJobStore((s) => Object.values(s.jobs).some((j) => j.kind === 'retrain_round' && (j.status === 'running' || j.status === 'queued')));
  const hasInProgressHoldout = useMemo(() => roundsList.some((r) => isHoldoutRound(r) && (r.status ?? 'in_progress') === 'in_progress'), [roundsList]);
  const isHoldout = Boolean(activeRoundData?.is_holdout) || queueSource === 'holdout';
  const isBlindLocked = isHoldout || hasInProgressHoldout;
  const isBridgeMode = queueSource === 'bridge';
  const blindLockedRef = useRef(isBlindLocked);
  blindLockedRef.current = isBlindLocked;
  const scoresVisible = !isBlindLocked && !hideScores;
  const activeModelVer = activeRoundData?.model_out_version ?? activeRoundData?.model_in_version ?? (projMeta?.activeModelVersion ? `v${String(projMeta.activeModelVersion).replace(/^v/i, '')}` : undefined);
  useEffect(() => { if (isBlindLocked && !hideScores) useReviewStore.setState({ hideScores: true }); }, [isBlindLocked, hideScores]);

  const ticketRecordId = !activePair ? null : (isBridgeMode && activePair.isClusterSynthetic ? (activePair.src_l && activePair.src_l !== 'default' ? `${activePair.src_l}:${activePair.uid_l}` : activePair.uid_l) : formatTicketRecordId(activePair));
  const { iframeUrl, nonce, error: ticketError, refreshTicket } = useReviewTicket({ recordId: ticketRecordId, modelVersion: activeModelVer, roundId: activeRoundId, queueSource: isBridgeMode ? 'bridge' : undefined, bridgeId: isBridgeMode ? activeBridgeId : undefined, scoresVisible, currentProjectId, enabled: (isFocusMode || currentTab === 'queue') && (isBridgeMode || Boolean(roundsError) || !activeRoundId || activeRoundData?.id === activeRoundId) });
  const expectedOrigin = useMemo(() => {
    const base = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
    for (const c of [endpoint?.baseUrl, iframeUrl]) { if (c) try { return new URL(c, base).origin; } catch { /* ignore */ } }
    return base;
  }, [endpoint?.baseUrl, iframeUrl]);

  const persistEntry = useCallback(async (e: ValidatedLabelEntry, ts?: number) => {
    const reqProject = useUIStore.getState().currentProjectId;
    const state = useReviewStore.getState(), holdoutNow = state.queueSource === 'holdout', bridgeNow = state.queueSource === 'bridge', blindNow = holdoutNow || blindLockedRef.current;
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
    } catch (err) { if (useUIStore.getState().currentProjectId === reqProject) useReviewStore.getState().markSubmissionFailed(pk, err instanceof Error ? err.message : String(err), ts); }
  }, [client, engineStatus, qc, activeModelVer]);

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
      const target = ex ? { uid_l: ex.uid_l, src_l: ex.src_l, uid_r: ex.uid_r, src_r: ex.src_r } : (cur.candidatePairs.find((p) => isSamePair(p, row)) ?? { uid_l: row.uid_l, src_l: sL, uid_r: row.uid_r, src_r: sR });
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
  }, [persistEntry, syncCursor, tryCompleteRound, activeRoundData?.labeled_count]);

  useEffect(() => () => { queueSeqRef.current += 1; }, [currentProjectId]);
  useEffect(() => {
    if (!client || useUIStore.getState().pendingAction !== 'queue') return;
    const seq = ++queueSeqRef.current, reqProject = useUIStore.getState().currentProjectId;
    useUIStore.getState().setPendingAction(null);
    void client.get<Array<{ status: string; label_set_kind?: string | null; metrics_delta?: unknown }>>('/api/v1/review/rounds').then((r) => {
      if (!mountedRef.current || seq !== queueSeqRef.current || useUIStore.getState().currentProjectId !== reqProject) return;
      if (!r.some((x) => !isHoldoutRound(x) && (x.status === 'in_progress' || x.status === 'ready_to_retrain'))) void handleStartRound();
    }).catch(() => {});
  }, [client, pendingAction, currentProjectId, handleStartRound]);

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
      try { iframeRef.current.contentWindow.postMessage({ type: 'FUSE.decision', nonce, uid_l: pair.uid_l, uid_r: pair.uid_r, src_l: pair.src_l || 'default', src_r: pair.src_r || 'default', decision: dec, clerical_match_score: normalizedSt.clerical_match_score, scores_visible: isBlindLocked ? false : (normalizedSt.scores_visible ?? !hideScores) }, '*'); } catch { /* ignore */ }
    }
    const persistPromise = persistEntry(normalizedSt, normalizedSt.timestamp);
    if (syncedCount >= totalPairs) useReviewStore.getState().nextPair();
    else advanceNext();
    void persistPromise.then(() => {
      if (mountedRef.current && useUIStore.getState().currentProjectId === reqProject) tryCompleteRound(roundIdAtStart);
    });
  };

  const serverDone = activeRoundData?.labeled_count != null ? activeRoundData.labeled_count >= totalPairs : (activeRoundData?.current_index != null && activeRoundData.current_index >= totalPairs);
  const isFinished = !isBridgeMode && totalPairs > 0 && (activeRoundData?.status === 'ready_to_retrain' || activeRoundData?.status === 'completed' || serverDone || labelledCount >= totalPairs) && !hasPendingSubmissions;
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

  const hotkeysActive = (isFocusMode || currentTab === 'queue') && totalPairs > 0 && !isFinished && !importOpen;
  const hk = (fn: () => void) => () => { if (!hotkeysActive || useUIStore.getState().activeModal !== null) return; fn(); };
  useHotkeys([
    ['m', hk(() => handleDecision('match'))], ['y', hk(() => handleDecision('match'))], ['1', hk(() => handleDecision('match'))],
    ['n', hk(() => handleDecision('non_match'))], ['2', hk(() => handleDecision('non_match'))],
    ['u', hk(() => handleDecision('unsure'))], ['3', hk(() => handleDecision('unsure'))],
    ['ArrowRight', hk(advanceNext)], ['ArrowLeft', hk(advancePrev)], ['Backspace', hk(advancePrev)], ['mod+z', hk(advancePrev)],
    ['b', hk(() => { if (!isBlindLocked) toggleHideScores(); })],
  ]);

  const roundLabel = activeRoundData?.round_number != null ? `Round ${String(activeRoundData.round_number)}` : activeRoundId ? (/^[0-9a-f-]{20,}$/i.test(activeRoundId) ? 'Round 1' : `Round ${activeRoundId}`) : null;
  const targetRoundId = activeRoundId || activeRoundData?.id || null;
  const cleanVer = (activeModelVer ?? '1').replace(/^v/i, '') || '1';
  const isOutApplied = Boolean(activeRoundData?.model_out_version && projMeta?.isModelApplied && projMeta.activeModelVersion != null && normalizeModelVer(projMeta.activeModelVersion) === normalizeModelVer(activeRoundData.model_out_version));
  const hasFreshClusters = Boolean(isOutApplied && projMeta?.hasClusters && outputsStatus !== 'stale');
  const openHoldoutReady = (rid?: string | null) => { selectRound(rid ?? null, true); setActiveSubStep('review', 'queue'); };
  const openHoldoutImport = () => { setImportKind('holdout'); setImportOpen(true); };
  const returnToBridgeQueue = () => { setFocusMode(false); useReviewStore.getState().resetReviewStore(); useUIStore.getState().setActiveStage('outputs', 'incremental'); };
  const { prevPoolFlipRate: prevCompletedFlipRate, convergedFlipRate } = useMemo(
    () => resolveRoundStabilization(roundsList, activeRoundData?.id, activeRoundData?.pool_flip_rate, isHoldout, isBridgeMode),
    [roundsList, activeRoundData?.id, activeRoundData?.pool_flip_rate, isHoldout, isBridgeMode],
  );
  const summaryLabels = Math.max(labelledCount, activeRoundData?.labeled_count ?? 0);
  const summaryEl = (onNext: () => void) => (
    <RoundSummaryCard summary={{ roundNumber: activeRoundData?.round_number ?? 1, modelVersion: cleanVer, labelsAdded: summaryLabels, totalLabels: summaryLabels, poolPairFlips: activeRoundData?.pool_pair_flips ?? 0, poolFlipRate: activeRoundData?.pool_flip_rate ?? null, prevPoolFlipRate: prevCompletedFlipRate, thresholdWeightDrift: activeRoundData?.threshold_weight_drift ?? 0, currentF1: activeRoundData?.current_f1 ?? -1, f1Ci95: activeRoundData?.f1_ci95 ?? null, ci95: activeRoundData?.ci_95 ?? null, ...(activeRoundData?.n_per_band !== undefined ? { nPerBand: activeRoundData.n_per_band } : {}), isRetrained: Boolean(activeRoundData?.model_out_version), ...(activeRoundData?.delta_f1 !== undefined ? { deltaF1: activeRoundData.delta_f1 } : {}) }} isHoldout={isHoldout} roundId={targetRoundId} onImportAnnotations={openHoldoutImport} onRetrain={!isHoldout && targetRoundId ? () => retrain.mutate(targetRoundId) : undefined} isRetraining={retrain.isPending || retrain.isPolling || isRetrainJob} isStartingNext={isStartingRound} isApplying={isApplying} isAlreadyApplied={isOutApplied} hasFreshClusters={hasFreshClusters} onNextRound={onNext} onApplyModel={() => { void handleApplyModel(); }} onViewClusters={() => { setFocusMode(false); useUIStore.getState().setActiveStage('outputs', 'clusters'); }} onFinishReview={() => { setFocusMode(false); setDashDefaultMode(isHoldout ? 'holdout' : 'auto'); setActiveSubStep('review', 'dashboard'); }} />
  );
  const isRoundComplete = Boolean(activeRoundData) && (isFinished || activeRoundData?.status === 'finished' || activeRoundData?.status === 'ready_to_retrain' || activeRoundData?.status === 'completed' || activeRoundData?.status === 'retrained');
  const handleColumnsDiscovered = useCallback((a: string[], v: string[]) => { setAllCols(a); setVisCols((p) => (p !== null ? p.filter((c) => a.includes(c)) : v)); }, []);
  const showQueueControls = isFocusMode || currentTab === 'queue';
  const emptyQueueEl = (
    <Paper withBorder p="xl" className="text-center"><Stack align="center" gap="sm"><Title order={2} size="h3">No pairs in review queue</Title><Text size="xs" c="dimmed" maw={420}>Start a review round, generate a 4-band holdout dataset, or import external pairwise labels.</Text><Group gap="xs" justify="center" wrap="wrap"><Button size="xs" data-testid="start-review-round-btn" loading={isStartingRound} disabled={isStartingRound} leftSection={<PlusCircle size={14} />} onClick={() => { void handleStartRound(); }}>Start Review Round</Button><HoldoutSampleButton onHoldoutReady={openHoldoutReady} onError={setRoundsError} /><Button size="xs" variant="default" data-testid="import-labels-btn" leftSection={<FileUp size={14} />} onClick={() => { setImportKind('imported'); setImportOpen(true); }}>Import External Labels</Button><Button size="xs" variant="default" onClick={() => { setFocusMode(false); useUIStore.getState().setActiveStage('matching', 'predict'); }}>Go to Predict Stage</Button></Group></Stack></Paper>
  );
  const actionsEl = <ReviewActionsBar onMatch={() => handleDecision('match')} onNonMatch={() => handleDecision('non_match')} onUnsure={() => handleDecision('unsure')} onNext={advanceNext} onPrev={advancePrev} canPrev={activePairIndex > 0} canNext={activePairIndex < totalPairs - 1} currentDecision={currentDecision} disabled={Boolean(activePair?.isClusterSynthetic)} />;
  const bannersEl = (
    <>
      {isBridgeMode && <BridgeInspectionBanner bridgeId={activeBridgeId} modelVersion={activeModelVer} scoresVisible={scoresVisible} onReturn={returnToBridgeQueue} />}
      {isHoldout && targetRoundId && <HoldoutRoundBanner roundId={targetRoundId} currentIndex={activeRoundId === targetRoundId ? activePairIndex : activeRoundData?.current_index} onImportAnnotations={openHoldoutImport} onAborted={() => selectRound(null, false)} />}
    </>
  );

  const toggleCol = useCallback((c: string) => setVisCols((p) => { const cur = p ?? allCols; return cur.includes(c) ? cur.filter((x) => x !== c) : [...cur, c]; }), [allCols]);
  const headerInner = (
    <ReviewHeaderBar isFocusMode={isFocusMode} roundLabel={roundLabel} isHoldout={isHoldout} isBridgeMode={isBridgeMode} showQueueControls={showQueueControls} totalPairs={totalPairs} activePairIndex={activePairIndex} allCols={allCols} visCols={visCols} onToggleCol={toggleCol} isBlindLocked={isBlindLocked} hideScores={hideScores} onToggleScores={toggleHideScores} onToggleFocus={() => setFocusMode(!isFocusMode)} onHoldoutReady={openHoldoutReady} onError={setRoundsError} />
  );

  const alertsEl = (
    <>
      {roundsError && <Alert color="orange" icon={<AlertCircle size={16} />} role="alert">Review Rounds Error: {roundsError}</Alert>}
      {(failedCount > 0 || lastSubmissionError !== null) && (
        <Alert color="orange" icon={<AlertCircle size={16} />} role="alert"><Group justify="space-between"><Text size="xs">{failedCount > 0 ? `${failedCount.toLocaleString('en-US')} label submission(s) failed.` : `Label error: ${lastSubmissionError ?? 'Unknown'}`}</Text><Button size="xs" variant="default" onClick={() => { const roundIdAtStart = useReviewStore.getState().activeRoundId; void useReviewStore.getState().retryFailedSubmissions(persistEntry).then(() => tryCompleteRound(roundIdAtStart)); }}>Retry Failed Labels</Button></Group></Alert>
      )}
      {convergedFlipRate != null && !isFinished && (isFocusMode || currentTab !== 'rounds') && (
        <Alert color="blue" icon={<Sparkles size={16} />} role="alert"><Group justify="space-between" wrap="wrap" gap="xs"><Text size="xs"><strong>Model convergence reached:</strong> Pool flip rate is <strong>{(convergedFlipRate * 100).toFixed(2)}%</strong> (&lt; 1.0%) across 2 consecutive rounds.</Text><Group gap="xs"><Button size="xs" data-testid="apply-model-convergence-btn" loading={isApplying} disabled={isApplying} rightSection={<ArrowRight size={13} />} onClick={() => { void handleApplyModel(); }}>Apply &amp; Cluster</Button><Button size="xs" variant="default" disabled={isApplying} onClick={() => { void handleApplyModel(true); }}>Finish &amp; View Clusters</Button></Group></Group></Alert>
      )}
    </>
  );

  if (isFocusMode) {
    const blindTitle = isBlindLocked ? 'Blind holdout quarantine active' : activePair?.isClusterSynthetic ? 'Bridge cluster candidate' : 'Match scores hidden';
    const blindHint = isBlindLocked ? 'Match weights and waterfall charts stay hidden while a 4-band holdout dataset is in progress.' : activePair?.isClusterSynthetic ? 'Use the bridge resolution controls above to merge, attach, or split this record.' : 'Scores start hidden to reduce anchoring bias. Press B or toggle Blind Mode to inspect the waterfall.';
    const sltFocusEl = <SltIframeBridge className="h-full min-h-0 flex-1" ticketUrl={iframeUrl} ticketNonce={nonce} ticketError={ticketError} expectedOrigin={expectedOrigin} iframeRef={iframeRef} scoresVisible={scoresVisible} visibleColumns={visCols} activePair={activePair} onRetryTicket={() => { void refreshTicket(); }} onLabelsValidated={handleIframeLabels} onColumnsDiscovered={handleColumnsDiscovered} />;
    const wfFocusEl = scoresVisible && activePair && !activePair.isClusterSynthetic ? <WaterfallChartViewer uid_l={activePair.uid_l} uid_r={activePair.uid_r} {...(activePair.src_l ? { src_l: activePair.src_l } : {})} {...(activePair.src_r ? { src_r: activePair.src_r } : {})} height={170} /> : null;
    return (
      <div className="fixed inset-0 z-40 h-screen w-screen overflow-hidden flex flex-col bg-background">
        <div className="min-h-14 shrink-0 border-b border-border bg-card px-4 py-2 flex items-center">{headerInner}</div>
        <div className="flex-1 min-h-0 flex flex-col gap-2 px-4 py-3 overflow-hidden">
          {alertsEl}
          {bannersEl}
          {totalPairs === 0 ? <div className="flex-1 min-h-0 flex items-center justify-center">{emptyQueueEl}</div> : isFinished ? <div className="flex-1 min-h-0 overflow-y-auto">{summaryEl(() => { void handleStartRound(); })}</div> : (
            <FocusReviewSplit leftPane={sltFocusEl} waterfallSlot={wfFocusEl} blindTitle={blindTitle} blindHint={blindHint} noteValue={activeNote} noteDisabled={Boolean(activePair?.isClusterSynthetic)} onNoteChange={handleNoteChange} actionsSlot={actionsEl} />
          )}
        </div>
        <FocusShortcutStrip />
        <PairwiseLabelImportModal open={importOpen} onClose={() => setImportOpen(false)} client={client} defaultKind={isHoldout ? 'holdout' : importKind} roundId={isHoldout ? targetRoundId : null} onSuccess={triggerRefresh} />
      </div>
    );
  }

  return (
    <div className="space-y-4 flex flex-col min-h-[calc(100vh-160px)]">
      <Paper withBorder p="sm" radius="md">{headerInner}</Paper>
      {alertsEl}
      <Tabs keepMounted={false} value={currentTab} onChange={(v) => { if (v) setActiveSubStep('review', v); }}>
        <Tabs.List><Tabs.Tab value="queue" leftSection={<CheckSquare size={14} />}>Interactive Queue</Tabs.Tab><Tabs.Tab value="rounds" leftSection={<History size={14} />}>Review Rounds</Tabs.Tab><Tabs.Tab value="dashboard" leftSection={<Activity size={14} />}>Accuracy Dashboard</Tabs.Tab></Tabs.List>
        <Tabs.Panel value="queue" pt="sm">
          {totalPairs === 0 ? emptyQueueEl : isFinished ? summaryEl(() => { void handleStartRound(); }) : (
            <Stack gap="sm">
              {bannersEl}
              {activeRoundId && truthCol !== null && <Paper withBorder p="xs"><Group justify="space-between" wrap="wrap" gap="xs"><Group gap="xs"><Award size={14} /><Text size="xs">Simulate oracle clerical review from ground-truth <code>{truthCol || 'cluster'}</code>:</Text></Group><Button size="xs" variant="default" data-testid="auto-label-round-btn" loading={isAutoLabeling} disabled={isAutoLabeling} onClick={handleAutoLabel}>Auto-Label Round (Answer Key)</Button></Group></Paper>}
              <SltIframeBridge className="h-[340px]" ticketUrl={iframeUrl} ticketNonce={nonce} ticketError={ticketError} expectedOrigin={expectedOrigin} iframeRef={iframeRef} scoresVisible={scoresVisible} visibleColumns={visCols} activePair={activePair} onRetryTicket={() => { void refreshTicket(); }} onLabelsValidated={handleIframeLabels} onColumnsDiscovered={handleColumnsDiscovered} />
              {scoresVisible && activePair && !activePair.isClusterSynthetic && <Paper withBorder p="sm"><WaterfallChartViewer uid_l={activePair.uid_l} uid_r={activePair.uid_r} {...(activePair.src_l ? { src_l: activePair.src_l } : {})} {...(activePair.src_r ? { src_r: activePair.src_r } : {})} height={190} /></Paper>}
              {actionsEl}
            </Stack>
          )}
        </Tabs.Panel>
        <Tabs.Panel value="rounds" pt="sm">
          <Stack gap="md">
            {isRoundComplete ? summaryEl(() => { void handleStartRound(); setActiveSubStep('review', 'queue'); }) : !activeRoundData ? (
              <Paper withBorder p="md" radius="md"><Group justify="space-between" wrap="wrap" gap="sm"><div><Text fw={700} size="sm">{roundsList.length === 0 ? 'No Review Rounds Yet' : 'No active review round'}</Text><Text size="xs" c="dimmed">Start an active-learning review round or generate a 4-band holdout dataset.</Text></div><Group gap="xs"><HoldoutSampleButton onHoldoutReady={openHoldoutReady} onError={setRoundsError} /><Button size="xs" loading={isStartingRound} disabled={isStartingRound} leftSection={<PlusCircle size={14} />} onClick={() => { void handleStartRound(); setActiveSubStep('review', 'queue'); }}>Start Review Round</Button></Group></Group></Paper>
            ) : (
              <Paper withBorder p="md" radius="md"><Group justify="space-between" wrap="wrap" gap="sm"><div><Group gap="xs"><Text fw={700} size="sm">Review Round {activeRoundData?.round_number ?? 1} In Progress</Text><Badge size="xs" color="blue">{activeRoundData?.status ?? 'in_progress'}</Badge>{isHoldout && <Badge size="xs" color="grape" variant="light">Holdout Dataset</Badge>}</Group><Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">{totalPairs > 0 ? `${labelledCount.toLocaleString('en-US')} of ${totalPairs.toLocaleString('en-US')} pairs labeled` : 'Resume labeling in the Interactive Queue'}</Text></div><Group gap="xs"><Button size="xs" rightSection={<ArrowRight size={14} />} onClick={() => setActiveSubStep('review', 'queue')}>Resume Review Queue</Button></Group></Group></Paper>
            )}
            {roundsList.length > 0 && <PriorRoundsTable roundsList={roundsList} activeRoundId={activeRoundData?.id} onSelectRound={(id, ho) => { selectRound(id, ho); setActiveSubStep('review', 'queue'); }} onHoldoutReady={openHoldoutReady} onError={setRoundsError} />}
          </Stack>
        </Tabs.Panel>
        <Tabs.Panel value="dashboard" pt="sm"><AccuracyDashboard defaultEvalMode={dashDefaultMode} /></Tabs.Panel>
      </Tabs>
      <PairwiseLabelImportModal open={importOpen} onClose={() => setImportOpen(false)} client={client} defaultKind={isHoldout ? 'holdout' : importKind} roundId={isHoldout ? targetRoundId : null} onSuccess={triggerRefresh} />
    </div>
  );
}
