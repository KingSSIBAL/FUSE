import { useState, useMemo, useCallback, useEffect, useRef } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { unwrap, type ApiClient } from '@/api/client';
import {
  getDashboardKpisApiV1DashboardKpisGet,
  getProjectConfigApiV1ProjectsConfigGet,
  updateSourceTruthColumnApiV1SourcesTruthColumnPut,
} from '@/api/generated/endpoints';
import type { DashboardKpisResponse } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useUIStore } from '@/state/useUIStore';
import { formatProb } from '@/lib/format';
import { showToast } from '@/lib/toast';

export type EvalDatasetMode = 'auto' | 'holdout' | 'training';

export interface CiBounds {
  lower: number;
  upper: number;
  half_width?: number | undefined;
}

export interface OasisRawMetrics {
  precision?: number;
  recall?: number;
  f1?: number;
  tp?: number;
  fp?: number;
  fn?: number;
  total_matches?: number;
  sample_size?: number;
  population_size?: number;
}

export interface ConfigSourceMeta {
  name: string;
  columns: string[];
  truthCol: string | null;
}

const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : 0);
const finOpt = (v: number | null | undefined): number | null =>
  typeof v === 'number' && Number.isFinite(v) ? v : null;
const parseCi = (raw: CiBounds | null | undefined): CiBounds | null =>
  raw && Number.isFinite(raw.lower) && Number.isFinite(raw.upper)
    ? { lower: raw.lower, upper: raw.upper }
    : null;

const parseOasis = (raw: OasisRawMetrics | null | undefined) =>
  raw && typeof raw.f1 === 'number' && Number.isFinite(raw.f1)
    ? {
        precision: num(raw.precision),
        recall: num(raw.recall),
        f1: num(raw.f1),
        tp: num(raw.tp),
        fp: num(raw.fp),
        fn: num(raw.fn),
        totalMatches: num(raw.total_matches),
        sampleSize: num(raw.sample_size),
        populationSize: num(raw.population_size),
      }
    : null;

export const fmtCiRange = (ci: CiBounds): string =>
  `[${Math.max(0, ci.lower).toFixed(3)}, ${Math.min(1, ci.upper).toFixed(3)}]`;

export const fmt = (ok: boolean, v: number | undefined): string => (ok ? formatProb(v) : '—');

export function formatF1Ci95(f1: number, hw: number | null, ci95: CiBounds | null): string {
  if (hw == null) return ci95 ? `${fmtCiRange(ci95)} (approx. 95% CI)` : '';
  if (f1 - hw < 0 || f1 + hw > 1) {
    return `${fmtCiRange(ci95 ?? { lower: f1 - hw, upper: f1 + hw })} (approx. 95% CI)`;
  }
  return `±${formatProb(hw)} (approx. 95% CI)`;
}

export function useAccuracyKPIs(client: ApiClient | null, evalMode: EvalDatasetMode) {
  const qc = useQueryClient();
  const [overrideCol, setOverrideCol] = useState<{ proj: string | null; src: string; col: string } | null>(null);
  const [isSavingTruth, setIsSavingTruth] = useState(false);
  const truthSeqRef = useRef(0);

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    truthSeqRef.current += 1;
    setIsSavingTruth(false);
  });
  useEffect(() => () => { truthSeqRef.current += 1; }, []);

  const [srcSel, setSrcSel] = useState<{ proj: string | null; src: string }>({ proj: selectedProject, src: '__all__' });
  const activeVer = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const verStr = activeVer != null ? String(activeVer) : undefined;
  const { data: res, error: qErr, refetch } = useQuery({
    queryKey:
      evalMode === 'auto'
        ? [...queryKeys.dashboard.kpis(verStr), selectedProject]
        : [...queryKeys.dashboard.kpis(verStr), selectedProject, evalMode],
    queryFn: async () => {
      if (!client) return null;
      const params = {
        ...(verStr ? { model_version: verStr } : {}),
        ...(evalMode !== 'auto' ? { evaluation_mode: evalMode } : {}),
      };
      return unwrap(
        await getDashboardKpisApiV1DashboardKpisGet(Object.keys(params).length > 0 ? params : undefined, { client }),
      );
    },
    enabled: Boolean(client),
  });
  const { data: cfgSources = [] } = useQuery({
    queryKey: [...queryKeys.projects.config(selectedProject ?? undefined), 'truth-sources'],
    queryFn: async (): Promise<ConfigSourceMeta[]> => {
      if (!client) return [];
      try {
        const cfg = unwrap(await getProjectConfigApiV1ProjectsConfigGet({ client }));
        return Array.isArray(cfg?.sources)
          ? cfg.sources
              .filter((s) => Boolean(s?.name))
              .map((s) => ({
                name: String(s.name),
                columns: Array.isArray(s.columns) ? s.columns.filter((c): c is string => typeof c === 'string') : [],
                truthCol: s.truth_col === '__none__' ? '' : typeof s.truth_col === 'string' ? s.truth_col : null,
              }))
          : [];
      } catch {
        return [];
      }
    },
    enabled: Boolean(client),
    retry: false,
  });

  const metrics = useMemo(() => {
    if (!res) return null;
    const dist =
      res.clusters_distribution && typeof res.clusters_distribution === 'object'
        ? (res.clusters_distribution as Record<string, unknown>)
        : {};
    return {
      pairwisePrecision: num(res.precision),
      pairwiseRecall: num(res.recall),
      pairwiseF1: num(res.f1),
      pairwiseF05: num(res.f0_5),
      pairwiseF2: num(res.f2),
      f1Ci95: typeof res.f1_ci95 === 'number' && Number.isFinite(res.f1_ci95) ? res.f1_ci95 : null,
      ci95: parseCi(res.ci_95),
      f1ManskiLower: finOpt(res.f1_manski_lower),
      f1ManskiUpper: finOpt(res.f1_manski_upper),
      precisionCi95: parseCi(res.precision_ci_95),
      recallCi95: parseCi(res.recall_ci_95),
      evaluationSource: typeof res.evaluation_source === 'string' ? res.evaluation_source : null,
      effectiveSampleSize:
        typeof res.effective_sample_size === 'number' && Number.isFinite(res.effective_sample_size)
          ? res.effective_sample_size
          : null,
      responseRate:
        typeof res.response_rate === 'number' && Number.isFinite(res.response_rate) ? res.response_rate : null,
      nUnsure: typeof res.n_unsure === 'number' && Number.isFinite(res.n_unsure) ? res.n_unsure : 0,
      holdoutStale: Boolean(res.holdout_stale),
      holdoutStaleReason:
        typeof res.holdout_stale_reason === 'string' && res.holdout_stale_reason.trim()
          ? res.holdout_stale_reason
          : null,
      hasHoldoutRound:
        Array.isArray(res.round_history) &&
        res.round_history.some(
          (r) =>
            Boolean(r?.is_holdout) &&
            r?.status !== 'aborted' &&
            (r?.labeled_count == null || r.labeled_count > 0),
        ),
      mcc: num(res.mcc),
      prAuc: num(res.pr_auc),
      b3Precision: num(res.b3_precision),
      b3Recall: num(res.b3_recall),
      b3F1: num(res.b3_f1),
      totalClusters: num(res.clusters_count),
      totalSingletons: num(dist['1']),
      labelsCount: num(res.labels_count),
      truthCol: typeof res.truth_col === 'string' ? res.truth_col : '',
      sourceName: typeof res.source_name === 'string' ? res.source_name : 'default',
      sourceColumns: Array.isArray(res.source_columns)
        ? res.source_columns.filter((c): c is string => typeof c === 'string')
        : [],
      oasisMetrics: parseOasis(
        (res as DashboardKpisResponse & { oasis_metrics?: OasisRawMetrics | null }).oasis_metrics,
      ),
    };
  }, [res]);

  const multiSource = cfgSources.length >= 2;
  const validSrcNames = cfgSources.map((s) => s.name);
  const targetSrc = multiSource
    ? srcSel.proj === selectedProject && (srcSel.src === '__all__' || validSrcNames.includes(srcSel.src))
      ? srcSel.src
      : '__all__'
    : cfgSources[0]?.name || metrics?.sourceName || 'default';
  const setTargetSrc = (nextSrc: string) => {
    truthSeqRef.current += 1;
    setIsSavingTruth(false);
    setSrcSel({ proj: selectedProject, src: nextSrc });
    setOverrideCol(null);
  };

  const availColumns = useMemo(() => {
    if (!multiSource) return cfgSources[0]?.columns.length ? cfgSources[0].columns : (metrics?.sourceColumns ?? []);
    if (targetSrc === '__all__') {
      const merged = Array.from(new Set(cfgSources.flatMap((s) => s.columns)));
      return merged.length > 0 ? merged : (metrics?.sourceColumns ?? []);
    }
    const found = cfgSources.find((s) => s.name === targetSrc);
    return found && found.columns.length > 0 ? found.columns : (metrics?.sourceColumns ?? []);
  }, [cfgSources, metrics?.sourceColumns, multiSource, targetSrc]);

  const cfgTruthCol: string | null = multiSource
    ? targetSrc === '__all__'
      ? (cfgSources.find((s) => Boolean(s.truthCol))?.truthCol ??
        (cfgSources.some((s) => s.truthCol === '') ? '' : null))
      : (cfgSources.find((s) => s.name === targetSrc)?.truthCol ?? null)
    : (cfgSources[0]?.truthCol ?? null);
  const activeOverride =
    overrideCol && overrideCol.proj === selectedProject && overrideCol.src === targetSrc ? overrideCol.col : null;
  const loadKpis = useCallback(() => { void refetch(); }, [refetch]);

  const handleTruthColChange = async (newCol: string) => {
    const isProjectStale = captureGuard();
    const reqProject = selectedProject;
    const prev = overrideCol;
    const seq = ++truthSeqRef.current;
    const isStale = () => isProjectStale() || truthSeqRef.current !== seq;
    setOverrideCol({ proj: reqProject, src: targetSrc, col: newCol });
    if (!client) return;
    const targets =
      multiSource && targetSrc === '__all__'
        ? !newCol
          ? cfgSources.map((s) => s.name)
          : cfgSources
              .filter(
                (s) => s.columns.length === 0 || s.columns.some((c) => c.toLowerCase() === newCol.toLowerCase()),
              )
              .map((s) => s.name)
        : [targetSrc];
    const finalTargets = targets.length > 0 ? targets : [cfgSources[0]?.name || metrics?.sourceName || 'default'];
    setIsSavingTruth(true);
    try {
      for (const sn of finalTargets) {
        await updateSourceTruthColumnApiV1SourcesTruthColumnPut(
          { source_name: sn, truth_col: newCol || null },
          { client },
        );
        if (isStale()) return;
      }
      showToast.success(newCol ? `Ground-truth column set to '${newCol}'.` : 'Ground-truth column cleared.');
      void qc.invalidateQueries({ queryKey: queryKeys.dashboard.all });
      void qc.invalidateQueries({ queryKey: queryKeys.charts.all });
      void qc.invalidateQueries({ queryKey: queryKeys.projects.config(reqProject ?? undefined) });
    } catch (e: unknown) {
      if (isStale()) return;
      setOverrideCol(prev);
      showToast.problem('Failed to update truth column', e);
    } finally {
      if (!isStale()) setIsSavingTruth(false);
    }
  };

  return {
    metrics,
    error: qErr ? (qErr instanceof Error ? qErr.message : String(qErr)) : null,
    selectedTruthCol: activeOverride ?? cfgTruthCol ?? (metrics?.truthCol || ''),
    availColumns,
    cfgSources,
    targetSrc,
    setTargetSrc,
    loadKpis,
    handleTruthColChange,
    isSavingTruth,
  };
}
