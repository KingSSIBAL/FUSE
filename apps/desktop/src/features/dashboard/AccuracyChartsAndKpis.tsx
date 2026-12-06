/* eslint-disable react-refresh/only-export-components */
import React, { useState, useMemo, useCallback, useEffect, useRef } from 'react';
import { SimpleGrid } from '@mantine/core';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import type { VisualizationSpec } from 'vega-embed';
import { Activity } from 'lucide-react';
import { unwrap, type ApiClient } from '@/api/client';
import {
  getChartSpecApiV1ChartsKindGet,
  getDashboardCurvesApiV1DashboardCurvesGet,
  getDashboardKpisApiV1DashboardKpisGet,
  getProjectConfigApiV1ProjectsConfigGet,
  listModelsApiV1TrainingModelsGet,
  updateSourceTruthColumnApiV1SourcesTruthColumnPut,
} from '@/api/generated/endpoints';
import type { DashboardKpisResponse } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { VegaChart } from '@/charts/VegaChart';
import { hasVegaSpecData, OKABE_ITO_PALETTE } from '@/charts/fuseVegaTheme';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useUIStore } from '@/state/useUIStore';
import { formatProb, formatWeight, normalizeModelVer } from '@/lib/format';
import { showToast } from '@/lib/toast';

export type EvalDatasetMode = 'auto' | 'holdout' | 'training';

export interface CiBounds { lower: number; upper: number; half_width?: number | undefined; }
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

const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : 0);
const finOpt = (v: number |
  null |
  undefined): number |
  null => (typeof v === 'number' &&
    Number.isFinite(v)
    ? v
    : null);
const parseCi = (raw: CiBounds |
  null |
  undefined): CiBounds |
  null => (raw &&
    Number.isFinite(raw.lower) &&
    Number.isFinite(raw.upper)
    ? {
      lower: raw.lower,
      upper: raw.upper
    }
    : null);
const parseOasis = (raw: OasisRawMetrics | null | undefined) => (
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
    : null
);
export const fmtCiRange = (ci: CiBounds): string => `[${Math.max(
  0,
  ci.lower
).toFixed(3)}, ${Math.min(
  1,
  ci.upper
).toFixed(3)}]`;
export const fmt = (ok: boolean, v: number | undefined): string => (ok ? formatProb(v) : '—');
const normModelKey = (v: unknown): string => (typeof v === 'string' ||
  typeof v === 'number'
  ? normalizeModelVer(v)
  : '');
export function formatF1Ci95(f1: number, hw: number | null, ci95: CiBounds | null): string {
  if (hw == null) return ci95 ? `${fmtCiRange(ci95)} (approx. 95% CI)` : '';
  if (f1 - hw < 0 || f1 + hw > 1) return `${fmtCiRange(ci95 ?? { lower: f1 - hw, upper: f1 + hw })} (approx. 95% CI)`;
  return `±${formatProb(hw)} (approx. 95% CI)`;
}

function buildCurveSpec(
  points: Array<{
    x: number;
    y: number;
    threshold?: number |
    null
  }>,
  xTitle: string,
  yTitle: string,
  color: string,
  clampXDomain = true
): VisualizationSpec {
  return {
    width: 'container',
    autosize: { type: 'fit', contains: 'padding' },
    data: { values: points.map((p) => ({ x: p.x, y: p.y, threshold: p.threshold ?? null })) },
    mark: { type: 'line', point: true, strokeWidth: 2, color },
    encoding: {
      x: { field: 'x', type: 'quantitative', title: xTitle, ...(clampXDomain ? { scale: { domain: [0, 1] } } : {}) },
      y: { field: 'y', type: 'quantitative', title: yTitle, scale: { domain: [0, 1] } },
      tooltip: [
        { field: 'x', type: 'quantitative', title: xTitle, format: '.3f' },
        { field: 'y', type: 'quantitative', title: yTitle, format: '.3f' },
        { field: 'threshold', type: 'quantitative', title: 'Threshold Weight', format: '.2f' },
      ],
    },
  };
}

function styleBarMark(mark: unknown, barOnly = false): unknown {
  if (typeof mark === 'string') return !barOnly || mark === 'bar' ? { type: mark, color: OKABE_ITO_PALETTE[0] } : mark;
  if (typeof mark === 'object' && mark !== null) {
    const m = mark as Record<string, unknown>;
    if ((!barOnly || m.type === 'bar') && !m.color && !m.fill) return { ...m, color: OKABE_ITO_PALETTE[0] };
  }
  return mark;
}

function enhanceHistogramSpec(rawSpec: Record<string, unknown>, threshold?: number): Record<string, unknown> {
  const base: Record<string, unknown> = {
    ...rawSpec,
    width: 'container',
    autosize: {
      type: 'fit',
      contains: 'padding'
    }
  };
  if (threshold === undefined || !Number.isFinite(threshold)) return base;
  const rule: Record<string, unknown> = {
    data: { values: [{ threshold }] },
    mark: {
      type: 'rule',
      color: '#94A3B8',
      strokeWidth: 2,
      strokeDash: [
        4,
        4
      ]
    },
    encoding: {
      x: {
        field: 'threshold',
        type: 'quantitative'
      },
      tooltip: [{
        field: 'threshold',
        type: 'quantitative',
        title: 'Decision Threshold',
        format: '.1f'
      }]
    }
  };
  if (Array.isArray(base.layer)) {
    const { encoding: shared, layer: raw, ...rest } = base;
    const sh = typeof shared === 'object' && shared !== null ? (shared as Record<string, unknown>) : undefined;
    return {
      ...rest,
      layer: [
        ...(raw as unknown[]).map((sub) => {
          if (typeof sub !== 'object' ||
            sub === null)
            return sub;
          const s = sub as Record<string, unknown>,
            se = typeof s.encoding === 'object' &&
              s.encoding !== null
              ? (s.encoding as Record<string, unknown>)
              : undefined;
          return {
            ...s,
            ...(s.mark !== undefined
              ? {
                mark: styleBarMark(
                  s.mark,
                  true
                )
              }
              : {}),
            ...(sh
              ? {
                encoding: {
                  ...sh,
                  ...(se ??
                    {})
                }
              }
              : {})
          };
        }),
        rule
      ]
    };
  }
  if (base.mark === undefined || base.encoding === undefined) return base;
  const { mark, encoding, params, ...rest } = base;
  return {
    ...rest,
    layer: [
      {
        mark: styleBarMark(mark),
        encoding,
        ...(params !== undefined
          ? { params }
          : {})
      },
      rule
    ]
  };
}

export function ScoreDistributionChart({
  threshold,
  height = 240
}: {
  threshold?: number |
  undefined;
  height?: number |
  undefined
}): React.JSX.Element {
  const { client } = useEngine(), selectedProject = useUIStore((s) => s.selectedProject);
  const activeVer = useUIStore((s) => s.projectMetadata?.activeModelVersion),
    storedThreshold = useUIStore((s) => s.projectMetadata?.decisionThreshold);
  const modelKey = activeVer != null ? String(activeVer) : undefined;

  const { data: chartRes } = useQuery({
    queryKey: queryKeys.charts.spec(
      'match_weights_histogram',
      {
        project: selectedProject ??
          undefined,
        modelVersion: modelKey
      }
    ),
    queryFn: async () => {
      if (!client)
        return null;
      try {
        return unwrap(await getChartSpecApiV1ChartsKindGet(
          'match_weights_histogram',
          modelKey
            ? { model_version: modelKey }
            : undefined,
          { client }
        ));
      } catch {
        return null;
      }
    },
    enabled: Boolean(client), retry: false,
  });
  const { data: modelThreshold } = useQuery({
    queryKey: [...queryKeys.training.models(), selectedProject, modelKey ?? 'active'],
    queryFn: async () => {
      if (!client) return null;
      try {
        const res = unwrap(await listModelsApiV1TrainingModelsGet(
          undefined,
          { client }
        )) as {
          rows?: Array<{
            version?: string |
            number |
            null;
            applied?: boolean;
            threshold_weight?: number |
            null
          }>
        } |
          Array<{
            version?: string |
            number |
            null;
            applied?: boolean;
            threshold_weight?: number |
            null
          }>;
        const list = Array.isArray(res) ? res : (res?.rows ?? []);
        const target = (modelKey
          ? list.find((m) => normModelKey(m.version) === normModelKey(modelKey))
          : undefined) ??
          list.find((m) => m.applied) ??
          list[0];
        const tw = target?.threshold_weight;
        return typeof tw === 'number' && Number.isFinite(tw) ? tw : null;
      } catch { return null; }
    },
    enabled: Boolean(client) && threshold === undefined && storedThreshold === undefined, retry: false,
  });

  const rawEff = threshold ?? storedThreshold ?? modelThreshold;
  const eff = typeof rawEff === 'number' && Number.isFinite(rawEff) ? rawEff : undefined;
  const histogramSpec = useMemo(
    () => (chartRes?.spec && hasVegaSpecData(chartRes.spec) ? enhanceHistogramSpec(chartRes.spec, eff) : null),
    [chartRes?.spec, eff],
  );
  if (!histogramSpec) {
    return (
      <div
        role="status"
        aria-label="No scored pairs available"
        className="flex flex-col items-center justify-center p-8 border border-border rounded bg-muted/60 text-muted-foreground text-xs"
        style={{ minHeight: height }}
      >
        <Activity className="w-6 h-6 mb-2 text-subtle" /><span>No scored pairs available. Run predict or scoring to generate distribution histogram.</span>
      </div>
    );
  }
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs px-1">
        <span className="text-muted-foreground font-semibold">Match Weight Distribution</span>
        <span className="font-mono text-primary tabular-nums">Current Threshold: {formatWeight(
          eff,
          true
        )}</span>
      </div>
      <VegaChart spec={histogramSpec} height={height} className="w-full" />
    </div>
  );
}

export function AccuracyCurvesViewer({
  evalMode = 'auto', isHtWeighted = false, height = 240,
}: {
  evalMode?: EvalDatasetMode | undefined;
  isHtWeighted?: boolean | undefined;
  height?: number | undefined;
}): React.JSX.Element {
  const showHt = isHtWeighted;
  const { client } = useEngine(), selectedProject = useUIStore((s) => s.selectedProject);
  const activeVer = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const modelKey = activeVer != null ? String(activeVer) : undefined;
  const qParams = useMemo(() => ({
    ...(modelKey ? { model_version: modelKey } : {}),
    ...(evalMode !== 'auto' ? { evaluation_mode: evalMode } : {}),
  }), [modelKey, evalMode]);

  const { data: curvesBundle, isFetching } = useQuery({
    queryKey: [...queryKeys.charts.spec(
      'accuracy_curves',
      {
        project: selectedProject ??
          undefined,
        modelVersion: modelKey,
        evaluation_mode: evalMode
      }
    )],
    queryFn: async () => {
      if (!client)
        return {
          pr: null as VisualizationSpec |
            null,
          roc: null as VisualizationSpec |
            null,
          threshold: null as VisualizationSpec |
            null
        };
      const req = Object.keys(qParams).length > 0 ? qParams : undefined;
      const dashCurves = await getDashboardCurvesApiV1DashboardCurvesGet(
        req,
        { client }
      ).then(unwrap).catch(() => null);
      const prPts = Array.isArray(dashCurves?.precision_recall) ? dashCurves.precision_recall : [];
      const rocPts = Array.isArray(dashCurves?.roc) ? dashCurves.roc : [];
      const thrPts = Array.isArray(dashCurves?.threshold_selection) ? dashCurves.threshold_selection : [];
      return {
        pr: prPts.length > 0 ? buildCurveSpec(prPts, 'Recall', 'Precision', OKABE_ITO_PALETTE[0] ?? '#0072B2') : null,
        roc: rocPts.length > 0
          ? buildCurveSpec(
            rocPts,
            'False Positive Rate',
            'True Positive Rate',
            OKABE_ITO_PALETTE[1] ??
            '#E69F00'
          )
          : null,
        threshold: thrPts.length > 0
          ? buildCurveSpec(
            thrPts,
            'Threshold Weight',
            'F1 Score',
            OKABE_ITO_PALETTE[2] ??
            '#009E73',
            false
          )
          : null,
      };
    },
    enabled: Boolean(client),
    retry: false,
  });

  if (!isFetching && !curvesBundle?.pr && !curvesBundle?.roc && !curvesBundle?.threshold) {
    return (
      <div
        role="status"
        aria-label="No PR or ROC curves available"
        className="flex flex-col items-center justify-center p-8 border border-border rounded bg-muted/60 text-muted-foreground text-xs"
        style={{ minHeight: height }}
      >
        <Activity className="w-6 h-6 mb-2 text-subtle" />
        <span>
          {evalMode === 'holdout'
            ? 'No holdout annotations available yet. Annotate or import holdout pairs to render HT-weighted precision-recall and ROC estimates.'
            : 'No labeled pairs available to compute Precision-Recall and ROC curves.'}
        </span>
      </div>
    );
  }
  return (
    <SimpleGrid cols={{ base: 1, md: curvesBundle?.threshold ? 3 : 2 }} spacing="sm" data-testid="pr-roc-curves-grid">
      <div className="space-y-1" data-testid="pr-curve-panel">
        <div className="flex items-center justify-between text-xs px-1">
          <span className="text-muted-foreground font-semibold">Precision-Recall Curve</span>
          {showHt &&
            <span className="font-mono text-primary">HT Weighted</span>}
        </div>
        <VegaChart spec={curvesBundle?.pr ?? null} isLoading={isFetching} height={height} className="w-full" />
      </div>
      <div className="space-y-1" data-testid="roc-curve-panel">
        <div className="flex items-center justify-between text-xs px-1">
          <span className="text-muted-foreground font-semibold">ROC Curve</span>
          {showHt &&
            <span className="font-mono text-primary">HT Weighted</span>}
        </div>
        <VegaChart spec={curvesBundle?.roc ?? null} isLoading={isFetching} height={height} className="w-full" />
      </div>
      {curvesBundle?.threshold && (
        <div className="space-y-1" data-testid="threshold-curve-panel">
          <div className="flex items-center justify-between text-xs px-1">
            <span className="text-muted-foreground font-semibold">Threshold Selection (F1 vs Weight)</span>
            {showHt &&
              <span className="font-mono text-primary">HT Weighted</span>}
          </div>
          <VegaChart spec={curvesBundle.threshold} isLoading={isFetching} height={height} className="w-full" />
        </div>
      )}
    </SimpleGrid>
  );
}

export interface ConfigSourceMeta { name: string; columns: string[]; truthCol: string | null; }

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
    queryKey: evalMode === 'auto'
      ? [
        ...queryKeys.dashboard.kpis(verStr),
        selectedProject
      ]
      : [
        ...queryKeys.dashboard.kpis(verStr),
        selectedProject,
        evalMode
      ],
    queryFn: async () => {
      if (!client) return null;
      const params = {
        ...(verStr
          ? { model_version: verStr }
          : {}),
        ...(evalMode !== 'auto'
          ? { evaluation_mode: evalMode }
          : {})
      };
      return unwrap(await getDashboardKpisApiV1DashboardKpisGet(
        Object.keys(params).length > 0
          ? params
          : undefined,
        { client }
      ));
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
          ? cfg.sources.filter((s) => Boolean(s?.name)).map((s) => ({
            name: String(s.name),
            columns: Array.isArray(s.columns) ? s.columns.filter((c): c is string => typeof c === 'string') : [],
            truthCol: s.truth_col === '__none__' ? '' : (typeof s.truth_col === 'string' ? s.truth_col : null),
          }))
          : [];
      } catch { return []; }
    },
    enabled: Boolean(client),
    retry: false,
  });
  const metrics = useMemo(() => {
    if (!res) return null;
    const dist = res.clusters_distribution &&
      typeof res.clusters_distribution === 'object'
      ? (res.clusters_distribution as Record<string, unknown>)
      : {};
    return {
      pairwisePrecision: num(res.precision), pairwiseRecall: num(res.recall), pairwiseF1: num(res.f1), pairwiseF05: num(res.f0_5), pairwiseF2: num(res.f2),
      f1Ci95: typeof res.f1_ci95 === 'number' && Number.isFinite(res.f1_ci95) ? res.f1_ci95 : null,
      ci95: parseCi(res.ci_95),
      f1ManskiLower: finOpt(res.f1_manski_lower),
      f1ManskiUpper: finOpt(res.f1_manski_upper),
      precisionCi95: parseCi(res.precision_ci_95),
      recallCi95: parseCi(res.recall_ci_95),
      evaluationSource: typeof res.evaluation_source === 'string' ? res.evaluation_source : null,
      effectiveSampleSize: typeof res.effective_sample_size === 'number' &&
        Number.isFinite(res.effective_sample_size)
        ? res.effective_sample_size
        : null,
      responseRate: typeof res.response_rate === 'number' &&
        Number.isFinite(res.response_rate)
        ? res.response_rate
        : null,
      nUnsure: typeof res.n_unsure === 'number' && Number.isFinite(res.n_unsure) ? res.n_unsure : 0,
      holdoutStale: Boolean(res.holdout_stale),
      holdoutStaleReason: typeof res.holdout_stale_reason === 'string' &&
        res.holdout_stale_reason.trim()
        ? res.holdout_stale_reason
        : null,
      hasHoldoutRound: Array.isArray(res.round_history) &&
        res.round_history.some((r) => Boolean(r?.is_holdout) &&
          r?.status !== 'aborted' &&
          (r?.labeled_count == null ||
            r.labeled_count > 0)),
      mcc: num(res.mcc), prAuc: num(res.pr_auc), b3Precision: num(res.b3_precision), b3Recall: num(res.b3_recall), b3F1: num(res.b3_f1),
      totalClusters: num(res.clusters_count), totalSingletons: num(dist['1']), labelsCount: num(res.labels_count),
      truthCol: typeof res.truth_col === 'string'
        ? res.truth_col
        : '', sourceName: typeof res.source_name === 'string'
          ? res.source_name
          : 'default',
      sourceColumns: Array.isArray(res.source_columns)
        ? res.source_columns.filter((c): c is string => typeof c === 'string')
        : [],
      oasisMetrics: parseOasis((res as DashboardKpisResponse &
      {
        oasis_metrics?: OasisRawMetrics |
        null
      }).oasis_metrics),
    };
  }, [res]);
  const multiSource = cfgSources.length >= 2;
  const validSrcNames = cfgSources.map((s) => s.name);
  const targetSrc = multiSource
    ? (srcSel.proj === selectedProject &&
      (srcSel.src === '__all__' ||
        validSrcNames.includes(srcSel.src))
      ? srcSel.src
      : '__all__')
    : (cfgSources[0]?.name || metrics?.sourceName || 'default');
  const setTargetSrc = (nextSrc: string) => {
    truthSeqRef.current += 1;
    setIsSavingTruth(false);
    setSrcSel({
      proj: selectedProject,
      src: nextSrc
    });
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
    ? (targetSrc === '__all__'
      ? (cfgSources.find((s) => Boolean(s.truthCol))?.truthCol ??
        (cfgSources.some((s) => s.truthCol === '')
          ? ''
          : null))
      : (cfgSources.find((s) => s.name === targetSrc)?.truthCol ?? null))
    : (cfgSources[0]?.truthCol ?? null);
  const activeOverride = overrideCol &&
    overrideCol.proj === selectedProject &&
    overrideCol.src === targetSrc
    ? overrideCol.col
    : null;
  const loadKpis = useCallback(() => { void refetch(); }, [refetch]);
  const handleTruthColChange = async (newCol: string) => {
    const isProjectStale = captureGuard();
    const reqProject = selectedProject, prev = overrideCol;
    const seq = ++truthSeqRef.current;
    const isStale = () => isProjectStale() || truthSeqRef.current !== seq;
    setOverrideCol({ proj: reqProject, src: targetSrc, col: newCol });
    if (!client) return;
    const targets = multiSource && targetSrc === '__all__'
      ? (!newCol
        ? cfgSources.map((s) => s.name)
        : cfgSources.filter((s) => s.columns.length === 0 ||
          s.columns.some((c) => c.toLowerCase() === newCol.toLowerCase())).map((s) => s.name))
      : [targetSrc];
    const finalTargets = targets.length > 0 ? targets : [cfgSources[0]?.name || metrics?.sourceName || 'default'];
    setIsSavingTruth(true);
    try {
      for (const sn of finalTargets) {
        await updateSourceTruthColumnApiV1SourcesTruthColumnPut(
          {
            source_name: sn,
            truth_col: newCol ||
              null
          },
          { client }
        );
        if (isStale()) return;
      }
      showToast.success(newCol ? `Ground-truth column set to '${newCol}'.` : 'Ground-truth column cleared.');
      void qc.invalidateQueries({ queryKey: queryKeys.dashboard.all });
      void qc.invalidateQueries({ queryKey: queryKeys.charts.all });
      void qc.invalidateQueries({ queryKey: queryKeys.projects.config(reqProject ?? undefined) });
    } catch (e: unknown) {
      if (isStale()) return;
      setOverrideCol(prev); showToast.problem('Failed to update truth column', e);
    } finally {
      if (!isStale()) setIsSavingTruth(false);
    }
  };
  return {
    metrics, error: qErr ? (qErr instanceof Error ? qErr.message : String(qErr)) : null,
    selectedTruthCol: activeOverride ?? cfgTruthCol ?? (metrics?.truthCol || ''),
    availColumns, cfgSources, targetSrc, setTargetSrc, loadKpis, handleTruthColChange, isSavingTruth,
  };
}
