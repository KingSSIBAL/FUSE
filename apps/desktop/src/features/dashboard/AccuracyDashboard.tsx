import React, { useState, useMemo, useCallback, useEffect, useContext, useRef } from 'react';
import { Alert, Badge, Button, Checkbox, Group, Modal, NativeSelect, Paper, SimpleGrid, Stack, Tabs, Text, TextInput } from '@mantine/core';
import { QueryClientContext, useQuery, useQueryClient } from '@tanstack/react-query';
import { isTauri } from '@tauri-apps/api/core';
import { open as openDialog, save } from '@tauri-apps/plugin-dialog';
import type { VisualizationSpec } from 'vega-embed';
import { Activity, AlertCircle, Database, Download, Upload, FolderOpen, FlaskConical } from 'lucide-react';
import { ApiClient, setActiveApiClient, type DashboardCurvesSchema } from '@/api/client';
import { getEvaluationReportApiV1DashboardReportGet } from '@/api/generated/endpoints';
import type { DashboardKpisResponse, EvaluationReportResponse, GetEvaluationReportApiV1DashboardReportGetEvaluationMode } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { ModelDiffAndErrorsPanel } from '@/charts/ModelDiffAndErrorsPanel';
import { VegaChart } from '@/charts/VegaChart';
import { WaterfallChartViewer } from '@/charts/WaterfallChartViewer';
import { hasVegaSpecData, OKABE_ITO_PALETTE } from '@/charts/fuseVegaTheme';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { useEngine } from '@/context/EngineContext';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { formatInt, formatProb, formatWeight } from '@/lib/format';
import { showToast } from '@/lib/toast';

export { WaterfallChartViewer };

type EvalDatasetMode = 'auto' | 'holdout' | 'training';

interface CiBounds { lower: number; upper: number; half_width?: number | undefined; }
type DashboardKpisWithManski = DashboardKpisResponse & { f1_manski_lower?: number | null | undefined; f1_manski_upper?: number | null | undefined; precision_ci_95?: CiBounds | null | undefined; recall_ci_95?: CiBounds | null | undefined };

const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : 0);
const finOpt = (v: number | null | undefined): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const parseCi = (raw: CiBounds | null | undefined): CiBounds | null => (raw && Number.isFinite(raw.lower) && Number.isFinite(raw.upper) ? { lower: raw.lower, upper: raw.upper } : null);
const fmtCiRange = (ci: CiBounds): string => `[${Math.max(0, ci.lower).toFixed(3)}, ${Math.min(1, ci.upper).toFixed(3)}]`;
const fmt = (ok: boolean, v: number | undefined): string => (ok ? formatProb(v) : '—');
const normModelKey = (v: unknown): string => (typeof v === 'string' || typeof v === 'number' ? String(v).trim().replace(/^v?0*/i, '') || '0' : '');
function formatF1Ci95(f1: number, hw: number | null, ci95: CiBounds | null): string {
  if (hw == null) return ci95 ? `${fmtCiRange(ci95)} (approx. 95% CI)` : '';
  if (f1 - hw < 0 || f1 + hw > 1) return `${fmtCiRange(ci95 ?? { lower: f1 - hw, upper: f1 + hw })} (approx. 95% CI)`;
  return `±${formatProb(hw)} (approx. 95% CI)`;
}

function buildCurveSpec(points: Array<{ x: number; y: number; threshold?: number | null }>, xTitle: string, yTitle: string, color: string, clampXDomain = true): VisualizationSpec {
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
  const base: Record<string, unknown> = { ...rawSpec, width: 'container', autosize: { type: 'fit', contains: 'padding' } };
  if (threshold === undefined || !Number.isFinite(threshold)) return base;
  const rule: Record<string, unknown> = { data: { values: [{ threshold }] }, mark: { type: 'rule', color: '#94A3B8', strokeWidth: 2, strokeDash: [4, 4] }, encoding: { x: { field: 'threshold', type: 'quantitative' }, tooltip: [{ field: 'threshold', type: 'quantitative', title: 'Decision Threshold', format: '.1f' }] } };
  if (Array.isArray(base.layer)) {
    const { encoding: shared, layer: raw, ...rest } = base;
    const sh = typeof shared === 'object' && shared !== null ? (shared as Record<string, unknown>) : undefined;
    return { ...rest, layer: [...(raw as unknown[]).map((sub) => { if (typeof sub !== 'object' || sub === null) return sub; const s = sub as Record<string, unknown>, se = typeof s.encoding === 'object' && s.encoding !== null ? (s.encoding as Record<string, unknown>) : undefined; return { ...s, ...(s.mark !== undefined ? { mark: styleBarMark(s.mark, true) } : {}), ...(sh ? { encoding: { ...sh, ...(se ?? {}) } } : {}) }; }), rule] };
  }
  if (base.mark === undefined || base.encoding === undefined) return base;
  const { mark, encoding, params, ...rest } = base;
  return { ...rest, layer: [{ mark: styleBarMark(mark), encoding, ...(params !== undefined ? { params } : {}) }, rule] };
}

export function ScoreDistributionChart({ threshold, height = 240 }: { threshold?: number | undefined; height?: number | undefined }): React.JSX.Element {
  const { client } = useEngine(), selectedProject = useUIStore((s) => s.selectedProject);
  const activeVer = useUIStore((s) => s.projectMetadata?.activeModelVersion), storedThreshold = useUIStore((s) => s.projectMetadata?.decisionThreshold);
  const modelKey = activeVer != null ? String(activeVer) : undefined;

  const { data: chartRes } = useQuery({
    queryKey: queryKeys.charts.spec('match_weights_histogram', { project: selectedProject ?? undefined, modelVersion: modelKey }),
    queryFn: async () => { if (!client) return null; try { return await client.get<{ spec?: Record<string, unknown> }>('/api/v1/charts/match_weights_histogram', modelKey ? { model_version: modelKey } : undefined); } catch { return null; } },
    enabled: Boolean(client), retry: false,
  });
  const { data: modelThreshold } = useQuery({
    queryKey: [...queryKeys.training.models(), selectedProject, modelKey ?? 'active'],
    queryFn: async () => {
      if (!client) return null;
      try {
        const res = await client.get<{ rows?: Array<{ version?: string | number | null; applied?: boolean; threshold_weight?: number | null }> } | Array<{ version?: string | number | null; applied?: boolean; threshold_weight?: number | null }>>('/api/v1/training/models');
        const list = Array.isArray(res) ? res : (res?.rows ?? []);
        const target = (modelKey ? list.find((m) => normModelKey(m.version) === normModelKey(modelKey)) : undefined) ?? list.find((m) => m.applied) ?? list[0];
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
      <div role="status" aria-label="No scored pairs available" className="flex flex-col items-center justify-center p-8 border border-border rounded bg-muted/60 text-muted-foreground text-xs" style={{ minHeight: height }}>
        <Activity className="w-6 h-6 mb-2 text-subtle" /><span>No scored pairs available. Run predict or scoring to generate distribution histogram.</span>
      </div>
    );
  }
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs px-1"><span className="text-muted-foreground font-semibold">Match Weight Distribution</span><span className="font-mono text-primary tabular-nums">Current Threshold: {formatWeight(eff, true)}</span></div>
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
    queryKey: [...queryKeys.charts.spec('accuracy_curves', { project: selectedProject ?? undefined, modelVersion: modelKey, evaluation_mode: evalMode })],
    queryFn: async () => {
      if (!client) return { pr: null as VisualizationSpec | null, roc: null as VisualizationSpec | null, threshold: null as VisualizationSpec | null };
      const req = Object.keys(qParams).length > 0 ? qParams : undefined;
      const dashCurves = await client.get<DashboardCurvesSchema>('/api/v1/dashboard/curves', req).catch(() => null);
      const prPts = Array.isArray(dashCurves?.precision_recall) ? dashCurves.precision_recall : [];
      const rocPts = Array.isArray(dashCurves?.roc) ? dashCurves.roc : [];
      const thrPts = Array.isArray(dashCurves?.threshold_selection) ? dashCurves.threshold_selection : [];
      return {
        pr: prPts.length > 0 ? buildCurveSpec(prPts, 'Recall', 'Precision', OKABE_ITO_PALETTE[0] ?? '#0072B2') : null,
        roc: rocPts.length > 0 ? buildCurveSpec(rocPts, 'False Positive Rate', 'True Positive Rate', OKABE_ITO_PALETTE[1] ?? '#E69F00') : null,
        threshold: thrPts.length > 0 ? buildCurveSpec(thrPts, 'Threshold Weight', 'F1 Score', OKABE_ITO_PALETTE[2] ?? '#009E73', false) : null,
      };
    },
    enabled: Boolean(client),
    retry: false,
  });

  if (!isFetching && !curvesBundle?.pr && !curvesBundle?.roc && !curvesBundle?.threshold) {
    return (
      <div role="status" aria-label="No PR or ROC curves available" className="flex flex-col items-center justify-center p-8 border border-border rounded bg-muted/60 text-muted-foreground text-xs" style={{ minHeight: height }}>
        <Activity className="w-6 h-6 mb-2 text-subtle" />
        <span>{evalMode === 'holdout' ? 'No holdout annotations available yet. Annotate or import holdout pairs to render HT-weighted precision-recall and ROC estimates.' : 'No labeled pairs available to compute Precision-Recall and ROC curves.'}</span>
      </div>
    );
  }
  return (
    <SimpleGrid cols={{ base: 1, md: curvesBundle?.threshold ? 3 : 2 }} spacing="sm" data-testid="pr-roc-curves-grid">
      <div className="space-y-1" data-testid="pr-curve-panel">
        <div className="flex items-center justify-between text-xs px-1"><span className="text-muted-foreground font-semibold">Precision-Recall Curve</span>{showHt && <span className="font-mono text-primary">HT Weighted</span>}</div>
        <VegaChart spec={curvesBundle?.pr ?? null} isLoading={isFetching} height={height} className="w-full" />
      </div>
      <div className="space-y-1" data-testid="roc-curve-panel">
        <div className="flex items-center justify-between text-xs px-1"><span className="text-muted-foreground font-semibold">ROC Curve</span>{showHt && <span className="font-mono text-primary">HT Weighted</span>}</div>
        <VegaChart spec={curvesBundle?.roc ?? null} isLoading={isFetching} height={height} className="w-full" />
      </div>
      {curvesBundle?.threshold && (
        <div className="space-y-1" data-testid="threshold-curve-panel">
          <div className="flex items-center justify-between text-xs px-1"><span className="text-muted-foreground font-semibold">Threshold Selection (F1 vs Weight)</span>{showHt && <span className="font-mono text-primary">HT Weighted</span>}</div>
          <VegaChart spec={curvesBundle.threshold} isLoading={isFetching} height={height} className="w-full" />
        </div>
      )}
    </SimpleGrid>
  );
}

interface ConfigSourceMeta { name: string; columns: string[]; truthCol: string | null; }

function useAccuracyKPIs(client: ApiClient | null, evalMode: EvalDatasetMode) {
  const qc = useQueryClient();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const [overrideCol, setOverrideCol] = useState<{ proj: string | null; src: string; col: string } | null>(null);
  const [srcSel, setSrcSel] = useState<{ proj: string | null; src: string }>({ proj: selectedProject, src: '__all__' });
  const activeVer = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const verStr = activeVer != null ? String(activeVer) : undefined;
  const { data: res, error: qErr, refetch } = useQuery({
    queryKey: evalMode === 'auto' ? [...queryKeys.dashboard.kpis(verStr), selectedProject] : [...queryKeys.dashboard.kpis(verStr), selectedProject, evalMode],
    queryFn: async () => {
      if (!client) return null;
      const params: Record<string, string> = { ...(verStr ? { model_version: verStr } : {}), ...(evalMode !== 'auto' ? { evaluation_mode: evalMode } : {}) };
      return client.get<DashboardKpisResponse>('/api/v1/dashboard/kpis', Object.keys(params).length > 0 ? params : undefined);
    },
    enabled: Boolean(client),
  });
  const { data: cfgSources = [] } = useQuery({
    queryKey: [...queryKeys.projects.config(selectedProject ?? undefined), 'truth-sources'],
    queryFn: async (): Promise<ConfigSourceMeta[]> => {
      if (!client) return [];
      try {
        const cfg = await client.get<{ sources?: Array<{ name?: string; columns?: string[]; truth_col?: string | null }> }>('/api/v1/projects/config');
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
    const ext: DashboardKpisWithManski = res;
    const dist = res.clusters_distribution && typeof res.clusters_distribution === 'object' ? (res.clusters_distribution as Record<string, unknown>) : {};
    return {
      pairwisePrecision: num(res.precision), pairwiseRecall: num(res.recall), pairwiseF1: num(res.f1), pairwiseF05: num(res.f0_5), pairwiseF2: num(res.f2),
      f1Ci95: typeof res.f1_ci95 === 'number' && Number.isFinite(res.f1_ci95) ? res.f1_ci95 : null,
      ci95: parseCi(res.ci_95),
      f1ManskiLower: finOpt(ext.f1_manski_lower),
      f1ManskiUpper: finOpt(ext.f1_manski_upper),
      precisionCi95: parseCi(ext.precision_ci_95),
      recallCi95: parseCi(ext.recall_ci_95),
      evaluationSource: typeof res.evaluation_source === 'string' ? res.evaluation_source : null,
      effectiveSampleSize: typeof res.effective_sample_size === 'number' && Number.isFinite(res.effective_sample_size) ? res.effective_sample_size : null,
      responseRate: typeof res.response_rate === 'number' && Number.isFinite(res.response_rate) ? res.response_rate : null,
      nUnsure: typeof res.n_unsure === 'number' && Number.isFinite(res.n_unsure) ? res.n_unsure : 0,
      holdoutStale: Boolean(res.holdout_stale),
      holdoutStaleReason: typeof res.holdout_stale_reason === 'string' && res.holdout_stale_reason.trim() ? res.holdout_stale_reason : null,
      hasHoldoutRound: Array.isArray(res.round_history) && res.round_history.some((r) => Boolean(r?.is_holdout) && r?.status !== 'aborted' && (r?.labeled_count == null || r.labeled_count > 0)),
      mcc: num(res.mcc), prAuc: num(res.pr_auc), b3Precision: num(res.b3_precision), b3Recall: num(res.b3_recall), b3F1: num(res.b3_f1),
      totalClusters: num(res.clusters_count), totalSingletons: num(dist['1']), labelsCount: num(res.labels_count),
      truthCol: typeof res.truth_col === 'string' ? res.truth_col : '', sourceName: typeof res.source_name === 'string' ? res.source_name : 'default',
      sourceColumns: Array.isArray(res.source_columns) ? res.source_columns.filter((c): c is string => typeof c === 'string') : [],
    };
  }, [res]);
  const multiSource = cfgSources.length >= 2;
  const validSrcNames = cfgSources.map((s) => s.name);
  const targetSrc = multiSource
    ? (srcSel.proj === selectedProject && (srcSel.src === '__all__' || validSrcNames.includes(srcSel.src)) ? srcSel.src : '__all__')
    : (cfgSources[0]?.name || metrics?.sourceName || 'default');
  const setTargetSrc = (nextSrc: string) => { setSrcSel({ proj: selectedProject, src: nextSrc }); setOverrideCol(null); };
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
      ? (cfgSources.find((s) => Boolean(s.truthCol))?.truthCol ?? (cfgSources.some((s) => s.truthCol === '') ? '' : null))
      : (cfgSources.find((s) => s.name === targetSrc)?.truthCol ?? null))
    : (cfgSources[0]?.truthCol ?? null);
  const activeOverride = overrideCol && overrideCol.proj === selectedProject && overrideCol.src === targetSrc ? overrideCol.col : null;
  const loadKpis = useCallback(() => { void refetch(); }, [refetch]);
  const handleTruthColChange = async (newCol: string) => {
    const reqProject = selectedProject, prev = overrideCol;
    setOverrideCol({ proj: reqProject, src: targetSrc, col: newCol });
    if (!client) return;
    const targets = multiSource && targetSrc === '__all__'
      ? (!newCol ? cfgSources.map((s) => s.name) : cfgSources.filter((s) => s.columns.length === 0 || s.columns.some((c) => c.toLowerCase() === newCol.toLowerCase())).map((s) => s.name))
      : [targetSrc];
    const finalTargets = targets.length > 0 ? targets : [cfgSources[0]?.name || metrics?.sourceName || 'default'];
    try {
      for (const sn of finalTargets) {
        await client.put('/api/v1/sources/truth-column', { source_name: sn, truth_col: newCol || null });
      }
      if (useUIStore.getState().selectedProject !== reqProject) return;
      showToast.success(newCol ? `Ground-truth column set to '${newCol}'.` : 'Ground-truth column cleared.');
      void qc.invalidateQueries({ queryKey: queryKeys.dashboard.all });
      void qc.invalidateQueries({ queryKey: queryKeys.charts.all });
      void qc.invalidateQueries({ queryKey: queryKeys.projects.config(reqProject ?? undefined) });
    } catch (e: unknown) {
      if (useUIStore.getState().selectedProject !== reqProject) return;
      setOverrideCol(prev); showToast.error(`Failed to update truth column: ${e instanceof Error ? e.message : String(e)}`);
    }
  };
  return {
    metrics, error: qErr ? (qErr instanceof Error ? qErr.message : String(qErr)) : null,
    selectedTruthCol: activeOverride ?? cfgTruthCol ?? (metrics?.truthCol || ''),
    availColumns, cfgSources, targetSrc, setTargetSrc, loadKpis, handleTruthColChange,
  };
}

export function PairwiseLabelImportModal({
  open, onClose, client, onSuccess, defaultKind = 'imported', roundId,
}: {
  open: boolean; onClose: () => void; client: ApiClient | null; onSuccess?: (() => void) | undefined;
  defaultKind?: 'imported' | 'holdout' | undefined; roundId?: string | null | undefined;
}): React.JSX.Element {
  const qc = useContext(QueryClientContext);
  const selectedProject = useUIStore((s) => s.selectedProject);
  const [filePath, setFilePath] = useState(''), [fileCols, setFileCols] = useState<string[]>([]);
  const [uidL, setUidL] = useState('unique_id_l'), [uidR, setUidR] = useState('unique_id_r'), [scoreCol, setScoreCol] = useState('clerical_match_score');
  const [targetKind, setTargetKind] = useState<'imported' | 'holdout'>(defaultKind);
  const [labelSetName, setLabelSetName] = useState('imported_labels');
  const [posOnly, setPosOnly] = useState(false), [busy, setBusy] = useState(false);
  const mountedRef = useRef(true);
  const projectRef = useRef(selectedProject);
  projectRef.current = selectedProject;
  useEffect(() => { mountedRef.current = true; return () => { mountedRef.current = false; }; }, []);
  useEffect(() => { if (open) setTargetKind(defaultKind); }, [open, defaultKind]);
  useEffect(() => {
    setFilePath(''); setFileCols([]); setUidL('unique_id_l'); setUidR('unique_id_r'); setScoreCol('clerical_match_score'); setTargetKind('imported'); setLabelSetName('imported_labels'); setPosOnly(false); setBusy(false);
  }, [selectedProject]);

  const updatePath = (next: string) => { setFilePath(next); setFileCols([]); };
  const inspectFile = async () => {
    if (!client || !filePath.trim()) return;
    const reqProject = projectRef.current;
    try {
      const r = await client.post<{ columns?: string[] }>('/api/v1/sources/preview', { file_path: filePath.trim(), limit: 5 });
      if (!mountedRef.current || projectRef.current !== reqProject) return;
      const cols = Array.isArray(r.columns) ? r.columns : []; setFileCols(cols);
      if (cols.length >= 2) {
        const pick = (cand: string, fb: string) => cols.find((c) => c.toLowerCase() === cand) ?? fb;
        setUidL(pick('unique_id_l', cols[0] ?? 'unique_id_l'));
        setUidR(pick('unique_id_r', cols[1] ?? 'unique_id_r'));
        const sc = cols.find((c) => c.toLowerCase() === 'clerical_match_score');
        if (sc) setScoreCol(sc); else if (cols[2]) setScoreCol(cols[2]);
      }
    } catch (e: unknown) {
      if (mountedRef.current && projectRef.current === reqProject) showToast.error(`Could not read file columns: ${e instanceof Error ? e.message : String(e)}`);
    }
  };
  const importLabels = async () => {
    if (!client || !filePath.trim()) return;
    const reqProject = projectRef.current;
    setBusy(true);
    try {
      const r = await client.post<{ imported_count?: number; positive_count?: number; negative_count?: number }>(
        '/api/v1/review/labels/import',
        {
          file_path: filePath.trim(),
          uid_l_col: uidL.trim() || 'unique_id_l',
          uid_r_col: uidR.trim() || 'unique_id_r',
          score_col: posOnly ? null : scoreCol.trim() || 'clerical_match_score',
          positive_only: posOnly,
          label_set_name: targetKind === 'holdout' && labelSetName.trim() === 'imported_labels' ? 'Holdout Measuring Set' : (labelSetName.trim() || 'imported_labels'),
          ...(targetKind === 'holdout' ? { kind: 'holdout' as const, ...(roundId ? { round_id: roundId } : {}) } : {}),
        },
      );
      if (!mountedRef.current || projectRef.current !== reqProject) return;
      for (const k of [queryKeys.review.all, queryKeys.dashboard.all, queryKeys.charts.all, queryKeys.training.all]) void qc?.invalidateQueries({ queryKey: k });
      const impCnt = typeof r.imported_count === 'number' ? r.imported_count : 0;
      const msg = typeof r.positive_count === 'number' && typeof r.negative_count === 'number'
        ? `Imported ${String(impCnt)} labels (${String(r.positive_count)} positive, ${String(r.negative_count)} negative).`
        : `Imported ${String(impCnt)} clerical label(s).`;
      showToast.success(msg);
      onClose();
      onSuccess?.();
    } catch (e: unknown) {
      if (mountedRef.current && projectRef.current === reqProject) showToast.error(`Labels import failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      if (mountedRef.current && projectRef.current === reqProject) setBusy(false);
    }
  };
  const colField = (lbl: string, v: string, fn: (x: string) => void, dis = false) => {
    if (fileCols.length === 0) return <TextInput size="xs" label={lbl} aria-label={lbl} value={v} disabled={dis} onChange={(e) => fn(e.currentTarget.value)} />;
    const opts = v && !fileCols.includes(v) ? [v, ...fileCols] : fileCols;
    return <NativeSelect size="xs" label={lbl} aria-label={lbl} data={opts} value={v} disabled={dis} onChange={(e) => fn(e.currentTarget.value)} />;
  };

  return (
    <Modal opened={open} onClose={onClose} title={targetKind === 'holdout' ? 'Import Holdout Worksheet Annotations' : 'Import External Pairwise Labels'} size="lg" withinPortal={false} transitionProps={{ duration: 0 }}>
      <Stack gap="sm">
        <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="xs">
          <NativeSelect size="xs" label="Target Label Dataset" aria-label="Target label dataset" data-testid="import-target-kind-select" data={[{ value: 'imported', label: 'Training / External Pairwise Labels' }, { value: 'holdout', label: 'Holdout Dataset (Quarantined from Training)' }]} value={targetKind} onChange={(e) => setTargetKind(e.currentTarget.value === 'holdout' ? 'holdout' : 'imported')} />
          <TextInput size="xs" label="Label Set Name" aria-label="Import label set name" data-testid="import-label-set-name-input" value={labelSetName} onChange={(e) => setLabelSetName(e.currentTarget.value)} />
        </SimpleGrid>
        <Group align="flex-end" gap="xs">
          <TextInput style={{ flex: 1 }} size="xs" label="Pairwise labels file path" aria-label="Pairwise labels file path" data-testid="import-file-path-input" value={filePath} onChange={(e) => updatePath(e.currentTarget.value)} />
          <Button size="xs" variant="default" leftSection={<FolderOpen size={13} />} onClick={() => { const reqProject = projectRef.current; void openDialog({ multiple: false, filters: [{ name: 'Datasets', extensions: ['csv', 'parquet', 'xlsx', 'tsv'] }] }).then((p) => { if (!mountedRef.current || projectRef.current !== reqProject) return; if (typeof p === 'string' && p.trim()) updatePath(p.trim()); }).catch(() => {}); }}>Browse</Button>
          <Button size="xs" variant="default" onClick={() => { void inspectFile(); }}>Detect Columns</Button>
        </Group>
        <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="xs">
          {colField('Left ID Column', uidL, setUidL)}
          {colField('Right ID Column', uidR, setUidR)}
          {colField('Match Score Column', scoreCol, setScoreCol, posOnly)}
        </SimpleGrid>
        <Checkbox size="xs" aria-label="Positive-only pairs" checked={posOnly} onChange={(e) => setPosOnly(e.currentTarget.checked)} label="Positive-only pairs" />
        <Group justify="flex-end" gap="xs">
          <Button size="xs" variant="subtle" onClick={onClose}>Cancel</Button>
          <Button size="xs" data-testid="submit-import-labels-btn" loading={busy} disabled={!filePath.trim()} onClick={() => { void importLabels(); }}>Import Labels</Button>
        </Group>
      </Stack>
    </Modal>
  );
}

export function AccuracyDashboard({
  inspectedPair: propPair, decisionThreshold, defaultEvalMode = 'auto',
}: {
  inspectedPair?: { uid_l: string | number; uid_r: string | number; src_l?: string | undefined; src_r?: string | undefined; matchWeight?: number | undefined } | null | undefined;
  decisionThreshold?: number | undefined;
  defaultEvalMode?: EvalDatasetMode | undefined;
} = {}): React.JSX.Element {
  const { client } = useEngine(), selectedProject = useUIStore((s) => s.selectedProject), storedThreshold = useUIStore((s) => s.projectMetadata?.decisionThreshold);
  const [evalMode, setEvalMode] = useState<EvalDatasetMode>(defaultEvalMode);
  const [chartTab, setChartTab] = useState<string>(defaultEvalMode === 'holdout' ? 'curves' : 'distribution');
  const [fBeta, setFBeta] = useState<'0.5' | '1' | '2'>('1');
  const [showImp, setShowImp] = useState(false);
  const [reportFormat, setReportFormat] = useState<'html' | 'md'>('html');
  const [exportingReport, setExportingReport] = useState(false);
  const exportingRef = useRef(false), mountedRef = useRef(true), projRef = useRef(selectedProject);
  projRef.current = selectedProject;
  useEffect(() => { mountedRef.current = true; return () => { mountedRef.current = false; exportingRef.current = false; }; }, []);
  useEffect(() => { exportingRef.current = false; setExportingReport(false); setEvalMode(defaultEvalMode); if (defaultEvalMode === 'holdout') setChartTab('curves'); }, [selectedProject, defaultEvalMode]);

  const handleExportReport = async () => {
    if (!client || exportingRef.current) return;
    const reqProject = projRef.current;
    const activeVer = useUIStore.getState().projectMetadata?.activeModelVersion;
    const cleanVer = activeVer != null ? String(activeVer).trim().replace(/^v+/i, '') || '1' : '1';
    const modelParam = activeVer != null ? String(activeVer) : undefined;
    const defaultName = `fuse_evaluation_report_v${cleanVer}.${reportFormat}`;
    exportingRef.current = true;
    setExportingReport(true);
    try {
      let pickedPath: string | null = null;
      if (isTauri()) {
        const filters = reportFormat === 'md'
          ? [{ name: 'Markdown Report', extensions: ['md'] }, { name: 'HTML Report', extensions: ['html'] }]
          : [{ name: 'HTML Report', extensions: ['html'] }, { name: 'Markdown Report', extensions: ['md'] }];
        pickedPath = await save({ defaultPath: defaultName, filters });
        if (!mountedRef.current || projRef.current !== reqProject) return;
        if (!pickedPath) return;
      }
      const effFmt: 'html' | 'md' = pickedPath?.toLowerCase().endsWith('.md') ? 'md' : pickedPath?.toLowerCase().endsWith('.html') ? 'html' : reportFormat;
      const reportParams: { model_version?: string; evaluation_mode?: GetEvaluationReportApiV1DashboardReportGetEvaluationMode; destination_path?: string; format?: 'html' | 'md' } = {
        ...(modelParam ? { model_version: modelParam } : {}),
        ...(evalMode !== 'auto' ? { evaluation_mode: evalMode } : {}),
        ...(pickedPath ? { destination_path: pickedPath, format: effFmt } : {}),
      };
      let res: EvaluationReportResponse;
      if (client instanceof ApiClient) {
        setActiveApiClient(client);
        const resp = await getEvaluationReportApiV1DashboardReportGet(Object.keys(reportParams).length > 0 ? reportParams : undefined);
        if (resp.status !== 200) throw new Error('Failed to generate evaluation report.');
        res = resp.data;
      } else {
        res = await (client as ApiClient).get<EvaluationReportResponse>('/api/v1/dashboard/report', Object.keys(reportParams).length > 0 ? reportParams : undefined);
      }
      if (!mountedRef.current || projRef.current !== reqProject) return;
      if (pickedPath) {
        showToast.success(`Exported evaluation report to ${pickedPath}.`);
        return;
      }
      const content = effFmt === 'md' ? res.markdown_report : res.html_report;
      const mime = effFmt === 'md' ? 'text/markdown;charset=utf-8' : 'text/html;charset=utf-8';
      const downloadName = `fuse_evaluation_report_v${cleanVer}.${effFmt}`;
      if (typeof URL.createObjectURL === 'function') {
        const blob = new Blob([content], { type: mime });
        const objUrl = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = objUrl;
        a.download = downloadName;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => { if (typeof URL.revokeObjectURL === 'function') URL.revokeObjectURL(objUrl); }, 1000);
      }
      showToast.success(`Exported evaluation report to ${downloadName}.`);
    } catch (e: unknown) {
      if (mountedRef.current && projRef.current === reqProject) showToast.error(`Failed to export evaluation report: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      if (projRef.current === reqProject) {
        exportingRef.current = false;
        if (mountedRef.current) setExportingReport(false);
      }
    }
  };

  const { metrics, error, selectedTruthCol, availColumns, cfgSources, targetSrc, setTargetSrc, loadKpis, handleTruthColChange } = useAccuracyKPIs(client, evalMode);
  const candidatePairs = useReviewStore((s) => s.candidatePairs);
  const activePairIndex = useReviewStore((s) => s.activePairIndex);
  const queueSource = useReviewStore((s) => s.queueSource);
  const revPair = queueSource !== 'holdout' && candidatePairs.length > 0 ? (candidatePairs[activePairIndex] ?? candidatePairs[0]) : null;
  const pair = propPair ?? (revPair ? { uid_l: revPair.uid_l, uid_r: revPair.uid_r, src_l: revPair.src_l, src_r: revPair.src_r, matchWeight: revPair.matchWeight } : null);
  const isHtWeighted = evalMode === 'holdout' || metrics?.evaluationSource === 'holdout';
  const hasHoldoutDesign = Boolean(
    metrics && (
      metrics.f1Ci95 != null ||
      metrics.ci95 != null ||
      metrics.precisionCi95 != null ||
      metrics.recallCi95 != null ||
      metrics.hasHoldoutRound ||
      (metrics.effectiveSampleSize != null && metrics.labelsCount > 0 && Math.abs(metrics.effectiveSampleSize - metrics.labelsCount) > 1e-6)
    ),
  );
  const hasEval = Boolean(metrics && (metrics.labelsCount > 0 || (evalMode !== 'holdout' && Boolean(metrics.truthCol))));
  const isPairwiseOnly = evalMode !== 'auto' || (hasEval && !metrics?.truthCol && !(metrics && metrics.b3F1 > 0));
  const hasB3 = hasEval && !isPairwiseOnly;
  const activeF = fBeta === '0.5' ? (metrics?.pairwiseF05 ?? 0) : fBeta === '2' ? (metrics?.pairwiseF2 ?? 0) : (metrics?.pairwiseF1 ?? 0);
  const truthOpts = [{ value: '', label: 'None (Use Pairwise Labels)' }, ...availColumns.map((c) => ({ value: c, label: c }))];
  if (selectedTruthCol && !truthOpts.some((o) => o.value === selectedTruthCol)) truthOpts.push({ value: selectedTruthCol, label: selectedTruthCol });

  return (
    <Stack gap="sm">
      {error && <Alert color="orange" icon={<AlertCircle size={16} />}>Failed to load accuracy metrics: {error}</Alert>}
      <Paper withBorder p="sm">
        <Stack gap="xs">
          <Group justify="space-between" wrap="wrap" gap="xs">
            <Group gap="xs" wrap="wrap">
              <FlaskConical size={14} /><Text size="xs" fw={600}>Evaluation Dataset:</Text>
              <Group gap={4} role="group" aria-label="Evaluation dataset" data-testid="eval-dataset-toggle">
                <Button size="compact-xs" variant={evalMode === 'auto' ? 'light' : 'subtle'} aria-pressed={evalMode === 'auto'} data-testid="eval-mode-auto-btn" onClick={() => setEvalMode('auto')}>Auto</Button>
                <Button size="compact-xs" color="grape" variant={evalMode === 'holdout' ? 'light' : 'subtle'} aria-pressed={evalMode === 'holdout'} data-testid="eval-mode-holdout-btn" onClick={() => { setEvalMode('holdout'); setChartTab('curves'); }}>Holdout Evaluation (HT-weighted estimates)</Button>
                <Button size="compact-xs" variant={evalMode === 'training' ? 'light' : 'subtle'} aria-pressed={evalMode === 'training'} data-testid="eval-mode-training-btn" onClick={() => setEvalMode('training')}>Training Pairs</Button>
              </Group>
              {isHtWeighted && <Badge size="xs" color="grape" variant="light" data-testid="ht-unbiased-badge">{hasEval && !hasHoldoutDesign ? 'Holdout Sample (Unweighted)' : 'HT Weighted'}</Badge>}
            </Group>
            <Group gap="xs" wrap="wrap">
              <NativeSelect size="xs" aria-label="Evaluation report format" data-testid="eval-report-format-select" data={[{ value: 'html', label: 'HTML (.html)' }, { value: 'md', label: 'Markdown (.md)' }]} value={reportFormat} onChange={(e) => setReportFormat(e.currentTarget.value === 'md' ? 'md' : 'html')} />
              <Button size="xs" variant="default" data-testid="export-eval-report-btn" loading={exportingReport} disabled={!client || exportingReport} leftSection={<Download size={14} />} onClick={() => { void handleExportReport(); }}>Export Evaluation Report</Button>
              <Button size="xs" variant="default" leftSection={<Upload size={14} />} onClick={() => setShowImp(true)}>Import Pairwise Labels</Button>
            </Group>
          </Group>
          <Group gap="xs" wrap="wrap">
            <Database size={14} /><Text size="xs" fw={600}>Ground-Truth Column:</Text>
            {cfgSources.length >= 2 && (
              <NativeSelect size="xs" aria-label="Ground-truth source" disabled={evalMode !== 'auto'} data={[{ value: '__all__', label: 'All matching sources' }, ...cfgSources.map((s) => ({ value: s.name, label: s.name }))]} value={targetSrc} onChange={(e) => setTargetSrc(e.currentTarget.value)} />
            )}
            <NativeSelect size="xs" aria-label="Ground-truth cluster column" disabled={evalMode !== 'auto'} data={truthOpts} value={selectedTruthCol} onChange={(e) => { void handleTruthColChange(e.currentTarget.value); }} />
            <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">Labels: {formatInt(metrics?.labelsCount ?? 0)}</Text>
            {isHtWeighted && hasEval && metrics?.responseRate != null && (
              <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums" data-testid="holdout-response-rate">
                Response rate: {(metrics.responseRate * 100).toFixed(1)}%{metrics.nUnsure > 0 ? ` (${formatInt(metrics.nUnsure)} unsure)` : ''}
              </Text>
            )}
          </Group>
          {isHtWeighted && hasEval && (
            <Text size="xs" c="dimmed" data-testid="holdout-estimator-scope">
              {hasHoldoutDesign
                ? 'HT-expanded confusion totals are design-unbiased under the stratified sampling assumptions; precision, recall, F1, and AUC are ratio estimates, not generally unbiased. Estimates cover blocker-generated eligible candidate pairs only—not all possible pairs or blocker recall.'
                : 'Standalone holdout imports lack stratified sampling-design metadata and are evaluated with unit weights over an unknown sampling scope (not HT-expanded over blocker-generated candidate pairs).'}
            </Text>
          )}
        </Stack>
      </Paper>
      <PairwiseLabelImportModal open={showImp} onClose={() => setShowImp(false)} client={client} defaultKind={evalMode === 'holdout' ? 'holdout' : 'imported'} onSuccess={loadKpis} />
      {metrics?.holdoutStale && (
        <Alert color="orange" role="status" icon={<AlertCircle size={16} />} data-testid="holdout-stale-alert">
          {metrics.holdoutStaleReason ?? 'Holdout sample is stale because blocking rules or source datasets changed. Resample a fresh holdout set.'}
        </Alert>
      )}
      {metrics && !hasEval && <Alert color="gray" role="status" aria-label="No ground-truth labels available">{evalMode === 'holdout' ? 'No holdout annotations available yet. Generate and annotate a 4-band holdout dataset in Review to compute HT-weighted metric estimates.' : 'No ground-truth labels available for this project. Select a ground-truth column above or import/review pairs.'}</Alert>}
      <SimpleGrid cols={{ base: 2, lg: 4 }} spacing="sm" role="region" aria-label="Accuracy KPIs">
        <Paper withBorder p="sm" aria-label={`Pairwise F${fBeta} score: ${fmt(hasEval, activeF)}`}>
          <Group justify="space-between"><Text size="xs" c="dimmed" fw={600} tt="uppercase">Pairwise F{fBeta} Score</Text><Group gap={2} role="group" aria-label="F-beta weight selector">{(['0.5', '1', '2'] as const).map((b) => <Button key={b} size="compact-xs" variant={fBeta === b ? 'light' : 'subtle'} aria-pressed={fBeta === b} onClick={() => setFBeta(b)}>F{b}</Button>)}</Group></Group>
          <Group gap="xs" align="baseline"><Text size="xl" fw={700} ff="monospace" className="tabular-nums">{fmt(hasEval, activeF)}</Text>{hasEval && fBeta === '1' && (metrics?.f1Ci95 != null || metrics?.ci95 != null) && <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums" title="Approximate delta-method interval; coverage is not guaranteed to be exactly 95%." data-testid="ht-f1-ci95">{formatF1Ci95(activeF, metrics.f1Ci95, metrics.ci95)}</Text>}</Group>
          {hasEval && fBeta === '1' && metrics && metrics.nUnsure > 0 && metrics.f1ManskiLower != null && metrics.f1ManskiUpper != null && (
            <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums" data-testid="holdout-manski-bounds">Manski Unsure bounds: {fmtCiRange({ lower: metrics.f1ManskiLower, upper: metrics.f1ManskiUpper })}</Text>
          )}
          <Group justify="space-between" align="flex-start" gap="xs">
            {([['P', metrics?.pairwisePrecision, metrics?.precisionCi95, 'ht-precision-ci95'], ['R', metrics?.pairwiseRecall, metrics?.recallCi95, 'ht-recall-ci95']] as const).map(([lbl, val, ci, tid]) => (
              <div key={lbl}>
                <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">{lbl}: {fmt(hasEval, val)}</Text>
                {isHtWeighted && hasEval && ci && <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums" data-testid={tid}>95% CI: {fmtCiRange(ci)}</Text>}
              </div>
            ))}
          </Group>
        </Paper>
        <Paper withBorder p="sm" aria-label={`Extended B-Cubed F1: ${fmt(hasB3, metrics?.b3F1)}`}>
          <Text size="xs" c="dimmed" fw={600} tt="uppercase"><GlossaryTerm term="b_cubed">B-Cubed</GlossaryTerm> F1</Text>
          <Text size="xl" fw={700} ff="monospace" className="tabular-nums">{fmt(hasB3, metrics?.b3F1)}</Text>
          {isPairwiseOnly ? <Text size="xs" c="dimmed" ff="monospace">Pairwise sample (no cluster graph)</Text> : <Group justify="space-between"><Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">B3 P: {fmt(hasB3, metrics?.b3Precision)}</Text><Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">B3 R: {fmt(hasB3, metrics?.b3Recall)}</Text></Group>}
        </Paper>
        <Paper withBorder p="sm" aria-label={`PR-AUC: ${fmt(hasEval, metrics?.prAuc)}, MCC: ${fmt(hasEval, metrics?.mcc)}`}>
          <Text size="xs" c="dimmed" fw={600} tt="uppercase">PR-AUC &amp; MCC</Text>
          <Text size="xl" fw={700} ff="monospace" className="tabular-nums">{fmt(hasEval, metrics?.prAuc)}</Text>
          <Group justify="space-between"><Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">MCC (φ): {fmt(hasEval, metrics?.mcc)}</Text><Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">F2: {fmt(hasEval, metrics?.pairwiseF2)}</Text></Group>
        </Paper>
        <Paper withBorder p="sm"><Text size="xs" c="dimmed" fw={600} tt="uppercase">Resolved Clusters</Text><Text size="xl" fw={700} ff="monospace" className="tabular-nums">{metrics ? formatInt(metrics.totalClusters) : '—'}</Text><Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">{metrics ? (metrics.totalClusters > 0 ? `Singletons: ${formatInt(metrics.totalSingletons)}` : 'Run Predict & Cluster') : '—'}</Text></Paper>
      </SimpleGrid>
      <Paper withBorder p="sm">
        <Tabs keepMounted={false} value={chartTab} onChange={(v) => { if (v) setChartTab(v); }}>
          <Group justify="space-between" mb="xs">
            <Tabs.List aria-label="Accuracy chart views">
              <Tabs.Tab value="distribution">Weight Distribution &amp; Cutoff</Tabs.Tab>
              <Tabs.Tab value="curves">PR &amp; ROC Curves</Tabs.Tab>
              <Tabs.Tab value="waterfall">Bayesian Waterfall Breakdown</Tabs.Tab>
              <Tabs.Tab value="errors" data-testid="dashboard-errors-diff-tab">Error Analysis &amp; Model Diff</Tabs.Tab>
            </Tabs.List>
            <Text size="xs" c="dimmed"><GlossaryTerm term="match_weight">Match weight</GlossaryTerm> evaluation</Text>
          </Group>
          <Tabs.Panel value="distribution"><ScoreDistributionChart threshold={decisionThreshold ?? storedThreshold} height={250} /></Tabs.Panel>
          <Tabs.Panel value="curves"><AccuracyCurvesViewer evalMode={evalMode} isHtWeighted={isHtWeighted && (!hasEval || hasHoldoutDesign)} height={250} /></Tabs.Panel>
          <Tabs.Panel value="waterfall"><WaterfallChartViewer height={250} {...(pair ? { uid_l: pair.uid_l, uid_r: pair.uid_r, ...(pair.src_l ? { src_l: pair.src_l } : {}), ...(pair.src_r ? { src_r: pair.src_r } : {}), ...(pair.matchWeight !== undefined ? { finalWeight: pair.matchWeight } : {}) } : {})} /></Tabs.Panel>
          <Tabs.Panel value="errors" pt="xs"><ModelDiffAndErrorsPanel defaultEvalMode={evalMode} /></Tabs.Panel>
        </Tabs>
      </Paper>
    </Stack>
  );
}
