/* eslint-disable react-refresh/only-export-components */
import React, { useMemo } from 'react';
import { SimpleGrid } from '@mantine/core';
import { useQuery } from '@tanstack/react-query';
import type { VisualizationSpec } from 'vega-embed';
import { Activity } from 'lucide-react';
import { unwrap } from '@/api/client';
import {
  getChartSpecApiV1ChartsKindGet,
  getDashboardCurvesApiV1DashboardCurvesGet,
  listModelsApiV1TrainingModelsGet,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { VegaChart } from '@/charts/VegaChart';
import { hasVegaSpecData, OKABE_ITO_PALETTE } from '@/charts/fuseVegaTheme';
import { useEngine } from '@/context/EngineContext';
import { useUIStore } from '@/state/useUIStore';
import { formatWeight, normalizeModelVer } from '@/lib/format';
import {
  type CiBounds,
  type EvalDatasetMode,
  fmtCiRange,
  useAccuracyKPIs,
} from './useAccuracyKPIs';

export type { CiBounds, EvalDatasetMode };
export { fmtCiRange, useAccuracyKPIs };

const normModelKey = (v: unknown): string =>
  typeof v === 'string' || typeof v === 'number' ? normalizeModelVer(v) : '';

function buildCurveSpec(
  points: Array<{ x: number; y: number; threshold?: number | null }>,
  xTitle: string,
  yTitle: string,
  color: string,
  clampXDomain = true,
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
    autosize: { type: 'fit', contains: 'padding' },
  };
  if (threshold === undefined || !Number.isFinite(threshold)) return base;
  const rule: Record<string, unknown> = {
    data: { values: [{ threshold }] },
    mark: { type: 'rule', color: '#94A3B8', strokeWidth: 2, strokeDash: [4, 4] },
    encoding: {
      x: { field: 'threshold', type: 'quantitative' },
      tooltip: [{ field: 'threshold', type: 'quantitative', title: 'Decision Threshold', format: '.1f' }],
    },
  };
  if (Array.isArray(base.layer)) {
    const { encoding: shared, layer: raw, ...rest } = base;
    const sh = typeof shared === 'object' && shared !== null ? (shared as Record<string, unknown>) : undefined;
    return {
      ...rest,
      layer: [
        ...(raw as unknown[]).map((sub) => {
          if (typeof sub !== 'object' || sub === null) return sub;
          const s = sub as Record<string, unknown>;
          const se =
            typeof s.encoding === 'object' && s.encoding !== null
              ? (s.encoding as Record<string, unknown>)
              : undefined;
          return {
            ...s,
            ...(s.mark !== undefined ? { mark: styleBarMark(s.mark, true) } : {}),
            ...(sh ? { encoding: { ...sh, ...(se ?? {}) } } : {}),
          };
        }),
        rule,
      ],
    };
  }
  if (base.mark === undefined || base.encoding === undefined) return base;
  const { mark, encoding, params, ...rest } = base;
  return {
    ...rest,
    layer: [{ mark: styleBarMark(mark), encoding, ...(params !== undefined ? { params } : {}) }, rule],
  };
}

export function ScoreDistributionChart({
  threshold,
  height = 240,
}: {
  threshold?: number | undefined;
  height?: number | undefined;
}): React.JSX.Element {
  const { client } = useEngine();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const activeVer = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const storedThreshold = useUIStore((s) => s.projectMetadata?.decisionThreshold);
  const modelKey = activeVer != null ? String(activeVer) : undefined;

  const { data: chartRes } = useQuery({
    queryKey: queryKeys.charts.spec('match_weights_histogram', {
      project: selectedProject ?? undefined,
      modelVersion: modelKey,
    }),
    queryFn: async () => {
      if (!client) return null;
      try {
        return unwrap(
          await getChartSpecApiV1ChartsKindGet(
            'match_weights_histogram',
            modelKey ? { model_version: modelKey } : undefined,
            { client },
          ),
        );
      } catch {
        return null;
      }
    },
    enabled: Boolean(client),
    retry: false,
  });
  const { data: modelThreshold } = useQuery({
    queryKey: [...queryKeys.training.models(), selectedProject, modelKey ?? 'active'],
    queryFn: async () => {
      if (!client) return null;
      try {
        const res = unwrap(await listModelsApiV1TrainingModelsGet(undefined, { client })) as
          | { rows?: Array<{ version?: string | number | null; applied?: boolean; threshold_weight?: number | null }> }
          | Array<{ version?: string | number | null; applied?: boolean; threshold_weight?: number | null }>;
        const list = Array.isArray(res) ? res : (res?.rows ?? []);
        const target =
          (modelKey ? list.find((m) => normModelKey(m.version) === normModelKey(modelKey)) : undefined) ??
          list.find((m) => m.applied) ??
          list[0];
        const tw = target?.threshold_weight;
        return typeof tw === 'number' && Number.isFinite(tw) ? tw : null;
      } catch {
        return null;
      }
    },
    enabled: Boolean(client) && threshold === undefined && storedThreshold === undefined,
    retry: false,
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
        <Activity className="w-6 h-6 mb-2 text-subtle" />
        <span>No scored pairs available. Run predict or scoring to generate distribution histogram.</span>
      </div>
    );
  }
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs px-1">
        <span className="text-muted-foreground font-semibold">Match Weight Distribution</span>
        <span className="font-mono text-primary tabular-nums">Current Threshold: {formatWeight(eff, true)}</span>
      </div>
      <VegaChart spec={histogramSpec} height={height} className="w-full" />
    </div>
  );
}

export function AccuracyCurvesViewer({
  evalMode = 'auto',
  isHtWeighted = false,
  height = 240,
}: {
  evalMode?: EvalDatasetMode | undefined;
  isHtWeighted?: boolean | undefined;
  height?: number | undefined;
}): React.JSX.Element {
  const showHt = isHtWeighted;
  const { client } = useEngine();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const activeVer = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const modelKey = activeVer != null ? String(activeVer) : undefined;
  const qParams = useMemo(
    () => ({
      ...(modelKey ? { model_version: modelKey } : {}),
      ...(evalMode !== 'auto' ? { evaluation_mode: evalMode } : {}),
    }),
    [modelKey, evalMode],
  );

  const { data: curvesBundle, isFetching } = useQuery({
    queryKey: [
      ...queryKeys.charts.spec('accuracy_curves', {
        project: selectedProject ?? undefined,
        modelVersion: modelKey,
        evaluation_mode: evalMode,
      }),
    ],
    queryFn: async () => {
      if (!client) {
        return {
          pr: null as VisualizationSpec | null,
          roc: null as VisualizationSpec | null,
          threshold: null as VisualizationSpec | null,
        };
      }
      const req = Object.keys(qParams).length > 0 ? qParams : undefined;
      const dashCurves = await getDashboardCurvesApiV1DashboardCurvesGet(req, { client })
        .then(unwrap)
        .catch(() => null);
      const prPts = Array.isArray(dashCurves?.precision_recall) ? dashCurves.precision_recall : [];
      const rocPts = Array.isArray(dashCurves?.roc) ? dashCurves.roc : [];
      const thrPts = Array.isArray(dashCurves?.threshold_selection) ? dashCurves.threshold_selection : [];
      return {
        pr: prPts.length > 0 ? buildCurveSpec(prPts, 'Recall', 'Precision', OKABE_ITO_PALETTE[0] ?? '#0072B2') : null,
        roc:
          rocPts.length > 0
            ? buildCurveSpec(rocPts, 'False Positive Rate', 'True Positive Rate', OKABE_ITO_PALETTE[1] ?? '#E69F00')
            : null,
        threshold:
          thrPts.length > 0
            ? buildCurveSpec(thrPts, 'Threshold Weight', 'F1 Score', OKABE_ITO_PALETTE[2] ?? '#009E73', false)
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
          {showHt && <span className="font-mono text-primary">HT Weighted</span>}
        </div>
        <VegaChart spec={curvesBundle?.pr ?? null} isLoading={isFetching} height={height} className="w-full" />
      </div>
      <div className="space-y-1" data-testid="roc-curve-panel">
        <div className="flex items-center justify-between text-xs px-1">
          <span className="text-muted-foreground font-semibold">ROC Curve</span>
          {showHt && <span className="font-mono text-primary">HT Weighted</span>}
        </div>
        <VegaChart spec={curvesBundle?.roc ?? null} isLoading={isFetching} height={height} className="w-full" />
      </div>
      {curvesBundle?.threshold && (
        <div className="space-y-1" data-testid="threshold-curve-panel">
          <div className="flex items-center justify-between text-xs px-1">
            <span className="text-muted-foreground font-semibold">Threshold Selection (F1 vs Weight)</span>
            {showHt && <span className="font-mono text-primary">HT Weighted</span>}
          </div>
          <VegaChart spec={curvesBundle.threshold} isLoading={isFetching} height={height} className="w-full" />
        </div>
      )}
    </SimpleGrid>
  );
}
