import React, { useState } from 'react';
import { Alert, Button, Group, NativeSelect, TextInput } from '@mantine/core';
import { useQuery } from '@tanstack/react-query';
import type { VisualizationSpec } from 'vega-embed';
import { Activity, AlertCircle, Search, X } from 'lucide-react';
import { ApiError, unwrap } from '@/api/client';
import {
  getProjectConfigApiV1ProjectsConfigGet,
  previewScoredPairsApiV1PredictPairsGet,
  scorePairChartApiV1ChartsScorePairPost,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { VegaChart } from '@/charts/VegaChart';
import { useEngine } from '@/context/EngineContext';
import { formatWeight } from '@/lib/format';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';

interface PreviewPairRow {
  join_key_l: string | number;
  join_key_r: string | number;
  match_weight: number;
  match_probability: number;
  source_dataset_l?: string | null;
  source_dataset_r?: string | null;
}

export interface WaterfallChartViewerProps {
  finalWeight?: number | undefined;
  height?: number | undefined;
  uid_l?: string | number | undefined;
  uid_r?: string | number | undefined;
  src_l?: string | undefined;
  src_r?: string | undefined;
  modelVersion?: string | null | undefined;
}

export function WaterfallChartViewer({
  finalWeight, height = 260, uid_l, uid_r, src_l, src_r, modelVersion,
}: WaterfallChartViewerProps): React.JSX.Element {
  const { client } = useEngine(), selectedProject = useUIStore((s) => s.selectedProject);
  const activeVer = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const resolvedVer = modelVersion != null && modelVersion !== '' ? modelVersion : activeVer;
  const modelKey = resolvedVer != null && resolvedVer !== '' ? String(resolvedVer) : undefined;
  const holdoutInProgress = useReviewStore((s) => s.queueSource === 'holdout' &&
    s.candidatePairs.length > 0 &&
    s.labelledCount < s.candidatePairs.length);

  const [sel, setSel] = useState<{ proj: string | null; idx: number }>({ proj: selectedProject, idx: 0 });
  const [draft, setDraft] = useState<{
    proj: string |
    null;
    uidL: string;
    uidR: string;
    srcL: string;
    srcR: string
  }>({
    proj: selectedProject,
    uidL: '',
    uidR: '',
    srcL: '',
    srcR: ''
  });
  const propSig = `${String(uid_l ?? '')}:::${src_l ?? ''}:::${String(uid_r ?? '')}:::${src_r ?? ''}`;
  const [customPair, setCustomPair] = useState<{
    proj: string |
    null;
    propSig: string;
    uidL: string;
    uidR: string;
    srcL?: string |
    undefined;
    srcR?: string |
    undefined
  } |
    null>(null);

  const { data: sourceNames = [] } = useQuery({
    queryKey: [...queryKeys.projects.config(selectedProject ?? undefined), 'waterfall-sources'],
    queryFn: async () => {
      if (!client) return [];
      try {
        const cfg = unwrap(await getProjectConfigApiV1ProjectsConfigGet({ client }));
        return Array.isArray(cfg?.sources) ? cfg.sources.map((s) => (s?.name ?? '').trim()).filter(Boolean) : [];
      } catch {
        return [];
      }
    },
    enabled: Boolean(client) && !holdoutInProgress,
    retry: false,
  });

  const multiSource = sourceNames.length >= 2;
  const idx = sel.proj === selectedProject ? sel.idx : 0;
  const draftL = draft.proj === selectedProject ? draft.uidL : '';
  const draftR = draft.proj === selectedProject ? draft.uidR : '';
  const draftSrcL = draft.proj === selectedProject &&
    draft.srcL &&
    sourceNames.includes(draft.srcL)
    ? draft.srcL
    : (sourceNames[0] ??
      '');
  const draftSrcR = draft.proj === selectedProject &&
    draft.srcR &&
    sourceNames.includes(draft.srcR)
    ? draft.srcR
    : (sourceNames[1] ??
      sourceNames[0] ??
      '');
  const activeCustom = !holdoutInProgress &&
    customPair?.proj === selectedProject &&
    customPair.propSig === propSig
    ? customPair
    : null;
  const needsPreview = !activeCustom && (uid_l === undefined || uid_r === undefined);

  const { data: previewPairs = [] } = useQuery({
    queryKey: [...queryKeys.predict.all, 'pairs-preview', selectedProject, modelKey ?? 'active'],
    queryFn: async () => {
      if (!client) return [];
      try {
        const r = unwrap(await previewScoredPairsApiV1PredictPairsGet(
          {
            limit: 25,
            ...(modelKey
              ? { model_version: modelKey }
              : {})
          },
          { client }
        )) as { rows?: PreviewPairRow[] };
        return Array.isArray(r?.rows) ? r.rows : [];
      } catch {
        return [];
      }
    },
    enabled: Boolean(client) && needsPreview && !holdoutInProgress,
  });

  const safeIdx = idx < previewPairs.length ? idx : 0;
  const active = needsPreview && !holdoutInProgress ? (previewPairs[safeIdx] ?? null) : null;
  const effL = activeCustom ? activeCustom.uidL : (uid_l ?? active?.join_key_l);
  const effR = activeCustom ? activeCustom.uidR : (uid_r ?? active?.join_key_r);
  const effSrcL = activeCustom ? activeCustom.srcL : (src_l ?? active?.source_dataset_l ?? undefined);
  const effSrcR = activeCustom ? activeCustom.srcR : (src_r ?? active?.source_dataset_r ?? undefined);

  const { data: chartRes, isFetching } = useQuery({
    queryKey: [
      ...queryKeys.charts.spec(
        'waterfall',
        {
          record_l: effL !== undefined
            ? String(effL)
            : undefined,
          record_r: effR !== undefined
            ? String(effR)
            : undefined,
          modelVersion: modelKey
        }
      ),
      effSrcL, effSrcR, selectedProject, Boolean(activeCustom),
    ],
    queryFn: async (): Promise<{ spec: VisualizationSpec | null; error: string | null; blindLocked: boolean }> => {
      if (!client || effL === undefined || effR === undefined) return { spec: null, error: null, blindLocked: false };
      try {
        const r = unwrap(await scorePairChartApiV1ChartsScorePairPost({
          uid_l: String(effL),
          uid_r: String(effR),
          ...(effSrcL ? { src_l: effSrcL } : {}),
          ...(effSrcR ? { src_r: effSrcR } : {}),
          ...(modelKey ? { model_version: modelKey } : {}),
        }, { client })) as { spec?: VisualizationSpec };
        return { spec: r?.spec ?? null, error: null, blindLocked: false };
      } catch (err: unknown) {
        if (err instanceof ApiError && err.problem?.code === 'HOLDOUT_BLIND_LOCKED') {
          return { spec: null, error: null, blindLocked: true };
        }
        return {
          spec: null,
          error: activeCustom
            ? (err instanceof Error
              ? err.message
              : String(err))
            : null,
          blindLocked: false
        };
      }
    },
    enabled: Boolean(client) && !holdoutInProgress && effL !== undefined && effR !== undefined,
    retry: false,
  });

  const spec = chartRes?.spec ?? null;

  if (holdoutInProgress || chartRes?.blindLocked) {
    return (
      <div
        role="status"
        aria-label="No pair selected for waterfall breakdown"
        className="flex flex-col items-center justify-center p-8 border border-border rounded bg-muted/60 text-muted-foreground text-xs"
        style={{ minHeight: height }}
      >
        <Activity className="w-6 h-6 mb-2 text-subtle" />
        <span>
          Blind holdout active: waterfall breakdown and pair lookup are quarantined until holdout labeling completes.
        </span>
      </div>
    );
  }

  const submitLookup = (e: React.FormEvent) => {
    e.preventDefault();
    const l = draftL.trim(), r = draftR.trim();
    if (!l || !r) return;
    setCustomPair({
      proj: selectedProject,
      propSig,
      uidL: l,
      uidR: r,
      ...(multiSource && draftSrcL ? { srcL: draftSrcL } : {}),
      ...(multiSource && draftSrcR ? { srcR: draftSrcR } : {}),
    });
  };

  const net = activeCustom ? undefined : (finalWeight ?? active?.match_weight);
  const showEmpty = !spec && !isFetching && !chartRes?.error && (!needsPreview || !previewPairs.length);

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs px-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-muted-foreground font-semibold">Bayesian Evidence Breakdown</span>
          {needsPreview && previewPairs.length > 0 && (
            <NativeSelect
              size="xs"
              aria-label="Select candidate pair for waterfall breakdown"
              ff="monospace"
              value={String(safeIdx)}
              onChange={(e) => setSel({ proj: selectedProject, idx: Number(e.currentTarget.value) })}
              data={previewPairs.map((p, i) => ({
                value: String(i),
                label: `${p.source_dataset_l
                  ? `${p.source_dataset_l}:`
                  : ''}${String(p.join_key_l)} ↔ ${p.source_dataset_r
                    ? `${p.source_dataset_r}:`
                    : ''}${String(p.join_key_r)} (${formatWeight(
                      p.match_weight,
                      true
                    )})`,
              }))}
            />
          )}
        </div>
        {net !== undefined &&
          <span className="font-mono tabular-nums">Net Match Weight: <span className="font-bold text-primary">
            {formatWeight(
              net,
              true
            )}
          </span></span>}
      </div>
      <form onSubmit={submitLookup} className="px-1">
        <Group gap="xs" align="flex-end" wrap="wrap">
          {multiSource && (
            <NativeSelect
              size="xs"
              w={120}
              aria-label="Left source dataset"
              data={sourceNames}
              value={draftSrcL}
              onChange={(e) => setDraft({
                proj: selectedProject,
                uidL: draftL,
                uidR: draftR,
                srcL: e.currentTarget.value,
                srcR: draftSrcR
              })}
            />
          )}
          <TextInput
            size="xs"
            w={140}
            placeholder="uid_l"
            aria-label="Lookup left record ID"
            value={draftL}
            onChange={(e) => setDraft({
              proj: selectedProject,
              uidL: e.currentTarget.value,
              uidR: draftR,
              srcL: draftSrcL,
              srcR: draftSrcR
            })}
          />
          {multiSource && (
            <NativeSelect
              size="xs"
              w={120}
              aria-label="Right source dataset"
              data={sourceNames}
              value={draftSrcR}
              onChange={(e) => setDraft({
                proj: selectedProject,
                uidL: draftL,
                uidR: draftR,
                srcL: draftSrcL,
                srcR: e.currentTarget.value
              })}
            />
          )}
          <TextInput
            size="xs"
            w={140}
            placeholder="uid_r"
            aria-label="Lookup right record ID"
            value={draftR}
            onChange={(e) => setDraft({
              proj: selectedProject,
              uidL: draftL,
              uidR: e.currentTarget.value,
              srcL: draftSrcL,
              srcR: draftSrcR
            })}
          />
          <Button
            type="submit"
            size="xs"
            variant="default"
            disabled={!draftL.trim() ||
              !draftR.trim()}
            leftSection={<Search size={12} />}
          >Inspect Pair</Button>
          {activeCustom && (
            <Button
              type="button"
              size="xs"
              variant="subtle"
              leftSection={<X size={12} />}
              onClick={() => setCustomPair(null)}
            >Clear</Button>
          )}
        </Group>
      </form>
      {chartRes?.error && <Alert color="orange" icon={<AlertCircle size={14} />} role="alert">{chartRes.error}</Alert>}
      {showEmpty ? (
        <div
          role="status"
          aria-label="No pair selected for waterfall breakdown"
          className="flex flex-col items-center justify-center p-8 border border-border rounded bg-muted/60 text-muted-foreground text-xs"
          style={{ minHeight: height }}
        >
          <Activity className="w-6 h-6 mb-2 text-subtle" />
          <span>
            No pair selected for waterfall breakdown. Enter a pair above or select a candidate pair to inspect match
            weights.
          </span>
        </div>
      ) : (
        <VegaChart spec={spec} isLoading={isFetching} height={height} className="w-full" />
      )}
    </div>
  );
}
