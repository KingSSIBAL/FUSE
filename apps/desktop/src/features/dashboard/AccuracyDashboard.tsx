import React, { useState, useEffect, useRef } from 'react';
import { Alert, Badge, Button, Group, NativeSelect, Paper, SimpleGrid, Stack, Tabs, Text } from '@mantine/core';
import { isTauri } from '@tauri-apps/api/core';
import { save } from '@tauri-apps/plugin-dialog';
import { AlertCircle, Database, Download, Upload, FlaskConical } from 'lucide-react';
import { unwrap } from '@/api/client';
import { getEvaluationReportApiV1DashboardReportGet } from '@/api/generated/endpoints';
import type {
  EvaluationReportResponse,
  GetEvaluationReportApiV1DashboardReportGetEvaluationMode
} from '@/api/generated/model';
import { ModelDiffAndErrorsPanel } from '@/charts/ModelDiffAndErrorsPanel';
import { WaterfallChartViewer } from '@/charts/WaterfallChartViewer';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { downloadBlob } from '@/lib/download';
import { formatInt } from '@/lib/format';
import { showToast } from '@/lib/toast';
import {
  AccuracyCurvesViewer,
  fmt,
  fmtCiRange,
  formatF1Ci95,
  ScoreDistributionChart,
  useAccuracyKPIs,
  type EvalDatasetMode,
} from './AccuracyChartsAndKpis';
import { OasisMetricsCard } from './OasisMetricsCard';
import { PairwiseLabelImportModal } from './PairwiseLabelImportModal';

export { PairwiseLabelImportModal, WaterfallChartViewer };

export function AccuracyDashboard({
  inspectedPair: propPair, decisionThreshold, defaultEvalMode = 'auto',
}: {
  inspectedPair?: {
    uid_l: string |
    number;
    uid_r: string |
    number;
    src_l?: string |
    undefined;
    src_r?: string |
    undefined;
    matchWeight?: number |
    undefined
  } |
  null |
  undefined;
  decisionThreshold?: number | undefined;
  defaultEvalMode?: EvalDatasetMode | undefined;
} = {}): React.JSX.Element {
  const { client } = useEngine(), storedThreshold = useUIStore((s) => s.projectMetadata?.decisionThreshold);
  const [evalMode, setEvalMode] = useState<EvalDatasetMode>(defaultEvalMode);
  const [chartTab, setChartTab] = useState<string>(defaultEvalMode === 'holdout' ? 'curves' : 'distribution');
  const [fBeta, setFBeta] = useState<'0.5' | '1' | '2'>('1');
  const [showImp, setShowImp] = useState(false);
  const [reportFormat, setReportFormat] = useState<'html' | 'md'>('html');
  const [exportingReport, setExportingReport] = useState(false);
  const exportingRef = useRef(false);
  const exportSeqRef = useRef(0);

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    exportSeqRef.current += 1;
    exportingRef.current = false;
    setExportingReport(false);
  });

  useEffect(() => () => {
    exportSeqRef.current += 1;
    exportingRef.current = false;
  }, []);

  useEffect(() => {
    exportSeqRef.current += 1;
    exportingRef.current = false;
    setExportingReport(false);
    setEvalMode(defaultEvalMode);
    if (defaultEvalMode === 'holdout') setChartTab('curves');
  }, [selectedProject, defaultEvalMode]);

  const handleExportReport = async () => {
    if (!client || exportingRef.current) return;
    const isProjectStale = captureGuard();
    const seq = ++exportSeqRef.current;
    const isStale = () => isProjectStale() || exportSeqRef.current !== seq;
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
        if (isStale() || !pickedPath) return;
      }
      const effFmt: 'html' |
        'md' = pickedPath?.toLowerCase().endsWith('.md')
          ? 'md'
          : pickedPath?.toLowerCase().endsWith('.html')
            ? 'html'
            : reportFormat;
      const reportParams: {
        model_version?: string;
        evaluation_mode?: GetEvaluationReportApiV1DashboardReportGetEvaluationMode;
        destination_path?: string;
        format?: 'html' |
        'md'
      } = {
        ...(modelParam ? { model_version: modelParam } : {}),
        ...(evalMode !== 'auto' ? { evaluation_mode: evalMode } : {}),
        ...(pickedPath ? { destination_path: pickedPath, format: effFmt } : {}),
      };
      const res: EvaluationReportResponse = unwrap(
        await getEvaluationReportApiV1DashboardReportGet(
          Object.keys(reportParams).length > 0
            ? reportParams
            : undefined,
          { client }
        ),
      );
      if (isStale()) return;
      if (pickedPath) {
        showToast.success(`Exported evaluation report to ${pickedPath}.`);
        return;
      }
      const content = effFmt === 'md' ? res.markdown_report : res.html_report;
      const mime = effFmt === 'md' ? 'text/markdown;charset=utf-8' : 'text/html;charset=utf-8';
      const downloadName = `fuse_evaluation_report_v${cleanVer}.${effFmt}`;
      downloadBlob(content, downloadName, mime);
      showToast.success(`Exported evaluation report to ${downloadName}.`);
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Failed to export evaluation report', e);
    } finally {
      if (!isStale()) {
        exportingRef.current = false;
        setExportingReport(false);
      }
    }
  };

  const {
    metrics,
    error,
    selectedTruthCol,
    availColumns,
    cfgSources,
    targetSrc,
    setTargetSrc,
    loadKpis,
    handleTruthColChange,
    isSavingTruth
  } = useAccuracyKPIs(
    client,
    evalMode
  );
  const candidatePairs = useReviewStore((s) => s.candidatePairs);
  const activePairIndex = useReviewStore((s) => s.activePairIndex);
  const queueSource = useReviewStore((s) => s.queueSource);
  const revPair = queueSource !== 'holdout' &&
    candidatePairs.length > 0
    ? (candidatePairs[activePairIndex] ??
      candidatePairs[0])
    : null;
  const pair = propPair ??
    (revPair
      ? {
        uid_l: revPair.uid_l,
        uid_r: revPair.uid_r,
        src_l: revPair.src_l,
        src_r: revPair.src_r,
        matchWeight: revPair.matchWeight
      }
      : null);
  const isHtWeighted = evalMode === 'holdout' || metrics?.evaluationSource === 'holdout';
  const hasHoldoutDesign = Boolean(
    metrics && (
      metrics.f1Ci95 != null ||
      metrics.ci95 != null ||
      metrics.precisionCi95 != null ||
      metrics.recallCi95 != null ||
      metrics.hasHoldoutRound ||
      (metrics.effectiveSampleSize != null &&
        metrics.labelsCount > 0 &&
        Math.abs(metrics.effectiveSampleSize - metrics.labelsCount) > 1e-6)
    ),
  );
  const hasEval = Boolean(metrics &&
    (metrics.labelsCount > 0 ||
      (evalMode !== 'holdout' &&
        Boolean(metrics.truthCol))));
  const isPairwiseOnly = evalMode !== 'auto' || (hasEval && !metrics?.truthCol && !(metrics && metrics.b3F1 > 0));
  const hasB3 = hasEval && !isPairwiseOnly;
  const activeF = fBeta === '0.5'
    ? (metrics?.pairwiseF05 ??
      0)
    : fBeta === '2'
      ? (metrics?.pairwiseF2 ??
        0)
      : (metrics?.pairwiseF1 ??
        0);
  const truthOpts = [
    {
      value: '',
      label: 'None (Use Pairwise Labels)'
    },
    ...availColumns.map((c) => ({
      value: c,
      label: c
    }))
  ];
  if (selectedTruthCol &&
    !truthOpts.some((o) => o.value === selectedTruthCol))
    truthOpts.push({
      value: selectedTruthCol,
      label: selectedTruthCol
    });

  return (
    <Stack gap="sm">
      {error && <Alert color="orange" icon={<AlertCircle size={16} />}>Failed to load accuracy metrics: {error}</Alert>}
      <Paper withBorder p="sm">
        <Stack gap="xs">
          <Group justify="space-between" wrap="wrap" gap="xs">
            <Group gap="xs" wrap="wrap">
              <FlaskConical size={14} /><Text size="xs" fw={600}>Evaluation Dataset:</Text>
              <Group gap={4} role="group" aria-label="Evaluation dataset" data-testid="eval-dataset-toggle">
                <Button
                  size="compact-xs"
                  variant={evalMode === 'auto'
                    ? 'light'
                    : 'subtle'}
                  aria-pressed={evalMode === 'auto'}
                  data-testid="eval-mode-auto-btn"
                  onClick={() => setEvalMode('auto')}
                >Auto</Button>
                <Button
                  size="compact-xs"
                  color="grape"
                  variant={evalMode === 'holdout'
                    ? 'light'
                    : 'subtle'}
                  aria-pressed={evalMode === 'holdout'}
                  data-testid="eval-mode-holdout-btn"
                  onClick={() => {
                    setEvalMode('holdout');
                    setChartTab('curves');
                  }}
                >Holdout Evaluation (HT-weighted estimates)</Button>
                <Button
                  size="compact-xs"
                  variant={evalMode === 'training'
                    ? 'light'
                    : 'subtle'}
                  aria-pressed={evalMode === 'training'}
                  data-testid="eval-mode-training-btn"
                  onClick={() => setEvalMode('training')}
                >Training Pairs</Button>
              </Group>
              {isHtWeighted &&
                <Badge
                  size="xs"
                  color="grape"
                  variant="light"
                  data-testid="ht-unbiased-badge"
                >
                  {hasEval &&
                    !hasHoldoutDesign
                    ? 'Holdout Sample (Unweighted)'
                    : 'HT Weighted'}
                </Badge>}
            </Group>
            <Group gap="xs" wrap="wrap">
              <NativeSelect
                size="xs"
                aria-label="Evaluation report format"
                data-testid="eval-report-format-select"
                data={[
                  {
                    value: 'html',
                    label: 'HTML (.html)'
                  },
                  {
                    value: 'md',
                    label: 'Markdown (.md)'
                  }
                ]}
                value={reportFormat}
                onChange={(e) => setReportFormat(e.currentTarget.value === 'md'
                  ? 'md'
                  : 'html')}
              />
              <Button
                size="xs"
                variant="default"
                data-testid="export-eval-report-btn"
                loading={exportingReport}
                disabled={!client ||
                  exportingReport}
                leftSection={<Download size={14} />}
                onClick={() => {
                  void handleExportReport();
                }}
              >Export Evaluation Report</Button>
              <Button
                size="xs"
                variant="default"
                leftSection={<Upload size={14} />}
                onClick={() => setShowImp(true)}
              >Import Pairwise Labels</Button>
            </Group>
          </Group>
          <Group gap="xs" wrap="wrap">
            <Database size={14} /><Text size="xs" fw={600}>Ground-Truth Column:</Text>
            {cfgSources.length >= 2 && (
              <NativeSelect
                size="xs"
                aria-label="Ground-truth source"
                disabled={evalMode !== 'auto' ||
                  isSavingTruth}
                data={[
                  {
                    value: '__all__',
                    label: 'All matching sources'
                  },
                  ...cfgSources.map((s) => ({
                    value: s.name,
                    label: s.name
                  }))
                ]}
                value={targetSrc}
                onChange={(e) => setTargetSrc(e.currentTarget.value)}
              />
            )}
            <NativeSelect
              size="xs"
              aria-label="Ground-truth cluster column"
              disabled={evalMode !== 'auto' ||
                isSavingTruth}
              data={truthOpts}
              value={selectedTruthCol}
              onChange={(e) => {
                void handleTruthColChange(e.currentTarget.value);
              }}
            />
            <Text
              size="xs"
              c="dimmed"
              ff="monospace"
              className="tabular-nums"
            >Labels: {formatInt(metrics?.labelsCount ??
              0)}</Text>
            {isHtWeighted && hasEval && metrics?.responseRate != null && (
              <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums" data-testid="holdout-response-rate">
                Response rate: {(metrics.responseRate * 100).toFixed(1)}%{metrics.nUnsure > 0
                  ? ` (${formatInt(metrics.nUnsure)} unsure)`
                  : ''}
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
      <PairwiseLabelImportModal
        open={showImp}
        onClose={() => setShowImp(false)}
        client={client}
        defaultKind={evalMode === 'holdout'
          ? 'holdout'
          : 'imported'}
        onSuccess={loadKpis}
      />
      {metrics?.holdoutStale && (
        <Alert color="orange" role="status" icon={<AlertCircle size={16} />} data-testid="holdout-stale-alert">
          {metrics.holdoutStaleReason ??
            'Holdout sample is stale because blocking rules or source datasets changed. Resample a fresh holdout set.'}
        </Alert>
      )}
      {metrics &&
        !hasEval &&
        <Alert
          color="gray"
          role="status"
          aria-label="No ground-truth labels available"
        >
          {evalMode === 'holdout'
            ? 'No holdout annotations available yet. Generate and annotate a 4-band holdout dataset in Review to compute HT-weighted metric estimates.'
            : 'No ground-truth labels available for this project. Select a ground-truth column above or import/review pairs.'}
        </Alert>}
      <SimpleGrid cols={{ base: 2, lg: 4 }} spacing="sm" role="region" aria-label="Accuracy KPIs">
        <Paper withBorder p="sm" aria-label={`Pairwise F${fBeta} score: ${fmt(hasEval, activeF)}`}>
          <Group justify="space-between">
            <Text
              size="xs"
              c="dimmed"
              fw={600}
              tt="uppercase"
            >Pairwise F{fBeta} Score</Text>
            <Group
              gap={2}
              role="group"
              aria-label="F-beta weight selector"
            >
              {([
                '0.5',
                '1',
                '2'
              ] as const).map((b) => <Button
                key={b}
                size="compact-xs"
                variant={fBeta === b
                  ? 'light'
                  : 'subtle'}
                aria-pressed={fBeta === b}
                onClick={() => setFBeta(b)}
              >F{b}</Button>)}
            </Group>
          </Group>
          <Group
            gap="xs"
            align="baseline"
          >
            <Text
              size="xl"
              fw={700}
              ff="monospace"
              className="tabular-nums"
            >
              {fmt(
                hasEval,
                activeF
              )}
            </Text>
            {hasEval &&
              fBeta === '1' &&
              (metrics?.f1Ci95 != null ||
                metrics?.ci95 != null) &&
              <Text
                size="xs"
                c="dimmed"
                ff="monospace"
                className="tabular-nums"
                title="Approximate delta-method interval; coverage is not guaranteed to be exactly 95%."
                data-testid="ht-f1-ci95"
              >
                {formatF1Ci95(
                  activeF,
                  metrics.f1Ci95,
                  metrics.ci95
                )}
              </Text>}
          </Group>
          {hasEval &&
            fBeta === '1' &&
            metrics &&
            metrics.nUnsure > 0 &&
            metrics.f1ManskiLower != null &&
            metrics.f1ManskiUpper != null &&
            (
              <Text
                size="xs"
                c="dimmed"
                ff="monospace"
                className="tabular-nums"
                data-testid="holdout-manski-bounds"
              >Manski Unsure bounds: {fmtCiRange({
                lower: metrics.f1ManskiLower,
                upper: metrics.f1ManskiUpper
              })}</Text>
            )}
          <Group justify="space-between" align="flex-start" gap="xs">
            {([
              [
                'P',
                metrics?.pairwisePrecision,
                metrics?.precisionCi95,
                'ht-precision-ci95'
              ],
              [
                'R',
                metrics?.pairwiseRecall,
                metrics?.recallCi95,
                'ht-recall-ci95'
              ]
            ] as const).map(([lbl, val, ci, tid]) => (
              <div key={lbl}>
                <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">{lbl}: {fmt(hasEval, val)}</Text>
                {isHtWeighted &&
                  hasEval &&
                  ci &&
                  <Text
                    size="xs"
                    c="dimmed"
                    ff="monospace"
                    className="tabular-nums"
                    data-testid={tid}
                  >95% CI: {fmtCiRange(ci)}</Text>}
              </div>
            ))}
          </Group>
        </Paper>
        <Paper withBorder p="sm" aria-label={`Extended B-Cubed F1: ${fmt(hasB3, metrics?.b3F1)}`}>
          <Text
            size="xs"
            c="dimmed"
            fw={600}
            tt="uppercase"
          ><GlossaryTerm term="b_cubed">B-Cubed</GlossaryTerm> F1</Text>
          <Text size="xl" fw={700} ff="monospace" className="tabular-nums">{fmt(hasB3, metrics?.b3F1)}</Text>
          {isPairwiseOnly
            ? <Text
              size="xs"
              c="dimmed"
              ff="monospace"
            >Pairwise sample (no cluster graph)</Text>
            : <Group justify="space-between">
              <Text
                size="xs"
                c="dimmed"
                ff="monospace"
                className="tabular-nums"
              >B3 P: {fmt(
                hasB3,
                metrics?.b3Precision
              )}</Text>
              <Text
                size="xs"
                c="dimmed"
                ff="monospace"
                className="tabular-nums"
              >B3 R: {fmt(
                hasB3,
                metrics?.b3Recall
              )}</Text>
            </Group>}
        </Paper>
        <Paper
          withBorder
          p="sm"
          aria-label={`PR-AUC: ${fmt(
            hasEval,
            metrics?.prAuc
          )}, MCC: ${fmt(
            hasEval,
            metrics?.mcc
          )}`}
        >
          <Text size="xs" c="dimmed" fw={600} tt="uppercase">PR-AUC &amp; MCC</Text>
          <Text size="xl" fw={700} ff="monospace" className="tabular-nums">{fmt(hasEval, metrics?.prAuc)}</Text>
          <Group justify="space-between">
            <Text
              size="xs"
              c="dimmed"
              ff="monospace"
              className="tabular-nums"
            >MCC (φ): {fmt(
              hasEval,
              metrics?.mcc
            )}</Text>
            <Text
              size="xs"
              c="dimmed"
              ff="monospace"
              className="tabular-nums"
            >F2: {fmt(
              hasEval,
              metrics?.pairwiseF2
            )}</Text>
          </Group>
        </Paper>
        <Paper
          withBorder
          p="sm"
        >
          <Text
            size="xs"
            c="dimmed"
            fw={600}
            tt="uppercase"
          >Resolved Clusters</Text>
          <Text
            size="xl"
            fw={700}
            ff="monospace"
            className="tabular-nums"
          >
            {metrics
              ? formatInt(metrics.totalClusters)
              : '—'}
          </Text>
          <Text
            size="xs"
            c="dimmed"
            ff="monospace"
            className="tabular-nums"
          >
            {metrics
              ? (metrics.totalClusters > 0
                ? `Singletons: ${formatInt(metrics.totalSingletons)}`
                : 'Run Predict & Cluster')
              : '—'}
          </Text>
        </Paper>
      </SimpleGrid>
      <OasisMetricsCard
        oasis={metrics?.oasisMetrics ??
          null}
        htF1Ci={metrics?.ci95 ??
          null}
        htPrecisionCi={metrics?.precisionCi95 ??
          null}
        htRecallCi={metrics?.recallCi95 ??
          null}
      />
      <Paper withBorder p="sm">
        <Tabs keepMounted={false} value={chartTab} onChange={(v) => { if (v) setChartTab(v); }}>
          <Group justify="space-between" mb="xs">
            <Tabs.List aria-label="Accuracy chart views">
              <Tabs.Tab value="distribution">Weight Distribution &amp; Cutoff</Tabs.Tab>
              <Tabs.Tab value="curves">PR &amp; ROC Curves</Tabs.Tab>
              <Tabs.Tab value="waterfall">Bayesian Waterfall Breakdown</Tabs.Tab>
              <Tabs.Tab
                value="errors"
                data-testid="dashboard-errors-diff-tab"
              >Error Analysis &amp; Model Diff</Tabs.Tab>
            </Tabs.List>
            <Text size="xs" c="dimmed"><GlossaryTerm term="match_weight">Match weight</GlossaryTerm> evaluation</Text>
          </Group>
          <Tabs.Panel value="distribution">
            <ScoreDistributionChart
              threshold={decisionThreshold ??
                storedThreshold}
              height={250}
            />
          </Tabs.Panel>
          <Tabs.Panel value="curves">
            <AccuracyCurvesViewer
              evalMode={evalMode}
              isHtWeighted={isHtWeighted &&
                (!hasEval ||
                  hasHoldoutDesign)}
              height={250}
            />
          </Tabs.Panel>
          <Tabs.Panel value="waterfall">
            <WaterfallChartViewer
              height={250}
              {...(pair
                ? {
                  uid_l: pair.uid_l,
                  uid_r: pair.uid_r,
                  ...(pair.src_l
                    ? { src_l: pair.src_l }
                    : {}),
                  ...(pair.src_r
                    ? { src_r: pair.src_r }
                    : {}),
                  ...(pair.matchWeight !== undefined
                    ? { finalWeight: pair.matchWeight }
                    : {})
                }
                : {})}
            />
          </Tabs.Panel>
          <Tabs.Panel value="errors" pt="xs"><ModelDiffAndErrorsPanel defaultEvalMode={evalMode} /></Tabs.Panel>
        </Tabs>
      </Paper>
    </Stack>
  );
}
