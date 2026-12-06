import React, { useState, useEffect, useRef } from 'react';
import { Alert, Group, Paper, Stack, Tabs, Text } from '@mantine/core';
import { isTauri } from '@tauri-apps/api/core';
import { save } from '@tauri-apps/plugin-dialog';
import { AlertCircle } from 'lucide-react';
import { unwrap } from '@/api/client';
import { getEvaluationReportApiV1DashboardReportGet } from '@/api/generated/endpoints';
import type {
  EvaluationReportResponse,
  GetEvaluationReportApiV1DashboardReportGetEvaluationMode,
} from '@/api/generated/model';
import { ModelDiffAndErrorsPanel } from '@/charts/ModelDiffAndErrorsPanel';
import { WaterfallChartViewer } from '@/charts/WaterfallChartViewer';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { downloadBlob } from '@/lib/download';
import { showToast } from '@/lib/toast';
import {
  AccuracyCurvesViewer,
  ScoreDistributionChart,
  useAccuracyKPIs,
  type EvalDatasetMode,
} from './AccuracyChartsAndKpis';
import { AccuracyEvalControls } from './AccuracyEvalControls';
import { AccuracyKpiGrid } from './AccuracyKpiGrid';
import { OasisMetricsCard } from './OasisMetricsCard';
import { PairwiseLabelImportModal } from './PairwiseLabelImportModal';

export { PairwiseLabelImportModal, WaterfallChartViewer };

export function AccuracyDashboard({
  inspectedPair: propPair,
  decisionThreshold,
  defaultEvalMode = 'auto',
}: {
  inspectedPair?: {
    uid_l: string | number;
    uid_r: string | number;
    src_l?: string | undefined;
    src_r?: string | undefined;
    matchWeight?: number | undefined;
  } | null | undefined;
  decisionThreshold?: number | undefined;
  defaultEvalMode?: EvalDatasetMode | undefined;
} = {}): React.JSX.Element {
  const { client } = useEngine();
  const storedThreshold = useUIStore((s) => s.projectMetadata?.decisionThreshold);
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
        const filters =
          reportFormat === 'md'
            ? [{ name: 'Markdown Report', extensions: ['md'] }, { name: 'HTML Report', extensions: ['html'] }]
            : [{ name: 'HTML Report', extensions: ['html'] }, { name: 'Markdown Report', extensions: ['md'] }];
        pickedPath = await save({ defaultPath: defaultName, filters });
        if (isStale() || !pickedPath) return;
      }
      const effFmt: 'html' | 'md' = pickedPath?.toLowerCase().endsWith('.md')
        ? 'md'
        : pickedPath?.toLowerCase().endsWith('.html')
          ? 'html'
          : reportFormat;
      const reportParams: {
        model_version?: string;
        evaluation_mode?: GetEvaluationReportApiV1DashboardReportGetEvaluationMode;
        destination_path?: string;
        format?: 'html' | 'md';
      } = {
        ...(modelParam ? { model_version: modelParam } : {}),
        ...(evalMode !== 'auto' ? { evaluation_mode: evalMode } : {}),
        ...(pickedPath ? { destination_path: pickedPath, format: effFmt } : {}),
      };
      const res: EvaluationReportResponse = unwrap(
        await getEvaluationReportApiV1DashboardReportGet(
          Object.keys(reportParams).length > 0 ? reportParams : undefined,
          { client },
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
    isSavingTruth,
  } = useAccuracyKPIs(client, evalMode);
  const candidatePairs = useReviewStore((s) => s.candidatePairs);
  const activePairIndex = useReviewStore((s) => s.activePairIndex);
  const queueSource = useReviewStore((s) => s.queueSource);
  const revPair = queueSource !== 'holdout' && candidatePairs.length > 0 ? (candidatePairs[activePairIndex] ?? candidatePairs[0]) : null;
  const pair =
    propPair ??
    (revPair
      ? {
          uid_l: revPair.uid_l,
          uid_r: revPair.uid_r,
          src_l: revPair.src_l,
          src_r: revPair.src_r,
          matchWeight: revPair.matchWeight,
        }
      : null);
  const isHtWeighted = evalMode === 'holdout' || metrics?.evaluationSource === 'holdout';
  const hasHoldoutDesign = Boolean(
    metrics &&
      (metrics.f1Ci95 != null ||
        metrics.ci95 != null ||
        metrics.precisionCi95 != null ||
        metrics.recallCi95 != null ||
        metrics.hasHoldoutRound ||
        (metrics.effectiveSampleSize != null &&
          metrics.labelsCount > 0 &&
          Math.abs(metrics.effectiveSampleSize - metrics.labelsCount) > 1e-6)),
  );
  const hasEval = Boolean(metrics && (metrics.labelsCount > 0 || (evalMode !== 'holdout' && Boolean(metrics.truthCol))));
  const isPairwiseOnly = evalMode !== 'auto' || (hasEval && !metrics?.truthCol && !(metrics && metrics.b3F1 > 0));
  const hasB3 = hasEval && !isPairwiseOnly;
  const truthOpts = [
    { value: '', label: 'None (Use Pairwise Labels)' },
    ...availColumns.map((c) => ({ value: c, label: c })),
  ];
  if (selectedTruthCol && !truthOpts.some((o) => o.value === selectedTruthCol)) {
    truthOpts.push({ value: selectedTruthCol, label: selectedTruthCol });
  }

  return (
    <Stack gap="sm">
      {error && <Alert color="orange" icon={<AlertCircle size={16} />}>Failed to load accuracy metrics: {error}</Alert>}
      <AccuracyEvalControls
        evalMode={evalMode}
        onSelectAuto={() => setEvalMode('auto')}
        onSelectHoldout={() => {
          setEvalMode('holdout');
          setChartTab('curves');
        }}
        onSelectTraining={() => setEvalMode('training')}
        isHtWeighted={isHtWeighted}
        hasEval={hasEval}
        hasHoldoutDesign={hasHoldoutDesign}
        reportFormat={reportFormat}
        onReportFormatChange={setReportFormat}
        exportingReport={exportingReport}
        hasClient={Boolean(client)}
        onExportReport={() => void handleExportReport()}
        onOpenImport={() => setShowImp(true)}
        cfgSources={cfgSources}
        targetSrc={targetSrc}
        onTargetSrcChange={setTargetSrc}
        truthOpts={truthOpts}
        selectedTruthCol={selectedTruthCol}
        onTruthColChange={(col) => void handleTruthColChange(col)}
        isSavingTruth={isSavingTruth}
        labelsCount={metrics?.labelsCount ?? 0}
        responseRate={metrics?.responseRate}
        nUnsure={metrics?.nUnsure ?? 0}
      />
      <PairwiseLabelImportModal
        open={showImp}
        onClose={() => setShowImp(false)}
        client={client}
        defaultKind={evalMode === 'holdout' ? 'holdout' : 'imported'}
        onSuccess={loadKpis}
      />
      {metrics?.holdoutStale && (
        <Alert color="orange" role="status" icon={<AlertCircle size={16} />} data-testid="holdout-stale-alert">
          {metrics.holdoutStaleReason ??
            'Holdout sample is stale because blocking rules or source datasets changed. Resample a fresh holdout set.'}
        </Alert>
      )}
      {metrics && !hasEval && (
        <Alert color="gray" role="status" aria-label="No ground-truth labels available">
          {evalMode === 'holdout'
            ? 'No holdout annotations available yet. Generate and annotate a 4-band holdout dataset in Review to compute HT-weighted metric estimates.'
            : 'No ground-truth labels available for this project. Select a ground-truth column above or import/review pairs.'}
        </Alert>
      )}
      <AccuracyKpiGrid
        metrics={metrics}
        hasEval={hasEval}
        hasB3={hasB3}
        isPairwiseOnly={isPairwiseOnly}
        isHtWeighted={isHtWeighted}
        fBeta={fBeta}
        onFBetaChange={setFBeta}
      />
      <OasisMetricsCard
        oasis={metrics?.oasisMetrics ?? null}
        htF1Ci={metrics?.ci95 ?? null}
        htPrecisionCi={metrics?.precisionCi95 ?? null}
        htRecallCi={metrics?.recallCi95 ?? null}
      />
      <Paper withBorder p="sm">
        <Tabs keepMounted={false} value={chartTab} onChange={(v) => { if (v) setChartTab(v); }}>
          <Group justify="space-between" mb="xs">
            <Tabs.List aria-label="Accuracy chart views">
              <Tabs.Tab value="distribution">Weight Distribution &amp; Cutoff</Tabs.Tab>
              <Tabs.Tab value="curves">PR &amp; ROC Curves</Tabs.Tab>
              <Tabs.Tab value="waterfall">Bayesian Waterfall Breakdown</Tabs.Tab>
              <Tabs.Tab value="errors" data-testid="dashboard-errors-diff-tab">
                Error Analysis &amp; Model Diff
              </Tabs.Tab>
            </Tabs.List>
            <Text size="xs" c="dimmed">
              <GlossaryTerm term="match_weight">Match weight</GlossaryTerm> evaluation
            </Text>
          </Group>
          <Tabs.Panel value="distribution">
            <ScoreDistributionChart threshold={decisionThreshold ?? storedThreshold} height={250} />
          </Tabs.Panel>
          <Tabs.Panel value="curves">
            <AccuracyCurvesViewer
              evalMode={evalMode}
              isHtWeighted={isHtWeighted && (!hasEval || hasHoldoutDesign)}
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
                    ...(pair.src_l ? { src_l: pair.src_l } : {}),
                    ...(pair.src_r ? { src_r: pair.src_r } : {}),
                    ...(pair.matchWeight !== undefined ? { finalWeight: pair.matchWeight } : {}),
                  }
                : {})}
            />
          </Tabs.Panel>
          <Tabs.Panel value="errors" pt="xs">
            <ModelDiffAndErrorsPanel defaultEvalMode={evalMode} />
          </Tabs.Panel>
        </Tabs>
      </Paper>
    </Stack>
  );
}
