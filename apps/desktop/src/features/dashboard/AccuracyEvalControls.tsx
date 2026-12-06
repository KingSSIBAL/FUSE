import React from 'react';
import { Badge, Button, Group, NativeSelect, Paper, Stack, Text } from '@mantine/core';
import { Database, Download, FlaskConical, Upload } from 'lucide-react';
import { formatInt } from '@/lib/format';
import type { ConfigSourceMeta, EvalDatasetMode } from './useAccuracyKPIs';

interface AccuracyEvalControlsProps {
  evalMode: EvalDatasetMode;
  onSelectAuto: () => void;
  onSelectHoldout: () => void;
  onSelectTraining: () => void;
  isHtWeighted: boolean;
  hasEval: boolean;
  hasHoldoutDesign: boolean;
  reportFormat: 'html' | 'md';
  onReportFormatChange: (fmt: 'html' | 'md') => void;
  exportingReport: boolean;
  hasClient: boolean;
  onExportReport: () => void;
  onOpenImport: () => void;
  cfgSources: ConfigSourceMeta[];
  targetSrc: string;
  onTargetSrcChange: (src: string) => void;
  truthOpts: Array<{ value: string; label: string }>;
  selectedTruthCol: string;
  onTruthColChange: (col: string) => void;
  isSavingTruth: boolean;
  labelsCount: number;
  responseRate: number | null | undefined;
  nUnsure: number;
}

export function AccuracyEvalControls({
  evalMode,
  onSelectAuto,
  onSelectHoldout,
  onSelectTraining,
  isHtWeighted,
  hasEval,
  hasHoldoutDesign,
  reportFormat,
  onReportFormatChange,
  exportingReport,
  hasClient,
  onExportReport,
  onOpenImport,
  cfgSources,
  targetSrc,
  onTargetSrcChange,
  truthOpts,
  selectedTruthCol,
  onTruthColChange,
  isSavingTruth,
  labelsCount,
  responseRate,
  nUnsure,
}: AccuracyEvalControlsProps): React.JSX.Element {
  return (
    <Paper withBorder p="sm">
      <Stack gap="xs">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs" wrap="wrap">
            <FlaskConical size={14} />
            <Text size="xs" fw={600}>
              Evaluation Dataset:
            </Text>
            <Group gap={4} role="group" aria-label="Evaluation dataset" data-testid="eval-dataset-toggle">
              <Button
                size="compact-xs"
                variant={evalMode === 'auto' ? 'light' : 'subtle'}
                aria-pressed={evalMode === 'auto'}
                data-testid="eval-mode-auto-btn"
                onClick={onSelectAuto}
              >
                Auto
              </Button>
              <Button
                size="compact-xs"
                color="grape"
                variant={evalMode === 'holdout' ? 'light' : 'subtle'}
                aria-pressed={evalMode === 'holdout'}
                data-testid="eval-mode-holdout-btn"
                onClick={onSelectHoldout}
              >
                Holdout Evaluation (HT-weighted estimates)
              </Button>
              <Button
                size="compact-xs"
                variant={evalMode === 'training' ? 'light' : 'subtle'}
                aria-pressed={evalMode === 'training'}
                data-testid="eval-mode-training-btn"
                onClick={onSelectTraining}
              >
                Training Pairs
              </Button>
            </Group>
            {isHtWeighted && (
              <Badge size="xs" color="grape" variant="light" data-testid="ht-unbiased-badge">
                {hasEval && !hasHoldoutDesign ? 'Holdout Sample (Unweighted)' : 'HT Weighted'}
              </Badge>
            )}
          </Group>
          <Group gap="xs" wrap="wrap">
            <NativeSelect
              size="xs"
              aria-label="Evaluation report format"
              data-testid="eval-report-format-select"
              data={[
                { value: 'html', label: 'HTML (.html)' },
                { value: 'md', label: 'Markdown (.md)' },
              ]}
              value={reportFormat}
              onChange={(e) => onReportFormatChange(e.currentTarget.value === 'md' ? 'md' : 'html')}
            />
            <Button
              size="xs"
              variant="default"
              data-testid="export-eval-report-btn"
              loading={exportingReport}
              disabled={!hasClient || exportingReport}
              leftSection={<Download size={14} />}
              onClick={onExportReport}
            >
              Export Evaluation Report
            </Button>
            <Button size="xs" variant="default" leftSection={<Upload size={14} />} onClick={onOpenImport}>
              Import Pairwise Labels
            </Button>
          </Group>
        </Group>
        <Group gap="xs" wrap="wrap">
          <Database size={14} />
          <Text size="xs" fw={600}>
            Ground-Truth Column:
          </Text>
          {cfgSources.length >= 2 && (
            <NativeSelect
              size="xs"
              aria-label="Ground-truth source"
              disabled={evalMode !== 'auto' || isSavingTruth}
              data={[
                { value: '__all__', label: 'All matching sources' },
                ...cfgSources.map((s) => ({ value: s.name, label: s.name })),
              ]}
              value={targetSrc}
              onChange={(e) => onTargetSrcChange(e.currentTarget.value)}
            />
          )}
          <NativeSelect
            size="xs"
            aria-label="Ground-truth cluster column"
            disabled={evalMode !== 'auto' || isSavingTruth}
            data={truthOpts}
            value={selectedTruthCol}
            onChange={(e) => onTruthColChange(e.currentTarget.value)}
          />
          <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
            Labels: {formatInt(labelsCount)}
          </Text>
          {isHtWeighted && hasEval && responseRate != null && (
            <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums" data-testid="holdout-response-rate">
              Response rate: {(responseRate * 100).toFixed(1)}%
              {nUnsure > 0 ? ` (${formatInt(nUnsure)} unsure)` : ''}
            </Text>
          )}
        </Group>
        {isHtWeighted && hasEval && (
          <Text size="xs" c="dimmed" data-testid="holdout-estimator-scope">
            {hasHoldoutDesign
              ? 'HT-expanded confusion totals are design-unbiased under the stratified sampling assumptions; ' +
                'precision, recall, F1, and AUC are ratio estimates, not generally unbiased. Estimates cover ' +
                'blocker-generated eligible candidate pairs only—not all possible pairs or blocker recall.'
              : 'Standalone holdout imports lack stratified sampling-design metadata and are evaluated with ' +
                'unit weights over an unknown sampling scope (not HT-expanded over blocker-generated candidate pairs).'}
          </Text>
        )}
      </Stack>
    </Paper>
  );
}
