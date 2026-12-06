import React from 'react';
import { Button, Group, Paper, SimpleGrid, Text } from '@mantine/core';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { formatInt } from '@/lib/format';
import { type CiBounds, fmt, fmtCiRange, formatF1Ci95 } from './useAccuracyKPIs';

export interface AccuracyMetricsSnapshot {
  pairwisePrecision: number;
  pairwiseRecall: number;
  pairwiseF1: number;
  pairwiseF05: number;
  pairwiseF2: number;
  f1Ci95: number | null;
  ci95: CiBounds | null;
  f1ManskiLower: number | null;
  f1ManskiUpper: number | null;
  precisionCi95: CiBounds | null;
  recallCi95: CiBounds | null;
  nUnsure: number;
  mcc: number;
  prAuc: number;
  b3Precision: number;
  b3Recall: number;
  b3F1: number;
  totalClusters: number;
  totalSingletons: number;
}

interface AccuracyKpiGridProps {
  metrics: AccuracyMetricsSnapshot | null;
  hasEval: boolean;
  hasB3: boolean;
  isPairwiseOnly: boolean;
  isHtWeighted: boolean;
  fBeta: '0.5' | '1' | '2';
  onFBetaChange: (b: '0.5' | '1' | '2') => void;
}

export function AccuracyKpiGrid({
  metrics,
  hasEval,
  hasB3,
  isPairwiseOnly,
  isHtWeighted,
  fBeta,
  onFBetaChange,
}: AccuracyKpiGridProps): React.JSX.Element {
  const activeF =
    fBeta === '0.5'
      ? (metrics?.pairwiseF05 ?? 0)
      : fBeta === '2'
        ? (metrics?.pairwiseF2 ?? 0)
        : (metrics?.pairwiseF1 ?? 0);

  return (
    <SimpleGrid cols={{ base: 2, lg: 4 }} spacing="sm" role="region" aria-label="Accuracy KPIs">
      <Paper withBorder p="sm" aria-label={`Pairwise F${fBeta} score: ${fmt(hasEval, activeF)}`}>
        <Group justify="space-between">
          <Text size="xs" c="dimmed" fw={600} tt="uppercase">
            Pairwise F{fBeta} Score
          </Text>
          <Group gap={2} role="group" aria-label="F-beta weight selector">
            {(['0.5', '1', '2'] as const).map((b) => (
              <Button
                key={b}
                size="compact-xs"
                variant={fBeta === b ? 'light' : 'subtle'}
                aria-pressed={fBeta === b}
                onClick={() => onFBetaChange(b)}
              >
                F{b}
              </Button>
            ))}
          </Group>
        </Group>
        <Group gap="xs" align="baseline">
          <Text size="xl" fw={700} ff="monospace" className="tabular-nums">
            {fmt(hasEval, activeF)}
          </Text>
          {hasEval && fBeta === '1' && (metrics?.f1Ci95 != null || metrics?.ci95 != null) && (
            <Text
              size="xs"
              c="dimmed"
              ff="monospace"
              className="tabular-nums"
              title="Approximate delta-method interval; coverage is not guaranteed to be exactly 95%."
              data-testid="ht-f1-ci95"
            >
              {formatF1Ci95(activeF, metrics.f1Ci95, metrics.ci95)}
            </Text>
          )}
        </Group>
        {hasEval &&
          fBeta === '1' &&
          metrics &&
          metrics.nUnsure > 0 &&
          metrics.f1ManskiLower != null &&
          metrics.f1ManskiUpper != null && (
            <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums" data-testid="holdout-manski-bounds">
              Manski Unsure bounds: {fmtCiRange({ lower: metrics.f1ManskiLower, upper: metrics.f1ManskiUpper })}
            </Text>
          )}
        <Group justify="space-between" align="flex-start" gap="xs">
          {(
            [
              ['P', metrics?.pairwisePrecision, metrics?.precisionCi95, 'ht-precision-ci95'],
              ['R', metrics?.pairwiseRecall, metrics?.recallCi95, 'ht-recall-ci95'],
            ] as const
          ).map(([lbl, val, ci, tid]) => (
            <div key={lbl}>
              <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
                {lbl}: {fmt(hasEval, val)}
              </Text>
              {isHtWeighted && hasEval && ci && (
                <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums" data-testid={tid}>
                  95% CI: {fmtCiRange(ci)}
                </Text>
              )}
            </div>
          ))}
        </Group>
      </Paper>
      <Paper withBorder p="sm" aria-label={`Extended B-Cubed F1: ${fmt(hasB3, metrics?.b3F1)}`}>
        <Text size="xs" c="dimmed" fw={600} tt="uppercase">
          <GlossaryTerm term="b_cubed">B-Cubed</GlossaryTerm> F1
        </Text>
        <Text size="xl" fw={700} ff="monospace" className="tabular-nums">
          {fmt(hasB3, metrics?.b3F1)}
        </Text>
        {isPairwiseOnly ? (
          <Text size="xs" c="dimmed" ff="monospace">
            Pairwise sample (no cluster graph)
          </Text>
        ) : (
          <Group justify="space-between">
            <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
              B3 P: {fmt(hasB3, metrics?.b3Precision)}
            </Text>
            <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
              B3 R: {fmt(hasB3, metrics?.b3Recall)}
            </Text>
          </Group>
        )}
      </Paper>
      <Paper
        withBorder
        p="sm"
        aria-label={`PR-AUC: ${fmt(hasEval, metrics?.prAuc)}, MCC: ${fmt(hasEval, metrics?.mcc)}`}
      >
        <Text size="xs" c="dimmed" fw={600} tt="uppercase">
          PR-AUC &amp; MCC
        </Text>
        <Text size="xl" fw={700} ff="monospace" className="tabular-nums">
          {fmt(hasEval, metrics?.prAuc)}
        </Text>
        <Group justify="space-between">
          <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
            MCC (φ): {fmt(hasEval, metrics?.mcc)}
          </Text>
          <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
            F2: {fmt(hasEval, metrics?.pairwiseF2)}
          </Text>
        </Group>
      </Paper>
      <Paper withBorder p="sm">
        <Text size="xs" c="dimmed" fw={600} tt="uppercase">
          Resolved Clusters
        </Text>
        <Text size="xl" fw={700} ff="monospace" className="tabular-nums">
          {metrics ? formatInt(metrics.totalClusters) : '—'}
        </Text>
        <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
          {metrics
            ? metrics.totalClusters > 0
              ? `Singletons: ${formatInt(metrics.totalSingletons)}`
              : 'Run Predict & Cluster'
            : '—'}
        </Text>
      </Paper>
    </SimpleGrid>
  );
}
