import React from 'react';
import { Badge, Group, Paper, SimpleGrid, Stack, Text } from '@mantine/core';
import { Sparkles } from 'lucide-react';
import { formatInt, formatProb } from '@/lib/format';
import { fmtCiRange, type CiBounds } from './AccuracyChartsAndKpis';

export interface OasisMetricsSummary {
  precision: number;
  recall: number;
  f1: number;
  tp: number;
  fp: number;
  fn: number;
  totalMatches: number;
  sampleSize: number;
  populationSize: number;
}

export function OasisMetricsCard({
  oasis,
  htF1Ci,
  htPrecisionCi,
  htRecallCi,
}: {
  oasis: OasisMetricsSummary | null;
  htF1Ci?: CiBounds | null | undefined;
  htPrecisionCi?: CiBounds | null | undefined;
  htRecallCi?: CiBounds | null | undefined;
}): React.JSX.Element | null {
  if (!oasis) return null;
  return (
    <Paper withBorder p="sm" data-testid="oasis-metrics-card">
      <Stack gap="xs">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <Sparkles size={14} aria-hidden="true" style={{ color: 'var(--mantine-color-teal-text)' }} />
            <Text size="xs" fw={600} tt="uppercase" c="dimmed">OASIS Active Inference Readout</Text>
            <Badge size="xs" variant="light" color="teal">AIPW Debiased</Badge>
          </Group>
          <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
            Sample: {formatInt(oasis.sampleSize)} / Pop: {formatInt(oasis.populationSize)}
          </Text>
        </Group>
        <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="xs">
          <div>
            <Text size="xs" c="dimmed">OASIS F1</Text>
            <Text
              fw={700}
              ff="monospace"
              className="tabular-nums"
              style={{ color: 'var(--mantine-color-blue-text)' }}
              data-testid="oasis-f1-value"
            >
              {formatProb(oasis.f1)}
            </Text>
            {htF1Ci ? (
              <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">HT 95% CI: {fmtCiRange(htF1Ci)}</Text>
            ) : null}
          </div>
          <div>
            <Text size="xs" c="dimmed">OASIS Precision</Text>
            <Text fw={700} ff="monospace" className="tabular-nums" data-testid="oasis-precision-value">
              {formatProb(oasis.precision)}
            </Text>
            {htPrecisionCi ? (
              <Text
                size="xs"
                c="dimmed"
                ff="monospace"
                className="tabular-nums"
              >HT 95% CI: {fmtCiRange(htPrecisionCi)}</Text>
            ) : null}
          </div>
          <div>
            <Text size="xs" c="dimmed">OASIS Recall</Text>
            <Text fw={700} ff="monospace" className="tabular-nums" data-testid="oasis-recall-value">
              {formatProb(oasis.recall)}
            </Text>
            {htRecallCi ? (
              <Text
                size="xs"
                c="dimmed"
                ff="monospace"
                className="tabular-nums"
              >HT 95% CI: {fmtCiRange(htRecallCi)}</Text>
            ) : null}
          </div>
          <div>
            <Text size="xs" c="dimmed">Est. True Matches</Text>
            <Text fw={700} ff="monospace" className="tabular-nums" data-testid="oasis-total-matches">
              {formatInt(Math.round(oasis.totalMatches))}
            </Text>
            <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
              TP {Math.round(oasis.tp).toLocaleString()} · FP {Math.round(oasis.fp).toLocaleString()} · FN{' '}
              {Math.round(oasis.fn).toLocaleString()}
            </Text>
          </div>
        </SimpleGrid>
      </Stack>
    </Paper>
  );
}
