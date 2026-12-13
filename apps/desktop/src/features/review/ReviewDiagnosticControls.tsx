import React from 'react';
import { Alert, Badge, Group, Paper, SimpleGrid, Stack, Switch, Text } from '@mantine/core';
import { AlertTriangle, Check, HelpCircle, X } from 'lucide-react';
import type { OasisActiveInferenceMetrics } from '@/api/generated/model';
import {
  classifyLttZone,
  type BayesFactorMonotonicityState,
  type CertifiedLttThresholds,
} from './reviewDiagnostics';

function fmtMetric(val: number | undefined): string {
  return typeof val === 'number' && Number.isFinite(val) ? val.toFixed(3) : '—';
}

export function OasisMetricsReadout({
  metrics,
}: {
  metrics: OasisActiveInferenceMetrics;
}): React.JSX.Element {
  const sampleSize = typeof metrics.sample_size === 'number' && Number.isFinite(metrics.sample_size)
    ? metrics.sample_size
    : 0;
  const popSize = typeof metrics.population_size === 'number' && Number.isFinite(metrics.population_size)
    ? metrics.population_size
    : 0;
  const hasSample = sampleSize > 0;
  const f1Str = fmtMetric(metrics.f1);
  const precStr = fmtMetric(metrics.precision);
  const recStr = fmtMetric(metrics.recall);
  const sampleStr = `${sampleSize.toLocaleString('en-US')} / ${popSize.toLocaleString('en-US')}`;

  return (
    <Paper
      withBorder
      p="xs"
      radius="sm"
      role="region"
      aria-label="OASIS Active-Inference Metrics"
      data-testid="oasis-metrics-readout"
    >
      <Stack gap="xs">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Text size="xs" fw={700}>
            OASIS Active-Inference Metrics
          </Text>
          <Badge
            size="xs"
            color={hasSample ? 'blue' : 'gray'}
            variant="light"
            data-testid="oasis-sample-badge"
          >
            {hasSample ? 'Active Labeled Sample' : 'Plug-in Estimate (sample_size = 0)'}
          </Badge>
        </Group>
        <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="xs">
          <Paper withBorder p="xs" aria-label={`OASIS F1: ${f1Str}`}>
            <Text size="xs" c="dimmed" fw={600}>
              OASIS F1
            </Text>
            <Text size="sm" fw={700} ff="monospace" className="tabular-nums">
              {f1Str}
            </Text>
          </Paper>
          <Paper withBorder p="xs" aria-label={`OASIS Precision: ${precStr}`}>
            <Text size="xs" c="dimmed" fw={600}>
              Precision
            </Text>
            <Text size="sm" fw={700} ff="monospace" className="tabular-nums">
              {precStr}
            </Text>
          </Paper>
          <Paper withBorder p="xs" aria-label={`OASIS Recall: ${recStr}`}>
            <Text size="xs" c="dimmed" fw={600}>
              Recall
            </Text>
            <Text size="sm" fw={700} ff="monospace" className="tabular-nums">
              {recStr}
            </Text>
          </Paper>
          <Paper withBorder p="xs" aria-label={`OASIS Sample vs Population: ${sampleStr}`}>
            <Text size="xs" c="dimmed" fw={600}>
              Sample / Population
            </Text>
            <Text size="sm" fw={700} ff="monospace" className="tabular-nums">
              {sampleStr}
            </Text>
          </Paper>
        </SimpleGrid>
      </Stack>
    </Paper>
  );
}

export function BayesMonotonicityAlert({
  monotonicity,
}: {
  monotonicity: BayesFactorMonotonicityState | null;
}): React.JSX.Element | null {
  if (!monotonicity || (monotonicity.isMonotonic && monotonicity.warningCount === 0)) {
    return null;
  }
  const count = monotonicity.warningCount > 0 ? monotonicity.warningCount : monotonicity.warnings.length;
  return (
    <Alert
      color="orange"
      icon={<AlertTriangle size={16} />}
      title={`Bayes-Factor Monotonicity Warning (${count})`}
      role="alert"
      data-testid="bayes-monotonicity-warning"
    >
      <Stack gap={4}>
        <Text size="xs">
          Non-monotonic comparison level-weight inversions detected in active model diagnostics:
        </Text>
        {monotonicity.warnings.length > 0 && (
          <ul className="list-disc pl-4 text-xs space-y-0.5">
            {monotonicity.warnings.map((w, idx) => (
              <li key={`${w.comparison}-${idx}`}>
                <span className="font-mono font-semibold">{w.comparison}</span>: {w.message}
              </li>
            ))}
          </ul>
        )}
      </Stack>
    </Alert>
  );
}

export function LttZoneBadge({
  probability,
  ltt,
  scoresVisible,
}: {
  probability: number | null | undefined;
  ltt: CertifiedLttThresholds | null;
  scoresVisible: boolean;
}): React.JSX.Element | null {
  if (!scoresVisible || !ltt || probability === null || probability === undefined || !Number.isFinite(probability)) {
    return null;
  }
  const zone = classifyLttZone(probability, ltt);
  const pct = (probability * 100).toFixed(1);
  if (zone === 'auto_accept') {
    return (
      <Badge
        size="xs"
        color="blue"
        variant="light"
        leftSection={<Check size={12} aria-hidden="true" />}
        aria-label={`LTT Zone: Auto-Accept (p=${pct}%, >= ${(ltt.tauHi * 100).toFixed(1)}%)`}
        data-testid="ltt-pair-zone-badge"
      >
        Auto-Accept ({pct}%)
      </Badge>
    );
  }
  if (zone === 'auto_reject') {
    return (
      <Badge
        size="xs"
        color="orange"
        variant="light"
        leftSection={<X size={12} aria-hidden="true" />}
        aria-label={`LTT Zone: Auto-Reject (p=${pct}%, <= ${(ltt.tauLo * 100).toFixed(1)}%)`}
        data-testid="ltt-pair-zone-badge"
      >
        Auto-Reject ({pct}%)
      </Badge>
    );
  }
  return (
    <Badge
      size="xs"
      color="gray"
      variant="light"
      leftSection={<HelpCircle size={12} aria-hidden="true" />}
      aria-label={`LTT Zone: Clerical Review (p=${pct}%)`}
      data-testid="ltt-pair-zone-badge"
    >
      Clerical ({pct}%)
    </Badge>
  );
}

export function RoundSamplingOptions({
  samplingStrategy,
  onSamplingStrategyChange,
  lttClericalOnly,
  onLttClericalOnlyChange,
  certifiedLtt,
}: {
  samplingStrategy: 'cte' | 'oasis';
  onSamplingStrategyChange: (strategy: 'cte' | 'oasis') => void;
  lttClericalOnly: boolean;
  onLttClericalOnlyChange: (checked: boolean) => void;
  certifiedLtt: CertifiedLttThresholds | null;
}): React.JSX.Element {
  return (
    <Group gap="md" wrap="wrap" data-testid="round-sampling-options">
      <Switch
        size="xs"
        label="OASIS F1 propensity sampling"
        checked={samplingStrategy === 'oasis'}
        onChange={(e) => onSamplingStrategyChange(e.currentTarget.checked ? 'oasis' : 'cte')}
        data-testid="oasis-sampling-switch"
      />
      {certifiedLtt && (
        <Switch
          size="xs"
          label={`LTT clerical-zone filter (${certifiedLtt.tauLo.toFixed(2)}–${certifiedLtt.tauHi.toFixed(2)})`}
          checked={lttClericalOnly}
          onChange={(e) => onLttClericalOnlyChange(e.currentTarget.checked)}
          data-testid="ltt-clerical-only-switch"
        />
      )}
    </Group>
  );
}
