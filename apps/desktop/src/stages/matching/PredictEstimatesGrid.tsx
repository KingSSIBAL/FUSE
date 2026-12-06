import React from 'react';
import { Badge, Card, Group, NumberInput, SimpleGrid, Slider, Switch, Text } from '@mantine/core';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { PreflightFeasibilityAlert, type PreflightFeasibilityInfo } from '@/features/matching/TrainingOptionsPanel';

const SLIDER_MARKS = [-20, 0, 20, 40].map((v) => ({ value: v, label: v > 0 ? `+${v}` : String(v) }));

const formatCutoffProb = (th: number): string => {
  const p = 1 / (1 + 2 ** -th);
  return p > 0.999 ? '>99.9%' : p < 0.001 ? '<0.1%' : `~${(p * 100).toFixed(1)}%`;
};

export interface PredictThresholdControlsProps {
  threshold: number;
  autoThreshold: boolean;
  isLocked: boolean;
  estimates: { pairs: number; clusters: number; singletons: number; isScored: boolean };
  preflightInfo: PreflightFeasibilityInfo;
  onAutoThresholdChange: (checked: boolean) => void;
  onThresholdChange: (val: number) => void;
}

export function PredictThresholdControls({
  threshold,
  autoThreshold,
  isLocked,
  estimates,
  preflightInfo,
  onAutoThresholdChange,
  onThresholdChange,
}: PredictThresholdControlsProps): React.JSX.Element {
  return (
    <>
      <Group justify="space-between">
        <Group gap="sm">
          <Text size="xs" fw={600}>
            <GlossaryTerm term="match_weight">Match weight</GlossaryTerm> cutoff threshold
          </Text>
          <Switch
            size="xs"
            label="Auto threshold"
            aria-label="Auto threshold"
            disabled={isLocked}
            checked={autoThreshold}
            onChange={(e) => onAutoThresholdChange(e.currentTarget.checked)}
          />
        </Group>
        <Group gap="xs">
          <Badge variant="light" ff="monospace" className="tabular-nums">
            {formatCutoffProb(threshold)} prob
          </Badge>
          <NumberInput
            size="xs"
            w={95}
            min={-60}
            max={60}
            step={0.1}
            decimalScale={1}
            disabled={autoThreshold || isLocked}
            aria-label="Match weight cutoff threshold"
            value={threshold}
            onChange={(v) => {
              if (typeof v === 'number' && Number.isFinite(v)) onThresholdChange(v);
            }}
          />
        </Group>
      </Group>
      <Slider
        min={threshold < -20 ? Math.max(-60, Math.floor(threshold)) : -20}
        max={threshold > 40 ? Math.min(60, Math.ceil(threshold)) : 40}
        step={0.1}
        disabled={autoThreshold || isLocked}
        value={threshold}
        onChange={onThresholdChange}
        aria-label="Match weight slider"
        thumbLabel="Match weight slider"
        marks={SLIDER_MARKS}
        mb="md"
      />
      <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="xs">
        <Card withBorder padding="xs">
          <Text size="xs" c="dimmed">
            {estimates.isScored ? 'Candidate pairs above cutoff' : 'Blocked candidate pairs (pre-score)'}
          </Text>
          <Text fw={700} ff="monospace" className="tabular-nums">
            {estimates.pairs.toLocaleString()} pairs
          </Text>
        </Card>
        <Card withBorder padding="xs">
          <Text size="xs" c="dimmed">
            Multi-record clusters
          </Text>
          <Text fw={700} ff="monospace" className="tabular-nums">
            {estimates.isScored ? `${estimates.clusters.toLocaleString()} clusters` : 'Run Predict first'}
          </Text>
        </Card>
        <Card withBorder padding="xs">
          <Text size="xs" c="dimmed">
            Unlinked singletons
          </Text>
          <Text fw={700} ff="monospace" className="tabular-nums">
            {estimates.isScored ? `${estimates.singletons.toLocaleString()} singletons` : 'Run Predict first'}
          </Text>
        </Card>
      </SimpleGrid>
      <PreflightFeasibilityAlert info={preflightInfo} />
    </>
  );
}
