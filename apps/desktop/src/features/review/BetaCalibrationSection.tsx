import React from 'react';
import { Badge, Button, Group, NumberInput, Paper, SimpleGrid, Stack, Switch, Table, Text, Title } from '@mantine/core';
import { CheckCircle2, Sliders } from 'lucide-react';
import type { BetaCalibrationResponse } from '@/api/generated/model';
import type { BetaCalibrationStatus } from './reviewDiagnostics';

function fmtPct(val: number | null): string {
  return val === null ? '—' : `${(val * 100).toFixed(2)}%`;
}

interface BetaCalibrationSectionProps {
  betaData: BetaCalibrationResponse | null;
  persistedBeta?: BetaCalibrationStatus | null | undefined;
  maxEta: number;
  excludeSuspected: boolean;
  loading: boolean;
  disabled: boolean;
  onMaxEtaChange: (val: number) => void;
  onExcludeSuspectedChange: (checked: boolean) => void;
  onFitBeta: () => void;
}

export function BetaCalibrationSection({
  betaData,
  persistedBeta = null,
  maxEta,
  excludeSuspected,
  loading,
  disabled,
  onMaxEtaChange,
  onExcludeSuspectedChange,
  onFitBeta,
}: BetaCalibrationSectionProps): React.JSX.Element {
  const bins = betaData?.reliability_bins ?? [];
  const isPersistedActive = Boolean(betaData?.persisted || persistedBeta);
  const effBeta = betaData
    ? {
        a: betaData.a,
        b: betaData.b,
        c: betaData.c,
        eta: betaData.eta,
        eceBefore: betaData.ece_before,
        eceAfter: betaData.ece_after,
      }
    : persistedBeta
      ? {
          a: persistedBeta.a,
          b: persistedBeta.b,
          c: persistedBeta.c,
          eta: persistedBeta.eta,
          eceBefore: persistedBeta.eceBefore,
          eceAfter: persistedBeta.eceAfter,
        }
      : null;
  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="sm">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <Sliders size={16} aria-hidden="true" color="var(--mantine-color-blue-text)" />
            <Title order={4} size="h5">
              Noise-Aware Beta Calibration
            </Title>
            {isPersistedActive && (
              <Badge
                size="xs"
                color="blue"
                leftSection={<CheckCircle2 size={11} aria-hidden="true" />}
                data-testid="beta-calibration-active-badge"
              >
                Beta Calibration Active
              </Badge>
            )}
          </Group>
          <Button
            size="xs"
            loading={loading}
            disabled={disabled || loading}
            onClick={onFitBeta}
            data-testid="fit-beta-btn"
          >
            Fit Beta Calibration
          </Button>
        </Group>
        <Group gap="sm" wrap="wrap" align="flex-end">
          <NumberInput
            size="xs"
            label="Max noise η"
            value={maxEta}
            min={0}
            max={0.49}
            step={0.05}
            decimalScale={2}
            w={110}
            onChange={(v) => onMaxEtaChange(typeof v === 'number' ? v : 0.3)}
          />
          <Switch
            size="xs"
            label="Exclude suspected mislabels"
            checked={excludeSuspected}
            onChange={(e) => onExcludeSuspectedChange(e.currentTarget.checked)}
          />
        </Group>
        {effBeta && (
          <Stack gap="xs" data-testid="beta-readout">
            <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="xs">
              <Paper withBorder p="xs">
                <Text size="xs" c="dimmed">
                  Beta (a, b, c)
                </Text>
                <Text size="xs" fw={700} ff="monospace">
                  {effBeta.a.toFixed(3)}, {effBeta.b.toFixed(3)}, {effBeta.c.toFixed(3)}
                </Text>
              </Paper>
              <Paper withBorder p="xs">
                <Text size="xs" c="dimmed">
                  Estimated Noise η
                </Text>
                <Text size="xs" fw={700} ff="monospace">
                  {fmtPct(effBeta.eta)}
                </Text>
              </Paper>
              <Paper withBorder p="xs">
                <Text size="xs" c="dimmed">
                  ECE (Before → After)
                </Text>
                <Text size="xs" fw={700} ff="monospace">
                  {effBeta.eceBefore !== null ? effBeta.eceBefore.toFixed(4) : '—'} →{' '}
                  {effBeta.eceAfter !== null ? effBeta.eceAfter.toFixed(4) : '—'}
                </Text>
              </Paper>
              {betaData && (
                <Paper withBorder p="xs">
                  <Text size="xs" c="dimmed">
                    Brier (Before → After)
                  </Text>
                  <Text size="xs" fw={700} ff="monospace">
                    {betaData.brier_before.toFixed(4)} → {betaData.brier_after.toFixed(4)}
                  </Text>
                </Paper>
              )}
            </SimpleGrid>
            {bins.length > 0 && (
              <Table withTableBorder fz="xs">
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th>Bin</Table.Th>
                    <Table.Th>Count</Table.Th>
                    <Table.Th>Mean Pred</Table.Th>
                    <Table.Th>Empirical Rate</Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {bins.map((b) => (
                    <Table.Tr key={`${b.bin_lower}-${b.bin_upper}`}>
                      <Table.Td ff="monospace">
                        [{b.bin_lower.toFixed(2)}, {b.bin_upper.toFixed(2)}]
                      </Table.Td>
                      <Table.Td ff="monospace">{b.count}</Table.Td>
                      <Table.Td ff="monospace">{b.mean_predicted.toFixed(3)}</Table.Td>
                      <Table.Td ff="monospace">{b.empirical_positive_rate.toFixed(3)}</Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            )}
          </Stack>
        )}
      </Stack>
    </Paper>
  );
}
