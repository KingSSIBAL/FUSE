import React from 'react';
import { Badge, Button, Group, Paper, Stack, Switch, Table, Text, Title } from '@mantine/core';
import { AlertTriangle, CheckCircle2, RefreshCw } from 'lucide-react';
import type { LabelNoiseItem, LabelNoiseResponse } from '@/api/generated/model';

interface LabelNoiseSectionProps {
  noiseData: LabelNoiseResponse | null;
  visibleNoiseItems: LabelNoiseItem[];
  suspectedOnly: boolean;
  cleanlabExcludedCount?: number | undefined;
  loading: boolean;
  disabled: boolean;
  onSuspectedOnlyChange: (checked: boolean) => void;
  onScanNoise: () => void;
}

export function LabelNoiseSection({
  noiseData,
  visibleNoiseItems,
  suspectedOnly,
  cleanlabExcludedCount = 0,
  loading,
  disabled,
  onSuspectedOnlyChange,
  onScanNoise,
}: LabelNoiseSectionProps): React.JSX.Element {
  const suspectedCount = noiseData?.suspected_count ?? 0;
  const totalLabeled = noiseData?.total_labeled ?? 0;
  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="sm">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <AlertTriangle size={16} aria-hidden="true" color="var(--mantine-color-orange-text)" />
            <Title order={4} size="h5">
              Suspected Mislabels (Confident Learning)
            </Title>
            {noiseData && (
              <Badge size="xs" color={suspectedCount > 0 ? 'orange' : 'blue'}>
                {suspectedCount} suspected / {totalLabeled} labeled
              </Badge>
            )}
            {cleanlabExcludedCount > 0 && (
              <Badge size="xs" color="blue" variant="light" data-testid="cleanlab-excluded-badge">
                Cleanlab excluded {cleanlabExcludedCount} on retrain
              </Badge>
            )}
          </Group>
          <Group gap="xs">
            <Switch
              size="xs"
              label="Suspected mislabels only"
              checked={suspectedOnly}
              onChange={(e) => onSuspectedOnlyChange(e.currentTarget.checked)}
              data-testid="suspected-only-switch"
            />
            <Button
              size="xs"
              variant="default"
              leftSection={<RefreshCw size={13} />}
              loading={loading}
              disabled={disabled || loading}
              onClick={onScanNoise}
              data-testid="scan-label-noise-btn"
            >
              Scan Label Noise
            </Button>
          </Group>
        </Group>
        {noiseData === null ? (
          <Text size="xs" c="dimmed">
            Run Confident Learning out-of-fold triage to flag clerical labels that disagree with model features.
          </Text>
        ) : visibleNoiseItems.length === 0 ? (
          <Text size="xs" c="dimmed">
            {suspectedOnly ? 'No suspected mislabels flagged.' : 'No scored clerical labels found.'}
          </Text>
        ) : (
          <Table striped highlightOnHover withTableBorder fz="xs" data-testid="label-noise-table">
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Pair</Table.Th>
                <Table.Th>Label</Table.Th>
                <Table.Th>Model P</Table.Th>
                <Table.Th>Self-Conf</Table.Th>
                <Table.Th>Triage</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {visibleNoiseItems.slice(0, 50).map((it) => {
                const srcL = it.src_l ?? '';
                const srcR = it.src_r ?? '';
                return (
                  <Table.Tr key={`${it.label_set_id ?? ''}:${srcL}:${it.uid_l}:${srcR}:${it.uid_r}`}>
                    <Table.Td ff="monospace">
                      {srcL}:{it.uid_l} ↔ {srcR}:{it.uid_r}
                    </Table.Td>
                    <Table.Td>{it.clerical_match_score >= 0.5 ? 'Match' : 'Non-Match'}</Table.Td>
                    <Table.Td ff="monospace">{it.predicted_probability.toFixed(3)}</Table.Td>
                    <Table.Td ff="monospace">{it.self_confidence.toFixed(3)}</Table.Td>
                    <Table.Td>
                      <Badge
                        size="xs"
                        color={it.suspected_mislabel ? 'orange' : 'blue'}
                        leftSection={
                          it.suspected_mislabel ? (
                            <AlertTriangle size={11} aria-hidden="true" />
                          ) : (
                            <CheckCircle2 size={11} aria-hidden="true" />
                          )
                        }
                      >
                        {it.suspected_mislabel ? 'Suspected Mislabel' : 'Consistent'}
                      </Badge>
                    </Table.Td>
                  </Table.Tr>
                );
              })}
            </Table.Tbody>
          </Table>
        )}
      </Stack>
    </Paper>
  );
}
