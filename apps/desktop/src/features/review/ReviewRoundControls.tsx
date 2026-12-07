import React from 'react';
import { Badge, Button, Group, Paper, Stack, Table, Title } from '@mantine/core';
import type { ReviewRoundDetailResponse } from '@/api/generated/model';
import { isHoldoutRound } from '@/state/useReviewStore';
import { HoldoutSampleButton } from './HoldoutAndBridgeControls';
import { FocusReviewSplit, FocusShortcutStrip, ReviewActionsBar } from './ReviewActionsBar';
import { ReviewHeaderBar } from './ReviewHeaderBar';
import { RoundSummaryCard } from './RoundSummaryCard';

export { FocusReviewSplit, FocusShortcutStrip, ReviewActionsBar, ReviewHeaderBar, RoundSummaryCard };

export function PriorRoundsTable({
  roundsList,
  activeRoundId,
  onSelectRound,
  onHoldoutReady,
  onError,
}: {
  roundsList: ReviewRoundDetailResponse[];
  activeRoundId?: string | null | undefined;
  onSelectRound: (roundId: string, isHoldout: boolean) => void;
  onHoldoutReady: (roundId?: string | null) => void;
  onError?: ((msg: string) => void) | undefined;
}): React.JSX.Element {
  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="xs">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <Title order={2} size="sm">
              Prior Review Rounds
            </Title>
            <Badge variant="light" size="xs" className="tabular-nums">
              {roundsList.length.toLocaleString('en-US')} Round{roundsList.length > 1 ? 's' : ''}
            </Badge>
          </Group>
          <HoldoutSampleButton
            onHoldoutReady={onHoldoutReady}
            onError={onError}
            forceResample={roundsList.some((x) => isHoldoutRound(x))}
          />
        </Group>
        <Table
          striped
          highlightOnHover
          withTableBorder
          withColumnBorders
          fz="xs"
          aria-label="Prior review rounds table"
          data-testid="review-rounds-table"
        >
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Round</Table.Th>
              <Table.Th>Status</Table.Th>
              <Table.Th>Model in → out</Table.Th>
              <Table.Th ta="right" style={{ textAlign: 'right' }}>
                Pairs / labels
              </Table.Th>
              <Table.Th ta="right" style={{ textAlign: 'right' }}>
                Pool flips
              </Table.Th>
              <Table.Th ta="right" style={{ textAlign: 'right' }}>
                Flip rate
              </Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {roundsList.map((r, idx) => {
              const rWithNum = r as ReviewRoundDetailResponse & { round_number?: number | undefined };
              const rNum =
                typeof rWithNum.round_number === 'number'
                  ? rWithNum.round_number
                  : roundsList.filter((x) => (x.started_at ?? '') <= (r.started_at ?? '')).length;
              const holdout = isHoldoutRound(r);
              const mIn = typeof r.model_in_version === 'string' && r.model_in_version ? r.model_in_version : '—';
              const mOut = typeof r.model_out_version === 'string' && r.model_out_version ? r.model_out_version : '—';
              const flips =
                !holdout && typeof r.pool_pair_flips === 'number' ? r.pool_pair_flips.toLocaleString('en-US') : '—';
              const rate =
                !holdout && typeof r.pool_flip_rate === 'number' ? `${(r.pool_flip_rate * 100).toFixed(2)}%` : '—';
              const pairsCount = Array.isArray(r.record_ids) ? r.record_ids.length : 0;
              const labeled =
                typeof r.labeled_count === 'number'
                  ? r.labeled_count
                  : typeof r.current_index === 'number'
                    ? r.current_index
                    : pairsCount;
              const isCurrent = Boolean(activeRoundId && r.id === activeRoundId);
              return (
                <Table.Tr key={r.id || idx}>
                  <Table.Td ff="monospace" fw={600} className="tabular-nums">
                    <Group gap={6} wrap="nowrap">
                      <span>Round {rNum}</span>
                      {holdout && (
                        <Badge size="xs" color="grape" variant="light">
                          Holdout
                        </Badge>
                      )}
                      {!isCurrent && r.id && r.status !== 'aborted' && (
                        <Button size="compact-xs" variant="subtle" onClick={() => onSelectRound(r.id, holdout)}>
                          Open
                        </Button>
                      )}
                    </Group>
                  </Table.Td>
                  <Table.Td>
                    <Badge
                      size="xs"
                      color={
                        r.status === 'completed'
                          ? 'teal'
                          : r.status === 'ready_to_retrain'
                            ? 'indigo'
                            : r.status === 'in_progress'
                              ? 'blue'
                              : 'gray'
                      }
                    >
                      {r.status}
                    </Badge>
                  </Table.Td>
                  <Table.Td ff="monospace" className="tabular-nums">
                    {mIn} → {mOut}
                  </Table.Td>
                  <Table.Td ta="right" style={{ textAlign: 'right' }} ff="monospace" className="tabular-nums">
                    {labeled.toLocaleString('en-US')} / {pairsCount.toLocaleString('en-US')}
                  </Table.Td>
                  <Table.Td ta="right" style={{ textAlign: 'right' }} ff="monospace" className="tabular-nums">
                    {flips}
                  </Table.Td>
                  <Table.Td ta="right" style={{ textAlign: 'right' }} ff="monospace" className="tabular-nums">
                    {rate}
                  </Table.Td>
                </Table.Tr>
              );
            })}
          </Table.Tbody>
        </Table>
      </Stack>
    </Paper>
  );
}
