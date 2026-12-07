import React, { useRef } from 'react';
import { Alert, Badge, Button, Card, Group, Paper, SegmentedControl, Stack, Table, Text } from '@mantine/core';
import { useVirtualizer } from '@tanstack/react-virtual';
import { AlertCircle, Search } from 'lucide-react';
import type { BenchmarkErrorPair, BenchmarkErrorsResponse } from '@/api/generated/model';
import { WaterfallChartViewer } from '@/charts/WaterfallChartViewer';
import { formatInt, formatWeight } from '@/lib/format';

const fmtPairSide = (id: string, src?: string): string => (src && src !== 'default' ? `${src}:${id}` : id);

export function ModelErrorsDrilldownCard({
  blindLocked,
  errData,
  errError,
  evalMode,
  errFilter,
  filteredErrors,
  activeInspected,
  rightVer,
  onEvalModeChange,
  onErrFilterChange,
  onInspectPair,
}: {
  blindLocked: boolean;
  errData: BenchmarkErrorsResponse | null | undefined;
  errError: Error | null;
  evalMode: 'auto' | 'holdout' | 'training';
  errFilter: 'all' | 'false_positive' | 'false_negative';
  filteredErrors: BenchmarkErrorPair[];
  activeInspected: BenchmarkErrorPair | null;
  rightVer: string;
  onEvalModeChange: (mode: 'auto' | 'holdout' | 'training') => void;
  onErrFilterChange: (filter: 'all' | 'false_positive' | 'false_negative') => void;
  onInspectPair: (pair: BenchmarkErrorPair) => void;
}): React.JSX.Element {
  const scrollRef = useRef<HTMLDivElement>(null);
  const isVirt = filteredErrors.length > 20;
  const virtualizer = useVirtualizer({
    count: filteredErrors.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 36,
    overscan: 6,
    enabled: isVirt,
    initialRect: { width: 800, height: 320 },
  });
  const virtualItems = isVirt ? virtualizer.getVirtualItems() : [];
  const totalSize = isVirt ? virtualizer.getTotalSize() : 0;
  const topPad = virtualItems[0]?.start ?? 0;
  const bottomPad = Math.max(0, totalSize - (virtualItems[virtualItems.length - 1]?.end ?? 0));

  const renderErrorRow = (err: BenchmarkErrorPair, idx: number) => (
    <Table.Tr
      key={`${err.src_l ?? 'default'}-${err.left_id}-${err.src_r ?? 'default'}-${err.right_id}-${String(idx)}`}
    >
      <Table.Td ff="monospace">{fmtPairSide(err.left_id, err.src_l)}</Table.Td>
      <Table.Td ff="monospace">{fmtPairSide(err.right_id, err.src_r)}</Table.Td>
      <Table.Td>
        <Badge size="xs" variant="light" color={err.error_type === 'false_positive' ? 'orange' : 'blue'}>
          {err.error_type === 'false_positive' ? 'False Positive' : 'False Negative'}
        </Badge>
      </Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        {formatWeight(err.match_weight, true)}
      </Table.Td>
      <Table.Td>
        <Button
          size="compact-xs"
          variant="subtle"
          leftSection={<Search size={12} />}
          onClick={() => onInspectPair(err)}
        >
          Inspect
        </Button>
      </Table.Td>
    </Table.Tr>
  );

  return (
    <Card withBorder radius="md" padding="md">
      <Stack gap="sm">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <AlertCircle size={16} aria-hidden="true" />
            <Text fw={600} size="sm">
              Error Drill-Down (FP / FN)
            </Text>
            {!blindLocked && (
              <Badge
                size="xs"
                variant="light"
                color={errData && errData.total_errors > 0 ? 'orange' : 'gray'}
                ff="monospace"
                className="tabular-nums"
              >
                {errData ? `${formatInt(errData.total_errors)} total` : '0 total'}
              </Badge>
            )}
          </Group>
          {!blindLocked && (
            <Group gap="xs" wrap="wrap">
              <SegmentedControl
                size="xs"
                aria-label="Error evaluation mode"
                value={evalMode}
                onChange={(v) => onEvalModeChange(v as 'auto' | 'holdout' | 'training')}
                data={[
                  { value: 'auto', label: 'Auto' },
                  { value: 'holdout', label: 'Holdout' },
                  { value: 'training', label: 'Training' },
                ]}
              />
              <SegmentedControl
                size="xs"
                aria-label="Filter error pairs by type"
                value={errFilter}
                onChange={(v) => onErrFilterChange(v as 'all' | 'false_positive' | 'false_negative')}
                data={[
                  { value: 'all', label: 'All' },
                  { value: 'false_positive', label: 'False Positives' },
                  { value: 'false_negative', label: 'False Negatives' },
                ]}
              />
            </Group>
          )}
        </Group>
        {blindLocked ? (
          <div
            role="status"
            aria-label="Error drill-down quarantined during blind holdout"
            className="rounded border border-border bg-muted/60 p-4 text-xs text-muted-foreground"
          >
            Blind holdout active: FP/FN error drill-down and pair inspection are quarantined until holdout labeling
            completes.
          </div>
        ) : (
          <>
            {errError ? (
              <Alert color="orange" icon={<AlertCircle size={14} />} role="alert">
                Failed to load error drill-down: {errError.message}
              </Alert>
            ) : null}
            {filteredErrors.length === 0 ? (
              <Text size="xs" c="dimmed">
                No error pairs found for the selected filter and ground truth / holdout labels.
              </Text>
            ) : (
              <div
                ref={scrollRef}
                // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
                tabIndex={0}
                role="region"
                aria-label="False positive and false negative error pairs"
                className="max-h-[360px] overflow-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset"
              >
                <Table striped withTableBorder fz="xs" aria-label="False positive and false negative error pairs">
                  <Table.Thead className="sticky top-0 z-10 bg-background/95">
                    <Table.Tr>
                      <Table.Th>Left ID</Table.Th>
                      <Table.Th>Right ID</Table.Th>
                      <Table.Th>Error type</Table.Th>
                      <Table.Th ta="right">Match weight</Table.Th>
                      <Table.Th>Waterfall</Table.Th>
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {isVirt && virtualItems.length > 0 ? (
                      <>
                        {topPad > 0 && (
                          <tr style={{ height: `${topPad}px` }} aria-hidden="true">
                            <td colSpan={5} />
                          </tr>
                        )}
                        {virtualItems.map((v) => {
                          const err = filteredErrors[v.index];
                          return err ? renderErrorRow(err, v.index) : null;
                        })}
                        {bottomPad > 0 && (
                          <tr style={{ height: `${bottomPad}px` }} aria-hidden="true">
                            <td colSpan={5} />
                          </tr>
                        )}
                      </>
                    ) : (
                      (isVirt ? filteredErrors.slice(0, 30) : filteredErrors).map(renderErrorRow)
                    )}
                  </Table.Tbody>
                </Table>
              </div>
            )}
            {activeInspected && (
              <Paper withBorder p="sm" radius="sm">
                <WaterfallChartViewer
                  uid_l={activeInspected.left_id}
                  uid_r={activeInspected.right_id}
                  src_l={activeInspected.src_l}
                  src_r={activeInspected.src_r}
                  finalWeight={activeInspected.match_weight}
                  modelVersion={rightVer || null}
                  height={220}
                />
              </Paper>
            )}
          </>
        )}
      </Stack>
    </Card>
  );
}
