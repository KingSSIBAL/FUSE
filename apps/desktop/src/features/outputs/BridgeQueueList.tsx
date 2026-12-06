import React from 'react';
import { Badge, Button, Group, Pagination, Paper, SimpleGrid, Stack, Text } from '@mantine/core';
import { AlertTriangle, CheckCircle2, GitMerge, Maximize2, PlusCircle } from 'lucide-react';
import { BRIDGE_PAGE_SIZE, type BridgeItem } from './incrementalUtils';

interface BridgeQueueListProps {
  bridges: BridgeItem[];
  pendingCount: number;
  safeBridgePage: number;
  totalBridgePages: number;
  onPageChange: (page: number) => void;
  onInspect: (br: BridgeItem) => void;
  onResolve: (
    bridgeId: string,
    action: 'merge' | 'attach' | 'new_cluster',
    targetClusterId?: string,
    resolutionLabel?: string,
  ) => void;
}

export function BridgeQueueList({
  bridges,
  pendingCount,
  safeBridgePage,
  totalBridgePages,
  onPageChange,
  onInspect,
  onResolve,
}: BridgeQueueListProps): React.JSX.Element {
  const visibleBridges = bridges.slice((safeBridgePage - 1) * BRIDGE_PAGE_SIZE, safeBridgePage * BRIDGE_PAGE_SIZE);

  return (
    <Stack gap="sm">
      <Group justify="space-between" wrap="wrap" gap="xs">
        <Text size="sm" fw={600}>
          Ambiguous Bridge Records ({pendingCount} pending)
        </Text>
        {totalBridgePages > 1 && (
          <Group gap="xs">
            <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
              Showing {(safeBridgePage - 1) * BRIDGE_PAGE_SIZE + 1}–
              {Math.min(safeBridgePage * BRIDGE_PAGE_SIZE, bridges.length)} of {bridges.length.toLocaleString()}
            </Text>
            <Pagination
              size="xs"
              total={totalBridgePages}
              value={safeBridgePage}
              onChange={onPageChange}
              aria-label="Bridge records pagination"
              data-testid="bridge-pagination"
            />
          </Group>
        )}
      </Group>
      {visibleBridges.map((br) => {
        const hasA = Boolean(br.candidateClusters[0]?.id);
        const hasTwo = br.candidateClusters.length >= 2 && Boolean(br.candidateClusters[1]?.id);
        return (
          <Paper key={br.id} withBorder p="sm">
            <Stack gap="xs">
              <Group justify="space-between">
                <Group gap="xs">
                  <AlertTriangle size={14} />
                  <Text size="xs" fw={600}>
                    Bridge Item: <code>{br.incomingRecordId}</code>
                  </Text>
                  <Badge variant="outline" size="xs">
                    {br.sourceDataset}
                  </Badge>
                </Group>
                {br.status === 'resolved' && (
                  <Badge color="teal" size="xs" leftSection={<CheckCircle2 size={12} />}>
                    {br.resolution?.replace('_', ' ')}
                  </Badge>
                )}
              </Group>
              <Text size="xs" c="dimmed" ff="monospace">
                {br.recordSummary}
              </Text>
              {br.candidateClusters.length > 0 && (
                <SimpleGrid cols={br.candidateClusters.length > 1 ? 2 : 1} spacing="xs">
                  {br.candidateClusters.map((cl) => (
                    <Paper key={cl.id} withBorder p="xs">
                      <Group justify="space-between">
                        <Text size="xs" fw={600}>
                          Cluster {cl.id}
                        </Text>
                        {cl.matchWeight !== undefined && (
                          <Badge variant="light" size="xs" ff="monospace">
                            Weight: {cl.matchWeight > 0 ? '+' : ''}
                            {cl.matchWeight.toFixed(1)}
                          </Badge>
                        )}
                      </Group>
                    </Paper>
                  ))}
                </SimpleGrid>
              )}
              {br.status === 'pending' && (
                <Group justify="flex-end" gap="xs" wrap="wrap">
                  <Button
                    size="compact-xs"
                    variant="light"
                    data-testid="inspect-bridge-focus-btn"
                    leftSection={<Maximize2 size={12} />}
                    onClick={() => onInspect(br)}
                  >
                    Inspect in Focus Mode
                  </Button>
                  {br.candidateClusters.map((c, idx) => {
                    const label =
                      idx === 0 ? 'Attach to Cluster A' : idx === 1 ? 'Attach to Cluster B' : `Attach ${c.id}`;
                    const resKey = idx === 0 ? 'attach_a' : idx === 1 ? 'attach_b' : `attach_${c.id}`;
                    return (
                      <Button
                        key={c.id}
                        size="compact-xs"
                        variant="default"
                        onClick={() => onResolve(br.id, 'attach', c.id, resKey)}
                      >
                        {label}
                      </Button>
                    );
                  })}
                  {!hasA && (
                    <Button size="compact-xs" variant="default" disabled>
                      Attach to Cluster A
                    </Button>
                  )}
                  {!hasTwo && (
                    <Button size="compact-xs" variant="default" disabled>
                      Attach to Cluster B
                    </Button>
                  )}
                  <Button
                    size="compact-xs"
                    variant="default"
                    leftSection={<PlusCircle size={12} />}
                    onClick={() => onResolve(br.id, 'new_cluster')}
                  >
                    Create New Cluster
                  </Button>
                  <Button
                    size="compact-xs"
                    disabled={!hasTwo}
                    leftSection={<GitMerge size={12} />}
                    onClick={() => onResolve(br.id, 'merge')}
                  >
                    {br.candidateClusters.length > 2
                      ? `Merge All (${br.candidateClusters.length})`
                      : 'Merge Clusters A & B'}
                  </Button>
                </Group>
              )}
            </Stack>
          </Paper>
        );
      })}
    </Stack>
  );
}
