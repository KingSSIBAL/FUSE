import React, { useRef } from 'react';
import { Badge, Button, Group, Paper, Table, Text } from '@mantine/core';
import { useVirtualizer } from '@tanstack/react-virtual';
import { AlertTriangle, CheckCircle2, ShieldAlert } from 'lucide-react';
import { formatInt, formatProb } from '@/lib/format';
import { maxstTier, type SuspiciousClusterView } from './clusterExplorerUtils';

export function MaxstConfidenceValue({
  value,
  testId,
}: {
  value: number;
  testId?: string | undefined;
}): React.JSX.Element {
  const tier = maxstTier(value);
  const Icon = tier.kind === 'high' ? CheckCircle2 : tier.kind === 'med' ? AlertTriangle : ShieldAlert;
  return (
    <Group
      gap={4}
      wrap="nowrap"
      justify="flex-end"
      style={{ color: tier.color }}
      {...(testId ? { 'data-testid': testId } : {})}
    >
      <Icon size={12} aria-hidden="true" />
      <Text span size="xs" fw={600} ff="monospace" className="tabular-nums">
        {formatProb(value)}
      </Text>
      <Text span size="xs" fw={600}>
        ({tier.label})
      </Text>
    </Group>
  );
}

interface SuspiciousClustersSectionProps {
  suspiciousList: SuspiciousClusterView[];
  totalBridgeEdges: number;
  onSelectCluster: (clusterId: string) => void;
}

export function SuspiciousClustersSection({
  suspiciousList,
  totalBridgeEdges,
  onSelectCluster,
}: SuspiciousClustersSectionProps): React.JSX.Element | null {
  const scrollRef = useRef<HTMLDivElement>(null);
  const isVirt = suspiciousList.length > 20;
  const virtualizer = useVirtualizer({
    count: suspiciousList.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 40,
    overscan: 6,
    enabled: isVirt,
    initialRect: { width: 800, height: 320 },
  });

  if (suspiciousList.length === 0) return null;

  const renderRow = (sc: SuspiciousClusterView) => (
    <Table.Tr key={sc.clusterId}>
      <Table.Td>
        <Button size="compact-xs" variant="subtle" ff="monospace" onClick={() => onSelectCluster(sc.clusterId)}>
          {sc.clusterId}
        </Button>
      </Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        {formatInt(sc.size)}
      </Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        {formatProb(sc.density)}
      </Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        {sc.maxstConfidence !== null ? <MaxstConfidenceValue value={sc.maxstConfidence} /> : '—'}
      </Table.Td>
      <Table.Td>
        <Group gap={4} wrap="wrap">
          {sc.isOversizedHairball && (
            <Badge color="orange" size="xs" variant="light">
              Hairball
            </Badge>
          )}
          {sc.isKtrussHairball && (
            <Badge color="orange" size="xs" variant="light">
              k-Truss/Fiedler
            </Badge>
          )}
          {sc.bridgeEdges.length > 0 && (
            <Badge color="teal" size="xs" variant="light" className="tabular-nums">
              {formatInt(sc.bridgeEdges.length)} Bridge{sc.bridgeEdges.length === 1 ? '' : 's'}
            </Badge>
          )}
          {sc.reason && (
            <Text size="xs" c="dimmed">
              {sc.reason}
            </Text>
          )}
        </Group>
      </Table.Td>
      <Table.Td>
        {sc.bridgeEdges.length > 0 ? (
          <Group gap={4} wrap="wrap">
            {sc.bridgeEdges.slice(0, 5).map(([u, v]) => (
              <Badge key={`${u}-${v}`} variant="outline" color="teal" size="xs" ff="monospace">
                {u} ↔ {v}
              </Badge>
            ))}
            {sc.bridgeEdges.length > 5 && (
              <Badge variant="light" color="gray" size="xs" className="tabular-nums">
                +{formatInt(sc.bridgeEdges.length - 5)} more
              </Badge>
            )}
          </Group>
        ) : (
          <Text size="xs" c="dimmed">
            —
          </Text>
        )}
      </Table.Td>
    </Table.Tr>
  );

  const virtualItems = isVirt ? virtualizer.getVirtualItems() : [];
  const totalSize = isVirt ? virtualizer.getTotalSize() : 0;
  const topPad = virtualItems[0]?.start ?? 0;
  const bottomPad = Math.max(0, totalSize - (virtualItems[virtualItems.length - 1]?.end ?? 0));

  return (
    <Paper withBorder p="sm" data-testid="suspicious-clusters-section">
      <Group justify="space-between" mb="xs" wrap="wrap" gap="xs">
        <Group gap="xs">
          <AlertTriangle size={15} aria-hidden="true" />
          <Text size="xs" fw={600}>
            Suspicious clusters &amp; bridge edges
          </Text>
        </Group>
        <Group gap="xs">
          <Badge color="orange" size="xs" variant="light" className="tabular-nums">
            {formatInt(suspiciousList.length)} Flagged
          </Badge>
          {totalBridgeEdges > 0 && (
            <Badge
              color="teal"
              size="xs"
              variant="light"
              className="tabular-nums"
              data-testid="total-bridge-edges-badge"
            >
              {formatInt(totalBridgeEdges)} Bridge Edge{totalBridgeEdges === 1 ? '' : 's'}
            </Badge>
          )}
        </Group>
      </Group>
      <div
        ref={scrollRef}
        // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
        tabIndex={0}
        role="region"
        aria-label="Suspicious clusters table"
        className="max-h-[360px] overflow-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset"
      >
        <Table striped highlightOnHover withTableBorder fz="xs">
          <Table.Thead className="sticky top-0 z-10 bg-background/95">
            <Table.Tr>
              <Table.Th>Cluster ID</Table.Th>
              <Table.Th ta="right">Size</Table.Th>
              <Table.Th ta="right">Density</Table.Th>
              <Table.Th ta="right">MaxST Conf.</Table.Th>
              <Table.Th>Flags &amp; reason</Table.Th>
              <Table.Th>Bridge edges</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {isVirt && virtualItems.length > 0 ? (
              <>
                {topPad > 0 && (
                  <tr style={{ height: `${topPad}px` }} aria-hidden="true">
                    <td colSpan={6} />
                  </tr>
                )}
                {virtualItems.map((v) => {
                  const sc = suspiciousList[v.index];
                  return sc ? renderRow(sc) : null;
                })}
                {bottomPad > 0 && (
                  <tr style={{ height: `${bottomPad}px` }} aria-hidden="true">
                    <td colSpan={6} />
                  </tr>
                )}
              </>
            ) : (
              (isVirt ? suspiciousList.slice(0, 30) : suspiciousList).map(renderRow)
            )}
          </Table.Tbody>
        </Table>
      </div>
    </Paper>
  );
}
