import React, { useMemo, useRef } from 'react';
import { Badge, Group, Paper, SimpleGrid, Stack, Table, Text } from '@mantine/core';
import { useVirtualizer } from '@tanstack/react-virtual';
import type { ClusterSummaryItem } from '@/api/generated/model';
import { CLUSTER_PAGE_SIZE, type ClusterMetrics } from '@/features/dashboard/ClusterExplorer';
import { formatInt, formatWeight } from '@/lib/format';
import { MAX_CLUSTER_SUMMARY_LIMIT } from './exportHelpers';

export type ClusterWeightSummaryRow = ClusterSummaryItem & {
  edge_count?: number | null | undefined;
};

function resolveClusterEdgeCount(r: ClusterWeightSummaryRow): number {
  if (typeof r.edge_count === 'number' && Number.isFinite(r.edge_count) && r.edge_count > 0) return r.edge_count;
  if (r.size >= 2 && typeof r.density === 'number' && Number.isFinite(r.density) && r.density > 0) {
    return Math.max(1, Math.round((r.density * r.size * (r.size - 1)) / 2));
  }
  return Math.max(1, r.size - 1);
}

function resolveMultiRecordClusterCount(clusterMetrics?: ClusterMetrics | null): number | undefined {
  if (typeof clusterMetrics?.multi_record_clusters === 'number') return clusterMetrics.multi_record_clusters;
  if (typeof clusterMetrics?.total_clusters === 'number' && typeof clusterMetrics?.singletons === 'number') {
    return Math.max(0, clusterMetrics.total_clusters - clusterMetrics.singletons);
  }
  return undefined;
}

export function ClusterWeightSummaryPanel({
  rows,
  clusterMetrics,
}: {
  rows: ClusterWeightSummaryRow[];
  clusterMetrics?: ClusterMetrics | null | undefined;
}): React.JSX.Element {
  const weighted = useMemo(
    () =>
      rows.filter(
        (r) =>
          typeof r.min_weight === 'number' || typeof r.max_weight === 'number' || typeof r.mean_weight === 'number',
      ),
    [rows],
  );
  const { minW, meanW, maxW } = useMemo(() => {
    const multiCount = resolveMultiRecordClusterCount(clusterMetrics);
    const isTruncated =
      multiCount !== undefined
        ? multiCount > MAX_CLUSTER_SUMMARY_LIMIT || (rows.length >= CLUSTER_PAGE_SIZE && multiCount > rows.length)
        : rows.length >= CLUSTER_PAGE_SIZE &&
          (clusterMetrics?.total_clusters === undefined || clusterMetrics.total_clusters > rows.length);
    if (isTruncated) return { minW: null, meanW: null, maxW: null };
    const mins = weighted.map((r) => r.min_weight).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    const maxs = weighted.map((r) => r.max_weight).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    let wSum = 0;
    let eSum = 0;
    for (const r of weighted) {
      if (typeof r.mean_weight === 'number' && Number.isFinite(r.mean_weight)) {
        const ec = resolveClusterEdgeCount(r);
        wSum += r.mean_weight * ec;
        eSum += ec;
      }
    }
    return {
      minW: mins.length > 0 ? Math.min(...mins) : null,
      meanW: eSum > 0 ? wSum / eSum : null,
      maxW: maxs.length > 0 ? Math.max(...maxs) : null,
    };
  }, [clusterMetrics, rows.length, weighted]);

  const scrollRef = useRef<HTMLDivElement>(null);
  const isVirt = weighted.length > 20;
  const virtualizer = useVirtualizer({
    count: weighted.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 34,
    overscan: 6,
    enabled: isVirt,
    initialRect: { width: 800, height: 320 },
  });
  const virtualItems = isVirt ? virtualizer.getVirtualItems() : [];
  const totalSize = isVirt ? virtualizer.getTotalSize() : 0;
  const topPad = virtualItems[0]?.start ?? 0;
  const bottomPad = Math.max(0, totalSize - (virtualItems[virtualItems.length - 1]?.end ?? 0));

  const renderWeightRow = (r: ClusterWeightSummaryRow) => (
    <Table.Tr key={r.cluster_id}>
      <Table.Td ff="monospace">{r.cluster_id}</Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        {formatInt(r.size)}
      </Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        {formatWeight(r.min_weight)}
      </Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        {formatWeight(r.mean_weight)}
      </Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        {formatWeight(r.max_weight)}
      </Table.Td>
    </Table.Tr>
  );

  return (
    <Stack gap="sm">
      <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="sm" data-testid="cluster-weight-summary-cards">
        {(
          [
            ['Min Match Weight', formatWeight(minW)],
            ['Mean Match Weight', formatWeight(meanW)],
            ['Max Match Weight', formatWeight(maxW)],
          ] as const
        ).map(([label, val]) => (
          <Paper key={label} withBorder p="sm">
            <Text size="xs" c="dimmed" fw={600} tt="uppercase">
              {label}
            </Text>
            <Text size="xl" fw={700} ff="monospace" className="tabular-nums">
              {val}
            </Text>
          </Paper>
        ))}
      </SimpleGrid>
      {weighted.length > 0 && (
        <Paper withBorder p="sm" data-testid="cluster-weight-summary-table">
          <Group justify="space-between" mb="xs">
            <Text size="xs" fw={600}>
              Cluster match weight summaries
            </Text>
            <Badge size="xs" variant="light" color="gray" className="tabular-nums">
              {formatInt(weighted.length)} cluster{weighted.length === 1 ? '' : 's'}
            </Badge>
          </Group>
          <div
            ref={scrollRef}
            // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
            tabIndex={0}
            role="region"
            aria-label="Cluster match weight summaries"
            className="max-h-[340px] overflow-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset"
          >
            <Table striped highlightOnHover withTableBorder fz="xs">
              <Table.Thead className="sticky top-0 z-10 bg-background/95">
                <Table.Tr>
                  <Table.Th>Cluster ID</Table.Th>
                  <Table.Th ta="right">Size</Table.Th>
                  <Table.Th ta="right">Min weight</Table.Th>
                  <Table.Th ta="right">Mean weight</Table.Th>
                  <Table.Th ta="right">Max weight</Table.Th>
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
                      const r = weighted[v.index];
                      return r ? renderWeightRow(r) : null;
                    })}
                    {bottomPad > 0 && (
                      <tr style={{ height: `${bottomPad}px` }} aria-hidden="true">
                        <td colSpan={5} />
                      </tr>
                    )}
                  </>
                ) : (
                  (isVirt ? weighted.slice(0, 30) : weighted).map(renderWeightRow)
                )}
              </Table.Tbody>
            </Table>
          </div>
        </Paper>
      )}
    </Stack>
  );
}
