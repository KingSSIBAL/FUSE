import React, { useMemo } from 'react';
import { Paper, SimpleGrid, Stack, Table, Text } from '@mantine/core';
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
          <Text size="xs" fw={600} mb="xs">
            Cluster match weight summaries
          </Text>
          <Table striped highlightOnHover withTableBorder fz="xs">
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Cluster ID</Table.Th>
                <Table.Th ta="right">Size</Table.Th>
                <Table.Th ta="right">Min weight</Table.Th>
                <Table.Th ta="right">Mean weight</Table.Th>
                <Table.Th ta="right">Max weight</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {weighted.slice(0, 50).map((r) => (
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
              ))}
            </Table.Tbody>
          </Table>
        </Paper>
      )}
    </Stack>
  );
}
