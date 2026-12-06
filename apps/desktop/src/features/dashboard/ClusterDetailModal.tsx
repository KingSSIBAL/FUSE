import React from 'react';
import { Alert, Badge, Group, Modal, Paper, Stack, Text } from '@mantine/core';
import type { ColumnDef } from '@tanstack/react-table';
import { AlertTriangle, GitCommitHorizontal } from 'lucide-react';
import type { ClusterDetailResponse } from '@/api/generated/model';
import { DataGrid } from '@/components/common/DataGrid';
import { formatInt } from '@/lib/format';
import type { DetailEdgeRow, SuspiciousClusterView } from './clusterExplorerUtils';

interface ClusterDetailModalProps {
  selCluster: string | null;
  detail: ClusterDetailResponse | null | undefined;
  detailLoading: boolean;
  detailErr: unknown;
  detailRecs: Array<Record<string, unknown>>;
  detailEdges: Array<Record<string, unknown>>;
  detailCols: ColumnDef<Record<string, unknown>>[];
  edgeRows: DetailEdgeRow[];
  edgeCols: ColumnDef<DetailEdgeRow>[];
  selectedSuspicious: SuspiciousClusterView | undefined;
  onClose: () => void;
}

export function ClusterDetailModal({
  selCluster,
  detail,
  detailLoading,
  detailErr,
  detailRecs,
  detailEdges,
  detailCols,
  edgeRows,
  edgeCols,
  selectedSuspicious,
  onClose,
}: ClusterDetailModalProps): React.JSX.Element {
  return (
    <Modal
      opened={selCluster !== null}
      onClose={onClose}
      title={`Cluster ${selCluster ?? ''} Member Records`}
      size="xl"
      closeButtonProps={{ 'aria-label': 'Close cluster member records modal' }}
    >
      {detailLoading ? (
        <Text size="xs" c="dimmed" p="md">
          Loading member records...
        </Text>
      ) : detailErr ? (
        <Alert color="orange" icon={<AlertTriangle size={16} />} role="alert">
          Failed to load cluster member records:{' '}
          {detailErr instanceof Error ? detailErr.message : 'Unable to load cluster details'}
        </Alert>
      ) : (
        <Stack gap="md">
          {(Boolean(detail?.records_truncated) || Boolean(detail?.edges_truncated)) && (
            <Alert
              color="orange"
              variant="light"
              icon={<AlertTriangle size={16} aria-hidden="true" />}
              role="status"
              data-testid="cluster-truncation-alert"
            >
              <Text size="xs" fw={600}>
                Large cluster preview truncated:
                {detail?.records_truncated
                  ? ` showing ${formatInt(detailRecs.length)} of ${formatInt(detail.total_records ?? detailRecs.length)} total records`
                  : ''}
                {detail?.records_truncated && detail?.edges_truncated ? ';' : ''}
                {detail?.edges_truncated
                  ? ` showing ${formatInt(detailEdges.length)} of ${formatInt(detail.total_edges ?? detailEdges.length)} total edges`
                  : ''}
                .
              </Text>
            </Alert>
          )}
          {selectedSuspicious && (selectedSuspicious.reason || selectedSuspicious.bridgeEdges.length > 0) && (
            <Paper withBorder p="xs" data-testid="cluster-detail-suspicious-banner">
              <Group justify="space-between" wrap="wrap" gap="xs">
                <Group gap="xs">
                  <GitCommitHorizontal size={14} aria-hidden="true" />
                  <Text size="xs" fw={600}>
                    {selectedSuspicious.reason || 'Suspicious cluster'}
                  </Text>
                </Group>
                {selectedSuspicious.bridgeEdges.length > 0 && (
                  <Group gap={4} wrap="wrap">
                    {selectedSuspicious.bridgeEdges.slice(0, 5).map(([u, v]) => (
                      <Badge key={`${u}-${v}`} variant="light" color="teal" size="xs" ff="monospace">
                        {u} ↔ {v}
                      </Badge>
                    ))}
                  </Group>
                )}
              </Group>
            </Paper>
          )}
          <DataGrid data={detailRecs} columns={detailCols} pageSize={10} />
          {edgeRows.length > 0 && (
            <Stack gap="xs" data-testid="cluster-detail-edges-section">
              <Group justify="space-between">
                <Text size="xs" fw={600}>
                  Intra-cluster edges
                </Text>
                <Badge size="xs" variant="light" className="tabular-nums">
                  {formatInt(edgeRows.length)} Edge{edgeRows.length === 1 ? '' : 's'}
                </Badge>
              </Group>
              <DataGrid data={edgeRows} columns={edgeCols} pageSize={500} />
            </Stack>
          )}
        </Stack>
      )}
    </Modal>
  );
}
