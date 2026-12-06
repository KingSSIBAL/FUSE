import React, { useEffect, useMemo, useState } from 'react';
import { Alert, Badge, Group, Paper, SimpleGrid, Slider, Stack, Text } from '@mantine/core';
import { AlertTriangle, Sliders } from 'lucide-react';
import type { ColumnDef } from '@tanstack/react-table';
import { useQuery } from '@tanstack/react-query';
import { ApiError, unwrap } from '@/api/client';
import {
  getClusterDetailApiV1OutputsClustersClusterIdGet,
  listClustersApiV1OutputsClustersGet,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { DataGrid } from '@/components/common/DataGrid';
import { useEngine } from '@/context/EngineContext';
import { formatInt, formatProb, formatWeight } from '@/lib/format';
import { useUIStore } from '@/state/useUIStore';
import { ClusterDetailModal } from './ClusterDetailModal';
import {
  CLUSTER_PAGE_SIZE,
  type ClusterMetrics,
  type ClusterSummaryRow,
  type DetailEdgeRow,
  edgePairKey,
  edgeSideId,
  formatEdgeNodeId,
  isHairballCluster,
  parseSuspiciousClusters,
} from './clusterExplorerUtils';
import { MaxstConfidenceValue, SuspiciousClustersSection } from './SuspiciousClustersSection';

export { CLUSTER_PAGE_SIZE };
export type { ClusterMetrics, ClusterSummaryRow };

export function ClusterExplorer({
  modelVersion,
  clusterMetrics,
}: {
  modelVersion?: string | undefined;
  clusterMetrics?: ClusterMetrics | null | undefined;
}): React.JSX.Element {
  const { client } = useEngine();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const [density, setDensity] = useState(0);
  const [draftDensity, setDraftDensity] = useState(0);
  const [pageIdx, setPageIdx] = useState(0);
  const [selCluster, setSelCluster] = useState<string | null>(null);
  const mParams = modelVersion ? { model_version: modelVersion } : undefined;
  useEffect(() => {
    setSelCluster(null);
    setPageIdx(0);
    setDensity(0);
    setDraftDensity(0);
  }, [selectedProject]);
  useEffect(() => {
    setPageIdx(0);
  }, [modelVersion]);

  const clusterQueryParams = useMemo(
    () =>
      density === 0
        ? {
            ...(modelVersion ? { model_version: modelVersion } : {}),
            limit: CLUSTER_PAGE_SIZE,
            offset: pageIdx * CLUSTER_PAGE_SIZE,
          }
        : {
            ...(modelVersion ? { model_version: modelVersion } : {}),
            limit: CLUSTER_PAGE_SIZE + 1,
            offset: pageIdx * CLUSTER_PAGE_SIZE,
            min_density: density,
          },
    [density, modelVersion, pageIdx],
  );
  const { data: clusterListData, error: clErr } = useQuery({
    queryKey: [...queryKeys.outputs.clusters(modelVersion, selectedProject), pageIdx, CLUSTER_PAGE_SIZE, density],
    queryFn: async ({ signal }) =>
      client
        ? (unwrap(
            await listClustersApiV1OutputsClustersGet(clusterQueryParams, { client, signal }),
          ) as ClusterSummaryRow[])
        : [],
    enabled: Boolean(client),
    retry: false,
  });
  const { data: detail, isLoading: detailLoading, error: detailErr } = useQuery({
    queryKey: [...queryKeys.outputs.all, 'cluster-detail', selectedProject, modelVersion ?? 'active', selCluster],
    queryFn: async ({ signal }) =>
      client && selCluster
        ? unwrap(await getClusterDetailApiV1OutputsClustersClusterIdGet(selCluster, mParams, { client, signal }))
        : null,
    enabled: Boolean(client && selCluster),
    retry: false,
  });

  const clusterList = useMemo(() => (Array.isArray(clusterListData) ? clusterListData : []), [clusterListData]);
  const error =
    clErr && !(clErr instanceof ApiError && (clErr.status === 404 || clErr.status === 409))
      ? clErr instanceof Error
        ? clErr.message
        : 'Failed to load clusters'
      : null;
  const suspiciousList = useMemo(
    () => parseSuspiciousClusters(clusterMetrics?.suspicious_clusters),
    [clusterMetrics?.suspicious_clusters],
  );
  const suspiciousById = useMemo(() => new Map(suspiciousList.map((s) => [s.clusterId, s])), [suspiciousList]);
  const totalBridgeEdges = useMemo(
    () => suspiciousList.reduce((acc, s) => acc + s.bridgeEdges.length, 0),
    [suspiciousList],
  );

  const { displayRows, totalRows } = useMemo(() => {
    if (density === 0) {
      const isUnpaginatedMock = clusterList.length > CLUSTER_PAGE_SIZE;
      const pageRows = isUnpaginatedMock
        ? clusterList.slice(pageIdx * CLUSTER_PAGE_SIZE, (pageIdx + 1) * CLUSTER_PAGE_SIZE)
        : clusterList;
      const rowsTotal = Math.max(
        clusterMetrics?.total_clusters ?? 0,
        isUnpaginatedMock ? clusterList.length : pageIdx * CLUSTER_PAGE_SIZE + pageRows.length,
      );
      return { displayRows: pageRows, totalRows: rowsTotal };
    }
    const filteredRaw = clusterList.filter(
      (c) => (typeof c.density === 'number' && Number.isFinite(c.density) ? c.density : 0) >= density,
    );
    const isUnpaginatedMock = clusterList.length > CLUSTER_PAGE_SIZE + 1;
    const pageRows = isUnpaginatedMock
      ? filteredRaw.slice(pageIdx * CLUSTER_PAGE_SIZE, (pageIdx + 1) * CLUSTER_PAGE_SIZE)
      : filteredRaw.slice(0, CLUSTER_PAGE_SIZE);
    const hasMore = isUnpaginatedMock
      ? filteredRaw.length > (pageIdx + 1) * CLUSTER_PAGE_SIZE
      : filteredRaw.length > CLUSTER_PAGE_SIZE;
    const rowsTotal = hasMore ? (pageIdx + 2) * CLUSTER_PAGE_SIZE : pageIdx * CLUSTER_PAGE_SIZE + pageRows.length;
    return { displayRows: pageRows, totalRows: rowsTotal };
  }, [clusterList, clusterMetrics?.total_clusters, density, pageIdx]);

  const oversizedCount = useMemo(
    () =>
      Math.max(
        suspiciousList.filter((s) => s.isOversizedHairball).length,
        displayRows.filter((c) => isHairballCluster(c.is_oversized_hairball, c.size ?? 0)).length,
      ),
    [displayRows, suspiciousList],
  );

  const total = clusterMetrics?.total_clusters ?? totalRows;
  const singletons = clusterMetrics?.singletons ?? 0;
  const ratio = total > 0 ? `${((singletons / total) * 100).toFixed(1)}%` : '0.0%';
  const summaryMean = clusterMetrics?.density_summary?.mean_density;
  const mean =
    typeof summaryMean === 'number' && Number.isFinite(summaryMean)
      ? formatProb(summaryMean)
      : displayRows.length > 0
        ? formatProb(
          displayRows.reduce(
            (a, c) => a + (typeof c.density === 'number' && Number.isFinite(c.density) ? c.density : 0),
            0,
          ) / displayRows.length,
        )
        : '0.000';

  const columns = useMemo<ColumnDef<ClusterSummaryRow>[]>(
    () => [
      { accessorKey: 'cluster_id', header: 'Cluster ID' },
      {
        accessorKey: 'size',
        header: 'Node count (size)',
        meta: { isNumeric: true },
        cell: (i) => formatInt(Number(i.getValue() ?? 0)),
      },
      {
        accessorKey: 'density',
        header: 'Edge density',
        meta: { isNumeric: true },
        cell: (i) => formatProb(Number(i.getValue() ?? 0)),
      },
      {
        accessorKey: 'maxst_bottleneck_confidence',
        header: 'MaxST Confidence',
        meta: { isNumeric: true },
        cell: (i) => {
          const raw =
            i.getValue<number | null | undefined>() ??
            suspiciousById.get(i.row.original.cluster_id)?.maxstConfidence ??
            null;
          if (typeof raw !== 'number' || !Number.isFinite(raw)) return <Text size="xs" c="dimmed">—</Text>;
          return <MaxstConfidenceValue value={raw} testId="maxst-confidence-cell" />;
        },
      },
      {
        accessorKey: 'is_oversized_hairball',
        header: 'Hairball / k-Truss',
        cell: (i) => {
          const isHairball = isHairballCluster(i.getValue(), i.row.original.size ?? 0);
          const susp = suspiciousById.get(i.row.original.cluster_id);
          const isKtruss = Boolean(i.row.original.is_ktruss_hairball ?? susp?.isKtrussHairball);
          const bridges = susp?.bridgeEdges.length ?? 0;
          return (
            <Group gap={4}>
              {isHairball ? (
                <Badge
                  color="orange"
                  size="xs"
                  leftSection={<AlertTriangle size={11} aria-hidden="true" />}
                  data-testid="hairball-warning-badge"
                >
                  Oversized Hairball
                </Badge>
              ) : !isKtruss ? (
                'Normal'
              ) : null}
              {isKtruss && (
                <Badge
                  color="orange"
                  variant="light"
                  size="xs"
                  leftSection={<AlertTriangle size={11} aria-hidden="true" />}
                  data-testid="ktruss-hairball-badge"
                >
                  k-Truss / Fiedler
                </Badge>
              )}
              {bridges > 0 && (
                <Badge
                  color="teal"
                  size="xs"
                  variant="light"
                  leftSection={<AlertTriangle size={11} aria-hidden="true" />}
                >
                  {formatInt(bridges)} Bridge{bridges === 1 ? '' : 's'}
                </Badge>
              )}
            </Group>
          );
        },
      },
    ],
    [suspiciousById],
  );

  const detailRecs = useMemo(() => (Array.isArray(detail?.records) ? detail.records : []), [detail]);
  const detailEdges = useMemo(() => (Array.isArray(detail?.edges) ? detail.edges : []), [detail]);
  const detailCols = useMemo<ColumnDef<Record<string, unknown>>[]>(() => {
    const keys = Array.from(new Set(detailRecs.flatMap((r) => Object.keys(r)))).filter((k) => !k.startsWith('__'));
    return keys.length > 0
      ? keys.map((k) => ({ id: k, header: k, accessorFn: (row) => row[k] }))
      : [{ id: 'unique_id', header: 'unique_id', accessorFn: (row) => row['unique_id'] }];
  }, [detailRecs]);
  const selectedSuspicious = selCluster ? suspiciousById.get(selCluster) : undefined;
  const selectedBridgeKeys = useMemo(
    () => new Set((selectedSuspicious?.bridgeEdges ?? []).map(([u, v]) => edgePairKey(u, v))),
    [selectedSuspicious],
  );
  const edgeRows = useMemo<DetailEdgeRow[]>(
    () =>
      detailEdges.map((edge) => {
        const lId = edgeSideId(edge, 'l');
        const rId = edgeSideId(edge, 'r');
        const sL = formatEdgeNodeId(lId, edge.source_dataset_l);
        const sR = formatEdgeNodeId(rId, edge.source_dataset_r);
        const isBridge =
          selectedBridgeKeys.has(edgePairKey(lId, rId)) || selectedBridgeKeys.has(edgePairKey(sL, sR));
        const mw = typeof edge.match_weight === 'number' && Number.isFinite(edge.match_weight) ? edge.match_weight : null;
        const mp =
          typeof edge.match_probability === 'number' && Number.isFinite(edge.match_probability)
            ? edge.match_probability
            : null;
        return { leftNode: sL || '—', rightNode: sR || '—', matchWeight: mw, matchProbability: mp, isBridge };
      }),
    [detailEdges, selectedBridgeKeys],
  );
  const edgeCols = useMemo<ColumnDef<DetailEdgeRow>[]>(
    () => [
      { accessorKey: 'leftNode', header: 'Left ID' },
      { accessorKey: 'rightNode', header: 'Right ID' },
      {
        accessorKey: 'matchWeight',
        header: 'Match weight',
        meta: { isNumeric: true },
        cell: (i) => formatWeight(i.getValue<number | null>()),
      },
      {
        accessorKey: 'matchProbability',
        header: 'Probability',
        meta: { isNumeric: true },
        cell: (i) => formatProb(i.getValue<number | null>()),
      },
      {
        accessorKey: 'isBridge',
        header: 'Topology',
        cell: (i) =>
          i.getValue<boolean>() ? (
            <Badge color="teal" variant="light" size="xs" data-testid="detail-bridge-edge-badge">
              Bridge Edge
            </Badge>
          ) : (
            <Text size="xs" c="dimmed">
              Internal
            </Text>
          ),
      },
    ],
    [],
  );

  return (
    <Stack gap="md">
      {error && <Alert color="orange" icon={<AlertTriangle size={16} />}>Outputs Error: {error}</Alert>}
      <SimpleGrid cols={{ base: 1, sm: 2, lg: 4 }} spacing="sm">
        {(
          [
            ['Total Resolved Clusters', formatInt(total), false, null],
            ['Singleton Ratio', ratio, false, null],
            ['Mean Cluster Density', mean, false, null],
            ['Oversized Clusters (> 500 nodes)', formatInt(oversizedCount), oversizedCount > 0, null],
          ] as const
        ).map(([label, val, badge, sub]) => (
          <Paper key={label} withBorder p="sm">
            <Group justify="space-between">
              <Text size="xs" c="dimmed" fw={600} tt="uppercase">
                {label}
              </Text>
              {badge && (
                <Badge color="orange" size="xs" leftSection={<AlertTriangle size={11} />}>
                  Large
                </Badge>
              )}
            </Group>
            <Text size="xl" fw={700} ff="monospace" className="tabular-nums">
              {val}
            </Text>
            {sub && <Text size="xs" c="dimmed">{sub}</Text>}
          </Paper>
        ))}
      </SimpleGrid>
      <Paper withBorder p="sm">
        <Group justify="space-between" mb={4}>
          <Group gap="xs">
            <Sliders size={14} aria-hidden="true" />
            <Text size="xs" fw={600}>
              Minimum cluster density filter
            </Text>
          </Group>
          <Text size="xs" fw={700} ff="monospace" className="tabular-nums">
            {draftDensity.toFixed(2)}
          </Text>
        </Group>
        <Slider
          size="sm"
          min={0}
          max={1}
          step={0.05}
          value={draftDensity}
          onChange={setDraftDensity}
          onChangeEnd={(val) => {
            setDraftDensity(val);
            setDensity(val);
            setPageIdx(0);
          }}
          thumbLabel="Minimum cluster density filter"
          label={(val) => val.toFixed(2)}
        />
      </Paper>
      <SuspiciousClustersSection
        suspiciousList={suspiciousList}
        totalBridgeEdges={totalBridgeEdges}
        onSelectCluster={setSelCluster}
      />
      <DataGrid
        data={displayRows}
        columns={columns}
        totalRows={totalRows}
        pageSize={CLUSTER_PAGE_SIZE}
        pageIndex={pageIdx}
        onPageChange={setPageIdx}
        onRowClick={(r) => setSelCluster(r.cluster_id)}
      />
      <ClusterDetailModal
        selCluster={selCluster}
        detail={detail}
        detailLoading={detailLoading}
        detailErr={detailErr}
        detailRecs={detailRecs}
        detailEdges={detailEdges}
        detailCols={detailCols}
        edgeRows={edgeRows}
        edgeCols={edgeCols}
        selectedSuspicious={selectedSuspicious}
        onClose={() => setSelCluster(null)}
      />
    </Stack>
  );
}
