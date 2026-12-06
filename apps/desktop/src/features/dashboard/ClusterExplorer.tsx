import React, { useEffect, useMemo, useState } from 'react';
import { Alert, Badge, Button, Group, Modal, Paper, SimpleGrid, Slider, Stack, Table, Text } from '@mantine/core';
import { AlertTriangle, CheckCircle2, GitCommitHorizontal, ShieldAlert, Sliders } from 'lucide-react';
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

const maxstTier = (v: number): { color: string; label: string; kind: 'high' | 'med' | 'low' } => (
  v >= 0.85
    ? { color: 'var(--mantine-color-teal-text)', label: 'High', kind: 'high' }
    : v >= 0.5
      ? { color: 'var(--mantine-color-yellow-text)', label: 'Med', kind: 'med' }
      : { color: 'var(--mantine-color-orange-text)', label: 'Low', kind: 'low' }
);

function MaxstConfidenceValue({ value, testId }: { value: number; testId?: string | undefined }): React.JSX.Element {
  const tier = maxstTier(value);
  const Icon = tier.kind === 'high' ? CheckCircle2 : tier.kind === 'med' ? AlertTriangle : ShieldAlert;
  return (
    <Group
      gap={4}
      wrap="nowrap"
      justify="flex-end"
      style={{ color: tier.color }}
      {...(testId
        ? { 'data-testid': testId }
        : {})}
    >
      <Icon size={12} aria-hidden="true" />
      <Text span size="xs" fw={600} ff="monospace" className="tabular-nums">{formatProb(value)}</Text>
      <Text span size="xs" fw={600}>({tier.label})</Text>
    </Group>
  );
}

export interface ClusterMetrics {
  total_clusters?: number |
  undefined;
  singletons?: number |
  undefined;
  multi_record_clusters?: number |
  undefined;
  total_records?: number |
  undefined;
  f1?: number | undefined;
  b3_f1?: number | undefined;
  truth_col?: string | null | undefined;
  ktruss_hairball_count?: number | undefined;
  min_maxst_confidence?: number | null | undefined;
  suspicious_clusters?: Array<Record<string, unknown>> | undefined;
  density_summary?: {
    mean_density?: number |
    null |
    undefined;
    min_density?: number |
    null |
    undefined;
    max_density?: number |
    null |
    undefined
  } |
  null |
  undefined;
}
export interface ClusterSummaryRow extends Record<string, unknown> {
  cluster_id: string; size: number; density: number;
  is_oversized_hairball?: boolean | undefined;
  is_ktruss_hairball?: boolean | undefined;
  maxst_bottleneck_confidence?: number | null | undefined;
}
const isHairballCluster = (flag: unknown, size: number): boolean => (typeof flag === 'boolean' ? flag : size > 500);
interface SuspiciousClusterView {
  clusterId: string;
  size: number;
  density: number;
  reason: string;
  bridgeEdges: Array<[string, string]>;
  isOversizedHairball: boolean;
  isKtrussHairball: boolean;
  maxstConfidence: number | null;
}
interface DetailEdgeRow extends Record<string, unknown> {
  leftNode: string;
  rightNode: string;
  matchWeight: number | null;
  matchProbability: number | null;
  isBridge: boolean;
}

const canonBridgeEndpoint = (raw: string): string => {
  const idx = raw.indexOf(':');
  if (idx <= 0) return raw.toLowerCase();
  const src = raw.slice(0, idx).trim().replace(/^(?:src_|norm_)/i, '');
  return `${src}:${raw.slice(idx + 1)}`.toLowerCase();
};
const edgePairKey = (a: string, b: string): string => {
  const ca = canonBridgeEndpoint(a);
  const cb = canonBridgeEndpoint(b);
  return ca <= cb ? `${ca}\0${cb}` : `${cb}\0${ca}`;
};
const edgeSideId = (row: Record<string, unknown>, side: 'l' | 'r'): string => {
  const raw = row[`unique_id_${side}`] ?? row[`join_key_${side}`] ?? row[`id_${side}`];
  return typeof raw === 'string' || typeof raw === 'number' ? String(raw) : '';
};
const formatEdgeNodeId = (id: string, rawSrc: unknown): string => {
  const src = typeof rawSrc === 'string' ? rawSrc.trim().replace(/^(?:src_|norm_)/i, '') : '';
  if (!src || !id) return id;
  return id.toLowerCase().startsWith(`${src.toLowerCase()}:`) ? id : `${src}:${id}`;
};
const parseSuspiciousClusters = (rawList: Array<Record<string, unknown>> | undefined): SuspiciousClusterView[] => {
  if (!Array.isArray(rawList)) return [];
  const out: SuspiciousClusterView[] = [];
  for (const item of rawList) {
    const cid = item.cluster_id;
    const clusterId = typeof cid === 'string' || typeof cid === 'number' ? String(cid) : '';
    if (!clusterId) continue;
    const size = typeof item.size === 'number' && Number.isFinite(item.size) ? item.size : 0;
    const density = typeof item.density === 'number' && Number.isFinite(item.density) ? item.density : 0;
    const reason = typeof item.reason === 'string' ? item.reason : '';
    const rawBridges = Array.isArray(item.bridge_edges) ? item.bridge_edges : [];
    const bridgeEdges: Array<[string, string]> = [];
    for (const pair of rawBridges) {
      if (Array.isArray(pair) && pair.length >= 2 && pair[0] != null && pair[1] != null) {
        bridgeEdges.push([String(pair[0]), String(pair[1])]);
      }
    }
    const rawConf = item.maxst_bottleneck_confidence;
    const maxstConfidence = typeof rawConf === 'number' && Number.isFinite(rawConf) ? rawConf : null;
    out.push({
      clusterId,
      size,
      density,
      reason,
      bridgeEdges,
      isOversizedHairball: isHairballCluster(
        item.is_oversized_hairball,
        size
      ),
      isKtrussHairball: Boolean(item.is_ktruss_hairball),
      maxstConfidence
    });
  }
  return out;
};

export const CLUSTER_PAGE_SIZE = 20;

export function ClusterExplorer({
  modelVersion, clusterMetrics,
}: {
  modelVersion?: string | undefined; clusterMetrics?: ClusterMetrics | null | undefined;
}): React.JSX.Element {
  const { client } = useEngine(), selectedProject = useUIStore((s) => s.selectedProject);
  const [density, setDensity] = useState(0), [draftDensity, setDraftDensity] = useState(0);
  const [pageIdx, setPageIdx] = useState(0), [selCluster, setSelCluster] = useState<string | null>(null);
  const mParams = modelVersion ? { model_version: modelVersion } : undefined;
  useEffect(() => { setSelCluster(null); setPageIdx(0); setDensity(0); setDraftDensity(0); }, [selectedProject]);
  useEffect(() => { setPageIdx(0); }, [modelVersion]);

  const clusterQueryParams = useMemo(
    () =>
      density === 0
        ? {
          ...(modelVersion
            ? { model_version: modelVersion }
            : {}),
          limit: CLUSTER_PAGE_SIZE,
          offset: pageIdx * CLUSTER_PAGE_SIZE
        }
        : {
          ...(modelVersion
            ? { model_version: modelVersion }
            : {}),
          limit: CLUSTER_PAGE_SIZE + 1,
          offset: pageIdx * CLUSTER_PAGE_SIZE,
          min_density: density
        },
    [density, modelVersion, pageIdx],
  );
  const { data: clusterListData, error: clErr } = useQuery({
    queryKey: [...queryKeys.outputs.clusters(modelVersion, selectedProject), pageIdx, CLUSTER_PAGE_SIZE, density],
    queryFn: async ({ signal }) => (client
      ? (unwrap(await listClustersApiV1OutputsClustersGet(
        clusterQueryParams,
        {
          client,
          signal
        }
      )) as ClusterSummaryRow[])
      : []),
    enabled: Boolean(client), retry: false,
  });
  const { data: detail, isLoading: detailLoading, error: detailErr } = useQuery({
    queryKey: [...queryKeys.outputs.all, 'cluster-detail', selectedProject, modelVersion ?? 'active', selCluster],
    queryFn: async ({ signal }) => (client &&
      selCluster
      ? unwrap(await getClusterDetailApiV1OutputsClustersClusterIdGet(
        selCluster,
        mParams,
        {
          client,
          signal
        }
      ))
      : null),
    enabled: Boolean(client && selCluster), retry: false,
  });

  const clusterList = useMemo(() => (Array.isArray(clusterListData) ? clusterListData : []), [clusterListData]);
  const error = clErr &&
    !(clErr instanceof ApiError &&
      (clErr.status === 404 ||
        clErr.status === 409))
    ? (clErr instanceof Error
      ? clErr.message
      : 'Failed to load clusters')
    : null;
  const suspiciousList = useMemo(
    () => parseSuspiciousClusters(clusterMetrics?.suspicious_clusters),
    [clusterMetrics?.suspicious_clusters]
  );
  const suspiciousById = useMemo(() => new Map(suspiciousList.map((s) => [s.clusterId, s])), [suspiciousList]);
  const totalBridgeEdges = useMemo(
    () => suspiciousList.reduce(
      (
        acc,
        s
      ) => acc + s.bridgeEdges.length,
      0
    ),
    [suspiciousList]
  );

  const { displayRows, totalRows } = useMemo(() => {
    if (density === 0) {
      const isUnpaginatedMock = clusterList.length > CLUSTER_PAGE_SIZE;
      const pageRows = isUnpaginatedMock
        ? clusterList.slice(
          pageIdx * CLUSTER_PAGE_SIZE,
          (pageIdx + 1) * CLUSTER_PAGE_SIZE
        )
        : clusterList;
      const rowsTotal = Math.max(
        clusterMetrics?.total_clusters ??
        0,
        isUnpaginatedMock
          ? clusterList.length
          : pageIdx * CLUSTER_PAGE_SIZE + pageRows.length
      );
      return { displayRows: pageRows, totalRows: rowsTotal };
    }
    const filteredRaw = clusterList.filter((c) => (typeof c.density === 'number' &&
      Number.isFinite(c.density)
      ? c.density
      : 0) >= density);
    const isUnpaginatedMock = clusterList.length > CLUSTER_PAGE_SIZE + 1;
    const pageRows = isUnpaginatedMock
      ? filteredRaw.slice(
        pageIdx * CLUSTER_PAGE_SIZE,
        (pageIdx + 1) * CLUSTER_PAGE_SIZE
      )
      : filteredRaw.slice(
        0,
        CLUSTER_PAGE_SIZE
      );
    const hasMore = isUnpaginatedMock
      ? filteredRaw.length > (pageIdx + 1) * CLUSTER_PAGE_SIZE
      : filteredRaw.length > CLUSTER_PAGE_SIZE;
    const rowsTotal = hasMore ? (pageIdx + 2) * CLUSTER_PAGE_SIZE : pageIdx * CLUSTER_PAGE_SIZE + pageRows.length;
    return { displayRows: pageRows, totalRows: rowsTotal };
  }, [clusterList, clusterMetrics?.total_clusters, density, pageIdx]);

  const oversizedCount = useMemo(
    () => Math.max(
      suspiciousList.filter((s) => s.isOversizedHairball).length,
      displayRows.filter((c) => isHairballCluster(
        c.is_oversized_hairball,
        c.size ??
        0
      )).length
    ),
    [displayRows, suspiciousList],
  );

  const total = clusterMetrics?.total_clusters ?? totalRows, singletons = clusterMetrics?.singletons ?? 0;
  const ratio = total > 0 ? `${((singletons / total) * 100).toFixed(1)}%` : '0.0%';
  const summaryMean = clusterMetrics?.density_summary?.mean_density;
  const mean = typeof summaryMean === 'number' &&
    Number.isFinite(summaryMean)
    ? formatProb(summaryMean)
    : (displayRows.length > 0
      ? formatProb(displayRows.reduce(
        (
          a,
          c
        ) => a + (typeof c.density === 'number' &&
          Number.isFinite(c.density)
          ? c.density
          : 0),
        0
      ) / displayRows.length)
      : '0.000');

  const columns = useMemo<ColumnDef<ClusterSummaryRow>[]>(() => [
    { accessorKey: 'cluster_id', header: 'Cluster ID' },
    {
      accessorKey: 'size',
      header: 'Node count (size)',
      meta: { isNumeric: true },
      cell: (i) => formatInt(Number(i.getValue() ??
        0))
    },
    {
      accessorKey: 'density',
      header: 'Edge density',
      meta: { isNumeric: true },
      cell: (i) => formatProb(Number(i.getValue() ??
        0))
    },
    {
      accessorKey: 'maxst_bottleneck_confidence',
      header: 'MaxST Confidence',
      meta: { isNumeric: true },
      cell: (i) => {
        const raw = i.getValue<number |
          null |
          undefined>() ??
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
            {isHairball
              ? <Badge
                color="orange"
                size="xs"
                leftSection={<AlertTriangle
                  size={11}
                  aria-hidden="true"
                />}
                data-testid="hairball-warning-badge"
              >Oversized Hairball</Badge>
              : (!isKtruss
                ? 'Normal'
                : null)}
            {isKtruss &&
              <Badge
                color="orange"
                variant="light"
                size="xs"
                leftSection={<AlertTriangle
                  size={11}
                  aria-hidden="true"
                />}
                data-testid="ktruss-hairball-badge"
              >k-Truss / Fiedler</Badge>}
            {bridges > 0 &&
              <Badge
                color="teal"
                size="xs"
                variant="light"
                leftSection={<GitCommitHorizontal
                  size={11}
                  aria-hidden="true"
                />}
              >{formatInt(bridges)} Bridge{bridges === 1
                ? ''
                : 's'}</Badge>}
          </Group>
        );
      },
    },
  ], [suspiciousById]);

  const detailRecs = useMemo(() => (Array.isArray(detail?.records) ? detail.records : []), [detail]);
  const detailEdges = useMemo(() => (Array.isArray(detail?.edges) ? detail.edges : []), [detail]);
  const detailCols = useMemo<ColumnDef<Record<string, unknown>>[]>(() => {
    const keys = Array.from(new Set(detailRecs.flatMap((r) => Object.keys(r)))).filter((k) => !k.startsWith('__'));
    return keys.length > 0
      ? keys.map((k) => ({
        id: k,
        header: k,
        accessorFn: (row) => row[k]
      }))
      : [{
        id: 'unique_id',
        header: 'unique_id',
        accessorFn: (row) => row['unique_id']
      }];
  }, [detailRecs]);
  const selectedSuspicious = selCluster ? suspiciousById.get(selCluster) : undefined;
  const selectedBridgeKeys = useMemo(
    () => new Set((selectedSuspicious?.bridgeEdges ??
      []).map(([u, v]) => edgePairKey(
        u,
        v
      ))),
    [selectedSuspicious]
  );

  const edgeRows = useMemo<DetailEdgeRow[]>(
    () => detailEdges.map((edge) => {
      const lId = edgeSideId(edge, 'l');
      const rId = edgeSideId(edge, 'r');
      const sL = formatEdgeNodeId(lId, edge.source_dataset_l);
      const sR = formatEdgeNodeId(rId, edge.source_dataset_r);
      const isBridge = selectedBridgeKeys.has(edgePairKey(lId, rId)) || selectedBridgeKeys.has(edgePairKey(sL, sR));
      const mw = typeof edge.match_weight === 'number' && Number.isFinite(edge.match_weight) ? edge.match_weight : null;
      const mp = typeof edge.match_probability === 'number' &&
        Number.isFinite(edge.match_probability)
        ? edge.match_probability
        : null;
      return { leftNode: sL || '—', rightNode: sR || '—', matchWeight: mw, matchProbability: mp, isBridge };
    }),
    [detailEdges, selectedBridgeKeys],
  );
  const edgeCols = useMemo<ColumnDef<DetailEdgeRow>[]>(() => [
    { accessorKey: 'leftNode', header: 'Left ID' },
    { accessorKey: 'rightNode', header: 'Right ID' },
    {
      accessorKey: 'matchWeight',
      header: 'Match weight',
      meta: { isNumeric: true },
      cell: (i) => formatWeight(i.getValue<number |
        null>())
    },
    {
      accessorKey: 'matchProbability',
      header: 'Probability',
      meta: { isNumeric: true },
      cell: (i) => formatProb(i.getValue<number |
        null>())
    },
    {
      accessorKey: 'isBridge',
      header: 'Topology',
      cell: (i) => (i.getValue<boolean>()
        ? <Badge color="teal" variant="light" size="xs" data-testid="detail-bridge-edge-badge">Bridge Edge</Badge>
        : <Text size="xs" c="dimmed">Internal</Text>),
    },
  ], []);

  return (
    <Stack gap="md">
      {error && <Alert color="orange" icon={<AlertTriangle size={16} />}>Outputs Error: {error}</Alert>}
      <SimpleGrid cols={{ base: 1, sm: 2, lg: 4 }} spacing="sm">
        {([
          ['Total Resolved Clusters', formatInt(total), false, null],
          ['Singleton Ratio', ratio, false, null],
          ['Mean Cluster Density', mean, false, null],
          ['Oversized Clusters (> 500 nodes)', formatInt(oversizedCount), oversizedCount > 0, null],
        ] as const).map(([label, val, badge, sub]) => (
          <Paper key={label} withBorder p="sm">
            <Group justify="space-between">
              <Text
                size="xs"
                c="dimmed"
                fw={600}
                tt="uppercase"
              >
                {label}
              </Text>
              {badge &&
                <Badge
                  color="orange"
                  size="xs"
                  leftSection={<AlertTriangle size={11} />}
                >Large</Badge>}
            </Group>
            <Text size="xl" fw={700} ff="monospace" className="tabular-nums">{val}</Text>
            {sub && <Text size="xs" c="dimmed">{sub}</Text>}
          </Paper>
        ))}
      </SimpleGrid>
      <Paper withBorder p="sm">
        <Group justify="space-between" mb={4}>
          <Group gap="xs">
            <Sliders size={14} aria-hidden="true" />
            <Text size="xs" fw={600}>Minimum cluster density filter</Text>
          </Group>
          <Text size="xs" fw={700} ff="monospace" className="tabular-nums">{draftDensity.toFixed(2)}</Text>
        </Group>
        <Slider
          size="sm"
          min={0}
          max={1}
          step={0.05}
          value={draftDensity}
          onChange={setDraftDensity}
          onChangeEnd={(val) => { setDraftDensity(val); setDensity(val); setPageIdx(0); }}
          thumbLabel="Minimum cluster density filter"
          label={(val) => val.toFixed(2)}
        />
      </Paper>
      {suspiciousList.length > 0 && (
        <Paper withBorder p="sm" data-testid="suspicious-clusters-section">
          <Group justify="space-between" mb="xs" wrap="wrap" gap="xs">
            <Group gap="xs">
              <AlertTriangle
                size={15}
                aria-hidden="true"
              />
              <Text
                size="xs"
                fw={600}
              >Suspicious clusters &amp; bridge edges</Text>
            </Group>
            <Group gap="xs">
              <Badge
                color="orange"
                size="xs"
                variant="light"
                className="tabular-nums"
              >{formatInt(suspiciousList.length)} Flagged</Badge>
              {totalBridgeEdges > 0 &&
                <Badge
                  color="teal"
                  size="xs"
                  variant="light"
                  className="tabular-nums"
                  data-testid="total-bridge-edges-badge"
                >{formatInt(totalBridgeEdges)} Bridge Edge{totalBridgeEdges === 1
                  ? ''
                  : 's'}</Badge>}
            </Group>
          </Group>
          <Table striped highlightOnHover withTableBorder fz="xs">
            <Table.Thead>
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
              {suspiciousList.map((sc) => (
                <Table.Tr key={sc.clusterId}>
                  <Table.Td>
                    <Button
                      size="compact-xs"
                      variant="subtle"
                      ff="monospace"
                      onClick={() => setSelCluster(sc.clusterId)}
                    >
                      {sc.clusterId}
                    </Button>
                  </Table.Td>
                  <Table.Td ta="right" ff="monospace" className="tabular-nums">{formatInt(sc.size)}</Table.Td>
                  <Table.Td ta="right" ff="monospace" className="tabular-nums">{formatProb(sc.density)}</Table.Td>
                  <Table.Td ta="right" ff="monospace" className="tabular-nums">
                    {sc.maxstConfidence !== null ? <MaxstConfidenceValue value={sc.maxstConfidence} /> : '—'}
                  </Table.Td>
                  <Table.Td>
                    <Group gap={4} wrap="wrap">
                      {sc.isOversizedHairball && <Badge color="orange" size="xs" variant="light">Hairball</Badge>}
                      {sc.isKtrussHairball && <Badge color="orange" size="xs" variant="light">k-Truss/Fiedler</Badge>}
                      {sc.bridgeEdges.length > 0 &&
                        <Badge
                          color="teal"
                          size="xs"
                          variant="light"
                          className="tabular-nums"
                        >{formatInt(sc.bridgeEdges.length)} Bridge{sc.bridgeEdges.length === 1
                          ? ''
                          : 's'}</Badge>}
                      {sc.reason && <Text size="xs" c="dimmed">{sc.reason}</Text>}
                    </Group>
                  </Table.Td>
                  <Table.Td>
                    {sc.bridgeEdges.length > 0 ? (
                      <Group gap={4} wrap="wrap">
                        {sc.bridgeEdges.slice(0, 5).map(([u, v]) => (
                          <Badge
                            key={`${u}-${v}`}
                            variant="outline"
                            color="teal"
                            size="xs"
                            ff="monospace"
                          >{u} ↔ {v}</Badge>
                        ))}
                        {sc.bridgeEdges.length > 5 &&
                          <Badge
                            variant="light"
                            color="gray"
                            size="xs"
                            className="tabular-nums"
                          >+{formatInt(sc.bridgeEdges.length - 5)} more</Badge>}
                      </Group>
                    ) : (
                      <Text size="xs" c="dimmed">—</Text>
                    )}
                  </Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </Paper>
      )}
      <DataGrid
        data={displayRows}
        columns={columns}
        totalRows={totalRows}
        pageSize={CLUSTER_PAGE_SIZE}
        pageIndex={pageIdx}
        onPageChange={setPageIdx}
        onRowClick={(r) => setSelCluster(r.cluster_id)}
      />
      <Modal
        opened={selCluster !== null}
        onClose={() => setSelCluster(null)}
        title={`Cluster ${selCluster ??
          ''} Member Records`}
        size="xl"
        closeButtonProps={{ 'aria-label': 'Close cluster member records modal' }}
      >
        {detailLoading ? <Text
          size="xs"
          c="dimmed"
          p="md"
        >Loading member records...</Text> : detailErr ? <Alert
          color="orange"
          icon={<AlertTriangle size={16} />}
          role="alert"
        >Failed to load cluster member records: {detailErr instanceof Error
          ? detailErr.message
          : String(detailErr)}</Alert> : (
          <Stack gap="md">
            {(Boolean(detail?.records_truncated) || Boolean(detail?.edges_truncated)) && (
              <Alert
                color="orange"
                variant="light"
                icon={<AlertTriangle
                  size={16}
                  aria-hidden="true"
                />}
                role="status"
                data-testid="cluster-truncation-alert"
              >
                <Text size="xs" fw={600}>
                  Large cluster preview truncated:
                  {detail?.records_truncated
                    ? ` showing ${formatInt(detailRecs.length)} of ${formatInt(detail.total_records ??
                      detailRecs.length)} total records`
                    : ''}
                  {detail?.records_truncated && detail?.edges_truncated ? ';' : ''}
                  {detail?.edges_truncated
                    ? ` showing ${formatInt(detailEdges.length)} of ${formatInt(detail.total_edges ??
                      detailEdges.length)} total edges`
                    : ''}.
                </Text>
              </Alert>
            )}
            {selectedSuspicious && (selectedSuspicious.reason || selectedSuspicious.bridgeEdges.length > 0) && (
              <Paper withBorder p="xs" data-testid="cluster-detail-suspicious-banner">
                <Group justify="space-between" wrap="wrap" gap="xs">
                  <Group gap="xs">
                    <GitCommitHorizontal size={14} aria-hidden="true" />
                    <Text size="xs" fw={600}>{selectedSuspicious.reason || 'Suspicious cluster'}</Text>
                  </Group>
                  {selectedSuspicious.bridgeEdges.length > 0 && (
                    <Group gap={4} wrap="wrap">
                      {selectedSuspicious.bridgeEdges.slice(0, 5).map(([u, v]) => (
                        <Badge key={`${u}-${v}`} variant="light" color="teal" size="xs" ff="monospace">{u} ↔ {v}</Badge>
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
                  <Text size="xs" fw={600}>Intra-cluster edges</Text>
                  <Badge
                    size="xs"
                    variant="light"
                    className="tabular-nums"
                  >{formatInt(edgeRows.length)} Edge{edgeRows.length === 1
                    ? ''
                    : 's'}</Badge>
                </Group>
                <DataGrid data={edgeRows} columns={edgeCols} pageSize={500} />
              </Stack>
            )}
          </Stack>
        )}
      </Modal>
    </Stack>
  );
}
