import React, { useMemo, useState } from 'react';
import { Group, Stack, Tabs, Text, Title } from '@mantine/core';
import { DownloadCloud, GitMerge, Network } from 'lucide-react';
import { useQuery } from '@tanstack/react-query';
import { unwrap } from '@/api/client';
import {
  getClusterMetricsApiV1DashboardClusterMetricsGet,
  getDashboardKpisApiV1DashboardKpisGet,
  getPredictStatusApiV1PredictStatusGet,
  listClustersApiV1OutputsClustersGet,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { CLUSTER_PAGE_SIZE, ClusterExplorer, type ClusterMetrics } from '@/features/dashboard/ClusterExplorer';
import { IncrementalMatchingView } from '@/features/outputs/IncrementalMatchingView';
import { SurvivorshipEditor } from '@/features/outputs/SurvivorshipEditor';
import { useUIStore } from '@/state/useUIStore';
import { ClusterWeightSummaryPanel } from './outputs/ClusterWeightSummaryPanel';
import { ExportPanel } from './outputs/ExportPanel';
import { ExportProgressBanner } from './outputs/ExportProgressBanner';
import {
  getPairsExportMeta,
  MAX_CLUSTER_SUMMARY_LIMIT,
  useFallbackPairsTotal,
  type ExportDatasetType,
} from './outputs/exportHelpers';

export { ExportPanel, IncrementalMatchingView, type ExportDatasetType };

export function OutputsView(): React.JSX.Element {
  const rawSubStep = useUIStore((s) => s.activeSubStep.outputs);
  const setActiveSubStep = useUIStore((s) => s.setActiveSubStep);
  const projectMetadata = useUIStore((s) => s.projectMetadata);
  const selectedProject = useUIStore((s) => s.selectedProject);
  const { client } = useEngine();
  const rawTab = rawSubStep || 'export';
  const currentTab =
    rawTab === 'clusters' || rawTab === 'graph' ? 'clusters' : rawTab === 'incremental' ? 'incremental' : 'export';
  const verStr = projectMetadata?.activeModelVersion != null ? String(projectMetadata.activeModelVersion) : undefined;

  const { data: predictStatus } = useQuery({
    queryKey: [...queryKeys.predict.status(), selectedProject] as const,
    queryFn: async ({ signal }) =>
      unwrap(await getPredictStatusApiV1PredictStatusGet({ client: client ?? undefined, signal })),
    enabled: Boolean(client),
  });
  const rawClustersVer = predictStatus?.clusters_model_version;
  const clustersVerStr = rawClustersVer || verStr;
  const mParams = clustersVerStr ? { model_version: clustersVerStr } : undefined;

  const { data: metricsData } = useQuery({
    queryKey: [...queryKeys.dashboard.clusterMetrics(clustersVerStr), selectedProject] as const,
    queryFn: async ({ signal }) =>
      unwrap(await getClusterMetricsApiV1DashboardClusterMetricsGet(mParams, { client: client ?? undefined, signal })),
    enabled: Boolean(client),
    retry: false,
  });
  const { data: kpisData } = useQuery({
    queryKey: [...queryKeys.dashboard.kpis(clustersVerStr), selectedProject] as const,
    queryFn: async ({ signal }) =>
      unwrap(await getDashboardKpisApiV1DashboardKpisGet(mParams, { client: client ?? undefined, signal })),
    enabled: Boolean(client),
    retry: false,
  });
  const clusterMetrics = useMemo<ClusterMetrics | null>(
    () =>
      !metricsData && !kpisData
        ? null
        : {
            ...kpisData,
            ...metricsData,
            ...(typeof kpisData?.total_records === 'number' ? { total_records: kpisData.total_records } : {}),
          },
    [metricsData, kpisData],
  );
  const multiClusterCount = clusterMetrics?.multi_record_clusters ?? 0;
  const summaryLimit =
    multiClusterCount > CLUSTER_PAGE_SIZE ? Math.min(MAX_CLUSTER_SUMMARY_LIMIT, multiClusterCount) : CLUSTER_PAGE_SIZE;
  const initialClusterParams = useMemo(
    () => ({ ...(clustersVerStr ? { model_version: clustersVerStr } : {}), limit: summaryLimit, offset: 0 }),
    [clustersVerStr, summaryLimit],
  );
  const { data: clusterSummaryData } = useQuery({
    queryKey: [...queryKeys.outputs.clusters(clustersVerStr, selectedProject), 0, summaryLimit, 0],
    queryFn: async ({ signal }) =>
      client ? unwrap(await listClustersApiV1OutputsClustersGet(initialClusterParams, { client, signal })) : [],
    enabled: Boolean(client) && currentTab === 'clusters',
    retry: false,
  });
  const clusterSummaryRows = useMemo(
    () => (Array.isArray(clusterSummaryData) ? clusterSummaryData : []),
    [clusterSummaryData],
  );

  const [exportType, setExportType] = useState<ExportDatasetType>('clusters');
  const { needsFallbackPairs } = getPairsExportMeta(
    exportType,
    projectMetadata?.activeModelVersion ?? 1,
    rawClustersVer ?? undefined,
    predictStatus?.scored_pairs_count,
    predictStatus?.full_ready,
  );
  const fallbackPairsTotal = useFallbackPairsTotal(needsFallbackPairs, rawClustersVer ?? undefined, selectedProject);
  const totalRows =
    clusterMetrics?.total_records ??
    (projectMetadata as { totalRows?: number } | null)?.totalRows ??
    clusterMetrics?.total_clusters ??
    0;
  const exportRowCount =
    exportType === 'pairs'
      ? needsFallbackPairs
        ? (fallbackPairsTotal ?? 0)
        : (predictStatus?.scored_pairs_count ?? 0)
      : exportType === 'posterior_mi'
        ? totalRows * 20
        : totalRows;

  return (
    <Stack gap="md">
      <div>
        <Group gap="xs">
          <DownloadCloud size={20} className="text-primary" aria-hidden="true" />
          <Title order={1} fz={24} lh="32px" fw={600}>
            Clusters, Incremental Linkage &amp; Output Export
          </Title>
        </Group>
        <Text size="xs" c="dimmed">
          Inspect resolved entity clusters, perform incremental matching, or export datasets with provenance metadata
        </Text>
      </div>
      <Tabs keepMounted={false} value={currentTab} onChange={(v) => { if (v) setActiveSubStep('outputs', v); }}>
        <Tabs.List>
          <Tabs.Tab value="clusters" leftSection={<Network size={14} />}>
            Clusters &amp; Graph
          </Tabs.Tab>
          <Tabs.Tab value="export" leftSection={<DownloadCloud size={14} />}>
            Export Datasets
          </Tabs.Tab>
          <Tabs.Tab value="incremental" leftSection={<GitMerge size={14} />}>
            Incremental Matching
          </Tabs.Tab>
        </Tabs.List>
        <Tabs.Panel value="clusters" pt="md">
          <Stack gap="md">
            <ClusterWeightSummaryPanel rows={clusterSummaryRows} clusterMetrics={clusterMetrics} />
            <ClusterExplorer
              {...(clustersVerStr ? { modelVersion: clustersVerStr } : {})}
              clusterMetrics={clusterMetrics}
            />
          </Stack>
        </Tabs.Panel>
        <Tabs.Panel value="export" pt="md">
          <Stack gap="md">
            <ExportProgressBanner totalRows={exportRowCount} />
            <ExportPanel
              totalRows={totalRows}
              scoredPairsCount={predictStatus?.scored_pairs_count}
              fullReady={predictStatus?.full_ready}
              exportType={exportType}
              onExportTypeChange={setExportType}
              activeModelVersion={projectMetadata?.activeModelVersion ?? 1}
              {...(predictStatus?.clusters_model_version != null
                ? { clustersModelVersion: predictStatus.clusters_model_version }
                : {})}
            />
            <SurvivorshipEditor />
          </Stack>
        </Tabs.Panel>
        <Tabs.Panel value="incremental" pt="md">
          <IncrementalMatchingView />
        </Tabs.Panel>
      </Tabs>
    </Stack>
  );
}
