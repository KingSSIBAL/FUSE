import React, { useState, useEffect, useMemo, useRef } from 'react';
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Group,
  Paper,
  Progress,
  SegmentedControl,
  SimpleGrid,
  Stack,
  Table,
  Tabs,
  Text,
  Title,
  Tooltip
} from '@mantine/core';
import {
  DownloadCloud, FileSpreadsheet, FileText, Database, Info, CheckCircle2,
  GitMerge, Network, AlertTriangle, RefreshCw,
} from 'lucide-react';
import { isTauri } from '@tauri-apps/api/core';
import { save } from '@tauri-apps/plugin-dialog';
import { useQuery } from '@tanstack/react-query';
import { unwrap, waitForJob } from '@/api/client';
import {
  getClusterMetricsApiV1DashboardClusterMetricsGet,
  getDashboardKpisApiV1DashboardKpisGet,
  getJobApiV1JobsJobIdGet,
  getModelPackageApiV1OutputsModelPackageGet,
  getPredictStatusApiV1PredictStatusGet,
  listClustersApiV1OutputsClustersGet,
  previewScoredPairsApiV1PredictPairsGet,
  submitExcelExportApiV1OutputsExportExcelPost,
  submitExportApiV1OutputsExportPost,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useEngine } from '@/context/EngineContext';
import { formatInt, formatWeight, normalizeModelVer } from '@/lib/format';
import { downloadBlob } from '@/lib/download';
import { showToast } from '@/lib/toast';
import { CLUSTER_PAGE_SIZE, ClusterExplorer, type ClusterMetrics } from '@/features/dashboard/ClusterExplorer';
import { IncrementalMatchingView } from '@/features/outputs/IncrementalMatchingView';
import { SurvivorshipEditor } from '@/features/outputs/SurvivorshipEditor';

export { IncrementalMatchingView };

const EXCEL_ROW_LIMIT = 1_048_575;
// shortcut: caps client weight aggregation at /outputs/clusters max limit=5000, upgrade to server-side SQL weight summary if >5k multi-record clusters need KPIs
const MAX_CLUSTER_SUMMARY_LIMIT = 5000;

export type ExportDatasetType = 'clusters' | 'pairs' | 'golden_records' | 'posterior_mi';

function getPairsExportMeta(
  exportType: ExportDatasetType,
  activeModelVersion: string | number,
  clustersModelVersion: string | number | undefined,
  scoredPairsCount: number | undefined,
  fullReady: boolean | undefined,
) {
  const activeVer = normalizeModelVer(activeModelVersion);
  const clustersVer = clustersModelVersion != null ? normalizeModelVer(clustersModelVersion) : activeVer;
  const pairsReady = fullReady ?? ((scoredPairsCount ?? 0) > 0 || clustersVer === activeVer);
  const targetVer = exportType === 'pairs' ? (pairsReady ? activeVer : clustersVer) : clustersVer;
  const needsFallbackPairs = exportType === 'pairs' &&
    !pairsReady &&
    clustersVer !== activeVer &&
    clustersModelVersion != null;
  return { activeVer, targetVer, needsFallbackPairs };
}
function useFallbackPairsTotal(
  enabled: boolean,
  modelVersion: string |
    number |
    undefined,
  selectedProject: string |
    null
): number |
  undefined {
  const { client } = useEngine();
  const ver = modelVersion != null ? String(modelVersion).trim() : '';
  const { data } = useQuery({
    queryKey: [...queryKeys.predict.all, 'pairs-count', ver, selectedProject] as const,
    queryFn: async ({ signal }) => unwrap(await previewScoredPairsApiV1PredictPairsGet(
      {
        model_version: ver,
        limit: 1
      },
      {
        client: client ??
          undefined,
        signal
      }
    )),
    enabled: Boolean(client) && enabled && ver.length > 0,
    retry: false,
  });
  return typeof data?.total === 'number' ? data.total : undefined;
}
const FORMATS = [
  { id: 'parquet' as const, title: 'Apache Parquet', icon: Database, desc: 'ZSTD compressed (122,880 row groups).' },
  { id: 'csv' as const, title: 'Standard CSV', icon: FileText, desc: 'UTF-8 encoded CSV for universal compatibility.' },
  {
    id: 'xlsx' as const,
    title: 'Microsoft Excel (.xlsx)',
    icon: FileSpreadsheet,
    desc: 'Spreadsheet workbook. Max 1,048,575 rows.'
  },
] as const;

function readResolvedPath(jobData: Record<string, unknown> | undefined): string | undefined {
  if (!jobData) return undefined;
  const params = (jobData.params ?? jobData.params_json) as Record<string, unknown> | undefined;
  const rp = params?.resolved_path;
  return typeof rp === 'string' && rp.trim() ? rp.trim() : undefined;
}

export function ExportPanel({
  totalRows = 0, scoredPairsCount, fullReady, exportType: controlledExportType, onExportTypeChange, activeModelVersion = 1, clustersModelVersion,
}: {
  totalRows?: number |
  undefined;
  scoredPairsCount?: number |
  undefined;
  fullReady?: boolean |
  undefined;
  exportType?: ExportDatasetType |
  undefined;
  onExportTypeChange?: ((next: ExportDatasetType) => void) |
  undefined;
  activeModelVersion?: string |
  number |
  undefined;
  clustersModelVersion?: string |
  number |
  undefined;
}): React.JSX.Element {
  const { client } = useEngine();
  const projectMetadata = useUIStore((s) => s.projectMetadata);
  const [internalExportType, setInternalExportType] = useState<ExportDatasetType>('clusters');
  const exportType = controlledExportType ?? internalExportType;
  const setExportType = onExportTypeChange ?? setInternalExportType;

  const [format, setFormat] = useState<'parquet' | 'csv' | 'xlsx'>('parquet');
  const [sanitizeOwasp, setSanitizeOwasp] = useState(true);
  const [isExporting, setIsExporting] = useState(false);
  const [isDownloadingPkg, setIsDownloadingPkg] = useState(false);
  const [completedMsg, setCompletedMsg] = useState<string | null>(null);
  const exportingRef = useRef(false);
  const exportSeqRef = useRef(0);
  const downloadingRef = useRef(false);
  const pkgSeqRef = useRef(0);

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    exportSeqRef.current += 1;
    exportingRef.current = false;
    pkgSeqRef.current += 1;
    downloadingRef.current = false;
    setIsExporting(false);
    setIsDownloadingPkg(false);
    setCompletedMsg(null);
  });

  useEffect(() => () => {
    exportingRef.current = false;
    exportSeqRef.current += 1;
    downloadingRef.current = false;
    pkgSeqRef.current += 1;
  }, []);

  const {
    activeVer,
    targetVer,
    needsFallbackPairs
  } = getPairsExportMeta(
    exportType,
    activeModelVersion,
    clustersModelVersion,
    scoredPairsCount,
    fullReady
  );
  const fallbackPairsTotal = useFallbackPairsTotal(needsFallbackPairs, clustersModelVersion, selectedProject);
  const effectiveRows = exportType === 'pairs'
    ? (needsFallbackPairs
      ? (fallbackPairsTotal ??
        0)
      : (scoredPairsCount ??
        0))
    : (exportType === 'posterior_mi'
      ? totalRows * 20
      : totalRows);
  const isExcelDisabled = effectiveRows > EXCEL_ROW_LIMIT;

  const { data: pkgRaw } = useQuery({
    queryKey: [...queryKeys.outputs.modelPackage(String(activeModelVersion)), selectedProject] as const,
    queryFn: async ({ signal }) => unwrap(await getModelPackageApiV1OutputsModelPackageGet(
      { model_version: String(activeModelVersion) },
      {
        client: client ??
          undefined,
        signal
      }
    )),
    enabled: Boolean(client),
  });
  const pkg = pkgRaw as Record<string, unknown> | undefined;

  useEffect(() => { if (format === 'xlsx' && isExcelDisabled) setFormat('parquet'); }, [format, isExcelDisabled]);

  const handleExport = async () => {
    if (!client || exportingRef.current || (format === 'xlsx' && isExcelDisabled)) return;
    exportingRef.current = true;
    const isProjectStale = captureGuard();
    const seq = ++exportSeqRef.current;
    const isStale = () => isProjectStale() || exportSeqRef.current !== seq;
    setIsExporting(true);
    setCompletedMsg(null);
    let chosenPath = `${exportType}_v${targetVer}.${format}`;
    const projectDir = projectMetadata?.path?.trim().replace(/[\\/]+$/, '');
    const defaultSavePath = projectDir ? `${projectDir}/exports/${chosenPath}` : chosenPath;
    if (isTauri()) {
      try {
        const picked = await save({
          defaultPath: defaultSavePath,
          filters: [{
            name: format.toUpperCase(),
            extensions: [format]
          }]
        });
        if (isStale()) return;
        if (!picked) { exportingRef.current = false; setIsExporting(false); return; }
        chosenPath = picked;
      } catch (e: unknown) {
        if (!isStale()) {
          exportingRef.current = false;
          setIsExporting(false);
          showToast.problem('Failed to open file picker', e instanceof Error ? e : 'Dialog error');
        }
        return;
      }
    }
    if (isStale()) return;
    let jobId: string | null = null;
    try {
      const payload = exportType === 'posterior_mi'
        ? {
          export_type: exportType,
          format,
          destination_path: chosenPath,
          sanitize_formulas: sanitizeOwasp,
          model_version: targetVer,
          mi_imputations: 20
        }
        : {
          export_type: exportType,
          format,
          destination_path: chosenPath,
          sanitize_formulas: sanitizeOwasp,
          model_version: targetVer
        };
      const res = unwrap(format === 'xlsx'
        ? await submitExcelExportApiV1OutputsExportExcelPost(
          payload,
          { client }
        )
        : await submitExportApiV1OutputsExportPost(
          payload,
          { client }
        ));
      if (isStale()) return;
      jobId = res.job_id;
      useJobProgressStore.getState().updateProgress({ jobId, step: 'export', progress: 0, status: 'queued' });
      const jr = await waitForJob(client, jobId, isStale);
      if (isStale()) return;
      let resolvedPath = readResolvedPath(jr);
      if (!resolvedPath && (!jr || !jr.params)) {
        const jobRes = await getJobApiV1JobsJobIdGet(
          jobId,
          { client }
        ).then((r) => unwrap(r) as unknown as Record<string, unknown>).catch(() => undefined);
        if (isStale()) return;
        resolvedPath = readResolvedPath(jobRes);
      }
      const displayPath = resolvedPath ?? chosenPath;
      exportingRef.current = false;
      setIsExporting(false);
      useJobProgressStore.getState().updateProgress({ jobId, step: 'export', progress: 1, status: 'done' });
      setCompletedMsg(`Exported ${formatInt(effectiveRows)} rows to ${displayPath} with .lineage.json provenance.`);
      showToast.success('Dataset file written with .lineage.json provenance.');
    } catch (e: unknown) {
      if (isStale()) return;
      exportingRef.current = false;
      setIsExporting(false);
      const msg = e instanceof Error ? e.message : String(e);
      if (jobId) {
        const st = (e as { status?: string } | null)?.status;
        useJobProgressStore.getState().updateProgress({
          jobId,
          step: 'export',
          progress: 0,
          status: st === 'cancelled' ||
            st === 'interrupted'
            ? st
            : 'failed',
          message: msg
        });
        showToast.problem(
          '',
          e instanceof Error &&
            !e.message.trim()
            ? 'Export job terminated with error'
            : (e ||
              'Export job terminated with error')
        );
      } else showToast.problem('Export failed', e);
    }
  };

  const handleDownloadModelPackage = async () => {
    if (!client || downloadingRef.current) return;
    downloadingRef.current = true;
    setIsDownloadingPkg(true);
    const isProjectStale = captureGuard();
    const seq = ++pkgSeqRef.current;
    const isStale = () => isProjectStale() || pkgSeqRef.current !== seq;
    const cleanVer = targetVer.trim().replace(/^v+/i, '') || '1';
    const defaultFilename = `fuse_model_v${cleanVer}_package.json`;
    const projectDir = projectMetadata?.path?.trim().replace(/[\\/]+$/, '');
    const defaultSavePath = projectDir ? `${projectDir}/exports/${defaultFilename}` : defaultFilename;
    try {
      if (isTauri()) {
        const pickedPath = await save({
          defaultPath: defaultSavePath,
          filters: [{
            name: 'JSON',
            extensions: ['json']
          }]
        });
        if (isStale() || !pickedPath) return;
        await getModelPackageApiV1OutputsModelPackageGet(
          {
            model_version: cleanVer,
            destination_path: pickedPath
          },
          { client }
        );
        if (isStale()) return;
        showToast.success(`Downloaded ${pickedPath}.`);
        return;
      }
      const data = targetVer === activeVer &&
        pkg
        ? pkg
        : unwrap(await getModelPackageApiV1OutputsModelPackageGet(
          { model_version: cleanVer },
          { client }
        ));
      if (isStale()) return;
      downloadBlob(JSON.stringify(data, null, 2), defaultFilename, 'application/json');
      showToast.success(`Downloaded ${defaultFilename}.`);
    } catch (e: unknown) {
      if (!isStale()) {
        showToast.problem('Failed to download model package', e);
      }
    } finally {
      if (!isStale()) {
        downloadingRef.current = false;
        setIsDownloadingPkg(false);
      }
    }
  };

  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="md">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="sm">
            <Group gap="xs">
              <DownloadCloud
                size={16}
                aria-hidden="true"
              />
              <Text
                fw={600}
                size="sm"
              >Resolved clusters &amp; pairwise links export</Text>
            </Group>
            <SegmentedControl
              size="xs"
              aria-label="Export dataset type"
              data-testid="export-type-select"
              value={exportType}
              onChange={(v) => setExportType(v as ExportDatasetType)}
              data={[
                {
                  value: 'clusters',
                  label: 'Resolved Clusters'
                },
                {
                  value: 'pairs',
                  label: 'Pairwise Links'
                },
                {
                  value: 'golden_records',
                  label: 'Golden Records'
                },
                {
                  value: 'posterior_mi',
                  label: 'Posterior MI (M=20)'
                }
              ]}
            />
          </Group>
          <Group gap="xs">
            <Badge
              variant="outline"
              size="xs"
            >UK RAP #{typeof pkg?.seed === 'number'
              ? pkg.seed
              : 42} · Splink {typeof pkg?.splink_version === 'string'
                ? pkg.splink_version
                : '5.0.0'} · DuckDB {typeof pkg?.duckdb_version === 'string'
                  ? pkg.duckdb_version
                  : '1.5.6'}</Badge>
            {targetVer !== activeVer
              ? <Button
                size="compact-xs"
                variant="default"
                onClick={() => useUIStore.getState().setActiveStage(
                  'matching',
                  'predict'
                )}
              >Model v{activeVer} not applied · Apply now</Button>
              : <Badge
                variant="light"
                size="xs"
              >Model v{targetVer} Applied</Badge>}
          </Group>
        </Group>
        {completedMsg && <Alert color="teal" icon={<CheckCircle2 size={16} />} role="status">{completedMsg}</Alert>}
        <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="sm">
          {FORMATS.map((fmt) => {
            const dis = fmt.id === 'xlsx' && isExcelDisabled, sel = format === fmt.id;
            const btn = (
              <button
                key={fmt.id}
                type="button"
                disabled={dis}
                aria-pressed={sel}
                aria-disabled={dis}
                onClick={() => {
                  if (!dis)
                    setFormat(fmt.id);
                }}
                className={`w-full text-left p-3 rounded-lg border focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${dis
                  ? 'opacity-40 cursor-not-allowed border-border bg-card'
                  : sel
                    ? 'border-primary bg-primary-tint cursor-pointer'
                    : 'border-border bg-card cursor-pointer'}`}
              >
                <Group justify="space-between">
                  <Group gap="xs">
                    <fmt.icon
                      size={15}
                      aria-hidden="true"
                    />
                    <Text
                      size="xs"
                      fw={600}
                    >
                      {fmt.title}
                    </Text>
                  </Group>
                  {dis &&
                    <Info
                      size={14}
                      aria-hidden="true"
                    />}
                </Group>
                <Text size="xs" c="dimmed" mt={4}>{fmt.desc}</Text>
              </button>
            );
            return dis
              ? <Tooltip
                key={fmt.id}
                label={`Excel (.xlsx) export is disabled: Total rows (${formatInt(effectiveRows)}) exceed the 1,048,575 row limit. Use Parquet or CSV instead.`}
              >
                <div>
                  {btn}
                </div>
              </Tooltip>
              : btn;
          })}
        </SimpleGrid>
        <Paper withBorder p="sm">
          <Checkbox
            size="xs"
            aria-label="Sanitize spreadsheet formulas (OWASP)"
            checked={sanitizeOwasp}
            onChange={(e) => setSanitizeOwasp(e.currentTarget.checked)}
            label="Sanitize spreadsheet formulas on export"
          />
          <Text
            size="xs"
            c="dimmed"
            mt={4}
          >Prefixes cells beginning with <code>=, +, -, @</code> with a single quote. UK RAP <code>.lineage.json</code> provenance sidecar is always generated.</Text>
        </Paper>
        <Group justify="space-between">
          <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
            {effectiveRows === 0
              ? '0 records'
              : `est. ~${((effectiveRows * 120) / (1024 * 1024)).toFixed(1)} MB (${formatInt(effectiveRows)} ${exportType === 'pairs'
                ? 'pairs'
                : 'records'})`}
          </Text>
          <Group gap="xs">
            <Button
              size="xs"
              variant="default"
              data-testid="export-model-package-btn"
              loading={isDownloadingPkg}
              disabled={isDownloadingPkg}
              leftSection={<FileText size={14} />}
              onClick={() => {
                void handleDownloadModelPackage();
              }}
            >Download Model Package (.json)</Button>
            <Button
              size="xs"
              data-testid="export-dataset-btn"
              loading={isExporting}
              disabled={format === 'xlsx' &&
                isExcelDisabled}
              leftSection={<DownloadCloud size={14} />}
              onClick={() => {
                void handleExport();
              }}
            >
              {isExporting
                ? 'Streaming Export...'
                : `Export as ${format.toUpperCase()}`}
            </Button>
          </Group>
        </Group>
      </Stack>
    </Paper>
  );
}

function ExportProgressBanner({ totalRows }: { totalRows: number }): React.JSX.Element {
  const status = useJobProgressStore((s) => s.status);
  const pct = useJobProgressStore((s) => s.percentage);
  const msg = useJobProgressStore((s) => s.message);
  const step = useJobProgressStore((s) => s.step);
  const jobId = useJobProgressStore((s) => s.activeJobId);
  const targetJob = useJobStore((s) => {
    const id = jobId ?? s.recentJobIds[0];
    return id ? s.jobs[id] : undefined;
  });
  const isExp = targetJob?.kind === 'export' ||
    [
      step,
      msg,
      jobId
    ].some((v) => Boolean(v?.toLowerCase().includes('export')));
  const effStatus = jobId || status !== 'idle' ? status : (targetJob?.kind === 'export' ? targetJob.status : status);
  const effMsg = msg || (targetJob?.kind === 'export' ? (targetJob.error || targetJob.message) : null);
  return (
    <Stack gap="xs">
      {isExp && (effStatus === 'running' || effStatus === 'queued') && (
        <Alert
          color="blue"
          icon={<RefreshCw size={16} />}
          role="status"
          data-testid="export-status-banner"
        >
          <Group justify="space-between">
            <Text
              size="xs"
              fw={600}
              className="tabular-nums"
            >Export in progress ({pct}%) — {effMsg ||
              step ||
              'Streaming...'}</Text>
            <Progress
              value={pct}
              w={120}
              size="sm"
            />
          </Group>
        </Alert>
      )}
      {isExp && (effStatus === 'failed' || effStatus === 'cancelled' || effStatus === 'interrupted') && (
        <Alert
          color="orange"
          icon={<AlertTriangle size={16} />}
          role="alert"
          data-testid="export-error-banner"
        >
          <Text
            size="xs"
            fw={600}
          >Export failed: {effMsg ||
            'Job terminated with error.'}</Text>
        </Alert>
      )}
      {totalRows > EXCEL_ROW_LIMIT && (
        <Alert
          color="orange"
          icon={<AlertTriangle size={16} />}
          role="status"
          data-testid="excel-limit-warning"
        >Dataset contains <strong className="tabular-nums">
            {formatInt(totalRows)}
          </strong> records, exceeding the 1,048,575 row limit for Excel (.xlsx).</Alert>
      )}
    </Stack>
  );
}

interface ClusterWeightSummaryRow {
  cluster_id: string;
  size: number;
  density?: number | null | undefined;
  edge_count?: number | null | undefined;
  min_weight?: number | null | undefined;
  max_weight?: number | null | undefined;
  mean_weight?: number | null | undefined;
}

function resolveClusterEdgeCount(r: ClusterWeightSummaryRow): number {
  if (typeof r.edge_count === 'number' && Number.isFinite(r.edge_count) && r.edge_count > 0) return r.edge_count;
  if (r.size >= 2 &&
    typeof r.density === 'number' &&
    Number.isFinite(r.density) &&
    r.density > 0)
    return Math.max(
      1,
      Math.round((r.density * r.size * (r.size - 1)) / 2)
    );
  return Math.max(1, r.size - 1);
}

function resolveMultiRecordClusterCount(clusterMetrics?: ClusterMetrics | null): number | undefined {
  if (typeof clusterMetrics?.multi_record_clusters === 'number') return clusterMetrics.multi_record_clusters;
  if (typeof clusterMetrics?.total_clusters === 'number' && typeof clusterMetrics?.singletons === 'number') {
    return Math.max(0, clusterMetrics.total_clusters - clusterMetrics.singletons);
  }
  return undefined;
}

function ClusterWeightSummaryPanel({
  rows, clusterMetrics,
}: {
  rows: ClusterWeightSummaryRow[];
  clusterMetrics?: ClusterMetrics | null | undefined;
}): React.JSX.Element {
  const weighted = useMemo(
    () => rows.filter((r) => typeof r.min_weight === 'number' ||
      typeof r.max_weight === 'number' ||
      typeof r.mean_weight === 'number'),
    [rows],
  );
  const { minW, meanW, maxW } = useMemo(() => {
    const multiCount = resolveMultiRecordClusterCount(clusterMetrics);
    const isTruncated = multiCount !== undefined
      ? multiCount > MAX_CLUSTER_SUMMARY_LIMIT || (rows.length >= CLUSTER_PAGE_SIZE && multiCount > rows.length)
      : rows.length >= CLUSTER_PAGE_SIZE &&
      (clusterMetrics?.total_clusters === undefined ||
        clusterMetrics.total_clusters > rows.length);
    if (isTruncated) {
      return { minW: null, meanW: null, maxW: null };
    }
    const mins = weighted.map((r) => r.min_weight).filter((v): v is number => typeof v === 'number' &&
      Number.isFinite(v));
    const maxs = weighted.map((r) => r.max_weight).filter((v): v is number => typeof v === 'number' &&
      Number.isFinite(v));
    let wSum = 0, eSum = 0;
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
        {([
          ['Min Match Weight', formatWeight(minW)],
          ['Mean Match Weight', formatWeight(meanW)],
          ['Max Match Weight', formatWeight(maxW)],
        ] as const).map(([label, val]) => (
          <Paper key={label} withBorder p="sm">
            <Text size="xs" c="dimmed" fw={600} tt="uppercase">{label}</Text>
            <Text size="xl" fw={700} ff="monospace" className="tabular-nums">{val}</Text>
          </Paper>
        ))}
      </SimpleGrid>
      {weighted.length > 0 && (
        <Paper withBorder p="sm" data-testid="cluster-weight-summary-table">
          <Text size="xs" fw={600} mb="xs">Cluster match weight summaries</Text>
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
                  <Table.Td ta="right" ff="monospace" className="tabular-nums">{formatInt(r.size)}</Table.Td>
                  <Table.Td ta="right" ff="monospace" className="tabular-nums">{formatWeight(r.min_weight)}</Table.Td>
                  <Table.Td ta="right" ff="monospace" className="tabular-nums">{formatWeight(r.mean_weight)}</Table.Td>
                  <Table.Td ta="right" ff="monospace" className="tabular-nums">{formatWeight(r.max_weight)}</Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </Paper>
      )}
    </Stack>
  );
}

export function OutputsView(): React.JSX.Element {
  const rawSubStep = useUIStore((s) => s.activeSubStep.outputs);
  const setActiveSubStep = useUIStore((s) => s.setActiveSubStep);
  const projectMetadata = useUIStore((s) => s.projectMetadata);
  const selectedProject = useUIStore((s) => s.selectedProject);
  const { client } = useEngine();
  const rawTab = rawSubStep || 'export';
  const currentTab = rawTab === 'clusters' ||
    rawTab === 'graph'
    ? 'clusters'
    : rawTab === 'incremental'
      ? 'incremental'
      : 'export';
  const verStr = projectMetadata?.activeModelVersion != null ? String(projectMetadata.activeModelVersion) : undefined;
  const { data: predictStatus } = useQuery({
    queryKey: [
      ...queryKeys.predict.status(),
      selectedProject
    ] as const,
    queryFn: async ({ signal }) => unwrap(await getPredictStatusApiV1PredictStatusGet({
      client: client ??
        undefined,
      signal
    })),
    enabled: Boolean(client)
  });
  const rawClustersVer = predictStatus?.clusters_model_version;
  const clustersVerStr = rawClustersVer || verStr;
  const mParams = clustersVerStr ? { model_version: clustersVerStr } : undefined;

  const { data: metricsData } = useQuery({
    queryKey: [
      ...queryKeys.dashboard.clusterMetrics(clustersVerStr),
      selectedProject
    ] as const,
    queryFn: async ({ signal }) => unwrap(await getClusterMetricsApiV1DashboardClusterMetricsGet(
      mParams,
      {
        client: client ??
          undefined,
        signal
      }
    )),
    enabled: Boolean(client),
    retry: false
  });
  const { data: kpisData } = useQuery({
    queryKey: [
      ...queryKeys.dashboard.kpis(clustersVerStr),
      selectedProject
    ] as const,
    queryFn: async ({ signal }) => unwrap(await getDashboardKpisApiV1DashboardKpisGet(
      mParams,
      {
        client: client ??
          undefined,
        signal
      }
    )),
    enabled: Boolean(client),
    retry: false
  });
  const clusterMetrics = useMemo<ClusterMetrics |
    null>(
      () => (!metricsData &&
        !kpisData
        ? null
        : {
          ...kpisData,
          ...metricsData,
          ...(typeof kpisData?.total_records === 'number'
            ? { total_records: kpisData.total_records }
            : {})
        }),
      [
        metricsData,
        kpisData
      ]
    );
  const multiClusterCount = clusterMetrics?.multi_record_clusters ?? 0;
  const summaryLimit = multiClusterCount > CLUSTER_PAGE_SIZE
    ? Math.min(
      MAX_CLUSTER_SUMMARY_LIMIT,
      multiClusterCount
    )
    : CLUSTER_PAGE_SIZE;
  const initialClusterParams = useMemo(
    () => ({ ...(clustersVerStr ? { model_version: clustersVerStr } : {}), limit: summaryLimit, offset: 0 }),
    [clustersVerStr, summaryLimit],
  );
  const { data: clusterSummaryData } = useQuery({
    queryKey: [...queryKeys.outputs.clusters(clustersVerStr, selectedProject), 0, summaryLimit, 0],
    queryFn: async ({ signal }) => (client
      ? (unwrap(await listClustersApiV1OutputsClustersGet(
        initialClusterParams,
        {
          client,
          signal
        }
      )) as ClusterWeightSummaryRow[])
      : []),
    enabled: Boolean(client) && currentTab === 'clusters',
    retry: false,
  });
  const clusterSummaryRows = useMemo(
    () => (Array.isArray(clusterSummaryData)
      ? clusterSummaryData
      : []),
    [clusterSummaryData]
  );

  const [exportType, setExportType] = useState<ExportDatasetType>('clusters');
  const { needsFallbackPairs } = getPairsExportMeta(
    exportType,
    projectMetadata?.activeModelVersion ??
    1,
    rawClustersVer ??
    undefined,
    predictStatus?.scored_pairs_count,
    predictStatus?.full_ready
  );
  const fallbackPairsTotal = useFallbackPairsTotal(needsFallbackPairs, rawClustersVer ?? undefined, selectedProject);
  const totalRows = clusterMetrics?.total_records ??
    (projectMetadata as { totalRows?: number } |
      null)?.totalRows ??
    clusterMetrics?.total_clusters ??
    0;
  const exportRowCount = exportType === 'pairs'
    ? (needsFallbackPairs
      ? (fallbackPairsTotal ??
        0)
      : (predictStatus?.scored_pairs_count ??
        0))
    : (exportType === 'posterior_mi'
      ? totalRows * 20
      : totalRows);

  return (
    <Stack gap="md">
      <div>
        <Group gap="xs">
          <DownloadCloud
            size={20}
            className="text-primary"
            aria-hidden="true"
          />
          <Title
            order={1}
            fz={24}
            lh="32px"
            fw={600}
          >Clusters, Incremental Linkage &amp; Output Export</Title>
        </Group>
        <Text
          size="xs"
          c="dimmed"
        >Inspect resolved entity clusters, perform incremental matching, or export datasets with provenance metadata</Text>
      </div>
      <Tabs keepMounted={false} value={currentTab} onChange={(v) => { if (v) setActiveSubStep('outputs', v); }}>
        <Tabs.List>
          <Tabs.Tab
            value="clusters"
            leftSection={<Network size={14} />}
          >Clusters &amp; Graph</Tabs.Tab>
          <Tabs.Tab
            value="export"
            leftSection={<DownloadCloud size={14} />}
          >Export Datasets</Tabs.Tab>
          <Tabs.Tab
            value="incremental"
            leftSection={<GitMerge size={14} />}
          >Incremental Matching</Tabs.Tab>
        </Tabs.List>
        <Tabs.Panel
          value="clusters"
          pt="md"
        >
          <Stack gap="md">
            <ClusterWeightSummaryPanel
              rows={clusterSummaryRows}
              clusterMetrics={clusterMetrics}
            />
            <ClusterExplorer
              {...(clustersVerStr
                ? { modelVersion: clustersVerStr }
                : {})}
              clusterMetrics={clusterMetrics}
            />
          </Stack>
        </Tabs.Panel>
        <Tabs.Panel
          value="export"
          pt="md"
        >
          <Stack gap="md">
            <ExportProgressBanner totalRows={exportRowCount} />
            <ExportPanel
              totalRows={totalRows}
              scoredPairsCount={predictStatus?.scored_pairs_count}
              fullReady={predictStatus?.full_ready}
              exportType={exportType}
              onExportTypeChange={setExportType}
              activeModelVersion={projectMetadata?.activeModelVersion ??
                1}
              {...(predictStatus?.clusters_model_version != null
                ? { clustersModelVersion: predictStatus.clusters_model_version }
                : {})}
            />
            <SurvivorshipEditor />
          </Stack>
        </Tabs.Panel>
        <Tabs.Panel value="incremental" pt="md"><IncrementalMatchingView /></Tabs.Panel>
      </Tabs>
    </Stack>
  );
}
