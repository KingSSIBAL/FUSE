import React, { useEffect, useRef, useState } from 'react';
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Group,
  Paper,
  SegmentedControl,
  SimpleGrid,
  Stack,
  Text,
  Tooltip,
} from '@mantine/core';
import { CheckCircle2, DownloadCloud, FileText, Info } from 'lucide-react';
import { isTauri } from '@tauri-apps/api/core';
import { save } from '@tauri-apps/plugin-dialog';
import { useQuery } from '@tanstack/react-query';
import { unwrap, waitForJob } from '@/api/client';
import {
  getJobApiV1JobsJobIdGet,
  getModelPackageApiV1OutputsModelPackageGet,
  submitExcelExportApiV1OutputsExportExcelPost,
  submitExportApiV1OutputsExportPost,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { downloadBlob } from '@/lib/download';
import { formatInt } from '@/lib/format';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useUIStore } from '@/state/useUIStore';
import {
  EXCEL_ROW_LIMIT,
  FORMATS,
  getPairsExportMeta,
  readResolvedPath,
  useFallbackPairsTotal,
  type ExportDatasetType,
} from './exportHelpers';

export interface ExportPanelProps {
  totalRows?: number | undefined;
  scoredPairsCount?: number | undefined;
  fullReady?: boolean | undefined;
  exportType?: ExportDatasetType | undefined;
  onExportTypeChange?: ((next: ExportDatasetType) => void) | undefined;
  activeModelVersion?: string | number | undefined;
  clustersModelVersion?: string | number | undefined;
}

export function ExportPanel({
  totalRows = 0,
  scoredPairsCount,
  fullReady,
  exportType: controlledExportType,
  onExportTypeChange,
  activeModelVersion = 1,
  clustersModelVersion,
}: ExportPanelProps): React.JSX.Element {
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

  useEffect(
    () => () => {
      exportingRef.current = false;
      exportSeqRef.current += 1;
      downloadingRef.current = false;
      pkgSeqRef.current += 1;
    },
    [],
  );

  const { activeVer, targetVer, needsFallbackPairs } = getPairsExportMeta(
    exportType,
    activeModelVersion,
    clustersModelVersion,
    scoredPairsCount,
    fullReady,
  );
  const fallbackPairsTotal = useFallbackPairsTotal(needsFallbackPairs, clustersModelVersion, selectedProject);
  const effectiveRows =
    exportType === 'pairs'
      ? needsFallbackPairs
        ? (fallbackPairsTotal ?? 0)
        : (scoredPairsCount ?? 0)
      : exportType === 'posterior_mi'
        ? totalRows * 20
        : totalRows;
  const isExcelDisabled = effectiveRows > EXCEL_ROW_LIMIT;

  const { data: pkg } = useQuery({
    queryKey: [...queryKeys.outputs.modelPackage(String(activeModelVersion)), selectedProject] as const,
    queryFn: async ({ signal }) =>
      unwrap(
        await getModelPackageApiV1OutputsModelPackageGet(
          { model_version: String(activeModelVersion) },
          { client: client ?? undefined, signal },
        ),
      ),
    enabled: Boolean(client),
  });

  useEffect(() => {
    if (format === 'xlsx' && isExcelDisabled) setFormat('parquet');
  }, [format, isExcelDisabled]);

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
          filters: [{ name: format.toUpperCase(), extensions: [format] }],
        });
        if (isStale()) return;
        if (!picked) {
          exportingRef.current = false;
          setIsExporting(false);
          return;
        }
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
      const payload =
        exportType === 'posterior_mi'
          ? {
              export_type: exportType,
              format,
              destination_path: chosenPath,
              sanitize_formulas: sanitizeOwasp,
              model_version: targetVer,
              mi_imputations: 20,
            }
          : {
              export_type: exportType,
              format,
              destination_path: chosenPath,
              sanitize_formulas: sanitizeOwasp,
              model_version: targetVer,
            };
      const res = unwrap(
        format === 'xlsx'
          ? await submitExcelExportApiV1OutputsExportExcelPost(payload, { client })
          : await submitExportApiV1OutputsExportPost(payload, { client }),
      );
      if (isStale()) return;
      jobId = res.job_id;
      useJobProgressStore.getState().updateProgress({ jobId, step: 'export', progress: 0, status: 'queued' });
      const jr = await waitForJob(client, jobId, isStale);
      if (isStale()) return;
      let resolvedPath = readResolvedPath(jr);
      if (!resolvedPath && (!jr || !jr.params)) {
        const jobRes = await getJobApiV1JobsJobIdGet(jobId, { client })
          .then(unwrap)
          .catch(() => undefined);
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
          status: st === 'cancelled' || st === 'interrupted' ? st : 'failed',
          message: msg,
        });
        showToast.problem(
          '',
          e instanceof Error && !e.message.trim() ? 'Export job terminated with error' : e || 'Export job terminated with error',
        );
      } else {
        showToast.problem('Export failed', e);
      }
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
          filters: [{ name: 'JSON', extensions: ['json'] }],
        });
        if (isStale() || !pickedPath) return;
        await getModelPackageApiV1OutputsModelPackageGet(
          { model_version: cleanVer, destination_path: pickedPath },
          { client },
        );
        if (isStale()) return;
        showToast.success(`Downloaded ${pickedPath}.`);
        return;
      }
      const data =
        targetVer === activeVer && pkg
          ? pkg
          : unwrap(await getModelPackageApiV1OutputsModelPackageGet({ model_version: cleanVer }, { client }));
      if (isStale()) return;
      downloadBlob(JSON.stringify(data, null, 2), defaultFilename, 'application/json');
      showToast.success(`Downloaded ${defaultFilename}.`);
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Failed to download model package', e);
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
              <DownloadCloud size={16} aria-hidden="true" />
              <Text fw={600} size="sm">
                Resolved clusters &amp; pairwise links export
              </Text>
            </Group>
            <SegmentedControl
              size="xs"
              aria-label="Export dataset type"
              data-testid="export-type-select"
              value={exportType}
              onChange={(v) => setExportType(v as ExportDatasetType)}
              data={[
                { value: 'clusters', label: 'Resolved Clusters' },
                { value: 'pairs', label: 'Pairwise Links' },
                { value: 'golden_records', label: 'Golden Records' },
                { value: 'posterior_mi', label: 'Posterior MI (M=20)' },
              ]}
            />
          </Group>
          <Group gap="xs">
            <Badge variant="outline" size="xs">
              UK RAP #{typeof pkg?.seed === 'number' ? pkg.seed : 42} · Splink{' '}
              {typeof pkg?.splink_version === 'string' ? pkg.splink_version : '5.0.0'} · DuckDB{' '}
              {typeof pkg?.duckdb_version === 'string' ? pkg.duckdb_version : '1.5.6'}
            </Badge>
            {targetVer !== activeVer ? (
              <Button
                size="compact-xs"
                variant="default"
                onClick={() => useUIStore.getState().setActiveStage('matching', 'predict')}
              >
                Model v{activeVer} not applied · Apply now
              </Button>
            ) : (
              <Badge variant="light" size="xs">
                Model v{targetVer} Applied
              </Badge>
            )}
          </Group>
        </Group>
        {completedMsg && (
          <Alert color="teal" icon={<CheckCircle2 size={16} />} role="status">
            {completedMsg}
          </Alert>
        )}
        <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="sm">
          {FORMATS.map((fmt) => {
            const dis = fmt.id === 'xlsx' && isExcelDisabled;
            const sel = format === fmt.id;
            const btn = (
              <button
                key={fmt.id}
                type="button"
                disabled={dis}
                aria-pressed={sel}
                aria-disabled={dis}
                onClick={() => {
                  if (!dis) setFormat(fmt.id);
                }}
                className={
                  'w-full text-left p-3 rounded-lg border focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ' +
                  (dis
                    ? 'opacity-40 cursor-not-allowed border-border bg-card'
                    : sel
                      ? 'border-primary bg-primary-tint cursor-pointer'
                      : 'border-border bg-card cursor-pointer')
                }
              >
                <Group justify="space-between">
                  <Group gap="xs">
                    <fmt.icon size={15} aria-hidden="true" />
                    <Text size="xs" fw={600}>
                      {fmt.title}
                    </Text>
                  </Group>
                  {dis && <Info size={14} aria-hidden="true" />}
                </Group>
                <Text size="xs" c="dimmed" mt={4}>
                  {fmt.desc}
                </Text>
              </button>
            );
            return dis ? (
              <Tooltip
                key={fmt.id}
                label={`Excel (.xlsx) export is disabled: Total rows (${formatInt(effectiveRows)}) exceed the 1,048,575 row limit. Use Parquet or CSV instead.`}
              >
                <div>{btn}</div>
              </Tooltip>
            ) : (
              btn
            );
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
          <Text size="xs" c="dimmed" mt={4}>
            Prefixes cells beginning with <code>=, +, -, @</code> with a single quote. UK RAP{' '}
            <code>.lineage.json</code> provenance sidecar is always generated.
          </Text>
        </Paper>
        <Group justify="space-between">
          <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
            {effectiveRows === 0
              ? '0 records'
              : `est. ~${((effectiveRows * 120) / (1024 * 1024)).toFixed(1)} MB (${formatInt(effectiveRows)} ${
                  exportType === 'pairs' ? 'pairs' : 'records'
                })`}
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
            >
              Download Model Package (.json)
            </Button>
            <Button
              size="xs"
              data-testid="export-dataset-btn"
              loading={isExporting}
              disabled={format === 'xlsx' && isExcelDisabled}
              leftSection={<DownloadCloud size={14} />}
              onClick={() => {
                void handleExport();
              }}
            >
              {isExporting ? 'Streaming Export...' : `Export as ${format.toUpperCase()}`}
            </Button>
          </Group>
        </Group>
      </Stack>
    </Paper>
  );
}
