import { useQuery } from '@tanstack/react-query';
import { Database, FileSpreadsheet, FileText } from 'lucide-react';
import { unwrap } from '@/api/client';
import { previewScoredPairsApiV1PredictPairsGet } from '@/api/generated/endpoints';
import type { JobResponse } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { normalizeModelVer } from '@/lib/format';

export const EXCEL_ROW_LIMIT = 1_048_575;
// shortcut: caps client weight aggregation at /outputs/clusters max limit=5000, upgrade to server-side SQL weight summary if >5k multi-record clusters need KPIs
export const MAX_CLUSTER_SUMMARY_LIMIT = 5000;

export type ExportDatasetType = 'clusters' | 'pairs' | 'golden_records' | 'posterior_mi';

export const FORMATS = [
  { id: 'parquet' as const, title: 'Apache Parquet', icon: Database, desc: 'ZSTD compressed (122,880 row groups).' },
  { id: 'csv' as const, title: 'Standard CSV', icon: FileText, desc: 'UTF-8 encoded CSV for universal compatibility.' },
  {
    id: 'xlsx' as const,
    title: 'Microsoft Excel (.xlsx)',
    icon: FileSpreadsheet,
    desc: 'Spreadsheet workbook. Max 1,048,575 rows.',
  },
] as const;

export function getPairsExportMeta(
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
  const needsFallbackPairs =
    exportType === 'pairs' && !pairsReady && clustersVer !== activeVer && clustersModelVersion != null;
  return { activeVer, targetVer, needsFallbackPairs };
}

export function useFallbackPairsTotal(
  enabled: boolean,
  modelVersion: string | number | undefined,
  selectedProject: string | null,
): number | undefined {
  const { client } = useEngine();
  const ver = modelVersion != null ? String(modelVersion).trim() : '';
  const { data } = useQuery({
    queryKey: [...queryKeys.predict.all, 'pairs-count', ver, selectedProject] as const,
    queryFn: async ({ signal }) =>
      unwrap(
        await previewScoredPairsApiV1PredictPairsGet(
          { model_version: ver, limit: 1 },
          { client: client ?? undefined, signal },
        ),
      ),
    enabled: Boolean(client) && enabled && ver.length > 0,
    retry: false,
  });
  return typeof data?.total === 'number' ? data.total : undefined;
}

export function readResolvedPath(jobData: JobResponse | Record<string, unknown> | undefined): string | undefined {
  if (!jobData) return undefined;
  const rawParams =
    'params' in jobData && jobData.params && typeof jobData.params === 'object'
      ? jobData.params
      : 'params_json' in jobData && jobData.params_json && typeof jobData.params_json === 'object'
        ? jobData.params_json
        : undefined;
  const rp = (rawParams as Record<string, unknown> | undefined)?.resolved_path;
  return typeof rp === 'string' && rp.trim() ? rp.trim() : undefined;
}
