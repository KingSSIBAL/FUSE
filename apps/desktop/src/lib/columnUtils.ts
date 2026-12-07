import { useQuery } from '@tanstack/react-query';
import { unwrap, type ApiClient } from '@/api/client';
import {
  getProjectConfigApiV1ProjectsConfigGet,
  getTableSchemaApiV1TablesTableNameSchemaGet,
  listTablesApiV1TablesGet,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';

export type StaleOriginStage = 'ingest' | 'normalize' | 'blocking' | 'comparisons' | 'train' | 'predict' | 'review';
type StaleHandler = (stage: StaleOriginStage, reason: string) => void;
let staleHandler: StaleHandler | null = null;

export function registerStaleHandler(fn: StaleHandler): void {
  staleHandler = fn;
}

export function markDownstreamStale(stage: StaleOriginStage, reason: string): void {
  staleHandler?.(stage, reason);
}

type ProjectIdGetter = () => string | null | undefined;
let projectIdGetter: ProjectIdGetter | null = null;

export function registerProjectIdGetter(fn: ProjectIdGetter): void {
  projectIdGetter = fn;
}

export function getRegisteredProjectId(): string | null | undefined {
  return projectIdGetter?.();
}

export function getProjectColumnsQueryKey(
  projectId?: string | null,
  includeInternal = false,
) {
  return [...queryKeys.projects.config(projectId ?? undefined), 'columns', includeInternal] as const;
}

export const EXCLUDED_AUTO_MAPPING_COLUMNS: ReadonlySet<string> = new Set([
  'cluster', 'ground_truth', 'rec_id', '__raw_rec_id', '__fuse_truth_cluster', 'unique_id',
  'source_dataset', 'source_id', '__source_id', '__fuse_uid', '__row', 'cluster_id', 'pair_id',
  'clerical_match_score', 'match_weight', 'match_probability',
]);

const INTERNAL_VIEW_RE = /^(profile_|tf_|clusters($|_)|edges_|graph_|scored($|_)|pool_|_|__splink)/i;

export function isGroundTruthOrInternalColumn(col: string | null | undefined): boolean {
  if (!col || typeof col !== 'string') return false;
  const norm = col.trim().toLowerCase();
  return EXCLUDED_AUTO_MAPPING_COLUMNS.has(norm) || norm.startsWith('__fuse_') || norm.startsWith('__raw_');
}

const EMPTY_COLS: string[] = [];

export function useProjectColumns(
  client: ApiClient | null,
  includeInternal = false,
  projectId?: string | null,
): string[] {
  const activeProjectId = projectId !== undefined ? projectId : projectIdGetter?.();
  const { data } = useQuery({
    queryKey: getProjectColumnsQueryKey(activeProjectId, includeInternal),
    enabled: Boolean(client && activeProjectId),
    queryFn: async () => {
      if (!client) return EMPTY_COLS;
      const cols = new Set<string>();
      const add = (c: string |
        undefined) => {
        if (c &&
          (includeInternal ||
            !isGroundTruthOrInternalColumn(c)))
          cols.add(c);
      };
      let anyOk = false, lastErr: unknown = null;
      const runOpt = <T>(p: Promise<T>): Promise<T | null> =>
        p.then((r) => { anyOk = true; return r; }, (e: unknown) => { lastErr = e; return null; });
      const [cfg, tblRes] = await Promise.all([
        runOpt(getProjectConfigApiV1ProjectsConfigGet({ client }).then(unwrap)),
        runOpt(listTablesApiV1TablesGet(
          undefined,
          { client }
        ).then(unwrap) as Promise<Array<{
          name?: string;
          table_name?: string
        }> |
        {
          tables?: Array<{
            name?: string;
            table_name?: string
          }>
        }>),
      ]);
      const discoveryFailed = !anyOk;
      const srcNames = new Set<string>();
      for (const s of cfg?.sources ?? []) {
        if (s.name) srcNames.add(s.name);
        for (const c of s.columns ?? []) add(c);
        for (const [raw, canon] of Object.entries(s.mapping ?? {})) { add(raw); add(canon); }
      }
      const tblList = Array.isArray(tblRes) ? tblRes : (tblRes?.tables ?? []);
      for (const t of tblList) {
        const n = t.name ??
          t.table_name;
        if (n &&
          !INTERNAL_VIEW_RE.test(n))
          srcNames.add(n);
      }
      for (const n of Array.from(srcNames)) {
        if (n.startsWith('src_') &&
          srcNames.has(n.slice(4)))
          srcNames.delete(n.slice(4));
      }
      if (srcNames.size === 0 && discoveryFailed) srcNames.add('default');
      await Promise.all(Array.from(srcNames).map(async (src) => {
        const sch = await runOpt(getTableSchemaApiV1TablesTableNameSchemaGet(src, { client }).then(unwrap));
        for (const c of sch?.columns ?? []) add(c.name);
      }));
      if (!anyOk) throw lastErr instanceof Error ? lastErr : new Error('Failed to load project columns');
      return Array.from(cols).sort((a, b) => a.localeCompare(b));
    },
  });
  return data ?? EMPTY_COLS;
}
