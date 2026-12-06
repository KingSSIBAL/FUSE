import type { QueryClient } from '@tanstack/react-query';
import type {
  ProjectConfigDetailResponse,
  ProjectDetailSummary,
  ProjectStatusDetailResponse,
} from '@/api/generated/model';
import { asStr } from '@/lib/format';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useReviewStore } from '@/state/useReviewStore';
import {
  clampSeed,
  useUIStore,
  type LinkMode,
  type PipelineStage,
  type ProjectMetadata,
} from '@/state/useUIStore';

export interface ProjectCardItem extends ProjectMetadata {
  lastOpened?: string | undefined;
  totalRows?: number | undefined;
}

export interface SplinkPreset {
  id: string;
  title: string;
  desc: string;
  linkMode: LinkMode;
  rows: number;
  clusters: number;
}

export const SPLINK_PRESETS: readonly SplinkPreset[] = [
  {
    id: 'fake_1000',
    title: 'fake_1000 — Synthetic Person Dedupe',
    desc: '1,000 rows · 251 clusters · first_name, surname, dob, city, email.',
    linkMode: 'dedupe_only',
    rows: 1000,
    clusters: 251,
  },
  {
    id: 'febrl3',
    title: 'febrl3 — FEBRL Demographic Dedupe',
    desc: '5,000 rows · 2,000 clusters · given_name, surname, date_of_birth, postcode, suburb.',
    linkMode: 'dedupe_only',
    rows: 5000,
    clusters: 2000,
  },
  {
    id: 'febrl3_link_and_dedupe',
    title: 'febrl3 (3a + 3b) — Two-Source Link & Dedupe',
    desc: '5,000 rows · 2,000 clusters · Simultaneous dedupe & cross-source linkage.',
    linkMode: 'link_and_dedupe',
    rows: 5000,
    clusters: 2000,
  },
  {
    id: 'febrl4',
    title: 'febrl4 (4a + 4b) — Two-Source Record Linkage',
    desc: '10,000 rows · 5,000 clusters · Two-table linkage across febrl4a & febrl4b.',
    linkMode: 'link_only',
    rows: 10000,
    clusters: 5000,
  },
  {
    id: 'historical_50k',
    title: 'historical_50k — 19th-Century UK Census Dedupe',
    desc: '50,578 rows · 5,156 clusters · Census name, birth_place, dob, postcode_fake, occupation.',
    linkMode: 'dedupe_only',
    rows: 50578,
    clusters: 5156,
  },
  {
    id: 'transactions_origin_destination',
    title: 'transactions_origin_destination — Financial Linkage',
    desc: '90,652 rows · 45,326 clusters · Two-table transaction memo, date, and amount linkage.',
    linkMode: 'link_only',
    rows: 90652,
    clusters: 45326,
  },
];

export const normalizePath = (p?: string | null): string => (p ?? '').replace(/\\/g, '/').toLowerCase();

export const MODE_LABELS: Record<LinkMode, string> = {
  dedupe_only: 'Dedupe Only',
  link_only: 'Link Only',
  link_and_dedupe: 'Link & Dedupe',
};

export const LINK_MODES: ReadonlyArray<{ id: LinkMode; title: string; desc: string }> = [
  { id: 'dedupe_only', title: 'Dedupe Only', desc: 'Find duplicates within a single source table (1 file).' },
  { id: 'link_only', title: 'Link Only', desc: 'Link records across distinct tables without internal dedupe.' },
  { id: 'link_and_dedupe', title: 'Link & Dedupe', desc: 'Find duplicates within and between multiple tables.' },
];

export const STAGE_MAP: Record<string, PipelineStage> = {
  ingest: 'ingest',
  normalize: 'ingest',
  blocking: 'matching',
  comparisons: 'matching',
  training: 'matching',
  matching: 'matching',
  review: 'review',
  dashboard: 'review',
  export: 'outputs',
  outputs: 'outputs',
};

export function readOptionalProp(obj: object | null | undefined, key: string): unknown {
  if (!obj) return undefined;
  const entry = Object.entries(obj).find(([k]) => k === key);
  return entry?.[1];
}

export const asNum = (v: unknown, fb = 0): number => (typeof v === 'number' ? v : fb);

export const parseMode = (v: unknown): LinkMode => {
  const m = asStr(v, 'dedupe_only');
  return m === 'link' || m === 'link_only'
    ? 'link_only'
    : m === 'link_and_dedupe'
      ? 'link_and_dedupe'
      : 'dedupe_only';
};

export const sanitizeFolderSlug = (name: string): string =>
  name.toLowerCase().replace(/[^a-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '') || 'project';

export const getStoredReviewer = (): string => {
  try {
    return localStorage.getItem('fuse_reviewer_name') ?? '';
  } catch {
    return '';
  }
};

export const syncReviewer = (raw?: unknown): void => {
  const r = typeof raw === 'string' ? raw.trim() : '';
  if (!r) return;
  useReviewStore.setState({ reviewerId: r });
  try {
    localStorage.setItem('fuse_reviewer_name', r);
  } catch {
    /* ignore */
  }
};

export function activateWorkspace(queryClient: QueryClient, meta: ProjectMetadata, subStep: string = 'sources'): void {
  useReviewStore.getState().resetReviewStore();
  syncReviewer(getStoredReviewer());
  useJobStore.getState().clearJobs();
  useJobProgressStore.getState().resetProgress();
  void queryClient.resetQueries();
  const s = useUIStore.getState();
  s.setSelectedProject(meta.id, meta);
  s.closeModal();
  s.setActiveStage('ingest', subStep);
}

export function parseModelVersionNumber(rawVer: unknown): number | null {
  if (typeof rawVer === 'number') return rawVer;
  if (typeof rawVer === 'string') return parseInt(rawVer.replace(/\D/g, ''), 10) || null;
  return null;
}

export function mapRecentProjectCard(p: ProjectDetailSummary): ProjectCardItem {
  const rawRows = p.row_count ?? readOptionalProp(p, 'total_rows') ?? readOptionalProp(p, 'totalRows');
  const hasModel = Boolean(p.has_model ?? readOptionalProp(p, 'hasModel'));
  const numVer = parseModelVersionNumber(p.active_model_version ?? readOptionalProp(p, 'activeModelVersion'));
  return {
    id: asStr(p.id || p.name, 'proj'),
    name: asStr(p.name, 'Untitled Project'),
    path: asStr(p.path, ''),
    linkMode: parseMode(p.link_mode ?? readOptionalProp(p, 'linkMode')),
    activeModelVersion: hasModel ? (numVer ?? 1) : null,
    isModelApplied: Boolean(p.is_model_applied ?? readOptionalProp(p, 'isModelApplied')),
    hasSources: Boolean(p.has_sources ?? readOptionalProp(p, 'hasSources')),
    isProfiled: Boolean(p.is_profiled ?? readOptionalProp(p, 'isProfiled')),
    isNormalized: Boolean(p.is_normalized ?? readOptionalProp(p, 'isNormalized')),
    hasModel,
    hasPredictions: Boolean(p.has_predictions ?? readOptionalProp(p, 'hasPredictions')),
    hasClusters: Boolean(p.has_clusters ?? readOptionalProp(p, 'hasClusters')),
    labelCount: asNum(p.label_count ?? readOptionalProp(p, 'labelCount')),
    ...(typeof rawRows === 'number' ? { totalRows: rawRows } : {}),
    lastOpened: asStr(readOptionalProp(p, 'lastOpened') ?? p.updated_at ?? p.created_at, 'Recent'),
  };
}

export function buildOpenedProjectMetadata(params: {
  selectedPath: string;
  res: ProjectDetailSummary | null | undefined;
  cfg: ProjectConfigDetailResponse | null;
  st: ProjectStatusDetailResponse | null;
  stages: Record<string, { stale?: boolean; reason?: string | null }> | undefined;
  pred: {
    scored_pairs_count?: number;
    full_ready?: boolean;
    pool_ready?: boolean;
    clusters_count?: number;
    model_version?: string | null;
  } | null;
}): ProjectMetadata {
  const { selectedPath, res, cfg, st, stages, pred } = params;
  const path = asStr(res?.path, selectedPath);
  const linkMode = parseMode(cfg?.link_mode ?? readOptionalProp(cfg, 'linkMode') ?? res?.link_mode ?? readOptionalProp(res, 'linkMode'));
  const cfgSources = Array.isArray(cfg?.sources) ? cfg.sources : [];
  const srcLen = cfgSources.length;
  const hasSources =
    Boolean(res?.has_sources ?? readOptionalProp(res, 'hasSources')) || asNum(st?.sources_count, srcLen) > 0 || srcLen > 0;
  const hasPredictions =
    Boolean(res?.has_predictions ?? readOptionalProp(res, 'hasPredictions')) ||
    asNum(pred?.scored_pairs_count) > 0 ||
    Boolean(pred?.full_ready || pred?.pool_ready);
  const hasClusters = Boolean(res?.has_clusters ?? readOptionalProp(res, 'hasClusters')) || asNum(pred?.clusters_count) > 0;
  const hasModel = Boolean((res?.has_model ?? readOptionalProp(res, 'hasModel')) || pred?.model_version) || hasPredictions;
  const numVer = parseModelVersionNumber(pred?.model_version ?? res?.active_model_version ?? readOptionalProp(res, 'activeModelVersion'));
  const isProfiled =
    Boolean(res?.is_profiled ?? readOptionalProp(res, 'isProfiled')) ||
    hasPredictions ||
    hasClusters ||
    (hasSources && Boolean(stages?.ingest && !stages.ingest.stale));
  const normalizeStale = Boolean(stages?.normalize?.stale);
  const isNormalized =
    !normalizeStale &&
    (Boolean(res?.is_normalized ?? readOptionalProp(res, 'isNormalized')) ||
      (Array.isArray(cfg?.macros) && cfg.macros.length > 0) ||
      hasModel ||
      (Array.isArray(cfg?.blocking) && cfg.blocking.length > 0) ||
      (Array.isArray(cfg?.comparisons) && cfg.comparisons.length > 0) ||
      hasPredictions ||
      hasClusters);
  const rawRows = res?.row_count ?? readOptionalProp(res, 'total_rows') ?? st?.total_rows ?? readOptionalProp(st, 'total_records');
  const summedRows = cfgSources.reduce((acc, s) => {
    const rc = s.row_count ?? readOptionalProp(s, 'rowCount');
    return acc + (typeof rc === 'number' ? rc : 0);
  }, 0);
  const hasSourceRowCount = cfgSources.some(
    (s) => typeof s.row_count === 'number' || typeof readOptionalProp(s, 'rowCount') === 'number',
  );
  const totalRows = typeof rawRows === 'number' ? rawRows : hasSourceRowCount ? summedRows : undefined;
  const seed = typeof cfg?.seed === 'number' && Number.isFinite(cfg.seed) ? clampSeed(cfg.seed) : 42;
  return {
    id: path,
    name: asStr(cfg?.name, asStr(res?.name, path.split(/[\\/]/).filter(Boolean).pop() ?? 'Project')),
    path,
    linkMode,
    seed,
    activeModelVersion: hasModel ? (numVer ?? 1) : null,
    isModelApplied:
      Boolean(res?.is_model_applied ?? readOptionalProp(res, 'isModelApplied')) || (hasModel && (hasPredictions || hasClusters)),
    hasSources,
    isProfiled,
    isNormalized,
    hasModel,
    hasPredictions,
    hasClusters,
    labelCount: asNum(res?.label_count ?? st?.labels_count),
    ...(typeof totalRows === 'number' ? { totalRows } : {}),
  };
}
