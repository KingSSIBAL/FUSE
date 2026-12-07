export interface ClusterMetrics {
  total_clusters?: number | undefined;
  singletons?: number | undefined;
  multi_record_clusters?: number | undefined;
  total_records?: number | undefined;
  f1?: number | undefined;
  b3_f1?: number | undefined;
  truth_col?: string | null | undefined;
  ktruss_hairball_count?: number | undefined;
  min_maxst_confidence?: number | null | undefined;
  suspicious_clusters?: Array<Record<string, unknown>> | undefined;
  density_summary?: {
    mean_density?: number | null | undefined;
    min_density?: number | null | undefined;
    max_density?: number | null | undefined;
  } | null | undefined;
}

export interface ClusterSummaryRow extends Record<string, unknown> {
  cluster_id: string;
  size: number;
  density: number;
  is_oversized_hairball?: boolean | undefined;
  is_ktruss_hairball?: boolean | undefined;
  maxst_bottleneck_confidence?: number | null | undefined;
}

export interface SuspiciousClusterView {
  clusterId: string;
  size: number;
  density: number;
  reason: string;
  bridgeEdges: Array<[string, string]>;
  isOversizedHairball: boolean;
  isKtrussHairball: boolean;
  maxstConfidence: number | null;
}

export interface DetailEdgeRow extends Record<string, unknown> {
  leftNode: string;
  rightNode: string;
  matchWeight: number | null;
  matchProbability: number | null;
  isBridge: boolean;
}

export const CLUSTER_PAGE_SIZE = 20;

export const maxstTier = (v: number): { color: string; label: string; kind: 'high' | 'med' | 'low' } =>
  v >= 0.85
    ? { color: 'var(--mantine-color-teal-text)', label: 'High', kind: 'high' }
    : v >= 0.5
      ? { color: 'var(--mantine-color-yellow-text)', label: 'Med', kind: 'med' }
      : { color: 'var(--mantine-color-orange-text)', label: 'Low', kind: 'low' };

export const isHairballCluster = (flag: unknown, size: number): boolean =>
  typeof flag === 'boolean' ? flag : size > 500;

const canonBridgeEndpoint = (raw: string): string => {
  const idx = raw.indexOf(':');
  if (idx <= 0) return raw.toLowerCase();
  const src = raw.slice(0, idx).trim().replace(/^(?:src_|norm_)/i, '');
  return `${src}:${raw.slice(idx + 1)}`.toLowerCase();
};

export const edgePairKey = (a: string, b: string): string => {
  const ca = canonBridgeEndpoint(a);
  const cb = canonBridgeEndpoint(b);
  return ca <= cb ? `${ca}\0${cb}` : `${cb}\0${ca}`;
};

export const edgeSideId = (row: Record<string, unknown>, side: 'l' | 'r'): string => {
  const raw = row[`unique_id_${side}`] ?? row[`join_key_${side}`] ?? row[`id_${side}`];
  return typeof raw === 'string' || typeof raw === 'number' ? String(raw) : '';
};

export const formatEdgeNodeId = (id: string, rawSrc: unknown): string => {
  const src = typeof rawSrc === 'string' ? rawSrc.trim().replace(/^(?:src_|norm_)/i, '') : '';
  if (!src || !id) return id;
  return id.toLowerCase().startsWith(`${src.toLowerCase()}:`) ? id : `${src}:${id}`;
};

export const parseSuspiciousClusters = (
  rawList: Array<Record<string, unknown>> | undefined,
): SuspiciousClusterView[] => {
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
      isOversizedHairball: isHairballCluster(item.is_oversized_hairball, size),
      isKtrussHairball: Boolean(item.is_ktruss_hairball),
      maxstConfidence,
    });
  }
  return out;
};
