import { unwrap, type ApiClient } from '@/api/client';
import { getClusterDetailApiV1OutputsClustersClusterIdGet } from '@/api/generated/endpoints';
import type { BridgeItemResponse, JobResponse } from '@/api/generated/model';
import type { CandidatePair } from '@/state/useReviewStore';
import { useJobStore } from '@/state/useJobStore';

export const VALID_IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]{0,127}$/;
export const BRIDGE_PAGE_SIZE = 25;
export const CLUSTER_FETCH_CONCURRENCY = 8;

export interface BridgeCandidateCluster {
  id: string;
  matchWeight?: number | undefined;
}

export interface BridgeItem {
  id: string;
  incomingRecordId: string;
  sourceDataset: string;
  recordSummary: string;
  candidateClusters: BridgeCandidateCluster[];
  status: 'pending' | 'resolved';
  resolution?: string | undefined;
  modelVersion?: string | undefined;
}

export type RawBridge = Omit<BridgeItemResponse, 'candidate_cluster_ids' | 'match_weights' | 'created_at'> & {
  candidate_cluster_ids?: string[];
  match_weights?: Record<string, number>;
  created_at?: string;
};

export interface IncrementalStats {
  newRecordsIngested: number;
  directlyAttached: number;
  newSingletons: number;
  bridgeItemsQueued: number;
}

export const ZERO_STATS: IncrementalStats = {
  newRecordsIngested: 0,
  directlyAttached: 0,
  newSingletons: 0,
  bridgeItemsQueued: 0,
};

export const canonModelVer = (v?: string | null) =>
  v ? v.trim().replace(/^v0*/i, 'v').toLowerCase() : '';

export function stripLeadingSourcePrefix(uid: string, src: string): string {
  if (!src || !uid) return uid;
  const pfx = `${src.toLowerCase()}:`;
  return uid.length > pfx.length && uid.toLowerCase().startsWith(pfx) ? uid.slice(pfx.length) : uid;
}

export function extractStats(
  raw: JobResponse | Record<string, unknown> | null | undefined,
  bridgeCount?: number,
): Partial<IncrementalStats> {
  if (!raw || typeof raw !== 'object') {
    return bridgeCount !== undefined ? { bridgeItemsQueued: bridgeCount } : {};
  }
  const rec = raw as Record<string, unknown>;
  const nested = (rec.params ?? rec.result ?? {}) as Record<string, unknown>;
  const pick = (k: string) => {
    const v = rec[k] ?? nested[k];
    return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
  };
  const ing = pick('new_records_ingested');
  const att = pick('directly_attached');
  const sng = pick('new_singletons');
  const que = pick('bridge_items_queued') ?? bridgeCount;
  return {
    ...(ing !== undefined ? { newRecordsIngested: ing } : {}),
    ...(att !== undefined ? { directlyAttached: att } : {}),
    ...(sng !== undefined ? { newSingletons: sng } : {}),
    ...(que !== undefined ? { bridgeItemsQueued: que } : {}),
  };
}

export function hydratedJobStats(): Partial<IncrementalStats> {
  const { jobs, recentJobIds } = useJobStore.getState();
  for (const id of recentJobIds) {
    const j = jobs[id];
    const k = (j?.kind ?? '').toLowerCase();
    if (
      j &&
      (j.status === 'done' || j.status === 'completed') &&
      (k.includes('incremental_match') || k.includes('match_incremental'))
    ) {
      const p = extractStats({ params: j.params, ...(j.data ?? {}) });
      if (p.newRecordsIngested !== undefined || p.directlyAttached !== undefined || p.newSingletons !== undefined) {
        return p;
      }
    }
  }
  return {};
}

export async function hydrateBridgeFocusPairs(
  br: BridgeItem,
  client: ApiClient | null,
  mv: string | undefined,
  isStale: () => boolean,
): Promise<{ pairs: CandidatePair[]; failedClusters: number; hydratedClusters: number } | null> {
  const srcL = br.sourceDataset || 'default';
  const uidL = stripLeadingSourcePrefix(br.incomingRecordId.trim(), srcL);
  const hydrated: CandidatePair[] = [];
  let hydratedClusters = 0;
  let failedClusters = 0;
  if (client && br.candidateClusters.length > 0) {
    const seen = new Set<string>();
    const settled: Array<PromiseSettledResult<{ records?: Array<Record<string, unknown>> }>> = [];
    for (let i = 0; i < br.candidateClusters.length; i += CLUSTER_FETCH_CONCURRENCY) {
      const batch = br.candidateClusters.slice(i, i + CLUSTER_FETCH_CONCURRENCY);
      const batchRes = await Promise.allSettled(
        batch.map((cl) =>
          getClusterDetailApiV1OutputsClustersClusterIdGet(
            cl.id,
            mv ? { model_version: mv } : undefined,
            { client },
          ).then(unwrap),
        ),
      );
      if (isStale()) return null;
      settled.push(...batchRes);
    }
    for (let idx = 0; idx < br.candidateClusters.length; idx++) {
      const cl = br.candidateClusters[idx];
      const res = settled[idx];
      if (!cl || !res) continue;
      if (res.status === 'fulfilled') {
        let addedForCluster = 0;
        for (const rec of res.value.records ?? []) {
          const rawUid = rec['unique_id'] ?? rec['id'] ?? rec['record_id'];
          const rawUidStr = typeof rawUid === 'string' || typeof rawUid === 'number' ? String(rawUid).trim() : '';
          if (!rawUidStr) continue;
          const rawSrc = rec['source_dataset'] ?? rec['__source'];
          const srcR = typeof rawSrc === 'string' && rawSrc.trim() ? rawSrc.trim() : srcL;
          const uidR = stripLeadingSourcePrefix(rawUidStr, srcR);
          if (!uidR || (uidR === uidL && srcR.toLowerCase() === srcL.toLowerCase())) continue;
          const key = `${srcR}:::${uidR}`;
          if (seen.has(key)) continue;
          seen.add(key);
          addedForCluster += 1;
          hydrated.push({
            uid_l: uidL,
            src_l: srcL,
            uid_r: uidR,
            src_r: srcR,
            ...(cl.matchWeight !== undefined ? { matchWeight: cl.matchWeight } : {}),
          });
        }
        if (addedForCluster > 0) hydratedClusters += 1;
      } else {
        failedClusters += 1;
        const synUidR = cl.id !== uidL ? cl.id : `${cl.id}_cluster`;
        const synKey = `${srcL}:::${synUidR}`;
        if (!seen.has(synKey)) {
          seen.add(synKey);
          hydrated.push({
            uid_l: uidL,
            src_l: srcL,
            uid_r: synUidR,
            src_r: srcL,
            isClusterSynthetic: true,
            ...(cl.matchWeight !== undefined ? { matchWeight: cl.matchWeight } : {}),
          });
        }
      }
    }
  }
  if (isStale()) return null;
  const pairs: CandidatePair[] =
    hydrated.length > 0
      ? hydrated
      : br.candidateClusters.length > 0
        ? br.candidateClusters.map((cl) => ({
            uid_l: uidL,
            src_l: srcL,
            uid_r: cl.id !== uidL ? cl.id : `${cl.id}_cluster`,
            src_r: srcL,
            isClusterSynthetic: true,
            ...(cl.matchWeight !== undefined ? { matchWeight: cl.matchWeight } : {}),
          }))
        : [{ uid_l: uidL, src_l: srcL, uid_r: `${uidL}_candidate`, src_r: srcL, isClusterSynthetic: true }];
  return { pairs, failedClusters, hydratedClusters };
}
