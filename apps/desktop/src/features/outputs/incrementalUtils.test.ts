import { beforeEach, describe, expect, it } from 'vitest';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { ApiClient } from '@/api/client';
import { useJobStore } from '@/state/useJobStore';
import {
  canonModelVer,
  extractStats,
  hydrateBridgeFocusPairs,
  hydratedJobStats,
  stripLeadingSourcePrefix,
  type BridgeItem,
} from './incrementalUtils';

const CLIENT = new ApiClient({
  port: 8001,
  token: 'tok',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
});

describe('incrementalUtils: versions, stats & bridge pair hydration', () => {
  beforeEach(() => {
    useJobStore.getState().resetJobStore();
  });

  it('canonicalizes model versions, strips source prefixes, and extracts stats from payloads and jobs', () => {
    expect(canonModelVer(' V003 ')).toBe('v3');
    expect(canonModelVer(null)).toBe('');

    expect(stripLeadingSourcePrefix('delta:rec_1', 'delta')).toBe('rec_1');
    expect(stripLeadingSourcePrefix('other:rec_1', 'delta')).toBe('other:rec_1');
    expect(stripLeadingSourcePrefix('', 'delta')).toBe('');

    expect(extractStats(null, 4)).toEqual({ bridgeItemsQueued: 4 });
    expect(extractStats(undefined)).toEqual({});
    expect(
      extractStats({
        params: { new_records_ingested: 10, directly_attached: 6 },
        new_singletons: 2,
        bridge_items_queued: 2,
      }),
    ).toEqual({
      newRecordsIngested: 10,
      directlyAttached: 6,
      newSingletons: 2,
      bridgeItemsQueued: 2,
    });

    expect(hydratedJobStats()).toEqual({});
    useJobStore.setState({
      recentJobIds: ['j1', 'j2'],
      jobs: {
        j1: {
          id: 'j1',
          kind: 'predict',
          status: 'done',
          progress: 1,
          currentStep: null,
          step: null,
          message: null,
          error: null,
          eta_s: null,
          startedAt: null,
          finishedAt: null,
          params: {},
          createdAt: '2026-11-01T00:00:00Z',
        },
        j2: {
          id: 'j2',
          kind: 'incremental_match',
          status: 'completed',
          progress: 1,
          currentStep: null,
          step: null,
          message: null,
          error: null,
          eta_s: null,
          startedAt: null,
          finishedAt: null,
          params: { new_records_ingested: 15, directly_attached: 12 },
          createdAt: '2026-11-01T00:01:00Z',
        },
      },
    });
    expect(hydratedJobStats()).toEqual({ newRecordsIngested: 15, directlyAttached: 12 });
  });
});

describe('incrementalUtils: bridge pair hydration', () => {
  beforeEach(() => {
    useJobStore.getState().resetJobStore();
  });

  it('hydrates bridge pairs across fulfilled, failed, deduplicated, stale, and synthetic fallback cases', async () => {
    const baseBridge: BridgeItem = {
      id: 'br_1',
      incomingRecordId: 'delta:100',
      sourceDataset: 'delta',
      recordSummary: 'Record 100',
      candidateClusters: [
        { id: 'CL_1', matchWeight: 4.5 },
        { id: 'CL_2', matchWeight: 3.1 },
      ],
      status: 'pending',
    };

    // No client -> synthetic fallback per cluster
    const noClient = await hydrateBridgeFocusPairs(baseBridge, null, undefined, () => false);
    expect(noClient?.pairs).toHaveLength(2);
    expect(noClient?.pairs[0]?.isClusterSynthetic).toBe(true);

    // Empty candidate clusters -> single synthetic candidate
    const noClusters = await hydrateBridgeFocusPairs(
      { ...baseBridge, candidateClusters: [] },
      null,
      undefined,
      () => false,
    );
    expect(noClusters?.pairs[0]?.uid_r).toBe('100_candidate');

    // Mixed fulfilled (with self-skip, blank skip, duplicate skip) + failed cluster
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/outputs/clusters/CL_1', () =>
        HttpResponse.json({
          cluster_id: 'CL_1',
          records: [
            { unique_id: 'delta:100', source_dataset: 'delta' },
            { unique_id: '   ' },
            { id: '201', __source: 'main' },
            { record_id: 'main:201', source_dataset: 'main' },
            { unique_id: 202 },
          ],
          edges: [],
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/outputs/clusters/CL_2', () => new HttpResponse(null, { status: 500 })),
    );

    const mixed = await hydrateBridgeFocusPairs(baseBridge, CLIENT, 'v2', () => false);
    expect(mixed?.hydratedClusters).toBe(1);
    expect(mixed?.failedClusters).toBe(1);
    expect(mixed?.pairs).toHaveLength(3);
    expect(mixed?.pairs[2]?.isClusterSynthetic).toBe(true);

    // Stale guard cancels hydration cleanly
    const stale = await hydrateBridgeFocusPairs(baseBridge, CLIENT, 'v2', () => true);
    expect(stale).toBeNull();

    // Empty sourceDataset, missing matchWeight, and cluster ID matching uidL -> '_cluster' suffix
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/outputs/clusters/100', () => new HttpResponse(null, { status: 404 })),
    );
    const sameIdBridge: BridgeItem = {
      id: 'b_same',
      incomingRecordId: '100',
      sourceDataset: '',
      recordSummary: 'Record 100',
      candidateClusters: [{ id: '100' }],
      status: 'pending',
    };
    const sameIdRes = await hydrateBridgeFocusPairs(sameIdBridge, CLIENT, undefined, () => false);
    expect(sameIdRes?.pairs[0]?.uid_r).toBe('100_cluster');
    expect(sameIdRes?.pairs[0]?.src_l).toBe('default');

    // No-client same-id fallback also uses _cluster suffix
    const noClientSame = await hydrateBridgeFocusPairs(sameIdBridge, null, undefined, () => false);
    expect(noClientSame?.pairs[0]?.uid_r).toBe('100_cluster');
  });
});
