// @vitest-environment node
import { describe, expect, it } from 'vitest';
import {
  edgePairKey,
  edgeSideId,
  formatEdgeNodeId,
  isHairballCluster,
  maxstTier,
  parseSuspiciousClusters,
} from './clusterExplorerUtils';

describe('clusterExplorerUtils pure helpers', () => {
  it('classifies MaxST tiers, hairballs, symmetric edge keys, node IDs, and suspicious clusters', () => {
    expect(maxstTier(0.9).kind).toBe('high');
    expect(maxstTier(0.6).kind).toBe('med');
    expect(maxstTier(0.2).kind).toBe('low');

    expect(isHairballCluster(true, 10)).toBe(true);
    expect(isHairballCluster(false, 999)).toBe(false);
    expect(isHairballCluster(undefined, 501)).toBe(true);
    expect(isHairballCluster(undefined, 500)).toBe(false);

    expect(edgePairKey('src_a:10', 'norm_b:20')).toBe(edgePairKey('b:20', 'a:10'));
    expect(edgePairKey('20', '10')).toBe('10\x0020');

    expect(edgeSideId({ unique_id_l: 7 }, 'l')).toBe('7');
    expect(edgeSideId({ join_key_r: 'k9' }, 'r')).toBe('k9');
    expect(edgeSideId({ id_l: 'x1' }, 'l')).toBe('x1');
    expect(edgeSideId({}, 'r')).toBe('');

    expect(formatEdgeNodeId('10', 'src_crm')).toBe('crm:10');
    expect(formatEdgeNodeId('crm:10', 'norm_crm')).toBe('crm:10');
    expect(formatEdgeNodeId('', 'src_crm')).toBe('');
    expect(formatEdgeNodeId('10', null)).toBe('10');

    expect(parseSuspiciousClusters(undefined)).toEqual([]);
    const parsed = parseSuspiciousClusters([
      { cluster_id: null },
      {
        cluster_id: 42,
        size: 12,
        density: 0.35,
        reason: 'Low density',
        bridge_edges: [['a:1', 'b:2'], ['only_one'], [null, 'x']],
        is_oversized_hairball: false,
        is_ktruss_hairball: true,
        maxst_bottleneck_confidence: 0.42,
      },
      {
        cluster_id: 'CL_2',
        size: Number.NaN,
        density: Number.POSITIVE_INFINITY,
        reason: 123,
        bridge_edges: 'bad',
        maxst_bottleneck_confidence: 'bad',
      },
    ]);
    expect(parsed).toHaveLength(2);
    expect(parsed[0]).toMatchObject({
      clusterId: '42',
      bridgeEdges: [['a:1', 'b:2']],
      isKtrussHairball: true,
      maxstConfidence: 0.42,
    });
    expect(parsed[1]).toMatchObject({
      clusterId: 'CL_2',
      size: 0,
      density: 0,
      reason: '',
      bridgeEdges: [],
      maxstConfidence: null,
    });
  });
});
