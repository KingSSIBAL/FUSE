import { describe, it, expect, vi } from 'vitest';
import { screen } from '@testing-library/react';
import { renderWithProviders } from '@/test/utils';
import { ClusterDetailModal } from './ClusterDetailModal';

describe('ClusterDetailModal error, truncation, and suspicious fallback branches', () => {
  it('renders non-Error detailErr fallback and edges-only / records-only truncation alerts', () => {
    const { rerender } = renderWithProviders(
      <ClusterDetailModal
        selCluster="CL_1"
        detail={null}
        detailLoading={false}
        detailErr="plain string error"
        detailRecs={[]}
        detailEdges={[]}
        detailCols={[]}
        edgeRows={[]}
        edgeCols={[]}
        selectedSuspicious={undefined}
        onClose={vi.fn()}
      />,
    );
    expect(screen.getByText(/Unable to load cluster details/)).toBeInstanceOf(HTMLElement);

    // Edges-only truncated + suspicious without reason (bridgeEdges only)
    rerender(
      <ClusterDetailModal
        selCluster="CL_2"
        detail={{ cluster_id: 'CL_2', records: [], edges: [], records_truncated: false, edges_truncated: true }}
        detailLoading={false}
        detailErr={null}
        detailRecs={[]}
        detailEdges={[{ l: '1', r: '2' }]}
        detailCols={[]}
        edgeRows={[]}
        edgeCols={[]}
        selectedSuspicious={{
          clusterId: 'CL_2',
          size: 5,
          density: 0.4,
          maxstConfidence: 0.3,
          isOversizedHairball: false,
          isKtrussHairball: false,
          bridgeEdges: [['1', '2']],
          reason: '',
        }}
        onClose={vi.fn()}
      />,
    );
    expect(screen.getByTestId('cluster-truncation-alert').textContent).toContain('showing 1 of 1 total edges');
    expect(screen.getByTestId('cluster-detail-suspicious-banner').textContent).toContain('Suspicious cluster');

    // Records-only truncated without total_records
    rerender(
      <ClusterDetailModal
        selCluster="CL_3"
        detail={{ cluster_id: 'CL_3', records: [], edges: [], records_truncated: true, edges_truncated: false }}
        detailLoading={false}
        detailErr={null}
        detailRecs={[{ unique_id: '1' }]}
        detailEdges={[]}
        detailCols={[]}
        edgeRows={[]}
        edgeCols={[]}
        selectedSuspicious={undefined}
        onClose={vi.fn()}
      />,
    );
    expect(screen.getByTestId('cluster-truncation-alert').textContent).toContain('showing 1 of 1 total records');
  });
});
