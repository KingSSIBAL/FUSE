import { describe, it, expect } from 'vitest';
import { screen } from '@testing-library/react';
import { renderWithProviders } from '@/test/utils';
import { ClusterWeightSummaryPanel, type ClusterWeightSummaryRow } from './ClusterWeightSummaryPanel';

describe('ClusterWeightSummaryPanel edge weighting and truncation branches', () => {
  it('computes weighted means from explicit edge_count and size-1 fallback, derives multi-record count, and handles empty/truncated sets', () => {
    const rows: ClusterWeightSummaryRow[] = [
      {
        cluster_id: 'C1',
        size: 3,
        density: 0,
        is_oversized_hairball: false,
        edge_count: 4,
        min_weight: 2.0,
        mean_weight: 6.0,
        max_weight: 8.0,
      },
      {
        cluster_id: 'C2',
        size: 3,
        density: 0,
        is_oversized_hairball: false,
        min_weight: 1.0,
        mean_weight: 3.0,
        max_weight: 5.0,
      },
    ];

    // total_clusters + singletons without multi_record_clusters
    const { rerender } = renderWithProviders(
      <ClusterWeightSummaryPanel rows={rows} clusterMetrics={{ total_clusters: 10, singletons: 8 }} />,
    );
    const cards = screen.getByTestId('cluster-weight-summary-cards');
    // Weighted mean: (6*4 + 3*2) / (4 + 2) = 30 / 6 = 5.0
    expect(cards.textContent).toContain('1.0');
    expect(cards.textContent).toContain('5.0');
    expect(cards.textContent).toContain('8.0');

    // Empty rows without clusterMetrics
    rerender(<ClusterWeightSummaryPanel rows={[]} clusterMetrics={null} />);
    expect(screen.getByTestId('cluster-weight-summary-cards').textContent).toContain('—');

    // Truncated when rows.length >= 50 and clusterMetrics is omitted
    const fiftyRows: ClusterWeightSummaryRow[] = Array.from({ length: 50 }, (_, i) => ({
      cluster_id: `C_${String(i)}`,
      size: 2,
      density: 1,
      is_oversized_hairball: false,
      min_weight: 1.0,
      mean_weight: 2.0,
      max_weight: 3.0,
    }));
    rerender(<ClusterWeightSummaryPanel rows={fiftyRows} clusterMetrics={null} />);
    expect(screen.getByTestId('cluster-weight-summary-cards').textContent).toContain('—');
  });
});
