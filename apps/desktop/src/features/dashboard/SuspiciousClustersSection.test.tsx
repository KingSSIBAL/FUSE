import { describe, it, expect, vi } from 'vitest';
import { fireEvent, screen } from '@testing-library/react';
import { renderWithProviders } from '@/test/utils';
import { MaxstConfidenceValue, SuspiciousClustersSection } from './SuspiciousClustersSection';
import type { SuspiciousClusterView } from './clusterExplorerUtils';

describe('MaxstConfidenceValue & SuspiciousClustersSection', () => {
  it('renders high, medium, and low MaxST confidence tiers with and without testId', () => {
    renderWithProviders(
      <div>
        <MaxstConfidenceValue value={0.95} testId="tier-high" />
        <MaxstConfidenceValue value={0.65} testId="tier-med" />
        <MaxstConfidenceValue value={0.2} />
      </div>,
    );

    expect(screen.getByTestId('tier-high').textContent).toContain('0.95');
    expect(screen.getByTestId('tier-med').textContent).toContain('0.65');
    expect(screen.getByText(/0\.20/)).toBeInstanceOf(HTMLElement);
  });

  it('returns null when suspiciousList is empty and renders flags, single/overflow bridge edges, and clicks', () => {
    const onSelect = vi.fn();
    const { container, rerender } = renderWithProviders(
      <SuspiciousClustersSection suspiciousList={[]} totalBridgeEdges={0} onSelectCluster={onSelect} />,
    );
    expect(container.querySelector('[data-testid="suspicious-clusters-section"]')).toBeNull();

    const rows: SuspiciousClusterView[] = [
      {
        clusterId: 'CL_SINGLE_BR',
        size: 12,
        density: 0.4,
        maxstConfidence: 0.35,
        isOversizedHairball: true,
        isKtrussHairball: true,
        bridgeEdges: [['r1', 'r2']],
        reason: 'k-truss bridge',
      },
      {
        clusterId: 'CL_MANY_BR',
        size: 40,
        density: 0.2,
        maxstConfidence: null,
        isOversizedHairball: false,
        isKtrussHairball: false,
        bridgeEdges: [
          ['a1', 'a2'],
          ['a2', 'a3'],
          ['a3', 'a4'],
          ['a4', 'a5'],
          ['a5', 'a6'],
          ['a6', 'a7'],
        ],
        reason: '',
      },
    ];

    rerender(<SuspiciousClustersSection suspiciousList={[rows[0]!]} totalBridgeEdges={1} onSelectCluster={onSelect} />);
    expect(screen.getByTestId('total-bridge-edges-badge').textContent).toBe('1 Bridge Edge');
    expect(screen.getByText('1 Bridge')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('k-Truss/Fiedler')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Hairball')).toBeInstanceOf(HTMLElement);

    rerender(<SuspiciousClustersSection suspiciousList={rows} totalBridgeEdges={7} onSelectCluster={onSelect} />);
    expect(screen.getByTestId('total-bridge-edges-badge').textContent).toBe('7 Bridge Edges');
    expect(screen.getByText('+1 more')).toBeInstanceOf(HTMLElement);

    fireEvent.click(screen.getByRole('button', { name: 'CL_SINGLE_BR' }));
    expect(onSelect).toHaveBeenCalledWith('CL_SINGLE_BR');
  });
});
