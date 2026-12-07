import { describe, it, expect } from 'vitest';
import { screen } from '@testing-library/react';
import { axe } from 'vitest-axe';
import { renderWithMantine } from '@/test/utils';
import { OasisMetricsCard } from './OasisMetricsCard';

describe('OasisMetricsCard (F-093)', () => {
  it('renders nothing when oasis is null', () => {
    const { container } = renderWithMantine(<OasisMetricsCard oasis={null} />);
    expect(container.querySelector('[data-testid="oasis-metrics-card"]')).toBeNull();
  });

  it('renders OASIS F1/Precision/Recall, confusion counts, optional HT 95% CIs, and passes axe', async () => {
    const { container } = renderWithMantine(
      <OasisMetricsCard
        oasis={{
          precision: 0.912,
          recall: 0.875,
          f1: 0.893,
          tp: 420.4,
          fp: 40.6,
          fn: 60.2,
          totalMatches: 480.6,
          sampleSize: 250,
          populationSize: 10000,
        }}
        htF1Ci={{ lower: 0.85, upper: 0.93 }}
        htPrecisionCi={{ lower: 0.87, upper: 0.95 }}
        htRecallCi={{ lower: 0.82, upper: 0.92 }}
      />,
    );

    const card = screen.getByTestId('oasis-metrics-card');
    expect(card).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('oasis-f1-value').textContent).toBe('0.893');
    expect(screen.getByTestId('oasis-precision-value').textContent).toBe('0.912');
    expect(screen.getByTestId('oasis-recall-value').textContent).toBe('0.875');
    expect(screen.getByTestId('oasis-total-matches').textContent).toBe('481');
    expect(card.textContent).toContain('Sample: 250 / Pop: 10,000');
    expect(card.textContent).toContain('TP 420 · FP 41 · FN 60');
    expect(card.textContent).toContain('HT 95% CI: [0.850, 0.930]');
    expect(card.textContent).toContain('HT 95% CI: [0.870, 0.950]');
    expect(card.textContent).toContain('HT 95% CI: [0.820, 0.920]');
    expect(await axe(container)).toHaveNoViolations();
  });
});
