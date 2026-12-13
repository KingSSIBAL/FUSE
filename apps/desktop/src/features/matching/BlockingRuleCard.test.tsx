import { describe, it, expect, vi } from 'vitest';
import { fireEvent, screen } from '@testing-library/react';
import { renderWithProviders } from '@/test/utils';
import type { SortableItemControls } from '@/components/common/SortableList';
import { BlockingRuleCard } from './BlockingRuleCard';
import type { BlockingRuleItem } from './blockingRuleSql';

const CTRL: SortableItemControls = {
  index: 0,
  total: 2,
  isPinned: false,
  moveUp: vi.fn(),
  moveDown: vi.fn(),
  moveButtons: null,
  dragHandleProps: {},
};

describe('BlockingRuleCard skew badges, anchor states, and fallback aria labels', () => {
  it('renders High Skew, Skew Warning, disabled/unanchored rule with id fallback, and triggers toggle/delete', () => {
    const onToggle = vi.fn();
    const onDelete = vi.fn();
    const onExplode = vi.fn();

    const highSkew: BlockingRuleItem = {
      id: 'r_hi',
      sql: 'l.city = r.city',
      description: '',
      enabled: true,
      isEquiJoinAnchored: true,
      cachedPairsCount: 1200,
      skewEstimate: 0.25,
      arraysToExplode: ['tags'],
    };
    const medSkew: BlockingRuleItem = {
      id: 'r_med',
      sql: 'l.zip = r.zip',
      description: 'Zip rule',
      enabled: true,
      isEquiJoinAnchored: false,
      cachedPairsCount: 50,
      skewEstimate: 0.08,
    };
    const disabledRule: BlockingRuleItem = {
      id: 'r_off',
      sql: 'l.a = r.a',
      description: '',
      enabled: false,
      isEquiJoinAnchored: false,
      cachedPairsCount: 0,
      skewEstimate: 0.5,
    };

    const { rerender } = renderWithProviders(
      <BlockingRuleCard
        rule={highSkew}
        controls={CTRL}
        allCols={['tags', 'city']}
        onExplodeChange={onExplode}
        onToggleEnabled={onToggle}
        onDelete={onDelete}
      />,
    );
    expect(screen.getByText(/High Skew/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('explode: tags')).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('button', { name: 'Drag rule r_hi to reorder' })).toBeInstanceOf(HTMLElement);
    fireEvent.click(screen.getByRole('switch', { name: 'Toggle rule r_hi' }));
    fireEvent.click(screen.getByRole('button', { name: 'Delete r_hi' }));
    expect(onToggle).toHaveBeenCalledWith('r_hi');
    expect(onDelete).toHaveBeenCalledWith('r_hi');

    rerender(
      <BlockingRuleCard
        rule={medSkew}
        controls={CTRL}
        allCols={['tags', 'zip']}
        onExplodeChange={onExplode}
        onToggleEnabled={onToggle}
        onDelete={onDelete}
      />,
    );
    expect(screen.getByText(/Skew Warning/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Missing Equality Anchor')).toBeInstanceOf(HTMLElement);

    rerender(
      <BlockingRuleCard
        rule={disabledRule}
        controls={CTRL}
        allCols={['a']}
        onExplodeChange={onExplode}
        onToggleEnabled={onToggle}
        onDelete={onDelete}
      />,
    );
    expect(screen.queryByText(/Skew/)).toBeNull();
  });
});
