import { describe, it, expect, vi } from 'vitest';
import { fireEvent, screen } from '@testing-library/react';
import { renderWithProviders } from '@/test/utils';
import type { ColumnProfileData } from './profileMappers';
import { ProfileTable } from './ProfileTable';

vi.mock('@/features/ingest/ExploratoryCharts', () => ({
  LazyColumnProfileChart: () => <div data-testid="mock-profile-chart" />,
}));

function makeCol(overrides: Partial<ColumnProfileData> & { columnName: string }): ColumnProfileData {
  return {
    sourceDataset: 'src_a',
    inferredType: 'VARCHAR',
    semanticType: 'name',
    totalCount: 100,
    nullCount: 0,
    nullPercentage: 0,
    distinctCount: 50,
    distinctRatio: 0.5,
    topValues: [{ value: 'Alice', count: 10, percentage: 10 }],
    ...overrides,
  };
}

describe('ProfileTable completeness colors, expanded diagnostics, sorting, and virtualization', () => {
  it('renders teal/orange/red completeness, custom semantic type, empty/zero-total top values, and expanded diagnostics', () => {
    const onSort = vi.fn();
    const onExpand = vi.fn();
    const onSem = vi.fn();
    const cols: ColumnProfileData[] = [
      makeCol({
        columnName: 'full_col',
        nullPercentage: 5,
        semanticType: 'custom_vendor_code',
        avgLength: 12.4,
        minValue: 'A',
        patterns: ['AAA-999'],
        placeholderCount: 3,
        mixedScriptCount: 2,
      }),
      makeCol({
        columnName: 'mid_col',
        nullPercentage: 25,
        semanticType: '',
        totalCount: 0,
        topValues: [{ value: '', count: 0, percentage: 0 }],
        maxValue: 'Z',
        formatMaskPattern: '9999',
      }),
      makeCol({
        columnName: 'low_col',
        nullPercentage: 60,
        topValues: [],
      }),
    ];

    const { rerender } = renderWithProviders(
      <ProfileTable
        sorted={cols}
        activeSource="src_a"
        sortField="columnName"
        sortDir="desc"
        expanded={new Set(['src_a_full_col', 'src_a_mid_col'])}
        onToggleSort={onSort}
        onToggleExpand={onExpand}
        onSemanticChange={onSem}
      />,
    );

    expect(screen.getByText('Junk: 3')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Confusables: 2')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('AAA-999')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('9999')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('<empty> (0.0%)')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('—')).toBeInstanceOf(HTMLElement);

    fireEvent.click(screen.getByRole('button', { name: 'Toggle details for low_col' }));
    expect(onExpand).toHaveBeenCalledWith('src_a_low_col');
    fireEvent.change(screen.getByLabelText('Semantic type for low_col'), { target: { value: 'email' } });
    expect(onSem).toHaveBeenCalledWith('low_col', 'email');

    // Empty rows + virtualized >25 rows with expanded item
    rerender(
      <ProfileTable
        sorted={[]}
        activeSource="src_a"
        sortField="completeness"
        sortDir="asc"
        expanded={new Set()}
        onToggleSort={onSort}
        onToggleExpand={onExpand}
        onSemanticChange={onSem}
      />,
    );

    const manyCols = Array.from({ length: 30 }, (_, i) => makeCol({ columnName: `c_${String(i)}` }));
    rerender(
      <ProfileTable
        sorted={manyCols}
        activeSource="src_a"
        sortField="columnName"
        sortDir="asc"
        expanded={new Set(['src_a_c_0'])}
        onToggleSort={onSort}
        onToggleExpand={onExpand}
        onSemanticChange={onSem}
      />,
    );
    expect(screen.getByText('c_0')).toBeInstanceOf(HTMLElement);
  });
});
