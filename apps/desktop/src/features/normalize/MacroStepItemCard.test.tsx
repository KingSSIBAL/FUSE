import { describe, it, expect, vi } from 'vitest';
import { fireEvent, screen } from '@testing-library/react';
import { renderWithProviders } from '@/test/utils';
import type { SortableItemControls } from '@/components/common/SortableList';
import { MacroStepItemCard } from './MacroStepItemCard';
import type { MacroStepConfig } from './useMacroPipeline';

const CTRL: SortableItemControls = {
  index: 0,
  total: 1,
  isPinned: false,
  moveUp: vi.fn(),
  moveDown: vi.fn(),
  moveButtons: null,
  dragHandleProps: {},
};

describe('MacroStepItemCard parameter editors and fallback display branches', () => {
  it('renders custom description, disabled style, null_if, regex_replace, and unknown stepType fallback', () => {
    const onUpdate = vi.fn();
    const onCommit = vi.fn();
    const onToggle = vi.fn();
    const onDelete = vi.fn();

    const customStep: MacroStepConfig = {
      id: 's1',
      stepType: 'custom_unknown_step' as unknown as MacroStepConfig['stepType'],
      label: '',
      enabled: false,
      params: { description: 'Custom inline description' },
    };
    const { rerender } = renderWithProviders(
      <MacroStepItemCard
        step={customStep}
        controls={CTRL}
        onUpdateParams={onUpdate}
        onCommitParams={onCommit}
        onCommitOnEnter={vi.fn()}
        onToggleEnabled={onToggle}
        onDelete={onDelete}
      />,
    );
    expect(screen.getByText('Custom inline description')).toBeInstanceOf(HTMLElement);

    rerender(
      <MacroStepItemCard
        step={{ id: 's2', stepType: 'null_if', label: 'Nullify', enabled: true, params: { values: 'N/A' } }}
        controls={CTRL}
        onUpdateParams={onUpdate}
        onCommitParams={onCommit}
        onCommitOnEnter={vi.fn()}
        onToggleEnabled={onToggle}
        onDelete={onDelete}
      />,
    );
    const nullInput = screen.getByLabelText('Values to nullify');
    fireEvent.change(nullInput, { target: { value: 'UNKNOWN' } });
    fireEvent.blur(nullInput);
    expect(onUpdate).toHaveBeenCalledWith('s2', { values: 'UNKNOWN' });
    expect(onCommit).toHaveBeenCalledTimes(1);

    rerender(
      <MacroStepItemCard
        step={{ id: 's3', stepType: 'regex_replace', label: 'Regex', enabled: true, params: { pattern: '\\s+', replacement: ' ' } }}
        controls={CTRL}
        onUpdateParams={onUpdate}
        onCommitParams={onCommit}
        onCommitOnEnter={vi.fn()}
        onToggleEnabled={onToggle}
        onDelete={onDelete}
      />,
    );
    fireEvent.change(screen.getByLabelText('Regex pattern'), { target: { value: '[0-9]+' } });
    fireEvent.change(screen.getByLabelText('Regex replacement'), { target: { value: '#' } });
    expect(onUpdate).toHaveBeenCalledWith('s3', { pattern: '[0-9]+', replacement: ' ' });
    expect(onUpdate).toHaveBeenCalledWith('s3', { pattern: '\\s+', replacement: '#' });

    rerender(
      <MacroStepItemCard
        step={{ id: 's4', stepType: 'custom_sql', label: '', enabled: true, params: { sql: 'upper({col})' } }}
        controls={CTRL}
        onUpdateParams={onUpdate}
        onCommitParams={onCommit}
        onCommitOnEnter={vi.fn()}
        onToggleEnabled={onToggle}
        onDelete={onDelete}
      />,
    );
    const sqlInput = screen.getByLabelText('Custom SQL expression');
    expect((sqlInput as HTMLInputElement).value).toBe('upper({col})');
    fireEvent.change(sqlInput, { target: { value: 'lower({col})' } });
    expect(onUpdate).toHaveBeenCalledWith('s4', {
      sql: 'lower({col})',
      sql_expression: 'lower({col})',
      expression: 'lower({col})',
    });
    fireEvent.click(screen.getByRole('switch'));
    fireEvent.click(screen.getByRole('button', { name: /Delete/i }));
    expect(onToggle).toHaveBeenCalledWith('s4');
    expect(onDelete).toHaveBeenCalledWith('s4');
  });
});
