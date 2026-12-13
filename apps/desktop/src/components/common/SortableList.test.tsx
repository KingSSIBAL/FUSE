import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen } from '@testing-library/react';
import type { DragEndEvent } from '@dnd-kit/core';
import { renderWithProviders } from '@/test/utils';
import { SortableList } from './SortableList';

let capturedOnDragEnd: ((ev: DragEndEvent) => void) | undefined;
let mockDraggingId: string | null = null;

vi.mock('@dnd-kit/core', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@dnd-kit/core')>();
  return {
    ...actual,
    DndContext: ({
      children,
      onDragEnd,
    }: {
      children: React.ReactNode;
      onDragEnd?: (ev: DragEndEvent) => void;
    }) => {
      capturedOnDragEnd = onDragEnd;
      return <div data-testid="mock-dnd-ctx">{children}</div>;
    },
  };
});

vi.mock('@dnd-kit/sortable', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@dnd-kit/sortable')>();
  return {
    ...actual,
    useSortable: ({ id, disabled }: { id: string; disabled?: boolean }) => ({
      attributes: { role: 'button', tabIndex: disabled ? -1 : 0 },
      listeners: { onPointerDown: vi.fn() },
      setNodeRef: vi.fn(),
      transform: null,
      transition: undefined,
      isDragging: mockDraggingId === id,
    }),
  };
});

interface RowItem {
  id: string;
  label: string;
  pinned?: boolean;
}

function makeDragEvent(activeId: string, overId: string | null): DragEndEvent {
  return {
    active: { id: activeId },
    over: overId === null ? null : { id: overId },
  } as unknown as DragEndEvent;
}

describe('SortableList keyboard/button reordering, pinning, and drag-end guards', () => {
  beforeEach(() => {
    capturedOnDragEnd = undefined;
    mockDraggingId = null;
  });

  it('reorders items via moveUp/moveDown buttons, enforces pinned boundaries, and announces changes', () => {
    const onReorder = vi.fn();
    mockDraggingId = 'b';
    const items: RowItem[] = [
      { id: 'pin-top', label: 'Pinned Top', pinned: true },
      { id: 'a', label: 'Alpha' },
      { id: 'b', label: 'Beta' },
      { id: 'pin-bot', label: 'Pinned Bot', pinned: true },
    ];

    renderWithProviders(
      <SortableList
        items={items}
        getId={(it) => it.id}
        getLabel={(it) => it.label}
        isPinned={(it) => Boolean(it.pinned)}
        listRole="list"
        listAriaLabel="Test steps"
        onReorder={onReorder}
        renderItem={(it, ctrl) => (
          <div data-testid={`row-${it.id}`}>
            <button type="button" data-testid={`handle-${it.id}`} {...ctrl.dragHandleProps}>
              {it.label}
            </button>
            {ctrl.moveButtons}
          </div>
        )}
      />,
    );

    expect(screen.getByTestId('handle-pin-top').getAttribute('aria-disabled')).toBe('true');
    expect((screen.getByRole('button', { name: 'Move Alpha up' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: 'Move Beta down' }) as HTMLButtonElement).disabled).toBe(true);

    fireEvent.click(screen.getByRole('button', { name: 'Move Alpha down' }));
    expect(onReorder).toHaveBeenCalledTimes(1);
    const [nextDown, msgDown] = onReorder.mock.calls[0] as [RowItem[], string];
    expect(nextDown.map((i) => i.id)).toEqual(['pin-top', 'b', 'a', 'pin-bot']);
    expect(msgDown).toBe('Moved Alpha to position 3 of 4');
    expect(screen.getByRole('status').textContent).toBe('Moved Alpha to position 3 of 4');

    fireEvent.click(screen.getByRole('button', { name: 'Move Beta up' }));
    expect(onReorder).toHaveBeenCalledTimes(2);
    const [nextUp] = onReorder.mock.calls[1] as [RowItem[], string];
    expect(nextUp.map((i) => i.id)).toEqual(['pin-top', 'b', 'a', 'pin-bot']);
  });

  it('handles drag-end no-ops, unknown ids, pinned sources, and stepping past pinned targets', () => {
    const onReorder = vi.fn();
    const items: RowItem[] = [
      { id: 'p0', label: 'TopPin', pinned: true },
      { id: 'x', label: 'X' },
      { id: 'y', label: 'Y' },
      { id: 'p3', label: 'BotPin', pinned: true },
    ];

    renderWithProviders(
      <SortableList
        items={items}
        getId={(it) => it.id}
        getLabel={(it) => it.label}
        isPinned={(it) => Boolean(it.pinned)}
        onReorder={onReorder}
        renderItem={(it) => <div>{it.label}</div>}
      />,
    );

    expect(capturedOnDragEnd).toBeTypeOf('function');
    // No-op drags: null over, same id, missing id, pinned source
    capturedOnDragEnd?.(makeDragEvent('x', null));
    capturedOnDragEnd?.(makeDragEvent('x', 'x'));
    capturedOnDragEnd?.(makeDragEvent('missing', 'y'));
    capturedOnDragEnd?.(makeDragEvent('x', 'missing'));
    capturedOnDragEnd?.(makeDragEvent('p0', 'y'));
    expect(onReorder).not.toHaveBeenCalled();

    // Drag 'x' (idx 1) onto pinned 'p3' (idx 3): steps back to idx 2 ('y')
    act(() => {
      capturedOnDragEnd?.(makeDragEvent('x', 'p3'));
    });
    expect(onReorder).toHaveBeenCalledTimes(1);
    expect((onReorder.mock.calls[0]?.[0] as RowItem[]).map((i) => i.id)).toEqual(['p0', 'y', 'x', 'p3']);

    // Drag 'y' (idx 2) onto pinned 'p0' (idx 0): steps forward to idx 1 ('x')
    act(() => {
      capturedOnDragEnd?.(makeDragEvent('y', 'p0'));
    });
    expect(onReorder).toHaveBeenCalledTimes(2);
    expect((onReorder.mock.calls[1]?.[0] as RowItem[]).map((i) => i.id)).toEqual(['p0', 'y', 'x', 'p3']);

    // Drag 'x' (idx 1) onto adjacent pinned 'p0' (idx 0): steps to idx 1 == from -> no reorder
    act(() => {
      capturedOnDragEnd?.(makeDragEvent('x', 'p0'));
    });
    expect(onReorder).toHaveBeenCalledTimes(2);
  });
});
