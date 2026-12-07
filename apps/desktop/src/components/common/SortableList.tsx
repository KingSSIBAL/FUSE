import React, { useState } from 'react';
import {
  DndContext,
  closestCenter,
  KeyboardSensor,
  PointerSensor,
  useSensor,
  useSensors,
  type DragEndEvent
} from '@dnd-kit/core';
import {
  arrayMove,
  SortableContext,
  sortableKeyboardCoordinates,
  useSortable,
  verticalListSortingStrategy
} from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import { ActionIcon, Stack } from '@mantine/core';
import { ArrowUp, ArrowDown } from 'lucide-react';

export interface SortableItemControls {
  index: number;
  total: number;
  isPinned: boolean;
  moveUp: () => void;
  moveDown: () => void;
  moveButtons: React.ReactNode;
  dragHandleProps: Record<string, unknown>;
}

export interface SortableListProps<T> {
  items: readonly T[];
  getId: (item: T, index: number) => string;
  getLabel: (item: T, index: number) => string;
  onReorder: (next: T[], announcement: string) => void;
  isPinned?: ((item: T, index: number) => boolean) | undefined;
  listRole?: string | undefined;
  listAriaLabel?: string | undefined;
  renderItem: (item: T, controls: SortableItemControls) => React.ReactNode;
}

function SortableRow<T>({
  id,
  label,
  item,
  index,
  total,
  isPinned,
  canMoveUp,
  canMoveDown,
  moveUp,
  moveDown,
  renderItem
}: {
  id: string;
  label: string;
  item: T;
  index: number;
  total: number;
  isPinned: boolean;
  canMoveUp: boolean;
  canMoveDown: boolean;
  moveUp: () => void;
  moveDown: () => void;
  renderItem: (item: T, controls: SortableItemControls) => React.ReactNode;
}): React.JSX.Element {
  const {
    attributes,
    listeners,
    setNodeRef,
    transform,
    transition,
    isDragging
  } = useSortable({
    id,
    disabled: isPinned
  });
  const moveButtons = (
    <>
      <ActionIcon
        variant="subtle"
        size="sm"
        aria-label={`Move ${label} up`}
        title={`Move ${label} up`}
        disabled={!canMoveUp}
        onClick={moveUp}
      >
        <ArrowUp size={14} />
      </ActionIcon>
      <ActionIcon
        variant="subtle"
        size="sm"
        aria-label={`Move ${label} down`}
        title={`Move ${label} down`}
        disabled={!canMoveDown}
        onClick={moveDown}
      >
        <ArrowDown size={14} />
      </ActionIcon>
    </>
  );
  const dragHandleProps: Record<string, unknown> = {
    ...attributes,
    ...(isPinned
      ? {
        disabled: true,
        'aria-disabled': true
      }
      : listeners)
  };
  return (
    <div
      ref={setNodeRef}
      style={{
        transform: CSS.Transform.toString(transform),
        transition,
        opacity: isDragging
          ? 0.5
          : 1
      }}
    >
      {renderItem(item, { index, total, isPinned, moveUp, moveDown, moveButtons, dragHandleProps })}
    </div>
  );
}

export function SortableList<T>({
  items,
  getId,
  getLabel,
  onReorder,
  isPinned,
  listRole,
  listAriaLabel,
  renderItem
}: SortableListProps<T>): React.JSX.Element {
  const [announcement, setAnnouncement] = useState('');
  const sensors = useSensors(
    useSensor(
      PointerSensor,
      { activationConstraint: { distance: 5 } }
    ),
    useSensor(
      KeyboardSensor,
      { coordinateGetter: sortableKeyboardCoordinates }
    )
  );
  const ids = items.map((item, idx) => getId(item, idx));
  const reorder = (from: number, to: number) => {
    const moved = items[from];
    if (moved === undefined || from === to || to < 0 || to >= items.length) return;
    const next = arrayMove([...items], from, to);
    const msg = `Moved ${getLabel(moved, from)} to position ${String(to + 1)} of ${String(items.length)}`;
    setAnnouncement(msg);
    onReorder(next, msg);
  };
  const handleDragEnd = (ev: DragEndEvent) => {
    if (!ev.over || ev.active.id === ev.over.id) return;
    const from = ids.indexOf(String(ev.active.id));
    let to = ids.indexOf(String(ev.over.id));
    const fromItem = items[from];
    if (from === -1 || to === -1 || fromItem === undefined || isPinned?.(fromItem, from)) return;
    while (to >= 0 &&
      to < items.length &&
      items[to] !== undefined &&
      isPinned?.(
        items[to] as T,
        to
      ))
      to += from < to
        ? -1
        : 1;
    if (to !== from && to >= 0 && to < items.length) reorder(from, to);
  };
  return (
    <DndContext sensors={sensors} collisionDetection={closestCenter} onDragEnd={handleDragEnd}>
      <div className="sr-only" role="status" aria-live="polite">{announcement}</div>
      <SortableContext items={ids} strategy={verticalListSortingStrategy}>
        <Stack gap="xs" role={listRole} aria-label={listAriaLabel}>
          {items.map((item, idx) => {
            const pinned = Boolean(isPinned?.(item, idx)), prev = items[idx - 1], next = items[idx + 1];
            const canMoveUp = !pinned && idx > 0 && prev !== undefined && !isPinned?.(prev, idx - 1);
            const canMoveDown = !pinned && idx < items.length - 1 && next !== undefined && !isPinned?.(next, idx + 1);
            return (
              <SortableRow
                key={ids[idx]}
                id={ids[idx] ??
                  String(idx)}
                label={getLabel(
                  item,
                  idx
                )}
                item={item}
                index={idx}
                total={items.length}
                isPinned={pinned}
                canMoveUp={canMoveUp}
                canMoveDown={canMoveDown}
                moveUp={() => {
                  if (canMoveUp)
                    reorder(
                      idx,
                      idx - 1
                    );
                }}
                moveDown={() => {
                  if (canMoveDown)
                    reorder(
                      idx,
                      idx + 1
                    );
                }}
                renderItem={renderItem}
              />
            );
          })}
        </Stack>
      </SortableContext>
    </DndContext>
  );
}
