import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { act, renderHook } from '@testing-library/react';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useGlobalHotkeys } from './useGlobalHotkeys';

function press(init: KeyboardEventInit, target: EventTarget = window): KeyboardEvent {
  const ev = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init });
  act(() => {
    target.dispatchEvent(ev);
  });
  return ev;
}

function seedUnlockedProject(): void {
  useUIStore.getState().setSelectedProject('proj_keys', {
    id: 'proj_keys',
    name: 'Keys',
    path: 'C:/keys',
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 0,
  });
}

function resetStores(): void {
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
}

describe('useGlobalHotkeys Escape priority & Ctrl+S save contract', () => {
  beforeEach(resetStores);
  afterEach(resetStores);

  it('closes modal, then drawer, then Focus Mode, and leaves Escape unhandled when nothing is open', () => {
    seedUnlockedProject();
    const { unmount } = renderHook(() => useGlobalHotkeys());
    expect(press({ key: 'Escape' }).defaultPrevented).toBe(false);

    useUIStore.getState().setActiveStage('review');
    useUIStore.getState().setFocusMode(true);
    useJobStore.getState().setDrawerOpen(true);
    useUIStore.getState().openModal('shortcuts');

    expect(press({ key: 'Escape' }).defaultPrevented).toBe(true);
    expect(useUIStore.getState().activeModal).toBeNull();
    expect(useJobStore.getState().isDrawerOpen).toBe(true);

    expect(press({ key: 'Escape' }).defaultPrevented).toBe(true);
    expect(useJobStore.getState().isDrawerOpen).toBe(false);
    expect(useUIStore.getState().isFocusMode).toBe(true);

    expect(press({ key: 'Escape' }).defaultPrevented).toBe(true);
    expect(useUIStore.getState().isFocusMode).toBe(false);
    unmount();
  });

  it('dispatches a cancelable fuse:save-active on Ctrl+S only, and ignores Ctrl+Alt+S', () => {
    const { unmount } = renderHook(() => useGlobalHotkeys());
    const saves: boolean[] = [];
    const onSave = (ev: Event): void => {
      saves.push(ev.cancelable);
    };
    window.addEventListener('fuse:save-active', onSave);
    try {
      expect(press({ key: 's', ctrlKey: true }).defaultPrevented).toBe(true);
      expect(saves).toEqual([true]);
      expect(press({ key: 's', ctrlKey: true, altKey: true }).defaultPrevented).toBe(false);
      expect(saves).toEqual([true]);
    } finally {
      window.removeEventListener('fuse:save-active', onSave);
    }
    unmount();
  });
});

describe('useGlobalHotkeys modal, palette & drawer shortcuts', () => {
  beforeEach(resetStores);
  afterEach(resetStores);

  it('opens help on F1 and ?, ignores unbound keys, and treats non-editable elements as hotkey targets', () => {
    const { unmount } = renderHook(() => useGlobalHotkeys());
    expect(press({ key: 'x' }).defaultPrevented).toBe(false);
    expect(useUIStore.getState().activeModal).toBeNull();

    expect(press({ key: 'F1' }).defaultPrevented).toBe(true);
    expect(useUIStore.getState().activeModal).toBe('shortcuts');
    useUIStore.getState().closeModal();

    const div = document.createElement('div');
    document.body.appendChild(div);
    try {
      expect(press({ key: '?' }, div).defaultPrevented).toBe(true);
      expect(useUIStore.getState().activeModal).toBe('shortcuts');
    } finally {
      div.remove();
    }
    unmount();
  });

  it('requires Ctrl without Alt for the command palette and job drawer toggles', () => {
    const { unmount } = renderHook(() => useGlobalHotkeys());
    for (const key of ['k', 'j', 'b']) {
      expect(press({ key }).defaultPrevented).toBe(false);
      expect(press({ key, altKey: true }).defaultPrevented).toBe(false);
    }
    expect(useUIStore.getState().activeModal).toBeNull();
    expect(useJobStore.getState().isDrawerOpen).toBe(false);

    expect(press({ key: 'k', ctrlKey: true }).defaultPrevented).toBe(true);
    expect(useUIStore.getState().activeModal).toBe('command_palette');
    useUIStore.getState().closeModal();

    expect(press({ key: 'j', ctrlKey: true }).defaultPrevented).toBe(true);
    expect(useJobStore.getState().isDrawerOpen).toBe(true);
    expect(press({ key: 'b', ctrlKey: true }).defaultPrevented).toBe(true);
    expect(useJobStore.getState().isDrawerOpen).toBe(false);
    unmount();
  });
});

describe('useGlobalHotkeys stage switching & synthetic autofill guards', () => {
  beforeEach(resetStores);
  afterEach(resetStores);

  it('switches stage on Ctrl+Digit and Alt+key (falling back from key to code), preventing default', () => {
    seedUnlockedProject();
    const { unmount } = renderHook(() => useGlobalHotkeys());

    const ctrlOne = press({ key: '1', code: 'Digit1', ctrlKey: true });
    expect(ctrlOne.defaultPrevented).toBe(true);
    expect(useUIStore.getState().activeStage).toBe('ingest');

    expect(press({ key: '3', code: 'KeyX', altKey: true }).defaultPrevented).toBe(true);
    expect(useUIStore.getState().activeStage).toBe('review');

    expect(press({ key: '¡', code: 'Numpad2', altKey: true }).defaultPrevented).toBe(true);
    expect(useUIStore.getState().activeStage).toBe('matching');

    expect(press({ key: 'Unidentified', code: '1Digit', altKey: true }).defaultPrevented).toBe(false);
    expect(useUIStore.getState().activeStage).toBe('matching');

    expect(press({ key: '4', code: 'Digit4', ctrlKey: true, shiftKey: true }).defaultPrevented).toBe(false);
    expect(useUIStore.getState().activeStage).toBe('matching');
    unmount();
  });

  it('ignores synthetic autofill keydown events with undefined e.key or e.code without throwing', () => {
    seedUnlockedProject();
    const { unmount } = renderHook(() => useGlobalHotkeys());

    const noKeyEvent = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ctrlKey: true });
    Object.defineProperty(noKeyEvent, 'key', { value: undefined });
    expect(() => {
      act(() => {
        window.dispatchEvent(noKeyEvent);
      });
    }).not.toThrow();
    expect(noKeyEvent.defaultPrevented).toBe(false);

    const noCodeEvent = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Unidentified', altKey: true });
    Object.defineProperty(noCodeEvent, 'code', { value: undefined });
    expect(() => {
      act(() => {
        window.dispatchEvent(noCodeEvent);
      });
    }).not.toThrow();
    expect(noCodeEvent.defaultPrevented).toBe(false);
    expect(useUIStore.getState().activeStage).toBe('ingest');
    unmount();
  });
});
