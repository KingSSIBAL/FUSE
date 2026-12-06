import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { renderHook } from '@testing-library/react';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import { useGlobalHotkeys } from './useGlobalHotkeys';

function resetAll(): void {
  useUIStore.getState().resetUIStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
}

describe('useGlobalHotkeys full keyboard contract', () => {
  beforeEach(resetAll);
  afterEach(resetAll);

  it('handles Escape priority, Ctrl/Meta+S, editable target suppression, and F1/?/Ctrl+K/Ctrl+J/B', () => {
    useUIStore.getState().setSelectedProject('proj_hk', {
      id: 'proj_hk',
      name: 'HK',
      path: 'C:/hk',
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
    const { unmount } = renderHook(() => useGlobalHotkeys());

    const prevented = new KeyboardEvent('keydown', { key: 'k', ctrlKey: true, cancelable: true });
    prevented.preventDefault();
    window.dispatchEvent(prevented);
    expect(useUIStore.getState().activeModal).toBeNull();

    let saveFired = 0;
    const onSave = (): void => {
      saveFired += 1;
    };
    window.addEventListener('fuse:save-active', onSave);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'S', metaKey: true, cancelable: true }));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 's', ctrlKey: true, altKey: true, cancelable: true }));
    expect(saveFired).toBe(1);
    window.removeEventListener('fuse:save-active', onSave);

    for (const tag of ['input', 'textarea', 'select']) {
      const el = document.createElement(tag);
      document.body.appendChild(el);
      el.dispatchEvent(new KeyboardEvent('keydown', { key: '?', bubbles: true, cancelable: true }));
      expect(useUIStore.getState().activeModal).toBeNull();
      el.remove();
    }

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'F1', cancelable: true }));
    expect(useUIStore.getState().activeModal).toBe('shortcuts');
    expect(useUIStore.getState().modalPayload).toEqual({ isContextHelp: true });

    useJobStore.getState().setDrawerOpen(true);
    useUIStore.getState().setFocusMode(true);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
    expect(useUIStore.getState().activeModal).toBeNull();
    expect(useJobStore.getState().isDrawerOpen).toBe(true);

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
    expect(useJobStore.getState().isDrawerOpen).toBe(false);
    expect(useUIStore.getState().isFocusMode).toBe(true);

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
    expect(useUIStore.getState().isFocusMode).toBe(false);

    window.dispatchEvent(new KeyboardEvent('keydown', { key: '?', ctrlKey: true, cancelable: true }));
    expect(useUIStore.getState().activeModal).toBeNull();
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '?', cancelable: true }));
    expect(useUIStore.getState().activeModal).toBe('shortcuts');
    useUIStore.getState().closeModal();

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true, cancelable: true }));
    expect(useUIStore.getState().activeModal).toBe('command_palette');
    useUIStore.getState().closeModal();

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'j', ctrlKey: true, cancelable: true }));
    expect(useJobStore.getState().isDrawerOpen).toBe(true);
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'b', ctrlKey: true, cancelable: true }));
    expect(useJobStore.getState().isDrawerOpen).toBe(false);

    window.dispatchEvent(
      new KeyboardEvent('keydown', { key: '2', code: 'Digit2', ctrlKey: true, altKey: true, cancelable: true }),
    );
    window.dispatchEvent(
      new KeyboardEvent('keydown', { key: '2', code: 'Digit2', ctrlKey: true, shiftKey: true, cancelable: true }),
    );
    expect(useUIStore.getState().activeStage).toBe('ingest');

    for (const [digit, code, expected] of [
      ['1', 'Digit1', 'ingest'],
      ['2', 'Numpad2', 'matching'],
      ['3', 'Digit3', 'review'],
      ['4', 'Digit4', 'outputs'],
      ['0', 'Digit0', 'projects'],
      ['5', 'Digit5', 'outputs'],
    ] as const) {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: digit, code, altKey: true, cancelable: true }));
      expect(useUIStore.getState().activeStage).toBe(expected);
    }

    useUIStore.getState().openModal('shortcuts');
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '1', code: 'Digit1', ctrlKey: true, cancelable: true }));
    expect(useUIStore.getState().activeStage).toBe('outputs');
    unmount();
  });
});
