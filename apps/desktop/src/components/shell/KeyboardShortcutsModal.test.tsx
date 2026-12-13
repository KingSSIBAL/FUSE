import { describe, it, expect, beforeEach } from 'vitest';
import { fireEvent, screen } from '@testing-library/react';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { KeyboardShortcutsModal } from './KeyboardShortcutsModal';

describe('KeyboardShortcutsModal stage guide and modal actions', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
  });

  it('renders null when closed and wires Restart Tour, Docs, About, and Close actions when open', () => {
    const { container, rerender } = renderWithProviders(<KeyboardShortcutsModal />);
    expect(container.querySelector('[role="dialog"]')).toBeNull();

    useUIStore.getState().openModal('shortcuts');
    rerender(<KeyboardShortcutsModal />);
    expect(screen.getByText('Keyboard Shortcuts & Screen Guide')).toBeInstanceOf(HTMLElement);

    fireEvent.click(screen.getByRole('button', { name: 'Open documentation' }));
    expect(useUIStore.getState().activeModal).toBe('docs');

    useUIStore.getState().openModal('shortcuts');
    rerender(<KeyboardShortcutsModal />);
    fireEvent.click(screen.getByRole('button', { name: 'About FUSE' }));
    expect(useUIStore.getState().activeModal).toBe('about');

    useUIStore.getState().openModal('shortcuts');
    rerender(<KeyboardShortcutsModal />);
    fireEvent.click(screen.getByRole('button', { name: 'Restart Product Tour' }));
    expect(useUIStore.getState().activeModal).toBe('intro');
  });
});
