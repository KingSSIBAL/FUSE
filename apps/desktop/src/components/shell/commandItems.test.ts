// @vitest-environment node
import { describe, it, expect, vi } from 'vitest';
import { createCommandItems, type CommandContext } from './commandItems';

function makeCtx(overrides: Partial<CommandContext> = {}): CommandContext {
  return {
    navigateStage: vi.fn(() => true),
    handleClose: vi.fn(),
    openModal: vi.fn(),
    toggleJobDrawer: vi.fn(),
    isFocusMode: false,
    setFocusMode: vi.fn(),
    hasProject: true,
    activeStage: 'matching',
    onCloseWorkspace: vi.fn(),
    ...overrides,
  };
}

describe('createCommandItems action guards and focus mode transitions', () => {
  it('opens preset/new-project modals only when navigation succeeds, and toggles focus mode both ways', () => {
    const okCtx = makeCtx({ isFocusMode: false });
    const items = createCommandItems(okCtx);
    items.find((i) => i.id === 'action-splink-preset')?.action();
    items.find((i) => i.id === 'action-new-project')?.action();
    items.find((i) => i.id === 'action-focus-mode')?.action();
    expect(okCtx.openModal).toHaveBeenCalledWith('splink_preset');
    expect(okCtx.openModal).toHaveBeenCalledWith('new_project');
    expect(okCtx.setFocusMode).toHaveBeenCalledWith(true);

    // When navigateStage returns false, modals & focus mode stay closed
    const blockedCtx = makeCtx({ navigateStage: vi.fn(() => false), isFocusMode: false });
    const blockedItems = createCommandItems(blockedCtx);
    blockedItems.find((i) => i.id === 'action-splink-preset')?.action();
    blockedItems.find((i) => i.id === 'action-new-project')?.action();
    blockedItems.find((i) => i.id === 'action-focus-mode')?.action();
    expect(blockedCtx.openModal).not.toHaveBeenCalled();
    expect(blockedCtx.setFocusMode).not.toHaveBeenCalled();

    // When already in focus mode, action exits focus mode and closes palette
    const focusCtx = makeCtx({ isFocusMode: true });
    const focusItems = createCommandItems(focusCtx);
    focusItems.find((i) => i.id === 'action-focus-mode')?.action();
    expect(focusCtx.setFocusMode).toHaveBeenCalledWith(false);
    expect(focusCtx.handleClose).toHaveBeenCalledTimes(1);
  });
});
