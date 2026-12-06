import React, { useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { QueryClientContext } from '@tanstack/react-query';
import { Badge, Modal, TextInput, UnstyledButton } from '@mantine/core';
import { Search } from 'lucide-react';
import { useEngine } from '@/context/EngineContext';
import { useJobStore } from '@/state/useJobStore';
import {
  closeActiveWorkspace,
  useUIStore,
  type PipelineStage,
  type PipelineSubStep,
} from '@/state/useUIStore';
import { OVERLAY_SHADOW } from '@/theme';
import { createCommandItems, type CommandItem } from './commandItems';

export interface CommandPaletteProps {
  isOpen?: boolean | undefined;
  onClose?: (() => void) | undefined;
}

export function CommandPalette({
  isOpen: propOpen,
  onClose: propClose,
}: CommandPaletteProps): React.JSX.Element | null {
  const { client } = useEngine();
  const queryClient = useContext(QueryClientContext);
  const activeModal = useUIStore((s) => s.activeModal);
  const commandPaletteOpen = useUIStore((s) => s.commandPaletteOpen);
  const closeModal = useUIStore((s) => s.closeModal);
  const openModal = useUIStore((s) => s.openModal);
  const setActiveStage = useUIStore((s) => s.setActiveStage);
  const setFocusMode = useUIStore((s) => s.setFocusMode);
  const isFocusMode = useUIStore((s) => s.isFocusMode);
  const isStageUnlocked = useUIStore((s) => s.isStageUnlocked);
  const selectedProject = useUIStore((s) => s.selectedProject);
  const activeStage = useUIStore((s) => s.activeStage);
  const toggleJobDrawer = useJobStore((s) => s.toggleDrawer);
  const [query, setQuery] = useState('');
  const [idx, setIdx] = useState(0);
  const listRef = useRef<HTMLDivElement>(null);
  const isOpen = propOpen ?? (commandPaletteOpen || activeModal === 'command_palette');

  const handleClose = useCallback(() => {
    setQuery('');
    setIdx(0);
    (propClose ?? closeModal)();
  }, [propClose, closeModal]);

  const navigateStage = useCallback(
    (st: PipelineStage, sub?: PipelineSubStep): boolean => {
      const ok = setActiveStage(st, sub);
      if (ok) handleClose();
      return ok;
    },
    [setActiveStage, handleClose],
  );

  const onCloseWorkspace = useCallback(() => {
    void closeActiveWorkspace(client, queryClient);
  }, [client, queryClient]);

  const commands = useMemo(
    () =>
      createCommandItems({
        navigateStage,
        handleClose,
        openModal,
        toggleJobDrawer,
        isFocusMode,
        setFocusMode,
        hasProject: Boolean(selectedProject),
        activeStage,
        onCloseWorkspace,
      }),
    [
      navigateStage,
      handleClose,
      openModal,
      toggleJobDrawer,
      isFocusMode,
      setFocusMode,
      selectedProject,
      activeStage,
      onCloseWorkspace,
    ],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return q ? commands.filter((c) => `${c.title} ${c.subtitle ?? ''} ${c.category}`.toLowerCase().includes(q)) : commands;
  }, [commands, query]);

  const clamped = Math.min(idx, Math.max(0, filtered.length - 1));
  const activeOption = filtered[clamped];
  const isItemDisabled = (cmd: CommandItem): boolean =>
    Boolean(cmd.disabled || (cmd.requiredStage && !isStageUnlocked(cmd.requiredStage)));

  useEffect(() => {
    if (!isOpen) {
      setQuery('');
      setIdx(0);
    }
  }, [isOpen]);

  useEffect(() => {
    if (!isOpen) return;
    const el = listRef.current?.querySelector<HTMLElement>('[data-selected="true"]');
    el?.scrollIntoView?.({ block: 'nearest' });
  }, [clamped, isOpen]);

  if (!isOpen) return null;

  return (
    <Modal.Root
      opened={isOpen}
      onClose={handleClose}
      size="lg"
      padding={0}
      transitionProps={{ duration: 150, timingFunction: 'ease-out' }}
    >
      <Modal.Overlay />
      <Modal.Content aria-label="Command Palette" style={{ boxShadow: OVERLAY_SHADOW }}>
        <Modal.Body style={{ padding: 0 }}>
          <div className="bg-card text-foreground">
            <div className="p-3 border-b border-border">
              <TextInput
                data-autofocus
                role="combobox"
                aria-label="Search commands or stages"
                aria-expanded={isOpen}
                aria-controls="command-palette-listbox"
                aria-autocomplete="list"
                aria-activedescendant={activeOption ? `cmd-opt-${activeOption.id}` : undefined}
                placeholder="Type a command or jump to stage..."
                value={query}
                onChange={(e) => {
                  setQuery(e.currentTarget.value);
                  setIdx(0);
                }}
                leftSection={<Search className="w-4 h-4" />}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowDown') {
                    e.preventDefault();
                    setIdx((i) => Math.min(filtered.length - 1, i + 1));
                  } else if (e.key === 'ArrowUp') {
                    e.preventDefault();
                    setIdx((i) => Math.max(0, i - 1));
                  } else if (e.key === 'Enter' && activeOption && !isItemDisabled(activeOption)) {
                    e.preventDefault();
                    activeOption.action();
                  }
                }}
              />
            </div>
            <div
              ref={listRef}
              id="command-palette-listbox"
              role="listbox"
              aria-label="Command palette results"
              className="max-h-[60vh] overflow-y-auto p-2 space-y-1"
            >
              {filtered.length === 0 ? (
                <div className="py-8 text-center text-xs text-muted-foreground">No matching commands found.</div>
              ) : (
                filtered.map((cmd, i) => {
                  const Icon = cmd.icon;
                  const isSelected = i === clamped;
                  const itemDisabled = isItemDisabled(cmd);
                  return (
                    <UnstyledButton
                      key={cmd.id}
                      id={`cmd-opt-${cmd.id}`}
                      role="option"
                      tabIndex={-1}
                      aria-selected={isSelected}
                      aria-disabled={itemDisabled ? true : undefined}
                      disabled={itemDisabled}
                      data-selected={isSelected}
                      onClick={() => {
                        if (!itemDisabled) cmd.action();
                      }}
                      className={`w-full flex items-center justify-between p-2.5 rounded-lg text-left ${
                        itemDisabled
                          ? 'opacity-50 cursor-not-allowed text-muted-foreground'
                          : isSelected
                            ? 'bg-primary-tint text-foreground'
                            : 'text-muted-foreground hover:bg-muted'
                      }`}
                    >
                      <div className="flex items-center space-x-2.5 min-w-0">
                        <Icon className="w-4 h-4 shrink-0" />
                        <div className="min-w-0">
                          <div className="text-xs font-semibold truncate">{cmd.title}</div>
                          {cmd.subtitle && <div className="text-xs text-muted-foreground truncate">{cmd.subtitle}</div>}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0 ml-2">
                        {itemDisabled && (
                          <Badge size="xs" variant="light" color="gray">
                            Locked
                          </Badge>
                        )}
                        {cmd.shortcut && (
                          <kbd className="px-1.5 py-0.5 rounded bg-card border border-border font-mono text-xs text-primary">
                            {cmd.shortcut}
                          </kbd>
                        )}
                      </div>
                    </UnstyledButton>
                  );
                })
              )}
            </div>
          </div>
        </Modal.Body>
      </Modal.Content>
    </Modal.Root>
  );
}
