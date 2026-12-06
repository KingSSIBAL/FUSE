import { useWindowEvent } from '@mantine/hooks';
import { useUIStore, type PipelineStage } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';

export const STAGE_HOTKEYS: Record<string, PipelineStage> = {
  '0': 'projects',
  '1': 'ingest',
  '2': 'matching',
  '3': 'review',
  '4': 'outputs',
  '5': 'outputs'
};
const isEditable = (el: EventTarget |
  null): boolean => el instanceof HTMLElement &&
  ([
    'INPUT',
    'TEXTAREA',
    'SELECT'
  ].includes(el.tagName) ||
    el.isContentEditable);

export function useGlobalHotkeys(): void {
  useWindowEvent('keydown', (e: KeyboardEvent) => {
    if (e.defaultPrevented || typeof e.key !== 'string') return;
    const ui = useUIStore.getState(),
      jobs = useJobStore.getState(),
      mod = e.ctrlKey ||
        e.metaKey,
      key = e.key.toLowerCase();
    if (e.key === 'Escape') {
      if (ui.activeModal) { e.preventDefault(); ui.closeModal(); }
      else if (jobs.isDrawerOpen) { e.preventDefault(); jobs.setDrawerOpen(false); }
      else if (ui.isFocusMode) { e.preventDefault(); ui.setFocusMode(false); }
      return;
    }
    if (mod &&
      !e.altKey &&
      key === 's') {
      e.preventDefault();
      window.dispatchEvent(new CustomEvent(
        'fuse:save-active',
        { cancelable: true }
      ));
      return;
    }
    if (isEditable(e.target)) return;
    if (e.key === 'F1') { e.preventDefault(); ui.openModal('shortcuts', { isContextHelp: true }); return; }
    if (!mod && !e.altKey && e.key === '?') { e.preventDefault(); ui.openModal('shortcuts'); return; }
    if (mod && !e.altKey && key === 'k') { e.preventDefault(); ui.openModal('command_palette'); return; }
    if (mod && !e.altKey && (key === 'j' || key === 'b')) { e.preventDefault(); jobs.toggleDrawer(); return; }
    if (((mod && !e.altKey) || (e.altKey && !mod)) && !e.shiftKey) {
      const codeDigit = typeof e.code === 'string' ? e.code.replace(/^(Digit|Numpad)/, '') : '';
      const stage = STAGE_HOTKEYS[e.key] ?? STAGE_HOTKEYS[codeDigit];
      if (stage && !ui.activeModal) { e.preventDefault(); ui.setActiveStage(stage); }
    }
  });
}
