import { isTauri } from '@tauri-apps/api/core';

export async function copyToClipboard(text: string): Promise<boolean> {
  const safe = typeof text === 'string' ? text : '';
  if (isTauri()) {
    try {
      const { writeText } = await import('@tauri-apps/plugin-clipboard-manager');
      await writeText(safe);
      return true;
    }
    catch (err) { console.warn('[clipboard] Tauri writeText failed:', err); }
  }
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    try { await navigator.clipboard.writeText(safe); return true; }
    catch (err) { console.warn('[clipboard] navigator.clipboard failed:', err); }
  }
  return false;
}

const FORMULA_INJECTION_RE = /^(?:[=+\-@\t\r\v\f]|[\s\u200b]*[=+\-@])/;

export function sanitizeClipboardSelection(selection: string): string {
  return selection
    .split(/\r?\n/)
    .map((line) =>
      line
        .split('\t')
        .map((cell) => (FORMULA_INJECTION_RE.test(cell) ? `'${cell}` : cell))
        .join('\t'),
    )
    .join('\n');
}

export function handleGridCopy(
  e: {
    clipboardData: { setData: (format: string, data: string) => void };
    preventDefault: () => void
  },
  selection: string |
    undefined
): boolean {
  if (!selection) return false;
  e.clipboardData.setData('text/plain', sanitizeClipboardSelection(selection));
  e.preventDefault();
  return true;
}
