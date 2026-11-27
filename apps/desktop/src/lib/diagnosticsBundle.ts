import { isTauri } from '@tauri-apps/api/core';
import { save } from '@tauri-apps/plugin-dialog';
import { commands } from '../bindings';
import { showToast } from './toast';

export function scrubDiagnosticText(input: string): string {
  if (!input) return input;
  return input
    .replace(/\bBearer\s+(?!token\b)[A-Za-z0-9._\-~+/=]+/gi, 'Bearer [REDACTED_TOKEN]')
    .replace(/\bFUSED_TOKEN\s*[:=]\s*(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;"']+)/gi, 'FUSED_TOKEN=[REDACTED_TOKEN]')
    .replace(/[A-Za-z]:(?:\\\\|\\|\/)Users(?:\\\\|\\|\/)(?:[^\\/"'\s,;)\]}>:]+(?: [^\\/"'\s,;)\]}>:]+){0,4}(?=[\\/"',;)\]}>:\r\n\t]|$)|[^\\/"'\s,;)\]}>:]+)/gi, 'C:\\Users\\<REDACTED_USER>')
    .replace(/\/(?:Users|home)\/[^\\/"'\s]+/gi, '/Users/<REDACTED_USER>')
    .replace(/\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g, '[REDACTED_EMAIL]')
    .replace(/\b(?:SSN[-_ ]?)?\d{3}-\d{2}-\d{4}\b/gi, '[REDACTED_PII]')
    .replace(/(^|[^A-Za-z0-9])'(?:''|[^'\r\n])*'/g, "$1'?'");
}

export async function exportSupportBundle(): Promise<string | null> {
  if (!isTauri()) { showToast.info('Support bundle (.zip) export is available in the FUSE Desktop shell.'); return null; }
  try {
    const picked = await save({ title: 'Export PII-Redacted Support Bundle', defaultPath: `fuse-diagnostics-${new Date().toISOString().slice(0, 10)}.zip`, filters: [{ name: 'ZIP Archive', extensions: ['zip'] }] });
    if (!picked || typeof picked !== 'string') return null;
    const res = await commands.exportDiagnosticsBundle(picked);
    if (res.status === 'error') { showToast.error(`Failed to export support bundle: ${res.error}`); return null; }
    showToast.success(`Exported PII-redacted support bundle to ${res.data}`);
    return res.data;
  } catch (err: unknown) {
    showToast.error(`Failed to export support bundle: ${err instanceof Error ? err.message : String(err)}`);
    return null;
  }
}
