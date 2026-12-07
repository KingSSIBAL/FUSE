import { isTauri } from '@tauri-apps/api/core';
import { save } from '@tauri-apps/plugin-dialog';
import { commands } from '../bindings';
import { showToast } from './toast';

interface SqlScanState {
  unclosedSqFrom: number | null;
  unclosedDollarFrom: number | null;
}

const codeAt = (s: string, i: number): number => (i >= 0 && i < s.length ? s.charCodeAt(i) : -1);
const isAlphaOrUnderscore = (c: number): boolean => (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95;
const isWordCode = (c: number): boolean => (c >= 48 && c <= 57) || isAlphaOrUnderscore(c);

function matchDollarTag(s: string, start: number): number | null {
  if (codeAt(s, start) !== 36) return null;
  let i = start + 1;
  if (codeAt(s, i) === 36) return i + 1;
  if (!isAlphaOrUnderscore(codeAt(s, i))) return null;
  i += 1;
  while (i < s.length && isWordCode(codeAt(s, i))) i += 1;
  return codeAt(s, i) === 36 ? i + 1 : null;
}

function lineEndFrom(s: string, start: number): number {
  for (let i = start; i < s.length; i += 1) {
    const c = s.charCodeAt(i);
    if (c === 13 || c === 10) return i;
  }
  return s.length;
}

const ADJACENT_SQL_KEYWORDS = new Set(['as', 'from', 'where', 'and', 'or', 'union', 'in', 'is', 'then', 'else', 'end']);

function isAdjacentSqlKeyword(s: string, start: number): boolean {
  let end = start;
  while (end < s.length && isWordCode(codeAt(s, end))) end += 1;
  return ADJACENT_SQL_KEYWORDS.has(s.slice(start, end).toLowerCase());
}

function scanSingleQuote(s: string, quotePos: number, allowBackslash: boolean, state: SqlScanState): number | null {
  if (state.unclosedSqFrom !== null && quotePos >= state.unclosedSqFrom) return lineEndFrom(s, quotePos + 1);
  let i = quotePos + 1;
  let firstNl: number | null = null;
  while (i < s.length) {
    const c = s.charCodeAt(i);
    if (c === 13 || c === 10) {
      if (firstNl === null) firstNl = i;
      i += 1;
    } else if (c === 92 && allowBackslash) {
      i = Math.min(i + 2, s.length);
    } else if (c === 92 && codeAt(s, i + 1) === 39 && isWordCode(codeAt(s, i + 2))) {
      i += 2;
    } else if (c === 39) {
      if (codeAt(s, i + 1) === 39) i += 2;
      else if (firstNl !== null && isWordCode(codeAt(s, i + 1)) && !isAdjacentSqlKeyword(s, i + 1)) return firstNl;
      else return i + 1;
    } else {
      i += 1;
    }
  }
  state.unclosedSqFrom = quotePos;
  return firstNl ?? s.length;
}

function tryConsumeSqlLiteral(s: string, idx: number, state: SqlScanState): number | null {
  const prev = codeAt(s, idx - 1);
  const c = s.charCodeAt(idx);
  if ((c === 101 || c === 69) && !isWordCode(prev) && codeAt(s, idx + 1) === 39) {
    return scanSingleQuote(s, idx + 1, true, state);
  }
  if ((c === 110 ||
    c === 78 ||
    c === 98 ||
    c === 66 ||
    c === 120 ||
    c === 88) &&
    !isWordCode(prev) &&
    codeAt(
      s,
      idx + 1
    ) === 39) {
    return scanSingleQuote(s, idx + 1, false, state);
  }
  if (c === 39 && !isWordCode(prev)) return scanSingleQuote(s, idx, false, state);
  if (c === 36) {
    const tagEnd = matchDollarTag(s, idx);
    if (tagEnd === null) return null;
    const tag = s.slice(idx, tagEnd);
    if (tag === '$$' &&
      state.unclosedDollarFrom !== null &&
      idx >= state.unclosedDollarFrom)
      return lineEndFrom(
        s,
        tagEnd
      );
    const closeIdx = s.indexOf(tag, tagEnd);
    if (closeIdx !== -1) return closeIdx + tag.length;
    if (tag === '$$') state.unclosedDollarFrom = idx;
    return lineEndFrom(s, tagEnd);
  }
  return null;
}

function scrubSqlStringLiterals(input: string): string {
  const state: SqlScanState = { unclosedSqFrom: null, unclosedDollarFrom: null };
  let out = '';
  let last = 0;
  let idx = 0;
  while (idx < input.length) {
    const end = tryConsumeSqlLiteral(input, idx, state);
    if (end !== null) {
      out += `${input.slice(last, idx)}'?'`;
      idx = end;
      last = end;
      continue;
    }
    idx += 1;
  }
  return out + input.slice(last);
}

const UNC_USERS_RE =
  /(?:\\\\\\\\|[\\/]{2})(?:\?(?:\\\\|[\\/])UNC(?:\\\\|[\\/]))?[^\\/"'\s,;)\]}>:]+(?:(?:\\\\|[\\/])[^\\/"'\s,;)\]}>:]+)?(?:\\\\|[\\/])Users(?:\\\\|[\\/])(?:[^\\/"'\s,;)\]}>:]+(?: [^\\/"'\s,;)\]}>:]+){0,4}(?=[\\/"',;)\]}>:\r\n\t]|$)|[^\\/"'\s,;)\]}>:]+)/gi;

export function scrubDiagnosticText(input: string): string {
  if (!input) return input;
  const redacted = input
    .replace(/\bBearer\s+(?!token\b)[A-Za-z0-9._\-~+/=]+/gi, 'Bearer [REDACTED_TOKEN]')
    .replace(
      /(?:\\"|["'])?\bFUSED_TOKEN(?:\\"|["'])?\s*[:=]\s*(?:\\"(?:[^"\\\r\n]|\\[^"\r\n])*(?:\\")?|"[^"\r\n]*"?|'[^'\r\n]*'?|[^\s,;"')\]}\\]+)/gi,
      'FUSED_TOKEN=[REDACTED_TOKEN]'
    )
    .replace(UNC_USERS_RE, '\\\\<REDACTED_HOST>\\Users\\<REDACTED_USER>')
    .replace(
      /[A-Za-z]:(?:\\\\|\\|\/)Users(?:\\\\|\\|\/)(?:[^\\/"'\s,;)\]}>:]+(?: [^\\/"'\s,;)\]}>:]+){0,4}(?=[\\/"',;)\]}>:\r\n\t]|$)|[^\\/"'\s,;)\]}>:]+)/gi,
      'C:\\Users\\<REDACTED_USER>'
    )
    .replace(/\/(?:Users|home)\/[^\\/"'\s]+/gi, '/Users/<REDACTED_USER>')
    .replace(/\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g, '[REDACTED_EMAIL]')
    .replace(/\b(?:SSN[-_ ]?)?\d{3}-\d{2}-\d{4}\b/gi, '[REDACTED_PII]');
  return scrubSqlStringLiterals(redacted);
}

export async function exportSupportBundle(): Promise<string | null> {
  if (!isTauri()) {
    showToast.info('Support bundle (.zip) export is available in the FUSE Desktop shell.');
    return null;
  }
  try {
    const picked = await save({
      title: 'Export PII-Redacted Support Bundle',
      defaultPath: `fuse-diagnostics-${new Date().toISOString().slice(
        0,
        10
      )}.zip`,
      filters: [{
        name: 'ZIP Archive',
        extensions: ['zip']
      }]
    });
    if (!picked || typeof picked !== 'string') return null;
    const res = await commands.exportDiagnosticsBundle(picked);
    if (res.status === 'error') { showToast.error(`Failed to export support bundle: ${res.error}`); return null; }
    showToast.success(`Exported PII-redacted support bundle to ${res.data}`);
    return res.data;
  } catch (err: unknown) {
    showToast.problem('Failed to export support bundle', err);
    return null;
  }
}
