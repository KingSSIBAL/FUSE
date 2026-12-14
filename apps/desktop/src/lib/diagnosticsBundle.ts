import { isTauri } from '@tauri-apps/api/core';
import { save } from '@tauri-apps/plugin-dialog';
import { commands } from '../bindings';
import { showToast } from './toast';

interface DollarTagIndex {
  positions: Map<string, number[]>;
  cursors: Map<string, number>;
}

interface SqlScanState {
  unclosedSqFrom: number | null;
  dollarIndex: DollarTagIndex | null;
}

const codeAt = (s: string, i: number): number => (i >= 0 && i < s.length ? s.charCodeAt(i) : -1);
const isAlphaOrUnderscore = (c: number): boolean => (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95;
const isWordCode = (c: number): boolean => (c >= 48 && c <= 57) || isAlphaOrUnderscore(c);
const isHorizSpace = (c: number): boolean => c === 32 || c === 9 || c === 11 || c === 12;
const isTypedPrefixCode = (c: number): boolean =>
  c === 101 || c === 69 || c === 110 || c === 78 || c === 98 || c === 66 || c === 120 || c === 88;

const CLOSING_PUNCTUATION_CODES = new Set([44, 41, 93, 125, 59, 43, 124, 58, 46, 61, 33, 60, 62, 45, 47, 42]);
const OPENING_PREV_CODES = new Set([61, 40, 44, 91, 58]);
const ADJACENT_SQL_KEYWORDS = new Set(['as', 'from', 'where', 'and', 'or', 'union', 'in', 'is', 'then', 'else', 'end']);
const SQL_CLOSING_KEYWORDS = new Set([
  ...ADJACENT_SQL_KEYWORDS,
  'on',
  'not',
  'like',
  'ilike',
  'similar',
  'between',
  'intersect',
  'except',
  'order',
  'group',
  'having',
  'limit',
  'offset',
  'join',
  'left',
  'right',
  'inner',
  'outer',
  'cross',
  'full',
  'when',
  'case',
  'set',
  'values',
  'into',
  'returning',
  'using',
  'with',
  'null',
  'true',
  'false',
  'asc',
  'desc',
  'by',
  'for',
  'to',
  'of',
  'at',
  'cast',
  'collate',
  'over',
  'partition',
  'rows',
  'range',
  'groups',
  'filter',
  'within',
  'distinct',
  'all',
  'any',
  'some',
  'exists',
  'nulls',
  'first',
  'last',
  'escape',
]);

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

function firstNewlineBefore(s: string, start: number, limit: number): number | null {
  for (let i = start; i < limit; i += 1) {
    const c = s.charCodeAt(i);
    if (c === 13 || c === 10) return i;
  }
  return null;
}

function readWordLower(s: string, start: number): string {
  let end = start;
  while (end < s.length && isWordCode(codeAt(s, end))) end += 1;
  return s.slice(start, end).toLowerCase();
}

function isAdjacentSqlKeyword(s: string, start: number): boolean {
  return ADJACENT_SQL_KEYWORDS.has(readWordLower(s, start));
}

function isOpeningPosition(s: string, closeStart: number, isSingleQuote: boolean): boolean {
  const prev = codeAt(s, closeStart - 1);
  if (prev === -1 || prev === 10 || prev === 13 || isHorizSpace(prev) || OPENING_PREV_CODES.has(prev)) {
    return true;
  }
  return isSingleQuote && isTypedPrefixCode(prev) && !isWordCode(codeAt(s, closeStart - 2));
}

function isSqlClosingFollower(s: string, closeEnd: number): boolean {
  const c = codeAt(s, closeEnd);
  if (c === -1 || c === 13 || c === 10 || CLOSING_PUNCTUATION_CODES.has(c)) return true;
  if (!isHorizSpace(c)) return false;
  let k = closeEnd + 1;
  while (k < s.length && isHorizSpace(s.charCodeAt(k))) k += 1;
  const next = codeAt(s, k);
  if (next === -1 || next === 13 || next === 10 || CLOSING_PUNCTUATION_CODES.has(next)) return true;
  return isAlphaOrUnderscore(next) && SQL_CLOSING_KEYWORDS.has(readWordLower(s, k));
}

function shouldRejectCrossLineUnclosed(
  s: string,
  closeStart: number,
  closeEnd: number,
  isSingleQuote: boolean,
): boolean {
  if (isWordCode(codeAt(s, closeEnd)) && !isAdjacentSqlKeyword(s, closeEnd)) return true;
  return isOpeningPosition(s, closeStart, isSingleQuote) && !isSqlClosingFollower(s, closeEnd);
}

function isEPrefixBefore(s: string, quotePos: number): boolean {
  const prev = codeAt(s, quotePos - 1);
  return (prev === 101 || prev === 69) && !isWordCode(codeAt(s, quotePos - 2));
}

function countRemainingSingleQuotesOnLine(s: string, closePos: number, lineEnd: number): number {
  let count = 0;
  let allowBs = isEPrefixBefore(s, closePos);
  let j = closePos + 1;
  while (j < lineEnd) {
    const c = s.charCodeAt(j);
    if (c === 92 && allowBs) {
      j += 2;
    } else if (c === 92 && codeAt(s, j + 1) === 39 && isWordCode(codeAt(s, j + 2))) {
      j += 2;
    } else if (c === 39) {
      if (codeAt(s, j + 1) === 39) j += 2;
      else if (
        isWordCode(codeAt(s, j - 1)) &&
        isWordCode(codeAt(s, j + 1)) &&
        !isAdjacentSqlKeyword(s, j + 1)
      ) {
        j += 1;
      } else {
        allowBs = !allowBs && isEPrefixBefore(s, j);
        count += 1;
        j += 1;
      }
    } else {
      j += 1;
    }
  }
  return count;
}

function shouldRejectCrossLineSingleQuote(s: string, closePos: number): boolean {
  const closeEnd = closePos + 1;
  const lineEnd = lineEndFrom(s, closeEnd);
  if (countRemainingSingleQuotesOnLine(s, closePos, lineEnd) % 2 === 1) return true;
  return shouldRejectCrossLineUnclosed(s, closePos, closeEnd, true);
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
      else if (firstNl !== null && shouldRejectCrossLineSingleQuote(s, i)) return firstNl;
      else return i + 1;
    } else {
      i += 1;
    }
  }
  state.unclosedSqFrom = quotePos;
  return firstNl ?? s.length;
}

function buildDollarTagIndex(s: string): DollarTagIndex {
  const positions = new Map<string, number[]>();
  let i = 0;
  while (i < s.length) {
    if (s.charCodeAt(i) === 36) {
      const end = matchDollarTag(s, i);
      if (end !== null) {
        const tag = s.slice(i, end);
        const list = positions.get(tag);
        if (list) list.push(i);
        else positions.set(tag, [i]);
        i = end - 1;
        continue;
      }
    }
    i += 1;
  }
  return { positions, cursors: new Map() };
}

function scanDollarTag(s: string, idx: number, tagEnd: number, state: SqlScanState): number {
  if (state.dollarIndex === null) state.dollarIndex = buildDollarTagIndex(s);
  const tag = s.slice(idx, tagEnd);
  const list = state.dollarIndex.positions.get(tag);
  if (!list) return lineEndFrom(s, tagEnd);
  let cur = state.dollarIndex.cursors.get(tag) ?? 0;
  while (cur < list.length && (list[cur] ?? -1) < tagEnd) cur += 1;
  state.dollarIndex.cursors.set(tag, cur);
  const closePos = list[cur];
  if (closePos === undefined) return lineEndFrom(s, tagEnd);
  const closeEnd = closePos + tag.length;
  const firstNl = firstNewlineBefore(s, tagEnd, closePos);
  if (firstNl === null) return closeEnd;
  const lineEnd = lineEndFrom(s, closeEnd);
  let rem = 0;
  let minNext = closeEnd;
  for (let k = cur + 1; k < list.length; k += 1) {
    const p = list[k];
    if (p === undefined || p >= lineEnd) break;
    if (p >= minNext) {
      rem += 1;
      minNext = p + tag.length;
    }
  }
  if (rem % 2 === 1 || shouldRejectCrossLineUnclosed(s, closePos, closeEnd, false)) return firstNl;
  return closeEnd;
}

function tryConsumeSqlLiteral(s: string, idx: number, state: SqlScanState): number | null {
  const prev = codeAt(s, idx - 1);
  const c = s.charCodeAt(idx);
  if ((c === 101 || c === 69) && !isWordCode(prev) && codeAt(s, idx + 1) === 39) {
    return scanSingleQuote(s, idx + 1, true, state);
  }
  if (
    (c === 110 || c === 78 || c === 98 || c === 66 || c === 120 || c === 88) &&
    !isWordCode(prev) &&
    codeAt(s, idx + 1) === 39
  ) {
    return scanSingleQuote(s, idx + 1, false, state);
  }
  if (c === 39 && !isWordCode(prev)) return scanSingleQuote(s, idx, false, state);
  if (c === 36) {
    const tagEnd = matchDollarTag(s, idx);
    return tagEnd !== null ? scanDollarTag(s, idx, tagEnd, state) : null;
  }
  return null;
}

function scrubSqlStringLiterals(input: string): string {
  const state: SqlScanState = { unclosedSqFrom: null, dollarIndex: null };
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
    .replace(/\bBearer\s+([A-Za-z0-9._\-~+/=]+)/gi, (full, cred: string) =>
      cred.toLowerCase() === 'token' ? full : 'Bearer [REDACTED_TOKEN]',
    )
    .replace(
      /(?:\\"|["'])?\bFUSED_TOKEN(?:\\"|["'])?\s*[:=]\s*(?:\\"(?:[^"\\\r\n]|\\\\\\\\|\\\\\\"|\\\\[^"\\\r\n]|\\[^"\\\r\n])*(?:\\")?|"(?:[^"\\\r\n]|\\[^\r\n])*"?|'(?:[^'\\\r\n]|\\[^\r\n])*'?|[^\s"',;)\]}\\]*)/gi,
      'FUSED_TOKEN=[REDACTED_TOKEN]',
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
