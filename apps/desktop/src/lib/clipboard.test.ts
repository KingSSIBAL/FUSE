import { afterEach, describe, expect, it, vi } from 'vitest';
import { copyToClipboard, handleGridCopy, sanitizeClipboardSelection } from './clipboard';

const clipboardMocks = vi.hoisted(() => ({
  isTauri: vi.fn<() => boolean>(() => false),
  tauriWriteText: vi.fn<(text: string) => Promise<void>>(async () => undefined),
}));

vi.mock('@tauri-apps/api/core', () => ({ isTauri: () => clipboardMocks.isTauri() }));
vi.mock('@tauri-apps/plugin-clipboard-manager', () => ({
  writeText: (text: string) => clipboardMocks.tauriWriteText(text),
}));

describe('sanitizeClipboardSelection (F-052, F-115)', () => {
  it('neutralizes formula trigger prefixes and leading whitespace/control bypasses', () => {
    const cases: ReadonlyArray<readonly [string, string]> = [
      ['=SUM(A1:A2)', "'=SUM(A1:A2)"],
      ['+CMD()', "'+CMD()"],
      ['-2+3', "'-2+3"],
      ['@SUM(1,2)', "'@SUM(1,2)"],
      ['\r=1+1', "'\r=1+1"],
      [' =SUM(1,2)', "' =SUM(1,2)"],
      ['   +CMD()', "'   +CMD()"],
      ['\u000b=1+1', "'\u000b=1+1"],
      ['\u000c+CMD()', "'\u000c+CMD()"],
      ['\u00a0-1+1', "'\u00a0-1+1"],
      ['\u00a0\u000b\u000c @SUM(A1)', "'\u00a0\u000b\u000c @SUM(A1)"],
      ['\ufeff=HYPERLINK("x")', `'\ufeff=HYPERLINK("x")`],
      ['\u200b+1', "'\u200b+1"],
      ['\u000bplain', "'\u000bplain"],
      ['\u000cplain', "'\u000cplain"],
    ];
    for (const [raw, expected] of cases) {
      expect(sanitizeClipboardSelection(raw)).toBe(expected);
    }
  });

  it('preserves safe cells and handles multi-row tab-separated selections', () => {
    expect(sanitizeClipboardSelection('')).toBe('');
    expect(sanitizeClipboardSelection('plain')).toBe('plain');
    expect(sanitizeClipboardSelection('  safe text')).toBe('  safe text');
    expect(sanitizeClipboardSelection('\u00a0safe text')).toBe('\u00a0safe text');

    const tsv = 'id\t=HDR\t  +SUM(1)\r\n1\t\u00a0=CMD()\t  ok\n2\t\u000b-1\t\u000c@A1';
    expect(sanitizeClipboardSelection(tsv)).toBe("id\t'=HDR\t'  +SUM(1)\n1\t'\u00a0=CMD()\t  ok\n2\t'\u000b-1\t'\u000c@A1");
  });
});

describe('handleGridCopy and copyToClipboard', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    clipboardMocks.isTauri.mockReset().mockReturnValue(false);
    clipboardMocks.tauriWriteText.mockReset().mockResolvedValue(undefined);
  });

  it('intercepts non-empty grid copy events with sanitized text and ignores empty selections', () => {
    const setData = vi.fn<(format: string, data: string) => void>();
    const preventDefault = vi.fn<() => void>();
    const evt = { clipboardData: { setData }, preventDefault };

    expect(handleGridCopy(evt, undefined)).toBe(false);
    expect(handleGridCopy(evt, '')).toBe(false);
    expect(setData).not.toHaveBeenCalled();
    expect(preventDefault).not.toHaveBeenCalled();

    expect(handleGridCopy(evt, 'col\t =1+1\r\nval\t\u00a0+CMD()')).toBe(true);
    expect(setData).toHaveBeenCalledWith('text/plain', "col\t' =1+1\nval\t'\u00a0+CMD()");
    expect(preventDefault).toHaveBeenCalledTimes(1);
  });

  it('copies via Tauri plugin first and falls back to navigator.clipboard', async () => {
    clipboardMocks.isTauri.mockReturnValue(true);
    expect(await copyToClipboard('tauri_ok')).toBe(true);
    expect(clipboardMocks.tauriWriteText).toHaveBeenCalledWith('tauri_ok');

    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    clipboardMocks.tauriWriteText.mockRejectedValueOnce(new Error('tauri failed'));
    const navWrite = vi.fn<(text: string) => Promise<void>>(async () => undefined);
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: navWrite },
    });

    expect(await copyToClipboard('fallback_ok')).toBe(true);
    expect(navWrite).toHaveBeenCalledWith('fallback_ok');
    expect(warnSpy).toHaveBeenCalledTimes(1);

    clipboardMocks.isTauri.mockReturnValue(false);
    navWrite.mockRejectedValueOnce(new Error('denied'));
    expect(await copyToClipboard('fail')).toBe(false);
  });
});
