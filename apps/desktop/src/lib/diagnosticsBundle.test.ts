import { describe, it, expect, vi, afterEach } from 'vitest';
import { showToast } from './toast';
import { exportSupportBundle, scrubDiagnosticText } from './diagnosticsBundle';

const tauriDialogMocks = vi.hoisted(() => ({
  isTauri: vi.fn<() => boolean>(() => false),
  save: vi.fn<() => Promise<string | null>>(async () => null),
  exportDiagnosticsBundle: vi.fn<(p: string) => Promise<{ status: 'ok'; data: string } | { status: 'error'; error: string }>>(
    async (p) => ({ status: 'ok', data: p }),
  ),
}));

vi.mock('@tauri-apps/api/core', () => ({ isTauri: () => tauriDialogMocks.isTauri() }));
vi.mock('@tauri-apps/plugin-dialog', () => ({ save: () => tauriDialogMocks.save() }));
vi.mock('../bindings', () => ({
  commands: {
    exportDiagnosticsBundle: (p: string) => tauriDialogMocks.exportDiagnosticsBundle(p),
  },
}));

describe('scrubDiagnosticText parity with diagnostics.rs (P2-A8-01)', () => {
  it('redacts JSON-escaped, quoted, and unquoted FUSED_TOKEN forms while preserving Bearer token prose', () => {
    expect(scrubDiagnosticText('')).toBe('');
    const jsonEscaped = 'env={\\"FUSED_TOKEN\\": \\"sec_json_99\\"} raw=FUSED_TOKEN=\\"tok_esc\\"';
    const scrubbed = scrubDiagnosticText(jsonEscaped);
    expect(scrubbed).not.toContain('sec_json_99');
    expect(scrubbed).not.toContain('tok_esc');
    expect(scrubbed).toContain('FUSED_TOKEN=[REDACTED_TOKEN]');

    const escapedQuoteJson = '{\\"FUSED_TOKEN\\": \\"sec\\\\\\"leak\\"} other=\\"keep\\"';
    const scrubbedEscQuote = scrubDiagnosticText(escapedQuoteJson);
    expect(scrubbedEscQuote).not.toContain('sec');
    expect(scrubbedEscQuote).not.toContain('leak');
    expect(scrubbedEscQuote).toContain('other=\\"keep\\"');

    const escapedBackslashJson = '{\\"FUSED_TOKEN\\": \\"tok\\\\\\\\\\"} other=\\"keep\\"';
    const scrubbedEscBs = scrubDiagnosticText(escapedBackslashJson);
    expect(scrubbedEscBs).not.toContain('tok');
    expect(scrubbedEscBs).toContain('other=\\"keep\\"');

    expect(scrubDiagnosticText('{"FUSED_TOKEN":"plain\\"tok\\""}')).toBe('{FUSED_TOKEN=[REDACTED_TOKEN]}');
    expect(scrubDiagnosticText("FUSED_TOKEN='single\\'tok'")).toBe('FUSED_TOKEN=[REDACTED_TOKEN]');
    expect(scrubDiagnosticText('FUSED_TOKEN=\\"unterminated_tok')).toBe('FUSED_TOKEN=[REDACTED_TOKEN]');
    expect(scrubDiagnosticText('Missing Bearer token header; got Bearer eyJhbGciOiJIUzI1NiJ9')).toBe(
      'Missing Bearer token header; got Bearer [REDACTED_TOKEN]',
    );
    expect(scrubDiagnosticText('Missing Bearer TOKEN header')).toBe('Missing Bearer TOKEN header');
    for (const suffix of ['token.secret', 'token-abc', 'token_123', 'token+1', 'token/a', 'token=1', 'token~x']) {
      expect(scrubDiagnosticText(`Authorization: Bearer ${suffix}`)).toBe('Authorization: Bearer [REDACTED_TOKEN]');
    }
  });

  it('redacts DuckDB E-strings, typed SQL literals, dollar-quoted tags, multi-line strings, and unclosed EOF literals', () => {
    const cases: ReadonlyArray<readonly [string, string]> = [
      ["WHERE a = 'line1\nline2' AND b = 'ok'", "WHERE a = '?' AND b = '?'"],
      ["WHERE a = 'line1\r\nline2'", "WHERE a = '?'"],
      ["x 'unclosed\nKEEP", "x '?'\nKEEP"],
      ["a 'abc\n''\nKEEP", "a '?'\n'?'\nKEEP"],
      ["a 'unclosed\nb 'closed'\nc", "a '?'\nb '?'\nc"],
      ["E'foo\\' bar' end", "'?' end"],
      ["e'a\\'b' end", "'?' end"],
      ["n'v1' N'v2' b'10' B'01' x'ff' X'AA'", "'?' '?' '?' '?' '?' '?'"],
      ["name'foo' don't", "name'foo' don't"],
      ["WHERE n = 'O\\'Brien' AND m = 'O''Brien'", "WHERE n = '?' AND m = '?'"],
      ["'abc'def", "'?'def"],
      ["SELECT 'Alice Secret PII'AS full_name", "SELECT '?'AS full_name"],
      ["SELECT 'secret'FROM users", "SELECT '?'FROM users"],
      ["WHERE a = 'line1\nline2'AS full_name", "WHERE a = '?'AS full_name"],
      ["WHERE name = 'AliceSecret\nINFO: don't fail", "WHERE name = '?'\nINFO: don't fail"],
      ["SELECT E'secret\\'s'AS alias", "SELECT '?'AS alias"],
      ["SELECT ''AS empty", "SELECT '?'AS empty"],
      ['SELECT $$s1$$, $a_1$s2$a_1$, $_x$s3$_x$, $1$123$1$', "SELECT '?', '?', '?', $1$123$1$"],
      ['SELECT $abc', 'SELECT $abc'],
      ['a $$unclosed\nb $$closed$$ c', "a '?'\nb '?' c"],
      ['a $$unclosed\nb $$ secret PII', "a '?'\nb '?'"],
      ["a 'unclosed\nb ' secret PII'", "a '?'\nb '?'"],
      ["a 'unclosed\nb 'AS secret'", "a '?'\nb '?'"],
      ["a 'unclosed\nb 'also_unclosed", "a '?'\nb '?'"],
      ["a 'unclosed\nb 'secret PII' c 'unclosed2", "a '?'\nb '?' c '?'"],
      ["a 'unclosed\nb ' secret PII' c 'unclosed2", "a '?'\nb '?' c '?'"],
      ['a $$unclosed\nb $$secret PII$$ c $$unclosed2', "a '?'\nb '?' c '?'"],
      ["a 'unclosed\nINFO: 'secret PII' and users' data", "a '?'\nINFO: '?' and users' data"],
      ["a 'unclosed\nINFO: don't touch 'secret'", "a '?'\nINFO: don't touch '?'"],
      ["WHERE x = 'line1\n' AND y = 1", "WHERE x = '?' AND y = 1"],
      ['a $$unclosed\r\nb $tag$x', "a '?'\r\nb '?'"],
      ['a $tag$unclosed\nKEEP', "a '?'\nKEEP"],
      ['SELECT $foo$secret$a$foo$, keep_col', "SELECT '?', keep_col"],
      ['SELECT $$$secret$$, keep_col', "SELECT '?', keep_col"],
      ['a $$unclosed\nb $$$$ c', "a '?'\nb '?' c"],
      ["a E'unclosed\nb ' AND secret\\' AND x = 'ok'", "a '?'\nb '?' AND x = '?'"],
      ["a 'unclosed\nb 'secret'AS alias", "a '?'\nb '?'AS alias"],
    ];
    for (const [raw, expected] of cases) {
      expect(scrubDiagnosticText(raw)).toBe(expected);
    }
  });

  it('scrubs thousands of distinct unclosed $tag$ tokens in linear O(N) time (F-036)', () => {
    const count = 4000;
    const lines = Array.from({ length: count }, (_, i) => `$t${String(i)}$secret_pii_${String(i)}`);
    const payload = lines.join('\n');
    const t0 = performance.now();
    const out = scrubDiagnosticText(payload);
    const elapsedMs = performance.now() - t0;
    expect(elapsedMs).toBeLessThan(1000);
    expect(out).not.toContain('secret_pii_');
    expect(out.split('\n')).toHaveLength(count);
  });

  it('redacts UNC user paths including admin shares and JSON-escaped variants idempotently (F-054)', () => {
    const uncCases = [
      String.raw`\\fileserver\Users\AliceSmith\Documents\secret.csv`,
      String.raw`\\\\fileserver\\Users\\AliceSmith\\Documents\\secret.csv`,
      '//fileserver/Users/AliceSmith/Documents/secret.csv',
      String.raw`\\fileserver\c$\Users\Alice Smith\secret.csv`,
      String.raw`\\?\UNC\fileserver\Users\AliceSmith\secret.csv`,
    ];
    for (const raw of uncCases) {
      const scrubbed = scrubDiagnosticText(raw);
      expect(scrubbed).not.toContain('fileserver');
      expect(scrubbed).not.toContain('AliceSmith');
      expect(scrubbed).not.toContain('Alice Smith');
      expect(scrubbed).toContain('<REDACTED_USER>');
      expect(scrubDiagnosticText(scrubbed)).toBe(scrubbed);
    }
  });
});

describe('exportSupportBundle shell and error branches', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    tauriDialogMocks.isTauri.mockReset().mockReturnValue(false);
    tauriDialogMocks.save.mockReset().mockResolvedValue(null);
    tauriDialogMocks.exportDiagnosticsBundle.mockReset().mockImplementation(async (p) => ({ status: 'ok', data: p }));
  });

  it('informs browser mode, handles cancelled save dialog, and reports export success or error', async () => {
    const infoSpy = vi.spyOn(showToast, 'info').mockReturnValue('i');
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('s');
    const errSpy = vi.spyOn(showToast, 'error').mockReturnValue('e');

    expect(await exportSupportBundle()).toBeNull();
    expect(infoSpy).toHaveBeenCalledWith(expect.stringContaining('FUSE Desktop shell'));

    tauriDialogMocks.isTauri.mockReturnValue(true);
    tauriDialogMocks.save.mockResolvedValueOnce(null);
    expect(await exportSupportBundle()).toBeNull();

    tauriDialogMocks.save.mockResolvedValueOnce('C:/tmp/bundle.zip');
    expect(await exportSupportBundle()).toBe('C:/tmp/bundle.zip');
    expect(okSpy).toHaveBeenCalledWith('Exported PII-redacted support bundle to C:/tmp/bundle.zip');

    tauriDialogMocks.save.mockResolvedValueOnce('C:/tmp/fail.zip');
    tauriDialogMocks.exportDiagnosticsBundle.mockResolvedValueOnce({ status: 'error', error: 'disk full' });
    expect(await exportSupportBundle()).toBeNull();
    expect(errSpy).toHaveBeenCalledWith('Failed to export support bundle: disk full');
  });
});
