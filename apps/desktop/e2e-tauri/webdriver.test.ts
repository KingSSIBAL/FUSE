import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { resolveRunnerConfig } from './runner.ts';
import {
  assertOwaspSanitizedCsv,
  assertProblemDetails,
  isTauriAppUrl,
  runAllTauriE2eScenarios,
  type ProcessOps,
  type StagedProcessInfo,
  type TauriE2eContext,
} from './scenarios.ts';
import {
  extractElementId,
  extractSessionId,
  pollUntil,
  W3C_ELEMENT_KEY,
  WebDriverClient,
  WebDriverError,
  WebDriverTransportError,
} from './webdriver.ts';

interface RecordedRequest {
  method: string;
  url: string;
  headers: http.IncomingHttpHeaders;
  body: unknown;
}

type RouteHandler = (
  req: RecordedRequest,
  res: http.ServerResponse,
) => void;

async function startMockServer(handler: RouteHandler): Promise<{
  baseUrl: string;
  port: number;
  requests: RecordedRequest[];
  close: () => Promise<void>;
}> {
  const requests: RecordedRequest[] = [];
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      let body: unknown = null;
      if (raw.length > 0) {
        try {
          body = JSON.parse(raw) as unknown;
        } catch {
          body = raw;
        }
      }
      const recorded: RecordedRequest = {
        method: req.method ?? 'GET',
        url: req.url ?? '/',
        headers: req.headers,
        body,
      };
      requests.push(recorded);
      handler(recorded, res);
    });
  });

  await new Promise<void>((resolve) => {
    server.listen(0, '127.0.0.1', resolve);
  });
  const addr = server.address() as AddressInfo;
  return {
    baseUrl: `http://127.0.0.1:${String(addr.port)}`,
    port: addr.port,
    requests,
    close: () =>
      new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      }),
  };
}

function sendJson(res: http.ServerResponse, status: number, payload: unknown, contentType = 'application/json'): void {
  res.writeHead(status, { 'Content-Type': contentType });
  res.end(JSON.stringify(payload));
}

const activeClosers: Array<() => Promise<void>> = [];
const tempDirs: string[] = [];

afterEach(async () => {
  while (activeClosers.length > 0) {
    const fn = activeClosers.pop();
    if (fn) await fn();
  }
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe('WebDriverClient (W3C HTTP protocol)', () => {
  it('handles status polling, session lifecycle, element actions, scripts, and errors', async () => {
    let statusCalls = 0;
    const srv = await startMockServer((req, res) => {
      if (req.method === 'GET' && req.url === '/status') {
        statusCalls += 1;
        sendJson(res, 200, { value: { ready: statusCalls >= 2, message: statusCalls >= 2 ? 'ok' : 'booting' } });
        return;
      }
      if (req.method === 'POST' && req.url === '/session') {
        sendJson(res, 200, { value: { sessionId: 'sess-001', capabilities: {} } });
        return;
      }
      if (req.method === 'GET' && req.url === '/session/sess-001/url') {
        sendJson(res, 200, { value: 'http://tauri.localhost/' });
        return;
      }
      if (req.method === 'GET' && req.url === '/session/sess-001/title') {
        sendJson(res, 200, { value: 'FUSE Workbench' });
        return;
      }
      if (req.method === 'POST' && req.url === '/session/sess-001/element') {
        const body = req.body as { value?: string };
        if (body.value === '#missing') {
          sendJson(res, 404, { value: { error: 'no such element', message: 'Element #missing not found' } });
          return;
        }
        sendJson(res, 200, { value: { [W3C_ELEMENT_KEY]: 'el-42' } });
        return;
      }
      if (req.method === 'POST' && req.url === '/session/sess-001/element/el-42/click') {
        sendJson(res, 200, { value: null });
        return;
      }
      if (req.method === 'POST' && req.url === '/session/sess-001/element/el-42/value') {
        sendJson(res, 200, { value: null });
        return;
      }
      if (req.method === 'POST' && req.url === '/session/sess-001/execute/sync') {
        sendJson(res, 200, { value: { ok: true, answer: 42 } });
        return;
      }
      if (req.method === 'POST' && req.url === '/session/sess-001/execute/async') {
        sendJson(res, 200, { value: { asyncDone: true } });
        return;
      }
      if (req.method === 'DELETE' && req.url === '/session/sess-001/window') {
        sendJson(res, 200, { value: [] });
        return;
      }
      if (req.method === 'DELETE' && req.url === '/session/sess-001') {
        sendJson(res, 200, { value: null });
        return;
      }
      sendJson(res, 500, { value: { error: 'unknown command', message: `${req.method} ${req.url}` } });
    });
    activeClosers.push(srv.close);

    const client = new WebDriverClient({ baseUrl: `${srv.baseUrl}/` });
    await client.waitForReady(3_000, 20);
    expect(statusCalls).toBe(2);

    const sessionId = await client.createSession({
      application: 'C:\\FUSE\\FUSE.exe',
      args: ['--smoke'],
    });
    expect(sessionId).toBe('sess-001');
    const createReq = srv.requests.find((r) => r.method === 'POST' && r.url === '/session');
    expect(createReq?.body).toEqual({
      capabilities: {
        alwaysMatch: {
          'tauri:options': {
            application: 'C:\\FUSE\\FUSE.exe',
            args: ['--smoke'],
          },
        },
      },
    });

    expect(await client.getUrl(sessionId)).toBe('http://tauri.localhost/');
    expect(await client.getTitle(sessionId)).toBe('FUSE Workbench');

    const elId = await client.findElement(sessionId, 'css selector', '#submit-btn');
    expect(elId).toBe('el-42');
    await client.click(sessionId, elId);
    await client.sendKeys(sessionId, elId, 'abc');

    const sendKeysReq = srv.requests.find((r) => r.url === '/session/sess-001/element/el-42/value');
    expect(sendKeysReq?.body).toEqual({ text: 'abc', value: ['a', 'b', 'c'] });

    const syncRes = await client.executeScript<{ ok: boolean; answer: number }>(sessionId, 'return { ok: true, answer: 42 };');
    expect(syncRes).toEqual({ ok: true, answer: 42 });

    const asyncRes = await client.executeAsyncScript<{ asyncDone: boolean }>(sessionId, 'arguments[0]({ asyncDone: true })');
    expect(asyncRes).toEqual({ asyncDone: true });

    await expect(client.findElement(sessionId, 'css selector', '#missing')).rejects.toThrow(WebDriverError);

    await client.closeWindow(sessionId);
    await client.deleteSession(sessionId);
  });

  it('throws WebDriverTransportError with context when /status hangs past the timeout', async () => {
    const server = http.createServer(() => {
      // Never respond: the fetch hangs until the abort signal fires.
    });
    await new Promise<void>((resolve) => {
      server.listen(0, '127.0.0.1', resolve);
    });
    const addr = server.address() as AddressInfo;
    const baseUrl = `http://127.0.0.1:${String(addr.port)}`;
    try {
      const client = new WebDriverClient({ baseUrl });
      const err = await client.getStatus(300).then(
        () => null,
        (e: unknown) => e,
      );
      expect(err).toBeInstanceOf(WebDriverTransportError);
      const transportErr = err as WebDriverTransportError;
      expect(transportErr.name).toBe('WebDriverTransportError');
      expect(transportErr.method).toBe('GET');
      expect(transportErr.endpointPath).toBe('/status');
      expect(transportErr.timeoutMs).toBe(300);
      expect(transportErr.timedOut).toBe(true);
      expect(transportErr.url).toContain(baseUrl);
      expect(transportErr.message).toContain('GET /status');
      expect(transportErr.message).toContain('timed out after 300ms');
      expect(typeof transportErr.elapsedMs).toBe('number');
    } finally {
      server.closeAllConnections();
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
      });
    }
  });

  it('parses legacy element/session responses and throws on malformed payloads or poll timeout', async () => {
    expect(extractSessionId({ sessionId: 'legacy-1' })).toBe('legacy-1');
    expect(() => extractSessionId({ value: {} })).toThrow(WebDriverError);

    expect(extractElementId({ ELEMENT: 'legacy-el' })).toBe('legacy-el');
    expect(() => extractElementId({})).toThrow(WebDriverError);

    await expect(
      pollUntil(() => Promise.resolve(false), (v) => v, { timeoutMs: 50, intervalMs: 10, description: 'never true' }),
    ).rejects.toThrow(/Timed out after 50ms waiting for never true/);
  });
});

describe('Scenario assertions & runner config', () => {
  it('validates OWASP CSV sanitization and rejects unescaped formulas', () => {
    const safeCsv = [
      'unique_id,first_name,surname,email',
      '1,"\'=CMD|\' /C calc\'!A0","\'+2+3","\'-1+2"',
      '2,"\'@SUM(A1:A2)",Alice,alice@example.org',
    ].join('\n');
    expect(() =>
      assertOwaspSanitizedCsv(safeCsv, ["'=CMD|' /C calc'!A0", "'+2+3", "'-1+2", "'@SUM(A1:A2)"], ['Alice', 'alice@example.org']),
    ).not.toThrow();

    expect(() => assertOwaspSanitizedCsv('', ["'=1"], [])).toThrow(/empty/i);
    expect(() => assertOwaspSanitizedCsv('a,b\n1,=1+1\n', ["'=1+1"], [])).toThrow(/OWASP-escaped/i);
    expect(() => assertOwaspSanitizedCsv("a,b\n1,'=1+1,=2+2\n", ["'=1+1"], [])).toThrow(/unescaped/i);
  });

  it('validates RFC 9457 ProblemDetails responses', () => {
    expect(() =>
      assertProblemDetails(
        {
          status: 422,
          contentType: 'application/problem+json; charset=utf-8',
          text: '{}',
          json: { code: 'INVALID_EXPORT_DESTINATION', detail: 'bad path', remediation: 'use exports/' },
        },
        [400, 403, 422],
        'H-01 probe',
      ),
    ).not.toThrow();

    expect(() =>
      assertProblemDetails(
        { status: 200, contentType: 'application/json', text: '{}', json: {} },
        [400, 403, 422],
        'status check',
      ),
    ).toThrow(/expected status/);
  });

  it('accepts only exact Tauri app origins and rejects spoofed hostnames', () => {
    expect(isTauriAppUrl('http://tauri.localhost/')).toBe(true);
    expect(isTauriAppUrl('https://tauri.localhost/workspace')).toBe(true);
    expect(isTauriAppUrl('tauri://localhost/')).toBe(true);
    expect(isTauriAppUrl('http://tauri.localhost.evil.example/')).toBe(false);
    expect(isTauriAppUrl('https://tauri.localhost@evil.example/')).toBe(false);
    expect(isTauriAppUrl('http://localhost/')).toBe(false);
    expect(isTauriAppUrl('javascript:alert(1)')).toBe(false);
    expect(isTauriAppUrl('')).toBe(false);
  });

  it('resolves runner config and rejects missing required env variables', () => {
    const stageRoot = path.resolve(os.tmpdir(), 'fuse-stage-test');
    const exePath = path.join(stageRoot, 'FUSE.exe');
    const cfg = resolveRunnerConfig({
      TAURI_DRIVER_URL: 'http://127.0.0.1:4455',
      FUSE_E2E_EXE_PATH: exePath,
      FUSED_DATA_DIR: path.join(os.tmpdir(), 'fuse-data'),
      FUSE_LOG_DIR: path.join(os.tmpdir(), 'fuse-logs'),
      WEBVIEW2_USER_DATA_FOLDER: path.join(os.tmpdir(), 'fuse-wv2'),
    });
    expect(cfg.driverUrl).toBe('http://127.0.0.1:4455');
    expect(cfg.stageDir).toBe(stageRoot);
    expect(cfg.resourcesDir).toBe(path.join(stageRoot, 'resources'));

    expect(() => resolveRunnerConfig({})).toThrow(/FUSE_E2E_EXE_PATH/);
    expect(() => resolveRunnerConfig({ FUSE_E2E_EXE_PATH: exePath })).toThrow(/FUSED_DATA_DIR/);
  });
});

describe('runAllTauriE2eScenarios orchestration (mock WebDriver + mock Engine)', () => {
  it('executes all 5 scenarios end-to-end against local mock HTTP servers', async () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'fuse-e2e-tauri-unit-'));
    tempDirs.push(tmpRoot);
    const dataDir = path.join(tmpRoot, 'data');
    const logDir = path.join(tmpRoot, 'logs');
    const stageDir = path.join(tmpRoot, 'stage');
    fs.mkdirSync(dataDir, { recursive: true });
    fs.mkdirSync(logDir, { recursive: true });
    fs.mkdirSync(stageDir, { recursive: true });

    const token = 'a'.repeat(64);
    const sltNonce = 'b'.repeat(32);
    let projectDir = '';
    let persistedSettings = { description: '', seed: 42 };
    let sessionCount = 0;
    let fuseAlive = false;
    let pythonAlive = false;

    const engineSrv = await startMockServer((req, res) => {
      if (req.headers['authorization'] !== `Bearer ${token}`) {
        sendJson(res, 401, { detail: 'unauthorized' });
        return;
      }
      if (req.method === 'GET' && req.url === '/api/v1/projects') {
        sendJson(res, 200, []);
        return;
      }
      if (req.method === 'POST' && req.url === '/api/v1/projects/create') {
        const b = req.body as { path: string };
        projectDir = b.path;
        fs.mkdirSync(path.join(projectDir, 'exports'), { recursive: true });
        sendJson(res, 200, { name: 'e2e_restart_ws', path: projectDir });
        return;
      }
      if (req.method === 'POST' && req.url === '/api/v1/projects/datasets/fake_1000/load') {
        sendJson(res, 200, { status: 'loaded', row_count: 1000, profile_job_ids: ['job-prof-1'] });
        return;
      }
      if (req.method === 'GET' && req.url.startsWith('/api/v1/jobs/')) {
        sendJson(res, 200, { id: req.url.split('/').pop(), status: 'done' });
        return;
      }
      if (req.method === 'PUT' && req.url === '/api/v1/projects/settings') {
        const b = req.body as { description: string; seed: number };
        persistedSettings = { description: b.description, seed: b.seed };
        sendJson(res, 200, persistedSettings);
        return;
      }
      if (req.method === 'GET' && req.url === '/api/v1/tables') {
        sendJson(res, 200, [{ name: 'src_fake_1000', type: 'view', backend: 'duckdb', approx_row_count: 1000 }]);
        return;
      }
      if (req.method === 'POST' && req.url === '/api/v1/projects/close') {
        sendJson(res, 200, { status: 'closed' });
        return;
      }
      if (req.method === 'POST' && req.url === '/api/v1/projects/open') {
        sendJson(res, 200, { name: 'e2e_restart_ws', path: projectDir });
        return;
      }
      if (req.method === 'POST' && req.url === '/api/v1/grid/query') {
        sendJson(res, 200, { table_name: 'src_fake_1000', columns: ['unique_id'], rows: [], total_rows: 1000 });
        return;
      }
      if (req.method === 'GET' && req.url === '/api/v1/projects/config') {
        sendJson(res, 200, persistedSettings);
        return;
      }
      if (req.method === 'POST' && req.url === '/api/v1/sources') {
        sendJson(res, 202, { job_id: 'job-ingest-1', message: 'queued' });
        return;
      }
      if (req.method === 'POST' && req.url === '/api/v1/outputs/export') {
        const b = req.body as { destination_path: string };
        if (b.destination_path.includes('..') || b.destination_path.startsWith('\\\\') || path.isAbsolute(b.destination_path)) {
          sendJson(
            res,
            422,
            {
              code: 'INVALID_EXPORT_DESTINATION',
              detail: 'Export destination confined to project exports/ directory',
              remediation: 'Provide a valid writable export destination path.',
            },
            'application/problem+json',
          );
          return;
        }
        const outCsv = [
          'unique_id,first_name,surname,email',
          '1,"\'=CMD|\' /C calc\'!A0","\'+2+3","\'-1+2"',
          '2,"\'@SUM(A1:A2)",Alice,alice@example.org',
        ].join('\n');
        fs.writeFileSync(path.join(projectDir, b.destination_path), `${outCsv}\n`, 'utf8');
        sendJson(res, 202, { job_id: 'job-export-1', message: 'queued' });
        return;
      }
      if (req.method === 'GET' && req.url.startsWith('/api/v1/review/tool-ticket')) {
        if (req.headers['origin'] === 'https://evil.example') {
          sendJson(res, 403, { detail: 'Disallowed Origin for review tool ticket' });
          return;
        }
        sendJson(res, 200, { ticket_id: 't-1', nonce: sltNonce, url: '/api/v1/review/tool/t-1', expires_in_s: 60 });
        return;
      }
      if (req.method === 'POST' && req.url === '/api/v1/training/run') {
        sendJson(res, 202, { job_id: 'job-train-1', message: 'queued' });
        return;
      }
      sendJson(res, 404, { detail: `unhandled ${req.method} ${req.url}` });
    });
    activeClosers.push(engineSrv.close);

    const wdSrv = await startMockServer((req, res) => {
      if (req.method === 'POST' && req.url === '/session') {
        sessionCount += 1;
        fuseAlive = true;
        pythonAlive = true;
        sendJson(res, 200, { value: { sessionId: `sess-${String(sessionCount)}` } });
        return;
      }
      if (req.method === 'GET' && req.url.endsWith('/title')) {
        sendJson(res, 200, { value: 'FUSE' });
        return;
      }
      if (req.method === 'GET' && req.url.endsWith('/url')) {
        sendJson(res, 200, { value: 'http://tauri.localhost/' });
        return;
      }
      if (req.method === 'POST' && req.url.endsWith('/execute/async')) {
        const b = req.body as { script: string };
        if (b.script.includes('get_engine_endpoint')) {
          sendJson(res, 200, {
            value: {
              ok: true,
              base_url: `${engineSrv.baseUrl}/api/v1`,
              port: engineSrv.port,
              pid: 10_000 + sessionCount,
              token,
            },
          });
          return;
        }
        if (b.script.includes('securitypolicyviolation')) {
          sendJson(res, 200, {
            value: {
              ok: true,
              csp: "default-src 'self'; script-src 'self'; frame-src http://127.0.0.1:*",
              cspViolated: true,
              pwnDefined: false,
            },
          });
          return;
        }
        if (b.script.includes('review/tool-ticket')) {
          sendJson(res, 200, {
            value: {
              ok: true,
              parentOrigin: 'http://tauri.localhost',
              nonce: sltNonce,
              ticketUrl: '/api/v1/review/tool/t-1',
              validColumnsMsg: { type: 'FUSE.columns', nonce: sltNonce, colCount: 5 },
              acceptedForged: 0,
              ignoredForged: 1,
            },
          });
          return;
        }
      }
      if (req.method === 'DELETE' && req.url.endsWith('/window')) {
        fuseAlive = false;
        pythonAlive = false;
        sendJson(res, 200, { value: [] });
        return;
      }
      if (req.method === 'DELETE' && req.url.startsWith('/session/')) {
        fuseAlive = false;
        pythonAlive = false;
        sendJson(res, 200, { value: null });
        return;
      }
      sendJson(res, 404, { value: { error: 'unknown', message: `${req.method} ${req.url}` } });
    });
    activeClosers.push(wdSrv.close);

    const mockOps: ProcessOps = {
      listStagedProcesses: (_dir, names): StagedProcessInfo[] => {
        const list: StagedProcessInfo[] = [];
        if (fuseAlive && names.includes('FUSE')) {
          list.push({ pid: 2000 + sessionCount, name: 'FUSE', path: path.join(stageDir, 'FUSE.exe') });
        }
        if (pythonAlive && names.includes('python')) {
          list.push({ pid: 10_000 + sessionCount, name: 'python', path: path.join(stageDir, 'python', 'python.exe') });
        }
        return list;
      },
      terminateStagedProcesses: () => {
        fuseAlive = false;
        pythonAlive = false;
      },
      spawnSecondInstance: () => Promise.resolve({ exitCode: 0, elapsedMs: 120, timedOut: false }),
    };

    const logs: string[] = [];
    const ctx: TauriE2eContext = {
      client: new WebDriverClient({ baseUrl: wdSrv.baseUrl }),
      exePath: path.join(stageDir, 'FUSE.exe'),
      stageDir,
      dataDir,
      logDir,
      webview2Dir: path.join(tmpRoot, 'wv2'),
      resourcesDir: path.join(stageDir, 'resources'),
      processOps: mockOps,
      logger: (line) => logs.push(line),
    };

    const results = await runAllTauriE2eScenarios(ctx);
    expect(results).toHaveLength(5);
    expect(logs).toHaveLength(11);
    expect(sessionCount).toBe(2);
    expect(fuseAlive).toBe(false);
    expect(pythonAlive).toBe(false);
  });
});
