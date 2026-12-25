/**
 * Real-Tauri WebView2 E2E scenarios running against live `FUSE.exe` + Python sidecar.
 *
 * Scenarios:
 *  1. Workspace create, `fake_1000` preset ingest, and reopen across full app restart
 *  2. Native export write + H-01 path confinement & M-01 OWASP formula sanitization
 *  3. SLT iframe `postMessage` round-trip (`FUSE_PARENT_ORIGIN` + 128-bit `nonce`) & W3C CSP Level 3 blocking
 *  4. `tauri-plugin-single-instance` second-launch focus handoff & `CloseRequested` cancel-and-drain guard
 *  5. Zero orphan `python.exe` / `FUSE.exe` processes after exit
 */

import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { delay, pollUntil, type WebDriverClient } from './webdriver.ts';

export interface EngineEndpoint {
  base_url: string;
  port: number;
  pid: number;
  token: string;
}

export interface StagedProcessInfo {
  pid: number;
  name: string;
  path: string;
}

export interface SecondInstanceResult {
  exitCode: number | null;
  elapsedMs: number;
  timedOut: boolean;
}

export interface ProcessOps {
  listStagedProcesses: (stageDir: string, names: readonly string[]) => StagedProcessInfo[];
  terminateStagedProcesses: (stageDir: string, names: readonly string[]) => void;
  spawnSecondInstance: (ctx: TauriE2eContext, timeoutMs: number) => Promise<SecondInstanceResult>;
}

export interface TauriE2eContext {
  client: WebDriverClient;
  exePath: string;
  stageDir: string;
  dataDir: string;
  logDir: string;
  webview2Dir: string;
  resourcesDir: string;
  processOps?: ProcessOps | undefined;
  logger?: ((line: string) => void) | undefined;
}

export interface EngineResponse {
  status: number;
  contentType: string;
  text: string;
  json: unknown;
}

export interface ScenarioResult {
  name: string;
  durationMs: number;
  detail: string;
}

interface WorkspaceState {
  sessionId: string;
  endpoint: EngineEndpoint;
  projectDir: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function assertCondition(condition: boolean, message: string): asserts condition {
  if (!condition) {
    throw new Error(message);
  }
}

function normalizeDirPrefix(rootDir: string): string {
  return path.resolve(rootDir).replace(/[\\/]+$/, '') + path.sep;
}

export function runPowerShell(command: string): string {
  const res = spawnSync(
    'powershell.exe',
    ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command', command],
    { encoding: 'utf8', windowsHide: true, timeout: 10_000 },
  );
  return res.stdout ?? '';
}

export function listStagedProcessesWindows(stageDir: string, names: readonly string[]): StagedProcessInfo[] {
  const prefix = normalizeDirPrefix(stageDir).replace(/'/g, "''");
  const nameLiterals = names.map((n) => `'${n.replace(/'/g, "''")}'`).join(',');
  const ps = [
    `$prefix = '${prefix}';`,
    `$items = @(Get-Process -Name @(${nameLiterals}) -ErrorAction SilentlyContinue |`,
    `  Where-Object { $_.Path -and $_.Path.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase) } |`,
    `  ForEach-Object { [PSCustomObject]@{ pid = $_.Id; name = $_.ProcessName; path = $_.Path } });`,
    'if ($items.Count -eq 0) { "[]" } else { ConvertTo-Json -InputObject @($items) -Compress }',
  ].join(' ');
  const out = runPowerShell(ps).trim();
  if (!out) {
    return [];
  }
  try {
    const parsed = JSON.parse(out) as unknown;
    const arr = Array.isArray(parsed) ? parsed : isRecord(parsed) ? [parsed] : [];
    const results: StagedProcessInfo[] = [];
    for (const entry of arr) {
      if (
        isRecord(entry) &&
        typeof entry['pid'] === 'number' &&
        typeof entry['name'] === 'string' &&
        typeof entry['path'] === 'string'
      ) {
        results.push({ pid: entry['pid'], name: entry['name'], path: entry['path'] });
      }
    }
    return results;
  } catch {
    return [];
  }
}

export function terminateStagedProcessesWindows(stageDir: string, names: readonly string[]): void {
  const prefix = normalizeDirPrefix(stageDir).replace(/'/g, "''");
  const nameLiterals = names.map((n) => `'${n.replace(/'/g, "''")}'`).join(',');
  const ps = [
    `$prefix = '${prefix}';`,
    `Get-Process -Name @(${nameLiterals}) -ErrorAction SilentlyContinue |`,
    `  Where-Object { $_.Path -and $_.Path.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase) } |`,
    '  Stop-Process -Force -ErrorAction SilentlyContinue',
  ].join(' ');
  runPowerShell(ps);
}

export function spawnSecondInstanceWindows(
  ctx: TauriE2eContext,
  timeoutMs: number,
): Promise<SecondInstanceResult> {
  return new Promise((resolve, reject) => {
    const start = Date.now();
    const child = spawn(ctx.exePath, [], {
      cwd: ctx.stageDir,
      windowsHide: true,
      stdio: 'ignore',
      env: {
        ...process.env,
        FUSE_LOG_DIR: ctx.logDir,
        FUSED_DATA_DIR: ctx.dataDir,
        WEBVIEW2_USER_DATA_FOLDER: ctx.webview2Dir,
        FUSE_RESOURCES_DIR: ctx.resourcesDir,
        FUSE_NONINTERACTIVE: '1',
        CI: '1',
      },
    });
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      try {
        child.kill();
      } catch {
        // Best-effort cleanup when single-instance handoff hangs.
      }
      resolve({ exitCode: null, elapsedMs: Date.now() - start, timedOut: true });
    }, timeoutMs);

    child.once('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(err);
    });
    child.once('exit', (code) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve({ exitCode: code, elapsedMs: Date.now() - start, timedOut: false });
    });
  });
}

export const defaultProcessOps: ProcessOps = {
  listStagedProcesses: listStagedProcessesWindows,
  terminateStagedProcesses: terminateStagedProcessesWindows,
  spawnSecondInstance: spawnSecondInstanceWindows,
};

export async function engineFetch(
  endpoint: EngineEndpoint,
  method: 'GET' | 'POST' | 'PUT' | 'DELETE',
  apiPath: string,
  body?: unknown,
  extraHeaders?: Readonly<Record<string, string>>,
): Promise<EngineResponse> {
  const headers: Record<string, string> = {
    Authorization: `Bearer ${endpoint.token}`,
    ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
    ...(extraHeaders ?? {}),
  };
  const init: RequestInit = {
    method,
    headers,
    signal: AbortSignal.timeout(30_000),
  };
  if (body !== undefined) {
    init.body = JSON.stringify(body);
  }
  const res = await fetch(`${endpoint.base_url}${apiPath}`, init);
  const text = await res.text();
  let json: unknown = null;
  if (text.length > 0) {
    try {
      json = JSON.parse(text) as unknown;
    } catch {
      json = null;
    }
  }
  return {
    status: res.status,
    contentType: res.headers.get('content-type') ?? '',
    text,
    json,
  };
}

export function assertProblemDetails(
  res: EngineResponse,
  allowedStatuses: readonly number[],
  label: string,
): void {
  assertCondition(
    allowedStatuses.includes(res.status),
    `${label}: expected status in [${allowedStatuses.join(', ')}], got ${String(res.status)} (${res.text})`,
  );
  assertCondition(
    res.contentType.toLowerCase().includes('application/problem+json'),
    `${label}: expected application/problem+json content-type, got '${res.contentType}'`,
  );
  assertCondition(isRecord(res.json), `${label}: expected JSON ProblemDetails object`);
  const detail = res.json['detail'];
  const remediation = res.json['remediation'];
  assertCondition(typeof detail === 'string' && detail.length > 0, `${label}: missing ProblemDetails.detail`);
  assertCondition(
    typeof remediation === 'string' && remediation.length > 0,
    `${label}: missing ProblemDetails.remediation`,
  );
}

export function assertOwaspSanitizedCsv(
  csvText: string,
  expectedEscapedCells: readonly string[],
  expectedBenignCells: readonly string[],
): void {
  assertCondition(csvText.trim().length > 0, 'Exported CSV is empty');
  for (const escaped of expectedEscapedCells) {
    assertCondition(
      csvText.includes(escaped),
      `Expected OWASP-escaped cell '${escaped}' in exported CSV:\n${csvText}`,
    );
  }
  const unescapedFormulaPattern = /(?:^|,|\r?\n)"?[=+\-@]/m;
  assertCondition(
    !unescapedFormulaPattern.test(csvText),
    `Found unescaped leading formula character in exported CSV:\n${csvText}`,
  );
  for (const benign of expectedBenignCells) {
    assertCondition(
      csvText.includes(benign) && !csvText.includes(`'${benign}`),
      `Expected benign cell '${benign}' to remain unprefixed in exported CSV`,
    );
  }
}

export async function fetchEngineEndpoint(client: WebDriverClient, sessionId: string): Promise<EngineEndpoint> {
  const script = [
    'const done = arguments[arguments.length - 1];',
    '(async () => {',
    '  const deadline = Date.now() + 20000;',
    '  while (Date.now() < deadline) {',
    '    const hasIpc = Boolean(window.__TAURI_INTERNALS__ && typeof window.__TAURI_INTERNALS__.invoke === "function");',
    '    const root = document.querySelector("#root");',
    '    if (hasIpc && root && root.childElementCount > 0) break;',
    '    await new Promise((r) => setTimeout(r, 100));',
    '  }',
    '  if (!window.__TAURI_INTERNALS__ || typeof window.__TAURI_INTERNALS__.invoke !== "function") {',
    '    done({ ok: false, error: "__TAURI_INTERNALS__.invoke unavailable" });',
    '    return;',
    '  }',
    '  const ep = await window.__TAURI_INTERNALS__.invoke("get_engine_endpoint");',
    '  done({ ok: true, base_url: ep.base_url || "", port: ep.port, pid: ep.pid, token: ep.token || "" });',
    '})().catch((err) => done({ ok: false, error: String(err) }));',
  ].join('\n');

  const raw = await client.executeAsyncScript<unknown>(sessionId, script, [], 30_000);
  assertCondition(isRecord(raw) && raw['ok'] === true, `get_engine_endpoint IPC failed: ${JSON.stringify(raw)}`);
  const port = raw['port'];
  const pid = raw['pid'];
  const token = raw['token'];
  const baseUrlRaw = raw['base_url'];
  assertCondition(typeof port === 'number' && port > 0, `Invalid sidecar port: ${String(port)}`);
  assertCondition(typeof pid === 'number' && pid > 0, `Invalid sidecar pid: ${String(pid)}`);
  assertCondition(
    typeof token === 'string' && /^[0-9a-f]{64}$/.test(token),
    `Invalid 64-hex sidecar token (len=${typeof token === 'string' ? String(token.length) : 'non-string'})`,
  );
  const baseUrl =
    typeof baseUrlRaw === 'string' && baseUrlRaw.length > 0 ? baseUrlRaw.replace(/\/+$/, '') : `http://127.0.0.1:${String(port)}/api/v1`;
  return { base_url: baseUrl, port, pid, token };
}

async function waitForAppPageReady(client: WebDriverClient, sessionId: string, timeoutMs = 20_000): Promise<void> {
  await pollUntil(
    async () => ({ title: await client.getTitle(sessionId), url: await client.getUrl(sessionId) }),
    ({ title, url }) => /FUSE/i.test(title) && isTauriAppUrl(url),
    { timeoutMs, intervalMs: 150, description: 'WebView2 Tauri app page (title + URL)' },
  );
}

export async function waitForEngineReady(endpoint: EngineEndpoint, timeoutMs = 20_000): Promise<void> {
  await pollUntil(
    () => engineFetch(endpoint, 'GET', '/projects'),
    (res) => res.status === 200,
    { timeoutMs, intervalMs: 150, description: `engine warmup readiness at ${endpoint.base_url}` },
  );
}

export async function waitForJobTerminal(
  endpoint: EngineEndpoint,
  jobId: string,
  timeoutMs = 45_000,
): Promise<Record<string, unknown>> {
  const finalRes = await pollUntil(
    () => engineFetch(endpoint, 'GET', `/jobs/${encodeURIComponent(jobId)}`),
    (res) => {
      if (res.status !== 200 || !isRecord(res.json)) return false;
      const st = res.json['status'];
      return st === 'done' || st === 'completed' || st === 'failed' || st === 'cancelled';
    },
    { timeoutMs, intervalMs: 150, description: `job ${jobId} terminal status` },
  );
  assertCondition(isRecord(finalRes.json), `Job ${jobId} returned non-object payload`);
  return finalRes.json;
}

async function waitForStagedExit(
  ops: ProcessOps,
  stageDir: string,
  names: readonly string[],
  timeoutMs: number,
): Promise<StagedProcessInfo[]> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() <= deadline) {
    const procs = ops.listStagedProcesses(stageDir, names);
    if (procs.length === 0) {
      return [];
    }
    await delay(100);
  }
  return ops.listStagedProcesses(stageDir, names);
}

export function isTauriAppUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.hostname === 'tauri.localhost';
    }
    return parsed.protocol === 'tauri:' && parsed.hostname === 'localhost';
  } catch {
    return false;
  }
}

/**
 * Scenario 1: Workspace create, `fake_1000` preset ingest, and reopen across full app restart.
 */
export async function runScenarioWorkspaceCreateIngestRestart(
  ctx: TauriE2eContext,
): Promise<{ result: ScenarioResult; state: WorkspaceState }> {
  const start = Date.now();
  const log = ctx.logger ?? ((line: string) => console.log(line));
  const ops = ctx.processOps ?? defaultProcessOps;
  const projectDir = path.join(ctx.dataDir, 'projects', 'e2e_restart_ws');

  // Session 1: Create workspace, ingest fake_1000 preset, persist custom config
  log('[E2E] Scenario 1: creating WebDriver session 1...');
  const session1 = await ctx.client.createSession({ application: ctx.exePath });
  log(`[E2E] Scenario 1: session 1 created (${session1})`);
  let firstPid: number;
  try {
    await waitForAppPageReady(ctx.client, session1);

    log('[E2E] Scenario 1: fetching engine endpoint 1...');
    const ep1 = await fetchEngineEndpoint(ctx.client, session1);
    log(`[E2E] Scenario 1: engine endpoint 1 ready (port=${String(ep1.port)}, pid=${String(ep1.pid)})`);
    firstPid = ep1.pid;
    await waitForEngineReady(ep1);

    const createRes = await engineFetch(ep1, 'POST', '/projects/create', {
      name: 'e2e_restart_ws',
      path: projectDir,
    });
    assertCondition(
      createRes.status === 200 || createRes.status === 201,
      `POST /projects/create failed (${String(createRes.status)}): ${createRes.text}`,
    );

    const loadRes = await engineFetch(ep1, 'POST', '/projects/datasets/fake_1000/load', {
      create_or_switch: false,
    });
    assertCondition(
      loadRes.status === 200 && isRecord(loadRes.json),
      `POST /projects/datasets/fake_1000/load failed (${String(loadRes.status)}): ${loadRes.text}`,
    );
    assertCondition(
      loadRes.json['row_count'] === 1000,
      `Expected fake_1000 row_count=1000, got ${String(loadRes.json['row_count'])}`,
    );

    const profileJobIds = Array.isArray(loadRes.json['profile_job_ids']) ? loadRes.json['profile_job_ids'] : [];
    for (const jid of profileJobIds) {
      if (typeof jid === 'string' && jid.length > 0) {
        const job = await waitForJobTerminal(ep1, jid);
        assertCondition(
          job['status'] === 'done' || job['status'] === 'completed',
          `Preset profile job ${jid} did not succeed: ${JSON.stringify(job)}`,
        );
      }
    }

    const settingsRes = await engineFetch(ep1, 'PUT', '/projects/settings', {
      description: 'tauri-e2e-restart-canary',
      seed: 1337,
    });
    assertCondition(
      settingsRes.status === 200,
      `PUT /projects/settings failed (${String(settingsRes.status)}): ${settingsRes.text}`,
    );

    const tablesRes1 = await engineFetch(ep1, 'GET', '/tables');
    assertCondition(tablesRes1.status === 200 && Array.isArray(tablesRes1.json), 'GET /tables failed in session 1');
    const fakeTable1: unknown = (tablesRes1.json as readonly unknown[]).find(
      (t) => isRecord(t) && t['name'] === 'src_fake_1000',
    );
    assertCondition(
      isRecord(fakeTable1) && fakeTable1['approx_row_count'] === 1000,
      `Expected src_fake_1000 with 1000 rows in session 1, got ${JSON.stringify(tablesRes1.json)}`,
    );

    const closeProjRes = await engineFetch(ep1, 'POST', '/projects/close');
    assertCondition(closeProjRes.status === 200, `POST /projects/close failed (${String(closeProjRes.status)})`);
  } finally {
    try {
      await ctx.client.closeWindow(session1);
    } catch {
      // Window may already be closing.
    }
    try {
      await ctx.client.deleteSession(session1);
    } catch {
      // Session already closed with window.
    }
  }

  // Wait for Session 1 FUSE.exe + python.exe to exit completely before relaunching
  const lingering = await waitForStagedExit(ops, ctx.stageDir, ['FUSE', 'python'], 5_000);
  if (lingering.length > 0) {
    ops.terminateStagedProcesses(ctx.stageDir, ['FUSE', 'python']);
    const afterKill = await waitForStagedExit(ops, ctx.stageDir, ['FUSE', 'python'], 3_000);
    assertCondition(afterKill.length === 0, `Session 1 processes did not exit before restart: ${JSON.stringify(afterKill)}`);
  }

  // Session 2: Full cold restart on the same FUSED_DATA_DIR and reopen persisted workspace
  log('[E2E] Scenario 1: creating WebDriver session 2 (cold restart)...');
  const session2 = await ctx.client.createSession({ application: ctx.exePath });
  log(`[E2E] Scenario 1: session 2 created (${session2})`);
  await waitForAppPageReady(ctx.client, session2);
  const ep2 = await fetchEngineEndpoint(ctx.client, session2);
  assertCondition(
    ep2.pid !== firstPid,
    `Expected fresh sidecar PID across full app restart, got identical PID ${String(ep2.pid)}`,
  );
  await waitForEngineReady(ep2);

  const openRes = await engineFetch(ep2, 'POST', '/projects/open', { path: projectDir });
  assertCondition(
    openRes.status === 200,
    `POST /projects/open failed after restart (${String(openRes.status)}): ${openRes.text}`,
  );

  const tablesRes2 = await engineFetch(ep2, 'GET', '/tables');
  assertCondition(tablesRes2.status === 200 && Array.isArray(tablesRes2.json), 'GET /tables failed after restart');
  const fakeTable2: unknown = (tablesRes2.json as readonly unknown[]).find(
    (t) => isRecord(t) && t['name'] === 'src_fake_1000',
  );
  assertCondition(
    isRecord(fakeTable2) && fakeTable2['approx_row_count'] === 1000,
    `Expected persisted src_fake_1000 (1000 rows) after restart, got ${JSON.stringify(tablesRes2.json)}`,
  );

  const gridRes = await engineFetch(ep2, 'POST', '/grid/query', {
    table_name: 'src_fake_1000',
    offset: 0,
    limit: 10,
  });
  assertCondition(
    gridRes.status === 200 && isRecord(gridRes.json) && gridRes.json['total_rows'] === 1000,
    `Expected grid query total_rows=1000 after restart, got ${gridRes.text}`,
  );

  const cfgRes = await engineFetch(ep2, 'GET', '/projects/config');
  assertCondition(
    cfgRes.status === 200 &&
      isRecord(cfgRes.json) &&
      cfgRes.json['description'] === 'tauri-e2e-restart-canary' &&
      cfgRes.json['seed'] === 1337,
    `Expected persisted config after restart, got ${cfgRes.text}`,
  );

  return {
    state: { sessionId: session2, endpoint: ep2, projectDir },
    result: {
      name: '1. Workspace create, fake_1000 ingest, and reopen across full app restart',
      durationMs: Date.now() - start,
      detail: `pid ${String(firstPid)} -> ${String(ep2.pid)}, 1000 rows + config survived restart`,
    },
  };
}

/**
 * Scenario 2: Native export write + H-01 path confinement & M-01 OWASP formula sanitization.
 */
export async function runScenarioExportConfinementAndOwasp(
  ctx: TauriE2eContext,
  state: WorkspaceState,
): Promise<ScenarioResult> {
  const start = Date.now();
  const csvInputPath = path.join(ctx.dataDir, 'owasp_formula_probe.csv');
  const formulaCsv = [
    'unique_id,first_name,surname,email',
    '1,"=CMD|\' /C calc\'!A0","+2+3","-1+2"',
    '2,"@SUM(A1:A2)","Alice","alice@example.org"',
  ].join('\n');
  fs.writeFileSync(csvInputPath, `${formulaCsv}\n`, 'utf8');

  const ingestRes = await engineFetch(state.endpoint, 'POST', '/sources', {
    name: 'owasp_probe',
    file_path: csvInputPath,
    unique_id_col: 'unique_id',
  });
  assertCondition(
    ingestRes.status === 202 && isRecord(ingestRes.json) && typeof ingestRes.json['job_id'] === 'string',
    `POST /sources failed (${String(ingestRes.status)}): ${ingestRes.text}`,
  );
  const ingestJob = await waitForJobTerminal(state.endpoint, ingestRes.json['job_id']);
  assertCondition(
    ingestJob['status'] === 'done' || ingestJob['status'] === 'completed',
    `Ingest job failed: ${JSON.stringify(ingestJob)}`,
  );

  const exportRes = await engineFetch(state.endpoint, 'POST', '/outputs/export', {
    destination_path: 'exports/owasp_sanitized.csv',
    table_name: 'src_owasp_probe',
    export_type: 'clusters',
    format: 'csv',
    sanitize_formulas: true,
  });
  assertCondition(
    exportRes.status === 202 && isRecord(exportRes.json) && typeof exportRes.json['job_id'] === 'string',
    `POST /outputs/export failed (${String(exportRes.status)}): ${exportRes.text}`,
  );
  const exportJob = await waitForJobTerminal(state.endpoint, exportRes.json['job_id']);
  assertCondition(
    exportJob['status'] === 'done' || exportJob['status'] === 'completed',
    `Export job failed: ${JSON.stringify(exportJob)}`,
  );

  const exportedPath = path.join(state.projectDir, 'exports', 'owasp_sanitized.csv');
  assertCondition(fs.existsSync(exportedPath), `Expected exported CSV at ${exportedPath}`);
  const exportedText = fs.readFileSync(exportedPath, 'utf8');
  assertOwaspSanitizedCsv(
    exportedText,
    ["'=CMD|' /C calc'!A0", "'+2+3", "'-1+2", "'@SUM(A1:A2)"],
    ['Alice', 'alice@example.org'],
  );

  // H-01 confinement checks: traversal, in-project non-exports path, and UNC prefix
  const h01AllowedStatuses = [400, 403, 422] as const;

  const traversalRes = await engineFetch(state.endpoint, 'POST', '/outputs/export', {
    destination_path: '../../escaped_h01.csv',
    table_name: 'src_owasp_probe',
    export_type: 'clusters',
    format: 'csv',
    sanitize_formulas: true,
  });
  assertProblemDetails(traversalRes, h01AllowedStatuses, 'H-01 relative traversal');
  assertCondition(
    !fs.existsSync(path.resolve(state.projectDir, 'exports', '..', '..', 'escaped_h01.csv')),
    'H-01 traversal target file must not exist',
  );

  const inProjectOutsideExports = path.join(state.projectDir, 'outside_exports_h01.csv');
  const outsideExportsRes = await engineFetch(state.endpoint, 'POST', '/outputs/export', {
    destination_path: inProjectOutsideExports,
    table_name: 'src_owasp_probe',
    export_type: 'clusters',
    format: 'csv',
    sanitize_formulas: true,
  });
  assertProblemDetails(outsideExportsRes, h01AllowedStatuses, 'H-01 in-project outside exports/');
  assertCondition(!fs.existsSync(inProjectOutsideExports), 'H-01 outside-exports file must not exist');

  const uncRes = await engineFetch(state.endpoint, 'POST', '/outputs/export', {
    destination_path: '\\\\127.0.0.1\\c$\\fuse_h01_unc.csv',
    table_name: 'src_owasp_probe',
    export_type: 'clusters',
    format: 'csv',
    sanitize_formulas: true,
  });
  assertProblemDetails(uncRes, h01AllowedStatuses, 'H-01 UNC destination');

  return {
    name: '2. Native export write + H-01 confinement & M-01 OWASP formula sanitization',
    durationMs: Date.now() - start,
    detail: 'OWASP =/+/-/@ escaped; 3 H-01 confinement probes rejected with RFC 9457 ProblemDetails',
  };
}

/**
 * Scenario 3: SLT iframe `postMessage` round-trip (`FUSE_PARENT_ORIGIN` + 128-bit `nonce`)
 * & W3C CSP Level 3 inline-script blocking inside real WebView2.
 */
export async function runScenarioCspAndSltIframeRoundTrip(
  ctx: TauriE2eContext,
  state: WorkspaceState,
): Promise<ScenarioResult> {
  const start = Date.now();

  // Part A: W3C CSP Level 3 enforcement inside live WebView2
  const cspScript = [
    'const done = arguments[arguments.length - 1];',
    '(async () => {',
    '  const resp = await fetch(window.location.href, { cache: "no-store" });',
    '  const headerCsp = resp.headers.get("content-security-policy") || "";',
    '  const metaCsp = document.querySelector("meta[http-equiv=\\"Content-Security-Policy\\"]")?.getAttribute("content") || "";',
    '  const csp = headerCsp || metaCsp;',
    '  let cspViolated = false;',
    '  const onViolation = (e) => {',
    '    const dir = e.effectiveDirective || e.violatedDirective || "";',
    '    if (dir.startsWith("script-src")) cspViolated = true;',
    '  };',
    '  document.addEventListener("securitypolicyviolation", onViolation);',
    '  delete window.__fuse_csp_pwn;',
    '  const probe = document.createElement("script");',
    '  probe.textContent = "window.__fuse_csp_pwn = 1;";',
    '  document.head.appendChild(probe);',
    '  for (let i = 0; i < 12 && !cspViolated; i += 1) {',
    '    await new Promise((r) => setTimeout(r, 40));',
    '  }',
    '  probe.remove();',
    '  document.removeEventListener("securitypolicyviolation", onViolation);',
    '  const pwnDefined = typeof window.__fuse_csp_pwn !== "undefined";',
    '  delete window.__fuse_csp_pwn;',
    '  done({ ok: true, csp, cspViolated, pwnDefined });',
    '})().catch((err) => done({ ok: false, error: String(err) }));',
  ].join('\n');

  const cspResult = await ctx.client.executeAsyncScript<unknown>(state.sessionId, cspScript, [], 25_000);
  assertCondition(isRecord(cspResult) && cspResult['ok'] === true, `CSP probe failed: ${JSON.stringify(cspResult)}`);
  const cspHeader = typeof cspResult['csp'] === 'string' ? cspResult['csp'] : '';
  for (const required of [/default-src\s+'self'/, /script-src\s+'self'/, /frame-src\s+http:\/\/127\.0\.0\.1:\*/]) {
    assertCondition(required.test(cspHeader), `Missing CSP directive ${String(required)} in: '${cspHeader}'`);
  }
  assertCondition(cspResult['pwnDefined'] === false, 'Inline <script> executed despite W3C CSP Level 3');
  assertCondition(cspResult['cspViolated'] === true, 'Expected securitypolicyviolation for inline script probe');

  // Part B: Real SLT iframe postMessage round-trip with FUSE_PARENT_ORIGIN + 128-bit nonce
  const engineOrigin = `http://127.0.0.1:${String(state.endpoint.port)}`;
  const sltScript = [
    'const engineOrigin = arguments[0];',
    'const token = arguments[1];',
    'const done = arguments[arguments.length - 1];',
    '(async () => {',
    '  const ticketRes = await fetch(engineOrigin + "/api/v1/review/tool-ticket?scores_visible=false", {',
    '    headers: { Authorization: "Bearer " + token },',
    '  });',
    '  if (!ticketRes.ok) {',
    '    done({ ok: false, error: "tool-ticket HTTP " + String(ticketRes.status) });',
    '    return;',
    '  }',
    '  const ticket = await ticketRes.json();',
    '  const nonce = String(ticket.nonce || "");',
    '  const iframeUrl = engineOrigin + String(ticket.url || "");',
    '  const iframe = document.createElement("iframe");',
    '  iframe.setAttribute("sandbox", "allow-scripts");',
    '  iframe.setAttribute("title", "E2E SLT Probe");',
    '  iframe.style.width = "640px";',
    '  iframe.style.height = "320px";',
    '  let validColumnsMsg = null;',
    '  let acceptedForged = 0;',
    '  let ignoredForged = 0;',
    '  const onMsg = (ev) => {',
    '    const data = ev.data;',
    '    const sourceMatches = Boolean(iframe.contentWindow && ev.source === iframe.contentWindow);',
    '    const nonceMatches = Boolean(data && typeof data === "object" && data.nonce === nonce);',
    '    if (!sourceMatches || !nonceMatches) {',
    '      if (data && typeof data === "object" && data.__fuse_e2e_forged === true) {',
    '        ignoredForged += 1;',
    '      }',
    '      return;',
    '    }',
    '    if (data.__fuse_e2e_forged === true) {',
    '      acceptedForged += 1;',
    '      return;',
    '    }',
    '    if (data.type === "FUSE.columns" && Array.isArray(data.all_columns)) {',
    '      validColumnsMsg = { type: data.type, nonce: data.nonce, colCount: data.all_columns.length };',
    '    }',
    '  };',
    '  window.addEventListener("message", onMsg);',
    '  try {',
    '    document.body.appendChild(iframe);',
    '    iframe.src = iframeUrl;',
    '    const deadline = Date.now() + 15000;',
    '    while (!validColumnsMsg && Date.now() < deadline) {',
    '      await new Promise((r) => setTimeout(r, 80));',
    '    }',
    '    window.postMessage({ type: "FUSE.columns", nonce: "0".repeat(32), __fuse_e2e_forged: true, all_columns: ["pwn"] }, window.location.origin);',
    '    if (iframe.contentWindow) {',
    '      iframe.contentWindow.postMessage({ type: "slt:set-scores-visible", nonce: "f".repeat(32), scores_visible: true }, "*");',
    '      iframe.contentWindow.postMessage({ type: "slt:set-scores-visible", nonce, scores_visible: true }, "*");',
    '    }',
    '    await new Promise((r) => setTimeout(r, 200));',
    '    done({',
    '      ok: true,',
    '      parentOrigin: window.location.origin,',
    '      nonce,',
    '      ticketUrl: String(ticket.url || ""),',
    '      validColumnsMsg,',
    '      acceptedForged,',
    '      ignoredForged,',
    '    });',
    '  } finally {',
    '    window.removeEventListener("message", onMsg);',
    '    iframe.remove();',
    '  }',
    '})().catch((err) => done({ ok: false, error: String(err) }));',
  ].join('\n');

  const sltResult = await ctx.client.executeAsyncScript<unknown>(
    state.sessionId,
    sltScript,
    [engineOrigin, state.endpoint.token],
    30_000,
  );
  assertCondition(isRecord(sltResult) && sltResult['ok'] === true, `SLT iframe probe failed: ${JSON.stringify(sltResult)}`);
  const nonce = sltResult['nonce'];
  assertCondition(typeof nonce === 'string' && /^[0-9a-f]{32}$/.test(nonce), `Expected 128-bit hex nonce, got ${String(nonce)}`);
  const validCols = sltResult['validColumnsMsg'];
  assertCondition(
    isRecord(validCols) && validCols['type'] === 'FUSE.columns' && validCols['nonce'] === nonce,
    `Expected valid FUSE.columns postMessage from real SLT iframe to FUSE_PARENT_ORIGIN, got ${JSON.stringify(sltResult)}`,
  );
  assertCondition(sltResult['acceptedForged'] === 0, 'Forged/bad-nonce postMessage must never be accepted');
  assertCondition(
    typeof sltResult['ignoredForged'] === 'number' && sltResult['ignoredForged'] >= 1,
    'Forged/bad-nonce postMessage probe did not exercise rejection branch',
  );

  // Part C: Disallowed Origin header rejected on /api/v1/review/tool-ticket
  const evilOriginRes = await engineFetch(state.endpoint, 'GET', '/review/tool-ticket', undefined, {
    Origin: 'https://evil.example',
  });
  assertCondition(
    evilOriginRes.status === 403,
    `Expected 403 for disallowed Origin on /review/tool-ticket, got ${String(evilOriginRes.status)}`,
  );

  return {
    name: '3. SLT iframe postMessage round-trip (FUSE_PARENT_ORIGIN + nonce) & W3C CSP Level 3 blocking',
    durationMs: Date.now() - start,
    detail: `inline script blocked (CSP), SLT FUSE.columns verified on ${String(sltResult['parentOrigin'])}, forged nonce ignored, evil Origin 403`,
  };
}

/**
 * Scenario 4: `tauri-plugin-single-instance` second-launch focus handoff &
 * `CloseRequested` active-job cancel-and-drain guard.
 */
export async function runScenarioSingleInstanceAndCloseGuard(
  ctx: TauriE2eContext,
  state: WorkspaceState,
): Promise<ScenarioResult> {
  const start = Date.now();
  const ops = ctx.processOps ?? defaultProcessOps;

  // Part A: Second FUSE.exe instance exits quickly (< 5s) while primary stays alive and responsive
  const second = await ops.spawnSecondInstance(ctx, 5_000);
  assertCondition(
    !second.timedOut && second.elapsedMs < 5_000,
    `Single-instance handoff failed: second FUSE.exe timedOut=${String(second.timedOut)}, elapsedMs=${String(second.elapsedMs)}`,
  );

  const primaryTitle = await ctx.client.getTitle(state.sessionId);
  assertCondition(/FUSE/i.test(primaryTitle), `Primary window unresponsive after second launch: '${primaryTitle}'`);
  const activePy = ops.listStagedProcesses(ctx.stageDir, ['python']);
  assertCondition(
    activePy.length === 1,
    `Expected exactly 1 staged python.exe after single-instance handoff, found ${String(activePy.length)}`,
  );

  // Part B: Queue an active background training job and trigger CloseRequested via DELETE /window
  const trainRes = await engineFetch(state.endpoint, 'POST', '/training/run', {});
  assertCondition(
    trainRes.status === 202 && isRecord(trainRes.json) && typeof trainRes.json['job_id'] === 'string',
    `POST /training/run failed (${String(trainRes.status)}): ${trainRes.text}`,
  );

  try {
    await ctx.client.closeWindow(state.sessionId, 15_000);
  } catch {
    // WebDriver may close the connection once FUSE.exe exits after draining the cancelled job.
  }

  const remainingFuse = await waitForStagedExit(ops, ctx.stageDir, ['FUSE'], 15_000);
  assertCondition(
    remainingFuse.length === 0,
    `FUSE.exe did not exit cleanly within 15s after CloseRequested cancel-and-drain: ${JSON.stringify(remainingFuse)}`,
  );

  const panicLog = path.join(ctx.logDir, 'rust_panic.log');
  assertCondition(!fs.existsSync(panicLog), `Unexpected rust_panic.log found at ${panicLog}`);

  return {
    name: '4. Single-instance second-launch handoff & CloseRequested cancel-and-drain guard',
    durationMs: Date.now() - start,
    detail: `second instance exited in ${String(second.elapsedMs)}ms; CloseRequested cancelled/drained active training job and exited cleanly`,
  };
}

/**
 * Scenario 5: Zero orphan `python.exe` (and `FUSE.exe`) processes under `stageDir` after exit.
 */
export async function runScenarioZeroOrphanPython(
  ctx: TauriE2eContext,
  sessionId: string,
): Promise<ScenarioResult> {
  const start = Date.now();
  const ops = ctx.processOps ?? defaultProcessOps;

  try {
    await ctx.client.deleteSession(sessionId, 5_000);
  } catch {
    // Session already ended when window closed in Scenario 4.
  }

  const survivingPython = await waitForStagedExit(ops, ctx.stageDir, ['python'], 3_000);
  assertCondition(
    survivingPython.length === 0,
    `Orphan staged python.exe processes survived >3s after FUSE.exe exit: ${JSON.stringify(survivingPython)}`,
  );
  const survivingFuse = await waitForStagedExit(ops, ctx.stageDir, ['FUSE'], 2_000);
  assertCondition(
    survivingFuse.length === 0,
    `Staged FUSE.exe processes still running after exit: ${JSON.stringify(survivingFuse)}`,
  );

  return {
    name: '5. Zero orphan python.exe processes after exit',
    durationMs: Date.now() - start,
    detail: '0 staged python.exe and 0 staged FUSE.exe processes remaining',
  };
}

/**
 * Execute all 5 real-Tauri WebView2 E2E scenarios sequentially against live `FUSE.exe`.
 */
export async function runAllTauriE2eScenarios(ctx: TauriE2eContext): Promise<ScenarioResult[]> {
  const log = ctx.logger ?? ((line: string) => console.log(line));
  const results: ScenarioResult[] = [];
  let activeSessionId: string | null = null;

  try {
    const s1 = await runScenarioWorkspaceCreateIngestRestart(ctx);
    activeSessionId = s1.state.sessionId;
    results.push(s1.result);
    log(`[PASS] ${s1.result.name} (${String(s1.result.durationMs)}ms) — ${s1.result.detail}`);

    const s2 = await runScenarioExportConfinementAndOwasp(ctx, s1.state);
    results.push(s2);
    log(`[PASS] ${s2.name} (${String(s2.durationMs)}ms) — ${s2.detail}`);

    const s3 = await runScenarioCspAndSltIframeRoundTrip(ctx, s1.state);
    results.push(s3);
    log(`[PASS] ${s3.name} (${String(s3.durationMs)}ms) — ${s3.detail}`);

    const s4 = await runScenarioSingleInstanceAndCloseGuard(ctx, s1.state);
    results.push(s4);
    log(`[PASS] ${s4.name} (${String(s4.durationMs)}ms) — ${s4.detail}`);

    const s5 = await runScenarioZeroOrphanPython(ctx, activeSessionId);
    activeSessionId = null;
    results.push(s5);
    log(`[PASS] ${s5.name} (${String(s5.durationMs)}ms) — ${s5.detail}`);
    return results;
  } finally {
    if (activeSessionId !== null) {
      try {
        await ctx.client.deleteSession(activeSessionId, 5_000);
      } catch {
        // Best-effort cleanup on failure.
      }
    }
  }
}
