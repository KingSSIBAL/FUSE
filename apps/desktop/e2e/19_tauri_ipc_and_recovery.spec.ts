import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import type net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { assertWcag22AA, expect, resolveBackendConnection, test } from './helpers';

interface TauriEndpointPayload {
  port: number;
  token: string;
  pid: number;
  base_url: string;
  version: string;
}

interface IpcBridgeResult {
  __ipcOk: boolean;
  data?: unknown;
  error?: string;
}

interface RecordedIpcCall {
  cmd: string;
  args: Record<string, unknown>;
}

interface DiagnosticsSnapshotPayload {
  generated_at?: string;
  project?: {
    is_open?: boolean;
    source_count?: number;
  } | null;
  recent_jobs?: Array<{ id?: string; kind?: string; status?: string }>;
}

interface LoadPresetPayload {
  status?: string;
  path?: string;
}

interface FuseTauriWindow extends Window {
  isTauri?: boolean;
  __fuseAnchorDownloads?: string[];
  __fuseTauriInvoke?: (cmd: string, args: Record<string, unknown>) => Promise<IpcBridgeResult>;
  __TAURI_INTERNALS__?: {
    invoke: (cmd: string, args?: Record<string, unknown>, options?: unknown) => Promise<unknown>;
    transformCallback: (callback?: (payload: unknown) => void, once?: boolean) => number;
    unregisterCallback: (id: number) => void;
    convertFileSrc: (filePath: string, protocol?: string) => string;
  };
  __TAURI_EVENT_PLUGIN_INTERNALS__?: {
    unregisterListener: (event: string, eventId: number) => void;
  };
}

function resolveVenvPython(): string {
  const repoRoot = path.resolve(import.meta.dirname, '../../..');
  const winCandidate = path.join(repoRoot, 'engine', '.venv', 'Scripts', 'python.exe');
  const posixCandidate = path.join(repoRoot, 'engine', '.venv', 'bin', 'python');
  if (fs.existsSync(winCandidate)) return winCandidate;
  if (fs.existsSync(posixCandidate)) return posixCandidate;
  return process.platform === 'win32' ? 'python.exe' : 'python3';
}

function readZipEntries(pythonExe: string, zipPath: string): Record<string, string> {
  const script =
    'import json,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); print(json.dumps({n:z.read(n).decode("utf-8","replace") for n in z.namelist()}))';
  const raw = execFileSync(pythonExe, ['-c', script, zipPath], {
    encoding: 'utf-8',
    env: { ...process.env, PYTHONUTF8: '1' },
  });
  return JSON.parse(raw) as Record<string, string>;
}

function assertScrubbedBundleText(
  entries: Record<string, string>,
  forbiddenLiterals: readonly string[],
): void {
  for (const [entryName, body] of Object.entries(entries)) {
    for (const secret of forbiddenLiterals) {
      expect(body, `Expected '${secret}' to be redacted in ${entryName}`).not.toContain(secret);
    }
    expect(
      /\bBearer\s+[0-9a-f]{16,}\b/i.test(body),
      `Unredacted hex Bearer token leaked in ${entryName}`,
    ).toBe(false);
    const strippedRedactedUsers = body.replace(
      /[A-Za-z]:(?:\\\\|\\|\/)Users(?:\\\\|\\|\/)<REDACTED_USER>/gi,
      '',
    );
    expect(
      /[A-Za-z]:(?:\\\\|\\|\/)Users(?:\\\\|\\|\/)/i.test(strippedRedactedUsers),
      `Unredacted Windows Users path leaked in ${entryName}`,
    ).toBe(false);
  }
}

interface SidecarProxyHandle {
  readonly port: number;
  enterCrashState: () => void;
  close: () => Promise<void>;
}

async function startSidecarReverseProxy(
  targetPort: number,
  proxyToken: string,
  targetToken: string,
): Promise<SidecarProxyHandle> {
  const sockets = new Set<net.Socket>();
  const activeStreams = new Set<{ res: http.ServerResponse; upstream: http.ClientRequest }>();
  const corsHeaders: http.OutgoingHttpHeaders = {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, PUT, DELETE, OPTIONS',
    'Access-Control-Allow-Headers':
      'Authorization, Content-Type, Cache-Control, Accept, Last-Event-ID',
  };
  let crashed = false;

  const server = http.createServer((req, res) => {
    const reqUrl = req.url ?? '/';
    if (req.method === 'OPTIONS') {
      res.writeHead(204, corsHeaders);
      res.end();
      return;
    }
    if (crashed) {
      const status = reqUrl.startsWith('/api/v1/jobs/events') ? 401 : 503;
      res.writeHead(status, {
        ...corsHeaders,
        'Content-Type': 'application/problem+json',
      });
      res.end(
        JSON.stringify({
          title: 'Sidecar Terminated',
          status,
          detail: 'Simulated Python sidecar crash',
          remediation: 'Restart the engine sidecar.',
        }),
      );
      return;
    }

    const forwardHeaders: http.OutgoingHttpHeaders = {
      ...req.headers,
      host: `127.0.0.1:${targetPort}`,
    };
    if (req.headers.authorization === `Bearer ${proxyToken}`) {
      forwardHeaders.authorization = `Bearer ${targetToken}`;
    }

    const upstream = http.request(
      {
        hostname: '127.0.0.1',
        port: targetPort,
        method: req.method ?? 'GET',
        path: reqUrl,
        headers: forwardHeaders,
      },
      (upRes) => {
        if (res.writableEnded) {
          upRes.resume();
          return;
        }
        res.writeHead(upRes.statusCode ?? 502, {
          ...upRes.headers,
          'access-control-allow-origin': '*',
        });
        upRes.pipe(res);
      },
    );
    const streamPair = { res, upstream };
    activeStreams.add(streamPair);
    res.on('close', () => {
      activeStreams.delete(streamPair);
      if (!res.writableEnded) {
        upstream.destroy();
      }
    });
    upstream.on('error', () => {
      activeStreams.delete(streamPair);
      if (!res.headersSent) {
        res.writeHead(502, corsHeaders);
      }
      if (!res.writableEnded) {
        res.end();
      }
    });
    req.pipe(upstream);
  });

  server.on('connection', (socket) => {
    sockets.add(socket);
    socket.on('close', () => {
      sockets.delete(socket);
    });
  });

  const port = await new Promise<number>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (addr && typeof addr === 'object') {
        resolve(addr.port);
      } else {
        reject(new Error('Failed to resolve proxy port'));
      }
    });
  });

  return {
    port,
    enterCrashState: () => {
      crashed = true;
      for (const pair of activeStreams) {
        pair.upstream.destroy();
        if (!pair.res.headersSent) {
          pair.res.writeHead(503, {
            ...corsHeaders,
            'Content-Type': 'application/problem+json',
          });
        }
        if (!pair.res.writableEnded) {
          pair.res.end();
        }
      }
      activeStreams.clear();
    },
    close: async () => {
      for (const s of sockets) {
        s.destroy();
      }
      sockets.clear();
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
      });
    },
  };
}

test.describe('Tauri Desktop Shell IPC, Crash Recovery & Native Disk Exports', () => {
  test('Support bundle PII redaction, mid-session sidecar crash recovery, and atomic Tauri destination_path exports', async ({
    page,
    request,
    runtimeGuard,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    const livePort = Number(new URL(backendUrl).port);
    const pythonExe = resolveVenvPython();

    const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'fuse-e2e-tauri-ipc-'));

    const initialToken = 'a1b2c3d4'.repeat(8);
    const proxy = await startSidecarReverseProxy(livePort, initialToken, backendToken);

    runtimeGuard.allow5xxUrl(`127.0.0.1:${proxy.port}`);
    runtimeGuard.allowConsoleError(/Failed to load resource: (net::ERR_|the server responded with a status of 50[23])/);

    const ipcCalls: RecordedIpcCall[] = [];
    const browserDownloads: string[] = [];
    let currentEndpoint: TauriEndpointPayload = {
      port: proxy.port,
      token: initialToken,
      pid: 41001,
      base_url: `http://127.0.0.1:${proxy.port}/api/v1`,
      version: '0.1.0',
    };
    let nextSaveDialogPath: string | null = null;
    let blockRestartRecovery = false;

    page.on('download', (dl) => {
      browserDownloads.push(dl.suggestedFilename());
    });

    try {
      await page.exposeFunction(
        '__fuseTauriInvoke',
        async (cmd: string, args: Record<string, unknown>): Promise<IpcBridgeResult> => {
          ipcCalls.push({ cmd, args });

          if (cmd === 'get_engine_endpoint') {
            return { __ipcOk: true, data: currentEndpoint };
          }

          if (cmd === 'restart_engine') {
            if (blockRestartRecovery) {
              return {
                __ipcOk: false,
                error: 'Timed out waiting for FUSED_READY handshake on crashed sidecar',
              };
            }
            currentEndpoint = {
              port: livePort,
              token: backendToken,
              pid: 52002,
              base_url: `${backendUrl}/api/v1`,
              version: '0.1.0',
            };
            return { __ipcOk: true, data: currentEndpoint };
          }

          if (cmd === 'plugin:dialog|save') {
            return { __ipcOk: true, data: nextSaveDialogPath };
          }

          if (cmd === 'export_diagnostics_bundle') {
            const outputPath =
              typeof args['outputPath'] === 'string' ? args['outputPath'] : nextSaveDialogPath;
            if (!outputPath) {
              return { __ipcOk: true, data: null };
            }
            if (!outputPath.toLowerCase().endsWith('.zip')) {
              return { __ipcOk: false, error: 'Output path must be a file with a .zip extension' };
            }
            // Native Rust Tauri command builds the full zip (verified end-to-end in ipc_commands.rs);
            // this browser-mode IPC stub fetches the live engine snapshot and writes a valid archive.
            const snapResp = await fetch(
              `http://127.0.0.1:${currentEndpoint.port}/api/v1/system/diagnostics-snapshot`,
              { headers: { Authorization: `Bearer ${currentEndpoint.token}` } },
            );
            const reachable = snapResp.ok;
            const snapshotBody = reachable ? await snapResp.text() : '';
            const manifest = JSON.stringify(
              {
                app_version: '0.1.0',
                engine_reachable: reachable,
                engine_error: reachable ? null : `HTTP ${snapResp.status}`,
              },
              null,
              2,
            );
            const zipWriter =
              'import pathlib,sys,zipfile; p=pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True); z=zipfile.ZipFile(p,"w",zipfile.ZIP_DEFLATED); z.writestr("manifest.json",sys.argv[2]); (z.writestr("engine_diagnostics_snapshot.json",sys.argv[3]) if sys.argv[3] else None); z.close()';
            execFileSync(pythonExe, ['-c', zipWriter, outputPath, manifest, snapshotBody], {
              env: { ...process.env, PYTHONUTF8: '1' },
            });
            return { __ipcOk: true, data: outputPath };
          }

          if (cmd === 'plugin:event|listen') {
            return { __ipcOk: true, data: 1 };
          }
          if (cmd === 'plugin:event|unlisten') {
            return { __ipcOk: true, data: null };
          }

          return { __ipcOk: true, data: null };
        },
      );

      await page.addInitScript(() => {
        if (window !== window.top) return;
        const win = window as unknown as FuseTauriWindow;
        win.isTauri = true;
        win.__fuseAnchorDownloads = [];

        document.addEventListener(
          'click',
          (ev: MouseEvent): void => {
            const target = ev.target instanceof HTMLAnchorElement ? ev.target : null;
            if (target?.hasAttribute('download')) {
              win.__fuseAnchorDownloads?.push(target.download || '<unnamed>');
            }
          },
          true,
        );

        let nextCbId = 1;
        const callbacks = new Map<number, (payload: unknown) => void>();
        win.__TAURI_INTERNALS__ = {
          invoke: async (cmd: string, args: Record<string, unknown> = {}): Promise<unknown> => {
            if (!win.__fuseTauriInvoke) {
              throw new Error('Missing __fuseTauriInvoke test bridge');
            }
            const result = await win.__fuseTauriInvoke(cmd, args);
            if (!result.__ipcOk) {
              throw new Error(result.error ?? 'IPC error');
            }
            return result.data;
          },
          transformCallback: (cb?: (payload: unknown) => void): number => {
            const id = nextCbId++;
            if (cb) callbacks.set(id, cb);
            return id;
          },
          unregisterCallback: (id: number): void => {
            callbacks.delete(id);
          },
          convertFileSrc: (filePath: string): string => filePath,
        };
        win.__TAURI_EVENT_PLUGIN_INTERNALS__ = {
          unregisterListener: (): void => undefined,
        };
      });

      // Boot via Tauri get_engine_endpoint IPC (no URL query params required)
      await page.goto('/');
      await expect(page.getByText('Workspaces & Projects')).toBeVisible({ timeout: 20_000 });
      expect(ipcCalls.some((c) => c.cmd === 'get_engine_endpoint')).toBe(true);

      // Load bundled fake_1000 preset, train EM model, and score/cluster so SQLite jobs + exports are active
      await page.getByTestId('open-preset-modal-btn').click();
      await expect(page.getByText('Try a Bundled Splink 5 Dataset Preset')).toBeVisible();
      const presetLoadWait = page.waitForResponse(
        (r) =>
          r.url().includes('/api/v1/projects/datasets/fake_1000/load') &&
          r.request().method() === 'POST',
      );
      await page.getByTestId('load-preset-fake_1000-btn').click();
      const presetHttpRes = await presetLoadWait;
      expect([200, 201]).toContain(presetHttpRes.status());
      const presetBody = (await presetHttpRes.json()) as LoadPresetPayload;
      const projectPath = presetBody.path ?? '';
      expect(projectPath.length).toBeGreaterThan(0);

      await expect(page.getByText('Data Ingestion & Normalization')).toBeVisible({ timeout: 25_000 });
      await expect(page.locator('header').getByText('fake_1000')).toBeVisible();

      await page.getByTestId('stage-nav-matching').click();
      await expect(page.getByText('Matching Rules & Model Training')).toBeVisible();
      await page.getByRole('tab', { name: /^Training$/i }).click();
      const trainStartWait = page.waitForResponse(
        (r) => r.url().includes('/api/v1/training/run') && r.request().method() === 'POST',
      );
      await page.getByTestId('start-training-btn').click();
      expect([200, 202]).toContain((await trainStartWait).status());
      await expect(
        page.getByText(/Model trained\.|EM parameter training complete\./i).first(),
      ).toBeVisible({ timeout: 45_000 });

      await page.getByRole('tab', { name: /Predict & Cluster/i }).click();
      const predictStartWait = page.waitForResponse(
        (r) => r.url().endsWith('/api/v1/predict') && r.request().method() === 'POST',
      );
      await page.getByTestId('run-predict-btn').click();
      expect([200, 202]).toContain((await predictStartWait).status());
      await expect(
        page.getByText(/Pairwise scoring and clustering complete\.|Candidate pairs scored\./i).first(),
      ).toBeVisible({ timeout: 45_000 });

      // =========================================================================
      // (a) TopBar `Export PII-redacted support bundle` -> plugin:dialog|save +
      //     export_diagnostics_bundle IPC + real GET /api/v1/system/diagnostics-snapshot PII check
      // =========================================================================
      const liveDiagRes = await request.get(`${backendUrl}/api/v1/system/diagnostics-snapshot`, {
        headers: { Authorization: `Bearer ${backendToken}` },
      });
      expect(liveDiagRes.status()).toBe(200);
      const liveDiagJson = (await liveDiagRes.json()) as DiagnosticsSnapshotPayload;
      expect(liveDiagJson.project?.is_open).toBe(true);
      expect((liveDiagJson.recent_jobs ?? []).length).toBeGreaterThan(0);

      const bundleZipPath = path.join(tempRoot, 'fuse-support-e2e.zip');
      nextSaveDialogPath = bundleZipPath;
      ipcCalls.length = 0;

      await page.getByRole('button', { name: 'Export PII-redacted support bundle' }).click();
      await expect(page.getByText(/Exported PII-redacted support bundle to/i)).toBeVisible({
        timeout: 15_000,
      });

      const bundleCall = ipcCalls.find((c) => c.cmd === 'export_diagnostics_bundle');
      expect(bundleCall).toEqual({
        cmd: 'export_diagnostics_bundle',
        args: { outputPath: null },
      });
      expect(fs.existsSync(bundleZipPath)).toBe(true);

      const zipEntries = readZipEntries(pythonExe, bundleZipPath);
      expect(zipEntries['manifest.json']).toBeDefined();
      expect(zipEntries['engine_diagnostics_snapshot.json']).toBeDefined();
      const manifestObj = JSON.parse(zipEntries['manifest.json'] ?? '{}') as {
        engine_reachable?: boolean;
        engine_error?: string | null;
      };
      const snapshotObj = JSON.parse(
        zipEntries['engine_diagnostics_snapshot.json'] ?? '{}',
      ) as DiagnosticsSnapshotPayload;
      expect(manifestObj.engine_reachable).toBe(true);
      expect(manifestObj.engine_error).toBeNull();
      expect(snapshotObj.project?.is_open).toBe(true);
      expect((snapshotObj.recent_jobs ?? []).length).toBeGreaterThan(0);
      assertScrubbedBundleText(zipEntries, [initialToken, backendToken]);

      // =========================================================================
      // (b) Simulate sidecar failure on /api/v1/health -> Engine Connection Error screen ->
      //     click Retry Connection -> restart_engine IPC + endpoint/token switch +
      //     automatic POST /api/v1/projects/open + GET /api/v1/jobs re-hydration
      // =========================================================================
      blockRestartRecovery = true;
      proxy.enterCrashState();

      await expect(page.getByRole('heading', { name: 'Engine Connection Error' })).toBeVisible({
        timeout: 15_000,
      });
      const retryBtn = page.getByRole('button', { name: 'Retry Connection' });
      await expect(retryBtn).toBeVisible();
      await assertWcag22AA(page, 'Engine Connection Error screen');

      blockRestartRecovery = false;
      ipcCalls.length = 0;
      const liveHealthWait = page.waitForResponse(
        (r) => r.url() === `${backendUrl}/api/v1/health` && r.status() === 200,
      );
      const reopenProjectWait = page.waitForResponse(
        (r) =>
          r.url() === `${backendUrl}/api/v1/projects/open` && r.request().method() === 'POST',
      );
      const rehydrateJobsWait = page.waitForResponse(
        (r) =>
          r.url().startsWith(`${backendUrl}/api/v1/jobs`) &&
          !r.url().includes('/events') &&
          r.request().method() === 'GET',
      );

      await retryBtn.click();

      const [liveHealthRes, reopenRes, jobsRes] = await Promise.all([
        liveHealthWait,
        reopenProjectWait,
        rehydrateJobsWait,
      ]);
      expect(ipcCalls.some((c) => c.cmd === 'restart_engine')).toBe(true);
      expect(liveHealthRes.status()).toBe(200);
      expect(reopenRes.status()).toBe(200);
      expect(reopenRes.request().headers()['authorization']).toBe(`Bearer ${backendToken}`);
      expect(reopenRes.request().postDataJSON()).toEqual({ path: projectPath });
      expect(jobsRes.status()).toBe(200);
      expect(jobsRes.request().headers()['authorization']).toBe(`Bearer ${backendToken}`);

      await expect(page.getByRole('heading', { name: 'Engine Connection Error' })).toBeHidden();
      await expect(page.locator('header').getByText('fake_1000')).toBeVisible();

      // =========================================================================
      // (c) Tauri destination_path native disk writes (isTauri() === true) for
      //     Export Evaluation Report & Download Model Package (.json) into <project>/exports/
      // =========================================================================
      const projectExportsDir = path.join(projectPath, 'exports');
      const evalReportDest = path.join(projectExportsDir, 'fuse_evaluation_report_v1.html');
      const modelPackageDest = path.join(projectExportsDir, 'fuse_model_v1_package.json');

      await page.getByTestId('stage-nav-review').click();
      await expect(page.getByText('Clerical Review Queue')).toBeVisible();
      await page.getByRole('tab', { name: /Accuracy Dashboard/i }).click();
      await expect(page.getByTestId('export-eval-report-btn')).toBeVisible();

      nextSaveDialogPath = evalReportDest;
      const evalReportWait = page.waitForResponse(
        (r) =>
          r.url().includes('/api/v1/dashboard/report') &&
          r.url().includes('destination_path=') &&
          r.request().method() === 'GET',
      );
      await page.getByTestId('export-eval-report-btn').click();
      const evalReportRes = await evalReportWait;
      expect(evalReportRes.status()).toBe(200);
      expect(new URL(evalReportRes.url()).searchParams.get('destination_path')).toBe(evalReportDest);
      await expect(page.getByText(/Exported evaluation report to/i)).toBeVisible();

      expect(fs.existsSync(evalReportDest)).toBe(true);
      const evalHtml = fs.readFileSync(evalReportDest, 'utf-8');
      expect(evalHtml.toLowerCase()).toContain('<!doctype html>');
      expect(fs.readdirSync(projectExportsDir).filter((f) => f.endsWith('.tmp'))).toEqual([]);

      await page.getByTestId('stage-nav-outputs').click();
      await expect(
        page.getByText('Clusters, Incremental Linkage & Output Export'),
      ).toBeVisible();
      await page.getByRole('tab', { name: /Export Datasets/i }).click();
      await expect(page.getByTestId('export-model-package-btn')).toBeVisible();

      nextSaveDialogPath = modelPackageDest;
      const modelPkgWait = page.waitForResponse(
        (r) =>
          r.url().includes('/api/v1/outputs/model-package') &&
          r.url().includes('destination_path=') &&
          r.request().method() === 'GET',
      );
      await page.getByTestId('export-model-package-btn').click();
      const modelPkgRes = await modelPkgWait;
      expect(modelPkgRes.status()).toBe(200);
      expect(new URL(modelPkgRes.url()).searchParams.get('destination_path')).toBe(
        modelPackageDest,
      );
      await expect(page.getByText(new RegExp(path.basename(modelPackageDest)))).toBeVisible();

      expect(fs.existsSync(modelPackageDest)).toBe(true);
      const modelPkgOnDisk = JSON.parse(fs.readFileSync(modelPackageDest, 'utf-8')) as {
        splink_version?: string;
        duckdb_version?: string;
      };
      expect(modelPkgOnDisk.splink_version).toBe('5.0.0');
      expect(typeof modelPkgOnDisk.duckdb_version).toBe('string');
      expect(fs.readdirSync(projectExportsDir).filter((f) => f.endsWith('.tmp'))).toEqual([]);

      // Verify zero browser <a download> triggers occurred during Tauri native disk exports
      expect(browserDownloads).toEqual([]);
      const anchorDownloads = await page.evaluate(
        () => (window as unknown as FuseTauriWindow).__fuseAnchorDownloads ?? [],
      );
      expect(anchorDownloads).toEqual([]);
    } finally {
      await proxy.close();
      fs.rmSync(tempRoot, { recursive: true, force: true, maxRetries: 3, retryDelay: 50 });
    }
  });
});
