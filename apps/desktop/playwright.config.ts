import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { defineConfig, devices } from '@playwright/test';

async function getFreePort(exclude?: string): Promise<string> {
  const port = await new Promise<string>((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const p = typeof addr === 'object' && addr ? String(addr.port) : '';
      srv.close((err) => {
        if (err) {
          reject(err);
        } else {
          resolve(p);
        }
      });
    });
  });
  return port === exclude ? getFreePort(exclude) : port;
}

const rawBackendPort = process.env.FUSED_BACKEND_PORT;
const backendPort =
  rawBackendPort && rawBackendPort !== '0' ? rawBackendPort : await getFreePort();
process.env.FUSED_BACKEND_PORT = backendPort;
const rawFrontendPort = process.env.FUSED_FRONTEND_PORT;
const frontendPort =
  rawFrontendPort && rawFrontendPort !== '0' ? rawFrontendPort : await getFreePort(backendPort);
process.env.FUSED_FRONTEND_PORT = frontendPort;
const backendUrl = (process.env.VITE_ENGINE_URL ||= `http://127.0.0.1:${backendPort}`);
const backendToken = process.env.VITE_ENGINE_TOKEN || process.env.FUSED_BACKEND_TOKEN || 'dev-token';
const systemTmp = fs.realpathSync.native(os.tmpdir());
const existingTmp = process.env.FUSED_E2E_TMPDIR;
const autoTmpRoot = existingTmp ? null : fs.mkdtempSync(path.join(systemTmp, 'fuse-e2e-'));
const rawTmpRoot = existingTmp ?? autoTmpRoot ?? systemTmp;
const tmpRoot = fs.existsSync(rawTmpRoot) ? fs.realpathSync.native(rawTmpRoot) : rawTmpRoot;
process.env.FUSED_E2E_TMPDIR = tmpRoot;
if (autoTmpRoot) {
  process.once('exit', () => {
    try {
      fs.rmSync(autoTmpRoot, { recursive: true, force: true, maxRetries: 3, retryDelay: 50 });
    } catch {
      // Best-effort cleanup if Windows holds a transient file handle on exit.
    }
  });
}
const dataDir = process.env.FUSED_DATA_DIR || path.join(tmpRoot, 'data');
const logDir = process.env.FUSE_LOG_DIR || path.join(tmpRoot, 'logs');
const frontendCommand =
  process.env.VITE_PREVIEW === '1'
    ? `pnpm exec vite preview --port ${frontendPort} --host 127.0.0.1 --strictPort`
    : `pnpm exec vite --port ${frontendPort} --host 127.0.0.1`;

export default defineConfig({
  testDir: './e2e',
  timeout: 180_000,
  expect: { timeout: 20_000 },
  fullyParallel: false,
  workers: 1,
  forbidOnly: !!process.env.CI,
  retries: 0,
  use: {
    baseURL: `http://127.0.0.1:${frontendPort}`,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    video: 'retain-on-failure',
    viewport: { width: 1280, height: 800 },
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: [
    {
      command: `uv run --directory ../../engine python -m fused_engine --port ${backendPort}`,
      url: `${backendUrl}/api/v1/health`,
      reuseExistingServer: false,
      timeout: 60_000,
      env: { ...process.env, FUSE_DEV_MODE: '1', FUSED_TOKEN: backendToken, FUSED_DATA_DIR: dataDir, FUSE_LOG_DIR: logDir },
    },
    {
      command: frontendCommand,
      url: `http://127.0.0.1:${frontendPort}`,
      reuseExistingServer: false,
      timeout: 60_000,
      env: { ...process.env, VITE_ENGINE_URL: backendUrl, VITE_ENGINE_TOKEN: backendToken },
    },
  ],
});
