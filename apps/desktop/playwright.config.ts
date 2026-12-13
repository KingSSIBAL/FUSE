import net from 'node:net';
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

const rawFrontendPort = process.env.FUSED_FRONTEND_PORT;
const frontendPort =
  rawFrontendPort && rawFrontendPort !== '0' ? rawFrontendPort : await getFreePort();
process.env.FUSED_FRONTEND_PORT = frontendPort;

const frontendCommand =
  process.env.VITE_PREVIEW === '1'
    ? `pnpm exec vite preview --port ${frontendPort} --host 127.0.0.1 --strictPort`
    : `pnpm exec vite --port ${frontendPort} --host 127.0.0.1`;

export default defineConfig({
  testDir: './e2e',
  timeout: 180_000,
  expect: { timeout: 20_000 },
  fullyParallel: true,
  workers: process.env.CI ? 2 : 4,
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
  webServer: {
    command: frontendCommand,
    url: `http://127.0.0.1:${frontendPort}`,
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
