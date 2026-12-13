import { execFile, execFileSync, spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { test as base, expect } from '@playwright/test';

export interface WorkerBackend {
  readonly port: number;
  readonly url: string;
  readonly token: string;
  readonly tmpDir: string;
  readonly dataDir: string;
  readonly logDir: string;
}

const MAX_LOG_CHARS = 16_384;

async function getFreePort(excludePort?: string): Promise<string> {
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
  return port === excludePort ? getFreePort(excludePort) : port;
}

function appendCapped(buf: string, chunk: Buffer): string {
  const next = buf + chunk.toString('utf8');
  return next.length > MAX_LOG_CHARS ? next.slice(next.length - MAX_LOG_CHARS) : next;
}

async function waitForBackendHealth(
  healthUrl: string,
  child: ChildProcess,
  formatLogs: () => string,
  timeoutMs = 60_000,
): Promise<void> {
  let earlyExitMessage: string | null = null;
  const onExit = (code: number | null, signal: NodeJS.Signals | null): void => {
    earlyExitMessage = `fused_engine exited prematurely before health check passed (code=${String(code)}, signal=${String(signal)})\n${formatLogs()}`;
  };
  const onError = (err: Error): void => {
    earlyExitMessage = `Failed to spawn fused_engine: ${err.message}\n${formatLogs()}`;
  };
  child.once('exit', onExit);
  child.once('error', onError);

  const deadline = Date.now() + timeoutMs;
  let lastReason = 'not yet polled';
  try {
    while (Date.now() < deadline) {
      if (earlyExitMessage !== null) throw new Error(earlyExitMessage);
      try {
        const res = await fetch(healthUrl, { signal: AbortSignal.timeout(2_000) });
        if (res.status === 200) return;
        lastReason = `HTTP ${String(res.status)}`;
      } catch (err) {
        lastReason = err instanceof Error ? err.message : String(err);
      }
      if (earlyExitMessage !== null) throw new Error(earlyExitMessage);
      await new Promise((r) => setTimeout(r, 250));
    }
    throw new Error(
      `Timed out after ${String(timeoutMs)}ms waiting for ${healthUrl} (last=${lastReason})\n${formatLogs()}`,
    );
  } finally {
    child.off('exit', onExit);
    child.off('error', onError);
  }
}

async function waitForExit(child: ChildProcess, timeoutMs: number): Promise<boolean> {
  if (child.exitCode !== null || child.signalCode !== null) return true;
  return new Promise<boolean>((resolve) => {
    const timer = setTimeout(() => {
      child.off('exit', onExit);
      resolve(false);
    }, timeoutMs);
    const onExit = (): void => {
      clearTimeout(timer);
      resolve(true);
    };
    child.once('exit', onExit);
  });
}

function isProcessGroupAlive(pid: number): boolean {
  try {
    process.kill(-pid, 0);
    return true;
  } catch (err) {
    return err instanceof Error && 'code' in err && err.code === 'EPERM';
  }
}

async function waitForGroupExit(child: ChildProcess, pid: number, timeoutMs: number): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if ((child.exitCode !== null || child.signalCode !== null) && !isProcessGroupAlive(pid)) {
      return true;
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  return (child.exitCode !== null || child.signalCode !== null) && !isProcessGroupAlive(pid);
}

async function terminateProcessTree(child: ChildProcess): Promise<void> {
  if (child.pid === undefined) {
    return;
  }
  const pid = child.pid;
  if (process.platform === 'win32') {
    if (child.exitCode !== null || child.signalCode !== null) {
      return;
    }
    await new Promise<void>((resolve) => {
      execFile('taskkill', ['/T', '/F', '/PID', String(pid)], { windowsHide: true }, () => {
        resolve();
      });
    });
    const exited = await waitForExit(child, 5_000);
    if (!exited) {
      try {
        child.kill('SIGKILL');
      } catch {
        // Ignore if already terminated.
      }
      await waitForExit(child, 2_000);
    }
    return;
  }

  if (child.exitCode === null && child.signalCode === null) {
    try {
      process.kill(-pid, 'SIGTERM');
    } catch {
      try {
        child.kill('SIGTERM');
      } catch {
        // Ignore if already terminated.
      }
    }
  } else if (isProcessGroupAlive(pid)) {
    try {
      process.kill(-pid, 'SIGTERM');
    } catch {
      // Ignore if already terminated.
    }
  }

  const exitedGracefully = await waitForGroupExit(child, pid, 3_000);
  if (!exitedGracefully) {
    try {
      process.kill(-pid, 'SIGKILL');
    } catch {
      if (child.exitCode === null && child.signalCode === null) {
        try {
          child.kill('SIGKILL');
        } catch {
          // Ignore if already terminated.
        }
      }
    }
    await waitForGroupExit(child, pid, 2_000);
  }
}

function killProcessTreeSync(child: ChildProcess): void {
  if (child.pid === undefined) {
    return;
  }
  if (process.platform === 'win32') {
    if (child.exitCode !== null || child.signalCode !== null) {
      return;
    }
    try {
      execFileSync('taskkill', ['/T', '/F', '/PID', String(child.pid)], {
        windowsHide: true,
        stdio: 'ignore',
      });
    } catch {
      // Best-effort process cleanup on abrupt worker exit.
    }
    return;
  }
  try {
    process.kill(-child.pid, 'SIGKILL');
  } catch {
    if (child.exitCode === null && child.signalCode === null) {
      try {
        child.kill('SIGKILL');
      } catch {
        // Ignore if already terminated.
      }
    }
  }
}

export const test = base.extend<object, { workerBackend: WorkerBackend }>({
  workerBackend: [
    // eslint-disable-next-line no-empty-pattern
    async ({}, use, workerInfo) => {
      const portStr = await getFreePort(process.env.FUSED_FRONTEND_PORT);
      const port = Number(portStr);
      const backendUrl = `http://127.0.0.1:${portStr}`;
      const token =
        process.env.VITE_ENGINE_TOKEN || process.env.FUSED_BACKEND_TOKEN || 'dev-token';

      const systemTmp = fs.realpathSync.native(os.tmpdir());
      const tmpDir = fs.realpathSync.native(
        fs.mkdtempSync(path.join(systemTmp, `fuse-e2e-w${workerInfo.workerIndex}-`)),
      );
      const dataDir = path.join(tmpDir, 'data');
      const logDir = path.join(tmpDir, 'logs');
      fs.mkdirSync(dataDir, { recursive: true });
      fs.mkdirSync(logDir, { recursive: true });

      process.env.FUSED_BACKEND_PORT = portStr;
      process.env.VITE_ENGINE_URL = backendUrl;
      process.env.VITE_ENGINE_TOKEN = token;
      process.env.FUSED_E2E_TMPDIR = tmpDir;
      process.env.FUSED_DATA_DIR = dataDir;
      process.env.FUSE_LOG_DIR = logDir;

      const engineDir = path.resolve(import.meta.dirname, '..', '..', '..', 'engine');
      const uvCmd = process.env.FUSED_UV_BIN || 'uv';

      let stdoutBuf = '';
      let stderrBuf = '';
      const child = spawn(
        uvCmd,
        ['run', '--directory', engineDir, 'python', '-m', 'fused_engine', '--port', portStr],
        {
          stdio: ['ignore', 'pipe', 'pipe'],
          detached: process.platform !== 'win32',
          windowsHide: true,
          env: {
            ...process.env,
            FUSE_DEV_MODE: '1',
            FUSED_TOKEN: token,
            FUSED_DATA_DIR: dataDir,
            FUSE_LOG_DIR: logDir,
          },
        },
      );

      child.stdout?.on('data', (chunk: Buffer) => {
        stdoutBuf = appendCapped(stdoutBuf, chunk);
      });
      child.stderr?.on('data', (chunk: Buffer) => {
        stderrBuf = appendCapped(stderrBuf, chunk);
      });

      const formatLogs = (): string =>
        `--- fused_engine stdout ---\n${stdoutBuf}\n--- fused_engine stderr ---\n${stderrBuf}`;

      const onProcessExit = (): void => {
        killProcessTreeSync(child);
        try {
          fs.rmSync(tmpDir, { recursive: true, force: true, maxRetries: 3, retryDelay: 100 });
        } catch {
          // Best-effort cleanup if Windows holds a transient file handle on exit.
        }
      };
      process.once('exit', onProcessExit);

      try {
        await waitForBackendHealth(`${backendUrl}/api/v1/health`, child, formatLogs);
        await use({ port, url: backendUrl, token, tmpDir, dataDir, logDir });
      } finally {
        await fetch(`${backendUrl}/api/v1/projects/close`, {
          method: 'POST',
          headers: { Authorization: `Bearer ${token}` },
          signal: AbortSignal.timeout(5_000),
        }).catch(() => undefined);
        await terminateProcessTree(child);
        try {
          fs.rmSync(tmpDir, { recursive: true, force: true, maxRetries: 3, retryDelay: 100 });
        } catch {
          // Best-effort cleanup if Windows holds a transient file handle on exit.
        }
        process.off('exit', onProcessExit);
      }
    },
    { scope: 'worker', auto: true },
  ],
});

export { expect };
