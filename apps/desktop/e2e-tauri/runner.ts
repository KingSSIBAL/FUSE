/**
 * CLI entry point for running the real-Tauri WebView2 E2E suite against a running `tauri-driver`.
 * Runs directly on Node 24+ (`node apps/desktop/e2e-tauri/runner.ts`) with zero extra packages.
 */

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { runAllTauriE2eScenarios, type TauriE2eContext } from './scenarios.ts';
import { WebDriverClient } from './webdriver.ts';

export interface RunnerConfig {
  driverUrl: string;
  exePath: string;
  stageDir: string;
  dataDir: string;
  logDir: string;
  webview2Dir: string;
  resourcesDir: string;
}

export function resolveRunnerConfig(env: NodeJS.ProcessEnv = process.env): RunnerConfig {
  const driverUrl = (env['TAURI_DRIVER_URL'] ?? 'http://127.0.0.1:4444').trim();
  const exePathRaw = (env['FUSE_E2E_EXE_PATH'] ?? '').trim();
  if (!exePathRaw) {
    throw new Error('FUSE_E2E_EXE_PATH environment variable is required');
  }
  const exePath = path.resolve(exePathRaw);
  const stageDir = path.resolve((env['FUSE_E2E_STAGE_DIR'] ?? path.dirname(exePath)).trim());
  const dataDir = path.resolve((env['FUSED_DATA_DIR'] ?? '').trim());
  const logDir = path.resolve((env['FUSE_LOG_DIR'] ?? '').trim());
  const webview2Dir = path.resolve((env['WEBVIEW2_USER_DATA_FOLDER'] ?? '').trim());
  const resourcesDir = path.resolve((env['FUSE_RESOURCES_DIR'] ?? path.join(stageDir, 'resources')).trim());

  if (!env['FUSED_DATA_DIR']?.trim()) {
    throw new Error('FUSED_DATA_DIR environment variable is required');
  }
  if (!env['FUSE_LOG_DIR']?.trim()) {
    throw new Error('FUSE_LOG_DIR environment variable is required');
  }
  if (!env['WEBVIEW2_USER_DATA_FOLDER']?.trim()) {
    throw new Error('WEBVIEW2_USER_DATA_FOLDER environment variable is required');
  }

  return { driverUrl, exePath, stageDir, dataDir, logDir, webview2Dir, resourcesDir };
}

export async function main(env: NodeJS.ProcessEnv = process.env): Promise<void> {
  const cfg = resolveRunnerConfig(env);
  if (!fs.existsSync(cfg.exePath)) {
    throw new Error(`Compiled FUSE.exe not found at ${cfg.exePath}`);
  }
  const client = new WebDriverClient({ baseUrl: cfg.driverUrl });
  await client.waitForReady(15_000);

  const ctx: TauriE2eContext = {
    client,
    exePath: cfg.exePath,
    stageDir: cfg.stageDir,
    dataDir: cfg.dataDir,
    logDir: cfg.logDir,
    webview2Dir: cfg.webview2Dir,
    resourcesDir: cfg.resourcesDir,
  };

  const results = await runAllTauriE2eScenarios(ctx);
  const totalMs = results.reduce((acc, r) => acc + r.durationMs, 0);
  console.log(`\nAll ${String(results.length)} real-Tauri WebView2 E2E scenarios passed in ${String(totalMs)}ms.`);
}

const isDirectExecution =
  typeof process.argv[1] === 'string' && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isDirectExecution) {
  main().catch((err: unknown) => {
    const message = err instanceof Error ? err.stack ?? err.message : String(err);
    console.error(`[FAIL] Real-Tauri WebView2 E2E failed:\n${message}`);
    process.exitCode = 1;
  });
}
