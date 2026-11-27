import { spawn, spawnSync, type ChildProcessWithoutNullStreams } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  assertWcag22AA,
  expect,
  loadSplinkPreset,
  resolveBackendConnection,
  test,
} from './helpers';

interface ProjectStatusBody {
  is_open: boolean;
  project_dir?: string;
  active_jobs_count?: number;
  total_rows?: number;
}

interface ProjectSummaryItem {
  id: string;
  name: string;
  path: string;
  row_count?: number;
}

interface ProblemDetailsBody {
  type?: string;
  title?: string;
  status?: number;
  detail?: string;
  code?: string;
  remediation?: string;
  request_id?: string;
}

const WIN32_LOCK_PROBE_SCRIPT = [
  'import ctypes, msvcrt, os, sys',
  'from ctypes import wintypes',
  'mode = sys.argv[1]',
  'lock_path = sys.argv[2]',
  'os.makedirs(os.path.dirname(lock_path), exist_ok=True)',
  'fh = open(lock_path, "a+b")',
  'handle = msvcrt.get_osfhandle(fh.fileno())',
  'class OVERLAPPED(ctypes.Structure):',
  '    _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p), ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]',
  'ov = OVERLAPPED()',
  'ok = ctypes.windll.kernel32.LockFileEx(wintypes.HANDLE(handle), wintypes.DWORD(0x03), wintypes.DWORD(0), wintypes.DWORD(0xFFFF0000), wintypes.DWORD(0), ctypes.byref(ov))',
  'if not ok:',
  '    fh.close()',
  '    sys.exit(2)',
  'if mode == "probe":',
  '    ctypes.windll.kernel32.UnlockFileEx(wintypes.HANDLE(handle), wintypes.DWORD(0), wintypes.DWORD(0xFFFF0000), wintypes.DWORD(0), ctypes.byref(ov))',
  '    fh.close()',
  '    sys.exit(0)',
  'sys.stdout.write("LOCKED\\n")',
  'sys.stdout.flush()',
  'sys.stdin.read()',
].join('\n');

function resolvePythonExecutable(): string {
  const engineVenvPython = path.resolve(process.cwd(), '../../engine/.venv/Scripts/python.exe');
  if (fs.existsSync(engineVenvPython)) {
    return engineVenvPython;
  }
  return 'python';
}

function canAcquireExclusiveLock(lockFilePath: string): boolean {
  const pythonExe = resolvePythonExecutable();
  const res = spawnSync(pythonExe, ['-c', WIN32_LOCK_PROBE_SCRIPT, 'probe', lockFilePath], {
    stdio: 'ignore',
    windowsHide: true,
  });
  return res.status === 0;
}

async function spawnExclusiveLockHolder(lockFilePath: string): Promise<{
  child: ChildProcessWithoutNullStreams;
  release: () => Promise<void>;
}> {
  const pythonExe = resolvePythonExecutable();
  const child = spawn(pythonExe, ['-c', WIN32_LOCK_PROBE_SCRIPT, 'hold', lockFilePath], {
    stdio: ['pipe', 'pipe', 'pipe'],
    windowsHide: true,
  });

  await new Promise<void>((resolve, reject) => {
    let stdoutBuf = '';
    let stderrBuf = '';
    child.stdout.on('data', (chunk: Buffer) => {
      stdoutBuf += chunk.toString('utf8');
      if (stdoutBuf.includes('LOCKED')) {
        resolve();
      }
    });
    child.stderr.on('data', (chunk: Buffer) => {
      stderrBuf += chunk.toString('utf8');
    });
    child.once('error', reject);
    child.once('exit', (code) => {
      if (!stdoutBuf.includes('LOCKED')) {
        reject(new Error(`Lock holder exited prematurely with code ${String(code)}: ${stderrBuf}`));
      }
    });
  });

  const release = async (): Promise<void> => {
    if (child.exitCode !== null) return;
    await new Promise<void>((resolve) => {
      child.once('exit', () => resolve());
      try {
        child.stdin.end();
      } catch {
        // Ignore broken pipe
      }
      child.kill();
    });
  };

  return { child, release };
}

test.describe('Workspace Close, .fuse.lock Release, Reopen View Hydration & Lock Contention', () => {
  test('Close Workspace releases .fuse.lock, Recent Card reopens with hydrated DuckDB views, and Link Mode mutation triggers StalenessBanner', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    const authHeaders = { Authorization: `Bearer ${backendToken}` };

    await loadSplinkPreset(page, 'fake_1000');

    // Wait for preset profile background job to finish so project close does not race active jobs
    let projectDir = '';
    await expect
      .poll(async () => {
        const res = await request.get(`${backendUrl}/api/v1/projects/status`, { headers: authHeaders });
        if (res.status() !== 200) return -1;
        const body = (await res.json()) as ProjectStatusBody;
        if (body.project_dir) projectDir = body.project_dir;
        return body.is_open ? (body.active_jobs_count ?? -1) : -1;
      })
      .toBe(0);

    expect(projectDir.length).toBeGreaterThan(0);
    const lockFilePath = path.join(projectDir, '.fuse.lock');
    expect(fs.existsSync(lockFilePath)).toBe(true);
    // While project is open in engine, external exclusive LockFileEx acquisition must fail
    expect(canAcquireExclusiveLock(lockFilePath)).toBe(false);

    // 1. Jump to Stage 0 (Projects) and click Close Workspace
    await page.getByTestId('stage-nav-projects').click();
    await expect(page.getByText('Active Workspace: fake_1000')).toBeVisible();

    const closeResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/projects/close') && r.request().method() === 'POST',
    );
    const listAfterClosePromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/projects') && r.request().method() === 'GET',
    );

    await page.getByTestId('close-workspace-btn').click();
    expect((await closeResPromise).status()).toBe(200);

    const listAfterCloseRes = await listAfterClosePromise;
    expect(listAfterCloseRes.status()).toBe(200);
    const recentProjects = (await listAfterCloseRes.json()) as ProjectSummaryItem[];
    const fakeSummary = recentProjects.find((p) => p.name === 'fake_1000');
    expect(fakeSummary?.row_count).toBe(1000);

    // Assert Stage 1 locks and Active Workspace card unmounts while Recent card stays visible with 1,000 rows
    await expect(page.getByTestId('stage-nav-ingest')).toBeDisabled();
    await expect(page.locator('header').getByText('No project loaded')).toBeVisible();
    await expect(page.getByText('Active Workspace: fake_1000')).toHaveCount(0);

    const recentCard = page
      .locator('.mantine-Card-root')
      .filter({ hasText: 'fake_1000' })
      .filter({ has: page.getByRole('button', { name: 'Open', exact: true }) })
      .first();
    await expect(recentCard).toBeVisible();
    await expect(recentCard.getByText('1,000')).toBeVisible();

    // Verify `.fuse.lock` is released on disk (external exclusive LockFileEx succeeds immediately)
    expect(canAcquireExclusiveLock(lockFilePath)).toBe(true);

    // 2. Click Open on the recent project card -> verify POST /projects/open, GET /projects/stages, and hydrated DuckDB views
    const openResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/projects/open') && r.request().method() === 'POST',
    );
    const stagesResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/projects/stages') && r.request().method() === 'GET',
    );

    await recentCard.getByRole('button', { name: 'Open', exact: true }).click();
    expect((await openResPromise).status()).toBe(200);
    expect((await stagesResPromise).status()).toBe(200);

    await expect(page.getByText('Data Ingestion & Normalization')).toBeVisible({ timeout: 20_000 });
    await expect(page.getByTestId('stage-nav-ingest')).toBeEnabled();

    // Verify hydrated DuckDB views (`src_fake_1000`, `norm_fake_1000`, `profile_fake_1000`) are mounted and queryable
    const sqlHydratedRes = await request.post(`${backendUrl}/api/v1/queries/execute`, {
      headers: authHeaders,
      data: {
        sql: 'SELECT (SELECT count(*) FROM src_fake_1000) AS src_n, (SELECT count(*) FROM norm_fake_1000) AS norm_n, (SELECT count(*) FROM profile_fake_1000) AS prof_n',
      },
    });
    expect(sqlHydratedRes.status()).toBe(200);
    const hydratedCounts = (await sqlHydratedRes.json()) as {
      rows: Array<{ src_n: number; norm_n: number; prof_n: number }>;
    };
    expect(hydratedCounts.rows[0]).toEqual({ src_n: 1000, norm_n: 1000, prof_n: 7 });

    // Also verify UI Profile tab renders hydrated profile columns & sample DataGrid
    await page.getByRole('tab', { name: 'Profile' }).click();
    await expect(page.getByText('Column Quality Profile')).toBeVisible();
    await expect(page.getByRole('region', { name: 'Data Grid' }).first()).toBeVisible();

    // 3. Mutate `active-project-link-mode-select` on Stage 0 -> verify StalenessBanner & Recompute Artifacts navigation
    await page.getByTestId('stage-nav-projects').click();
    await expect(page.getByTestId('active-project-link-mode-select')).toHaveValue('dedupe_only');

    const linkModeSavePromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/projects/settings') && r.request().method() === 'PUT',
    );
    await page.getByTestId('active-project-link-mode-select').selectOption('link_and_dedupe');
    expect((await linkModeSavePromise).status()).toBe(200);

    await page.getByTestId('stage-nav-matching').click();
    await expect(page.getByText('Matching Rules & Model Training')).toBeVisible();

    const stalenessBanner = page
      .getByRole('alert')
      .filter({ hasText: /Downstream Artifacts Stale:.*Link mode changed to link_and_dedupe/i });
    await expect(stalenessBanner).toBeVisible();
    await assertWcag22AA(page, 'Matching stage with StalenessBanner');

    await stalenessBanner.getByRole('button', { name: 'Recompute Artifacts' }).click();
    await expect(page.getByRole('tab', { name: /^Training$/i })).toHaveAttribute('aria-selected', 'true');
    await expect(page.getByText('Splink 5 Training Supervisor')).toBeVisible();
  });

  test('Exclusive Windows LockFileEx on .fuse.lock returns 409 PROJECT_LOCKED ProblemDetails with remediation and UI error toast', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken, entryUrl } = resolveBackendConnection();
    const authHeaders = { Authorization: `Bearer ${backendToken}` };

    const tmpBase = process.env.FUSED_E2E_TMPDIR ?? os.tmpdir();
    const secondProjDir = path.join(tmpBase, `locked_proj_${String(Date.now())}`);
    const lockedProjectName = 'Externally Locked Project';

    // Create a valid second project on disk, then immediately close it so it appears in recent projects unlocked
    const createRes = await request.post(`${backendUrl}/api/v1/projects/create`, {
      headers: authHeaders,
      data: { name: lockedProjectName, path: secondProjDir, description: 'Lock contention E2E' },
    });
    expect(createRes.status()).toBe(200);

    const closeRes = await request.post(`${backendUrl}/api/v1/projects/close`, {
      headers: authHeaders,
    });
    expect(closeRes.status()).toBe(200);

    await page.goto(entryUrl);
    await expect(page.getByText('Workspaces & Projects')).toBeVisible({ timeout: 20_000 });

    const lockedCard = page
      .locator('.mantine-Card-root')
      .filter({ hasText: lockedProjectName })
      .filter({ has: page.getByRole('button', { name: 'Open', exact: true }) })
      .first();
    await expect(lockedCard).toBeVisible();

    const lockFilePath = path.join(secondProjDir, '.fuse.lock');
    const holder = await spawnExclusiveLockHolder(lockFilePath);
    try {
      const openLockedPromise = page.waitForResponse(
        (r) => r.url().endsWith('/api/v1/projects/open') && r.request().method() === 'POST',
      );

      await lockedCard.getByRole('button', { name: 'Open', exact: true }).click();

      const openLockedRes = await openLockedPromise;
      expect(openLockedRes.status()).toBe(409);
      expect(openLockedRes.headers()['content-type']).toContain('application/problem+json');

      const problem = (await openLockedRes.json()) as ProblemDetailsBody;
      expect(problem.code).toBe('PROJECT_LOCKED');
      expect(problem.status).toBe(409);
      expect(typeof problem.remediation).toBe('string');
      expect((problem.remediation ?? '').length).toBeGreaterThan(10);

      // UI surfaces error notification toast cleanly without crashing and stays on Stage 0
      const lockErrorToast = page
        .locator('.mantine-Notification-root')
        .filter({ hasText: /Failed to open project directory:/i })
        .first();
      await expect(lockErrorToast).toBeVisible();
      await expect(lockErrorToast).toContainText(/lock/i);
      await expect(page.getByText('Workspaces & Projects')).toBeVisible();
      await expect(page.getByTestId('stage-nav-ingest')).toBeDisabled();
      await assertWcag22AA(page, 'Projects stage after 409 PROJECT_LOCKED toast');
    } finally {
      await holder.release();
    }
  });
});
