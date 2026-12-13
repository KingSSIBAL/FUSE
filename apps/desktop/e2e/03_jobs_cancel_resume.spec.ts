import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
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
}

interface GridQueryBody {
  table_name: string;
  offset: number;
  limit: number;
  sort_col?: string;
  sort_dir?: 'asc' | 'desc';
}

interface GridQueryResponse {
  table_name: string;
  columns: string[];
  rows: Array<Record<string, unknown>>;
  total_rows: number;
  offset: number;
  limit: number;
}

interface JobSubmitBody {
  job_id: string;
  message: string;
}

interface JobStatusBody {
  id: string;
  kind: string;
  status: string;
}

interface PagedJobsBody {
  rows?: JobStatusBody[];
}

interface ProblemDetailsBody {
  code?: string;
  remediation?: string;
}

function resolvePythonExecutable(): string {
  const rel =
    process.platform === 'win32'
      ? '../../engine/.venv/Scripts/python.exe'
      : '../../engine/.venv/bin/python';
  const engineVenvPython = path.resolve(process.cwd(), rel);
  if (fs.existsSync(engineVenvPython)) {
    return engineVenvPython;
  }
  return process.platform === 'win32' ? 'python' : 'python3';
}

function seedOrphanRunningJobInSqlite(sqlitePath: string, jobId: string): void {
  const pythonExe = resolvePythonExecutable();
  const script = [
    'import sqlite3, sys',
    'con = sqlite3.connect(sys.argv[1])',
    'con.execute("UPDATE jobs SET status = \'running\', finished_at = NULL, error = NULL WHERE id = ?", (sys.argv[2],))',
    'con.commit()',
    'con.close()',
  ].join('\n');
  const res = spawnSync(pythonExe, ['-c', script, sqlitePath, jobId], {
    stdio: 'pipe',
    windowsHide: true,
  });
  if (res.status !== 0) {
    throw new Error(`Failed to update job status in SQLite: ${res.stderr.toString('utf8')}`);
  }
}

test.describe('historical_50k Unsorted >10k Grid Paging & Background Job Cancel / Resume / Recovery', () => {
  test('historical_50k pages past offset 10,000 unsorted, cancels & resumes training in JobDrawer, and hydrates interrupted jobs on reopen', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    const authHeaders = { Authorization: `Bearer ${backendToken}` };

    await loadSplinkPreset(page, 'historical_50k');

    // Wait for initial historical_50k profile job to complete so FIFO worker queue is idle
    let projectDir = '';
    await expect
      .poll(
        async () => {
          const res = await request.get(`${backendUrl}/api/v1/projects/status`, { headers: authHeaders });
          if (res.status() !== 200) return -1;
          const body = (await res.json()) as ProjectStatusBody;
          if (body.project_dir) projectDir = body.project_dir;
          return body.is_open ? (body.active_jobs_count ?? -1) : -1;
        },
        { timeout: 45_000 },
      )
      .toBe(0);

    // 1. Verify SampleRecordsCard / DataGrid on historical_50k (50,578 rows) pages past offset 10,000 unsorted
    await page.getByRole('tab', { name: 'Profile' }).click();
    await expect(page.getByText('Sample Records Preview (historical_50k)')).toBeVisible({ timeout: 20_000 });
    await expect(page.getByText('Showing 1–10 of 50,578 rows')).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText('Page 1 of 5058')).toBeVisible();
    await expect(page.getByText(/Reached 10,000-row sorted inspection cap/i)).toHaveCount(0);

    // Verify unsorted POST /api/v1/grid/query at offset 10,050 succeeds while sorted offset 10,050 enforces P-08 cap
    const unsortedDeepRes = await request.post(`${backendUrl}/api/v1/grid/query`, {
      headers: authHeaders,
      data: { table_name: 'src_historical_50k', offset: 10_050, limit: 50 },
    });
    expect(unsortedDeepRes.status()).toBe(200);
    const unsortedDeepJson = (await unsortedDeepRes.json()) as GridQueryResponse;
    expect(unsortedDeepJson.total_rows).toBe(50_578);
    expect(unsortedDeepJson.offset).toBe(10_050);
    expect(unsortedDeepJson.rows).toHaveLength(50);

    const sortedCapRes = await request.post(`${backendUrl}/api/v1/grid/query`, {
      headers: authHeaders,
      data: {
        table_name: 'src_historical_50k',
        offset: 10_050,
        limit: 50,
        sort_col: 'unique_id',
        sort_dir: 'asc',
      },
    });
    expect(sortedCapRes.status()).toBe(400);
    const sortedCapProblem = (await sortedCapRes.json()) as ProblemDetailsBody;
    expect(sortedCapProblem.code).toBe('SORTED_OFFSET_CAP_EXCEEDED');

    // Also verify SampleRecordsCard UI paging renders real >10,000 offset records from DuckDB without hitting sorted cap
    let forwardedDeepOffset = false;
    await page.route('**/api/v1/grid/query', async (route) => {
      const reqBody = route.request().postDataJSON() as GridQueryBody;
      if (!reqBody.sort_col && reqBody.offset > 0 && !forwardedDeepOffset) {
        forwardedDeepOffset = true;
        await route.continue({
          postData: JSON.stringify({ ...reqBody, offset: 10_050 }),
        });
        return;
      }
      await route.continue();
    });

    const uiPageResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/grid/query') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Next page' }).click();
    const uiPageRes = await uiPageResPromise;
    expect(uiPageRes.status()).toBe(200);
    expect(forwardedDeepOffset).toBe(true);
    await expect(page.getByText('Page 2 of 5058')).toBeVisible();
    await expect(page.getByText(/Reached 10,000-row sorted inspection cap/i)).toHaveCount(0);
    await page.unroute('**/api/v1/grid/query');

    // 2. Trigger a multi-iteration POST /api/v1/training/run job, open JobDrawer, click Cancel Task -> Cancelled -> Resume Task
    await page.getByTestId('stage-nav-matching').click();
    await page.getByRole('tab', { name: /^Training$/i }).click();
    await expect(page.getByText('Splink 5 Training Supervisor')).toBeVisible();

    await page.getByTestId('training-options-toggle').click();
    const maxIterInput = page.getByRole('textbox', { name: 'Max EM iterations' });
    await expect(maxIterInput).toBeVisible();
    await maxIterInput.fill('400');

    const tolInput = page.getByRole('textbox', { name: 'EM convergence tolerance' });
    await tolInput.fill('0.000001');

    // Disable fast shortcuts so 50k-row training runs long enough for deterministic interactive cancellation
    const fixUSwitch = page.getByRole('switch', { name: 'Fix u probabilities during EM' });
    if (await fixUSwitch.isChecked()) {
      await page.getByText('Fix u probabilities during EM').click();
      await expect(fixUSwitch).not.toBeChecked();
    }
    const fastEmSwitch = page.getByRole('switch', { name: 'Estimate EM without term frequencies' });
    if (await fastEmSwitch.isChecked()) {
      await page.getByText('Estimate EM without term frequencies (faster)').click();
      await expect(fastEmSwitch).not.toBeChecked();
    }

    const trainRunPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/training/run') && r.request().method() === 'POST',
    );
    await page.getByTestId('start-training-btn').click();
    const trainRunRes = await trainRunPromise;
    expect(trainRunRes.status()).toBe(202);
    const { job_id: trainJobId } = (await trainRunRes.json()) as JobSubmitBody;
    expect(trainJobId.length).toBeGreaterThan(0);

    // Open JobDrawer via JobBar button (`Open job drawer`)
    await page.getByRole('button', { name: 'Open job drawer' }).click();
    const drawer = page.getByRole('region', { name: 'Background Tasks Drawer' });
    await expect(drawer).toBeVisible();

    const cancelBtn = drawer.getByRole('button', { name: 'Cancel Task' }).first();
    await expect(cancelBtn).toBeVisible({ timeout: 15_000 });

    const cancelResPromise = page.waitForResponse(
      (r) =>
        r.url().endsWith(`/api/v1/jobs/${encodeURIComponent(trainJobId)}/cancel`) &&
        r.request().method() === 'POST',
    );
    await cancelBtn.click();
    expect((await cancelResPromise).status()).toBe(200);

    // Assert status transitions to Cancelled and Resume Task button mounts
    const trainJobCard = drawer
      .locator('div')
      .filter({ has: page.locator(`button[title="Copy Job ID: ${trainJobId}"]`) })
      .first();
    await expect(trainJobCard.getByText('Cancelled', { exact: true })).toBeVisible({ timeout: 20_000 });
    const resumeBtn = trainJobCard.getByRole('button', { name: 'Resume Task' });
    await expect(resumeBtn).toBeVisible();
    await assertWcag22AA(page, 'JobDrawer with Cancelled job and Resume Task');

    // Click Resume Task (`POST /api/v1/jobs/{id}/resume`) and assert job resumes execution
    const resumeResPromise = page.waitForResponse(
      (r) =>
        r.url().endsWith(`/api/v1/jobs/${encodeURIComponent(trainJobId)}/resume`) &&
        r.request().method() === 'POST',
    );
    await resumeBtn.click();
    expect((await resumeResPromise).status()).toBe(200);

    // Cancel the resumed heavy 400-iteration job once it re-enters Running/Queued so test teardown is crisp
    const cancelResumedBtn = trainJobCard.getByRole('button', { name: 'Cancel Task' });
    await expect(cancelResumedBtn).toBeVisible({ timeout: 15_000 });
    const secondCancelPromise = page.waitForResponse(
      (r) =>
        r.url().endsWith(`/api/v1/jobs/${encodeURIComponent(trainJobId)}/cancel`) &&
        r.request().method() === 'POST',
    );
    await cancelResumedBtn.click();
    expect((await secondCancelPromise).status()).toBe(200);
    await expect(trainJobCard.getByText('Cancelled', { exact: true })).toBeVisible({ timeout: 20_000 });

    // Close drawer before navigating to Stage 0
    await drawer.getByRole('button', { name: 'Close background tasks drawer' }).click();

    // 3. Verify crash-recovered `interrupted` job hydration (`GET /api/v1/jobs` on project open)
    await expect
      .poll(async () => {
        const res = await request.get(`${backendUrl}/api/v1/projects/status`, { headers: authHeaders });
        const body = (await res.json()) as ProjectStatusBody;
        return body.active_jobs_count ?? -1;
      })
      .toBe(0);

    await page.getByTestId('stage-nav-projects').click();
    const closeProjPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/projects/close') && r.request().method() === 'POST',
    );
    await page.getByTestId('close-workspace-btn').click();
    expect((await closeProjPromise).status()).toBe(200);

    // Simulate an abrupt process crash by marking the persisted job row `running` while closed
    seedOrphanRunningJobInSqlite(path.join(projectDir, 'project.sqlite'), trainJobId);

    const jobsHydratePromise = page.waitForResponse(
      (r) => r.url().includes('/api/v1/jobs') && !r.url().includes('/events') && r.request().method() === 'GET',
    );
    const histCard = page
      .locator('.mantine-Card-root')
      .filter({ hasText: 'historical_50k' })
      .filter({ has: page.getByRole('button', { name: 'Open', exact: true }) })
      .first();
    await histCard.getByRole('button', { name: 'Open', exact: true }).click();

    const jobsHydrateRes = await jobsHydratePromise;
    expect(jobsHydrateRes.status()).toBe(200);
    const hydratedPayload = (await jobsHydrateRes.json()) as PagedJobsBody;
    const recoveredJob = hydratedPayload.rows?.find((j) => j.id === trainJobId);
    expect(recoveredJob?.status).toBe('interrupted');

    await page.getByRole('button', { name: 'Open job drawer' }).click();
    const reopenedDrawer = page.getByRole('region', { name: 'Background Tasks Drawer' });
    await expect(reopenedDrawer).toBeVisible();
    await expect(reopenedDrawer.getByText('Interrupted').first()).toBeVisible();
    await expect(reopenedDrawer.getByRole('button', { name: 'Resume Task' }).first()).toBeVisible();
  });
});
