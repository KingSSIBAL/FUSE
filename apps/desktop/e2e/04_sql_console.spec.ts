import type { Page } from '@playwright/test';
import {
  assertWcag22AA,
  assertWcag22AALightAndDark,
  expect,
  loadSplinkPreset,
  resolveBackendConnection,
  test,
} from './helpers';

interface ProjectStatusBody {
  is_open: boolean;
  active_jobs_count?: number;
}

interface QueryExecuteBody {
  columns: string[];
  rows: Array<Record<string, unknown>>;
  row_count: number;
  duration_ms: number;
}

interface ProblemDetailsBody {
  code?: string;
  title?: string;
  detail?: string;
  remediation?: string;
  status?: number;
}

async function setSqlConsoleQuery(page: Page, sqlText: string): Promise<void> {
  const cmEditor = page.locator('.cm-content[aria-label="Read-only DuckDB SQL query"]');
  const fallbackTextarea = page.locator('textarea[aria-label="Read-only DuckDB SQL query"]');

  await expect
    .poll(async () => (await cmEditor.count()) + (await fallbackTextarea.count()))
    .toBeGreaterThan(0);

  if (await cmEditor.isVisible()) {
    await cmEditor.click();
    await page.keyboard.press('Control+A');
    await page.keyboard.press('Backspace');
    await page.keyboard.insertText(sqlText);
  } else {
    await fallbackTextarea.fill(sqlText);
  }
}

test.describe('Global Read-Only DuckDB SQL Console & AST Guardrails', () => {
  test('Opens via Ctrl+K CommandPalette and TopBar, executes GROUP BY query with Light/Dark WCAG 2.2 AA, and blocks DROP VIEW with 403 SQL_READ_ONLY_VIOLATION', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    const authHeaders = { Authorization: `Bearer ${backendToken}` };

    await loadSplinkPreset(page, 'fake_1000');

    // Wait for preset profile background job to finish cleanly
    await expect
      .poll(async () => {
        const res = await request.get(`${backendUrl}/api/v1/projects/status`, { headers: authHeaders });
        if (res.status() !== 200) return -1;
        const body = (await res.json()) as ProjectStatusBody;
        return body.is_open ? (body.active_jobs_count ?? -1) : -1;
      })
      .toBe(0);

    // 1. Verify Ctrl+K CommandPalette opens SqlConsoleModal
    await page.keyboard.press('Control+k');
    const paletteInput = page.getByRole('combobox', { name: 'Search commands or stages' });
    await expect(paletteInput).toBeVisible();
    await paletteInput.fill('Read-Only SQL Console');

    const sqlPaletteOption = page.getByRole('option', { name: /Open Read-Only SQL Console/i });
    await expect(sqlPaletteOption).toBeVisible();
    await sqlPaletteOption.click();

    const modalDialog = page.getByRole('dialog', { name: 'Read-Only DuckDB SQL Console' });
    await expect(modalDialog).toBeVisible();
    await expect(modalDialog.getByText('SELECT / EXPLAIN only')).toBeVisible();

    await modalDialog.getByRole('button', { name: 'Close SQL Console' }).click();
    await expect(modalDialog).toHaveCount(0);

    // 2. Open Global SqlConsoleModal via TopBar button (`data-testid="open-sql-console-btn"`)
    await page.getByTestId('open-sql-console-btn').click();
    await expect(modalDialog).toBeVisible();

    // Run GROUP BY aggregation query against hydrated `src_fake_1000` view
    const groupSql = 'SELECT city, count(*) AS n FROM src_fake_1000 GROUP BY 1 ORDER BY n DESC LIMIT 5';
    await setSqlConsoleQuery(page, groupSql);

    const execValidPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/queries/execute') && r.request().method() === 'POST',
    );
    await modalDialog.getByTestId('run-sql-query-btn').click();

    const execValidRes = await execValidPromise;
    expect(execValidRes.status()).toBe(200);
    const validBody = (await execValidRes.json()) as QueryExecuteBody;
    expect(validBody.columns).toEqual(['city', 'n']);
    expect(validBody.row_count).toBe(5);
    expect(validBody.rows).toHaveLength(5);

    const metaBar = modalDialog.getByTestId('sql-console-meta');
    await expect(metaBar).toContainText('5 rows');
    await expect(metaBar).toContainText('2 columns');

    const modalGrid = modalDialog.getByRole('region', { name: 'Data Grid' });
    await expect(modalGrid).toBeVisible();
    await expect(modalGrid.getByRole('columnheader', { name: 'city' })).toBeVisible();
    await expect(modalGrid.getByRole('columnheader', { name: 'n' })).toBeVisible();
    await expect(modalGrid.locator('tbody tr[role="row"]')).toHaveCount(5);
    await expect(modalGrid.getByText('London')).toBeVisible();

    // Move pointer off newly mounted table rows so `:hover` (`hover:bg-muted`) doesn't skew static contrast sampling
    await page.mouse.move(0, 0);
    await assertWcag22AA(page, 'SqlConsoleModal query results (Light)');

    // 3. Run forbidden mutating DDL (`DROP VIEW src_fake_1000`) -> verify 403 SQL_READ_ONLY_VIOLATION alert + remediation
    await setSqlConsoleQuery(page, 'DROP VIEW src_fake_1000');

    const execForbiddenPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/queries/execute') && r.request().method() === 'POST',
    );
    await modalDialog.getByTestId('run-sql-query-btn').click();

    const execForbiddenRes = await execForbiddenPromise;
    expect(execForbiddenRes.status()).toBe(403);
    expect(execForbiddenRes.headers()['content-type']).toContain('application/problem+json');
    const problemBody = (await execForbiddenRes.json()) as ProblemDetailsBody;
    expect(problemBody.code).toBe('SQL_READ_ONLY_VIOLATION');
    expect(typeof problemBody.remediation).toBe('string');
    expect((problemBody.remediation ?? '').length).toBeGreaterThan(10);

    const errorAlert = modalDialog.getByTestId('sql-console-error-alert');
    await expect(errorAlert).toBeVisible();
    await expect(errorAlert).toContainText('SQL_READ_ONLY_VIOLATION');
    await expect(errorAlert).toContainText('Remediation:');
    await page.mouse.move(0, 0);
    await assertWcag22AA(page, 'SqlConsoleModal 403 SQL_READ_ONLY_VIOLATION alert');

    // Close modal, switch to Dark theme, verify Dark-mode modal WCAG 2.2 AA, and run assertWcag22AALightAndDark
    await modalDialog.getByRole('button', { name: 'Close SQL Console' }).click();
    await expect(modalDialog).toHaveCount(0);

    await page.getByRole('button', { name: 'Toggle light/dark theme' }).click();
    await expect.poll(() => page.evaluate(() => document.documentElement.classList.contains('dark'))).toBe(true);
    await page.getByTestId('open-sql-console-btn').click();
    await expect(modalDialog).toBeVisible();
    await setSqlConsoleQuery(
      page,
      'SELECT "city", count(*) AS "n" FROM "src_fake_1000" GROUP BY 1 ORDER BY 2 DESC LIMIT 5',
    );
    await modalDialog.getByTestId('run-sql-query-btn').click();
    await expect(modalDialog.getByTestId('sql-console-meta')).toContainText('5 rows');
    await page.mouse.move(0, 0);
    await assertWcag22AA(page, 'SqlConsoleModal query results (Dark)');
    await modalDialog.getByRole('button', { name: 'Close SQL Console' }).click();
    await expect(modalDialog).toHaveCount(0);

    await page.mouse.move(0, 0);
    await assertWcag22AALightAndDark(page, 'Stage 1 Profile view after SQL Console queries');
  });
});
