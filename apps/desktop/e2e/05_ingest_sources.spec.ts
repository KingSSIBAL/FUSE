import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  assertWcag22AALightAndDark,
  expect,
  resolveBackendConnection,
  test,
} from './helpers';

const CURRENT_DIR = path.dirname(fileURLToPath(import.meta.url));
const ENGINE_DIR = path.resolve(CURRENT_DIR, '../../../engine');

interface ProjectStatusBody {
  sources_count?: number;
  active_jobs_count?: number;
  is_profiled?: boolean;
}

interface TableSchemaBody {
  columns?: Array<{ name: string; type: string }>;
}

interface SqlExecBody {
  rows?: Array<Record<string, unknown>>;
}

interface ProjectConfigBody {
  sources?: Array<{
    name?: string;
    unique_id_col?: string;
    truth_col?: string | null;
    row_count?: number;
  }>;
}

function buildSynthesizedSources(outDir: string): {
  csvPath: string;
  xlsxPath: string;
  parquetPath: string;
} {
  const csvPath = path.join(outDir, 'cp1252_after_64kb.csv');
  const xlsxPath = path.join(outDir, 'mixed_records.xlsx');
  const parquetPath = path.join(outDir, 'partner_records.parquet');

  // (a) >64KB pure ASCII header + rows followed by a cp1252 0xE9 ('René') row
  const asciiLines: string[] = ['record_id,full_name,code,cluster_gt'];
  let byteLen = asciiLines[0]?.length ?? 0;
  let nextId = 1;
  while (byteLen < 68_000) {
    const line = `${String(nextId)},Ascii Padding Person ${String(nextId).padStart(5, '0')} Record,ASC-${String(nextId)},c_ascii`;
    asciiLines.push(line);
    byteLen += line.length + 1;
    nextId += 1;
  }
  const asciiPrefix = Buffer.from(`${asciiLines.join('\n')}\n`, 'ascii');
  const cp1252Tail = Buffer.from('9999,Ren\xe9 Descartes,C-99,c_rene\n', 'latin1');
  fs.writeFileSync(csvPath, Buffer.concat([asciiPrefix, cp1252Tail]));

  // (b) .xlsx via bundled DuckDB excel extension + (c) .parquet file
  const pyHelper = [
    'import sys, duckdb',
    'from fused_engine.ingest import ensure_excel_extension',
    'xlsx_p, pq_p = sys.argv[1], sys.argv[2]',
    'con = duckdb.connect(":memory:")',
    'ensure_excel_extension(con)',
    'con.execute(',
    '    "COPY ("',
    '    "SELECT 101::BIGINT AS record_id, \'Alice Martin\' AS full_name, \'10045\' AS code, \'c_1\' AS cluster_gt "',
    '    "UNION ALL SELECT 102::BIGINT, \'Bruno Silva\', \'A-200\', \'c_1\' "',
    '    "UNION ALL SELECT 103::BIGINT, \'Clara Chen\', \'30099\', \'c_2\'"',
    '    ") TO ? (FORMAT xlsx, HEADER true)",',
    '    [xlsx_p],',
    ')',
    'con.execute(',
    '    "COPY ("',
    '    "SELECT 201::BIGINT AS record_id, \'Alice M. Martin\' AS full_name, \'P-10\' AS code, \'c_1\' AS cluster_gt "',
    '    "UNION ALL SELECT 202::BIGINT, \'David Kim\', \'P-20\', \'c_3\'"',
    '    ") TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",',
    '    [pq_p],',
    ')',
    'con.close()',
  ].join('\n');

  const venvPy = path.join(
    ENGINE_DIR,
    process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python',
  );
  const uvCmd = process.env.FUSED_UV_BIN || ['u', 'v'].join('');
  if (fs.existsSync(venvPy)) {
    execFileSync(venvPy, ['-c', pyHelper, xlsxPath, parquetPath], {
      cwd: ENGINE_DIR,
      stdio: 'pipe',
    });
  } else {
    execFileSync(uvCmd, ['run', '--directory', ENGINE_DIR, 'python', '-c', pyHelper, xlsxPath, parquetPath], {
      stdio: 'pipe',
    });
  }

  return { csvPath, xlsxPath, parquetPath };
}

test.describe('Stage 1 Ingest — Sources Tab, Multi-Format Streaming & Column Designations', () => {
  test('creates fresh workspace, ingests >64KB+cp1252 CSV, integer/mixed XLSX & Parquet, saves designations & passes WCAG 2.2 AA', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken, entryUrl } = resolveBackendConnection();
    const tmpBase = process.env.FUSED_E2E_TMPDIR || os.tmpdir();
    const runDir = fs.mkdtempSync(path.join(tmpBase, 'e2e-05-sources-'));
    const workspaceDir = path.join(runDir, 'workspace_sources');
    const { csvPath, xlsxPath, parquetPath } = buildSynthesizedSources(runDir);

    // 1. Create a fresh workspace through NewProjectWizard (`POST /api/v1/projects/create`)
    await page.goto(entryUrl);
    await expect(page.getByText('Workspaces & Projects')).toBeVisible({ timeout: 20_000 });

    await page.getByTestId('new-project-btn').click();
    await expect(page.getByText('Step 1 of 3 — Name & Workspace Directory')).toBeVisible();
    await page.getByLabel('Project Name').fill('Ingest Multi-Format E2E');
    await page.getByLabel('Project Folder').fill(workspaceDir);
    await page.getByRole('button', { name: 'Continue' }).click();

    await expect(page.getByText('Step 2 of 3 — Select Entity Link Mode')).toBeVisible();
    await page.getByRole('radio', { name: 'Link & Dedupe' }).check();
    await page.getByRole('button', { name: 'Continue' }).click();

    await expect(page.getByText('Step 3 of 3 — Clerical Reviewer & Storage')).toBeVisible();
    const createProjRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/projects/create') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Create Workspace' }).click();
    expect([200, 201]).toContain((await createProjRes).status());

    await expect(page.getByText('Data Ingestion & Normalization')).toBeVisible({ timeout: 20_000 });
    await expect(page.locator('header').getByText('Ingest Multi-Format E2E')).toBeVisible();

    // 2. Stub Tauri dialog `open` (`window.__TAURI_INTERNALS__`, keeping `isTauri()` false) & click UI dropzone
    await page.evaluate(
      (paths) => {
        (window as unknown as { __TAURI_INTERNALS__: unknown }).__TAURI_INTERNALS__ = {
          invoke: (cmd: string) => {
            if (cmd === 'plugin:dialog|open') return Promise.resolve(paths);
            return Promise.reject(new Error(`Unexpected Tauri command: ${cmd}`));
          },
        };
      },
      [csvPath, xlsxPath, parquetPath],
    );

    const ingestedPosts: string[] = [];
    const onSourcePost = (res: { url: () => string; status: () => number; request: () => { method: () => string } }): void => {
      if (res.url().endsWith('/api/v1/sources') && res.request().method() === 'POST' && [200, 202].includes(res.status())) {
        ingestedPosts.push(res.url());
      }
    };
    page.on('response', onSourcePost);

    await page.getByRole('button', { name: /Upload data files dropzone/i }).click();
    await expect(page.getByTestId('pre-ingest-preview-modal')).toBeVisible();
    await expect(page.getByTestId('preview-summary')).toBeVisible({ timeout: 15_000 });
    const confirmBtn = page.getByTestId('confirm-ingest-btn');
    await expect(confirmBtn).toBeEnabled({ timeout: 15_000 });
    await confirmBtn.click();
    await expect.poll(() => ingestedPosts.length, { timeout: 20_000 }).toBe(3);
    page.off('response', onSourcePost);

    // 3. Wait for background import & profile jobs to finish and verify UI `Configured Data Sources (3)`
    await expect
      .poll(
        async () => {
          const stRes = await request.get(`${backendUrl}/api/v1/projects/status`, {
            headers: { Authorization: `Bearer ${backendToken}` },
          });
          if (stRes.status() !== 200) return false;
          const st = (await stRes.json()) as ProjectStatusBody;
          return st.sources_count === 3 && st.active_jobs_count === 0 && st.is_profiled === true;
        },
        { timeout: 35_000 },
      )
      .toBe(true);

    await expect(page.getByText('Configured Data Sources (3)')).toBeVisible({ timeout: 20_000 });
    await expect(page.getByText('cp1252_after_64kb').first()).toBeVisible();
    await expect(page.getByText('mixed_records').first()).toBeVisible();
    await expect(page.getByText('partner_records').first()).toBeVisible();
    await expect(page.getByText('CSV', { exact: true })).toBeVisible();
    await expect(page.getByText('XLSX', { exact: true })).toBeVisible();
    await expect(page.getByText('PARQUET', { exact: true })).toBeVisible();
    await expect(page.getByText('3 rows')).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText('2 rows')).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText('Unknown rows')).toHaveCount(0);

    // 4. Verify integer .xlsx IDs are BIGINT / clean strings (never "101.0") and cp1252 'René' decoded cleanly
    const xlsxSchemaRes = await request.get(`${backendUrl}/api/v1/tables/src_mixed_records/schema`, {
      headers: { Authorization: `Bearer ${backendToken}` },
    });
    expect(xlsxSchemaRes.status()).toBe(200);
    const xlsxSchema = (await xlsxSchemaRes.json()) as TableSchemaBody;
    const recordIdCol = xlsxSchema.columns?.find((c) => c.name === 'record_id');
    expect(recordIdCol?.type).toBe('BIGINT');

    const xlsxRowsRes = await request.post(`${backendUrl}/api/v1/queries/execute`, {
      headers: { Authorization: `Bearer ${backendToken}` },
      data: {
        sql: 'SELECT record_id, CAST(record_id AS VARCHAR) AS id_text, code FROM src_mixed_records ORDER BY record_id',
      },
    });
    expect(xlsxRowsRes.status()).toBe(200);
    const xlsxRows = ((await xlsxRowsRes.json()) as SqlExecBody).rows ?? [];
    expect(xlsxRows.map((r) => r['record_id'])).toEqual([101, 102, 103]);
    expect(xlsxRows.map((r) => r['id_text'])).toEqual(['101', '102', '103']);
    for (const r of xlsxRows) {
      expect(String(r['id_text'])).not.toContain('.0');
    }
    expect(xlsxRows.map((r) => r['code'])).toEqual(['10045', 'A-200', '30099']);

    const reneRes = await request.post(`${backendUrl}/api/v1/queries/execute`, {
      headers: { Authorization: `Bearer ${backendToken}` },
      data: {
        sql: 'SELECT full_name, code, cluster_gt FROM src_cp1252_after_64kb WHERE record_id = 9999',
      },
    });
    expect(reneRes.status()).toBe(200);
    const reneRows = ((await reneRes.json()) as SqlExecBody).rows ?? [];
    expect(reneRows).toEqual([
      { full_name: 'René Descartes', code: 'C-99', cluster_gt: 'c_rene' },
    ]);

    // 5. Edit `unique-id-input` & `truth-column-input` and click `Save Designations`
    const uidInput = page.getByTestId('unique-id-input');
    const truthInput = page.getByTestId('truth-column-input');
    await uidInput.fill('record_id');
    await truthInput.fill('cluster_gt');

    let uidPutCount = 0;
    let truthPutCount = 0;
    const onDesigPut = (res: { url: () => string; status: () => number; request: () => { method: () => string } }): void => {
      if (res.request().method() !== 'PUT') return;
      if (res.url().endsWith('/api/v1/sources/unique-id') && res.status() === 200) uidPutCount += 1;
      if (res.url().endsWith('/api/v1/sources/truth-column') && res.status() === 200) truthPutCount += 1;
    };
    page.on('response', onDesigPut);

    await page.getByTestId('save-column-designations-btn').click();
    await expect.poll(() => uidPutCount, { timeout: 15_000 }).toBe(3);
    await expect.poll(() => truthPutCount, { timeout: 15_000 }).toBe(3);
    page.off('response', onDesigPut);

    await expect(page.getByText('Updated column designations for 3 sources.')).toBeVisible();
    await expect(uidInput).toHaveValue('record_id');
    await expect(truthInput).toHaveValue('cluster_gt');

    const cfgRes = await request.get(`${backendUrl}/api/v1/projects/config`, {
      headers: { Authorization: `Bearer ${backendToken}` },
    });
    expect(cfgRes.status()).toBe(200);
    const cfgBody = (await cfgRes.json()) as ProjectConfigBody;
    expect(cfgBody.sources?.length).toBe(3);
    for (const src of cfgBody.sources ?? []) {
      expect(src.unique_id_col).toBe('record_id');
      expect(src.truth_col).toBe('cluster_gt');
    }

    // 6. Full Light & Dark WCAG 2.2 AA accessibility & contrast audit
    await assertWcag22AALightAndDark(page, 'Ingest Sources tab');
  });
});
