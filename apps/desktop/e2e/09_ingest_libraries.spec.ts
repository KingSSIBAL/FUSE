import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  assertWcag22AALightAndDark,
  expect,
  loadSplinkPreset,
  test,
} from './helpers';

interface SynonymResponseBody {
  id: string;
  category: string;
  term: string;
  canonical: string;
  scope: string;
}

interface CsvImportBody {
  status?: string;
  category?: string;
  count?: number;
}

test.describe('Stage 1 Ingest — Synonym & Acronym Standardization Libraries', () => {
  test('searches global seeds, overrides & atomically upserts in 1 POST, imports & exports CSV, deletes override & passes WCAG 2.2 AA', async ({
    page,
  }) => {
    const tmpBase = process.env.FUSED_E2E_TMPDIR || os.tmpdir();
    const runDir = fs.mkdtempSync(path.join(tmpBase, 'e2e-09-libraries-'));
    const customCsvPath = path.join(runDir, 'custom_synonyms.csv');
    fs.writeFileSync(
      customCsvPath,
      [
        'term,canonical,variants,category',
        'intl,International,"intl,int\'l",company_suffixes',
        'dept,Department,"dept,dept.",company_suffixes',
      ].join('\n'),
      'utf8',
    );

    // 1. Load `fake_1000` and open `Libraries` tab
    await loadSplinkPreset(page, 'fake_1000');
    await page.getByRole('tab', { name: 'Libraries' }).click();
    await expect(page.getByText('Synonym & Acronym Standardization Libraries')).toBeVisible();

    const entriesRegion = page.getByRole('region', { name: 'Synonym entries' });
    await expect(entriesRegion).toBeVisible({ timeout: 15_000 });

    // 2. Search global seeds (`limited`) and click `Override` on Global Seed `ltd`
    const searchInput = page.getByRole('textbox', { name: 'Search synonyms' });
    const searchResPromise = page.waitForResponse(
      (r) =>
        r.url().includes('/api/v1/libraries/synonyms') &&
        r.url().includes('query=limited') &&
        r.request().method() === 'GET',
    );
    await searchInput.fill('limited');
    expect((await searchResPromise).status()).toBe(200);

    const overrideLtdBtn = page.getByTestId('override-seed-ltd-btn');
    await expect(overrideLtdBtn).toBeVisible();
    await overrideLtdBtn.click();

    const categorySelect = page.getByLabel('Synonym category');
    const rawInput = page.getByRole('textbox', { name: 'Raw synonym variant' });
    const canonInput = page.getByRole('textbox', { name: 'Canonical replacement term' });
    await expect(categorySelect).toHaveValue('company_suffixes');
    await expect(rawInput).toHaveValue('ltd');
    await expect(canonInput).toHaveValue('Limited');

    // 3. Add `limited` -> `Ltd` in `company_suffixes`, then update `limited` -> `Limited_Custom` in 1 atomic `POST`
    await rawInput.fill('limited');
    await canonInput.fill('Ltd');
    const createOverridePromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/libraries/synonyms') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Add Override' }).click();
    const createRes = await createOverridePromise;
    expect(createRes.status()).toBe(201);
    const createdEntry = (await createRes.json()) as SynonymResponseBody;
    expect(createdEntry.term).toBe('limited');
    expect(createdEntry.canonical).toBe('Ltd');
    expect(createdEntry.category).toBe('company_suffixes');
    expect(createdEntry.scope).toBe('project');
    await expect(page.getByText('Added project synonym override: "limited" → "Ltd".')).toBeVisible();

    // Update `limited` -> `Limited_Custom` and assert atomic upsert in 1 POST (0 DELETEs)
    let upsertPostCount = 0;
    let upsertDeleteCount = 0;
    const trackUpsertReqs = (req: { url: () => string; method: () => string }): void => {
      if (!req.url().includes('/api/v1/libraries/synonyms')) return;
      if (req.method() === 'POST') upsertPostCount += 1;
      if (req.method() === 'DELETE') upsertDeleteCount += 1;
    };
    page.on('request', trackUpsertReqs);

    await categorySelect.selectOption('company_suffixes');
    await rawInput.fill('limited');
    await canonInput.fill('Limited_Custom');
    const upsertResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/libraries/synonyms') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Add Override' }).click();
    const upsertRes = await upsertResPromise;
    expect(upsertRes.status()).toBe(201);
    const upsertedEntry = (await upsertRes.json()) as SynonymResponseBody;
    expect(upsertedEntry.id).toBe(createdEntry.id);
    expect(upsertedEntry.canonical).toBe('Limited_Custom');
    await expect(
      page.getByText('Added project synonym override: "limited" → "Limited_Custom".'),
    ).toBeVisible();
    page.off('request', trackUpsertReqs);

    expect(upsertPostCount).toBe(1);
    expect(upsertDeleteCount).toBe(0);
    await expect(entriesRegion.getByText('Limited_Custom')).toBeVisible();

    // 4. Import custom `.csv` via UI (`import-library-csv-btn` -> `POST /api/v1/libraries/import-csv`)
    await page.evaluate((csvFile) => {
      (window as unknown as { __TAURI_INTERNALS__: unknown }).__TAURI_INTERNALS__ = {
        invoke: (cmd: string) => {
          if (cmd === 'plugin:dialog|open') return Promise.resolve(csvFile);
          return Promise.reject(new Error(`Unexpected Tauri command: ${cmd}`));
        },
      };
    }, customCsvPath);

    const importCsvPromise = page.waitForResponse(
      (r) => r.url().includes('/api/v1/libraries/import-csv') && r.request().method() === 'POST',
    );
    await page.getByTestId('import-library-csv-btn').click();
    const importRes = await importCsvPromise;
    expect(importRes.status()).toBe(200);
    const importBody = (await importRes.json()) as CsvImportBody;
    expect(importBody.status).toBe('imported');
    expect(importBody.count).toBe(2);
    await expect(page.getByText(/Imported 2 library entries/i)).toBeVisible();

    // Verify imported `intl` -> `International` appears in UI
    const intlSearchPromise = page.waitForResponse(
      (r) =>
        r.url().includes('/api/v1/libraries/synonyms') &&
        r.url().includes('query=intl') &&
        r.request().method() === 'GET',
    );
    await searchInput.fill('intl');
    expect((await intlSearchPromise).status()).toBe(200);
    await expect(entriesRegion.getByText('International')).toBeVisible();

    // 5. Export CSV via `export-library-csv-btn` (`GET /api/v1/libraries/export-csv`)
    const exportGetPromise = page.waitForResponse(
      (r) => r.url().includes('/api/v1/libraries/export-csv') && r.request().method() === 'GET',
    );
    const downloadPromise = page.waitForEvent('download');
    await page.getByTestId('export-library-csv-btn').click();

    const [exportRes, download] = await Promise.all([exportGetPromise, downloadPromise]);
    expect(exportRes.status()).toBe(200);
    expect(exportRes.headers()['content-type']).toContain('text/csv');
    const exportedCsvText = await exportRes.text();
    expect(exportedCsvText).toContain('Limited_Custom');
    expect(exportedCsvText).toContain('International');
    expect(download.suggestedFilename()).toBe('library_all.csv');
    await expect(page.getByText('Exported synonym library CSV.')).toBeVisible();

    // 6. Delete the project override (`DELETE /api/v1/libraries/synonyms/{id}`)
    const reSearchLimitedPromise = page.waitForResponse(
      (r) =>
        r.url().includes('/api/v1/libraries/synonyms') &&
        r.url().includes('query=limited') &&
        r.request().method() === 'GET',
    );
    await searchInput.fill('limited');
    expect((await reSearchLimitedPromise).status()).toBe(200);

    const deleteBtn = page.getByRole('button', { name: 'Delete mapping limited' });
    await expect(deleteBtn).toBeVisible();
    const deleteResPromise = page.waitForResponse(
      (r) =>
        r.url().includes(`/api/v1/libraries/synonyms/${encodeURIComponent(createdEntry.id)}`) &&
        r.request().method() === 'DELETE',
    );
    await deleteBtn.click();
    expect((await deleteResPromise).status()).toBe(204);
    await expect(page.getByText('Deleted library entry.')).toBeVisible();
    await expect(deleteBtn).toHaveCount(0);

    // Clear search and run Light & Dark WCAG 2.2 AA audit
    await searchInput.fill('');
    await expect(entriesRegion.getByText('International')).toBeVisible();
    await assertWcag22AALightAndDark(page, 'Ingest Libraries tab');
  });
});
