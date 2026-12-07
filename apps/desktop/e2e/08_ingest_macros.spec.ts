import {
  assertWcag22AA,
  expect,
  loadSplinkPreset,
  resolveBackendConnection,
  test,
} from './helpers';

interface MacroStepPayload {
  type: string;
  enabled: boolean;
  params?: Record<string, unknown>;
}

interface MacroDefPayload {
  id: string;
  name: string;
  input_column: string;
  output_column: string;
  steps: MacroStepPayload[];
}

interface TableSchemaBody {
  columns?: Array<{ name: string; type: string }>;
}

interface SqlExecBody {
  rows?: Array<{
    fn_type: string;
    dmeta_type: string;
    first_name: string;
    first_name_dmeta: unknown;
  }>;
}

test.describe('Stage 1 Ingest — Macro Step Chain, Derived Phonetic Columns & SQL Guard', () => {
  test('adds Synonym Lookup + derived Double Metaphone, rejects DROP TABLE custom SQL, previews diffs & materializes norm_fake_1000', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();

    // 1. Load `fake_1000` and open `Macro Chain` tab
    await loadSplinkPreset(page, 'fake_1000');
    await page.getByRole('tab', { name: 'Macro Chain' }).click();
    await expect(page.getByText(/Macro Step Chain:/)).toBeVisible();

    // Select `first_name` column in the column rail
    const firstNameColBtn = page
      .locator('button[aria-pressed]')
      .filter({ hasText: /^first_name\d*$/ })
      .first();
    await expect(firstNameColBtn).toBeVisible({ timeout: 15_000 });
    await firstNameColBtn.click();
    await expect(firstNameColBtn).toHaveAttribute('aria-pressed', 'true');

    // 2. Add `+ Synonym Lookup` on `first_name`
    const addSynPut = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/normalize/macros') && r.request().method() === 'PUT',
    );
    await page.getByRole('button', { name: '+ Synonym Lookup' }).click();
    expect((await addSynPut).status()).toBe(200);
    await expect(page.getByText('Added "Synonym Lookup" to normalization pipeline.')).toBeVisible();

    // 3. Add `Double Metaphone` -> creates derived `first_name_dmeta` (never overwriting scalar `first_name`)
    const addDmetaPut = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/normalize/macros') && r.request().method() === 'PUT',
    );
    await page.getByLabel('Add built-in macro preset').selectOption('double_metaphone');
    const dmetaRes = await addDmetaPut;
    expect(dmetaRes.status()).toBe(200);

    const savedMacros = dmetaRes.request().postDataJSON() as MacroDefPayload[];
    const scalarFirstNameMacro = savedMacros.find((m) => m.output_column === 'first_name');
    const derivedDmetaMacro = savedMacros.find((m) => m.output_column === 'first_name_dmeta');

    expect(scalarFirstNameMacro).toBeDefined();
    expect(scalarFirstNameMacro?.input_column).toBe('first_name');
    expect(scalarFirstNameMacro?.steps.some((s) => s.type === 'double_metaphone')).toBe(false);
    expect(scalarFirstNameMacro?.steps.some((s) => s.type === 'synonym_replace')).toBe(true);

    expect(derivedDmetaMacro).toBeDefined();
    expect(derivedDmetaMacro?.input_column).toBe('first_name');
    expect(derivedDmetaMacro?.output_column).toBe('first_name_dmeta');
    expect(derivedDmetaMacro?.steps.map((s) => s.type)).toEqual(['double_metaphone']);

    const derivedBar = page.getByTestId('derived-columns-bar');
    await expect(derivedBar).toBeVisible();
    await expect(
      derivedBar.getByRole('button', { name: 'first_name_dmeta', exact: true }),
    ).toBeVisible();

    // 4. Custom SQL validation: `DROP TABLE` rejected -> valid `trim({col})` accepted
    const addCustomPut = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/normalize/macros') && r.request().method() === 'PUT',
    );
    await page.getByRole('button', { name: 'Add Custom Step' }).click();
    expect((await addCustomPut).status()).toBe(200);

    const customSqlInput = page.getByRole('textbox', { name: 'Custom SQL expression' });
    await expect(customSqlInput).toBeVisible();

    const badPreviewPromise = page.waitForResponse(
      (r) =>
        r.url().endsWith('/api/v1/normalize/macros/preview') &&
        r.request().method() === 'POST' &&
        r.status() >= 400,
    );
    const badPutPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/normalize/macros') && r.request().method() === 'PUT',
    );
    await customSqlInput.fill('DROP TABLE src_fake_1000');
    await customSqlInput.press('Enter');

    const [badPutRes, badPreviewRes] = await Promise.all([badPutPromise, badPreviewPromise]);
    expect(badPutRes.status()).toBeGreaterThanOrEqual(400);
    expect(badPutRes.status()).toBeLessThan(500);
    expect(badPreviewRes.status()).toBeGreaterThanOrEqual(400);
    expect(badPreviewRes.status()).toBeLessThan(500);
    await expect(page.getByTestId('macro-preview-error')).toBeVisible();

    // Replace with valid `trim({col})` -> accepted by both PUT /macros and POST /macros/preview
    const validPreviewPromise = page.waitForResponse(
      (r) =>
        r.url().endsWith('/api/v1/normalize/macros/preview') &&
        r.request().method() === 'POST' &&
        r.status() === 200,
    );
    const validPutPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/normalize/macros') && r.request().method() === 'PUT',
    );
    await customSqlInput.fill('trim({col})');
    await customSqlInput.press('Enter');

    expect((await validPutPromise).status()).toBe(200);
    expect((await validPreviewPromise).status()).toBe(200);
    await expect(page.getByTestId('macro-preview-error')).toHaveCount(0);

    // 5. Assert live Before/After diff preview table (`POST /api/v1/normalize/macros/preview`)
    const diffTable = page.getByRole('table', {
      name: 'Normalization before and after diff preview',
    });
    await expect(diffTable).toBeVisible();
    expect(await diffTable.getByRole('row').count()).toBeGreaterThanOrEqual(2);

    // Inspect derived `first_name_dmeta` preview as well
    const dmetaPreviewPromise = page.waitForResponse(
      (r) =>
        r.url().endsWith('/api/v1/normalize/macros/preview') &&
        r.request().method() === 'POST' &&
        r.status() === 200,
    );
    await derivedBar.getByRole('button', { name: 'first_name_dmeta', exact: true }).click();
    expect((await dmetaPreviewPromise).status()).toBe(200);
    await expect(page.getByText('first_name → first_name_dmeta')).toBeVisible();
    await expect(page.getByText('Derived Column', { exact: true })).toBeVisible();

    // 6. Stage 2 is locked while normalization is stale; `Run Normalization` unlocks Stage 2 and materializes `norm_fake_1000`
    await expect(page.getByTestId('stage-nav-matching')).toBeDisabled();

    const normTriggerPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/normalize') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Run Normalization' }).click();
    expect([200, 202]).toContain((await normTriggerPromise).status());

    await expect(page.getByTestId('stage-nav-matching')).toBeEnabled({ timeout: 25_000 });

    // Verify `norm_fake_1000` contains scalar `VARCHAR` `first_name` AND `VARCHAR[]` `first_name_dmeta`
    const schemaRes = await request.get(`${backendUrl}/api/v1/tables/norm_fake_1000/schema`, {
      headers: { Authorization: `Bearer ${backendToken}` },
    });
    expect(schemaRes.status()).toBe(200);
    const schema = (await schemaRes.json()) as TableSchemaBody;
    const firstNameSchema = schema.columns?.find((c) => c.name === 'first_name');
    const dmetaSchema = schema.columns?.find((c) => c.name === 'first_name_dmeta');
    expect(firstNameSchema?.type).toBe('VARCHAR');
    expect(dmetaSchema?.type).toBe('VARCHAR[]');

    const queryRes = await request.post(`${backendUrl}/api/v1/queries/execute`, {
      headers: { Authorization: `Bearer ${backendToken}` },
      data: {
        sql: 'SELECT typeof(first_name) AS fn_type, typeof(first_name_dmeta) AS dmeta_type, first_name, first_name_dmeta FROM norm_fake_1000 WHERE first_name IS NOT NULL LIMIT 5',
      },
    });
    expect(queryRes.status()).toBe(200);
    const rows = ((await queryRes.json()) as SqlExecBody).rows ?? [];
    expect(rows.length).toBeGreaterThan(0);
    expect(rows[0]?.fn_type).toBe('VARCHAR');
    expect(rows[0]?.dmeta_type).toBe('VARCHAR[]');
    expect(typeof rows[0]?.first_name).toBe('string');
    expect(Array.isArray(rows[0]?.first_name_dmeta)).toBe(true);

    await assertWcag22AA(page, 'Ingest Macro Chain tab');
  });
});
