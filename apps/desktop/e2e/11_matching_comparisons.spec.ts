import { assertWcag22AA, expect, loadSplinkPreset, test } from './helpers';

interface ComparisonLevelDto {
  sql_condition: string;
  label_for_charts?: string | null;
  is_null_level?: boolean;
  tf_adjustment?: boolean;
  tf_adjustment_column?: string | null;
}

interface ComparisonConfigDto {
  output_column_name: string;
  comparison_description?: string | null;
  comparison_levels: ComparisonLevelDto[];
}

interface ComparisonTemplateDto {
  id: string;
  name: string;
  comparisons: ComparisonConfigDto[];
}

interface SplinkSettingsJsonDto {
  link_type?: string;
  comparisons?: ComparisonConfigDto[];
}

test.describe('Stage 2 Matching — Comparison Levels, Composite Keying, TF Preservation & Splink JSON', () => {
  test('Compiles ForenameSurnameComparison under first_name_surname, preserves surname TF column across toggle, adds CMP-03 library level, applies person_template, and renders Splink 5 JSON modal', async ({
    page,
  }) => {
    await loadSplinkPreset(page, 'fake_1000');

    await page.getByTestId('stage-nav-matching').click();
    await expect(page.getByText('Matching Rules & Model Training')).toBeVisible();

    const templatesGetPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/comparisons/templates') && r.request().method() === 'GET',
    );
    const comparisonsGetPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/comparisons') && r.request().method() === 'GET',
    );
    await page.getByRole('tab', { name: 'Comparison Levels' }).click();

    const templatesRes = await templatesGetPromise;
    expect(templatesRes.status()).toBe(200);
    const templatesBody = (await templatesRes.json()) as ComparisonTemplateDto[];
    expect(templatesBody.some((t) => t.id === 'person_template')).toBe(true);
    expect((await comparisonsGetPromise).status()).toBe(200);

    const colListbox = page.getByRole('listbox', { name: 'Select comparison column' });
    await expect(colListbox).toBeVisible();
    await expect(
      colListbox.getByRole('option', { name: /^first_name\b/i }),
    ).toHaveAttribute('aria-selected', 'true');

    // 1. Compile ForenameSurnameComparison (POST /api/v1/comparisons/compile) with partner `surname`
    const comparatorSelect = page.getByRole('textbox', { name: 'Splink comparator' });
    await comparatorSelect.click();
    await page.getByRole('option', { name: 'ForenameSurnameComparison', exact: true }).click();

    const partnerSelect = page.getByRole('textbox', { name: 'Partner column' });
    await partnerSelect.click();
    await page.getByRole('option', { name: 'surname', exact: true }).click();

    const compilePromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/comparisons/compile') && r.request().method() === 'POST',
    );
    const compilePutPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/comparisons') && r.request().method() === 'PUT',
    );
    await page.getByRole('button', { name: 'Compile Comparator' }).click();

    const compileHttpRes = await compilePromise;
    expect(compileHttpRes.status()).toBe(200);
    const compiledPayload = (await compileHttpRes.json()) as ComparisonConfigDto;
    expect(compiledPayload.output_column_name).toBe('first_name_surname');

    const compilePutRes = await compilePutPromise;
    expect(compilePutRes.status()).toBe(200);
    const savedAfterCompile = (await compilePutRes.request().postDataJSON()) as ComparisonConfigDto[];
    expect(
      savedAfterCompile.filter((c) => c.output_column_name === 'first_name_surname'),
    ).toHaveLength(1);
    // Ensure `first_name` was NOT overwritten with a duplicate 2-column composite ForenameSurname entry
    const singleFirstName = savedAfterCompile.find((c) => c.output_column_name === 'first_name');
    expect(
      singleFirstName?.comparison_levels.some((lv) =>
        lv.sql_condition.includes('"first_name_l" = "first_name_r" AND "surname_l" = "surname_r"'),
      ) ?? false,
    ).toBe(false);

    // Re-select `first_name` and re-compile ForenameSurnameComparison -> updates `first_name_surname` in-place without duplicating
    await colListbox.getByRole('option', { name: /^first_name\b/i }).click();
    await partnerSelect.click();
    await page.getByRole('option', { name: 'surname', exact: true }).click();
    const recompilePutPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/comparisons') && r.request().method() === 'PUT',
    );
    await page.getByRole('button', { name: 'Compile Comparator' }).click();
    const recompileSaved = (await (
      await recompilePutPromise
    ).request().postDataJSON()) as ComparisonConfigDto[];
    expect(
      recompileSaved.filter((c) => c.output_column_name === 'first_name_surname'),
    ).toHaveLength(1);
    await expect(
      colListbox.getByRole('option', { name: /^first_name_surname\b/i }),
    ).toHaveAttribute('aria-selected', 'true');

    // 2. Locate the standalone `"surname_l" = "surname_r"` level on `first_name_surname`, toggle TF off and back on -> `surname` TF column preserved
    const compositeLevelsGroup = page.getByRole('group', {
      name: 'Comparison levels for first_name_surname',
    });
    await expect(compositeLevelsGroup).toBeVisible();

    const surnameCode = compositeLevelsGroup
      .locator('code')
      .filter({ hasText: /^\(*"surname_l"\s*=\s*"surname_r"\)*$/ })
      .first();
    await expect(surnameCode).toBeVisible();
    const surnameLevelCard = surnameCode.locator(
      'xpath=ancestor::div[contains(@class, "mantine-Card-root")][1]',
    );
    const surnameTfSwitch = surnameLevelCard.getByRole('switch', {
      name: /Toggle TF adjustment on level/i,
    });
    const surnameTfSwitchRoot = surnameTfSwitch.locator(
      'xpath=ancestor::*[contains(@class, "mantine-Switch-root")][1]',
    );
    await expect(surnameTfSwitch).toBeChecked();

    const tfOffPutPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/comparisons') && r.request().method() === 'PUT',
    );
    await surnameTfSwitchRoot.click();
    const tfOffBody = (await (await tfOffPutPromise).json()) as ComparisonConfigDto[];
    const offComposite = tfOffBody.find((c) => c.output_column_name === 'first_name_surname');
    const offSurnameLevel = offComposite?.comparison_levels.find(
      (lv) => lv.sql_condition === '"surname_l" = "surname_r"',
    );
    expect(offSurnameLevel?.tf_adjustment).toBe(false);
    await expect(surnameTfSwitch).not.toBeChecked();

    const tfOnPutPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/comparisons') && r.request().method() === 'PUT',
    );
    await surnameTfSwitchRoot.click();
    const tfOnHttpRes = await tfOnPutPromise;
    expect(tfOnHttpRes.status()).toBe(200);
    const tfOnBody = (await tfOnHttpRes.json()) as ComparisonConfigDto[];
    const onComposite = tfOnBody.find((c) => c.output_column_name === 'first_name_surname');
    const onSurnameLevel = onComposite?.comparison_levels.find(
      (lv) => lv.sql_condition === '"surname_l" = "surname_r"',
    );
    expect(onSurnameLevel?.tf_adjustment).toBe(true);
    expect(onSurnameLevel?.tf_adjustment_column).toBe('surname');
    await expect(surnameTfSwitch).toBeChecked();

    // 3. Add a CMP-03 palette level builder item (`+ Library Level`) on `city`
    await colListbox.getByRole('option', { name: /^city\b/i }).click();
    const cityLevelsGroup = page.getByRole('group', { name: 'Comparison levels for city' });
    await expect(cityLevelsGroup).toBeVisible();

    const libSelect = page.getByTestId('level-library-select');
    await libSelect.click();
    await page.getByRole('option', { name: /JaccardLevel \(String\)/i }).click();

    const addLibPutPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/comparisons') && r.request().method() === 'PUT',
    );
    await page.getByTestId('add-library-level-btn').click();
    const addLibHttpRes = await addLibPutPromise;
    expect(addLibHttpRes.status()).toBe(200);
    await expect(
      cityLevelsGroup.locator('code').filter({ hasText: /jaccard\("city_l",\s*"city_r"\)\s*>=\s*0\.80/i }),
    ).toBeVisible();

    // 4. Apply `person_template` (`Person Demographic Template`)
    const templateInput = page.getByRole('textbox', { name: 'Comparison template' });
    await expect(templateInput).toHaveValue('Person Demographic Template');

    const applyTemplatePutPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/comparisons') && r.request().method() === 'PUT',
    );
    await page.getByRole('button', { name: 'Apply Template' }).click();
    const applyTemplateRes = await applyTemplatePutPromise;
    expect(applyTemplateRes.status()).toBe(200);
    await expect(
      page.getByText(/Applied template "Person Demographic Template"\./i),
    ).toBeVisible();

    // 5. Click `View Splink JSON` (data-testid="view-splink-json-btn", GET /api/v1/comparisons/settings-json)
    const settingsJsonGetPromise = page.waitForResponse(
      (r) =>
        r.url().endsWith('/api/v1/comparisons/settings-json') && r.request().method() === 'GET',
    );
    await page.getByTestId('view-splink-json-btn').click();
    const settingsJsonHttpRes = await settingsJsonGetPromise;
    expect(settingsJsonHttpRes.status()).toBe(200);

    await expect(page.getByText('Compiled Splink 5 Settings JSON')).toBeVisible();
    const jsonCodeEl = page.getByTestId('splink-settings-json-code');
    await expect(jsonCodeEl).toBeVisible();

    const rawModalText = (await jsonCodeEl.textContent()) ?? '';
    const parsedSettings = JSON.parse(rawModalText) as SplinkSettingsJsonDto;
    expect(parsedSettings.link_type).toBe('dedupe_only');
    expect(Array.isArray(parsedSettings.comparisons)).toBe(true);
    const compiledColNames = (parsedSettings.comparisons ?? []).map((c) => c.output_column_name);
    expect(compiledColNames).toEqual(
      expect.arrayContaining(['first_name_surname', 'dob', 'email', 'city']),
    );

    await assertWcag22AA(page, 'Stage 2 Comparison Levels & Splink 5 JSON Modal');

    await page.getByRole('button', { name: 'Close Splink settings JSON modal' }).click();
    await expect(jsonCodeEl).toHaveCount(0);
    await assertWcag22AA(page, 'Stage 2 Comparison Levels');
  });
});
