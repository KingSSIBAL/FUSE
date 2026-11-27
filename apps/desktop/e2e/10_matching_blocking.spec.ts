import {
  assertWcag22AA,
  expect,
  loadSplinkPreset,
  resolveBackendConnection,
  test,
} from './helpers';

interface BlockingRuleDto {
  id: string;
  rule_sql: string;
  description?: string | null;
  enabled?: boolean;
  arrays_to_explode?: string[] | null;
}

interface BlockingSuggestionDto {
  rule_sql: string;
  description?: string | null;
  estimated_pairs?: number;
}

interface BlockingAnalyseDto {
  cumulative_pair_count?: number | null;
  total_possible_pairs?: number | null;
  chart_spec?: Record<string, unknown> | null;
}

interface ProjectStagesDto {
  stages: Record<
    string,
    {
      stage: string;
      stale: boolean;
      reason?: string | null;
    }
  >;
}

test.describe('Stage 2 Matching — Blocking Rules Composer, Analysis & Staleness Isolation', () => {
  test('Suggests rules, composes via Visual QueryBuilder, toggles/reorders/deletes rules, renders cumulative VegaChart, and preserves training non-staleness', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    await loadSplinkPreset(page, 'fake_1000');

    // Navigate to Stage 2 -> Blocking Rules tab and await initial rules + analysis
    const initialAnalysePromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/analyse') && r.request().method() === 'POST',
    );
    await page.getByTestId('stage-nav-matching').click();
    await expect(page.getByText('Matching Rules & Model Training')).toBeVisible();
    await expect(
      page.getByText(/Probabilistic .* \(Prediction Passes\)/i),
    ).toBeVisible();

    const initialAnalyseRes = await initialAnalysePromise;
    expect(initialAnalyseRes.status()).toBe(200);

    const rulesList = page.getByRole('list', { name: 'Probabilistic blocking rules' });
    await expect(rulesList).toBeVisible();
    await expect(rulesList.getByRole('listitem')).toHaveCount(8);
    await expect(page.getByText('8 of 8')).toBeVisible();

    // 1. Click Suggest Rules (GET /api/v1/blocking/suggestions) -> adds suggested composite rule
    const suggestionsResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/suggestions') && r.request().method() === 'GET',
    );
    const suggestPutPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/rules') && r.request().method() === 'PUT',
    );
    const suggestAnalysePromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/analyse') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Suggest Rules' }).click();

    const suggestionsHttpRes = await suggestionsResPromise;
    expect(suggestionsHttpRes.status()).toBe(200);
    const suggestionsBody = (await suggestionsHttpRes.json()) as BlockingSuggestionDto[];
    expect(suggestionsBody.length).toBeGreaterThan(0);

    const suggestPutRes = await suggestPutPromise;
    expect(suggestPutRes.status()).toBe(200);
    const savedSuggestRules = (await suggestPutRes.json()) as BlockingRuleDto[];
    const suggestedRuleDesc =
      savedSuggestRules[savedSuggestRules.length - 1]?.description ?? '';
    expect(suggestedRuleDesc.length).toBeGreaterThan(0);
    expect((await suggestAnalysePromise).status()).toBe(200);

    await expect(rulesList.getByRole('listitem')).toHaveCount(9);
    await expect(rulesList.getByText(suggestedRuleDesc, { exact: true })).toBeVisible();
    await expect(page.getByText('9 of 9')).toBeVisible();

    // 2. Author a rule via the Visual <QueryBuilder> composer (PUT /api/v1/blocking/rules)
    const fieldSelectInput = page.getByRole('textbox', { name: 'Field' }).first();
    await expect(fieldSelectInput).toBeVisible();
    await fieldSelectInput.click();
    await page.getByRole('option', { name: 'city', exact: true }).click();
    await expect(fieldSelectInput).toHaveValue('city');

    const operatorSelectInput = page.getByRole('textbox', { name: 'Operator' }).first();
    await operatorSelectInput.click();
    await page.getByRole('option', { name: '3-Char Prefix (1..3)', exact: true }).click();
    await expect(operatorSelectInput).toHaveValue('3-Char Prefix (1..3)');

    const visualValidatePromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/validate') && r.request().method() === 'POST',
    );
    const visualPutPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/rules') && r.request().method() === 'PUT',
    );
    const visualAnalysePromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/analyse') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Add Anchored Rule' }).click();

    expect((await visualValidatePromise).status()).toBe(200);
    const visualPutRes = await visualPutPromise;
    expect(visualPutRes.status()).toBe(200);
    const savedVisualRules = (await visualPutRes.json()) as BlockingRuleDto[];
    expect(
      savedVisualRules.some(
        (r) => r.description === '3-char city' && r.rule_sql.includes('"city"'),
      ),
    ).toBe(true);
    expect((await visualAnalysePromise).status()).toBe(200);
    await expect(rulesList.getByText('3-char city')).toBeVisible();
    await expect(page.getByText('10 of 10')).toBeVisible();

    // 3. Toggle rule off & back on, reorder up via accessible Move button, and delete rule
    const toggleSwitch = page.getByRole('switch', { name: 'Toggle rule 3-char city' });
    const toggleSwitchRoot = toggleSwitch.locator(
      'xpath=ancestor::*[contains(@class, "mantine-Switch-root")][1]',
    );
    await expect(toggleSwitch).toBeChecked();

    const toggleOffPut = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/rules') && r.request().method() === 'PUT',
    );
    const toggleOffAnalyse = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/analyse') && r.request().method() === 'POST',
    );
    await toggleSwitchRoot.click();
    expect((await toggleOffPut).status()).toBe(200);
    expect((await toggleOffAnalyse).status()).toBe(200);
    await expect(toggleSwitch).not.toBeChecked();
    await expect(page.getByText('9 of 10')).toBeVisible();

    const toggleOnPut = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/rules') && r.request().method() === 'PUT',
    );
    const toggleOnAnalyse = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/analyse') && r.request().method() === 'POST',
    );
    await toggleSwitchRoot.click();
    expect((await toggleOnPut).status()).toBe(200);
    expect((await toggleOnAnalyse).status()).toBe(200);
    await expect(toggleSwitch).toBeChecked();
    await expect(page.getByText('10 of 10')).toBeVisible();

    const reorderPut = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/rules') && r.request().method() === 'PUT',
    );
    const reorderAnalyse = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/analyse') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Move 3-char city up' }).click();
    const reorderedRules = (await (await reorderPut).json()) as BlockingRuleDto[];
    expect(reorderedRules[reorderedRules.length - 2]?.description).toBe('3-char city');
    expect((await reorderAnalyse).status()).toBe(200);
    await expect(
      page.getByRole('status').filter({ hasText: /Moved 3-char city to position 9 of 10/i }),
    ).toBeVisible();

    const deletePut = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/rules') && r.request().method() === 'PUT',
    );
    const deleteAnalyse = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/analyse') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Delete 3-char city' }).click();
    expect((await deletePut).status()).toBe(200);
    const finalAnalyseHttpRes = await deleteAnalyse;
    expect(finalAnalyseHttpRes.status()).toBe(200);
    const finalAnalyseBody = (await finalAnalyseHttpRes.json()) as BlockingAnalyseDto;
    await expect(rulesList.getByText('3-char city')).toHaveCount(0);
    await expect(page.getByText('9 of 9')).toBeVisible();

    // 4. Verify cumulative <VegaChart> renders from POST /api/v1/blocking/analyse
    expect(finalAnalyseBody.cumulative_pair_count ?? 0).toBeGreaterThan(0);
    expect(finalAnalyseBody.chart_spec).not.toBeNull();
    const chartHeading = page.getByRole('heading', {
      name: 'Cumulative Comparisons by Blocking Rule',
    });
    await expect(chartHeading).toBeVisible();
    const chartContainer = chartHeading.locator('xpath=ancestor::div[contains(@class, "rounded-xl")][1]');
    await expect(chartContainer.locator('svg').first()).toBeVisible();

    // 5. Verify /api/v1/projects/stages does NOT mark `training` stale when blocking rules change
    //    (both before training and after `training` reaches `done` status!)
    const preTrainStagesRes = await request.get(`${backendUrl}/api/v1/projects/stages`, {
      headers: { Authorization: `Bearer ${backendToken}` },
    });
    expect(preTrainStagesRes.status()).toBe(200);
    const preTrainStages = (await preTrainStagesRes.json()) as ProjectStagesDto;
    expect(preTrainStages.stages['training']?.stale).toBe(false);

    // Train model v1 so `training` stage is `done`, then modify blocking rules and re-verify `training.stale === false`
    await page.getByRole('tab', { name: /^Training$/i }).click();
    const trainRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/training/run') && r.request().method() === 'POST',
    );
    await page.getByTestId('start-training-btn').click();
    expect([200, 202]).toContain((await trainRes).status());
    await expect(
      page.getByText(/EM parameter training complete\.|Model trained\./i).first(),
    ).toBeVisible({ timeout: 45_000 });

    await page.getByRole('tab', { name: 'Blocking Rules' }).click();
    await expect(rulesList).toBeVisible();

    const postTrainTogglePut = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/rules') && r.request().method() === 'PUT',
    );
    const postTrainToggleAnalyse = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/analyse') && r.request().method() === 'POST',
    );
    const postTrainSwitch = page.getByRole('switch', {
      name: `Toggle rule ${suggestedRuleDesc}`,
    });
    await postTrainSwitch
      .locator('xpath=ancestor::*[contains(@class, "mantine-Switch-root")][1]')
      .click();
    expect((await postTrainTogglePut).status()).toBe(200);
    expect((await postTrainToggleAnalyse).status()).toBe(200);

    const postTrainStagesRes = await request.get(`${backendUrl}/api/v1/projects/stages`, {
      headers: { Authorization: `Bearer ${backendToken}` },
    });
    expect(postTrainStagesRes.status()).toBe(200);
    const postTrainStages = (await postTrainStagesRes.json()) as ProjectStagesDto;
    expect(postTrainStages.stages['training']?.stale).toBe(false);

    await assertWcag22AA(page, 'Stage 2 Blocking Rules');
  });
});
