import { assertWcag22AALightAndDark, expect, loadSplinkPreset, test } from './helpers';

interface CompareModelsResponse {
  left_version: string;
  right_version: string;
}

interface ErrorsResponse {
  total_errors: number;
  errors: Array<{
    left_id: string;
    right_id: string;
    error_type: string;
    match_weight: number;
  }>;
}

const DIAGNOSTIC_VIEWS = [
  { kind: 'match_weights', label: 'Match Weights' },
  { kind: 'm_u_parameters', label: 'm & u Probabilities' },
  { kind: 'parameter_estimate_comparisons', label: 'Parameter Estimates' },
  { kind: 'em_history', label: 'EM History' },
  { kind: 'tf_adjustment', label: 'TF Adjustment' },
  { kind: 'unlinkables', label: 'Unlinkables' },
] as const;

test.describe('Stage 2 Matching — Diagnostics VegaCharts, Model v1/v2 Diffs, Error Drill-Down & Waterfall', () => {
  test('Cycles all 6 Splink 5 VegaChart diagnostic views + TF column switch, compares v1 vs v2 parameters, inspects FP/FN error pair WaterfallChartViewer, and passes Light & Dark WCAG 2.2 AA', async ({
    page,
  }) => {
    await loadSplinkPreset(page, 'fake_1000');

    // 1. Train v1 & v2 and run Predict & Cluster on `fake_1000`
    await page.getByTestId('stage-nav-matching').click();
    await expect(page.getByText('Matching Rules & Model Training')).toBeVisible();

    await page.getByRole('tab', { name: /^Training$/i }).click();
    const trainV1Res = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/training/run') && r.request().method() === 'POST',
    );
    await page.getByTestId('start-training-btn').click();
    expect([200, 202]).toContain((await trainV1Res).status());
    await expect(page.locator('header').getByText('Model v1', { exact: true })).toBeVisible({
      timeout: 45_000,
    });
    await expect(page.getByTestId('start-training-btn')).toBeVisible({ timeout: 45_000 });

    await page.getByTestId('stage-nav-projects').click();
    const seedInput = page.getByTestId('active-project-seed-input');
    await expect(seedInput).toBeVisible();
    await seedInput.fill('99');
    const settingsResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/projects/settings') && r.request().method() === 'PUT',
    );
    await seedInput.press('Enter');
    expect((await settingsResPromise).status()).toBe(200);
    await expect(page.locator('header').getByText('Seed #99', { exact: true })).toBeVisible();

    await page.getByTestId('stage-nav-matching').click();
    await page.getByRole('tab', { name: /^Training$/i }).click();
    await expect(page.getByText('UK RAP · Seed #99')).toBeVisible();

    const trainV2Res = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/training/run') && r.request().method() === 'POST',
    );
    await page.getByTestId('start-training-btn').click();
    expect([200, 202]).toContain((await trainV2Res).status());
    await expect(page.locator('header').getByText('Model v2', { exact: true })).toBeVisible({
      timeout: 45_000,
    });

    await page.getByRole('tab', { name: /Predict & Cluster/i }).click();
    const predictRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/predict') && r.request().method() === 'POST',
    );
    await page.getByTestId('run-predict-btn').click();
    expect([200, 202]).toContain((await predictRes).status());
    await expect(
      page.getByText(/Pairwise scoring and clustering complete\./i).first(),
    ).toBeVisible({ timeout: 45_000 });

    // 2. Open Stage 2 `Diagnostics` tab and verify initial match_weights chart + compare-models + errors
    const matchWeightsPromise = page.waitForResponse(
      (r) => r.url().includes('/api/v1/charts/match_weights') && r.request().method() === 'GET',
    );
    const compareModelsPromise = page.waitForResponse(
      (r) => r.url().includes('/api/v1/dashboard/compare-models') && r.request().method() === 'GET',
    );
    const errorsPromise = page.waitForResponse(
      (r) => r.url().includes('/api/v1/dashboard/errors') && r.request().method() === 'GET',
    );
    await page.getByRole('tab', { name: /^Diagnostics$/i }).click();

    expect((await matchWeightsPromise).status()).toBe(200);
    const cmpRes = await compareModelsPromise;
    expect(cmpRes.status()).toBe(200);
    const cmpBody = (await cmpRes.json()) as CompareModelsResponse;
    expect([cmpBody.left_version, cmpBody.right_version].sort()).toEqual(['v1', 'v2']);

    const errRes = await errorsPromise;
    expect(errRes.status()).toBe(200);
    const errBody = (await errRes.json()) as ErrorsResponse;
    expect(errBody.total_errors).toBeGreaterThan(0);

    // 3. Cycle through all 6 <VegaChart> diagnostic views (`GET /api/v1/charts/{kind}`) + TF column switch
    const diagGroup = page.getByRole('radiogroup', { name: 'Diagnostics views' });
    await expect(diagGroup).toBeVisible();

    for (const view of DIAGNOSTIC_VIEWS) {
      if (view.kind !== 'match_weights') {
        const chartGetPromise = page.waitForResponse(
          (r) => r.url().includes(`/api/v1/charts/${view.kind}`) && r.request().method() === 'GET',
        );
        await diagGroup.getByText(view.label, { exact: true }).click();
        expect((await chartGetPromise).status()).toBe(200);
      }

      const chartTitle = page.getByRole('heading', { name: `Splink 5 ${view.kind} chart` });
      await expect(chartTitle).toBeVisible();
      const vegaWrapper = chartTitle.locator(
        'xpath=ancestor::div[contains(@class, "rounded-xl")][1]',
      );
      await expect(vegaWrapper.locator('svg').first()).toBeVisible();

      if (view.kind === 'tf_adjustment') {
        const tfColInput = page.getByRole('textbox', { name: 'TF adjustment column' });
        await expect(tfColInput).toBeVisible();
        await tfColInput.click();

        const surnameTfPromise = page.waitForResponse(
          (r) =>
            r.url().includes('/api/v1/charts/tf_adjustment') &&
            r.url().includes('column=surname') &&
            r.request().method() === 'GET',
        );
        await page.getByRole('option', { name: 'surname', exact: true }).click();
        expect((await surnameTfPromise).status()).toBe(200);
        await expect(tfColInput).toHaveValue('surname');
        await expect(vegaWrapper.locator('svg').first()).toBeVisible();
      }
    }

    // 4. Verify ModelDiffAndErrorsPanel v1 vs v2 parameter comparison & FP/FN error table
    await expect(page.getByText('Model Version Parameter Diffs')).toBeVisible();
    await expect(page.getByLabel('Left model version')).toHaveValue('v1');
    await expect(page.getByLabel('Right model version')).toHaveValue('v2');

    const diffTable = page.getByRole('table', { name: 'Model parameter differences' });
    await expect(diffTable).toBeVisible();
    await expect
      .poll(async () => diffTable.locator('tbody tr').count())
      .toBeGreaterThan(0);

    await expect(page.getByText('Error Drill-Down (FP / FN)')).toBeVisible();
    const errorTable = page.getByRole('table', {
      name: 'False positive and false negative error pairs',
    });
    await expect(errorTable).toBeVisible();
    await expect
      .poll(async () => errorTable.locator('tbody tr').count())
      .toBeGreaterThan(0);

    // 5. Click `Inspect` on an error pair -> assert WaterfallChartViewer (POST /api/v1/charts/score-pair) renders
    const scorePairPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/charts/score-pair') && r.request().method() === 'POST',
    );
    await errorTable.getByRole('button', { name: 'Inspect' }).first().click();
    expect((await scorePairPromise).status()).toBe(200);

    const waterfallLabel = page.getByText('Bayesian Evidence Breakdown');
    await expect(waterfallLabel).toBeVisible();
    const waterfallPaper = waterfallLabel.locator(
      'xpath=ancestor::div[contains(@class, "mantine-Paper-root")][1]',
    );
    await expect(waterfallPaper.locator('svg').first()).toBeVisible();

    // 6. Return to primary Match Weights view so Diagnostics VegaChart + ModelDiffAndErrorsPanel + WaterfallChartViewer
    //    are audited together across Light & Dark WCAG 2.2 AA
    await diagGroup.getByText('Match Weights', { exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Splink 5 match_weights chart' })).toBeVisible();
    await assertWcag22AALightAndDark(page, 'Stage 2 Diagnostics, Model Diffs & Waterfall');
  });
});
