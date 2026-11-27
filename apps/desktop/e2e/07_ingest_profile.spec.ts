import {
  assertWcag22AA,
  expect,
  loadSplinkPreset,
  resolveBackendConnection,
  test,
} from './helpers';

interface SemanticUpdatePayload {
  source_name?: string;
  semantic_types?: Record<string, string>;
}

test.describe('Stage 1 Ingest — Column Quality Profile, Vega Diagnostics & Re-Profiling', () => {
  test('filters & sorts columns, overrides semantic types, renders LazyColumnProfileChart & CompletenessChartCard, and re-runs profile', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();

    // 1. Load `fake_1000` and wait for Profile tab table hydration
    await loadSplinkPreset(page, 'fake_1000');
    await page.getByRole('tab', { name: 'Profile' }).click();
    await expect(page.getByText('Column Quality Profile')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Toggle details for first_name' })).toBeVisible({
      timeout: 25_000,
    });

    // 2. Column search filter
    const searchInput = page.getByRole('textbox', { name: 'Search columns' });
    await searchInput.fill('surname');
    await expect(page.getByRole('button', { name: 'Toggle details for surname' })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Toggle details for email' })).toHaveCount(0);

    await searchInput.fill('__nonexistent_col__');
    await expect(page.getByText('No columns match filter')).toBeVisible();

    await searchInput.fill('');
    await expect(page.getByRole('button', { name: 'Toggle details for first_name' })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Toggle details for email' })).toBeVisible();

    // 3. Column header sorting (`aria-sort`)
    const columnHeaderTh = page.locator('th').filter({
      has: page.getByRole('button', { name: 'Column', exact: true }),
    });
    const distinctHeaderTh = page.locator('th').filter({
      has: page.getByRole('button', { name: 'Distinct', exact: true }),
    });
    await expect(columnHeaderTh).toHaveAttribute('aria-sort', 'ascending');
    await expect(distinctHeaderTh).toHaveAttribute('aria-sort', 'none');

    await page.getByRole('button', { name: 'Column', exact: true }).click();
    await expect(columnHeaderTh).toHaveAttribute('aria-sort', 'descending');

    await page.getByRole('button', { name: 'Distinct', exact: true }).click();
    await expect(distinctHeaderTh).toHaveAttribute('aria-sort', 'descending');
    await expect(columnHeaderTh).toHaveAttribute('aria-sort', 'none');

    await page.getByRole('button', { name: 'Distinct', exact: true }).click();
    await expect(distinctHeaderTh).toHaveAttribute('aria-sort', 'ascending');

    // 4. Semantic type dropdown override (`PUT /api/v1/profile/semantic-types`)
    const citySemSelect = page.getByLabel('Semantic type for city');
    const semUpdatePromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/profile/semantic-types') && r.request().method() === 'PUT',
    );
    await citySemSelect.selectOption('address');
    const semUpdateRes = await semUpdatePromise;
    expect(semUpdateRes.status()).toBe(200);
    const semPayload = semUpdateRes.request().postDataJSON() as SemanticUpdatePayload;
    expect(semPayload).toEqual({
      source_name: 'fake_1000',
      semantic_types: { city: 'address' },
    });
    await expect(citySemSelect).toHaveValue('address');
    await expect(page.getByText('Updated semantic type for "city" to address.')).toBeVisible();

    // 5. Expand `first_name` row -> `LazyColumnProfileChart` (`GET /api/v1/charts/profile_column` Vega SVG/canvas)
    const profileColChartResPromise = page.waitForResponse(
      (r) => r.url().includes('/api/v1/charts/profile_column') && r.request().method() === 'GET',
    );
    const toggleFirstNameBtn = page.getByRole('button', { name: 'Toggle details for first_name' });
    await toggleFirstNameBtn.click();
    await expect(toggleFirstNameBtn).toHaveAttribute('aria-expanded', 'true');
    expect((await profileColChartResPromise).status()).toBe(200);

    const profileChartHeading = page.getByRole('heading', {
      name: 'Splink 5 profile chart for first_name',
    });
    await expect(profileChartHeading).toBeVisible();
    const profileChartCard = page.locator('div').filter({ has: profileChartHeading }).first();
    await expect(profileChartCard.locator('svg, canvas').first()).toBeVisible({ timeout: 15_000 });

    // 6. Verify `CompletenessChartCard` (`GET /api/v1/charts/completeness` Vega SVG/canvas)
    const completenessResPromise = page.waitForResponse(
      (r) => r.url().includes('/api/v1/charts/completeness') && r.request().method() === 'GET',
    );
    await page.getByRole('button', { name: 'Show Completeness Chart' }).click();
    expect((await completenessResPromise).status()).toBe(200);

    const completenessHeading = page.getByRole('heading', {
      name: 'Splink 5 column completeness chart',
    });
    await expect(completenessHeading).toBeVisible();
    const completenessCard = page.locator('div').filter({ has: completenessHeading }).first();
    await expect(completenessCard.locator('svg, canvas').first()).toBeVisible({ timeout: 15_000 });

    await assertWcag22AA(page, 'Ingest Profile tab with Vega charts');

    // 7. Invalidate profile cache via source column mapping refresh, then re-run profile via `Run Profile` (`POST /api/v1/profile`)
    const remapRes = await request.put(`${backendUrl}/api/v1/sources/mapping`, {
      headers: { Authorization: `Bearer ${backendToken}` },
      data: { source_name: 'fake_1000', mapping: { email: 'email_addr' } },
    });
    expect(remapRes.status()).toBe(200);

    // Switch away and back to Profile tab so `ProfileView` fetches invalidated profile (`run-profile-btn` visible)
    await page.getByRole('tab', { name: 'Sources' }).click();
    await page.getByRole('tab', { name: 'Profile' }).click();

    const runProfileBtn = page.getByTestId('run-profile-btn');
    await expect(runProfileBtn).toBeVisible({ timeout: 15_000 });

    const triggerProfilePromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/profile') && r.request().method() === 'POST',
    );
    await runProfileBtn.click();
    expect([200, 202]).toContain((await triggerProfilePromise).status());
    await expect(page.getByText('Column profiling started.')).toBeVisible();

    // SSE job completion re-hydrates profiled columns including remapped `email_addr`
    await expect(page.getByRole('button', { name: 'Toggle details for email_addr' })).toBeVisible({
      timeout: 25_000,
    });
  });
});
