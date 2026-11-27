import { type Locator, type Page } from '@playwright/test';
import { assertWcag22AA, expect, loadSplinkPreset, test } from './helpers';

interface TrainRequestPayload {
  kind?: string;
  seed?: number;
  max_iterations?: number;
}

function modelVersionCard(page: Page, versionLabel: string): Locator {
  return page
    .getByText(versionLabel, { exact: true })
    .locator('xpath=ancestor::div[contains(@class, "mantine-Card-root")][1]');
}

test.describe('Stage 2 Matching — EM Training Lifecycle, Cutoff Defaults, Rollback, Apply & Delete', () => {
  test('Trains v1 (2.4 default cutoff), expands TrainingOptionsPanel & changes seed for v2 (TopBar Model v2), rolls back to v1, applies v2, trains v3, rolls back to v2, and deletes v3', async ({
    page,
  }) => {
    await loadSplinkPreset(page, 'fake_1000');

    await page.getByTestId('stage-nav-matching').click();
    await expect(page.getByText('Matching Rules & Model Training')).toBeVisible();

    await page.getByRole('tab', { name: /^Training$/i }).click();
    await expect(page.getByText('Splink 5 Training Supervisor')).toBeVisible();

    // 1. Train `v1` (POST /api/v1/training/run) -> assert `v1` is `Active` and Predict & Cluster cutoff defaults to `2.4` (not `0.0`)
    const trainV1ResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/training/run') && r.request().method() === 'POST',
    );
    await page.getByTestId('start-training-btn').click();
    expect([200, 202]).toContain((await trainV1ResPromise).status());

    const v1Card = modelVersionCard(page, 'v1');
    await expect(v1Card.getByText('Active', { exact: true })).toBeVisible({ timeout: 45_000 });
    await expect(page.locator('header').getByText('Model v1', { exact: true })).toBeVisible();

    await page.getByRole('tab', { name: /Predict & Cluster/i }).click();
    const cutoffInput = page.getByRole('textbox', { name: 'Match weight cutoff threshold' });
    await expect(cutoffInput).toBeVisible();
    await expect(cutoffInput).toHaveValue('2.4');
    await expect(cutoffInput).not.toHaveValue('0');
    await expect(cutoffInput).not.toHaveValue('0.0');

    // 2. Change project seed to `99` on Stage 0, return to Stage 2 Training, expand TrainingOptionsPanel, train `v2` -> assert `v2` becomes `Active` (`Model v2` in TopBar)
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

    const optionsToggle = page.getByTestId('training-options-toggle');
    await expect(optionsToggle).toHaveAttribute('aria-expanded', 'false');
    await optionsToggle.click();
    await expect(optionsToggle).toHaveAttribute('aria-expanded', 'true');
    await expect(page.getByRole('textbox', { name: 'Max EM iterations' })).toBeVisible();

    const trainV2ResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/training/run') && r.request().method() === 'POST',
    );
    await page.getByTestId('start-training-btn').click();
    const trainV2Res = await trainV2ResPromise;
    expect([200, 202]).toContain(trainV2Res.status());
    const v2ReqBody = trainV2Res.request().postDataJSON() as TrainRequestPayload;
    expect(v2ReqBody.seed).toBe(99);

    const v2Card = modelVersionCard(page, 'v2');
    await expect(v2Card.getByText('Active', { exact: true })).toBeVisible({ timeout: 45_000 });
    await expect(v1Card.getByText('Active', { exact: true })).toHaveCount(0);
    await expect(page.locator('header').getByText('Model v2', { exact: true })).toBeVisible();

    // 3. Click `Rollback` on `v1` (POST /api/v1/training/models/v1/rollback) -> `v1` is `Active` & `Apply` button appears on `v2`
    const rollbackV1Promise = page.waitForResponse(
      (r) =>
        r.url().endsWith('/api/v1/training/models/v1/rollback') && r.request().method() === 'POST',
    );
    await v1Card.getByRole('button', { name: 'Rollback' }).click();
    expect((await rollbackV1Promise).status()).toBe(200);

    await expect(v1Card.getByText('Active', { exact: true })).toBeVisible();
    await expect(v2Card.getByText('Active', { exact: true })).toHaveCount(0);
    await expect(page.locator('header').getByText('Model v1', { exact: true })).toBeVisible();

    const applyV2Btn = page.getByTestId('apply-stage2-model-v2-btn');
    await expect(applyV2Btn).toBeVisible();

    // 4. Click `Apply` on `v2` (POST /api/v1/training/models/v2/apply) -> `v2` becomes `Active` again
    const applyV2Promise = page.waitForResponse(
      (r) =>
        r.url().endsWith('/api/v1/training/models/v2/apply') && r.request().method() === 'POST',
    );
    await applyV2Btn.click();
    expect((await applyV2Promise).status()).toBe(200);

    await expect(v2Card.getByText('Active', { exact: true })).toBeVisible();
    await expect(page.locator('header').getByText('Model v2', { exact: true })).toBeVisible();

    // 5. Train `v3`, rollback to `v2`, and `Delete` `v3` (DELETE /api/v1/training/models/v3)
    const trainV3ResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/training/run') && r.request().method() === 'POST',
    );
    await page.getByTestId('start-training-btn').click();
    expect([200, 202]).toContain((await trainV3ResPromise).status());

    const v3Card = modelVersionCard(page, 'v3');
    await expect(v3Card.getByText('Active', { exact: true })).toBeVisible({ timeout: 45_000 });
    await expect(page.locator('header').getByText('Model v3', { exact: true })).toBeVisible();

    const rollbackV2Promise = page.waitForResponse(
      (r) =>
        r.url().endsWith('/api/v1/training/models/v2/rollback') && r.request().method() === 'POST',
    );
    await v2Card.getByRole('button', { name: 'Rollback' }).click();
    expect((await rollbackV2Promise).status()).toBe(200);

    await expect(v2Card.getByText('Active', { exact: true })).toBeVisible();
    await expect(page.locator('header').getByText('Model v2', { exact: true })).toBeVisible();
    await expect(page.getByTestId('apply-stage2-model-v3-btn')).toBeVisible();

    const deleteV3Promise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/training/models/v3') && r.request().method() === 'DELETE',
    );
    await v3Card.getByRole('button', { name: 'Delete' }).click();
    expect((await deleteV3Promise).status()).toBe(200);

    await expect(page.getByText('v3', { exact: true })).toHaveCount(0);
    await expect(v2Card.getByText('Active', { exact: true })).toBeVisible();
    await expect(page.locator('header').getByText('Model v2', { exact: true })).toBeVisible();

    await assertWcag22AA(page, 'Stage 2 Training Supervisor & Version History');
  });
});
