import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  assertWcag22AA,
  assertWcag22AALightAndDark,
  expect,
  resolveBackendConnection,
  test,
} from './helpers';

interface ProjectCreatePayload {
  name?: string;
  path?: string;
  description?: string;
}

interface ProjectCreateResponse {
  id: string;
  name: string;
  path: string;
  link_mode: string;
}

interface ProjectSettingsPayload {
  link_mode?: string;
  default_reviewer?: string;
}

interface ProjectSettingsResponse {
  link_mode: string;
  default_reviewer: string;
}

test.describe('Stage 0 Onboarding Tour, Shortcuts & New Project Wizard', () => {
  test('First-launch IntroDialog tour, reviewer handle persistence, F1/? KeyboardShortcutsModal & Restart Product Tour', async ({
    page,
  }) => {
    const { entryUrl } = resolveBackendConnection();

    // Allow forcing true first-launch state across reload (runs after helpers.ts initScript)
    await page.addInitScript(() => {
      if (window === window.top && window.sessionStorage.getItem('e2e_force_first_launch') === '1') {
        window.localStorage.removeItem('fuse_intro_completed');
      }
    });

    await page.goto(entryUrl);
    await expect(page.getByText('Workspaces & Projects')).toBeVisible({ timeout: 20_000 });

    await page.evaluate(() => {
      window.sessionStorage.setItem('e2e_force_first_launch', '1');
      window.localStorage.removeItem('fuse_intro_completed');
    });
    await page.reload();

    // 1. First-launch IntroDialog opens automatically when fuse_intro_completed is absent
    await expect(page.getByText('Screen 1 of 4 · First-Launch Tour')).toBeVisible({ timeout: 15_000 });
    await page.evaluate(() => {
      window.sessionStorage.removeItem('e2e_force_first_launch');
    });

    await expect(page.getByText('Offline Entity-Resolution Workbench')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Back' })).toBeDisabled();
    await assertWcag22AA(page, 'IntroDialog Screen 1');

    // Walk Screens 1 -> 2 -> 3 -> 4
    await page.getByRole('button', { name: 'Next' }).click();
    await expect(page.getByText('Screen 2 of 4 · First-Launch Tour')).toBeVisible();
    await expect(page.getByText('The 4 Guided Stages')).toBeVisible();

    await page.getByRole('button', { name: 'Next' }).click();
    await expect(page.getByText('Screen 3 of 4 · First-Launch Tour')).toBeVisible();
    await expect(page.getByText('Active Learning Review Loop')).toBeVisible();

    await page.getByRole('button', { name: 'Next' }).click();
    await expect(page.getByText('Screen 4 of 4 · First-Launch Tour')).toBeVisible();
    await expect(page.getByText('Zero Network, Zero Data Leakage')).toBeVisible();

    const reviewerInput = page.getByLabel(/Default Reviewer Name/i);
    await expect(reviewerInput).toBeVisible();
    await reviewerInput.fill('Dr. Ada Lovelace');
    await assertWcag22AA(page, 'IntroDialog Screen 4');

    await page.getByRole('button', { name: 'Calibrate & Start' }).click();
    await expect(page.getByText('Screen 4 of 4 · First-Launch Tour')).toHaveCount(0);

    const storedAfterTour = await page.evaluate(() => ({
      completed: window.localStorage.getItem('fuse_intro_completed'),
      reviewer: window.localStorage.getItem('fuse_reviewer_name'),
    }));
    expect(storedAfterTour.completed).toBe('true');
    expect(storedAfterTour.reviewer).toBe('Dr. Ada Lovelace');

    // Also verify the Stage 0 "FUSE Tour" header button re-opens IntroDialog cleanly
    await page.getByRole('button', { name: 'Open FUSE Tour dialog' }).click();
    await expect(page.getByText('Screen 1 of 4 · First-Launch Tour')).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.getByText('Screen 1 of 4 · First-Launch Tour')).toHaveCount(0);

    // 2. Verify F1 opens KeyboardShortcutsModal
    await page.locator('header').click();
    await page.keyboard.press('F1');
    await expect(page.getByText('Keyboard Shortcuts & Screen Guide')).toBeVisible();
    await expect(page.getByText('Current Screen: Stage 0: Projects & Workspaces')).toBeVisible();
    await assertWcag22AA(page, 'KeyboardShortcutsModal via F1');

    await page.getByRole('button', { name: 'Close', exact: true }).click();
    await expect(page.getByText('Keyboard Shortcuts & Screen Guide')).toHaveCount(0);

    // 3. Verify `?` opens KeyboardShortcutsModal and `Restart Product Tour` launches IntroDialog
    await page.locator('header').click();
    await page.keyboard.press('?');
    await expect(page.getByText('Keyboard Shortcuts & Screen Guide')).toBeVisible();

    await page.getByRole('button', { name: 'Restart Product Tour' }).click();
    await expect(page.getByText('Keyboard Shortcuts & Screen Guide')).toHaveCount(0);
    await expect(page.getByText('Screen 1 of 4 · First-Launch Tour')).toBeVisible();

    await page.keyboard.press('Escape');
    await expect(page.getByText('Screen 1 of 4 · First-Launch Tour')).toHaveCount(0);
  });

  test('NewProjectWizard: Steps 1–3 with blank/relative folder path, Link & Dedupe, FUSED_DATA_DIR resolution & Stage 1 unlock', async ({
    page,
  }) => {
    const { entryUrl } = resolveBackendConnection();
    await page.goto(entryUrl);
    await expect(page.getByText('Workspaces & Projects')).toBeVisible({ timeout: 20_000 });

    // Initially Stage 1 is locked before a workspace is created/opened
    await expect(page.getByTestId('stage-nav-ingest')).toBeDisabled();

    await page.getByTestId('new-project-btn').click();
    await expect(page.getByText('Step 1 of 3 — Name & Workspace Directory')).toBeVisible();

    const continueBtn = page.getByRole('button', { name: 'Continue' });
    await expect(continueBtn).toBeDisabled();

    const uniqueSuffix = String(Date.now());
    const projectName = `Wizard Linkage ${uniqueSuffix}`;
    await page.getByLabel('Project Name').fill(projectName);
    // Leave Project Folder blank so wizard submits relative `projects/<slug>` path
    await expect(page.getByLabel('Project Folder')).toHaveValue('');
    await expect(continueBtn).toBeEnabled();
    await assertWcag22AA(page, 'NewProjectWizard Step 1');

    // Step 2: Select Link & Dedupe
    await continueBtn.click();
    await expect(page.getByText('Step 2 of 3 — Select Entity Link Mode')).toBeVisible();
    const linkAndDedupeRadio = page.getByRole('radio', { name: /Link & Dedupe/i });
    await linkAndDedupeRadio.check();
    await expect(linkAndDedupeRadio).toBeChecked();
    await assertWcag22AA(page, 'NewProjectWizard Step 2');

    // Step 3: Set Reviewer Handle & Create Workspace
    await page.getByRole('button', { name: 'Continue' }).click();
    await expect(page.getByText('Step 3 of 3 — Clerical Reviewer & Storage')).toBeVisible();
    const reviewerHandleInput = page.getByLabel('Default Reviewer Handle');
    await reviewerHandleInput.fill('Lead Clerical Analyst');
    await assertWcag22AA(page, 'NewProjectWizard Step 3');

    const createReqPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/projects/create') && r.request().method() === 'POST',
    );
    const settingsReqPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/projects/settings') && r.request().method() === 'PUT',
    );

    await page.getByRole('button', { name: 'Create Workspace' }).click();

    const createRes = await createReqPromise;
    expect(createRes.status()).toBe(200);
    const createPayload = createRes.request().postDataJSON() as ProjectCreatePayload;
    expect(createPayload.name).toBe(projectName);
    expect(createPayload.path).toMatch(/^projects\/wizard_linkage_\d+$/);

    const createBody = (await createRes.json()) as ProjectCreateResponse;
    const rawCreatedDir = path.resolve(createBody.path);
    const resolvedCreatedDir = fs.existsSync(rawCreatedDir)
      ? fs.realpathSync.native(rawCreatedDir)
      : rawCreatedDir;
    const rawExpectedDataDir = path.resolve(
      process.env.FUSED_DATA_DIR || path.join(process.env.FUSED_E2E_TMPDIR ?? os.tmpdir(), 'data'),
    );
    const expectedDataDir = fs.existsSync(rawExpectedDataDir)
      ? fs.realpathSync.native(rawExpectedDataDir)
      : rawExpectedDataDir;
    const resolvedCwd = fs.realpathSync.native(path.resolve(process.cwd()));

    expect(resolvedCreatedDir.toLowerCase().startsWith(expectedDataDir.toLowerCase())).toBe(true);
    expect(resolvedCreatedDir.toLowerCase().startsWith(resolvedCwd.toLowerCase())).toBe(false);
    expect(fs.existsSync(path.join(resolvedCreatedDir, 'project.sqlite'))).toBe(true);

    const settingsRes = await settingsReqPromise;
    expect(settingsRes.status()).toBe(200);
    const settingsPayload = settingsRes.request().postDataJSON() as ProjectSettingsPayload;
    expect(settingsPayload).toEqual({
      link_mode: 'link_and_dedupe',
      default_reviewer: 'Lead Clerical Analyst',
    });
    const settingsBody = (await settingsRes.json()) as ProjectSettingsResponse;
    expect(settingsBody.link_mode).toBe('link_and_dedupe');
    expect(settingsBody.default_reviewer).toBe('Lead Clerical Analyst');

    // Stage 1 unlocks and opens automatically in Link & Dedupe mode (with Mapping tab visible)
    await expect(page.getByText('Data Ingestion & Normalization')).toBeVisible({ timeout: 15_000 });
    await expect(page.getByTestId('stage-nav-ingest')).toBeEnabled();
    await expect(page.locator('header').getByText(projectName)).toBeVisible();
    await expect(page.locator('header').getByText('link_and_dedupe')).toBeVisible();
    const mappingTab = page.getByRole('tab', { name: 'Mapping' });
    await expect(mappingTab).toBeVisible();
    await mappingTab.click();

    await assertWcag22AALightAndDark(page, 'Unlocked Stage 1 Mapping view after NewProjectWizard');
  });
});
