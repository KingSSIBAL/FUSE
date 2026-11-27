import {
  assertWcag22AA,
  assertWcag22AALightAndDark,
  expect,
  loadSplinkPreset,
  resolveBackendConnection,
  test,
} from './helpers';

interface ReviewRoundResponse {
  id: string;
  current_index?: number;
  status?: string;
  record_ids?: Array<string | number>;
}

interface CursorPutPayload {
  current_index?: number;
  status?: string;
}

interface PredictStatusResponse {
  clusters_model_version?: string | null;
  clusters_count?: number;
}

test.describe('Stage 3 Interactive Review Queue, slt.js Bridge & Model Apply', () => {
  test('slt.js column toggling, inline waterfall score toggle, cursor persistence across reload, PriorRoundsTable & model apply refresh', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    await loadSplinkPreset(page, 'fake_1000');

    // Train EM model + Predict & Cluster
    await page.getByTestId('stage-nav-matching').click();
    await page.getByRole('tab', { name: /^Training$/i }).click();
    const trainStartRes = page.waitForResponse(
      (r) => r.url().includes('/api/v1/training/run') && r.request().method() === 'POST',
    );
    await page.getByTestId('start-training-btn').click();
    expect([200, 202]).toContain((await trainStartRes).status());
    await expect(
      page.getByText(/Model trained\.|EM parameter training complete\./i).first(),
    ).toBeVisible({ timeout: 45_000 });

    await page.getByRole('tab', { name: /Predict & Cluster/i }).click();
    const predStartRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/predict') && r.request().method() === 'POST',
    );
    await page.getByTestId('run-predict-btn').click();
    expect([200, 202]).toContain((await predStartRes).status());
    await expect(
      page.getByText(/Pairwise scoring and clustering complete\.|Candidate pairs scored\./i).first(),
    ).toBeVisible({ timeout: 45_000 });

    // Open Stage 3 Interactive Queue and start a Review Round
    await page.getByTestId('stage-nav-review').click();
    await expect(page.getByText('Clerical Review Queue')).toBeVisible();

    const createRoundResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/review/rounds') && r.request().method() === 'POST',
    );
    await page.getByTestId('start-review-round-btn').click();
    const createRoundRes = await createRoundResPromise;
    expect([200, 201]).toContain(createRoundRes.status());
    const createdRound = (await createRoundRes.json()) as ReviewRoundResponse;
    const roundId = createdRound.id;
    expect(roundId.length).toBeGreaterThan(0);

    await expect(page.getByTestId('decision-match-btn')).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText(/^Pair 1 of \d+$/)).toBeVisible();

    const sltFrame = page.frameLocator('iframe[title="Splink Review Framing"]');
    await expect(sltFrame.locator('#main-interface-table')).toBeVisible({ timeout: 15_000 });

    // 1. Test `Columns` dropdown (`review-columns-dropdown`) toggling visible columns in `slt.js` iframe
    const colsBtn = page.getByTestId('review-columns-dropdown');
    await expect(colsBtn).toBeVisible({ timeout: 15_000 });
    const initialColsLabel = (await colsBtn.textContent()) ?? '';
    expect(initialColsLabel).toMatch(/Columns \(\d+\/\d+\)/);

    await colsBtn.click();
    const checkedItems = page.locator('[role="menuitemcheckbox"][aria-checked="true"]');
    await expect(checkedItems.first()).toBeVisible();
    const firstCheckedItem = checkedItems.first();
    const toggledCol = ((await firstCheckedItem.textContent()) ?? '').trim();
    expect(toggledCol.length).toBeGreaterThan(0);

    await expect(sltFrame.locator(`#main-interface-table .col_${toggledCol}`).first()).not.toHaveClass(
      /fuse-col-hidden/,
    );

    // Uncheck column -> hides `.col_<name>` inside sandboxed `slt.js` iframe
    await firstCheckedItem.click();
    await expect(
      page.locator('[role="menuitemcheckbox"]').filter({ hasText: toggledCol }).first(),
    ).toHaveAttribute('aria-checked', 'false');
    await expect(sltFrame.locator(`#main-interface-table .col_${toggledCol}`).first()).toHaveClass(
      /fuse-col-hidden/,
    );

    // Re-check column -> restores `.col_<name>` inside sandboxed `slt.js` iframe
    await page.locator('[role="menuitemcheckbox"]').filter({ hasText: toggledCol }).first().click();
    await expect(
      page.locator('[role="menuitemcheckbox"]').filter({ hasText: toggledCol }).first(),
    ).toHaveAttribute('aria-checked', 'true');
    await expect(sltFrame.locator(`#main-interface-table .col_${toggledCol}`).first()).not.toHaveClass(
      /fuse-col-hidden/,
    );
    await page.keyboard.press('Escape');

    // 2. Toggle `Scores Visible` (`toggle-blind-scores-btn`) and assert inline `WaterfallChartViewer` mounts
    const blindBtn = page.getByTestId('toggle-blind-scores-btn');
    await expect(blindBtn).toHaveAttribute('aria-pressed', 'false');
    await expect(page.getByText('Bayesian Evidence Breakdown')).toHaveCount(0);

    const scorePairResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/charts/score-pair') && r.request().method() === 'POST',
    );
    await blindBtn.click();
    const scorePairRes = await scorePairResPromise;
    expect(scorePairRes.status()).toBe(200);
    await expect(blindBtn).toHaveAttribute('aria-pressed', 'true');
    await expect(blindBtn).toContainText('Scores Visible');
    await expect(page.getByText('Bayesian Evidence Breakdown')).toBeVisible();
    await expect(page.locator('.vega-embed').first()).toBeVisible({ timeout: 15_000 });
    await expect(sltFrame.locator('body')).not.toHaveClass(/scores-hidden/);
    await assertWcag22AA(page, 'Review queue with inline waterfall');

    // 3. Advance via `Next` / `Previous` asserting `PUT /api/v1/review/rounds/{id}/cursor` persists `current_index`
    const cursorNext1Promise = page.waitForResponse(
      (r) =>
        r.url().includes(`/api/v1/review/rounds/${encodeURIComponent(roundId)}/cursor`) &&
        r.request().method() === 'PUT',
    );
    await page.getByTestId('decision-next-btn').click();
    const cursorNext1Res = await cursorNext1Promise;
    expect(cursorNext1Res.status()).toBe(200);
    expect((cursorNext1Res.request().postDataJSON() as CursorPutPayload).current_index).toBe(1);
    await expect(page.getByText(/^Pair 2 of \d+$/)).toBeVisible();

    const cursorNext2Promise = page.waitForResponse(
      (r) =>
        r.url().includes(`/api/v1/review/rounds/${encodeURIComponent(roundId)}/cursor`) &&
        r.request().method() === 'PUT',
    );
    await page.getByTestId('decision-next-btn').click();
    const cursorNext2Res = await cursorNext2Promise;
    expect(cursorNext2Res.status()).toBe(200);
    expect((cursorNext2Res.request().postDataJSON() as CursorPutPayload).current_index).toBe(2);
    await expect(page.getByText(/^Pair 3 of \d+$/)).toBeVisible();

    const cursorPrevPromise = page.waitForResponse(
      (r) =>
        r.url().includes(`/api/v1/review/rounds/${encodeURIComponent(roundId)}/cursor`) &&
        r.request().method() === 'PUT',
    );
    await page.getByTestId('decision-prev-btn').click();
    const cursorPrevRes = await cursorPrevPromise;
    expect(cursorPrevRes.status()).toBe(200);
    expect((cursorPrevRes.request().postDataJSON() as CursorPutPayload).current_index).toBe(1);
    await expect(page.getByText(/^Pair 2 of \d+$/)).toBeVisible();

    // 4. Switch tabs and reload page -> verify round resumes at saved pair index (`current_index = 1` -> Pair 2)
    await page.getByRole('tab', { name: 'Accuracy Dashboard' }).click();
    await expect(page.getByTestId('eval-dataset-toggle')).toBeVisible();
    await page.getByRole('tab', { name: 'Interactive Queue' }).click();
    await expect(page.getByText(/^Pair 2 of \d+$/)).toBeVisible();

    await page.reload();
    await expect(page.getByText('Workspaces & Projects')).toBeVisible({ timeout: 20_000 });
    const reopenResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/projects/open') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Open', exact: true }).first().click();
    expect((await reopenResPromise).status()).toBe(200);
    await expect(page.getByText('Data Ingestion & Normalization')).toBeVisible({ timeout: 20_000 });

    await page.getByTestId('stage-nav-review').click();
    await expect(page.getByText('Clerical Review Queue')).toBeVisible();
    await expect(page.getByText(/^Pair 2 of \d+$/)).toBeVisible({ timeout: 15_000 });

    // 5. Switch to `Review Rounds` tab (`PriorRoundsTable`) and verify in-progress round row
    await page.getByRole('tab', { name: 'Review Rounds' }).click();
    const roundsTable = page.getByTestId('review-rounds-table');
    await expect(roundsTable).toBeVisible();
    await expect(roundsTable).toContainText('Round 1');
    await expect(roundsTable).toContainText('in_progress');

    await page.getByRole('button', { name: 'Resume Review Queue' }).click();
    await expect(page.getByText(/^Pair 2 of \d+$/)).toBeVisible();

    // 6. Auto-label + Retrain + Click `Apply` (`apply-model-btn`, `POST /api/v1/training/models/{v}/apply`) & verify clusters refresh
    const autoLabelResPromise = page.waitForResponse(
      (r) =>
        r.url().includes(`/api/v1/review/rounds/${encodeURIComponent(roundId)}/auto-label`) &&
        r.request().method() === 'POST',
    );
    await page.getByTestId('auto-label-round-btn').click();
    expect((await autoLabelResPromise).status()).toBe(200);

    await expect(page.getByTestId('retrain-round-btn')).toBeVisible({ timeout: 15_000 });
    await page.getByRole('tab', { name: 'Review Rounds' }).click();
    await expect(page.getByTestId('review-rounds-table')).toContainText('ready_to_retrain');

    const retrainResPromise = page.waitForResponse(
      (r) =>
        r.url().includes(`/api/v1/review/rounds/${encodeURIComponent(roundId)}/retrain`) &&
        r.request().method() === 'POST',
    );
    await page.getByTestId('retrain-round-btn').click();
    expect([200, 202]).toContain((await retrainResPromise).status());

    const applyBtn = page.getByTestId('apply-model-btn');
    await expect(applyBtn).toBeVisible({ timeout: 35_000 });

    const applyModelResPromise = page.waitForResponse(
      (r) => /\/api\/v1\/training\/models\/v\d+\/apply$/.test(r.url()) && r.request().method() === 'POST',
    );
    const applyPredResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/predict') && r.request().method() === 'POST',
    );
    const applyClustResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/predict/cluster') && r.request().method() === 'POST',
    );
    await applyBtn.click();
    expect((await applyModelResPromise).status()).toBe(200);
    expect([200, 202]).toContain((await applyPredResPromise).status());
    expect([200, 202]).toContain((await applyClustResPromise).status());

    await expect(page.getByText(/Model v2 scored and clustered\./i).first()).toBeVisible({
      timeout: 45_000,
    });
    const viewClustersBtn = page.getByTestId('view-clusters-review-btn');
    await expect(viewClustersBtn).toBeVisible();
    await viewClustersBtn.click();

    await expect(page.getByText('Total Resolved Clusters')).toBeVisible({ timeout: 25_000 });
    const predStatusRes = await request.get(`${backendUrl}/api/v1/predict/status`, {
      headers: { Authorization: `Bearer ${backendToken}` },
    });
    expect(predStatusRes.status()).toBe(200);
    const predStatus = (await predStatusRes.json()) as PredictStatusResponse;
    expect(predStatus.clusters_model_version).toMatch(/^v0*2$/i);
    expect(predStatus.clusters_count ?? 0).toBeGreaterThan(0);

    await assertWcag22AALightAndDark(page, 'Post-apply refreshed clusters stage');
  });
});
