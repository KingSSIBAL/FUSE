import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  assertWcag22AA,
  assertWcag22AALightAndDark,
  expect,
  loadSplinkPreset,
  resolveBackendConnection,
  test,
} from './helpers';

interface ScoredPairPreviewItem {
  unique_id_l?: string | number | null;
  unique_id_r?: string | number | null;
  join_key_l?: string | number | null;
  join_key_r?: string | number | null;
  match_weight?: number;
}

interface PairsPreviewResponseBody {
  rows?: ScoredPairPreviewItem[];
}

interface DashboardCurvesBody {
  precision_recall?: Array<{ x: number; y: number }>;
  roc?: Array<{ x: number; y: number }>;
}

interface EvaluationReportBody {
  project_name?: string;
  html_report?: string;
  markdown_report?: string;
}

test.describe('Stage 3 Accuracy Dashboard, Label Import, Curves, Model Diff & Evaluation Report', () => {
  test('Pairwise label CSV detect & import, Auto/Holdout/Training & F-beta toggles, chart tabs, ModelDiffAndErrorsPanel & evaluation report export', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    const authHeaders = { Authorization: `Bearer ${backendToken}` };
    await loadSplinkPreset(page, 'fake_1000');

    // Train EM model + Predict & Cluster
    await page.getByTestId('stage-nav-matching').click();
    await page.getByRole('tab', { name: /^Training$/i }).click();
    await page.getByTestId('start-training-btn').click();
    await expect(
      page.getByText(/Model trained\.|EM parameter training complete\./i).first(),
    ).toBeVisible({ timeout: 45_000 });

    await page.getByRole('tab', { name: /Predict & Cluster/i }).click();
    await page.getByTestId('run-predict-btn').click();
    await expect(
      page.getByText(/Pairwise scoring and clustering complete\.|Candidate pairs scored\./i).first(),
    ).toBeVisible({ timeout: 45_000 });

    // Produce a second model version (v0002) via round auto-label + retrain so ModelDiffAndErrorsPanel has genuine v1 vs v2 parameter diffs
    const lsRes = await request.post(`${backendUrl}/api/v1/review/label-sets`, {
      headers: authHeaders,
      data: { name: 'Calibration Diff Set', kind: 'human' },
    });
    expect(lsRes.status()).toBe(201);
    const lsBody = (await lsRes.json()) as { id: string };
    const rrRes = await request.post(`${backendUrl}/api/v1/review/rounds`, {
      headers: authHeaders,
      data: { label_set_id: lsBody.id },
    });
    expect([200, 201]).toContain(rrRes.status());
    const rrBody = (await rrRes.json()) as { id: string };
    const autoRes = await request.post(
      `${backendUrl}/api/v1/review/rounds/${encodeURIComponent(rrBody.id)}/auto-label`,
      { headers: authHeaders },
    );
    expect(autoRes.status()).toBe(200);
    const retrainRes = await request.post(
      `${backendUrl}/api/v1/review/rounds/${encodeURIComponent(rrBody.id)}/retrain`,
      { headers: authHeaders },
    );
    expect([200, 202]).toContain(retrainRes.status());
    const { job_id: retrainJobId } = (await retrainRes.json()) as { job_id: string };
    await expect
      .poll(
        async () => {
          const jRes = await request.get(
            `${backendUrl}/api/v1/jobs/${encodeURIComponent(retrainJobId)}`,
            { headers: authHeaders },
          );
          const jBody = (await jRes.json()) as { status?: string };
          return jBody.status;
        },
        { timeout: 35_000 },
      )
      .toBe('done');

    // Fetch real scored pairs so our imported pairwise CSV exercises Training curves & error pairs
    const pairsRes = await request.get(`${backendUrl}/api/v1/predict/pairs?limit=20`, {
      headers: authHeaders,
    });
    expect(pairsRes.status()).toBe(200);
    const pairsPayload = (await pairsRes.json()) as PairsPreviewResponseBody;
    const previewRows = pairsPayload.rows ?? [];
    expect(previewRows.length).toBeGreaterThanOrEqual(4);

    const tmpDir = process.env.FUSED_E2E_TMPDIR || os.tmpdir();
    const pairwiseCsvPath = path.join(tmpDir, `pairwise_labels_${String(Date.now())}.csv`);
    const csvLines = ['unique_id_l,unique_id_r,clerical_match_score'];
    previewRows.slice(0, 8).forEach((r, idx) => {
      const uL = String(r.unique_id_l ?? r.join_key_l ?? idx);
      const uR = String(r.unique_id_r ?? r.join_key_r ?? idx + 100);
      // Mix 1.0 and 0.0 scores across high/low weights to ensure both positive/negative and discrepancy coverage
      const score = idx % 2 === 0 ? '1' : '0';
      csvLines.push(`${uL},${uR},${score}`);
    });
    fs.writeFileSync(pairwiseCsvPath, `${csvLines.join('\n')}\n`, 'utf8');

    // 1. Open Stage 3 `Accuracy Dashboard` tab
    await page.getByTestId('stage-nav-review').click();
    await page.getByRole('tab', { name: 'Accuracy Dashboard' }).click();
    await expect(page.getByTestId('eval-dataset-toggle')).toBeVisible();

    // 2. Open `Import Pairwise Labels`, click `Detect Columns` (`POST /api/v1/sources/preview`), submit import (`POST /api/v1/review/labels/import`)
    await page.getByRole('button', { name: 'Import Pairwise Labels' }).click();
    await expect(page.getByText('Import External Pairwise Labels')).toBeVisible();

    await page.getByTestId('import-file-path-input').fill(pairwiseCsvPath);
    const previewResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/sources/preview') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Detect Columns' }).click();
    const previewRes = await previewResPromise;
    expect(previewRes.status()).toBe(200);

    await expect(page.getByLabel('Left ID Column')).toHaveValue('unique_id_l');
    await expect(page.getByLabel('Right ID Column')).toHaveValue('unique_id_r');
    await expect(page.getByLabel('Match Score Column')).toHaveValue('clerical_match_score');

    const importResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/review/labels/import') && r.request().method() === 'POST',
    );
    await page.getByTestId('submit-import-labels-btn').click();
    expect((await importResPromise).status()).toBe(200);
    await expect(page.getByText(/Imported \d+ labels/i).first()).toBeVisible({ timeout: 15_000 });

    // 3. Toggle `Auto` / `Holdout` / `Training` evaluation dataset modes (`eval-dataset-toggle`)
    const autoBtn = page.getByTestId('eval-mode-auto-btn');
    const holdoutBtn = page.getByTestId('eval-mode-holdout-btn');
    const trainingBtn = page.getByTestId('eval-mode-training-btn');

    await expect(autoBtn).toHaveAttribute('aria-pressed', 'true');

    const holdoutKpiPromise = page.waitForResponse(
      (r) =>
        r.url().includes('/api/v1/dashboard/kpis') &&
        r.url().includes('evaluation_mode=holdout') &&
        r.request().method() === 'GET',
    );
    await holdoutBtn.click();
    expect((await holdoutKpiPromise).status()).toBe(200);
    await expect(holdoutBtn).toHaveAttribute('aria-pressed', 'true');
    await expect(page.getByTestId('ht-unbiased-badge')).toBeVisible();

    const trainingKpiPromise = page.waitForResponse(
      (r) =>
        r.url().includes('/api/v1/dashboard/kpis') &&
        r.url().includes('evaluation_mode=training') &&
        r.request().method() === 'GET',
    );
    await trainingBtn.click();
    expect((await trainingKpiPromise).status()).toBe(200);
    await expect(trainingBtn).toHaveAttribute('aria-pressed', 'true');

    await autoBtn.click();
    await expect(autoBtn).toHaveAttribute('aria-pressed', 'true');

    // 4. Toggle `F0.5` / `F1` / `F2`
    const fBetaGroup = page.getByRole('group', { name: 'F-beta weight selector' });
    await fBetaGroup.getByRole('button', { name: 'F0.5', exact: true }).click();
    await expect(fBetaGroup.getByRole('button', { name: 'F0.5', exact: true })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(page.getByText('Pairwise F0.5 Score')).toBeVisible();

    await fBetaGroup.getByRole('button', { name: 'F2', exact: true }).click();
    await expect(fBetaGroup.getByRole('button', { name: 'F2', exact: true })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(page.getByText('Pairwise F2 Score')).toBeVisible();

    await fBetaGroup.getByRole('button', { name: 'F1', exact: true }).click();
    await expect(fBetaGroup.getByRole('button', { name: 'F1', exact: true })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(page.getByText('Pairwise F1 Score')).toBeVisible();

    // 5. Switch across `Weight Distribution`, `PR & ROC Curves` (`GET /api/v1/dashboard/curves`), and `Bayesian Waterfall`
    await page.getByRole('tab', { name: /Weight Distribution/i }).click();
    await expect(page.getByText('Match Weight Distribution')).toBeVisible({ timeout: 15_000 });
    await expect(page.locator('.vega-embed').first()).toBeVisible({ timeout: 15_000 });

    const curvesResPromise = page
      .waitForResponse(
        (r) => r.url().includes('/api/v1/dashboard/curves') && r.request().method() === 'GET',
        { timeout: 10_000 },
      )
      .catch(() => null);
    await page.getByRole('tab', { name: /PR & ROC Curves/i }).click();
    const maybeCurvesRes = await curvesResPromise;
    if (maybeCurvesRes) {
      expect(maybeCurvesRes.status()).toBe(200);
      const curvesBody = (await maybeCurvesRes.json()) as DashboardCurvesBody;
      expect((curvesBody.precision_recall ?? []).length).toBeGreaterThan(0);
      expect((curvesBody.roc ?? []).length).toBeGreaterThan(0);
    } else {
      const directCurvesRes = await request.get(`${backendUrl}/api/v1/dashboard/curves`, {
        headers: authHeaders,
      });
      expect(directCurvesRes.status()).toBe(200);
    }
    await expect(page.getByTestId('pr-roc-curves-grid')).toBeVisible({ timeout: 15_000 });
    await expect(page.getByTestId('pr-curve-panel')).toBeVisible();
    await expect(page.getByTestId('roc-curve-panel')).toBeVisible();

    const waterfallResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/charts/score-pair') && r.request().method() === 'POST',
    );
    await page.getByRole('tab', { name: /Bayesian Waterfall/i }).click();
    expect((await waterfallResPromise).status()).toBe(200);
    await expect(page.getByText('Bayesian Evidence Breakdown')).toBeVisible();
    await expect(page.locator('.vega-embed').first()).toBeVisible({ timeout: 15_000 });

    // 6. Verify Stage 3 `ModelDiffAndErrorsPanel` (`DSH-04`)
    const compareResPromise = page.waitForResponse(
      (r) => r.url().includes('/api/v1/dashboard/compare-models') && r.request().method() === 'GET',
    );
    const errorsResPromise = page.waitForResponse(
      (r) => r.url().includes('/api/v1/dashboard/errors') && r.request().method() === 'GET',
    );
    await page.getByTestId('dashboard-errors-diff-tab').click();
    expect((await compareResPromise).status()).toBe(200);
    expect((await errorsResPromise).status()).toBe(200);

    await expect(page.getByText('Model Version Parameter Diffs')).toBeVisible();
    await expect(page.getByRole('table', { name: 'Model parameter differences' })).toBeVisible();
    await page.getByLabel('Changed only').check();
    await page.getByLabel('Changed only').uncheck();

    await expect(page.getByText('Error Drill-Down (FP / FN)')).toBeVisible();
    const errorTable = page.getByRole('table', {
      name: 'False positive and false negative error pairs',
    });
    if (await errorTable.isVisible()) {
      const inspectBtn = errorTable.getByRole('button', { name: 'Inspect' }).first();
      if (await inspectBtn.isVisible()) {
        const inspectWfPromise = page.waitForResponse(
          (r) => r.url().endsWith('/api/v1/charts/score-pair') && r.request().method() === 'POST',
        );
        await inspectBtn.click();
        expect((await inspectWfPromise).status()).toBe(200);
        await expect(page.getByText('Bayesian Evidence Breakdown')).toBeVisible();
      }
    }
    await assertWcag22AA(page, 'ModelDiffAndErrorsPanel active');

    // 7. Click `Export Evaluation Report` (`export-eval-report-btn`, `GET /api/v1/dashboard/report`) + WCAG Light & Dark
    const reportResPromise = page.waitForResponse(
      (r) => r.url().includes('/api/v1/dashboard/report') && r.request().method() === 'GET',
    );
    const downloadPromise = page.waitForEvent('download');
    await page.getByTestId('export-eval-report-btn').click();
    const reportRes = await reportResPromise;
    expect(reportRes.status()).toBe(200);
    const reportBody = (await reportRes.json()) as EvaluationReportBody;
    expect(reportBody.html_report).toContain('FUSE Evaluation Report');
    expect(reportBody.markdown_report).toContain('# FUSE Evaluation Report');

    const download = await downloadPromise;
    expect(download.suggestedFilename()).toMatch(/^fuse_evaluation_report_v\d+\.html$/);
    expect(download.suggestedFilename()).not.toContain('vv');

    await assertWcag22AALightAndDark(page, 'Stage 3 Accuracy Dashboard');
  });
});
