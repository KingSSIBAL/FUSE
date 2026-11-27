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

interface ProblemDetailsBody {
  code?: string;
  title?: string;
  status?: number;
  detail?: string;
  remediation?: string;
}

interface ProjectSummaryItem {
  name?: string;
  path?: string;
}

interface HoldoutSampleResponseBody {
  status: string;
  round_id?: string | null;
  label_set_id?: string;
  round?: { id: string } | null;
}

interface LabelSetItem {
  id: string;
  name: string;
  kind: string;
}

interface WorksheetExportBody {
  path: string;
  row_count: number;
  columns: string[];
}

interface LabelSubmitPayload {
  scores_visible?: boolean;
}

interface LabelImportResponseBody {
  imported_count: number;
  positive_count: number;
  negative_count: number;
}

function parseCsvRows(raw: string): string[][] {
  const rows: string[][] = [];
  let curRow: string[] = [];
  let curField = '';
  let inQuotes = false;

  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (inQuotes) {
      if (ch === '"') {
        if (raw[i + 1] === '"') {
          curField += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        curField += ch ?? '';
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      curRow.push(curField);
      curField = '';
    } else if (ch === '\r') {
      if (raw[i + 1] === '\n') i += 1;
      curRow.push(curField);
      rows.push(curRow);
      curRow = [];
      curField = '';
    } else if (ch === '\n') {
      curRow.push(curField);
      rows.push(curRow);
      curRow = [];
      curField = '';
    } else {
      curField += ch ?? '';
    }
  }
  if (curField.length > 0 || curRow.length > 0) {
    curRow.push(curField);
    rows.push(curRow);
  }
  return rows.filter((r) => !(r.length === 1 && r[0] === ''));
}

function escapeCsvCell(val: string): string {
  if (/[",\r\n]/.test(val)) {
    return `"${val.replace(/"/g, '""')}"`;
  }
  return val;
}

test.describe('Stage 3 Stratified Holdout Quarantine, Blind Lock & Worksheet Round-Trip', () => {
  test('Holdout blind quarantine lock across human rounds, worksheet CSV export/import, SQLite backup & kind conflict', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    const authHeaders = { Authorization: `Bearer ${backendToken}` };
    await loadSplinkPreset(page, 'fake_1000');

    const projectsRes = await request.get(`${backendUrl}/api/v1/projects`, { headers: authHeaders });
    expect(projectsRes.status()).toBe(200);
    const projects = (await projectsRes.json()) as ProjectSummaryItem[];
    const projectDir = projects.find((p) => p.name === 'fake_1000')?.path ?? projects[0]?.path ?? '';
    expect(projectDir.length).toBeGreaterThan(0);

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

    // 1. Sample 4-band Holdout Set on Stage 3
    await page.getByTestId('stage-nav-review').click();
    await expect(page.getByText('Clerical Review Queue')).toBeVisible();

    await page.getByTestId('holdout-size-select').selectOption('50');
    const holdoutResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/review/holdout-sample') && r.request().method() === 'POST',
    );
    await page.getByTestId('generate-holdout-btn').click();
    const holdoutRes = await holdoutResPromise;
    expect([200, 201]).toContain(holdoutRes.status());
    const holdoutBody = (await holdoutRes.json()) as HoldoutSampleResponseBody;
    const holdoutRoundId = holdoutBody.round_id ?? holdoutBody.round?.id ?? '';
    expect(holdoutRoundId.length).toBeGreaterThan(0);

    const labelSetsRes = await request.get(`${backendUrl}/api/v1/review/label-sets`, {
      headers: authHeaders,
    });
    expect(labelSetsRes.status()).toBe(200);
    const labelSets = (await labelSetsRes.json()) as LabelSetItem[];
    const holdoutSet = labelSets.find((ls) => ls.kind === 'holdout');
    expect(holdoutSet).toBeDefined();
    const holdoutLabelSetName = holdoutSet?.name ?? 'Holdout Measuring Set';

    // 2. Assert Holdout Quarantine badges & disabled `Blind Mode (Locked)` button
    await expect(page.getByTestId('holdout-dataset-badge')).toHaveText(
      'Holdout Dataset (Quarantined from Training)',
    );
    await expect(page.getByTestId('holdout-quarantine-badge')).toHaveText(
      'Holdout Dataset (Quarantined from Training)',
    );
    const blindLockBtn = page.getByTestId('toggle-blind-scores-btn');
    await expect(blindLockBtn).toBeDisabled();
    await expect(blindLockBtn).toContainText('Blind Mode (Locked)');
    await assertWcag22AA(page, 'Holdout blind review banner');

    // 3. Verify `POST /api/v1/charts/score-pair` and `GET /api/v1/dashboard/errors` return 409 `HOLDOUT_BLIND_LOCKED`
    const lockedWaterfallRes = await request.post(`${backendUrl}/api/v1/charts/score-pair`, {
      headers: authHeaders,
      data: { uid_l: '0', uid_r: '1' },
    });
    expect(lockedWaterfallRes.status()).toBe(409);
    expect(lockedWaterfallRes.headers()['content-type']).toContain('application/problem+json');
    const wfProblem = (await lockedWaterfallRes.json()) as ProblemDetailsBody;
    expect(wfProblem.code).toBe('HOLDOUT_BLIND_LOCKED');

    const lockedErrorsRes = await request.get(`${backendUrl}/api/v1/dashboard/errors`, {
      headers: authHeaders,
    });
    expect(lockedErrorsRes.status()).toBe(409);
    expect(lockedErrorsRes.headers()['content-type']).toContain('application/problem+json');
    const errProblem = (await lockedErrorsRes.json()) as ProblemDetailsBody;
    expect(errProblem.code).toBe('HOLDOUT_BLIND_LOCKED');

    // 4. Start & select a human round while holdout is `in_progress` -> verify `scores_visible` stays locked `false`
    const humanSetRes = await request.post(`${backendUrl}/api/v1/review/label-sets`, {
      headers: authHeaders,
      data: { name: 'Concurrent Human Set', kind: 'human' },
    });
    expect(humanSetRes.status()).toBe(201);
    const humanSet = (await humanSetRes.json()) as LabelSetItem;

    const humanRoundRes = await request.post(`${backendUrl}/api/v1/review/rounds`, {
      headers: authHeaders,
      data: { label_set_id: humanSet.id },
    });
    expect([200, 201]).toContain(humanRoundRes.status());

    // Remount ReviewView so `useReviewRoundLoader` fetches both the new human round and the in-progress holdout round
    await page.getByTestId('stage-nav-matching').click();
    await expect(page.getByText('Matching Rules & Model Training')).toBeVisible();
    const roundsReloadRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/review/rounds') && r.request().method() === 'GET',
    );
    await page.getByTestId('stage-nav-review').click();
    await roundsReloadRes;
    await expect(page.getByText('Clerical Review Queue')).toBeVisible();

    // Ensure the concurrent human round is active in Interactive Queue
    await page.getByRole('tab', { name: 'Review Rounds' }).click();
    const firstRoundsTable = page.getByTestId('review-rounds-table');
    await expect(firstRoundsTable).toBeVisible();
    const humanRow = firstRoundsTable.locator('tbody tr').filter({ hasNotText: 'Holdout' }).first();
    await expect(humanRow).toBeVisible();
    const openHumanBtn = humanRow.getByRole('button', { name: 'Open' });
    if ((await openHumanBtn.count()) > 0) {
      await openHumanBtn.click();
    } else {
      await page.getByRole('tab', { name: 'Interactive Queue' }).click();
    }

    // Even on the human round, blind mode stays locked while the holdout round is in_progress
    await expect(page.getByTestId('holdout-dataset-badge')).toHaveCount(0);
    await expect(page.getByTestId('decision-match-btn')).toBeVisible({ timeout: 15_000 });
    await expect(blindLockBtn).toBeDisabled();
    await expect(blindLockBtn).toContainText('Blind Mode (Locked)');

    const humanLabelPostPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/review/labels') && r.request().method() === 'POST',
    );
    await page.getByTestId('decision-match-btn').click();
    const humanLabelPost = await humanLabelPostPromise;
    expect([200, 201]).toContain(humanLabelPost.status());
    const humanLabelPayload = humanLabelPost.request().postDataJSON() as LabelSubmitPayload;
    expect(humanLabelPayload.scores_visible).toBe(false);

    // Return to the Holdout round via PriorRoundsTable
    await page.getByRole('tab', { name: 'Review Rounds' }).click();
    const roundsTable = page.getByTestId('review-rounds-table');
    await expect(roundsTable).toBeVisible();
    const holdoutRow = roundsTable.locator('tbody tr').filter({ hasText: 'Holdout' }).first();
    await expect(holdoutRow).toBeVisible();
    await holdoutRow.getByRole('button', { name: 'Open' }).click();
    await expect(page.getByTestId('holdout-quarantine-badge')).toBeVisible();

    // 5. Export Holdout Worksheet to `.csv` in `FUSED_E2E_TMPDIR` and populate `clerical_match_score` (1 / 0)
    const tmpDir = process.env.FUSED_E2E_TMPDIR || os.tmpdir();
    const rawWorksheetCsvPath = path.join(tmpDir, `holdout_ws_${String(Date.now())}.csv`);

    await page.getByTestId('worksheet-format-select').selectOption('csv');
    const uiExportResPromise = page.waitForResponse(
      (r) =>
        r.url().includes(`/api/v1/review/rounds/${encodeURIComponent(holdoutRoundId)}/export-worksheet`) &&
        r.request().method() === 'POST',
    );
    await page.getByTestId('export-worksheet-btn').click();
    const uiExportRes = await uiExportResPromise;
    expect(uiExportRes.status()).toBe(200);
    const uiExportBody = (await uiExportRes.json()) as WorksheetExportBody;
    expect(fs.existsSync(uiExportBody.path)).toBe(true);

    // Also export directly to `rawWorksheetCsvPath` inside `FUSED_E2E_TMPDIR`
    const directWsRes = await request.post(
      `${backendUrl}/api/v1/review/rounds/${encodeURIComponent(holdoutRoundId)}/export-worksheet`,
      {
        headers: authHeaders,
        data: { format: 'csv', destination_path: rawWorksheetCsvPath },
      },
    );
    expect(directWsRes.status()).toBe(200);
    const wsExport = (await directWsRes.json()) as WorksheetExportBody;
    expect(fs.existsSync(rawWorksheetCsvPath)).toBe(true);
    expect(wsExport.row_count).toBeGreaterThan(0);

    const parsedRows = parseCsvRows(fs.readFileSync(rawWorksheetCsvPath, 'utf8'));
    const header = parsedRows[0] ?? [];
    expect(header).toContain('unique_id_l');
    expect(header).toContain('unique_id_r');
    expect(header).toContain('clerical_match_score');
    expect(header).not.toContain('match_weight');
    expect(header).not.toContain('match_probability');
    expect(header).not.toContain('cluster_l');

    const scoreColIdx = header.indexOf('clerical_match_score');
    expect(scoreColIdx).toBeGreaterThanOrEqual(0);
    const dataRows = parsedRows.slice(1);
    expect(dataRows.length).toBe(wsExport.row_count);

    const populatedLines = [
      header.map(escapeCsvCell).join(','),
      ...dataRows.map((row, idx) => {
        const copy = [...row];
        while (copy.length <= scoreColIdx) copy.push('');
        copy[scoreColIdx] = idx % 2 === 0 ? '1' : '0';
        return copy.map(escapeCsvCell).join(',');
      }),
    ];
    const annotatedCsvPath = path.join(tmpDir, `holdout_annotated_${String(Date.now())}.csv`);
    fs.writeFileSync(annotatedCsvPath, `${populatedLines.join('\n')}\n`, 'utf8');

    // 6. Re-import via `Import Annotations` (`PairwiseLabelImportModal` -> `POST /api/v1/review/labels/import` `kind='holdout'`)
    await page.getByTestId('import-annotations-btn').click();
    await expect(page.getByText('Import Holdout Worksheet Annotations')).toBeVisible();
    await expect(page.getByTestId('import-target-kind-select')).toHaveValue('holdout');

    await page.getByTestId('import-file-path-input').fill(annotatedCsvPath);
    const importHoldoutResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/review/labels/import') && r.request().method() === 'POST',
    );
    await page.getByTestId('submit-import-labels-btn').click();
    const importHoldoutRes = await importHoldoutResPromise;
    expect(importHoldoutRes.status()).toBe(200);
    const importReqBody = importHoldoutRes.request().postDataJSON() as {
      kind?: string;
      round_id?: string;
    };
    expect(importReqBody.kind).toBe('holdout');
    expect(importReqBody.round_id).toBe(holdoutRoundId);

    const importBody = (await importHoldoutRes.json()) as LabelImportResponseBody;
    expect(importBody.imported_count).toBe(wsExport.row_count);
    expect(importBody.positive_count).toBeGreaterThan(0);
    expect(importBody.negative_count).toBeGreaterThan(0);

    // 7. Verify `project.sqlite.bak` exists on disk after holdout round completion & blind lock is lifted
    await expect(page.getByText(/Review Round \d+ Complete/)).toBeVisible({ timeout: 15_000 });
    await expect(page.getByTestId('retrain-round-btn')).toBeDisabled();

    const sqliteBackupPath = path.join(projectDir, 'project.sqlite.bak');
    await expect
      .poll(() => fs.existsSync(sqliteBackupPath) && fs.statSync(sqliteBackupPath).size > 0)
      .toBe(true);

    const unlockedErrorsRes = await request.get(`${backendUrl}/api/v1/dashboard/errors`, {
      headers: authHeaders,
    });
    expect(unlockedErrorsRes.status()).toBe(200);

    await assertWcag22AALightAndDark(page, 'Completed holdout round summary');

    // 8. Verify importing `kind='imported'` into the same holdout `label_set_name` returns `409` `LABEL_SET_KIND_CONFLICT`
    const conflictRes = await request.post(`${backendUrl}/api/v1/review/labels/import`, {
      headers: authHeaders,
      data: {
        file_path: annotatedCsvPath,
        uid_l_col: 'unique_id_l',
        uid_r_col: 'unique_id_r',
        score_col: 'clerical_match_score',
        kind: 'imported',
        label_set_name: holdoutLabelSetName,
      },
    });
    expect(conflictRes.status()).toBe(409);
    expect(conflictRes.headers()['content-type']).toContain('application/problem+json');
    const conflictProblem = (await conflictRes.json()) as ProblemDetailsBody;
    expect(conflictProblem.code).toBe('LABEL_SET_KIND_CONFLICT');
  });
});
