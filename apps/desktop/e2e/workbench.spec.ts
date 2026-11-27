import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  assertWcag22AA,
  assertWcag22AALightAndDark,
  expect,
  loadSplinkPreset,
  resolveBackendConnection,
  setWorkbenchTheme,
  test,
} from './helpers';

interface ProblemDetailsBody {
  type?: string;
  title?: string;
  status?: number;
  detail?: string;
  remediation?: string;
  request_id?: string;
}

interface LabelSubmitPayload {
  clerical_match_score?: number | null;
  scores_visible?: boolean;
  uid_l?: string;
  uid_r?: string;
}

test.describe('FUSE End-to-End Workbench Suite', () => {
  test('Journey 1: fake_1000 5-Stage Deduplication, Real slt.js Iframe M/N/U + Nonce Bridge & Light/Dark WCAG 2.2 AA', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken, entryUrl } = resolveBackendConnection();

    // 1. Stage 0: Projects stage smoke + Light & Dark WCAG 2.2 AA (including color-contrast)
    await page.goto(entryUrl);
    await expect(page).toHaveTitle(/FUSE/i);
    await expect(page.locator('#root')).toBeVisible();
    await expect(page.getByText('Workspaces & Projects')).toBeVisible({ timeout: 15_000 });
    await assertWcag22AALightAndDark(page, 'Projects stage');

    // 2. Load bundled Splink 5 preset `fake_1000`
    await page.getByTestId('open-preset-modal-btn').click();
    await expect(page.getByText('Try a Bundled Splink 5 Dataset Preset')).toBeVisible();
    const fakePresetRes = page.waitForResponse(
      (r) => r.url().includes('/api/v1/projects/datasets/fake_1000/load') && r.request().method() === 'POST',
    );
    await page.getByTestId('load-preset-fake_1000-btn').click();
    expect([200, 201]).toContain((await fakePresetRes).status());

    // 3. Stage 1: Ingest & Profile + Light & Dark WCAG 2.2 AA
    await expect(page.getByText('Data Ingestion & Normalization')).toBeVisible({ timeout: 25_000 });
    await expect(page.locator('header').getByText('fake_1000')).toBeVisible();
    await assertWcag22AALightAndDark(page, 'Ingest stage');

    // 4. Verify read-only SQL Console AST guards & RFC 9457 ProblemDetails
    const validSqlRes = await request.post(`${backendUrl}/api/v1/queries/execute`, {
      headers: { Authorization: `Bearer ${backendToken}` },
      data: { sql: 'SELECT count(*) AS total_rows FROM src_fake_1000' },
    });
    expect(validSqlRes.status()).toBe(200);
    const validJson = (await validSqlRes.json()) as { rows: Array<{ total_rows: number }> };
    expect(validJson.rows[0]?.total_rows).toBe(1000);

    const forbiddenSqlRes = await request.post(`${backendUrl}/api/v1/queries/execute`, {
      headers: { Authorization: `Bearer ${backendToken}` },
      data: { sql: 'DROP VIEW src_fake_1000' },
    });
    expect([400, 403]).toContain(forbiddenSqlRes.status());
    expect(forbiddenSqlRes.headers()['content-type']).toContain('application/problem+json');
    const problemJson = (await forbiddenSqlRes.json()) as ProblemDetailsBody;
    expect(typeof problemJson.title).toBe('string');
    expect(typeof problemJson.remediation).toBe('string');
    expect(typeof problemJson.request_id).toBe('string');

    // 5. Verify ground-truth column designation
    await page.getByRole('tab', { name: 'Sources' }).click();
    const truthInput = page.getByTestId('truth-column-input');
    await expect(truthInput).toBeVisible();
    if ((await truthInput.inputValue()) !== 'cluster') {
      await truthInput.fill('cluster');
      const truthRes = page.waitForResponse(
        (r) => r.url().includes('/api/v1/sources/truth-column') && r.request().method() === 'PUT',
      );
      await page.getByTestId('save-column-designations-btn').click();
      expect((await truthRes).status()).toBe(200);
    }
    await expect(truthInput).toHaveValue('cluster');

    // 6. Stage 2: Matching Rules, EM Training & Predict/Cluster + Light & Dark WCAG 2.2 AA
    await page.getByTestId('stage-nav-matching').click();
    await expect(page.getByText('Matching Rules & Model Training')).toBeVisible();
    await assertWcag22AALightAndDark(page, 'Matching stage');

    await page.getByRole('tab', { name: /^Training$/i }).click();
    await expect(page.getByText('Splink 5 Training Supervisor')).toBeVisible();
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

    // 7. Stage 3: Clerical Review + Real Sandboxed `slt.js` Iframe M/N/U + Verified Nonce Roundtrip
    await page.getByTestId('stage-nav-review').click();
    await expect(page.getByText('Clerical Review Queue')).toBeVisible();
    await assertWcag22AALightAndDark(page, 'Review empty stage');

    const roundRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/review/rounds') && r.request().method() === 'POST',
    );
    await page.getByTestId('start-review-round-btn').click();
    expect([200, 201]).toContain((await roundRes).status());
    await expect(page.getByTestId('decision-match-btn')).toBeVisible({ timeout: 15_000 });

    const sltIframe = page.locator('iframe[title="Splink Review Framing"]');
    await expect(sltIframe).toBeVisible();
    await expect(sltIframe).toHaveAttribute('sandbox', 'allow-scripts');

    const sltFrame = page.frameLocator('iframe[title="Splink Review Framing"]');
    await expect(sltFrame.locator('#main-interface-table')).toBeVisible({ timeout: 15_000 });
    const embeddedNonce = await sltFrame
      .locator('#fuse-labelling-tool-root')
      .getAttribute('data-fuse-nonce');
    expect(embeddedNonce).toMatch(/^[0-9a-f]{32}$/);

    // Verify forged postMessage with wrong 128-bit nonce is strictly ignored (0 label submissions)
    let forgedLabelPostCount = 0;
    const countLabelReq = (req: { url: () => string; method: () => string }): void => {
      if (req.url().endsWith('/api/v1/review/labels') && req.method() === 'POST') {
        forgedLabelPostCount += 1;
      }
    };
    page.on('request', countLabelReq);
    await page.evaluate(() => {
      window.postMessage(
        {
          type: 'FUSE.labels',
          nonce: '00000000000000000000000000000000',
          scores_visible: false,
          rows: [{ uid_l: '0', uid_r: '1', clerical_match_score: 1.0 }],
        },
        '*',
      );
    });
    await expect(page.getByText(/^Pair 1 of \d+$/)).toBeVisible();
    expect(forgedLabelPostCount).toBe(0);
    page.off('request', countLabelReq);

    // Exercise real `slt.js` sandboxed iframe keystrokes (`m`, `n`, `u`) -> verified `nonce` postMessage -> POST /api/v1/review/labels
    const noncePair1 = embeddedNonce ?? '';
    await sltFrame.locator('#main-interface-table').click();
    const iframeMatchRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/review/labels') && r.request().method() === 'POST',
    );
    await page.keyboard.press('m');
    const matchHttpRes = await iframeMatchRes;
    expect([200, 201]).toContain(matchHttpRes.status());
    const matchBody = matchHttpRes.request().postDataJSON() as LabelSubmitPayload;
    expect(matchBody.clerical_match_score).toBe(1.0);
    expect(matchBody.scores_visible).toBe(false);
    await expect(page.getByText(/^Pair 2 of \d+$/)).toBeVisible();

    // Wait for Pair 2's fresh per-ticket 128-bit nonce before dispatching `n` inside the reloaded iframe
    await expect
      .poll(async () => {
        const nextNonce = await sltFrame
          .locator('#fuse-labelling-tool-root')
          .getAttribute('data-fuse-nonce')
          .catch(() => null);
        return Boolean(nextNonce && nextNonce !== noncePair1 && /^[0-9a-f]{32}$/.test(nextNonce));
      })
      .toBe(true);
    const noncePair2 =
      (await sltFrame.locator('#fuse-labelling-tool-root').getAttribute('data-fuse-nonce')) ?? '';
    await expect(sltFrame.locator('#main-interface-table')).toBeVisible({ timeout: 15_000 });
    await sltFrame.locator('#main-interface-table').click();
    const iframeNonMatchRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/review/labels') && r.request().method() === 'POST',
    );
    await page.keyboard.press('n');
    const nonMatchHttpRes = await iframeNonMatchRes;
    expect([200, 201]).toContain(nonMatchHttpRes.status());
    const nonMatchBody = nonMatchHttpRes.request().postDataJSON() as LabelSubmitPayload;
    expect(nonMatchBody.clerical_match_score).toBe(0.0);
    await expect(page.getByText(/^Pair 3 of \d+$/)).toBeVisible();

    // Wait for Pair 3's fresh per-ticket 128-bit nonce before dispatching `u` inside the reloaded iframe
    await expect
      .poll(async () => {
        const nextNonce = await sltFrame
          .locator('#fuse-labelling-tool-root')
          .getAttribute('data-fuse-nonce')
          .catch(() => null);
        return Boolean(nextNonce && nextNonce !== noncePair2 && /^[0-9a-f]{32}$/.test(nextNonce));
      })
      .toBe(true);
    await expect(sltFrame.locator('#main-interface-table')).toBeVisible({ timeout: 15_000 });
    await sltFrame.locator('#main-interface-table').click();
    const iframeUnsureRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/review/labels') && r.request().method() === 'POST',
    );
    await page.keyboard.press('u');
    const unsureHttpRes = await iframeUnsureRes;
    expect([200, 201]).toContain(unsureHttpRes.status());
    const unsureBody = unsureHttpRes.request().postDataJSON() as LabelSubmitPayload;
    expect(unsureBody.clerical_match_score).toBeNull();
    await expect(page.getByText(/^Pair 4 of \d+$/)).toBeVisible();

    // Toggle blind mode off -> verify `scores_visible: true` on subsequent label & audit Light/Dark contrast
    const blindBtn = page.getByTestId('toggle-blind-scores-btn');
    await blindBtn.click();
    await expect(blindBtn).toHaveAttribute('aria-pressed', 'true');
    await assertWcag22AALightAndDark(page, 'Review active queue');

    const visibleScoreRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/review/labels') && r.request().method() === 'POST',
    );
    await page.getByTestId('decision-match-btn').click();
    const visBody = (await visibleScoreRes).request().postDataJSON() as LabelSubmitPayload;
    expect(visBody.scores_visible).toBe(true);

    // Complete round via Oracle Auto-Label + Retrain
    const autoLabelRes = page.waitForResponse(
      (r) => r.url().includes('/auto-label') && r.request().method() === 'POST',
    );
    await page.getByTestId('auto-label-round-btn').click();
    expect((await autoLabelRes).status()).toBe(200);

    await expect(page.getByTestId('retrain-round-btn')).toBeVisible({ timeout: 10_000 });
    const retrainRes = page.waitForResponse(
      (r) => r.url().includes('/retrain') && r.request().method() === 'POST',
    );
    await page.getByTestId('retrain-round-btn').click();
    expect([200, 202]).toContain((await retrainRes).status());
    await expect(page.getByTestId('apply-model-btn')).toBeVisible({ timeout: 35_000 });

    // 8. Stage 4: Outputs, Clusters & Export + Light & Dark WCAG 2.2 AA
    await page.getByTestId('stage-nav-outputs').click();
    await expect(page.getByText('Clusters, Incremental Linkage & Output Export')).toBeVisible();
    await page.getByRole('tab', { name: 'Clusters & Graph' }).click();
    await expect(page.getByText('Total Resolved Clusters')).toBeVisible({ timeout: 25_000 });
    await assertWcag22AALightAndDark(page, 'Outputs clusters stage');

    await page.getByRole('tab', { name: 'Export Datasets' }).click();
    await assertWcag22AA(page, 'Outputs export stage (Light)');
    await setWorkbenchTheme(page, 'dark');
    await assertWcag22AA(page, 'Outputs export stage (Dark)');
    await setWorkbenchTheme(page, 'light');

    const exportRes = page.waitForResponse(
      (r) => r.url().includes('/api/v1/outputs/export') && r.request().method() === 'POST',
    );
    await page.getByTestId('export-dataset-btn').click();
    expect([200, 202]).toContain((await exportRes).status());
    await expect(page.getByText(/Exported .* with \.lineage\.json provenance\./)).toBeVisible({
      timeout: 30_000,
    });
  });

  test('Journey 2: febrl4 Multi-Table Record Linkage & Cross-Source Column Alignment', async ({
    page,
  }) => {
    await loadSplinkPreset(page, 'febrl4');

    await page.getByRole('tab', { name: 'Mapping' }).click();
    await expect(page.getByText('Cross-Source Column Alignment')).toBeVisible();
    await expect(page.getByTestId('column-mapping-row').first()).toBeVisible({ timeout: 15_000 });
    await assertWcag22AALightAndDark(page, 'Ingest cross-source mapping');

    const mapSaveRes = page.waitForResponse(
      (r) => r.url().includes('/api/v1/sources/mapping') && r.request().method() === 'PUT',
    );
    await page.getByTestId('save-column-mappings-btn').click();
    expect((await mapSaveRes).status()).toBe(200);
    await expect(page.getByText(/Saved column mappings/i)).toBeVisible({ timeout: 15_000 });

    await page.getByTestId('stage-nav-matching').click();
    await expect(page.getByText('Matching Rules & Model Training')).toBeVisible();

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

    await page.getByTestId('stage-nav-outputs').click();
    await page.getByRole('tab', { name: 'Clusters & Graph' }).click();
    await expect(page.getByText('Total Resolved Clusters')).toBeVisible({ timeout: 25_000 });
  });

  test('Journey 3: Incremental Matching & Ambiguous Bridge Resolution', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    await loadSplinkPreset(page, 'fake_1000');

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

    // Fetch two distinct multi-record clusters from the real engine to synthesize a true 2-cluster bridge delta CSV
    const clustersRes = await request.get(`${backendUrl}/api/v1/outputs/clusters`, {
      headers: { Authorization: `Bearer ${backendToken}` },
    });
    expect(clustersRes.status()).toBe(200);
    const clusterRows = (await clustersRes.json()) as Array<{ cluster_id: string; size: number }>;
    const multiClusters = clusterRows.filter((c) => c.size >= 2);
    expect(multiClusters.length).toBeGreaterThanOrEqual(2);
    const clusterA = multiClusters[0];
    const clusterB = multiClusters[1];
    expect(clusterA).toBeDefined();
    expect(clusterB).toBeDefined();

    const [detailARes, detailBRes] = await Promise.all([
      request.get(
        `${backendUrl}/api/v1/outputs/clusters/${encodeURIComponent(clusterA?.cluster_id ?? '')}`,
        { headers: { Authorization: `Bearer ${backendToken}` } },
      ),
      request.get(
        `${backendUrl}/api/v1/outputs/clusters/${encodeURIComponent(clusterB?.cluster_id ?? '')}`,
        { headers: { Authorization: `Bearer ${backendToken}` } },
      ),
    ]);
    const detailA = (await detailARes.json()) as { records?: Array<Record<string, unknown>> };
    const detailB = (await detailBRes.json()) as { records?: Array<Record<string, unknown>> };
    const recA = detailA.records?.find((r) => Boolean(r['first_name'] && r['surname'])) ?? detailA.records?.[0] ?? {};
    const recB = detailB.records?.find((r) => Boolean(r['dob'] && r['email'])) ?? detailB.records?.[0] ?? {};

    const tmpDir = process.env.FUSED_E2E_TMPDIR || os.tmpdir();
    const deltaCsvPath = path.join(tmpDir, `delta_bridge_${String(Date.now())}.csv`);
    const csvCell = (val: unknown, fb: string): string => {
      const s = typeof val === 'string' && val.trim() ? val.trim() : fb;
      return `"${s.replace(/"/g, '""')}"`;
    };
    const csvContent = [
      'unique_id,first_name,surname,dob,city,email,cluster',
      `999001,${csvCell(recA['first_name'], 'Robert')},${csvCell(recA['surname'], 'Alan')},${csvCell(recB['dob'], '1997-04-26')},${csvCell(recA['city'], 'London')},${csvCell(recB['email'], 'grace.kelly52@jones.com')},999`,
      '999002,"Zelda","Quatermass","1901-01-01","Inverness","zelda.quatermass@example.org",998',
    ].join('\n');
    fs.writeFileSync(deltaCsvPath, csvContent, 'utf8');

    await page.getByTestId('stage-nav-outputs').click();
    await page.getByRole('tab', { name: 'Incremental Matching' }).click();
    await expect(page.getByText('Incremental Matching').first()).toBeVisible();

    const pathInput = page.getByRole('textbox', { name: 'Delta file path' });
    await pathInput.fill(deltaCsvPath);

    const incRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/outputs/incremental') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Run Incremental Match' }).click();
    expect([200, 202]).toContain((await incRes).status());
    await expect(
      page.getByText(/Incremental batch matched and touched-subgraph clusters updated\./i),
    ).toBeVisible({ timeout: 30_000 });

    // Verify bridge item queued and resolve via Merge Clusters A & B
    const mergeBtn = page.getByRole('button', { name: /Merge (Clusters A & B|All)/i }).first();
    if (await mergeBtn.isVisible()) {
      const resolveRes = page.waitForResponse(
        (r) => r.url().includes('/api/v1/outputs/bridges/') && r.url().endsWith('/resolve') && r.request().method() === 'POST',
      );
      await mergeBtn.click();
      expect((await resolveRes).status()).toBe(200);
      await expect(page.getByText(/Resolved bridge record/i)).toBeVisible();
    }
  });

  test('Journey 4: RFC 9457 ProblemDetails Error Recovery & Job Cancel / Resume Lifecycle', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    await loadSplinkPreset(page, 'fake_1000');

    // 1. Verify RFC 9457 ProblemDetails on invalid non-existent source ingest + UI error recovery
    const badIngestRes = await request.post(`${backendUrl}/api/v1/sources`, {
      headers: { Authorization: `Bearer ${backendToken}` },
      data: {
        name: 'missing_source',
        file_path: 'C:/nonexistent_fuse_dir_e2e/missing.csv',
        unique_id_col: 'id',
      },
    });
    expect(badIngestRes.status()).toBeGreaterThanOrEqual(400);
    expect(badIngestRes.status()).toBeLessThan(500);
    expect(badIngestRes.headers()['content-type']).toContain('application/problem+json');
    const problem = (await badIngestRes.json()) as ProblemDetailsBody;
    expect(problem.status).toBe(badIngestRes.status());
    expect(Boolean(problem.remediation && problem.remediation.length > 5)).toBe(true);

    // Trigger UI-level blocking SQL validation failure -> UI surfaces error toast without crashing
    await page.getByTestId('stage-nav-matching').click();
    await page.getByRole('button', { name: 'Toggle custom SQL blocking composer' }).click();
    const sqlEditor = page.locator('[aria-label="Custom blocking SQL input"]');
    await expect(sqlEditor).toBeVisible();
    await sqlEditor.click();
    await page.keyboard.press('Control+A');
    await page.keyboard.type('l."first_name" != r."first_name"');
    const valResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/blocking/validate') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: /Add .*Rule/i }).click();
    const valRes = await valResPromise;
    expect(valRes.status()).toBe(200);
    const valBody = (await valRes.json()) as { valid: boolean; error?: string | null };
    expect(valBody.valid).toBe(false);
    expect(typeof valBody.error).toBe('string');
    await expect(page.locator('.mantine-Notification-root').first()).toBeVisible();

    // 2. Job Cancel -> Cancelled Status -> Resume Task -> Done Recovery in JobDrawer
    // Queue a multi-iteration EM job first so a second queued profile job can be deterministically cancelled via UI
    const firstJobRes = await request.post(`${backendUrl}/api/v1/training/run`, {
      headers: { Authorization: `Bearer ${backendToken}` },
      data: {
        kind: 'em',
        seed: 42,
        max_iterations: 200,
        em_convergence: 0.000001,
        fix_u_probabilities: false,
        estimate_without_term_frequencies: false,
        materialize_tf_tables: true,
      },
    });
    expect([200, 202]).toContain(firstJobRes.status());

    const secondJobRes = await request.post(`${backendUrl}/api/v1/profile`, {
      headers: { Authorization: `Bearer ${backendToken}` },
      data: { source_name: 'fake_1000' },
    });
    expect([200, 202]).toContain(secondJobRes.status());
    const { job_id: targetJobId } = (await secondJobRes.json()) as { job_id: string };
    expect(typeof targetJobId).toBe('string');

    // Cancel queued/running job via real backend endpoint & verify UI JobDrawer Resume flow
    const cancelApiRes = await request.post(
      `${backendUrl}/api/v1/jobs/${encodeURIComponent(targetJobId)}/cancel`,
      { headers: { Authorization: `Bearer ${backendToken}` } },
    );
    expect(cancelApiRes.status()).toBe(200);

    await page.getByRole('button', { name: 'Open job drawer' }).click();
    const drawer = page.getByRole('region', { name: 'Background Tasks Drawer' });
    await expect(drawer).toBeVisible();

    const resumeBtn = drawer.getByRole('button', { name: 'Resume Task' }).first();
    await expect(resumeBtn).toBeVisible({ timeout: 15_000 });
    const resumeHttpRes = page.waitForResponse(
      (r) =>
        r.url().includes(`/api/v1/jobs/${encodeURIComponent(targetJobId)}/resume`) &&
        r.request().method() === 'POST',
    );
    await resumeBtn.click();
    expect((await resumeHttpRes).status()).toBe(200);

    // Wait for resumed job to reach `done` in the real sidecar
    await expect
      .poll(
        async () => {
          const stRes = await request.get(
            `${backendUrl}/api/v1/jobs/${encodeURIComponent(targetJobId)}`,
            { headers: { Authorization: `Bearer ${backendToken}` } },
          );
          const body = (await stRes.json()) as { status?: string };
          return body.status;
        },
        { timeout: 30_000 },
      )
      .toBe('done');

    await drawer.getByRole('button', { name: 'Close background tasks drawer' }).click();
    await expect(drawer).toHaveCount(0);
  });
});
