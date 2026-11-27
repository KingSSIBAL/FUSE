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

interface ProjectSummaryItem {
  name?: string;
  path?: string;
}

interface BridgeSeedPairRow {
  cid_a: string;
  uid_a: string;
  fn_a: string;
  sn_a: string;
  dob_a: string;
  cid_b: string;
  uid_b: string;
  city_b: string;
  email_b: string;
}

interface ClusterDetailBody {
  cluster_id: string;
  records?: Array<Record<string, unknown>>;
}

interface JobStatusBody {
  status?: string;
  params?: Record<string, unknown>;
  params_json?: Record<string, unknown>;
}

interface LineageSidecarBody {
  standard?: string;
  uk_rap_standard?: string;
  settings_hash16?: string;
  export_format?: string;
  splink_version?: string;
  duckdb_version?: string;
  libraries_snapshot?: Array<{ category?: string; term?: string; canonical?: string }>;
}

interface ModelPackageBody {
  model_version?: string;
  libraries_snapshot?: Array<{ category?: string; term?: string; canonical?: string }>;
}

interface BridgeItemBody {
  id: string;
  record_id: string;
  source_dataset: string;
  candidate_cluster_ids?: string[];
}

function csvCell(val: unknown, fb: string): string {
  const s =
    typeof val === 'string' && val.trim()
      ? val.trim()
      : typeof val === 'number'
        ? String(val)
        : fb;
  return `"${s.replace(/"/g, '""')}"`;
}

test.describe('Stage 4 Outputs, Provenance Exports, OWASP Sanitization & Bridge Focus Resolution', () => {
  test('Cluster weight summaries & density filter, Excel + GUILD lineage, OWASP pairs CSV, Model Package download & Incremental Bridge Focus Mode merge', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    const authHeaders = { Authorization: `Bearer ${backendToken}` };
    const tmpDir = process.env.FUSED_E2E_TMPDIR || os.tmpdir();

    await loadSplinkPreset(page, 'fake_1000');

    const projectsRes = await request.get(`${backendUrl}/api/v1/projects`, { headers: authHeaders });
    expect(projectsRes.status()).toBe(200);
    const projects = (await projectsRes.json()) as ProjectSummaryItem[];
    const projectDir = projects.find((p) => p.name === 'fake_1000')?.path ?? projects[0]?.path ?? '';
    expect(projectDir.length).toBeGreaterThan(0);

    // Seed a project-scoped synonym so `libraries_snapshot` is populated on export
    const synRes = await request.post(`${backendUrl}/api/v1/libraries/synonyms`, {
      headers: authHeaders,
      data: {
        category: 'address_terms',
        term: 'st',
        canonical: 'Street',
        variants: ['str'],
        scope: 'project',
      },
    });
    expect(synRes.status()).toBe(201);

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

    // 1. Open Stage 4 `Outputs` -> `Clusters & Graph`: test weight summary cards + density filter
    await page.getByTestId('stage-nav-outputs').click();
    await expect(page.getByText('Clusters, Incremental Linkage & Output Export')).toBeVisible();
    await page.getByRole('tab', { name: 'Clusters & Graph' }).click();

    const weightCards = page.getByTestId('cluster-weight-summary-cards');
    await expect(weightCards).toBeVisible({ timeout: 25_000 });
    await expect(weightCards).toContainText('Min Match Weight');
    await expect(weightCards).toContainText('Mean Match Weight');
    await expect(weightCards).toContainText('Max Match Weight');
    await expect(page.getByTestId('cluster-weight-summary-table')).toBeVisible();

    const densitySlider = page.getByRole('slider', { name: 'Minimum cluster density filter' });
    await expect(densitySlider).toBeVisible();
    await densitySlider.focus();
    await page.keyboard.press('End');
    await page.keyboard.press('ArrowLeft');
    await page.keyboard.press('ArrowLeft');
    await page.keyboard.press('ArrowLeft');
    await expect(page.getByText('0.85', { exact: true }).first()).toBeVisible();
    await page.keyboard.press('Home');
    await assertWcag22AALightAndDark(page, 'Outputs Clusters & Graph');

    // 2. Switch to `Export Datasets`: export Resolved Clusters as `.xlsx` + verify `.xlsx` & `.lineage.json` on disk, and Download Model Package (.json)
    await page.getByRole('tab', { name: 'Export Datasets' }).click();
    await page.getByRole('button', { name: /Microsoft Excel \(\.xlsx\)/i }).click();

    const excelExportResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/outputs/export/excel') && r.request().method() === 'POST',
    );
    await page.getByTestId('export-dataset-btn').click();
    const excelExportRes = await excelExportResPromise;
    expect([200, 202]).toContain(excelExportRes.status());
    const { job_id: excelJobId } = (await excelExportRes.json()) as { job_id: string };

    await expect(
      page.getByText(/Exported .* with \.lineage\.json provenance\./),
    ).toBeVisible({ timeout: 30_000 });

    const excelJobRes = await request.get(
      `${backendUrl}/api/v1/jobs/${encodeURIComponent(excelJobId)}`,
      { headers: authHeaders },
    );
    expect(excelJobRes.status()).toBe(200);
    const excelJob = (await excelJobRes.json()) as JobStatusBody;
    const rawResolvedXlsx =
      (excelJob.params ?? excelJob.params_json)?.['resolved_path'] ??
      path.join(projectDir, 'exports', 'clusters_v1.xlsx');
    const xlsxPath = typeof rawResolvedXlsx === 'string' ? rawResolvedXlsx : '';
    expect(xlsxPath.endsWith('.xlsx')).toBe(true);
    expect(fs.existsSync(xlsxPath)).toBe(true);
    expect(fs.statSync(xlsxPath).size).toBeGreaterThan(0);

    const lineagePath = `${xlsxPath}.lineage.json`;
    expect(fs.existsSync(lineagePath)).toBe(true);
    const lineageJson = JSON.parse(fs.readFileSync(lineagePath, 'utf8')) as LineageSidecarBody;
    expect(lineageJson.standard).toBe('GUILD');
    expect(lineageJson.export_format).toBe('xlsx');
    expect(lineageJson.settings_hash16).toMatch(/^[0-9a-f]{16}$/);
    expect(Boolean(lineageJson.splink_version)).toBe(true);
    expect(Boolean(lineageJson.duckdb_version)).toBe(true);
    expect(Array.isArray(lineageJson.libraries_snapshot)).toBe(true);
    expect(
      (lineageJson.libraries_snapshot ?? []).some(
        (entry) => entry.term === 'st' && entry.canonical === 'Street',
      ),
    ).toBe(true);

    // Click `Download Model Package (.json)` (`export-model-package-btn`) -> assert `fuse_model_v1_package.json` (never `vv1`) & `libraries_snapshot`
    const pkgDownloadPromise = page.waitForEvent('download');
    await page.getByTestId('export-model-package-btn').click();
    const pkgDownload = await pkgDownloadPromise;
    expect(pkgDownload.suggestedFilename()).toBe('fuse_model_v1_package.json');
    expect(pkgDownload.suggestedFilename()).not.toContain('vv');

    const downloadedPkgPath = await pkgDownload.path();
    expect(downloadedPkgPath).not.toBeNull();
    const pkgJson = JSON.parse(
      fs.readFileSync(downloadedPkgPath ?? '', 'utf8'),
    ) as ModelPackageBody;
    expect(Array.isArray(pkgJson.libraries_snapshot)).toBe(true);
    expect(
      (pkgJson.libraries_snapshot ?? []).some(
        (entry) => entry.term === 'st' && entry.canonical === 'Street',
      ),
    ).toBe(true);

    // 3. Synthesize deterministic 2-cluster bridge delta CSV + OWASP `=CMD` formula record
    // Select two distinct resolved clusters sharing `first_name`, where cluster A has null `city`/`email`
    // (giving zero null-level penalty) and cluster B has populated `city`/`email`, guaranteeing high match weight (> +10) to BOTH clusters!
    const seedSqlRes = await request.post(`${backendUrl}/api/v1/queries/execute`, {
      headers: authHeaders,
      data: {
        sql: [
          'SELECT CAST(c1.cluster_id AS VARCHAR) AS cid_a, CAST(s1.unique_id AS VARCHAR) AS uid_a,',
          '  s1.first_name AS fn_a, s1.surname AS sn_a, CAST(s1.dob AS VARCHAR) AS dob_a,',
          '  CAST(c2.cluster_id AS VARCHAR) AS cid_b, CAST(s2.unique_id AS VARCHAR) AS uid_b,',
          '  s2.city AS city_b, s2.email AS email_b',
          'FROM clusters c1',
          'JOIN src_fake_1000 s1 ON CAST(c1.unique_id AS VARCHAR) = CAST(s1.unique_id AS VARCHAR)',
          'JOIN clusters c2 ON CAST(c1.cluster_id AS VARCHAR) != CAST(c2.cluster_id AS VARCHAR)',
          'JOIN src_fake_1000 s2 ON CAST(c2.unique_id AS VARCHAR) = CAST(s2.unique_id AS VARCHAR)',
          'WHERE LOWER(TRIM(s1.first_name)) = LOWER(TRIM(s2.first_name))',
          '  AND s1.surname IS NOT NULL AND s1.dob IS NOT NULL',
          '  AND s1.city IS NULL AND s1.email IS NULL',
          '  AND s2.city IS NOT NULL AND s2.email IS NOT NULL',
          'LIMIT 1',
        ].join(' '),
      },
    });
    expect(seedSqlRes.status()).toBe(200);
    const seedSqlBody = (await seedSqlRes.json()) as { rows: BridgeSeedPairRow[] };
    const seedPair = seedSqlBody.rows[0];
    expect(seedPair).toBeDefined();

    const [detailARes, detailBRes] = await Promise.all([
      request.get(
        `${backendUrl}/api/v1/outputs/clusters/${encodeURIComponent(seedPair?.cid_a ?? '')}`,
        { headers: authHeaders },
      ),
      request.get(
        `${backendUrl}/api/v1/outputs/clusters/${encodeURIComponent(seedPair?.cid_b ?? '')}`,
        { headers: authHeaders },
      ),
    ]);
    expect(detailARes.status()).toBe(200);
    expect(detailBRes.status()).toBe(200);
    const detailA = (await detailARes.json()) as ClusterDetailBody;
    const detailB = (await detailBRes.json()) as ClusterDetailBody;
    const memberUids = new Set<string>(
      [...(detailA.records ?? []), ...(detailB.records ?? [])]
        .map((r) => r['unique_id'])
        .filter((u): u is string | number => typeof u === 'string' || typeof u === 'number')
        .map(String),
    );
    expect(memberUids.size).toBeGreaterThanOrEqual(2);

    const deltaCsvPath = path.join(tmpDir, `delta_bridge_owasp_${String(Date.now())}.csv`);
    const deltaCsvContent = [
      'unique_id,first_name,surname,dob,city,email,cluster',
      `999001,${csvCell(seedPair?.fn_a, 'Logan')},${csvCell(seedPair?.sn_a, 'pMurphy')},${csvCell(seedPair?.dob_a, '1973-08-01')},${csvCell(seedPair?.city_b, 'Cooventyr')},${csvCell(seedPair?.email_b, 'loganmorgan43@mcbride-king.com')},999`,
      `"=CMD|'/C calc'!A0",${csvCell(seedPair?.fn_a, 'Logan')},,"",${csvCell(seedPair?.city_b, 'Cooventyr')},${csvCell(seedPair?.email_b, 'loganmorgan43@mcbride-king.com')},997`,
      '999002,"Zelda","Quatermass","1901-01-01","Inverness","zelda.quatermass@example.org",998',
    ].join('\n');
    fs.writeFileSync(deltaCsvPath, `${deltaCsvContent}\n`, 'utf8');

    // 4. Run Incremental Matching (`POST /api/v1/outputs/incremental`) & assert pending bridge row (`GET /api/v1/outputs/bridges`)
    await page.getByRole('tab', { name: 'Incremental Matching' }).click();
    await page.getByRole('textbox', { name: 'Delta file path' }).fill(deltaCsvPath);

    const incResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/outputs/incremental') && r.request().method() === 'POST',
    );
    await page.getByRole('button', { name: 'Run Incremental Match' }).click();
    expect([200, 202]).toContain((await incResPromise).status());
    await expect(
      page.getByText(/Incremental batch matched and touched-subgraph clusters updated\./i),
    ).toBeVisible({ timeout: 35_000 });

    const bridgesRes = await request.get(`${backendUrl}/api/v1/outputs/bridges`, {
      headers: authHeaders,
    });
    expect(bridgesRes.status()).toBe(200);
    const bridgesList = (await bridgesRes.json()) as BridgeItemBody[];
    const bridge999001 = bridgesList.find((b) => b.record_id === '999001') ?? bridgesList[0];
    expect(bridge999001).toBeDefined();
    expect((bridge999001?.candidate_cluster_ids ?? []).length).toBeGreaterThanOrEqual(2);
    const targetMergedClusterId = bridge999001?.candidate_cluster_ids?.[0] ?? '';
    expect(targetMergedClusterId.length).toBeGreaterThan(0);

    const inspectBridgeBtn = page.getByTestId('inspect-bridge-focus-btn').first();
    await expect(inspectBridgeBtn).toBeVisible({ timeout: 15_000 });

    // 5. Click `Inspect in Focus Mode` -> verify Focus Mode, `Bridge Candidate Inspection` banner & hydrated `(uid_r, src_r)` pair
    const bridgeTicketResPromise = page.waitForResponse(
      (r) =>
        r.url().includes('/api/v1/review/tool-ticket') &&
        r.url().includes('queue_source=bridge') &&
        r.request().method() === 'GET',
    );
    await inspectBridgeBtn.click();
    const bridgeTicketRes = await bridgeTicketResPromise;
    expect(bridgeTicketRes.status()).toBe(200);

    const ticketUrlObj = new URL(bridgeTicketRes.url());
    const ticketRecordId = ticketUrlObj.searchParams.get('record_id') ?? '';
    // Hydrated bridge pair format: `incoming_delta:999001:fake_1000:<real_member_uid>` (never synthetic `_cluster` / `_candidate`)
    expect(ticketRecordId).toContain('999001');
    expect(ticketRecordId).toContain('fake_1000');
    expect(ticketRecordId).not.toContain('_cluster');
    expect(ticketRecordId).not.toContain('_candidate');
    const recordIdParts = ticketRecordId.split(':');
    const hydratedUidR = recordIdParts[recordIdParts.length - 1] ?? '';
    expect(memberUids.has(hydratedUidR)).toBe(true);

    // Focus Mode hides shell sidebar & mounts `Bridge Candidate Inspection` banner
    await expect(page.getByRole('complementary', { name: 'Pipeline stages' })).toHaveCount(0);
    await expect(page.getByTestId('toggle-focus-mode-btn')).toHaveAttribute('aria-pressed', 'true');
    await expect(page.getByTestId('bridge-inspection-banner')).toBeVisible();
    await expect(page.getByTestId('bridge-inspection-badge')).toHaveText(
      'Bridge Candidate Inspection',
    );
    const sltFrame = page.frameLocator('iframe[title="Splink Review Framing"]');
    await expect(sltFrame.locator('#main-interface-table')).toBeVisible({ timeout: 15_000 });
    await assertWcag22AA(page, 'Bridge Focus Mode inspection');

    // 6. Click `Return to Bridge Queue` -> resolve bridge via `Merge` & verify `source_dataset` preserved in `GET /api/v1/outputs/clusters/{id}`
    await page.getByTestId('return-to-bridge-queue-btn').click();
    await expect(page.getByRole('complementary', { name: 'Pipeline stages' })).toBeVisible();

    const mergeBtn = page.getByRole('button', { name: /Merge (Clusters A & B|All)/i }).first();
    await expect(mergeBtn).toBeVisible();
    const resolveBridgePromise = page.waitForResponse(
      (r) =>
        r.url().includes(`/api/v1/outputs/bridges/${encodeURIComponent(bridge999001?.id ?? '')}/resolve`) &&
        r.request().method() === 'POST',
    );
    await mergeBtn.click();
    expect((await resolveBridgePromise).status()).toBe(200);
    await expect(page.getByText(/Resolved bridge record/i).first()).toBeVisible();

    const mergedClusterRes = await request.get(
      `${backendUrl}/api/v1/outputs/clusters/${encodeURIComponent(targetMergedClusterId)}`,
      { headers: authHeaders },
    );
    expect(mergedClusterRes.status()).toBe(200);
    const mergedCluster = (await mergedClusterRes.json()) as ClusterDetailBody;
    const mergedRecords = mergedCluster.records ?? [];
    expect(mergedRecords.length).toBeGreaterThanOrEqual(3);
    const distinctSources = new Set(
      mergedRecords
        .map((r) => r['source_dataset'])
        .filter((s): s is string => typeof s === 'string' && s.length > 0),
    );
    expect(distinctSources.has('incoming_delta')).toBe(true);
    expect(distinctSources.has('fake_1000')).toBe(true);

    // 7. Re-score full pairs so `=CMD|'/C calc'!A0` from `incoming_delta` is in `scored_v0001`, then export Pairwise Links as `.csv` & verify OWASP `'`-prefixing
    const rescoreRes = await request.post(`${backendUrl}/api/v1/predict`, {
      headers: authHeaders,
      data: { model_version: 'v1', mode: 'full', threshold_match_weight: -4.0 },
    });
    expect([200, 202]).toContain(rescoreRes.status());
    const { job_id: rescoreJobId } = (await rescoreRes.json()) as { job_id: string };
    await expect
      .poll(
        async () => {
          const jRes = await request.get(
            `${backendUrl}/api/v1/jobs/${encodeURIComponent(rescoreJobId)}`,
            { headers: authHeaders },
          );
          const jBody = (await jRes.json()) as JobStatusBody;
          return jBody.status;
        },
        { timeout: 45_000 },
      )
      .toBe('done');

    await page.getByRole('tab', { name: 'Export Datasets' }).click();
    await page.getByTestId('export-type-select').getByText('Pairwise Links').click();
    await page.getByRole('button', { name: /Standard CSV/i }).click();
    const owaspCheckbox = page.getByRole('checkbox', {
      name: 'Sanitize spreadsheet formulas (OWASP)',
    });
    await expect(owaspCheckbox).toBeChecked();

    const pairsCsvExportPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/outputs/export') && r.request().method() === 'POST',
    );
    await page.getByTestId('export-dataset-btn').click();
    const pairsCsvExportRes = await pairsCsvExportPromise;
    expect([200, 202]).toContain(pairsCsvExportRes.status());
    const { job_id: pairsJobId } = (await pairsCsvExportRes.json()) as { job_id: string };

    await expect
      .poll(
        async () => {
          const jRes = await request.get(
            `${backendUrl}/api/v1/jobs/${encodeURIComponent(pairsJobId)}`,
            { headers: authHeaders },
          );
          const jBody = (await jRes.json()) as JobStatusBody;
          return jBody.status;
        },
        { timeout: 35_000 },
      )
      .toBe('done');

    const pairsJobRes = await request.get(
      `${backendUrl}/api/v1/jobs/${encodeURIComponent(pairsJobId)}`,
      { headers: authHeaders },
    );
    const pairsJob = (await pairsJobRes.json()) as JobStatusBody;
    const rawPairsCsvPath =
      (pairsJob.params ?? pairsJob.params_json)?.['resolved_path'] ??
      path.join(projectDir, 'exports', 'pairs_v1.csv');
    const pairsCsvPath = typeof rawPairsCsvPath === 'string' ? rawPairsCsvPath : '';
    expect(fs.existsSync(pairsCsvPath)).toBe(true);

    const pairsCsvText = fs.readFileSync(pairsCsvPath, 'utf8');
    expect(pairsCsvText).toContain("'=CMD|'/C calc'!A0");
    expect(pairsCsvText).not.toMatch(/(?:^|,|\n)"?=CMD\|/m);
  });
});
