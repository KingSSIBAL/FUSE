import {
  assertWcag22AA,
  expect,
  loadSplinkPreset,
  resolveBackendConnection,
  test,
} from './helpers';

interface PreflightRequestPayload {
  threshold_match_weight?: number;
  model_version?: string;
}

interface PreflightResponsePayload {
  estimated_pairs?: number | null;
  is_feasible?: boolean;
}

interface PredictRequestPayload {
  model_version?: string;
  mode?: string;
  threshold_match_weight?: number;
}

interface ClusterRequestPayload {
  model_version?: string;
  threshold_match_weight?: number;
  method?: string;
  ties_method?: string;
}

interface ClusterMetricsPayload {
  total_clusters: number;
  multi_record_clusters: number;
  max_cluster_size: number;
}

test.describe('Stage 2 Matching — 2-Source febrl4 Preflight, One-to-One Highest-Weight Clustering & Stage 4 Resolution', () => {
  test('Updates debounced preflight pair count on manual 3.5 threshold, runs One-to-One + Highest Weight clustering on febrl4, and resolves Stage 4 clusters cleanly', async ({
    page,
    request,
  }) => {
    test.setTimeout(180_000);
    const { backendUrl, backendToken } = resolveBackendConnection();
    await loadSplinkPreset(page, 'febrl4');

    // Train v1 on 2-source `febrl4` (`link_only`)
    await page.getByTestId('stage-nav-matching').click();
    await expect(page.getByText('Matching Rules & Model Training')).toBeVisible();

    await page.getByRole('tab', { name: /^Training$/i }).click();
    const trainResPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/training/run') && r.request().method() === 'POST',
    );
    await page.getByTestId('start-training-btn').click();
    expect([200, 202]).toContain((await trainResPromise).status());
    await expect(
      page.getByText(/EM parameter training complete\.|Model trained\./i).first(),
    ).toBeVisible({ timeout: 120_000 });

    // Open Predict & Cluster tab and await initial preflight before changing threshold to 3.5
    const initialPreflightPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/predict/preflight') && r.request().method() === 'POST',
    );
    await page.getByRole('tab', { name: /Predict & Cluster/i }).click();
    expect((await initialPreflightPromise).status()).toBe(200);

    // 1. Change manual threshold input (`3.5`) -> assert debounced POST /api/v1/predict/preflight updates candidate pair count
    const thresholdInput = page.getByRole('textbox', { name: 'Match weight cutoff threshold' });
    await expect(thresholdInput).toBeVisible();

    const preflight35Promise = page.waitForResponse((r) => {
      if (!r.url().endsWith('/api/v1/predict/preflight') || r.request().method() !== 'POST') {
        return false;
      }
      const body = r.request().postDataJSON() as PreflightRequestPayload | null;
      return body?.threshold_match_weight === 3.5;
    });
    await thresholdInput.fill('3.5');

    const preflight35Res = await preflight35Promise;
    expect(preflight35Res.status()).toBe(200);
    const preflight35Body = (await preflight35Res.json()) as PreflightResponsePayload;
    const expectedPairs = preflight35Body.estimated_pairs ?? 0;
    expect(expectedPairs).toBeGreaterThan(0);
    await expect(page.getByText(`${expectedPairs.toLocaleString()} pairs`)).toBeVisible();

    // 2. Select `One-to-One` (`single_best_links`) clustering + `Highest Weight` tie-breaking (`ties_method`)
    const clusteringModeGroup = page.getByRole('radiogroup', { name: 'Clustering mode' });
    await clusteringModeGroup.getByText('One-to-One', { exact: true }).click();
    await expect(clusteringModeGroup.getByRole('radio', { name: 'One-to-One' })).toBeChecked();

    const tieBreakingGroup = page.getByRole('radiogroup', { name: 'Tie-breaking method' });
    await expect(tieBreakingGroup).toBeVisible();
    await tieBreakingGroup.getByText('Highest Weight', { exact: true }).click();
    await expect(tieBreakingGroup.getByRole('radio', { name: 'Highest Weight' })).toBeChecked();

    // 3. Run Predict & Cluster (POST /api/v1/predict, POST /api/v1/predict/cluster)
    const predictPostPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/predict') && r.request().method() === 'POST',
    );
    const clusterPostPromise = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/predict/cluster') && r.request().method() === 'POST',
    );
    await page.getByTestId('run-predict-btn').click();

    const predictRes = await predictPostPromise;
    expect([200, 202]).toContain(predictRes.status());
    const predictReq = predictRes.request().postDataJSON() as PredictRequestPayload;
    expect(predictReq.threshold_match_weight).toBe(3.5);
    expect(predictReq.mode).toBe('full');

    const clusterRes = await clusterPostPromise;
    expect([200, 202]).toContain(clusterRes.status());
    const clusterReq = clusterRes.request().postDataJSON() as ClusterRequestPayload;
    expect(clusterReq).toMatchObject({
      threshold_match_weight: 3.5,
      method: 'single_best_links',
      ties_method: 'highest_weight',
    });

    await expect(
      page.getByText(/Pairwise scoring and clustering complete\./i).first(),
    ).toBeVisible({ timeout: 90_000 });
    await expect(page.getByTestId('view-clusters-btn')).toBeVisible();

    await assertWcag22AA(page, 'Stage 2 Predict & Cluster (febrl4 One-to-One)');

    // 4. Verify Stage 4 clusters resolve cleanly + WCAG 2.2 AA
    await page.getByTestId('view-clusters-btn').click();
    await expect(
      page.getByText('Clusters, Incremental Linkage & Output Export'),
    ).toBeVisible();
    await expect(page.getByText('Total Resolved Clusters')).toBeVisible({ timeout: 25_000 });

    const clustersGrid = page.getByRole('region', { name: 'Data Grid' }).first();
    await expect(clustersGrid).toBeVisible();
    await expect
      .poll(async () => clustersGrid.locator('tbody tr[role="row"]').count())
      .toBeGreaterThan(0);

    const metricsRes = await request.get(`${backendUrl}/api/v1/dashboard/cluster-metrics`, {
      headers: { Authorization: `Bearer ${backendToken}` },
    });
    expect(metricsRes.status()).toBe(200);
    const metricsBody = (await metricsRes.json()) as ClusterMetricsPayload;
    expect(metricsBody.total_clusters).toBeGreaterThan(0);
    expect(metricsBody.multi_record_clusters).toBeGreaterThan(0);
    // One-to-One bipartite linkage across 2 deduplicated sources yields max cluster size <= 2
    expect(metricsBody.max_cluster_size).toBeLessThanOrEqual(2);

    await assertWcag22AA(page, 'Stage 4 Outputs Resolved Clusters (febrl4)');
  });
});
