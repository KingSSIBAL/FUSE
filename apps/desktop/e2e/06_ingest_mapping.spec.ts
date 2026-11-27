import {
  assertWcag22AA,
  expect,
  loadSplinkPreset,
  resolveBackendConnection,
  test,
} from './helpers';

interface MappingUpdatePayload {
  source_name: string;
  mapping: Record<string, string>;
}

interface ProjectConfigBody {
  sources?: Array<{
    name?: string;
    mapping?: Record<string, string>;
  }>;
}

test.describe('Stage 1 Ingest — Cross-Source Column Mapping Alignment', () => {
  test('validates duplicate target columns, edits canonicalName, toggles Linked/Ignored & saves mappings on febrl3_link_and_dedupe', async ({
    page,
    request,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();

    // 1. Load 2-source `febrl3_link_and_dedupe` (`febrl3_a` + `febrl3_b`) and open `Mapping` tab
    await loadSplinkPreset(page, 'febrl3_link_and_dedupe');

    await page.getByRole('tab', { name: 'Mapping' }).click();
    await expect(page.getByText('Cross-Source Column Alignment')).toBeVisible();
    await expect(page.getByText('febrl3_a ↔ febrl3_b')).toBeVisible();
    await expect(page.getByTestId('column-mapping-row').first()).toBeVisible({ timeout: 15_000 });

    const saveBtn = page.getByTestId('save-column-mappings-btn');
    await expect(saveBtn).toBeEnabled();

    // 2. Duplicate right-column selection triggers error alert and disables `Save Mappings`
    const surnameSelect = page.getByLabel('Target column for surname');
    await expect(surnameSelect).toHaveValue('surname');
    await surnameSelect.selectOption('given_name');

    const dupAlert = page.getByRole('alert').filter({ hasText: /Duplicate target column selection \(given_name\)/i });
    await expect(dupAlert).toBeVisible();
    await expect(saveBtn).toBeDisabled();

    // 3. Fix duplicate mapping -> alert clears and `Save Mappings` re-enables
    await surnameSelect.selectOption('surname');
    await expect(dupAlert).toHaveCount(0);
    await expect(saveBtn).toBeEnabled();

    // 4. Edit inline `canonicalName` input on `surname` -> `family_name`
    const surnameCanonInput = page.getByLabel('Canonical column name for surname');
    await expect(surnameCanonInput).toBeVisible();
    await surnameCanonInput.fill('family_name');
    await expect(surnameCanonInput).toHaveValue('family_name');

    // 5. Toggle `Linked` / `Ignored` on `state` row
    const stateRow = page
      .getByTestId('column-mapping-row')
      .filter({ has: page.getByLabel('Target column for state') });
    const stateToggleBtn = stateRow.getByTestId('toggle-mapped-btn');
    await expect(stateToggleBtn).toHaveText('Linked');

    await stateToggleBtn.click();
    await expect(stateToggleBtn).toHaveText('Ignored');

    // Verify toggling back to `Linked` works, then leave `state` as `Ignored` to assert unmapped persistence
    await stateToggleBtn.click();
    await expect(stateToggleBtn).toHaveText('Linked');
    await stateToggleBtn.click();
    await expect(stateToggleBtn).toHaveText('Ignored');

    // 6. Save via `Save Mappings` (`PUT /api/v1/sources/mapping` for both anchor & secondary source)
    const mappingPuts: MappingUpdatePayload[] = [];
    const onMappingPut = (res: {
      url: () => string;
      status: () => number;
      request: () => { method: () => string; postDataJSON: () => unknown };
    }): void => {
      if (res.url().endsWith('/api/v1/sources/mapping') && res.request().method() === 'PUT' && res.status() === 200) {
        mappingPuts.push(res.request().postDataJSON() as MappingUpdatePayload);
      }
    };
    page.on('response', onMappingPut);

    await saveBtn.click();
    await expect.poll(() => mappingPuts.length, { timeout: 15_000 }).toBe(2);
    page.off('response', onMappingPut);

    const putA = mappingPuts.find((p) => p.source_name === 'febrl3_a');
    const putB = mappingPuts.find((p) => p.source_name === 'febrl3_b');
    expect(putA?.mapping['surname']).toBe('family_name');
    expect(putB?.mapping['surname']).toBe('family_name');
    expect(putA?.mapping['state']).toBeUndefined();
    expect(putB?.mapping['state']).toBeUndefined();

    await expect(
      page.getByText("Saved column mappings for 'febrl3_a' and 'febrl3_b'."),
    ).toBeVisible();

    // Confirm persisted config on backend
    const cfgRes = await request.get(`${backendUrl}/api/v1/projects/config`, {
      headers: { Authorization: `Bearer ${backendToken}` },
    });
    expect(cfgRes.status()).toBe(200);
    const cfg = (await cfgRes.json()) as ProjectConfigBody;
    const srcA = cfg.sources?.find((s) => s.name === 'febrl3_a');
    const srcB = cfg.sources?.find((s) => s.name === 'febrl3_b');
    expect(srcA?.mapping?.['surname']).toBe('family_name');
    expect(srcB?.mapping?.['surname']).toBe('family_name');
    expect(srcA?.mapping?.['state']).toBeUndefined();
    expect(srcB?.mapping?.['state']).toBeUndefined();

    // 7. WCAG 2.2 AA audit on Mapping tab
    await assertWcag22AA(page, 'Ingest Mapping tab');
  });
});
