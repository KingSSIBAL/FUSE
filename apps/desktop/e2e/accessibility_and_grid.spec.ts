import {
  assertWcag22AA,
  assertWcag22AALightAndDark,
  expect,
  loadSplinkPreset,
  resolveBackendConnection,
  test,
} from './helpers';

interface GridQueryBody {
  table_name: string;
  offset: number;
  limit: number;
  sort_col?: string;
  sort_dir?: 'asc' | 'desc';
}

test.describe('WCAG 2.2 AA Behavioral Compliance, ARIA Snapshots & Virtualized DataGrid', () => {
  test('Semantic Landmark ARIA Snapshots: StageSidebar, JobBar, DataGrid & Review FocusMode', async ({
    page,
  }) => {
    const { entryUrl } = resolveBackendConnection();
    await page.goto(entryUrl);
    await expect(page.getByText('Workspaces & Projects')).toBeVisible({ timeout: 15_000 });

    // 1. StageSidebar landmark snapshot (initial locked pipeline state)
    const sidebar = page.getByRole('complementary', { name: 'Pipeline stages' });
    await expect(sidebar).toMatchAriaSnapshot(`
      - complementary "Pipeline stages":
        - button /Expand sidebar|Collapse sidebar/
        - navigation:
          - button "Projects (Ctrl+0) — Ready"
          - 'button "1 Ingest (Ctrl+1) — Locked: Open or create a project first" [disabled]'
          - 'button "2 Matching (Ctrl+2) — Locked: Complete data ingestion and normalization first" [disabled]'
          - 'button "3 Review (Ctrl+3) — Locked: Train a model and score candidate pairs first" [disabled]'
          - 'button "4 Export (Ctrl+4) — Locked: Execute clustering at threshold first" [disabled]'
    `);

    // 2. JobBar landmark snapshot (idle engine state)
    const jobBar = page.getByRole('region', { name: 'Job progress status bar' });
    await expect(jobBar).toMatchAriaSnapshot(`
      - region "Job progress status bar":
        - status: "Engine idle: No active jobs"
        - button "Idle — No active jobs"
        - button "Open job drawer"
        - text: /Engine( · RAM \\d+%)?/
    `);

    // 3. DataGrid landmark snapshot on `fake_1000` sample preview
    await loadSplinkPreset(page, 'fake_1000');
    const dataGrid = page.getByRole('region', { name: 'Data Grid' }).first();
    await expect(dataGrid).toBeVisible({ timeout: 15_000 });
    await expect(dataGrid).toMatchAriaSnapshot(`
      - region "Data Grid":
        - table:
          - rowgroup:
            - row /unique_id first_name surname dob city email/:
              - columnheader "unique_id"
              - columnheader "first_name"
              - columnheader "surname"
              - columnheader "dob"
              - columnheader "city"
              - columnheader "email"
          - rowgroup:
            - row /0 Robert Alan 1971-06-24/:
              - cell "0"
              - cell "Robert"
              - cell "Alan"
              - cell "1971-06-24"
    `);

    // 4. Train + Predict + Start Review Round -> FocusMode landmark snapshot
    await page.getByTestId('stage-nav-matching').click();
    await page.getByRole('tab', { name: /^Training$/i }).click();
    await page.getByTestId('start-training-btn').click();
    await expect(
      page.getByText(/Model trained\.|EM parameter training complete\./i).first(),
    ).toBeVisible({ timeout: 90_000 });

    await page.getByRole('tab', { name: /Predict & Cluster/i }).click();
    await page.getByTestId('run-predict-btn').click();
    await expect(
      page.getByText(/Pairwise scoring and clustering complete\.|Candidate pairs scored\./i).first(),
    ).toBeVisible({ timeout: 90_000 });

    await page.getByTestId('stage-nav-review').click();
    await page.getByTestId('start-review-round-btn').click();
    await expect(page.getByTestId('decision-match-btn')).toBeVisible({ timeout: 15_000 });

    await page.getByTestId('toggle-focus-mode-btn').click();
    // In Focus Mode, shell chrome (`StageSidebar`, `NextStepBanner`, `JobBar`) is unmounted
    await expect(page.getByRole('complementary', { name: 'Pipeline stages' })).toHaveCount(0);
    await expect(page.getByRole('region', { name: 'Job progress status bar' })).toHaveCount(0);
    await expect(page.getByRole('region', { name: 'Recommended next step' })).toHaveCount(0);

    await expect(page.locator('main')).toMatchAriaSnapshot(`
      - main:
        - heading "Clerical Review Queue" [level=1]
        - paragraph: /Pair 1 of \\d+/
        - button "Exit Focus" [pressed]
        - iframe
        - textbox "Clerical review note"
        - button "Previous" [disabled]
        - button "Next"
        - button "[M] Match"
        - button "[N] Non-Match"
        - button "[U] Unsure"
    `);
    await assertWcag22AA(page, 'Review Focus Mode');

    // Escape exits Focus Mode and restores shell landmarks
    await page.keyboard.press('Escape');
    await expect(page.getByRole('complementary', { name: 'Pipeline stages' })).toBeVisible();
    await expect(page.getByRole('region', { name: 'Job progress status bar' })).toBeVisible();
  });

  test('WCAG 2.2 SC 2.4.11 (Focus Not Obscured): Keyboard Tabbing Never Covered by TopBar, NextStepBanner, or JobBar', async ({
    page,
  }) => {
    await loadSplinkPreset(page, 'fake_1000');

    // Switch to Ingest -> Sources so `TopBar`, `NextStepBanner` ("Data normalized... -> Train Model"),
    // scrollable `<main>` controls, and bottom `JobBar` are all simultaneously visible.
    await page.getByRole('tab', { name: 'Sources' }).click();
    const nextBanner = page.getByRole('region', { name: 'Recommended next step' });
    await expect(nextBanner).toBeVisible();

    for (let step = 0; step < 28; step += 1) {
      await page.keyboard.press('Tab');
      const focusCheck = await page.evaluate(() => {
        const active = document.activeElement;
        if (!active || active === document.body || active === document.documentElement) {
          return { skipped: true, obscuredBy: null as string | null, tag: 'BODY' };
        }
        const rect = active.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) {
          return { skipped: true, obscuredBy: null as string | null, tag: active.tagName };
        }

        const header = document.querySelector('header');
        const banner = document.querySelector('[role="region"][aria-label="Recommended next step"]');
        const jobBar = document.querySelector('[role="region"][aria-label="Job progress status bar"]');

        const overlapsVertically = (chromeEl: Element | null): boolean => {
          if (!chromeEl || chromeEl.contains(active)) return false;
          const cRect = chromeEl.getBoundingClientRect();
          const left = Math.max(rect.left, cRect.left);
          const top = Math.max(rect.top, cRect.top);
          const ix = Math.max(0, Math.min(rect.right, cRect.right) - left);
          const iy = Math.max(0, Math.min(rect.bottom, cRect.bottom) - top);
          if (ix * iy <= 1) return false;

          // Check paint order at the intersection midpoint: if active paints on top of chromeEl
          // (e.g. skip link at z-[400] above TopBar z-40), it is not obscured under SC 2.4.11.
          const stack = document.elementsFromPoint(left + ix / 2, top + iy / 2);
          const activeIdx = stack.findIndex((el) => el === active || active.contains(el));
          const chromeIdx = stack.findIndex((el) => el === chromeEl || chromeEl.contains(el));
          if (activeIdx !== -1 && (chromeIdx === -1 || activeIdx < chromeIdx)) return false;

          return true;
        };

        if (overlapsVertically(header)) {
          return { skipped: false, obscuredBy: 'TopBar header', tag: active.tagName };
        }
        if (overlapsVertically(banner)) {
          return { skipped: false, obscuredBy: 'NextStepBanner', tag: active.tagName };
        }
        if (overlapsVertically(jobBar)) {
          return { skipped: false, obscuredBy: 'JobBar', tag: active.tagName };
        }
        return { skipped: false, obscuredBy: null as string | null, tag: active.tagName };
      });

      expect(
        focusCheck.obscuredBy,
        `Tab stop #${String(step + 1)} (${focusCheck.tag}) obscured by ${String(focusCheck.obscuredBy)}`,
      ).toBeNull();
    }
  });

  test('WCAG 2.2 SC 2.5.7 (Dragging Alternatives): Move Up / Move Down Buttons Reorder MacroStepChain & ComparisonLevelEditor', async ({
    page,
  }) => {
    await loadSplinkPreset(page, 'fake_1000');

    // 1. MacroStepChain (`Ingest -> Macro Chain`) single-click Move Down / Move Up without pointer drag
    await page.getByRole('tab', { name: 'Macro Chain' }).click();
    await expect(page.getByText(/Macro Step Chain:/)).toBeVisible();

    // Ensure at least 2 distinct macro steps exist on the active column
    const moveDownButtons = page.getByRole('button', { name: /^Move .* down$/i });
    const existingMoveDownCount = await moveDownButtons.count();
    if (existingMoveDownCount < 2) {
      await page.getByRole('button', { name: '+ Strip Diacritics' }).click();
      await page.getByRole('button', { name: '+ Synonym Lookup' }).click();
    }
    await expect(moveDownButtons.first()).toBeVisible();

    const firstMoveDownLabel = await moveDownButtons.first().getAttribute('aria-label');
    expect(firstMoveDownLabel).toMatch(/^Move .+ down$/i);
    const movedStepName = (firstMoveDownLabel ?? '').replace(/^Move\s+/i, '').replace(/\s+down$/i, '');

    const saveMacroDownRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/normalize/macros') && r.request().method() === 'PUT',
    );
    await moveDownButtons.first().click();
    expect((await saveMacroDownRes).status()).toBe(200);
    await expect(page.getByRole('status').filter({ hasText: /Moved .* to position 2 of/i })).toBeVisible();

    // Move the same step back up via its enabled Move Up button
    const saveMacroUpRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/normalize/macros') && r.request().method() === 'PUT',
    );
    await page
      .getByRole('button', { name: `Move ${movedStepName} up` })
      .and(page.locator(':not([disabled])'))
      .first()
      .click();
    expect((await saveMacroUpRes).status()).toBe(200);
    await expect(page.getByRole('status').filter({ hasText: /Moved .* to position 1 of/i })).toBeVisible();

    // Modifying macros marks normalization stale and locks Stage 2 until normalization runs
    await page.getByRole('button', { name: 'Run Normalization' }).click();
    await expect(page.getByTestId('stage-nav-matching')).toBeEnabled({ timeout: 25_000 });

    // 2. ComparisonLevelEditor (`Matching -> Comparison Levels`) single-click Move Down / Move Up
    await page.getByTestId('stage-nav-matching').click();
    await page.getByRole('tab', { name: 'Comparison Levels' }).click();
    const levelsGroup = page.getByRole('group', { name: /Comparison levels for/i });
    await expect(levelsGroup).toBeVisible({ timeout: 15_000 });

    // Apply NameComparison preset so there are multiple movable middle levels between pinned Null and pinned ELSE
    await page.getByRole('button', { name: 'Apply Preset' }).click();

    // Pinned Null (index 0) and Terminal ELSE (last index) must have disabled move buttons
    await expect(levelsGroup.getByRole('button', { name: 'Move Null up' })).toBeDisabled();
    await expect(levelsGroup.getByRole('button', { name: 'Move Null down' })).toBeDisabled();
    await expect(levelsGroup.getByRole('button', { name: 'Move All other comparisons up' })).toBeDisabled();
    await expect(levelsGroup.getByRole('button', { name: 'Move All other comparisons down' })).toBeDisabled();

    const exactDownBtn = levelsGroup.getByRole('button', { name: 'Move Exact match down' });
    await expect(exactDownBtn).toBeEnabled();

    const saveCompRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/comparisons') && r.request().method() === 'PUT',
    );
    await exactDownBtn.click();
    expect((await saveCompRes).status()).toBe(200);
    await expect(
      levelsGroup.getByRole('status').filter({ hasText: /Moved Exact match to position 3 of/i }),
    ).toBeVisible();
  });

  test('WCAG 2.2 SC 2.5.8 (Target Size): Interactive Controls Meet >= 24x24 CSS px & >= 28px Compact Floor', async ({
    page,
  }) => {
    await loadSplinkPreset(page, 'fake_1000');

    const measureTargets = async (viewName: string): Promise<void> => {
      const violations = await page.evaluate(() => {
        // Inline prose GlossaryTerm triggers (`span.cursor-help`) satisfy WCAG 2.2 SC 2.5.8 Inline exception,
        // and `aria-hidden="true"` NumberInput half-height spinner adornments satisfy SC 2.5.8 Equivalent exception
        // (the >= 30px NumberInput field supports direct keyboard ArrowUp/ArrowDown & numeric entry).
        const controls = Array.from(
          document.querySelectorAll<HTMLElement>(
            'button:not([aria-hidden="true"]):not(.mantine-NumberInput-control), [role="button"]:not(span.cursor-help):not([aria-hidden="true"]), [role="tab"]',
          ),
        );
        const bad: Array<{ label: string; width: number; height: number; minExpected: number }> = [];
        for (const el of controls) {
          const style = window.getComputedStyle(el);
          if (
            style.display === 'none' ||
            style.visibility === 'hidden' ||
            Number(style.opacity) === 0 ||
            el.offsetParent === null
          ) {
            continue;
          }
          const rect = el.getBoundingClientRect();
          if (rect.width === 0 && rect.height === 0) continue;
          const w = Math.round(rect.width * 10) / 10;
          const h = Math.round(rect.height * 10) / 10;
          // WCAG 2.2 SC 2.5.8 requires >= 24x24 CSS px on all interactive targets;
          // DESIGN_BRIEF.md §11 requires >= 28px on compact Mantine buttons/ActionIcons/tabs and >= 32px on comfortable stage nav.
          const isStageNav = el.hasAttribute('data-testid') && (el.getAttribute('data-testid') ?? '').startsWith('stage-nav-');
          const isMantineControl =
            el.classList.contains('mantine-Button-root') ||
            el.classList.contains('mantine-ActionIcon-root') ||
            el.getAttribute('role') === 'tab';
          const minHeight = isStageNav ? 32 : isMantineControl ? 28 : 24;
          if (w < 24 || h < minHeight) {
            bad.push({
              label: (el.getAttribute('aria-label') || el.textContent || el.tagName).trim().slice(0, 50),
              width: w,
              height: h,
              minExpected: minHeight,
            });
          }
        }
        return bad;
      });
      expect(violations, `SC 2.5.8 target size violations on ${viewName}`).toEqual([]);
    };

    await measureTargets('Ingest Profile & DataGrid pagination');
    await page.getByRole('tab', { name: 'Macro Chain' }).click();
    await expect(page.getByText(/Macro Step Chain:/)).toBeVisible();
    await measureTargets('Ingest MacroStepChain Move Up/Down & Quick Add controls');

    await page.getByTestId('stage-nav-matching').click();
    await page.getByRole('tab', { name: 'Comparison Levels' }).click();
    await expect(page.getByRole('group', { name: /Comparison levels for/i })).toBeVisible();
    await measureTargets('Matching ComparisonLevelEditor controls');
  });

  test('Media & Viewport Adaptation: prefers-reduced-motion, forced-colors, 1280x720 & 1366x768 @ 125% Scaling', async ({
    page,
  }) => {
    await loadSplinkPreset(page, 'fake_1000');

    // 1. `prefers-reduced-motion: reduce` collapses CSS transition & animation durations (`src/index.css`)
    await page.emulateMedia({ reducedMotion: 'reduce' });
    const motionCheck = await page.evaluate(() => {
      const mql = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      const sidebar = document.querySelector('aside[aria-label="Pipeline stages"]');
      const td = sidebar ? window.getComputedStyle(sidebar).transitionDuration : '';
      return { matches: mql, sidebarTransitionSec: parseFloat(td || '0') };
    });
    expect(motionCheck.matches).toBe(true);
    expect(motionCheck.sidebarTransitionSec).toBeLessThanOrEqual(0.001);
    await page.emulateMedia({ reducedMotion: 'no-preference' });

    // 2. `forced-colors: active` preserves semantic icon + text badges without colour-only meaning
    await page.emulateMedia({ forcedColors: 'active' });
    const forcedActive = await page.evaluate(
      () => window.matchMedia('(forced-colors: active)').matches,
    );
    expect(forcedActive).toBe(true);
    await expect(page.getByTestId('stage-nav-ingest')).toHaveAttribute(
      'aria-label',
      /1 Ingest \(Ctrl\+1\) — (Done|Ready)/,
    );
    await page.emulateMedia({ forcedColors: 'none' });

    // 3. Minimum 1280x720 viewport & 1366x768 @ 125% Windows scaling (~1093x614 CSS px)
    for (const vp of [
      { width: 1280, height: 720, label: '1280x720 minimum window' },
      { width: 1093, height: 614, label: '1366x768 @ 125% scaling' },
    ]) {
      await page.setViewportSize({ width: vp.width, height: vp.height });
      // Sidebar auto-collapses (< 1440px) to compact icon rail
      const sidebar = page.getByRole('complementary', { name: 'Pipeline stages' });
      await expect(sidebar.getByRole('button', { name: 'Expand sidebar' })).toBeVisible();
      const sidebarBox = await sidebar.boundingBox();
      expect(sidebarBox?.width ?? 0, `Collapsed sidebar width at ${vp.label}`).toBeLessThanOrEqual(64);

      // Command palette (`Ctrl+K`) opens and navigates cleanly at compact viewport
      await page.keyboard.press('Control+k');
      const paletteInput = page.getByRole('combobox', { name: 'Search commands or stages' });
      await expect(paletteInput).toBeVisible();
      await page.keyboard.press('Escape');
      await expect(paletteInput).toHaveCount(0);
    }

    await page.setViewportSize({ width: 1280, height: 800 });
    await assertWcag22AALightAndDark(page, 'Post-viewport Ingest stage');
  });

  test('Virtualized DataGrid: 250-Row DOM Windowing + Scroll, Server Arrow Sort & Keyboard Row Activation', async ({
    page,
  }) => {
    // Route `POST /api/v1/grid/query` through to the real Python DuckDB Arrow sidecar with `limit: 250`
    // so DataGrid receives 250 real `src_fake_1000` records (`rows.length > 100` -> `@tanstack/react-virtual` active).
    let lastGridReqBody: GridQueryBody | null = null;
    await page.route('**/api/v1/grid/query', async (route) => {
      const raw = route.request().postDataJSON() as GridQueryBody;
      lastGridReqBody = raw;
      await route.continue({
        postData: JSON.stringify({ ...raw, limit: 250 }),
      });
    });

    await loadSplinkPreset(page, 'fake_1000');

    const gridRegion = page.getByRole('region', { name: 'Data Grid' }).first();
    await expect(gridRegion).toBeVisible({ timeout: 15_000 });

    // 1. Verify `@tanstack/react-virtual` DOM windowing mounts <= 45 rows out of 250 loaded Arrow rows
    await expect
      .poll(async () => gridRegion.locator('tbody tr[role="row"]').count())
      .toBeGreaterThan(10);
    const initialDomRowCount = await gridRegion.locator('tbody tr[role="row"]').count();
    expect(initialDomRowCount).toBeLessThanOrEqual(50);

    // 2. Scroll virtualized DataGrid container -> new rows mount dynamically while DOM row count stays bounded
    const firstCellBeforeScroll = await gridRegion
      .locator('tbody tr[role="row"]')
      .first()
      .innerText();
    await gridRegion.evaluate((el) => {
      el.scrollTop = 4800;
    });
    await expect
      .poll(async () => gridRegion.locator('tbody tr[role="row"]').first().innerText())
      .not.toBe(firstCellBeforeScroll);
    const scrolledDomRowCount = await gridRegion.locator('tbody tr[role="row"]').count();
    expect(scrolledDomRowCount).toBeLessThanOrEqual(50);

    // 3. Keyboard server-side sorting (`Enter` / `Space` on `<th scope="col" tabindex="0">`)
    const firstNameHeader = gridRegion.getByRole('columnheader', { name: /^first_name/i });
    await firstNameHeader.focus();
    const sortAscRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/grid/query') && r.request().method() === 'POST',
    );
    await page.keyboard.press('Enter');
    expect((await sortAscRes).status()).toBe(200);
    await expect(firstNameHeader).toHaveAttribute('aria-sort', 'ascending');
    expect((lastGridReqBody as GridQueryBody | null)?.sort_col).toBe('first_name');
    expect((lastGridReqBody as GridQueryBody | null)?.sort_dir).toBe('asc');

    const sortDescRes = page.waitForResponse(
      (r) => r.url().endsWith('/api/v1/grid/query') && r.request().method() === 'POST',
    );
    await page.keyboard.press('Space');
    expect((await sortDescRes).status()).toBe(200);
    await expect(firstNameHeader).toHaveAttribute('aria-sort', 'descending');
    expect((lastGridReqBody as GridQueryBody | null)?.sort_dir).toBe('desc');

    // 4. Keyboard row activation (`Enter` on clickable cluster row opens Cluster Member Records modal)
    await page.getByTestId('stage-nav-matching').click();
    await page.getByRole('tab', { name: /^Training$/i }).click();
    await page.getByTestId('start-training-btn').click();
    await expect(
      page.getByText(/Model trained\.|EM parameter training complete\./i).first(),
    ).toBeVisible({ timeout: 90_000 });

    await page.getByRole('tab', { name: /Predict & Cluster/i }).click();
    await page.getByTestId('run-predict-btn').click();
    await expect(
      page.getByText(/Pairwise scoring and clustering complete\.|Candidate pairs scored\./i).first(),
    ).toBeVisible({ timeout: 90_000 });

    await page.getByTestId('stage-nav-outputs').click();
    await page.getByRole('tab', { name: 'Clusters & Graph' }).click();
    await expect(page.getByText('Total Resolved Clusters')).toBeVisible({ timeout: 25_000 });

    const clustersGrid = page.getByRole('region', { name: 'Data Grid' }).first();
    const firstClusterRow = clustersGrid.locator('tbody tr[role="row"][tabindex="0"]').first();
    await expect(firstClusterRow).toBeVisible();
    await firstClusterRow.focus();
    await page.keyboard.press('Enter');

    await expect(page.getByRole('dialog', { name: /Cluster .* Member Records/i })).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog', { name: /Cluster .* Member Records/i })).toHaveCount(0);
  });
});
