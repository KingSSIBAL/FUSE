import AxeBuilder from '@axe-core/playwright';
import { type Page } from '@playwright/test';
import { expect, test as base } from './fixtures';

export const WCAG_22_AA_TAGS = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa'];

export interface RuntimeGuard {
  allowConsoleError: (pattern: RegExp) => void;
  allow5xxUrl: (urlSubstring: string) => void;
  readonly pageErrors: readonly string[];
  readonly consoleErrors: readonly string[];
  readonly server5xx: readonly string[];
}

export function resolveBackendConnection(): {
  backendUrl: string;
  backendToken: string;
  entryUrl: string;
} {
  const backendPort = process.env.FUSED_BACKEND_PORT || '8000';
  const backendUrl = process.env.VITE_ENGINE_URL || `http://127.0.0.1:${backendPort}`;
  const backendToken =
    process.env.VITE_ENGINE_TOKEN || process.env.FUSED_BACKEND_TOKEN || 'dev-token';
  const entryUrl = `/?engine_url=${encodeURIComponent(backendUrl)}&token=${encodeURIComponent(backendToken)}`;
  return { backendUrl, backendToken, entryUrl };
}

function isBenignBrowserConsoleError(text: string, locationUrl: string): boolean {
  // Chromium logs expected HTTP 4xx responses (e.g. 404 before profile/clusters exist, 403 SQL guard) to console.
  if (/^Failed to load resource: the server responded with a status of 4\d\d\b/.test(text)) {
    return true;
  }
  // Vendored Observable stdlib.js inside the sandboxed slt.js iframe probes inline handler support under nonce CSP.
  if (
    locationUrl.includes('/api/v1/review/tool') &&
    text.includes('Executing inline event handler violates the following Content Security Policy directive')
  ) {
    return true;
  }
  return false;
}

export const test = base.extend<{ runtimeGuard: RuntimeGuard }>({
  runtimeGuard: [
    async ({ page, request }, use) => {
      const pageErrors: string[] = [];
      const consoleErrors: string[] = [];
      const server5xx: string[] = [];
      const allowedConsolePatterns: RegExp[] = [];
      const allowed5xxSubstrings: string[] = [];

      let tearingDown = false;

      await page.addInitScript(() => {
        // Guard against executing inside `<iframe sandbox="allow-scripts">` (slt.js lacks allow-same-origin).
        if (window === window.top) {
          window.localStorage.setItem('fuse_intro_completed', 'true');
          window.localStorage.setItem('fuse_reviewer_name', 'E2E Reviewer');
        }
      });

      page.on('pageerror', (err) => {
        if (tearingDown) return;
        pageErrors.push(err.stack || err.message);
      });

      page.on('console', (msg) => {
        if (tearingDown || msg.type() !== 'error') return;
        const text = msg.text();
        const loc = msg.location();
        if (isBenignBrowserConsoleError(text, loc.url)) return;
        if (allowedConsolePatterns.some((re) => re.test(text))) return;
        consoleErrors.push(`${text} (${loc.url})`);
      });

      page.on('response', (res) => {
        if (tearingDown) return;
        const status = res.status();
        const url = res.url();
        if (status >= 500 && !allowed5xxSubstrings.some((sub) => url.includes(sub))) {
          server5xx.push(`${status} ${res.request().method()} ${url}`);
        }
      });

      const guard: RuntimeGuard = {
        allowConsoleError: (pattern: RegExp) => {
          allowedConsolePatterns.push(pattern);
        },
        allow5xxUrl: (urlSubstring: string) => {
          allowed5xxSubstrings.push(urlSubstring);
        },
        pageErrors,
        consoleErrors,
        server5xx,
      };

      try {
        await use(guard);
      } finally {
        tearingDown = true;
        // Unmount the active SPA page before closing the backend workspace so in-flight React queries do not race store teardown.
        await page.goto('about:blank').catch(() => undefined);
        const { backendUrl, backendToken } = resolveBackendConnection();
        const authHeaders = { Authorization: `Bearer ${backendToken}` };
        try {
          const jobsRes = await request.get(`${backendUrl}/api/v1/jobs`, { headers: authHeaders });
          if (jobsRes.ok()) {
            const body = (await jobsRes.json()) as {
              items?: Array<{ id?: string; status?: string }>;
            };
            const activeIds = (body.items ?? [])
              .filter((j) => j.id && (j.status === 'queued' || j.status === 'running'))
              .map((j) => String(j.id));
            for (const jobId of activeIds) {
              await request
                .post(`${backendUrl}/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, {
                  headers: authHeaders,
                })
                .catch(() => undefined);
            }
            if (activeIds.length > 0) {
              await expect
                .poll(
                  async () => {
                    const checkRes = await request.get(`${backendUrl}/api/v1/jobs`, {
                      headers: authHeaders,
                    });
                    if (!checkRes.ok()) return true;
                    const checkBody = (await checkRes.json()) as {
                      items?: Array<{ status?: string }>;
                    };
                    return (checkBody.items ?? []).every(
                      (j) => j.status !== 'queued' && j.status !== 'running',
                    );
                  },
                  { timeout: 15_000 },
                )
                .toBe(true);
            }
          }
          await request
            .post(`${backendUrl}/api/v1/projects/close`, { headers: authHeaders })
            .catch(() => undefined);
        } catch {
          // Best-effort cleanup if backend was intentionally unreachable during test teardown.
        }
      }

      expect(pageErrors, 'Unexpected uncaught runtime pageerror(s)').toEqual([]);
      expect(consoleErrors, 'Unexpected runtime console.error message(s)').toEqual([]);
      expect(server5xx, 'Unexpected HTTP >= 500 server response(s)').toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };

export async function waitForFiniteAnimations(page: Page): Promise<void> {
  await page.evaluate(() => {
    for (const anim of document.getAnimations()) {
      if ('transitionProperty' in anim && anim.playState === 'running') {
        try {
          anim.finish();
        } catch {
          // Ignore non-finishable transitions.
        }
      }
    }
  });
  // Ensure no `react-transition-group` toast notification is mid-fade (`0 < opacity < 1`) during axe color sampling
  await expect
    .poll(async () =>
      page.evaluate(() => {
        const toasts = Array.from(
          document.querySelectorAll('.mantine-Notifications-notification, .mantine-Notification-root'),
        );
        return toasts.every((el) => {
          const op = parseFloat(window.getComputedStyle(el).opacity || '1');
          return op >= 0.99 || op === 0;
        });
      }),
    )
    .toBe(true);
}

export async function setWorkbenchTheme(page: Page, theme: 'light' | 'dark'): Promise<void> {
  const wantDark = theme === 'dark';
  const currentlyDark = await page.evaluate(() => document.documentElement.classList.contains('dark'));
  if (currentlyDark !== wantDark) {
    const toggleBtn = page.getByRole('button', { name: 'Toggle light/dark theme' });
    if (await toggleBtn.isVisible()) {
      await toggleBtn.click();
    } else {
      await page.evaluate((nextTheme) => {
        window.localStorage.setItem('fuse_theme', nextTheme);
        document.documentElement.classList.toggle('dark', nextTheme === 'dark');
        document.documentElement.classList.toggle('light', nextTheme === 'light');
      }, theme);
    }
    await expect
      .poll(() => page.evaluate(() => document.documentElement.classList.contains('dark')))
      .toBe(wantDark);
  }
  await waitForFiniteAnimations(page);
}

export async function assertWcag22AA(page: Page, stageLabel: string): Promise<void> {
  await waitForFiniteAnimations(page);
  await page.evaluate(() => {
    document.querySelectorAll('style[data-axe-freeze]').forEach((el) => el.remove());
    const style = document.createElement('style');
    style.setAttribute('data-axe-freeze', '');
    style.textContent =
      '.mantine-Notifications-notification, .mantine-Notification-root { transition: none !important; }';
    document.head.appendChild(style);
  });
  try {
    await waitForFiniteAnimations(page);
    // Enforce full WCAG 2.0 / 2.1 / 2.2 Level A & AA rules INCLUDING `color-contrast`.
    // Only third-party sandboxed `slt.js` `<iframe sandbox="allow-scripts">` (audited separately for CSP/nonce) is excluded.
    const results = await new AxeBuilder({ page })
      .withTags(WCAG_22_AA_TAGS)
      .exclude('iframe')
      .analyze();
    expect(results.violations, `WCAG 2.2 AA violations on ${stageLabel}`).toEqual([]);
  } finally {
    await page
      .evaluate(() => {
        document.querySelectorAll('style[data-axe-freeze]').forEach((el) => el.remove());
      })
      .catch(() => undefined);
  }
}

export async function assertWcag22AALightAndDark(page: Page, stageLabel: string): Promise<void> {
  await setWorkbenchTheme(page, 'light');
  await assertWcag22AA(page, `${stageLabel} (Light theme)`);
  await setWorkbenchTheme(page, 'dark');
  await assertWcag22AA(page, `${stageLabel} (Dark theme)`);
  await setWorkbenchTheme(page, 'light');
}

export async function loadSplinkPreset(page: Page, presetId: string): Promise<void> {
  const { backendUrl, backendToken, entryUrl } = resolveBackendConnection();
  await page.goto(entryUrl);
  await expect(page.getByText('Workspaces & Projects')).toBeVisible({ timeout: 20_000 });

  await page.getByTestId('open-preset-modal-btn').click();
  await expect(page.getByText('Try a Bundled Splink 5 Dataset Preset')).toBeVisible();

  const loadBtn = page.getByTestId(`load-preset-${presetId}-btn`);
  await expect(loadBtn).toBeVisible();
  const presetResPromise = page.waitForResponse(
    (r) =>
      r.url().includes(`/api/v1/projects/datasets/${presetId}/load`) &&
      r.request().method() === 'POST',
  );
  await loadBtn.click();
  const presetHttpRes = await presetResPromise;
  expect([200, 201]).toContain(presetHttpRes.status());
  const presetBody = (await presetHttpRes.json()) as { profile_job_ids?: string[] };

  await expect(page.getByText('Data Ingestion & Normalization')).toBeVisible({ timeout: 25_000 });
  await expect(page.locator('header').getByText(presetId)).toBeVisible();

  // Wait for preset background profile jobs to reach terminal status so mid-test SSE events never race UI edits.
  const profileJobIds = Array.isArray(presetBody.profile_job_ids) ? presetBody.profile_job_ids : [];
  const authHeaders = { Authorization: `Bearer ${backendToken}` };
  for (const jobId of profileJobIds) {
    await expect
      .poll(
        async () => {
          const jobRes = await page.request.get(
            `${backendUrl}/api/v1/jobs/${encodeURIComponent(jobId)}`,
            { headers: authHeaders },
          );
          if (!jobRes.ok()) return 'pending';
          const jobBody = (await jobRes.json()) as { status?: string };
          return jobBody.status ?? 'pending';
        },
        { timeout: 30_000 },
      )
      .toMatch(/^(done|completed|failed|cancelled)$/);
  }
}
