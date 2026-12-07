import http from 'node:http';
import type net from 'node:net';
import { assertWcag22AA, expect, resolveBackendConnection, setWorkbenchTheme, test } from './helpers';

interface TauriEventBridgeWindow extends Window {
  isTauri?: boolean;
  __fuseTauriInvoke?: (cmd: string, args: Record<string, unknown>) => Promise<{ __ipcOk: boolean; data?: unknown; error?: string }>;
  __fuseEmitTauriEvent?: (eventName: string, payload: unknown) => number;
  __fuseSltPostedMessages?: Array<Record<string, unknown>>;
  __TAURI_INTERNALS__?: {
    invoke: (cmd: string, args?: Record<string, unknown>) => Promise<unknown>;
    transformCallback: (callback?: (payload: unknown) => void, once?: boolean) => number;
    unregisterCallback: (id: number) => void;
    convertFileSrc: (filePath: string) => string;
  };
  __TAURI_EVENT_PLUGIN_INTERNALS__?: {
    unregisterListener: (event: string, eventId: number) => void;
  };
}

interface ControllableProxy {
  readonly port: number;
  pushSseEvent: (eventName: string, payload: Record<string, unknown>) => void;
  setActiveJobsOverride: (jobs: Array<Record<string, unknown>> | null) => void;
  getCancelledJobIds: () => string[];
  close: () => Promise<void>;
}

async function startControllableBackendProxy(
  targetPort: number,
  targetToken: string,
): Promise<ControllableProxy> {
  const sockets = new Set<net.Socket>();
  const sseClients = new Set<http.ServerResponse>();
  let activeJobsOverride: Array<Record<string, unknown>> | null = null;
  const cancelledIds: string[] = [];

  const server = http.createServer((req, res) => {
    const reqUrl = req.url ?? '/';
    const cors: http.OutgoingHttpHeaders = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, PUT, DELETE, OPTIONS',
      'Access-Control-Allow-Headers': 'Authorization, Content-Type, Cache-Control, Accept, Last-Event-ID',
    };
    if (req.method === 'OPTIONS') {
      res.writeHead(204, cors);
      res.end();
      return;
    }

    if (req.method === 'GET' && reqUrl.startsWith('/api/v1/jobs/events')) {
      const sseUpstream = http.request(
        {
          hostname: '127.0.0.1',
          port: targetPort,
          method: 'GET',
          path: reqUrl,
          headers: {
            ...req.headers,
            host: `127.0.0.1:${targetPort}`,
            authorization: req.headers.authorization ?? `Bearer ${targetToken}`,
          },
        },
        (upRes) => {
          res.writeHead(upRes.statusCode ?? 200, {
            ...cors,
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache',
            Connection: 'keep-alive',
          });
          sseClients.add(res);
          upRes.on('data', (chunk: Buffer) => {
            if (!res.writableEnded) res.write(chunk);
          });
          upRes.on('end', () => {
            sseClients.delete(res);
            if (!res.writableEnded) res.end();
          });
        },
      );
      sseUpstream.on('error', () => {
        sseClients.delete(res);
        if (!res.headersSent) res.writeHead(502, cors);
        if (!res.writableEnded) res.end();
      });
      req.on('close', () => {
        sseClients.delete(res);
        sseUpstream.destroy();
      });
      sseUpstream.end();
      return;
    }

    if (activeJobsOverride !== null && req.method === 'GET' && /^\/api\/v1\/jobs(?:\?|$)/.test(reqUrl)) {
      res.writeHead(200, { ...cors, 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ items: activeJobsOverride, total: activeJobsOverride.length }));
      return;
    }

    const cancelMatch = /^\/api\/v1\/jobs\/([^/]+)\/cancel(?:\?|$)/.exec(reqUrl);
    if (activeJobsOverride !== null && req.method === 'POST' && cancelMatch?.[1]) {
      const id = decodeURIComponent(cancelMatch[1]);
      cancelledIds.push(id);
      activeJobsOverride = activeJobsOverride.map((j) =>
        j['id'] === id ? { ...j, status: 'cancelled' } : j,
      );
      res.writeHead(200, { ...cors, 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'cancelled', job_id: id }));
      return;
    }

    const forwardHeaders: http.OutgoingHttpHeaders = {
      ...req.headers,
      host: `127.0.0.1:${targetPort}`,
      authorization: req.headers.authorization ?? `Bearer ${targetToken}`,
    };
    const upstream = http.request(
      {
        hostname: '127.0.0.1',
        port: targetPort,
        method: req.method ?? 'GET',
        path: reqUrl,
        headers: forwardHeaders,
      },
      (upRes) => {
        res.writeHead(upRes.statusCode ?? 502, {
          ...upRes.headers,
          'access-control-allow-origin': '*',
        });
        upRes.pipe(res);
      },
    );
    upstream.on('error', () => {
      if (!res.headersSent) res.writeHead(502, cors);
      res.end();
    });
    req.pipe(upstream);
  });

  server.on('connection', (sock) => {
    sockets.add(sock);
    sock.on('close', () => sockets.delete(sock));
  });

  const port = await new Promise<number>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (addr && typeof addr === 'object') resolve(addr.port);
      else reject(new Error('Failed to bind controllable proxy'));
    });
  });

  return {
    port,
    pushSseEvent: (eventName, payload) => {
      const chunk = `event: ${eventName}\ndata: ${JSON.stringify(payload)}\n\n`;
      for (const client of sseClients) {
        if (!client.writableEnded) client.write(chunk);
      }
    },
    setActiveJobsOverride: (jobs) => {
      activeJobsOverride = jobs;
    },
    getCancelledJobIds: () => [...cancelledIds],
    close: async () => {
      for (const client of sseClients) {
        client.end();
      }
      sseClients.clear();
      for (const s of sockets) s.destroy();
      sockets.clear();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

test.describe('v0.6 UX Polish, Watchdog Recovery, Low-Memory Charts & Theme Sync', () => {
  test('IntroDialog 1-click fake_1000 launch and AboutModal GPL/SBOM/upgrade guide pass WCAG 2.2 AA', async ({
    page,
  }) => {
    const { entryUrl } = resolveBackendConnection();

    // Clear intro flag so first-launch tour opens automatically
    await page.addInitScript(() => {
      if (window === window.top) {
        window.localStorage.removeItem('fuse_intro_completed');
      }
    });

    await page.goto(entryUrl);
    await expect(page.getByText('Screen 1 of 4 · First-Launch Tour')).toBeVisible({ timeout: 20_000 });
    await expect(page.getByText('Find and link matching records right on your computer')).toBeVisible();

    for (let i = 0; i < 3; i += 1) {
      await page.getByRole('button', { name: 'Next' }).click();
    }
    await expect(page.getByText('Screen 4 of 4 · First-Launch Tour')).toBeVisible();
    const trySampleBtn = page.getByTestId('intro-try-sample-btn');
    await expect(trySampleBtn).toBeVisible();
    await assertWcag22AA(page, 'IntroDialog Screen 4 with Try Sample Project');

    const presetRespWait = page.waitForResponse(
      (r) => r.url().includes('/api/v1/projects/datasets/fake_1000/load') && r.request().method() === 'POST',
    );
    await trySampleBtn.click();
    const presetRes = await presetRespWait;
    expect([200, 201]).toContain(presetRes.status());

    await expect(page.getByText('Data Ingestion & Normalization')).toBeVisible({ timeout: 25_000 });
    await expect(page.locator('header').getByText('fake_1000')).toBeVisible();

    // Verify AboutModal legal, SBOM & offline portable upgrade guide
    await page.getByRole('button', { name: 'About FUSE' }).click();
    await expect(page.getByTestId('about-version-pill')).toBeVisible();
    await page.getByRole('tab', { name: 'Runtime & licenses' }).click();
    await expect(page.getByTestId('about-sbom-notices')).toContainText('sbom.cdx.json');
    await expect(page.getByTestId('about-sbom-notices')).toContainText('THIRD_PARTY_NOTICES.txt');
    await expect(page.getByTestId('about-portable-upgrade')).toContainText('portable.flag');
    await expect(page.getByTestId('about-portable-upgrade')).toContainText('SHA-256');
    await assertWcag22AA(page, 'AboutModal Runtime & licenses tab');
    await page.getByRole('button', { name: 'Close', exact: true }).click();
  });

  test('engine-watchdog-tripped recovery, CloseRequested active-job cancel/drain, and JobDrawer Cancel All / Clear Failed', async ({
    page,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    const livePort = Number(new URL(backendUrl).port);
    const proxy = await startControllableBackendProxy(livePort, backendToken);

    const ipcCalls: Array<{ cmd: string; args: Record<string, unknown> }> = [];
    let restartCount = 0;

    try {
      await page.exposeFunction(
        '__fuseTauriInvoke',
        (cmd: string, args: Record<string, unknown>) => {
          ipcCalls.push({ cmd, args });
          if (cmd === 'get_engine_endpoint') {
            return {
              __ipcOk: true,
              data: {
                port: proxy.port,
                token: backendToken,
                pid: 41001,
                base_url: `http://127.0.0.1:${proxy.port}/api/v1`,
                version: '0.5.0',
              },
            };
          }
          if (cmd === 'restart_engine') {
            restartCount += 1;
            return {
              __ipcOk: true,
              data: {
                port: proxy.port,
                token: backendToken,
                pid: 41001 + restartCount,
                base_url: `http://127.0.0.1:${proxy.port}/api/v1`,
                version: '0.5.0',
              },
            };
          }
          if (cmd === 'plugin:event|listen') {
            return { __ipcOk: true, data: Number(args['handler'] ?? 1) };
          }
          return { __ipcOk: true, data: null };
        },
      );

      await page.addInitScript(() => {
        if (window !== window.top) return;
        const win = window as unknown as TauriEventBridgeWindow;
        win.isTauri = true;
        let nextCbId = 1;
        const callbacks = new Map<number, (payload: unknown) => void>();
        const eventHandlers = new Map<string, Set<number>>();

        win.__fuseEmitTauriEvent = (eventName: string, payload: unknown): number => {
          const ids = eventHandlers.get(eventName);
          if (!ids) return 0;
          let count = 0;
          for (const id of ids) {
            const cb = callbacks.get(id);
            if (cb) {
              cb({ event: eventName, id, payload });
              count += 1;
            }
          }
          return count;
        };

        win.__TAURI_INTERNALS__ = {
          invoke: async (cmd: string, args: Record<string, unknown> = {}): Promise<unknown> => {
            if (cmd === 'plugin:event|listen') {
              const rawEv = args['event'];
              const ev = typeof rawEv === 'string' ? rawEv : '';
              const handler = Number(args['handler'] ?? 0);
              if (ev && handler) {
                const set = eventHandlers.get(ev) ?? new Set<number>();
                set.add(handler);
                eventHandlers.set(ev, set);
              }
            }
            const res = await win.__fuseTauriInvoke?.(cmd, args);
            if (!res?.__ipcOk) throw new Error(res?.error ?? 'IPC error');
            return res.data;
          },
          transformCallback: (cb?: (payload: unknown) => void): number => {
            const id = nextCbId++;
            if (cb) callbacks.set(id, cb);
            return id;
          },
          unregisterCallback: (id: number): void => {
            callbacks.delete(id);
          },
          convertFileSrc: (p: string): string => p,
        };
        win.__TAURI_EVENT_PLUGIN_INTERNALS__ = {
          unregisterListener: (ev: string, id: number): void => {
            eventHandlers.get(ev)?.delete(id);
          },
        };
      });

      await page.goto('/');
      await expect(page.getByText('Workspaces & Projects')).toBeVisible({ timeout: 20_000 });

      // 1. Trigger `engine-watchdog-tripped` Tauri event -> verify recovery banner + Retry Connection
      const delivered = await page.evaluate(() =>
        (window as unknown as TauriEventBridgeWindow).__fuseEmitTauriEvent?.('engine-watchdog-tripped', 5) ?? 0,
      );
      expect(delivered).toBeGreaterThanOrEqual(1);
      await expect(page.getByRole('heading', { name: 'Engine Connection Error' })).toBeVisible({ timeout: 10_000 });
      await expect(page.getByText(/stopped responding after 5 restart attempts/i)).toBeVisible();
      await assertWcag22AA(page, 'Watchdog tripped recovery screen');

      await page.getByRole('button', { name: 'Retry Connection' }).click();
      await expect(page.getByRole('heading', { name: 'Engine Connection Error' })).toBeHidden({ timeout: 15_000 });
      await expect(page.getByText('Workspaces & Projects')).toBeVisible();

      // 2. Seed active + failed + cancelled jobs in JobDrawer & verify Cancel All, Clear Failed, and CloseRequested drain
      proxy.setActiveJobsOverride([
        { id: 'job_act_1', kind: 'predict', status: 'running', progress: 0.4, created_at: '2026-12-01T00:00:00Z' },
        { id: 'job_act_2', kind: 'cluster', status: 'queued', progress: 0.0, created_at: '2026-12-01T00:01:00Z' },
        { id: 'job_fail_1', kind: 'train', status: 'failed', progress: 0.2, error: 'Simulated OOM', created_at: '2026-12-01T00:02:00Z' },
        { id: 'job_done_1', kind: 'profile', status: 'completed', progress: 1.0, created_at: '2026-12-01T00:03:00Z' },
      ]);
      proxy.pushSseEvent('engine.resync', {});

      await page.getByTestId('job-bar-drawer-toggle').click();
      const drawer = page.getByRole('region', { name: 'Background Tasks Drawer' });
      await expect(drawer).toBeVisible();
      await expect(drawer.getByText('2 active')).toBeVisible({ timeout: 10_000 });

      // Simulate CloseRequested active-job check against proxy -> active jobs detected before cancel
      const preCloseJobsRes = await page.request.get(`http://127.0.0.1:${proxy.port}/api/v1/jobs`, {
        headers: { Authorization: `Bearer ${backendToken}` },
      });
      const preCloseJson = (await preCloseJobsRes.json()) as { items: Array<{ id: string; status: string }> };
      expect(preCloseJson.items.filter((j) => j.status === 'running' || j.status === 'queued')).toHaveLength(2);

      // Click Cancel All -> cancels both active jobs & drains backend active queue to 0
      await drawer.getByRole('button', { name: 'Cancel all active jobs' }).click();
      await expect.poll(() => proxy.getCancelledJobIds().sort(), { timeout: 10_000 }).toEqual([
        'job_act_1',
        'job_act_2',
      ]);

      const postCancelJobsRes = await page.request.get(`http://127.0.0.1:${proxy.port}/api/v1/jobs`, {
        headers: { Authorization: `Bearer ${backendToken}` },
      });
      const postCancelJson = (await postCancelJobsRes.json()) as { items: Array<{ id: string; status: string }> };
      expect(postCancelJson.items.filter((j) => j.status === 'running' || j.status === 'queued')).toHaveLength(0);

      // Push cancelled status events + click Clear Failed -> failed & cancelled removed, completed preserved
      proxy.pushSseEvent('job.cancelled', { job_id: 'job_act_1', kind: 'predict' });
      proxy.pushSseEvent('job.cancelled', { job_id: 'job_act_2', kind: 'cluster' });
      await expect(drawer.getByRole('button', { name: 'Clear failed and cancelled jobs' })).toBeEnabled();
      await drawer.getByRole('button', { name: 'Clear failed and cancelled jobs' }).click();
      await expect(drawer.getByText('Simulated OOM')).toHaveCount(0);
      await expect(drawer.getByText('Profiling')).toBeVisible();
    } finally {
      proxy.setActiveJobsOverride(null);
      await proxy.close();
    }
  });

  test('VegaChart low-memory mode pause & Render anyway override + dark/light theme sync across Vega charts and SltIframeBridge', async ({
    page,
  }) => {
    const { backendUrl, backendToken } = resolveBackendConnection();
    const livePort = Number(new URL(backendUrl).port);
    const proxy = await startControllableBackendProxy(livePort, backendToken);
    const proxyEntryUrl = `/?engine_url=${encodeURIComponent(`http://127.0.0.1:${proxy.port}`)}&token=${encodeURIComponent(backendToken)}`;

    try {
      // Intercept postMessage calls made to any sandboxed review iframe to verify FUSE.set_theme sync
      await page.addInitScript(() => {
        if (window !== window.top) return;
        const win = window as unknown as TauriEventBridgeWindow;
        win.__fuseSltPostedMessages = [];
        const origDesc = Object.getOwnPropertyDescriptor(HTMLIFrameElement.prototype, 'contentWindow');
        const origGet = origDesc
          ? (Reflect.get(origDesc, 'get') as ((this: HTMLIFrameElement) => Window | null) | undefined)
          : undefined;
        if (!origGet) return;
        Object.defineProperty(HTMLIFrameElement.prototype, 'contentWindow', {
          configurable: true,
          get(this: HTMLIFrameElement) {
            const cw = origGet.call(this);
            if (!cw) return cw;
            return new Proxy(cw, {
              get(target, prop, receiver) {
                if (prop === 'postMessage') {
                  return (message: unknown, targetOrigin?: string): void => {
                    if (message && typeof message === 'object') {
                      win.__fuseSltPostedMessages?.push(message as Record<string, unknown>);
                    }
                    target.postMessage(message, targetOrigin ?? '*');
                  };
                }
                const val: unknown = Reflect.get(target, prop, receiver);
                return typeof val === 'function' ? (val as (...a: unknown[]) => unknown).bind(target) : val;
              },
            });
          },
        });
      });

      await page.goto(proxyEntryUrl);
      await expect(page.getByText('Workspaces & Projects')).toBeVisible({ timeout: 20_000 });

      // Load fake_1000, train & predict so both Vega charts and SltIframeBridge review ticket are live
      await page.getByTestId('open-preset-modal-btn').click();
      const loadWait = page.waitForResponse(
        (r) => r.url().includes('/api/v1/projects/datasets/fake_1000/load') && r.request().method() === 'POST',
      );
      await page.getByTestId('load-preset-fake_1000-btn').click();
      expect([200, 201]).toContain((await loadWait).status());
      await expect(page.getByText('Data Ingestion & Normalization')).toBeVisible({ timeout: 25_000 });

      // 1. Trigger governor.low_memory via SSE -> verify VegaChart pauses on Profile Completeness chart & Render chart anyway overrides
      await page.getByRole('tab', { name: /Profile/i }).click();
      await expect(page.getByText('Column Quality Profile')).toBeVisible({ timeout: 15_000 });
      await page.getByRole('button', { name: 'Show Completeness Chart' }).click();
      await expect(page.locator('svg.marks').first()).toBeVisible({ timeout: 20_000 });

      proxy.pushSseEvent('governor.low_memory', { reason: 'RAM threshold exceeded' });
      const pauseHeading = page.getByText('Chart rendering paused (low memory)').first();
      await expect(pauseHeading).toBeVisible({ timeout: 10_000 });
      await assertWcag22AA(page, 'VegaChart low-memory pause state');

      await page.getByRole('button', { name: 'Render chart anyway' }).first().click();
      await expect(page.locator('svg.marks').first()).toBeVisible({ timeout: 15_000 });

      // Dismiss low-memory alert via JobDrawer so subsequent charts render normally
      await page.getByTestId('job-bar-drawer-toggle').click();
      const dismissBtn = page.getByRole('button', { name: 'Dismiss low host memory alert' });
      if (await dismissBtn.isVisible()) await dismissBtn.click();
      await page.getByRole('button', { name: 'Close background tasks drawer' }).click();

      // 2. Toggle dark/light theme and verify Vega chart SVG text/label theme updates cleanly
      await setWorkbenchTheme(page, 'dark');
      await expect(page.locator('svg.marks').first()).toBeVisible({ timeout: 15_000 });
      const darkLabelFill = await page.locator('svg.marks').first().evaluate((svg) => {
        const textEl = svg.querySelector('.role-axis-label text, text');
        return textEl?.getAttribute('fill') ?? '';
      });
      await setWorkbenchTheme(page, 'light');
      await expect(page.locator('svg.marks').first()).toBeVisible({ timeout: 15_000 });
      const lightLabelFill = await page.locator('svg.marks').first().evaluate((svg) => {
        const textEl = svg.querySelector('.role-axis-label text, text');
        return textEl?.getAttribute('fill') ?? '';
      });
      expect(darkLabelFill.length).toBeGreaterThan(0);
      expect(lightLabelFill.length).toBeGreaterThan(0);
      expect(darkLabelFill).not.toBe(lightLabelFill);

      // 3. Train & Predict -> open Review stage with real SltIframeBridge -> toggle dark/light theme & verify FUSE.set_theme postMessages
      await page.getByTestId('stage-nav-matching').click();
      await page.getByRole('tab', { name: /^Training$/i }).click();
      await page.getByTestId('start-training-btn').click();
      await expect(page.getByText(/Model trained\.|EM parameter training complete\./i).first()).toBeVisible({
        timeout: 45_000,
      });

      await page.getByRole('tab', { name: /Predict & Cluster/i }).click();
      await page.getByTestId('run-predict-btn').click();
      await expect(
        page.getByText(/Pairwise scoring and clustering complete\.|Candidate pairs scored\./i).first(),
      ).toBeVisible({ timeout: 45_000 });

      await page.getByTestId('stage-nav-review').click();
      await expect(page.getByText('Clerical Review Queue')).toBeVisible({ timeout: 15_000 });
      await page.getByTestId('start-review-round-btn').click();
      const iframe = page.locator('iframe[title="Splink Review Framing"]');
      await expect(iframe).toBeVisible({ timeout: 25_000 });

      await expect
        .poll(
          () =>
            page.evaluate(() => {
              const msgs = (window as unknown as TauriEventBridgeWindow).__fuseSltPostedMessages ?? [];
              return msgs.some((m) => m['type'] === 'FUSE.set_theme' && m['theme'] === 'light');
            }),
          { timeout: 15_000 },
        )
        .toBe(true);

      await setWorkbenchTheme(page, 'dark');
      await expect
        .poll(
          () =>
            page.evaluate(() => {
              const msgs = (window as unknown as TauriEventBridgeWindow).__fuseSltPostedMessages ?? [];
              return msgs.some(
                (m) => m['type'] === 'FUSE.set_theme' && m['theme'] === 'dark' && typeof m['nonce'] === 'string',
              );
            }),
          { timeout: 10_000 },
        )
        .toBe(true);

      await setWorkbenchTheme(page, 'light');
      await expect
        .poll(
          () =>
            page.evaluate(() => {
              const msgs = (window as unknown as TauriEventBridgeWindow).__fuseSltPostedMessages ?? [];
              const themeMsgs = msgs.filter((m) => m['type'] === 'FUSE.set_theme');
              return themeMsgs.at(-1)?.['theme'] ?? null;
            }),
          { timeout: 10_000 },
        )
        .toBe('light');
    } finally {
      await proxy.close();
    }
  });
});
