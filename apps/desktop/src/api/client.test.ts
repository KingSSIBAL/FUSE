import React from 'react';
import { describe, it, expect, vi, afterEach } from 'vitest';
import { waitFor, renderHook, act } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import fc from 'fast-check';
import { server } from '@/test/setup';
import {
  buildHealthResponse,
  buildJobResponse,
  buildModelVersionSummary,
  buildPagedJobsResponse,
  buildPagedModelsResponse,
  buildProjectConfig,
  buildTableSchemaResponse,
  buildTableSummary,
  getGetJobApiV1JobsJobIdGetMockHandler,
  getGetProjectConfigApiV1ProjectsConfigGetMockHandler,
  getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler,
  getHealthCheckApiV1HealthGetMockHandler,
  getListJobsApiV1JobsGetMockHandler,
  getListModelsApiV1TrainingModelsGetMockHandler,
  getListTablesApiV1TablesGetMockHandler,
  typedProblemResponse,
} from '@/test/mswTyped';
import {
  ApiClient,
  ApiError,
  isApiError,
  waitForJob,
  registerJobWatcher,
  setActiveApiClient,
  orvalFetch,
  createApiClient,
  withQueryKey,
} from './client';
import { queryKeys } from './queryKeys';
import { connectSSE, parseSSEMessage, type SSEConnectionStatus } from './sse';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import {
  getProjectColumnsQueryKey,
  registerProjectIdGetter,
  getRegisteredProjectId,
  useProjectColumns,
  isGroundTruthOrInternalColumn,
} from '@/lib/columnUtils';
import { handleGridCopy, sanitizeClipboardSelection } from '@/lib/clipboard';
import { scrubDiagnosticText } from '@/lib/diagnosticsBundle';

const ENDPOINT = {
  port: 8001,
  token: 'secret-bearer-123',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
};

function restoreDefaultJobWatcher(): void {
  registerJobWatcher((jobId, onUpdate) => {
    const snap = (): void => {
      const j = useJobStore.getState().jobs[jobId];
      if (j) onUpdate({ status: j.status, error: j.error ?? j.message, data: j.data });
    };
    snap();
    return useJobStore.subscribe(snap);
  });
}

function cleanupClientTest(): void {
  vi.useRealTimers();
  vi.restoreAllMocks();
  useJobProgressStore.getState().resetProgress();
  restoreDefaultJobWatcher();
}

describe('ApiClient HTTP verbs, URL building, RFC 9457 ApiError & query helpers', () => {
  afterEach(cleanupClientTest);

  it('injects Bearer token by default, honors skipAuth/x-fuse-skip-auth, builds URLs cleanly, and handles 204', async () => {
    const seenAuth: Array<string | null> = [];
    const seenMethods: string[] = [];

    server.use(
      http.all('http://127.0.0.1:8001/api/v1/test-item', async ({ request }) => {
        seenAuth.push(request.headers.get('authorization'));
        seenMethods.push(request.method);
        if (request.method === 'DELETE') return new HttpResponse(null, { status: 204 });
        const body = request.method === 'GET' ? null : ((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ method: request.method, query: new URL(request.url).searchParams.get('q'), body });
      }),
    );

    const client = createApiClient(ENDPOINT);
    expect(client.buildUrl('test-item', { q: 'a', skip: null, undef: undefined })).toBe(
      'http://127.0.0.1:8001/api/v1/test-item?q=a',
    );
    expect(client.buildUrl('/api/v1')).toBe('http://127.0.0.1:8001/api/v1/');

    const g = await client.get<{ method: string; query: string }>('/api/v1/test-item', { q: 'alpha' });
    expect(g).toEqual({ method: 'GET', query: 'alpha', body: null });

    await client.get('/api/v1/test-item', undefined, { skipAuth: true });
    const p = await client.post<{ body: { x: number } }>('/api/v1/test-item', { x: 1 });
    expect(p.body).toEqual({ x: 1 });

    const u = await client.put<{ body: { x: number } }>('/api/v1/test-item', { x: 2 });
    expect(u.body).toEqual({ x: 2 });

    const d = await client.del('/api/v1/test-item');
    expect(d).toBeUndefined();

    const qOpts = client.query.queryOptions('get', '/api/v1/test-item', {
      headers: { 'x-fuse-skip-auth': '1' },
      params: { query: { q: 'opt' } },
    });
    const optRes = await qOpts.queryFn({ signal: new AbortController().signal });
    expect(optRes).toEqual({ method: 'GET', query: 'opt', body: null });

    const wrapped = withQueryKey(['custom', 1] as const, { queryFn: () => 'ok' });
    expect(wrapped.queryKey).toEqual(['custom', 1]);
    expect(wrapped.queryFn({ signal: new AbortController().signal })).toBe('ok');

    expect(seenAuth).toEqual([
      'Bearer secret-bearer-123',
      null,
      'Bearer secret-bearer-123',
      'Bearer secret-bearer-123',
      'Bearer secret-bearer-123',
      null,
    ]);
    expect(seenMethods).toEqual(['GET', 'GET', 'POST', 'PUT', 'DELETE', 'GET']);
  });

  it('parses RFC 9457 application/problem+json into ApiError with remediation and handles plain-text errors', async () => {
    server.use(
      http.post('http://127.0.0.1:8001/api/v1/queries/execute', () =>
        typedProblemResponse({
          type: 'https://fuse.local/problems/sql-safety',
          title: 'Write queries are forbidden',
          status: 403,
          detail: 'DROP statements are blocked',
          remediation: 'Use a read-only SELECT query.',
          request_id: 'req_42',
          job_id: 'job_99',
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/plain-502', () =>
        new HttpResponse('Bad Gateway', { status: 502, statusText: 'Bad Gateway', headers: { 'Content-Type': 'text/plain' } }),
      ),
    );

    const client = new ApiClient(ENDPOINT);
    let caught: unknown;
    try {
      await client.post('/api/v1/queries/execute', { sql: 'DROP VIEW v' });
    } catch (err) {
      caught = err;
    }

    expect(isApiError(caught)).toBe(true);
    expect(caught).toBeInstanceOf(ApiError);
    const apiErr = caught as ApiError;
    expect(apiErr.status).toBe(403);
    expect(apiErr.remediation).toBe('Use a read-only SELECT query.');
    expect(apiErr.requestId).toBe('req_42');
    expect(apiErr.jobId).toBe('job_99');
    expect(apiErr.message).toContain('Write queries are forbidden');
    expect(apiErr.message).toContain('Remediation: Use a read-only SELECT query.');

    await expect(client.get('/api/v1/plain-502')).rejects.toThrow('Bad Gateway');
  });

  it('forwards body/data in ApiClient.query.useMutation and guards orvalFetch when activeClient is null', async () => {
    let capturedBody: unknown = null;
    server.use(
      http.post('http://127.0.0.1:8001/api/v1/test-mutation', async ({ request }) => {
        capturedBody = await request.json();
        return HttpResponse.json({ success: true, received: capturedBody });
      }),
      http.get('http://127.0.0.1:8001/api/v1/ping', () => HttpResponse.json({ ok: true })),
    );

    const client = new ApiClient(ENDPOINT);
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, children);
    const { result } = renderHook(() => client.query.useMutation('POST', '/api/v1/test-mutation'), { wrapper });

    await result.current.mutateAsync({ body: { key: 'value_body' } });
    expect(capturedBody).toEqual({ key: 'value_body' });
    await result.current.mutateAsync({ data: { key: 'value_data' } });
    expect(capturedBody).toEqual({ key: 'value_data' });

    setActiveApiClient(client);
    const res = await orvalFetch<{ data: { ok: boolean } }>('/api/v1/ping');
    expect(res.data).toEqual({ ok: true });
    setActiveApiClient(null);
    await expect(orvalFetch('/api/v1/ping')).rejects.toThrow('Engine client not initialized');
  });
});

describe('waitForJob polling, cancellation & listener cleanup', () => {
  afterEach(cleanupClientTest);

  it('unsubscribes on synchronous/async completion or failure without leaking in-flight polls', async () => {
    const client = new ApiClient(ENDPOINT);
    const unsubDone = vi.fn();
    registerJobWatcher((_jobId, onUpdate) => {
      onUpdate({ status: 'completed', data: { result: 'ok' } });
      return unsubDone;
    });
    expect(await waitForJob(client, 'job_completed')).toEqual({ result: 'ok' });
    expect(unsubDone).toHaveBeenCalledTimes(1);

    const unsubFail = vi.fn();
    registerJobWatcher((_jobId, onUpdate) => {
      onUpdate({ status: 'failed', error: 'boom' });
      return unsubFail;
    });
    await expect(waitForJob(client, 'job_failed')).rejects.toThrow('boom');
    expect(unsubFail).toHaveBeenCalledTimes(1);

    const unsubAsync = vi.fn();
    let triggerUpdate: ((s: { status: string; data?: Record<string, unknown> }) => void) | undefined;
    let pollSeen!: () => void;
    const pollGate = new Promise<void>((r) => {
      pollSeen = r;
    });
    registerJobWatcher((_jobId, onUpdate) => {
      triggerUpdate = onUpdate;
      return unsubAsync;
    });
    server.use(
      getGetJobApiV1JobsJobIdGetMockHandler(() => {
        pollSeen();
        return buildJobResponse({ id: 'job_async', status: 'running' });
      }),
    );

    const waitPromise = waitForJob(client, 'job_async');
    await pollGate;
    expect(unsubAsync).not.toHaveBeenCalled();
    triggerUpdate?.({ status: 'completed', data: { asyncResult: true } });
    expect(await waitPromise).toEqual({ asyncResult: true });
    expect(unsubAsync).toHaveBeenCalledTimes(1);
  });

  it('handles cancellation, transient 404 retry, 4xx rejection, 10-error threshold, and overlapping poll guard', async () => {
    let cancelled = false;
    let attempts404 = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs/job_cancelled_err', () => {
        cancelled = true;
        return typedProblemResponse({ status: 404, title: 'Not Found', detail: 'Job aborted upon cancellation' });
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/job_race_404', () => {
        attempts404 += 1;
        return attempts404 === 1
          ? typedProblemResponse({ status: 404, title: 'Not Found', detail: 'Job not yet dispatched' })
          : HttpResponse.json({ status: 'completed', data: { resolvedAfter404: true } });
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/job_bad_400', () =>
        typedProblemResponse({ status: 400, title: 'Bad Job', detail: 'Invalid job ID' }),
      ),
    );

    const client = new ApiClient(ENDPOINT);
    expect(await waitForJob(client, 'job_cancelled_err', () => cancelled, 50)).toBeUndefined();
    expect(await waitForJob(client, 'job_race_404', () => false, 20)).toEqual({
      status: 'completed',
      data: { resolvedAfter404: true },
    });
    expect(attempts404).toBeGreaterThanOrEqual(2);
    await expect(waitForJob(client, 'job_bad_400', () => false, 20)).rejects.toThrow('Invalid job ID');

    vi.useFakeTimers();
    registerJobWatcher(null);
    let releaseSlow!: () => void;
    let slowCalls = 0;
    vi.spyOn(client, 'get').mockImplementation(() => {
      slowCalls += 1;
      if (slowCalls === 1) {
        return new Promise((res) => {
          releaseSlow = () => res({ status: 'running' } as never);
        });
      }
      return Promise.resolve({ status: 'done', ok: true } as never);
    });
    const slowWait = waitForJob(client, 'job_slow_poll', () => false, 250);
    await vi.advanceTimersByTimeAsync(1500);
    expect(slowCalls).toBe(1);
    releaseSlow();
    await Promise.resolve();
    await vi.advanceTimersByTimeAsync(250);
    await expect(slowWait).resolves.toEqual({ status: 'done', ok: true });
    expect(slowCalls).toBe(2);
  });
});

describe('SSE Last-Event-ID reconnect, queryKeys & columnUtils', () => {
  afterEach(cleanupClientTest);

  it('replays Last-Event-ID on SSE reconnect, reconnects on clean EOF, and fails fast on 401/403', async () => {
    let connectionAttempt = 0;
    const lastEventIds: Array<string | null> = [];
    const receivedEvents: string[] = [];
    const origFetch = globalThis.fetch.bind(globalThis);
    const encoder = new TextEncoder();

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url.includes('/api/v1/jobs/events') && connectionAttempt === 0) {
        connectionAttempt += 1;
        lastEventIds.push(new Headers(init?.headers).get('last-event-id'));
        let sentFirst = false;
        const stream = new ReadableStream<Uint8Array>({
          pull(controller) {
            if (!sentFirst) {
              sentFirst = true;
              controller.enqueue(encoder.encode('id: evt-101\nevent: job.started\ndata: {"job_id":"j1","progress":0.1}\n\n'));
            } else {
              controller.error(new Error('Simulated mid-stream drop'));
            }
          },
        });
        return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
      }
      return origFetch(input, init);
    });
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', ({ request }) => {
        connectionAttempt += 1;
        lastEventIds.push(request.headers.get('last-event-id'));
        return new HttpResponse('id: evt-102\nevent: job.done\ndata: {"job_id":"j1","progress":1}\n\n', {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' },
        });
      }),
    );

    const disconnect = connectSSE({
      baseUrl: ENDPOINT.baseUrl,
      token: ENDPOINT.token,
      onEvent: (ev) => receivedEvents.push(ev.event_type),
      options: { baseDelayMs: 5, maxDelayMs: 10, maxRetries: 2 },
    });
    await waitFor(() => {
      expect(connectionAttempt).toBeGreaterThanOrEqual(2);
      expect(receivedEvents).toContain('job.done');
    });
    disconnect();
    expect(lastEventIds[0]).toBeNull();
    expect(lastEventIds[1]).toBe('evt-101');
    vi.restoreAllMocks();

    for (const status of [401, 403]) {
      let attempts = 0;
      const statuses: SSEConnectionStatus[] = [];
      server.use(
        http.get('http://127.0.0.1:8001/api/v1/jobs/events', () => {
          attempts += 1;
          return new HttpResponse(null, { status });
        }),
      );
      const stop = connectSSE({
        baseUrl: ENDPOINT.baseUrl,
        token: ENDPOINT.token,
        onEvent: () => {},
        options: { baseDelayMs: 5, onStatusChange: (s) => statuses.push(s) },
      });
      await waitFor(() => expect(statuses).toContain('error'));
      stop();
      expect(attempts).toBe(1);
    }
  });

  it('reconnects via onerror backoff when a 200 OK SSE stream closes cleanly (EOF)', async () => {
    let attempts = 0;
    const statuses: SSEConnectionStatus[] = [];
    const receivedEvents: string[] = [];
    const encoder = new TextEncoder();
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () => {
        attempts += 1;
        if (attempts === 1) {
          return new HttpResponse('event: job.started\ndata: {"job_id":"j_eof","progress":0.1}\n\n', {
            status: 200,
            headers: { 'Content-Type': 'text/event-stream' },
          });
        }
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(encoder.encode('event: job.done\ndata: {"job_id":"j_eof","progress":1}\n\n'));
          },
        });
        return new HttpResponse(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
      }),
    );
    const disconnect = connectSSE({
      baseUrl: ENDPOINT.baseUrl,
      token: ENDPOINT.token,
      onEvent: (ev) => receivedEvents.push(ev.event_type),
      options: { baseDelayMs: 5, maxDelayMs: 10, maxRetries: 2, onStatusChange: (s) => statuses.push(s) },
    });
    await waitFor(() => {
      expect(attempts).toBe(2);
      expect(receivedEvents).toEqual(['job.started', 'job.done']);
      expect(statuses).toEqual(['connecting', 'connected', 'reconnecting', 'connected']);
    });
    disconnect();
    expect(statuses[statuses.length - 1]).toBe('disconnected');
  });
});

describe('queryKeys & columnUtils project scoping', () => {
  afterEach(cleanupClientTest);

  it('scopes queryKeys and filters internal columns in useProjectColumns', async () => {
    expect(queryKeys.dashboard.kpis(2)).toEqual(['dashboard', 'kpis', '2']);
    expect(queryKeys.dashboard.kpis(null)).toEqual(['dashboard', 'kpis', 'active']);
    expect(queryKeys.dashboard.kpis(undefined)).toEqual(['dashboard', 'kpis', 'active']);
    expect(queryKeys.outputs.clusters(null, 'p1')).toEqual(['outputs', 'clusters', 'active', 'p1']);
    expect(getProjectColumnsQueryKey('proj_alpha', false)).toEqual(['projects', 'config', 'proj_alpha', 'columns', false]);

    let dynamicId: string | null = null;
    registerProjectIdGetter(() => dynamicId);
    try {
      expect(getRegisteredProjectId()).toBeNull();
      dynamicId = 'proj_custom';
      expect(getRegisteredProjectId()).toBe('proj_custom');
    } finally {
      registerProjectIdGetter(() => useUIStore.getState().selectedProject);
    }

    expect(isGroundTruthOrInternalColumn('__row')).toBe(true);
    const schemaFetched: string[] = [];
    server.use(
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 'customers', columns: ['__row', 'first_name'] }] }),
      ),
      getListTablesApiV1TablesGetMockHandler(() => [
        buildTableSummary({ name: 'src_customers' }),
        buildTableSummary({ name: 'profile_customers' }),
        buildTableSummary({ name: 'clusters_v1' }),
      ]),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(({ params }) => {
        schemaFetched.push(String(params.tableName));
        return buildTableSchemaResponse({
          table_name: String(params.tableName),
          columns: [
            { name: '__row', type: 'BIGINT', nullable: false, primary_key: true },
            { name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false },
            { name: 'email', type: 'VARCHAR', nullable: true, primary_key: false },
          ],
        });
      }),
    );

    const client = new ApiClient(ENDPOINT);
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, children);
    const { result } = renderHook(() => useProjectColumns(client, false, 'proj_filter'), { wrapper });
    await waitFor(() => expect(result.current).toEqual(['email', 'first_name']));
    expect(schemaFetched).toEqual(['src_customers']);

    let firedNull = false;
    server.use(
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() => {
        firedNull = true;
        return buildProjectConfig();
      }),
    );
    const { result: nullRes } = renderHook(() => useProjectColumns(client, false, null), { wrapper });
    expect(nullRes.current).toEqual([]);
    expect(firedNull).toBe(false);
  });
});

describe('Property-based invariants: OWASP formula sanitization & Last-Event-ID SSE ordering', () => {
  afterEach(cleanupClientTest);

  it('property (numRuns: 200): OWASP formula sanitization prefixes every [=+-@\\t\\r] cell and preserves safe cells', () => {
    const formulaTriggerArb = fc.constantFrom('=', '+', '-', '@', '\t', '\r');
    const safeHeadArb = fc.constantFrom('a', 'Z', '0', '9', '_', ' ', '"', '(', '/');
    const bodyTextArb = fc.string({ unit: fc.constantFrom('a', 'b', '1', '(', ')', ',', '_', ' '), maxLength: 12 });
    const cellArb = fc.oneof(
      fc.constant(''),
      fc.tuple(formulaTriggerArb, bodyTextArb).map(([p, s]) => `${p}${s}`),
      fc.tuple(safeHeadArb, bodyTextArb).map(([p, s]) => `${p}${s}`),
    );
    const gridArb = fc.array(fc.array(cellArb, { minLength: 1, maxLength: 5 }), { minLength: 1, maxLength: 5 });

    fc.assert(
      fc.property(gridArb, fc.boolean(), (rows, useCrLf) => {
        const lineSep = useCrLf ? '\r\n' : '\n';
        const raw = rows.map((r) => r.join('\t')).join(lineSep);
        const sanitized = sanitizeClipboardSelection(raw);

        for (const cell of sanitized.split('\n').flatMap((line) => line.split('\t'))) {
          if (cell.length > 0) {
            expect(/^[=+\-@\t\r]/.test(cell)).toBe(false);
          }
        }

        const setData = vi.fn();
        const preventDefault = vi.fn();
        const copied = handleGridCopy({ clipboardData: { setData }, preventDefault }, raw);
        if (raw.length === 0) {
          expect(copied).toBe(false);
          expect(setData).not.toHaveBeenCalled();
        } else {
          expect(copied).toBe(true);
          expect(setData).toHaveBeenCalledWith('text/plain', sanitized);
        }
      }),
      { numRuns: 200 },
    );

    const rawLog =
      'Auth: Bearer eyJhbGciOiJIUzI1NiJ9.sec FUSED_TOKEN=tok_99 user=alice@example.com path=C:\\Users\\Alice Smith\\data.csv ssn=123-45-6789';
    const scrubbed = scrubDiagnosticText(rawLog);
    expect(scrubbed).toContain('Bearer [REDACTED_TOKEN]');
    expect(scrubbed).toContain('FUSED_TOKEN=[REDACTED_TOKEN]');
    expect(scrubbed).toContain('[REDACTED_EMAIL]');
    expect(scrubbed).toContain('C:\\Users\\<REDACTED_USER>\\data.csv');
    expect(scrubbed).toContain('[REDACTED_PII]');
    expect(scrubbed).not.toContain('alice@example.com');
    expect(scrubbed).not.toContain('Alice Smith');
  });

  it('property (numRuns: 200): SSE Last-Event-ID cursor resumes deterministically without duplicate or out-of-order events', () => {
    const sseBatchArb = fc.record({
      events: fc.array(
        fc.record({
          seq: fc.integer({ min: 1, max: 10_000 }),
          event: fc.constantFrom('job.started', 'job.progress', 'job.step', 'job.done'),
          progress: fc.option(fc.double({ min: 0, max: 1, noNaN: true }), { nil: null }),
        }),
        { minLength: 2, maxLength: 12 },
      ),
      cutIndex: fc.integer({ min: 1, max: 11 }),
    });

    fc.assert(
      fc.property(sseBatchArb, ({ events, cutIndex }) => {
        const ordered = events.map((ev, idx) => ({
          id: `evt-${idx + 1}-${ev.seq}`,
          event: ev.event,
          data: JSON.stringify({ job_id: 'j_prop', progress: ev.progress, units_done: null, data: null }),
        }));
        const splitAt = Math.min(cutIndex, ordered.length - 1);

        let lastEventId: string | null = null;
        const deliveredIds: string[] = [];
        const seenIds = new Set<string>();

        for (const msg of ordered.slice(0, splitAt)) {
          if (msg.id) lastEventId = msg.id;
          const parsed = parseSSEMessage(msg);
          expect(parsed).not.toBeNull();
          expect(parsed?.data).toBeUndefined();
          expect(parsed?.units_done).toBeUndefined();
          if (parsed && !seenIds.has(msg.id)) {
            seenIds.add(msg.id);
            deliveredIds.push(msg.id);
          }
        }

        expect(lastEventId).toBe(ordered[splitAt - 1]?.id ?? null);
        const resumeIdx = ordered.findIndex((m) => m.id === lastEventId);
        const replayTail = ordered.slice(resumeIdx + 1);
        for (const msg of replayTail) {
          if (msg.id) lastEventId = msg.id;
          const parsed = parseSSEMessage(msg);
          expect(parsed).not.toBeNull();
          if (parsed && !seenIds.has(msg.id)) {
            seenIds.add(msg.id);
            deliveredIds.push(msg.id);
          }
        }

        expect(deliveredIds).toEqual(ordered.map((m) => m.id));
        expect(parseSSEMessage({ id: 'bad', event: 'job.step', data: '[1,2,3]' })).toBeNull();
        expect(parseSSEMessage({ id: 'bad2', event: 'job.step', data: '{broken' })).toBeNull();
      }),
      { numRuns: 200 },
    );
  });
});

describe('Clipboard fallback & EngineContext races', () => {
  afterEach(cleanupClientTest);

  it('copyToClipboard uses Tauri writeText, falls back to navigator.clipboard.writeText, and returns false on failure', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    let tauri = true;
    const tauriWrite = vi.fn(async () => {});
    const navWrite = vi.fn(async () => {});
    vi.resetModules();
    vi.doMock('@tauri-apps/api/core', () => ({ isTauri: () => tauri }));
    vi.doMock('@tauri-apps/plugin-clipboard-manager', () => ({ writeText: tauriWrite }));
    vi.stubGlobal('navigator', { clipboard: { writeText: navWrite } });
    try {
      const { copyToClipboard } = await import('@/lib/clipboard');
      expect(await copyToClipboard('alpha')).toBe(true);
      expect(tauriWrite).toHaveBeenCalledWith('alpha');
      expect(navWrite).not.toHaveBeenCalled();

      tauriWrite.mockRejectedValueOnce(new Error('tauri unavailable'));
      expect(await copyToClipboard('beta')).toBe(true);
      expect(navWrite).toHaveBeenCalledWith('beta');

      tauri = false;
      navWrite.mockRejectedValueOnce(new Error('denied'));
      expect(await copyToClipboard('gamma')).toBe(false);

      vi.stubGlobal('navigator', {});
      expect(await copyToClipboard('delta')).toBe(false);
    } finally {
      warnSpy.mockRestore();
      vi.doUnmock('@tauri-apps/api/core');
      vi.doUnmock('@tauri-apps/plugin-clipboard-manager');
      vi.resetModules();
    }
  });
});

describe('EngineContext 503 reset & restart sequencing', () => {
  afterEach(cleanupClientTest);

  it('EngineContext resets endpoint/activeApiClient on 503', async () => {
    server.use(http.get('http://127.0.0.1:8001/api/v1/health', () => new HttpResponse(null, { status: 503 })));
    const { EngineProvider: FailProvider, useEngine: useFailEngine } = await import('@/context/EngineContext');
    const failHook = renderHook(() => useFailEngine(), {
      wrapper: ({ children }: { children: React.ReactNode }) => React.createElement(FailProvider, null, children),
    });
    await waitFor(() => expect(failHook.result.current.status).toBe('error'));
    expect(failHook.result.current.endpoint).toBeNull();
    expect(failHook.result.current.client).toBeNull();
    failHook.unmount();
  });

  it('EngineContext sequences connect vs engine-restarted races', async () => {
    let restartCb: ((ev: { payload: { port: number; token: string; pid: number } }) => void) | undefined;
    let releaseFirstOpen: (() => void) | undefined;
    const firstOpenGate = new Promise<void>((res) => {
      releaseFirstOpen = res;
    });
    let healthMode: 'ok' | 'fail' | 'slow-fail' = 'ok';
    let releaseSlowHealth: (() => void) | undefined;
    const seenTokens: Array<string | null> = [];
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', async () => {
        if (healthMode === 'fail') return new HttpResponse(null, { status: 503 });
        if (healthMode === 'slow-fail') {
          await new Promise<void>((r) => {
            releaseSlowHealth = r;
          });
          return new HttpResponse(null, { status: 503 });
        }
        return HttpResponse.json(buildHealthResponse());
      }),
      http.get('http://127.0.0.1:8001/api/v1/ping', ({ request }) => {
        const auth = request.headers.get('authorization');
        seenTokens.push(auth);
        return HttpResponse.json({ auth });
      }),
      http.post('http://127.0.0.1:8001/api/v1/projects/open', async ({ request }) => {
        if (request.headers.get('authorization') === 'Bearer t2') {
          await firstOpenGate;
          return new HttpResponse(null, { status: 500 });
        }
        return HttpResponse.json({ ok: true });
      }),
    );

    vi.resetModules();
    vi.doMock('@tauri-apps/api/core', () => ({ isTauri: () => true }));
    vi.doMock('@tauri-apps/api/event', () => ({
      listen: async (_evt: string, cb: typeof restartCb) => {
        restartCb = cb;
        return () => {};
      },
    }));
    vi.doMock('../bindings', () => ({
      commands: { getEngineEndpoint: async () => ({ status: 'ok', data: { port: 8001, token: 't1', pid: 10 } }) },
    }));
    try {
      const { QueryClient: FreshQC, QueryClientProvider: FreshQCP, useQuery: freshUseQuery } = await import('@tanstack/react-query');
      const { EngineProvider, useEngine } = await import('@/context/EngineContext');
      const { orvalFetch: freshOrvalFetch } = await import('./client');
      const { useUIStore: freshUI } = await import('@/state/useUIStore');
      freshUI.getState().setSelectedProject('p1', {
        id: 'p1', name: 'P1', path: 'C:/p1', linkMode: 'dedupe_only', activeModelVersion: null, isModelApplied: false,
        hasSources: false, isProfiled: false, isNormalized: false, hasModel: false, hasPredictions: false, hasClusters: false, labelCount: 0,
      });
      const qc = new FreshQC({ defaultOptions: { queries: { retry: false } } });
      const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
        React.createElement(FreshQCP, { client: qc }, React.createElement(EngineProvider, null, children));
      const { result, unmount } = renderHook(() => {
        const eng = useEngine();
        const [ready, setReady] = React.useState(false);
        React.useEffect(() => {
          if (eng.client) setReady(true);
        }, [eng.client]);
        const q = freshUseQuery({
          queryKey: ['restart-probe'],
          queryFn: () => freshOrvalFetch<{ data: { auth: string | null } }>('/api/v1/ping'),
          enabled: ready,
        });
        return { q, eng };
      }, { wrapper });
      await waitFor(() => {
        expect(restartCb).toBeDefined();
        expect(result.current.q.data?.data).toEqual({ auth: 'Bearer t1' });
      });
      seenTokens.length = 0;
      restartCb?.({ payload: { port: 8001, token: 't2', pid: 11 } });
      restartCb?.({ payload: { port: 8001, token: 't3', pid: 12 } });
      await waitFor(() => expect(result.current.q.data?.data).toEqual({ auth: 'Bearer t3' }));
      expect(seenTokens).toEqual(['Bearer t3']);
      releaseFirstOpen?.();
      await Promise.resolve();
      expect(freshUI.getState().selectedProject).toBe('p1');

      healthMode = 'slow-fail';
      let slowRetry!: Promise<void>;
      act(() => {
        slowRetry = result.current.eng.retryConnect();
      });
      await waitFor(() => expect(releaseSlowHealth).toBeDefined());
      await act(async () => {
        restartCb?.({ payload: { port: 8001, token: 't4', pid: 13 } });
      });
      await waitFor(() => expect(result.current.eng.endpoint?.token).toBe('t4'));
      releaseSlowHealth?.();
      await act(async () => {
        await slowRetry;
      });
      expect(result.current.eng.status).toBe('online');
      expect(result.current.eng.endpoint?.token).toBe('t4');
      unmount();
    } finally {
      vi.doUnmock('@tauri-apps/api/core');
      vi.doUnmock('@tauri-apps/api/event');
      vi.doUnmock('../bindings');
      vi.resetModules();
    }
  });
});

describe('EngineContext IPC-3 restart_engine', () => {
  afterEach(cleanupClientTest);

  it('invokes IPC-3 commands.restartEngine on Tauri health failure and re-opens active workspace path', async () => {
    let restartCalls = 0;
    const reopenedPaths: string[] = [];
    let engineHealthy = false;
    let allowHealthyRestart = true;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/health', () =>
        engineHealthy ? HttpResponse.json(buildHealthResponse()) : new HttpResponse(null, { status: 503 }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/projects/open', async ({ request }) => {
        const b = (await request.json()) as { path: string };
        reopenedPaths.push(b.path);
        return HttpResponse.json({ path: b.path });
      }),
    );

    vi.resetModules();
    vi.doMock('@tauri-apps/api/core', () => ({ isTauri: () => true }));
    vi.doMock('@tauri-apps/api/event', () => ({ listen: async () => () => {} }));
    vi.doMock('../bindings', () => ({
      commands: {
        getEngineEndpoint: async () => {
          engineHealthy = false;
          return { status: 'ok', data: { port: 8001, token: 'dead-tok', pid: 50 } };
        },
        restartEngine: async () => {
          restartCalls += 1;
          engineHealthy = allowHealthyRestart;
          return { status: 'ok', data: { port: 8001, token: 'revived-tok', pid: 51, base_url: 'http://127.0.0.1:8001/api/v1', version: '0.1.0' } };
        },
      },
    }));
    try {
      const { EngineProvider, useEngine } = await import('@/context/EngineContext');
      const { useUIStore: freshUI } = await import('@/state/useUIStore');
      freshUI.getState().setSelectedProject('C:/Workspaces/active_er', {
        id: 'C:/Workspaces/active_er', name: 'Active ER', path: 'C:/Workspaces/active_er', linkMode: 'dedupe_only',
        activeModelVersion: null, isModelApplied: false, hasSources: true, isProfiled: true, isNormalized: true,
        hasModel: false, hasPredictions: false, hasClusters: false, labelCount: 0,
      });
      const hook = renderHook(() => useEngine(), {
        wrapper: ({ children }: { children: React.ReactNode }) => React.createElement(EngineProvider, null, children),
      });
      await waitFor(() => {
        expect(hook.result.current.error).toBeNull();
        expect(hook.result.current.status).toBe('online');
        expect(hook.result.current.endpoint?.token).toBe('revived-tok');
      });
      expect(restartCalls).toBe(1);
      expect(reopenedPaths).toEqual(['C:/Workspaces/active_er']);

      allowHealthyRestart = false;
      await act(async () => {
        await hook.result.current.retryConnect();
      });
      expect(hook.result.current.status).toBe('error');
      hook.unmount();
    } finally {
      vi.doUnmock('@tauri-apps/api/core');
      vi.doUnmock('@tauri-apps/api/event');
      vi.doUnmock('../bindings');
      vi.resetModules();
    }
  });
});

describe('useJobEventSync model metadata & chronological hydration', () => {
  afterEach(cleanupClientTest);

  it('syncs model metadata, chronological hydration, reconnectSeq, and engine.restarted in useJobEventSync', async () => {
    const { notifications: freshNotifications } = await import('@mantine/notifications');
    const { useUIStore: freshUI } = await import('@/state/useUIStore');
    const { useJobStore: freshJobStore } = await import('@/state/useJobStore');
    const { QueryClient: FreshQC, QueryClientProvider: FreshQCP } = await import('@tanstack/react-query');
    const { EngineProvider } = await import('@/context/EngineContext');
    const { useJobEventSync, syncActiveModelMetadata } = await import('@/hooks/useJobEventSync');

    const toastSpy = vi.spyOn(freshNotifications, 'show').mockReturnValue('t1');
    let modelFetches = 0;
    freshUI.getState().setSelectedProject('proj_rt_sync', {
      id: 'proj_rt_sync', name: 'RT', path: 'C:/rt', linkMode: 'dedupe_only', activeModelVersion: 1, isModelApplied: false,
      hasSources: true, isProfiled: true, isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 2,
    });
    freshJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_hyd_tr', kind: 'train_em', progress: 0.5 });
    server.use(
      getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()),
      getListJobsApiV1JobsGetMockHandler(() =>
        buildPagedJobsResponse([buildJobResponse({ id: 'j_hyd_tr', kind: 'train_em', status: 'completed', progress: 1 })]),
      ),
      getListModelsApiV1TrainingModelsGetMockHandler(() => {
        modelFetches += 1;
        return buildPagedModelsResponse([
          buildModelVersionSummary({ version: `v${modelFetches + 1}`, applied: true, threshold_weight: 4.2 }),
        ]);
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          'event: job.done\ndata: {"job_id":"j_rt_done","kind":"retrain_round"}\n\nevent: job.interrupted\ndata: {"job_id":"j_int","kind":"predict"}\n\n',
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );

    const qc = new FreshQC({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(FreshQCP, { client: qc }, React.createElement(EngineProvider, null, children));

    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => {
      expect(modelFetches).toBeGreaterThanOrEqual(2);
      expect(freshUI.getState().projectMetadata).toMatchObject({
        activeModelVersion: 3,
        isModelApplied: true,
        decisionThreshold: 4.2,
      });
    });
    expect(toastSpy).toHaveBeenCalledWith(expect.objectContaining({ title: 'Task interrupted: Predict interrupted' }));
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });
    unmount();

    let res1!: (v: unknown) => void;
    let res2!: (v: unknown) => void;
    const p1 = syncActiveModelMetadata({ get: () => new Promise((r) => { res1 = r; }) } as never);
    const p2 = syncActiveModelMetadata({ get: () => new Promise((r) => { res2 = r; }) } as never);
    res2({ rows: [{ version: 'v5', applied: true, threshold_weight: 5.5 }] });
    await p2;
    res1({ rows: [{ version: 'v4', applied: true, threshold_weight: 1.1 }] });
    await p1;
    expect(freshUI.getState().projectMetadata).toMatchObject({ activeModelVersion: 5, decisionThreshold: 5.5 });
  });
});
