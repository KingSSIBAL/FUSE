import { describe, it, expect, vi, afterEach } from 'vitest';
import { http, HttpResponse } from 'msw';
import fc from 'fast-check';
import { server } from '@/test/setup';
import { typedProblemResponse } from '@/test/mswTyped';
import {
  ApiClient,
  ApiError,
  isApiError,
  registerJobWatcher,
  setActiveApiClient,
  orvalFetch,
  createApiClient,
  unwrap,
} from './client';
import { queryKeys } from './queryKeys';
import { parseSSEMessage } from './sse';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import { handleGridCopy, sanitizeClipboardSelection } from '@/lib/clipboard';
import { scrubDiagnosticText } from '@/lib/diagnosticsBundle';

const ENDPOINT = {
  port: 8001,
  token: 'secret-bearer-123',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
};

function cleanupClientTest(): void {
  vi.useRealTimers();
  vi.restoreAllMocks();
  useUIStore.getState().resetUIStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
  registerJobWatcher((jobId, onUpdate) => {
    const snap = (): void => {
      const j = useJobStore.getState().jobs[jobId];
      if (j) onUpdate({ status: j.status, error: j.error ?? j.message, data: j.data });
    };
    snap();
    return useJobStore.subscribe(snap);
  });
}

describe('ApiClient transport, URL building, RFC 9457 ApiError & unwrap', () => {
  afterEach(cleanupClientTest);

  it('injects Bearer token by default, honors skipAuth, builds URLs cleanly, and handles 204', async () => {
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

    const g = unwrap(
      await client.requestRaw<{ method: string; query: string }>('/api/v1/test-item', {
        method: 'GET',
        params: { q: 'alpha' },
      }),
    );
    expect(g).toEqual({ method: 'GET', query: 'alpha', body: null });

    await client.requestRaw('/api/v1/test-item', { method: 'GET', skipAuth: true });
    const p = unwrap(
      await client.requestRaw<{ body: { x: number } }>('/api/v1/test-item', {
        method: 'POST',
        body: JSON.stringify({ x: 1 }),
      }),
    );
    expect(p.body).toEqual({ x: 1 });

    const u = unwrap(
      await client.requestRaw<{ body: { x: number } }>('/api/v1/test-item', {
        method: 'PUT',
        body: JSON.stringify({ x: 2 }),
      }),
    );
    expect(u.body).toEqual({ x: 2 });

    const d = (await client.requestRaw('/api/v1/test-item', { method: 'DELETE' })).data;
    expect(d).toBeUndefined();

    expect(seenAuth).toEqual([
      'Bearer secret-bearer-123',
      null,
      'Bearer secret-bearer-123',
      'Bearer secret-bearer-123',
      'Bearer secret-bearer-123',
    ]);
    expect(seenMethods).toEqual(['GET', 'GET', 'POST', 'PUT', 'DELETE']);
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
        new HttpResponse('Bad Gateway', {
          status: 502,
          statusText: 'Bad Gateway',
          headers: { 'Content-Type': 'text/plain' },
        }),
      ),
    );

    const client = new ApiClient(ENDPOINT);
    let caught: unknown;
    try {
      await client.requestRaw('/api/v1/queries/execute', {
        method: 'POST',
        body: JSON.stringify({ sql: 'DROP VIEW v' }),
      });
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

    await expect(client.requestRaw('/api/v1/plain-502', { method: 'GET' })).rejects.toThrow('Bad Gateway');
  });
});

describe('ApiClient headers, URL normalization & orvalFetch', () => {
  afterEach(cleanupClientTest);

  it('enforces headers, non-JSON error guard, URL normalization, and createApiClient active binding', async () => {
    const captured: Array<{
      method: string;
      url: string;
      accept: string | null;
      contentType: string | null;
      auth: string | null;
      custom: string | null;
      rawBody: string;
    }> = [];

    server.use(
      http.all('http://127.0.0.1:8001/api/v1/hdr*', async ({ request }) => {
        captured.push({
          method: request.method,
          url: request.url,
          accept: request.headers.get('accept'),
          contentType: request.headers.get('content-type'),
          auth: request.headers.get('authorization'),
          custom: request.headers.get('x-custom'),
          rawBody: request.method === 'GET' || request.method === 'DELETE' ? '' : await request.text(),
        });
        return HttpResponse.json({ ok: true });
      }),
      http.get('http://127.0.0.1:8001/api/v1/fake-json-plain', () =>
        new HttpResponse('{"title":"ShouldNotParse"}', {
          status: 500,
          statusText: 'PlainError',
          headers: { 'Content-Type': 'text/plain' },
        }),
      ),
    );

    setActiveApiClient(null);
    const client = createApiClient({ ...ENDPOINT, baseUrl: 'http://127.0.0.1:8001/api/v1///' });
    expect(client.baseUrl).toBe('http://127.0.0.1:8001/api/v1');
    expect(client.buildUrl('/api/v1hdr')).toBe('http://127.0.0.1:8001/api/v1/hdr');
    expect((await orvalFetch<{ data: { ok: boolean } }>('/api/v1/hdr')).data).toEqual({ ok: true });

    await client.requestRaw('/api/v1/hdr', { method: 'GET', headers: { Accept: 'text/plain' } });
    await client.requestRaw('/api/v1/hdr', {
      method: 'POST',
      body: '{"a":1}',
      headers: { 'Content-Type': 'text/plain' },
    });
    await client.requestRaw('/api/v1/hdr', { method: 'POST', body: new Uint8Array([1, 2]) });
    await client.requestRaw('/api/v1/hdr', { method: 'POST', params: { p: 'post_q' } });
    await client.requestRaw('/api/v1/hdr', {
      method: 'PUT',
      params: { p: 'put_q' },
      headers: { 'x-custom': 'yes' },
      body: '{"raw":true}',
    });
    await client.requestRaw('/api/v1/hdr', { method: 'DELETE', params: { p: 'del_q' } });

    expect(captured[0]).toMatchObject({
      accept: 'application/json',
      contentType: null,
      auth: 'Bearer secret-bearer-123',
    });
    expect(captured[1]).toMatchObject({ accept: 'text/plain', contentType: null });
    expect(captured[2]).toMatchObject({ contentType: 'text/plain', rawBody: '{"a":1}' });
    expect(captured[3]?.contentType).not.toBe('application/json');
    expect(captured[4]).toMatchObject({
      method: 'POST',
      url: 'http://127.0.0.1:8001/api/v1/hdr?p=post_q',
      rawBody: '',
    });
    expect(captured[5]).toMatchObject({
      method: 'PUT',
      url: 'http://127.0.0.1:8001/api/v1/hdr?p=put_q',
      custom: 'yes',
      contentType: 'application/json',
      rawBody: '{"raw":true}',
    });
    expect(captured[6]).toMatchObject({ method: 'DELETE', url: 'http://127.0.0.1:8001/api/v1/hdr?p=del_q' });

    let plainErr: unknown;
    try {
      await client.requestRaw('/api/v1/fake-json-plain', { method: 'GET' });
    } catch (e) {
      plainErr = e;
    }
    expect(plainErr).toBeInstanceOf(ApiError);
    expect((plainErr as ApiError).problem).toBeNull();
    expect((plainErr as ApiError).message).toBe('PlainError');
  });

  it('supports explicit client override in orvalFetch and guards when activeClient is null', async () => {
    server.use(http.get('http://127.0.0.1:8001/api/v1/ping', () => HttpResponse.json({ ok: true })));

    const client = new ApiClient(ENDPOINT);
    setActiveApiClient(null);
    const directRes = await orvalFetch<{ data: { ok: boolean }; status: 200 }>('/api/v1/ping', { client });
    expect(unwrap(directRes)).toEqual({ ok: true });

    setActiveApiClient(client);
    const res = await orvalFetch<{ data: { ok: boolean } }>('/api/v1/ping');
    expect(res.data).toEqual({ ok: true });
    setActiveApiClient(null);
    await expect(orvalFetch('/api/v1/ping')).rejects.toThrow('Engine client not initialized');
  });
});

describe('ApiClient malformed JSON, CSV and unknown content-type responses', () => {
  afterEach(cleanupClientTest);

  it('handles malformed JSON error bodies, text/csv responses, and empty/JSON unknown-content-type responses', async () => {
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/bad-json-err', () =>
        new HttpResponse('{not-json', {
          status: 599,
          statusText: '',
          headers: { 'Content-Type': 'application/json' },
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/csv-res', () =>
        new HttpResponse('a,b\n1,2\n', { status: 200, headers: { 'Content-Type': 'text/csv' } }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/empty-unknown', () =>
        new HttpResponse('', { status: 200, headers: { 'Content-Type': 'application/octet-stream' } }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/json-unknown', () =>
        new HttpResponse('{"x":7}', { status: 200, headers: { 'Content-Type': 'application/octet-stream' } }),
      ),
    );
    const client = new ApiClient(ENDPOINT);
    await expect(client.requestRaw('/api/v1/bad-json-err')).rejects.toBeInstanceOf(ApiError);
    expect((await client.requestRaw<string>('/api/v1/csv-res')).data).toBe('a,b\n1,2\n');
    expect((await client.requestRaw<unknown>('/api/v1/empty-unknown')).data).toBeUndefined();
    expect((await client.requestRaw<{ x: number }>('/api/v1/json-unknown')).data).toEqual({ x: 7 });
  });
});

describe('ApiClient.requestRaw & orvalFetch response envelopes (W3-S5-05a)', () => {
  afterEach(cleanupClientTest);

  it('preserves real HTTP status, headers, 204/empty bodies, and text/csv or text/html payloads', async () => {
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/raw-200', () =>
        HttpResponse.json({ ok: true }, { status: 200, headers: { 'X-Request-Id': 'req-200' } }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/raw-201', () =>
        HttpResponse.json({ id: 'syn_1' }, { status: 201, headers: { Location: '/api/v1/libraries/synonyms/syn_1' } }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/raw-202', () =>
        HttpResponse.json({ job_id: 'job_202' }, { status: 202, headers: { 'X-Job-Queue': 'duckdb' } }),
      ),
      http.delete('http://127.0.0.1:8001/api/v1/raw-204', () =>
        new HttpResponse(null, { status: 204, headers: { 'X-Deleted': 'true' } }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/raw-csv', () =>
        new HttpResponse('term,canonical\ncorp,Corporation\n', {
          status: 200,
          headers: { 'Content-Type': 'text/csv; charset=utf-8' },
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/raw-html', () =>
        new HttpResponse('<!DOCTYPE html><html><body>SLT</body></html>', {
          status: 200,
          headers: { 'Content-Type': 'text/html; charset=utf-8' },
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/raw-untyped-empty', () =>
        new HttpResponse('', { status: 200, headers: { 'Content-Type': 'application/octet-stream' } }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/raw-untyped-json', () =>
        new HttpResponse('{"untyped":42}', { status: 200, headers: { 'Content-Type': 'application/octet-stream' } }),
      ),
    );

    const client = createApiClient(ENDPOINT);

    const r200 = await orvalFetch<{ data: { ok: boolean }; status: number; headers: Headers }>('/api/v1/raw-200');
    expect(r200.status).toBe(200);
    expect(r200.data).toEqual({ ok: true });
    expect(r200.headers.get('x-request-id')).toBe('req-200');

    const r201 = await orvalFetch<{ data: { id: string }; status: number; headers: Headers }>('/api/v1/raw-201', {
      method: 'POST',
    });
    expect(r201.status).toBe(201);
    expect(r201.data).toEqual({ id: 'syn_1' });
    expect(r201.headers.get('location')).toBe('/api/v1/libraries/synonyms/syn_1');

    const r202 = await orvalFetch<{ data: { job_id: string }; status: number; headers: Headers }>('/api/v1/raw-202', {
      method: 'POST',
    });
    expect(r202.status).toBe(202);
    expect(r202.data).toEqual({ job_id: 'job_202' });
    expect(r202.headers.get('x-job-queue')).toBe('duckdb');

    const r204 = await orvalFetch<{ data: undefined; status: number; headers: Headers }>('/api/v1/raw-204', {
      method: 'DELETE',
    });
    expect(r204.status).toBe(204);
    expect(r204.data).toBeUndefined();
    expect(r204.headers.get('x-deleted')).toBe('true');

    const rCsv = await orvalFetch<{ data: string; status: number; headers: Headers }>('/api/v1/raw-csv');
    expect(rCsv.status).toBe(200);
    expect(rCsv.data).toBe('term,canonical\ncorp,Corporation\n');

    const rHtml = await client.requestRaw<string>('/api/v1/raw-html');
    expect(rHtml.status).toBe(200);
    expect(rHtml.data).toBe('<!DOCTYPE html><html><body>SLT</body></html>');

    const rEmpty = await client.requestRaw<undefined>('/api/v1/raw-untyped-empty');
    expect(rEmpty.status).toBe(200);
    expect(rEmpty.data).toBeUndefined();

    const rUntypedJson = await client.requestRaw<{ untyped: number }>('/api/v1/raw-untyped-json');
    expect(rUntypedJson.status).toBe(200);
    expect(rUntypedJson.data).toEqual({ untyped: 42 });
  });
});

describe('ApiClient & orvalFetch RFC 9457 error envelopes (W3-S5-05a)', () => {
  afterEach(cleanupClientTest);

  it('preserves RFC 9457 ApiErrors and error codes in orvalFetch', async () => {
    server.use(
      http.post('http://127.0.0.1:8001/api/v1/raw-409', () =>
        typedProblemResponse({
          status: 409,
          title: 'Conflict',
          detail: 'Workspace locked',
          remediation: 'Close other FUSE window.',
        }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/outputs/bridges/br_busy/resolve', () =>
        typedProblemResponse({
          status: 409,
          title: 'Conflict',
          code: 'CLUSTER_JOB_ACTIVE',
          detail: "Cannot resolve bridge while cluster job 'j_1' is running.",
          remediation:
            'Wait for the active clustering or incremental matching job to finish before resolving bridge items.',
        }),
      ),
    );
    createApiClient(ENDPOINT);

    let err409: unknown;
    try {
      await orvalFetch('/api/v1/raw-409', { method: 'POST' });
    } catch (e) {
      err409 = e;
    }
    expect(err409).toBeInstanceOf(ApiError);
    expect((err409 as ApiError).status).toBe(409);
    expect((err409 as ApiError).remediation).toBe('Close other FUSE window.');
    expect((err409 as ApiError).message).toContain('Workspace locked');

    let busyErr: unknown;
    try {
      await orvalFetch('/api/v1/outputs/bridges/br_busy/resolve', {
        method: 'POST',
        body: JSON.stringify({ action: 'attach' }),
      });
    } catch (e) {
      busyErr = e;
    }
    expect(busyErr).toBeInstanceOf(ApiError);
    expect((busyErr as ApiError).status).toBe(409);
    expect((busyErr as ApiError).code).toBe('CLUSTER_JOB_ACTIVE');
    expect((busyErr as ApiError).message).toContain("Cannot resolve bridge while cluster job 'j_1' is running.");
    expect((busyErr as ApiError).message).toContain(
      'Wait for the active clustering or incremental matching job to finish',
    );
  });
});

describe('queryKeys project scoping', () => {
  afterEach(cleanupClientTest);

  it('scopes dashboard and cluster queryKeys with nullable versions', () => {
    expect(queryKeys.dashboard.kpis(2)).toEqual(['dashboard', 'kpis', '2']);
    expect(queryKeys.dashboard.kpis(null)).toEqual(['dashboard', 'kpis', 'active']);
    expect(queryKeys.dashboard.kpis(undefined)).toEqual(['dashboard', 'kpis', 'active']);
    expect(queryKeys.outputs.clusters(null, 'p1')).toEqual(['outputs', 'clusters', 'active', 'p1']);
  });
});

describe('Property-based invariants: OWASP formula sanitization', () => {
  afterEach(cleanupClientTest);

  it('property (numRuns: 200): OWASP formula sanitization prefixes [=+-@\\t\\r] cells and scrubs logs', () => {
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
      'Auth: Bearer eyJhbGciOiJIUzI1NiJ9.sec FUSED_TOKEN=tok_99 user=alice@example.com ' +
      'path=C:\\Users\\Alice Smith\\data.csv ssn=123-45-6789';
    const scrubbed = scrubDiagnosticText(rawLog);
    expect(scrubbed).toContain('Bearer [REDACTED_TOKEN]');
    expect(scrubbed).toContain('FUSED_TOKEN=[REDACTED_TOKEN]');
    expect(scrubbed).toContain('[REDACTED_EMAIL]');
    expect(scrubbed).toContain('C:\\Users\\<REDACTED_USER>\\data.csv');
    expect(scrubbed).toContain('[REDACTED_PII]');
    expect(scrubbed).not.toContain('alice@example.com');
    expect(scrubbed).not.toContain('Alice Smith');
  });
});

describe('Property-based invariants: Last-Event-ID SSE ordering', () => {
  afterEach(cleanupClientTest);

  it('property (numRuns: 200): SSE Last-Event-ID cursor resumes deterministically without duplicates', () => {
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

describe('ApiError message formatting & trimming', () => {
  afterEach(cleanupClientTest);

  it('trims title/detail and avoids redundant separators when empty or identical', () => {
    const trimmedBoth = new ApiError(400, { title: '  Bad Input  ', detail: '  Missing field  ' });
    expect(trimmedBoth.message).toBe('Bad Input: Missing field');

    const blankTitle = new ApiError(400, { title: '   ', detail: 'Detail only' });
    expect(blankTitle.message).toBe('Detail only');

    const blankDetail = new ApiError(400, { title: 'Title only', detail: '   ' });
    expect(blankDetail.message).toBe('Title only');

    const onlyTitle = new ApiError(400, { title: 'Just Title' });
    expect(onlyTitle.message).toBe('Just Title');

    const onlyDetail = new ApiError(400, { detail: 'Just Detail' });
    expect(onlyDetail.message).toBe('Just Detail');

    const identical = new ApiError(409, { title: 'Conflict', detail: 'Conflict' });
    expect(identical.message).toBe('Conflict');
  });
});

describe('ApiClient.requestRaw empty-body and content-type edge cases', () => {
  afterEach(cleanupClientTest);

  it('short-circuits 204, 205, and content-length: 0 even with application/json content-type', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    fetchSpy
      .mockResolvedValueOnce(new Response(null, { status: 204, headers: { 'Content-Type': 'application/json' } }))
      .mockResolvedValueOnce(new Response(null, { status: 205, headers: { 'Content-Type': 'application/json' } }))
      .mockResolvedValueOnce(
        new Response(null, { status: 200, headers: { 'Content-Type': 'application/json', 'Content-Length': '0' } }),
      );

    const client = new ApiClient(ENDPOINT);
    const r204 = await client.requestRaw<unknown>('/api/v1/e204');
    expect(r204.status).toBe(204);
    expect(r204.data).toBeUndefined();

    const r205 = await client.requestRaw<unknown>('/api/v1/e205');
    expect(r205.status).toBe(205);
    expect(r205.data).toBeUndefined();

    const rZero = await client.requestRaw<unknown>('/api/v1/ezero');
    expect(rZero.status).toBe(200);
    expect(rZero.data).toBeUndefined();
  });

  it('handles application/csv with charset, JSON responses without calling text(), and non-JSON responses without text()', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    fetchSpy
      .mockResolvedValueOnce(
        new Response('col1,col2\n1,2\n', { status: 200, headers: { 'Content-Type': 'application/csv; charset=utf-8' } }),
      )
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        headers: new Headers({ 'Content-Type': 'application/json' }),
        json: async () => ({ viaJson: true }),
        text: async () => {
          throw new Error('should not call text() for json');
        },
      } as unknown as Response)
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        headers: new Headers({ 'Content-Type': 'application/octet-stream' }),
        json: async () => ({ fallbackJson: true }),
      } as unknown as Response);

    const client = new ApiClient(ENDPOINT);
    expect((await client.requestRaw<string>('/api/v1/app-csv')).data).toBe('col1,col2\n1,2\n');
    expect((await client.requestRaw<{ viaJson: boolean }>('/api/v1/json-direct')).data).toEqual({ viaJson: true });
    expect((await client.requestRaw<{ fallbackJson: boolean }>('/api/v1/no-text-fn')).data).toEqual({
      fallbackJson: true,
    });
  });
});
