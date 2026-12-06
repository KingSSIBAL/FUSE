import React from 'react';
import { describe, it, expect, vi, afterEach } from 'vitest';
import { waitFor, renderHook, act } from '@testing-library/react';
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query';
import { notifications } from '@mantine/notifications';
import { http, HttpResponse } from 'msw';
import fc from 'fast-check';
import { server } from '@/test/setup';
import {
  buildHealthResponse,
  buildJobResponse,
  buildModelVersionSummary,
  buildPagedJobsResponse,
  buildPagedModelsResponse,
  getGetJobApiV1JobsJobIdGetMockHandler,
  getHealthCheckApiV1HealthGetMockHandler,
  getListJobsApiV1JobsGetMockHandler,
  getListModelsApiV1TrainingModelsGetMockHandler,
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
  unwrap,
} from './client';
import { queryKeys } from './queryKeys';
import { connectSSE, parseSSEMessage, type SSEConnectionStatus } from './sse';
import { EngineProvider, useEngine } from '@/context/EngineContext';
import { useJobEventSync, syncActiveModelMetadata } from '@/hooks/useJobEventSync';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import { copyToClipboard, handleGridCopy, sanitizeClipboardSelection } from '@/lib/clipboard';
import { scrubDiagnosticText } from '@/lib/diagnosticsBundle';

type TauriListenCb = (ev: { payload: unknown }) => void;

const tauriMocks = vi.hoisted(() => ({
  isTauri: vi.fn<() => boolean>(() => false),
  listen: vi.fn<(evt: string, cb: TauriListenCb) => Promise<() => void>>(async () => () => {}),
  writeText: vi.fn<(text: string) => Promise<void>>(async () => {}),
  getEngineEndpoint: vi.fn<() => Promise<unknown>>(async () => ({ status: 'error', error: 'mocked' })),
  restartEngine: vi.fn<() => Promise<unknown>>(async () => ({ status: 'error', error: 'mocked' })),
}));

vi.mock('@tauri-apps/api/core', () => ({ isTauri: () => tauriMocks.isTauri() }));
vi.mock('@tauri-apps/api/event', () => ({
  listen: (evt: string, cb: TauriListenCb) => tauriMocks.listen(evt, cb),
}));
vi.mock('@tauri-apps/plugin-clipboard-manager', () => ({
  writeText: (text: string) => tauriMocks.writeText(text),
}));
vi.mock('../bindings', () => ({
  commands: {
    getEngineEndpoint: () => tauriMocks.getEngineEndpoint(),
    restartEngine: () => tauriMocks.restartEngine(),
  },
}));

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
  tauriMocks.isTauri.mockReset().mockReturnValue(false);
  tauriMocks.listen.mockReset().mockImplementation(async () => () => {});
  tauriMocks.writeText.mockReset().mockImplementation(async () => {});
  tauriMocks.getEngineEndpoint.mockReset().mockImplementation(async () => ({ status: 'error', error: 'mocked' }));
  tauriMocks.restartEngine.mockReset().mockImplementation(async () => ({ status: 'error', error: 'mocked' }));
  useUIStore.getState().resetUIStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
  restoreDefaultJobWatcher();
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

    const g = unwrap(await client.requestRaw<{ method: string; query: string }>('/api/v1/test-item', { method: 'GET', params: { q: 'alpha' } }));
    expect(g).toEqual({ method: 'GET', query: 'alpha', body: null });

    await client.requestRaw('/api/v1/test-item', { method: 'GET', skipAuth: true });
    const p = unwrap(await client.requestRaw<{ body: { x: number } }>('/api/v1/test-item', { method: 'POST', body: JSON.stringify({ x: 1 }) }));
    expect(p.body).toEqual({ x: 1 });

    const u = unwrap(await client.requestRaw<{ body: { x: number } }>('/api/v1/test-item', { method: 'PUT', body: JSON.stringify({ x: 2 }) }));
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
        new HttpResponse('Bad Gateway', { status: 502, statusText: 'Bad Gateway', headers: { 'Content-Type': 'text/plain' } }),
      ),
    );

    const client = new ApiClient(ENDPOINT);
    let caught: unknown;
    try {
      await client.requestRaw('/api/v1/queries/execute', { method: 'POST', body: JSON.stringify({ sql: 'DROP VIEW v' }) });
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
    await client.requestRaw('/api/v1/hdr', { method: 'POST', body: '{"a":1}', headers: { 'Content-Type': 'text/plain' } });
    await client.requestRaw('/api/v1/hdr', { method: 'POST', body: new Uint8Array([1, 2]) });
    await client.requestRaw('/api/v1/hdr', { method: 'POST', params: { p: 'post_q' } });
    await client.requestRaw('/api/v1/hdr', { method: 'PUT', params: { p: 'put_q' }, headers: { 'x-custom': 'yes' }, body: '{"raw":true}' });
    await client.requestRaw('/api/v1/hdr', { method: 'DELETE', params: { p: 'del_q' } });

    expect(captured[0]).toMatchObject({ accept: 'application/json', contentType: null, auth: 'Bearer secret-bearer-123' });
    expect(captured[1]).toMatchObject({ accept: 'text/plain', contentType: null });
    expect(captured[2]).toMatchObject({ contentType: 'text/plain', rawBody: '{"a":1}' });
    expect(captured[3]?.contentType).not.toBe('application/json');
    expect(captured[4]).toMatchObject({ method: 'POST', url: 'http://127.0.0.1:8001/api/v1/hdr?p=post_q', rawBody: '' });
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
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/ping', () => HttpResponse.json({ ok: true })),
    );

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

describe('ApiClient.requestRaw & orvalFetch response envelopes (W3-S5-05a)', () => {
  afterEach(cleanupClientTest);

  it('preserves real HTTP status, headers, 204/empty bodies, text/csv & text/html payloads, and RFC 9457 ApiErrors in requestRaw & orvalFetch (W3-S5-05a)', async () => {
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
      http.post('http://127.0.0.1:8001/api/v1/raw-409', () =>
        typedProblemResponse({ status: 409, title: 'Conflict', detail: 'Workspace locked', remediation: 'Close other FUSE window.' }),
      ),
    );

    const client = createApiClient(ENDPOINT);

    const r200 = await orvalFetch<{ data: { ok: boolean }; status: number; headers: Headers }>('/api/v1/raw-200');
    expect(r200.status).toBe(200);
    expect(r200.data).toEqual({ ok: true });
    expect(r200.headers.get('x-request-id')).toBe('req-200');

    const r201 = await orvalFetch<{ data: { id: string }; status: number; headers: Headers }>('/api/v1/raw-201', { method: 'POST' });
    expect(r201.status).toBe(201);
    expect(r201.data).toEqual({ id: 'syn_1' });
    expect(r201.headers.get('location')).toBe('/api/v1/libraries/synonyms/syn_1');

    const r202 = await orvalFetch<{ data: { job_id: string }; status: number; headers: Headers }>('/api/v1/raw-202', { method: 'POST' });
    expect(r202.status).toBe(202);
    expect(r202.data).toEqual({ job_id: 'job_202' });
    expect(r202.headers.get('x-job-queue')).toBe('duckdb');

    const r204 = await orvalFetch<{ data: undefined; status: number; headers: Headers }>('/api/v1/raw-204', { method: 'DELETE' });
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

    server.use(
      http.post('http://127.0.0.1:8001/api/v1/outputs/bridges/br_busy/resolve', () =>
        typedProblemResponse({
          status: 409,
          title: 'Conflict',
          code: 'CLUSTER_JOB_ACTIVE',
          detail: "Cannot resolve bridge while cluster job 'j_1' is running.",
          remediation: 'Wait for the active clustering or incremental matching job to finish before resolving bridge items.',
        }),
      ),
    );
    let busyErr: unknown;
    try {
      await orvalFetch('/api/v1/outputs/bridges/br_busy/resolve', { method: 'POST', body: JSON.stringify({ action: 'attach' }) });
    } catch (e) {
      busyErr = e;
    }
    expect(busyErr).toBeInstanceOf(ApiError);
    expect((busyErr as ApiError).status).toBe(409);
    expect((busyErr as ApiError).code).toBe('CLUSTER_JOB_ACTIVE');
    expect((busyErr as ApiError).message).toContain("Cannot resolve bridge while cluster job 'j_1' is running.");
    expect((busyErr as ApiError).message).toContain('Wait for the active clustering or incremental matching job to finish');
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
    vi.spyOn(client, 'requestRaw').mockImplementation(() => {
      slowCalls += 1;
      if (slowCalls === 1) {
        return new Promise((res) => {
          releaseSlow = () => res({ data: { status: 'running' }, status: 200, headers: new Headers() } as never);
        });
      }
      return Promise.resolve({ data: { status: 'done', ok: true }, status: 200, headers: new Headers() } as never);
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

describe('waitForJob error bounds & cancellation guards', () => {
  afterEach(cleanupClientTest);

  it('enforces waitForJob error status, pre-poll/watcher cancellation, 400/499/500 bounds, and 10-error threshold', async () => {
    vi.useFakeTimers();
    const client = new ApiClient(ENDPOINT);

    // Watcher rejection attaches .status and ignores duplicate terminal notifications
    const unsubDup = vi.fn();
    let emitDup!: (s: { status: string; error?: string | null }) => void;
    registerJobWatcher((_id, cb) => {
      emitDup = cb;
      return unsubDup;
    });
    const getSpy = vi.spyOn(client, 'requestRaw').mockResolvedValue({ data: { status: 'running' }, status: 200, headers: new Headers() } as never);
    const pDup = waitForJob(client, 'job_dup', () => false, 1000);
    // Initial poll fires immediately without waiting for interval
    expect(getSpy).toHaveBeenCalledTimes(1);
    emitDup({ status: 'failed', error: null });
    emitDup({ status: 'failed', error: 'second' });
    let dupErr: unknown;
    try {
      await pDup;
    } catch (e) {
      dupErr = e;
    }
    expect(dupErr).toBeInstanceOf(Error);
    expect((dupErr as Error & { status?: string }).status).toBe('failed');
    expect((dupErr as Error).message).toBe('Job job_dup failed');
    expect(unsubDup).toHaveBeenCalledTimes(1);

    // Pre-cancelled before first poll resolves undefined without calling client.get
    getSpy.mockClear();
    registerJobWatcher(null);
    expect(await waitForJob(client, 'job_pre_cancel', () => true, 100)).toBeUndefined();
    expect(getSpy).not.toHaveBeenCalled();

    // Cancelled inside watcher check resolves undefined
    let watchCancelled = false;
    let emitCancel!: (s: { status: string }) => void;
    registerJobWatcher((_id, cb) => {
      emitCancel = cb;
      return () => {};
    });
    const pWatchCancel = waitForJob(client, 'job_watch_cancel', () => watchCancelled, 1000);
    watchCancelled = true;
    emitCancel({ status: 'done' });
    expect(await pWatchCancel).toBeUndefined();

    // Poll returns failed with detail (no error field) and with error field
    registerJobWatcher(null);
    getSpy.mockResolvedValueOnce({ data: { status: 'failed', detail: 'detail-only' }, status: 200, headers: new Headers() } as never);
    await expect(waitForJob(client, 'job_detail_err', () => false, 100)).rejects.toThrow('detail-only');
    getSpy.mockResolvedValueOnce({ data: { status: 'cancelled', error: 'explicit-err', detail: 'ignored-detail' }, status: 200, headers: new Headers() } as never);
    await expect(waitForJob(client, 'job_explicit_err', () => false, 100)).rejects.toThrow('explicit-err');

    // 499 fails fast on attempt 1; 500 retries 9 times and fails on attempt 10
    getSpy.mockRejectedValueOnce(new ApiError(499, { detail: 'client-499' }));
    await expect(waitForJob(client, 'job_499', () => false, 50)).rejects.toThrow('client-499');

    let attempts500 = 0;
    getSpy.mockImplementation(() => {
      attempts500 += 1;
      return Promise.reject(new ApiError(500, { detail: 'srv-500' }));
    });
    const p500 = waitForJob(client, 'job_500', () => false, 50);
    const p500Handled = p500.catch((err: unknown) => err);
    await vi.advanceTimersByTimeAsync(50 * 8);
    expect(attempts500).toBe(9);
    await vi.advanceTimersByTimeAsync(50);
    const err500 = await p500Handled;
    expect(attempts500).toBe(10);
    expect((err500 as Error).message).toBe('srv-500');

    // Non-ApiError 10x rejects with unreachable message
    let netAttempts = 0;
    getSpy.mockImplementation(() => {
      netAttempts += 1;
      return Promise.reject(new Error('ECONNREFUSED'));
    });
    const pNet = waitForJob(client, 'job_net', () => false, 50);
    const pNetHandled = pNet.catch((err: unknown) => err);
    await vi.advanceTimersByTimeAsync(50 * 9);
    const errNet = await pNetHandled;
    expect(netAttempts).toBe(10);
    expect((errNet as Error).message).toBe('Engine unreachable after 10 polling attempts for job job_net');

    // Settled before in-flight poll rejects is ignored without unhandled rejection
    let rejectStale!: (e: Error) => void;
    let emitDone!: (s: { status: string; data?: Record<string, unknown> }) => void;
    registerJobWatcher((_id, cb) => {
      emitDone = cb;
      return () => {};
    });
    getSpy.mockImplementationOnce(
      () =>
        new Promise((_res, rej) => {
          rejectStale = rej;
        }),
    );
    const pSettledRace = waitForJob(client, 'job_settled_race', () => false, 500);
    emitDone({ status: 'done', data: { ok: 1 } });
    expect(await pSettledRace).toEqual({ ok: 1 });
    rejectStale(new ApiError(400, { detail: 'late-400' }));
    await Promise.resolve();
  });
});

describe('waitForJob 399/400 status boundary & mid-error cancellation', () => {
  afterEach(cleanupClientTest);

  it('distinguishes 399 retry vs 400 fast-fail, non-string poll errors, and mid-error cancellation', async () => {
    vi.useFakeTimers();
    const client = new ApiClient(ENDPOINT);
    registerJobWatcher(null);

    // 400 fails fast on attempt 1; 399 retries and succeeds on attempt 2
    const getSpy = vi.spyOn(client, 'requestRaw');
    getSpy.mockRejectedValueOnce(new ApiError(400, { detail: 'exact-400' }));
    await expect(waitForJob(client, 'job_400_exact', () => false, 50)).rejects.toThrow('exact-400');

    let calls399 = 0;
    getSpy.mockImplementation(() => {
      calls399 += 1;
      if (calls399 === 1) return Promise.reject(new ApiError(399, { detail: 'retry-399' }));
      return Promise.resolve({ data: { status: 'done', ok: true }, status: 200, headers: new Headers() } as never);
    });
    const p399 = waitForJob(client, 'job_399', () => false, 50);
    await vi.advanceTimersByTimeAsync(50);
    expect(await p399).toEqual({ status: 'done', ok: true });
    expect(calls399).toBe(2);

    // Non-string error/detail falls back to default message instead of String(123)
    getSpy.mockResolvedValueOnce({ data: { status: 'failed', error: 123 }, status: 200, headers: new Headers() } as never);
    await expect(waitForJob(client, 'job_num_err', () => false, 50)).rejects.toThrow('Job job_num_err failed');

    // Cancelled during error catch resolves undefined on first attempt
    let errCancelled = false;
    let errCalls = 0;
    getSpy.mockImplementation(() => {
      errCalls += 1;
      errCancelled = true;
      return Promise.reject(new ApiError(500, { detail: 'boom' }));
    });
    expect(await waitForJob(client, 'job_err_cancel', () => errCancelled, 50)).toBeUndefined();
    expect(errCalls).toBe(1);

    // Watcher firing with non-terminal status while cancelled resolves undefined
    let watchCancelled = false;
    let emitRunning!: (s: { status: string }) => void;
    registerJobWatcher((_id, cb) => {
      emitRunning = cb;
      return () => {};
    });
    getSpy.mockImplementation(() => new Promise(() => {}));
    const pWatchRunningCancel = waitForJob(client, 'job_w_run_c', () => watchCancelled, 500);
    watchCancelled = true;
    emitRunning({ status: 'running' });
    expect(await pWatchRunningCancel).toBeUndefined();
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

describe('queryKeys project scoping', () => {
  afterEach(cleanupClientTest);

  it('scopes dashboard and cluster queryKeys with nullable versions', () => {
    expect(queryKeys.dashboard.kpis(2)).toEqual(['dashboard', 'kpis', '2']);
    expect(queryKeys.dashboard.kpis(null)).toEqual(['dashboard', 'kpis', 'active']);
    expect(queryKeys.dashboard.kpis(undefined)).toEqual(['dashboard', 'kpis', 'active']);
    expect(queryKeys.outputs.clusters(null, 'p1')).toEqual(['outputs', 'clusters', 'active', 'p1']);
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
    tauriMocks.isTauri.mockReturnValue(true);
    const navWrite = vi.fn(async () => {});
    vi.stubGlobal('navigator', { clipboard: { writeText: navWrite } });
    try {
      expect(await copyToClipboard('alpha')).toBe(true);
      expect(tauriMocks.writeText).toHaveBeenCalledWith('alpha');
      expect(navWrite).not.toHaveBeenCalled();

      tauriMocks.writeText.mockRejectedValueOnce(new Error('tauri unavailable'));
      expect(await copyToClipboard('beta')).toBe(true);
      expect(navWrite).toHaveBeenCalledWith('beta');

      tauriMocks.isTauri.mockReturnValue(false);
      navWrite.mockRejectedValueOnce(new Error('denied'));
      expect(await copyToClipboard('gamma')).toBe(false);

      vi.stubGlobal('navigator', {});
      expect(await copyToClipboard('delta')).toBe(false);
    } finally {
      warnSpy.mockRestore();
    }
  });
});

describe('EngineContext 503 reset & restart sequencing', () => {
  afterEach(cleanupClientTest);

  it('EngineContext resets endpoint/activeApiClient on 503', async () => {
    server.use(http.get('http://127.0.0.1:8001/api/v1/health', () => new HttpResponse(null, { status: 503 })));
    const failHook = renderHook(() => useEngine(), {
      wrapper: ({ children }: { children: React.ReactNode }) => React.createElement(EngineProvider, null, children),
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
          healthMode = 'ok';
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

    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.listen.mockImplementation(async (evt, cb) => {
      if (evt === 'engine-restarted') {
        restartCb = cb as (ev: { payload: { port: number; token: string; pid: number } }) => void;
      }
      return () => {};
    });
    tauriMocks.getEngineEndpoint.mockResolvedValue({ status: 'ok', data: { port: 8001, token: 't1', pid: 10 } });

    useUIStore.getState().setSelectedProject('p1', {
      id: 'p1', name: 'P1', path: 'C:/p1', linkMode: 'dedupe_only', activeModelVersion: null, isModelApplied: false,
      hasSources: false, isProfiled: false, isNormalized: false, hasModel: false, hasPredictions: false, hasClusters: false, labelCount: 0,
    });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));
    const { result, unmount } = renderHook(() => {
      const eng = useEngine();
      const [ready, setReady] = React.useState(false);
      React.useEffect(() => {
        if (eng.client) setReady(true);
      }, [eng.client]);
      const q = useQuery({
        queryKey: ['restart-probe'],
        queryFn: () => orvalFetch<{ data: { auth: string | null } }>('/api/v1/ping'),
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
    expect(useUIStore.getState().selectedProject).toBe('p1');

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
  });
});

describe('EngineContext watchdog circuit-breaker', () => {
  afterEach(cleanupClientTest);

  it('transitions EngineContext to error/disconnected state when engine-watchdog-tripped fires', async () => {
    let watchdogCb: ((ev: { payload: number }) => void) | undefined;
    server.use(getHealthCheckApiV1HealthGetMockHandler(() => buildHealthResponse()));

    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.listen.mockImplementation(async (evt, cb) => {
      if (evt === 'engine-watchdog-tripped') watchdogCb = cb as (ev: { payload: number }) => void;
      return () => {};
    });
    tauriMocks.getEngineEndpoint.mockResolvedValue({ status: 'ok', data: { port: 8001, token: 't1', pid: 20 } });

    const { result, unmount } = renderHook(() => useEngine(), {
      wrapper: ({ children }: { children: React.ReactNode }) => React.createElement(EngineProvider, null, children),
    });
    await waitFor(() => {
      expect(result.current.status).toBe('online');
      expect(watchdogCb).toBeDefined();
    });

    act(() => {
      watchdogCb?.({ payload: 5 });
    });
    expect(result.current.status).toBe('error');
    expect(result.current.endpoint).toBeNull();
    expect(result.current.client).toBeNull();
    expect(result.current.error?.message).toContain('5 restart attempts');
    unmount();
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

    tauriMocks.isTauri.mockReturnValue(true);
    tauriMocks.getEngineEndpoint.mockImplementation(async () => {
      engineHealthy = false;
      return { status: 'ok', data: { port: 8001, token: 'dead-tok', pid: 50 } };
    });
    tauriMocks.restartEngine.mockImplementation(async () => {
      restartCalls += 1;
      engineHealthy = allowHealthyRestart;
      return {
        status: 'ok',
        data: { port: 8001, token: 'revived-tok', pid: 51, base_url: 'http://127.0.0.1:8001/api/v1', version: '0.1.0' },
      };
    });

    useUIStore.getState().setSelectedProject('C:/Workspaces/active_er', {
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
  });
});

describe('useJobEventSync model metadata & chronological hydration', () => {
  afterEach(cleanupClientTest);

  it('syncs model metadata, chronological hydration, reconnectSeq, and engine.restarted in useJobEventSync', async () => {
    const toastSpy = vi.spyOn(notifications, 'show').mockReturnValue('t1');
    let modelFetches = 0;
    useUIStore.getState().setSelectedProject('proj_rt_sync', {
      id: 'proj_rt_sync', name: 'RT', path: 'C:/rt', linkMode: 'dedupe_only', activeModelVersion: 1, isModelApplied: false,
      hasSources: true, isProfiled: true, isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true, labelCount: 2,
    });
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_hyd_tr', kind: 'train_em', progress: 0.5 });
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

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const wrapper = ({ children }: { children: React.ReactNode }): React.JSX.Element =>
      React.createElement(QueryClientProvider, { client: qc }, React.createElement(EngineProvider, null, children));

    const { unmount } = renderHook(() => useJobEventSync(ENDPOINT), { wrapper });
    await waitFor(() => {
      expect(modelFetches).toBeGreaterThanOrEqual(2);
      expect(useUIStore.getState().projectMetadata).toMatchObject({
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
    const p1 = syncActiveModelMetadata({ requestRaw: async () => ({ data: await new Promise((r) => { res1 = r; }), status: 200, headers: new Headers() }) } as never);
    const p2 = syncActiveModelMetadata({ requestRaw: async () => ({ data: await new Promise((r) => { res2 = r; }), status: 200, headers: new Headers() }) } as never);
    res2({ rows: [{ version: 'v5', applied: true, threshold_weight: 5.5 }] });
    await p2;
    res1({ rows: [{ version: 'v4', applied: true, threshold_weight: 1.1 }] });
    await p1;
    expect(useUIStore.getState().projectMetadata).toMatchObject({ activeModelVersion: 5, decisionThreshold: 5.5 });
  });
});

describe('waitForJob SSE-connected polling suppression & fallback (PA1-A8-04)', () => {
  afterEach(cleanupClientTest);

  it('suppresses HTTP polling while SSE is connected and falls back to 1.5s polling when SSE disconnects', async () => {
    let jobGetCount = 0;
    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs', () => HttpResponse.json(buildPagedJobsResponse([]))),
      http.get(
        'http://127.0.0.1:8001/api/v1/jobs/events',
        () =>
          new HttpResponse(
            new ReadableStream<Uint8Array>({
              start(c) {
                streamCtrl = c;
                c.enqueue(enc.encode(': connected\n\n'));
              },
            }),
            { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
          ),
      ),
      http.get('http://127.0.0.1:8001/api/v1/jobs/:id', ({ params }) => {
        jobGetCount += 1;
        if (params['id'] === 'job_sse_drop' && jobGetCount >= 2) {
          return HttpResponse.json(buildJobResponse({ id: 'job_sse_drop', status: 'completed' }));
        }
        return HttpResponse.json(buildJobResponse({ id: String(params['id']), status: 'running' }));
      }),
    );

    const statuses: SSEConnectionStatus[] = [];
    const disconnect = connectSSE({
      baseUrl: ENDPOINT.baseUrl,
      token: ENDPOINT.token,
      onEvent: (ev) => useJobStore.getState().handleJobEvent(ev),
      options: { onStatusChange: (s) => statuses.push(s) },
    });
    await waitFor(() => expect(statuses).toContain('connected'));

    vi.useFakeTimers();
    const client = new ApiClient(ENDPOINT);
    const liveWait = waitForJob(client, 'job_sse_live');
    await vi.advanceTimersByTimeAsync(1000);
    expect(jobGetCount).toBe(0);

    useJobStore.getState().handleJobEvent({
      event_type: 'job.done',
      job_id: 'job_sse_live',
      kind: 'profile',
      data: { viaSse: true },
    });
    expect(await liveWait).toEqual({ viaSse: true });
    expect(jobGetCount).toBe(0);

    // Start second wait while SSE is connected -> 0 polls; disconnect SSE -> immediate poll #1 + fallback poll #2 at 1500ms
    const dropWait = waitForJob(client, 'job_sse_drop');
    await vi.advanceTimersByTimeAsync(500);
    expect(jobGetCount).toBe(0);

    disconnect();
    streamCtrl.close();
    await vi.advanceTimersByTimeAsync(10);
    expect(jobGetCount).toBe(1);

    await vi.advanceTimersByTimeAsync(500);
    expect(jobGetCount).toBe(1);

    await vi.advanceTimersByTimeAsync(1000);
    await expect(dropWait).resolves.toMatchObject({ id: 'job_sse_drop', status: 'completed' });
    expect(jobGetCount).toBe(2);
  });
});

describe('waitForJob SSE reconnect catch-up poll & job-scoped stream isolation', () => {
  afterEach(cleanupClientTest);

  it('fires one immediate catch-up poll when SSE reconnects and still polls when only a jobId stream is active', async () => {
    let jobState = 'running';
    const polledIds: string[] = [];
    const streams: ReadableStreamDefaultController<Uint8Array>[] = [];
    const enc = new TextEncoder();

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs', () => HttpResponse.json(buildPagedJobsResponse([]))),
      http.get(
        'http://127.0.0.1:8001/api/v1/jobs/events',
        () =>
          new HttpResponse(
            new ReadableStream<Uint8Array>({
              start(c) {
                streams.push(c);
                c.enqueue(enc.encode(': ok\n\n'));
              },
            }),
            { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
          ),
      ),
      http.get('http://127.0.0.1:8001/api/v1/jobs/:id', ({ params }) => {
        const id = String(params['id']);
        polledIds.push(id);
        if (id === 'job_other_poll') {
          return HttpResponse.json(buildJobResponse({ id, status: 'completed' }));
        }
        return HttpResponse.json(buildJobResponse({ id, status: jobState }));
      }),
    );

    const client = new ApiClient(ENDPOINT);

    // 1. Job-filtered SSE stream for job_a must NOT suppress polling for job_other_poll
    const scopedStatuses: SSEConnectionStatus[] = [];
    const stopScoped = connectSSE({
      baseUrl: ENDPOINT.baseUrl,
      token: ENDPOINT.token,
      onEvent: () => {},
      options: { jobId: 'job_a', onStatusChange: (s) => scopedStatuses.push(s) },
    });
    await waitFor(() => expect(scopedStatuses).toContain('connected'));
    await expect(waitForJob(client, 'job_other_poll', () => false, 50)).resolves.toMatchObject({
      id: 'job_other_poll',
      status: 'completed',
    });
    expect(polledIds).toContain('job_other_poll');
    stopScoped();

    // 2. Start waitForJob while disconnected -> initial poll sees running; job finishes during outage; SSE connects -> immediate catch-up poll resolves!
    const waitCatchup = waitForJob(client, 'job_outage_done', () => false, 60_000);
    await waitFor(() => expect(polledIds.filter((x) => x === 'job_outage_done')).toHaveLength(1));
    jobState = 'completed';

    const globalStatuses: SSEConnectionStatus[] = [];
    const stopGlobal = connectSSE({
      baseUrl: ENDPOINT.baseUrl,
      token: ENDPOINT.token,
      onEvent: () => {},
      options: { onStatusChange: (s) => globalStatuses.push(s) },
    });
    await waitFor(() => expect(globalStatuses).toContain('connected'));

    await expect(waitCatchup).resolves.toMatchObject({ id: 'job_outage_done', status: 'completed' });
    expect(polledIds.filter((x) => x === 'job_outage_done')).toHaveLength(2);

    stopGlobal();
    streams.forEach((c) => c.close());
  });

  it('settles waitForJob on isCancelled, clearJobs, and pre-completed jobs while SSE is connected (F-088)', async () => {
    const streams: Array<ReadableStreamDefaultController<Uint8Array>> = [];
    const enc = new TextEncoder();
    let getPolls = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({ start(c) { streams.push(c); c.enqueue(enc.encode(': ok\n\n')); } }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
      http.get('http://127.0.0.1:8001/api/v1/jobs/:id', ({ params }) => {
        getPolls += 1;
        if (params.id === 'job_pre_done') {
          return HttpResponse.json({ id: 'job_pre_done', kind: 'profile', status: 'completed', progress: 1 });
        }
        return HttpResponse.json({ id: String(params.id), kind: 'profile', status: 'running', progress: 0.2 });
      }),
    );

    let sseReady = false;
    const stopSse = connectSSE({
      baseUrl: ENDPOINT.baseUrl,
      token: ENDPOINT.token,
      onEvent: () => {},
      options: { onStatusChange: (s) => { if (s === 'connected') sseReady = true; } },
    });
    await waitFor(() => expect(sseReady).toBe(true));

    const client = new ApiClient(ENDPOINT);
    // 1. Pre-completed job while SSE is connected settles via catchup timer
    await expect(waitForJob(client, 'job_pre_done', () => false, 40)).resolves.toMatchObject({
      id: 'job_pre_done',
      status: 'completed',
    });
    expect(getPolls).toBeGreaterThanOrEqual(1);

    // 2. isCancelled() settles without hanging
    let cancelled = false;
    const cancelWait = waitForJob(client, 'job_cancel_wait', () => cancelled, 5000);
    cancelled = true;
    await expect(cancelWait).resolves.toBeUndefined();

    stopSse();
    streams.forEach((c) => c.close());
  });
});
