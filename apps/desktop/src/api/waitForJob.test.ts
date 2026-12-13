import { describe, it, expect, vi, afterEach } from 'vitest';
import { waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import {
  buildJobResponse,
  getGetJobApiV1JobsJobIdGetMockHandler,
  typedProblemResponse,
} from '@/test/mswTyped';
import { ApiClient, ApiError, waitForJob, registerJobWatcher } from './client';
import { connectSSE, type SSEConnectionStatus } from './sse';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';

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

  it('handles cancellation, transient 404 retry, 4xx rejection, and overlapping poll guard', async () => {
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

  it('enforces error status, pre-poll/watcher cancellation, 400/499/500 bounds, and 10-error threshold', async () => {
    vi.useFakeTimers();
    const client = new ApiClient(ENDPOINT);

    const unsubDup = vi.fn();
    let emitDup!: (s: { status: string; error?: string | null }) => void;
    registerJobWatcher((_id, cb) => {
      emitDup = cb;
      return unsubDup;
    });
    const getSpy = vi
      .spyOn(client, 'requestRaw')
      .mockResolvedValue({ data: { status: 'running' }, status: 200, headers: new Headers() } as never);
    const pDup = waitForJob(client, 'job_dup', () => false, 1000);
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

    getSpy.mockClear();
    registerJobWatcher(null);
    expect(await waitForJob(client, 'job_pre_cancel', () => true, 100)).toBeUndefined();
    expect(getSpy).not.toHaveBeenCalled();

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

    registerJobWatcher(null);
    getSpy.mockResolvedValueOnce({
      data: { status: 'failed', detail: 'detail-only' },
      status: 200,
      headers: new Headers(),
    } as never);
    await expect(waitForJob(client, 'job_detail_err', () => false, 100)).rejects.toThrow('detail-only');
    getSpy.mockResolvedValueOnce({
      data: { status: 'cancelled', error: 'explicit-err', detail: 'ignored-detail' },
      status: 200,
      headers: new Headers(),
    } as never);
    await expect(waitForJob(client, 'job_explicit_err', () => false, 100)).rejects.toThrow('explicit-err');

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

    getSpy.mockResolvedValueOnce({ data: { status: 'failed', error: 123 }, status: 200, headers: new Headers() } as never);
    await expect(waitForJob(client, 'job_num_err', () => false, 50)).rejects.toThrow('Job job_num_err failed');

    let errCancelled = false;
    let errCalls = 0;
    getSpy.mockImplementation(() => {
      errCalls += 1;
      errCancelled = true;
      return Promise.reject(new ApiError(500, { detail: 'boom' }));
    });
    expect(await waitForJob(client, 'job_err_cancel', () => errCancelled, 50)).toBeUndefined();
    expect(errCalls).toBe(1);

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

describe('waitForJob SSE-connected polling suppression & fallback (PA1-A8-04)', () => {
  afterEach(cleanupClientTest);

  it('suppresses HTTP polling while SSE is connected and falls back to 1.5s polling on disconnect', async () => {
    let jobGetCount = 0;
    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs', () => HttpResponse.json({ rows: [], total: 0 })),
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

    const dropWait = waitForJob(client, 'job_sse_drop');
    await vi.advanceTimersByTimeAsync(500);
    expect(jobGetCount).toBe(0);

    disconnect();
    closeStreamQuietly(streamCtrl);
    await vi.advanceTimersByTimeAsync(10);
    expect(jobGetCount).toBe(1);

    await vi.advanceTimersByTimeAsync(500);
    expect(jobGetCount).toBe(1);

    await vi.advanceTimersByTimeAsync(1000);
    await expect(dropWait).resolves.toMatchObject({ id: 'job_sse_drop', status: 'completed' });
    expect(jobGetCount).toBe(2);
  });
});

function closeStreamQuietly(controller: ReadableStreamDefaultController<Uint8Array> | undefined): void {
  try {
    controller?.close();
  } catch {
    /* already closed by MSW abort */
  }
}

describe('waitForJob SSE reconnect catch-up poll & job-scoped stream isolation', () => {
  afterEach(cleanupClientTest);

  it('fires one immediate catch-up poll on SSE reconnect and polls when only jobId stream is active', async () => {
    let jobState = 'running';
    const polledIds: string[] = [];
    const streams: ReadableStreamDefaultController<Uint8Array>[] = [];
    const enc = new TextEncoder();

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs', () => HttpResponse.json({ rows: [], total: 0 })),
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
    streams.forEach(closeStreamQuietly);
  });

  it('settles waitForJob on isCancelled and pre-completed jobs while SSE is connected (F-088)', async () => {
    const streams: Array<ReadableStreamDefaultController<Uint8Array>> = [];
    const enc = new TextEncoder();
    let getPolls = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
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
      options: {
        onStatusChange: (s) => {
          if (s === 'connected') sseReady = true;
        },
      },
    });
    await waitFor(() => expect(sseReady).toBe(true));

    const client = new ApiClient(ENDPOINT);
    await expect(waitForJob(client, 'job_pre_done', () => false, 40)).resolves.toMatchObject({
      id: 'job_pre_done',
      status: 'completed',
    });
    expect(getPolls).toBeGreaterThanOrEqual(1);

    let cancelled = false;
    const cancelWait = waitForJob(client, 'job_cancel_wait', () => cancelled, 5000);
    cancelled = true;
    await expect(cancelWait).resolves.toBeUndefined();

    stopSse();
    streams.forEach(closeStreamQuietly);
  });
});
