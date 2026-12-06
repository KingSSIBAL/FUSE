import { describe, it, expect, vi, afterEach } from 'vitest';
import { waitFor } from '@testing-library/react';
import fc from 'fast-check';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import {
  connectSSE,
  fetchJobsSnapshot,
  isSSEConnected,
  parseSSEMessage,
  subscribeSSEStatus,
  type HydratedJobSnapshot,
  type JobEventEnvelope,
  type SSEConnectionStatus,
} from './sse';

const BASE = 'http://127.0.0.1:8001';
const API_BASE = 'http://127.0.0.1:8001/api/v1';

describe('parseSSEMessage', () => {
  it('returns null for empty, invalid JSON, non-object, null, array, or schema-invalid payloads', () => {
    const parseSpy = vi.spyOn(JSON, 'parse');
    expect(parseSSEMessage({ id: '1', event: 'job.step', data: '' })).toBeNull();
    expect(parseSpy).not.toHaveBeenCalled();
    parseSpy.mockRestore();

    expect(parseSSEMessage({ id: '2', event: 'job.step', data: '{not-json' })).toBeNull();
    expect(parseSSEMessage({ id: '3', event: 'job.step', data: 'null' })).toBeNull();
    expect(parseSSEMessage({ id: '4', event: 'job.step', data: '"hello"' })).toBeNull();
    expect(parseSSEMessage({ id: '5', event: 'job.step', data: '42' })).toBeNull();
    expect(parseSSEMessage({ id: '6', event: 'job.step', data: '[1,2]' })).toBeNull();
    expect(parseSSEMessage({ id: '7', event: 'message', data: '{"job_id":"j1"}' })).toBeNull();
    expect(parseSSEMessage({ id: '8', event: '', data: '{"job_id":"j1"}' })).toBeNull();
    expect(parseSSEMessage({ id: '9', event: 'job.step', data: '{"event_type":123}' })).toBeNull();
  });

  it('infers event_type from msg.event when absent, preserves explicit event_type, and coerces null optional metrics', () => {
    const inferred = parseSSEMessage({
      id: '10',
      event: 'job.progress',
      data: JSON.stringify({ job_id: 'j1', data: null, units_done: null, units_total: null }),
    });
    expect(inferred).toMatchObject({ event_type: 'job.progress', job_id: 'j1' });
    expect(inferred?.data).toBeUndefined();
    expect(inferred?.units_done).toBeUndefined();
    expect(inferred?.units_total).toBeUndefined();

    const explicit = parseSSEMessage({
      id: '11',
      event: 'other',
      data: JSON.stringify({
        event_type: 'job.done',
        job_id: 'j2',
        data: { rows: 5 },
        units_done: 10,
        units_total: 10,
      }),
    });
    expect(explicit).toMatchObject({
      event_type: 'job.done',
      job_id: 'j2',
      data: { rows: 5 },
      units_done: 10,
      units_total: 10,
    });
  });
});

describe('fetchJobsSnapshot', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('normalizes trailing slashes and /api/v1 prefix, handles auth/signal headers, and parses response shapes', async () => {
    const seenUrls: string[] = [];
    const seenAuth: Array<string | null> = [];
    const seenAccept: Array<string | null> = [];
    const sample: HydratedJobSnapshot = {
      id: 'j_1',
      kind: 'profile',
      status: 'running',
      progress: 0.5,
      created_at: '2026-01-01T00:00:00Z',
    };

    let mode: 'array' | 'rows' | 'items' | 'jobs' | 'empty_obj' | 'null_json' | 'string_json' | 'http_err' = 'array';
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs', ({ request }) => {
        seenUrls.push(request.url);
        seenAuth.push(request.headers.get('authorization'));
        seenAccept.push(request.headers.get('accept'));
        if (mode === 'http_err') return new HttpResponse(null, { status: 500 });
        if (mode === 'array') return HttpResponse.json([sample]);
        if (mode === 'rows') return HttpResponse.json({ rows: [sample] });
        if (mode === 'items') return HttpResponse.json({ items: [sample] });
        if (mode === 'jobs') return HttpResponse.json({ jobs: [sample] });
        if (mode === 'empty_obj') return HttpResponse.json({ other: [sample] });
        if (mode === 'string_json') return HttpResponse.json('not-an-object');
        return HttpResponse.json(null);
      }),
    );

    const ctrl = new AbortController();
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    expect(await fetchJobsSnapshot(`${BASE}///`, 'tok_abc', ctrl.signal)).toEqual([sample]);
    expect(fetchSpy.mock.calls[0]?.[1]?.signal).toBe(ctrl.signal);
    mode = 'rows';
    expect(await fetchJobsSnapshot(`${API_BASE}/`)).toEqual([sample]);
    expect(fetchSpy.mock.calls[1]?.[1]?.signal).toBeUndefined();
    fetchSpy.mockRestore();
    mode = 'items';
    expect(await fetchJobsSnapshot(BASE, '')).toEqual([sample]);
    mode = 'jobs';
    expect(await fetchJobsSnapshot(API_BASE, 'tok_2')).toEqual([sample]);
    mode = 'empty_obj';
    expect(await fetchJobsSnapshot(BASE)).toBeNull();
    mode = 'string_json';
    expect(await fetchJobsSnapshot(BASE)).toBeNull();
    mode = 'null_json';
    expect(await fetchJobsSnapshot(BASE)).toBeNull();
    mode = 'http_err';
    expect(await fetchJobsSnapshot(BASE)).toBeNull();

    expect(seenUrls.every((u) => u === 'http://127.0.0.1:8001/api/v1/jobs')).toBe(true);
    expect(seenAuth).toEqual(['Bearer tok_abc', null, null, 'Bearer tok_2', null, null, null, null]);
    expect(seenAccept.every((a) => a === 'application/json')).toBe(true);
  });
});

describe('connectSSE lifecycle, query params, hydration, backoff, and error handling', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('supports positional args, jobId query param, omits blank auth/Last-Event-ID, ignores invalid/heartbeat frames, and hydrates', async () => {
    const requests: Array<{ url: string; auth: string | null; cache: string | null; accept: string | null }> = [];
    const events: JobEventEnvelope[] = [];
    const hydrated: HydratedJobSnapshot[][] = [];
    const statuses: SSEConnectionStatus[] = [];

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs', () =>
        HttpResponse.json([{ id: 'j_h', kind: 'train', status: 'running', progress: 0.2, created_at: '2026-01-01T00:00:00Z' }]),
      ),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', ({ request }) => {
        requests.push({
          url: request.url,
          auth: request.headers.get('authorization'),
          cache: request.headers.get('cache-control'),
          accept: request.headers.get('accept'),
        });
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            const enc = new TextEncoder();
            controller.enqueue(enc.encode(': heartbeat\n\n'));
            controller.enqueue(enc.encode('event: job.step\ndata: invalid-json\n\n'));
            controller.enqueue(enc.encode('event: job.progress\ndata: {"job_id":"j_h","progress":0.4}\n\n'));
          },
        });
        return new HttpResponse(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
      }),
    );

    const addListenerSpy = vi.spyOn(document, 'addEventListener');
    const stop = connectSSE(`${BASE}///`, '', (ev) => events.push(ev), {
      jobId: 'job_42',
      onStatusChange: (s) => statuses.push(s),
      onJobsHydrated: (rows) => hydrated.push(rows),
    });

    await waitFor(() => {
      expect(events).toHaveLength(1);
      expect(hydrated).toHaveLength(1);
    });
    // openWhenHidden: true must not register a visibilitychange listener or abort/reconnect
    expect(addListenerSpy.mock.calls.some(([type]) => type === 'visibilitychange')).toBe(false);
    addListenerSpy.mockRestore();
    stop();

    expect(requests[0]).toEqual({
      url: 'http://127.0.0.1:8001/api/v1/jobs/events?job_id=job_42',
      auth: null,
      cache: 'no-cache',
      accept: 'text/event-stream',
    });
    expect(events[0]?.event_type).toBe('job.progress');
    expect(statuses).toEqual(['connecting', 'connected', 'disconnected']);
  });

  it('survives failed/null hydration on connect and avoids emitting after abort', async () => {
    const statuses: SSEConnectionStatus[] = [];
    const hydrated: HydratedJobSnapshot[][] = [];
    let jobsMode: 'null' | 'throw' = 'null';

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs', () => {
        if (jobsMode === 'throw') return HttpResponse.error();
        return HttpResponse.json({ unexpected: true });
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(new TextEncoder().encode(': ping\n\n'));
            },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );

    const stop1 = connectSSE(API_BASE, 'tok', () => {}, {
      onStatusChange: (s) => statuses.push(s),
      onJobsHydrated: (rows) => hydrated.push(rows),
    });
    await waitFor(() => expect(statuses).toEqual(['connecting', 'connected']));
    stop1();

    jobsMode = 'throw';
    const stop2 = connectSSE({
      baseUrl: API_BASE,
      token: 'tok',
      onEvent: () => {},
      options: {
        onStatusChange: (s) => statuses.push(s),
        onJobsHydrated: (rows) => hydrated.push(rows),
      },
    });
    await waitFor(() => expect(statuses).toEqual(['connecting', 'connected', 'disconnected', 'connecting', 'connected']));
    stop2();
    expect(hydrated).toEqual([]);
  });
});

describe('connectSSE backoff, retries, abort, and Last-Event-ID guards', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it('computes exponential backoff capped at maxDelayMs, resets retries on open, and enforces maxRetries', async () => {
    vi.useFakeTimers();
    const callTimes: number[] = [];
    const statuses: Array<{ status: SSEConnectionStatus; msg?: string | undefined }> = [];
    let attempt = 0;

    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      attempt += 1;
      callTimes.push(Date.now());
      if (attempt === 1) return new Response(null, { status: 500 });
      if (attempt === 2) return new Response(null, { status: 502 });
      if (attempt === 3) return new Response(null, { status: 503 });
      if (attempt === 4) {
        return new Response(
          new ReadableStream<Uint8Array>({
            start(controller) {
              controller.close();
            },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        );
      }
      throw 'non-error string failure' as unknown as Error;
    });

    const stop = connectSSE({
      baseUrl: API_BASE,
      token: 'tok',
      onEvent: () => {},
      options: {
        baseDelayMs: 100,
        maxDelayMs: 180,
        maxRetries: 3,
        onStatusChange: (status, err) => statuses.push({ status, msg: err?.message }),
      },
    });

    await vi.advanceTimersByTimeAsync(10);
    await vi.advanceTimersByTimeAsync(100);
    await vi.advanceTimersByTimeAsync(150);
    await vi.advanceTimersByTimeAsync(180);
    await vi.advanceTimersByTimeAsync(100 + 150 + 180 + 10);

    const deltas = callTimes.slice(1).map((t, i) => t - (callTimes[i] ?? t));
    expect(deltas).toEqual([100, 150, 180, 100, 150, 180]);
    const terminal = statuses[statuses.length - 1];
    expect(terminal?.status).toBe('error');
    expect(terminal?.msg).toBe('non-error string failure');
    expect(attempt).toBe(7);
    stop();
  });
});

describe('connectSSE default backoff, abort guard, and empty msg.id', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('uses default backoff (1000ms / 30000ms), fails immediately on maxRetries=0, and ignores errors once aborted', async () => {
    vi.useFakeTimers();
    const statuses0: SSEConnectionStatus[] = [];
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(null, { status: 500 }));
    const stop0 = connectSSE(API_BASE, 'tok', () => {}, {
      maxRetries: 0,
      onStatusChange: (s) => statuses0.push(s),
    });
    await vi.advanceTimersByTimeAsync(10);
    expect(statuses0).toEqual(['connecting', 'error']);
    stop0();

    const statusesDef: SSEConnectionStatus[] = [];
    const callTimes: number[] = [];
    let rejectPending!: (err: unknown) => void;
    let calls = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(() => {
      calls += 1;
      callTimes.push(Date.now());
      if (calls === 1) return Promise.resolve(new Response(null, { status: 500 }));
      return new Promise((_res, rej) => {
        rejectPending = rej;
      });
    });

    const stopDef = connectSSE(API_BASE, 'tok', () => {}, {
      onStatusChange: (s) => statusesDef.push(s),
    });
    await vi.advanceTimersByTimeAsync(999);
    expect(calls).toBe(1);
    expect(statusesDef).toEqual(['connecting', 'reconnecting']);

    await vi.advanceTimersByTimeAsync(1);
    expect(calls).toBe(2);
    expect((callTimes[1] ?? 0) - (callTimes[0] ?? 0)).toBe(1000);
    stopDef();
    rejectPending(new Error('late failure after abort'));
    await vi.advanceTimersByTimeAsync(10);
    expect(statusesDef).toEqual(['connecting', 'reconnecting', 'disconnected']);
  });

  it('does not set Last-Event-ID when msg.id is empty and passes auth header when token is set', async () => {
    const seenLastIds: Array<string | null> = [];
    const seenAuth: Array<string | null> = [];
    let attempts = 0;

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', ({ request }) => {
        attempts += 1;
        seenLastIds.push(request.headers.get('last-event-id'));
        seenAuth.push(request.headers.get('authorization'));
        if (attempts === 1) {
          return new HttpResponse('event: job.started\ndata: {"job_id":"j_noid"}\n\n', {
            status: 200,
            headers: { 'Content-Type': 'text/event-stream' },
          });
        }
        return new HttpResponse(null, { status: 401 });
      }),
    );

    const statuses: SSEConnectionStatus[] = [];
    const stop = connectSSE(API_BASE, 'tok_auth', () => {}, {
      baseDelayMs: 5,
      onStatusChange: (s) => statuses.push(s),
    });

    await waitFor(() => expect(statuses).toContain('error'));
    stop();
    expect(seenLastIds).toEqual([null, null]);
    expect(seenAuth).toEqual(['Bearer tok_auth', 'Bearer tok_auth']);
  });
});

function splitBytesBySizes(bytes: Uint8Array, chunkSizes: number[]): Uint8Array[] {
  const chunks: Uint8Array[] = [];
  let offset = 0;
  let idx = 0;
  while (offset < bytes.length) {
    const rawSize = chunkSizes[idx % chunkSizes.length] ?? 1;
    const size = Math.max(1, rawSize);
    chunks.push(bytes.subarray(offset, Math.min(bytes.length, offset + size)));
    offset += size;
    idx += 1;
  }
  return chunks;
}

describe('connectSSE fast-check chunk-splitting properties', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('reconstructs multi-byte UTF-8 and CRLF/LF SSE frames under arbitrary byte chunk splits', async () => {
    const utf8Tokens = ['é', '€', '—', '🚀', '日本語', 'alpha'];
    const msgArb = fc.array(
      fc.record({
        event: fc.constantFrom('job.started', 'job.progress', 'job.step', 'job.done'),
        job_id: fc.stringMatching(/^j_[a-z0-9]{1,6}$/),
        message: fc.array(fc.constantFrom(...utf8Tokens), { minLength: 1, maxLength: 6 }).map((xs) => xs.join(' ')),
        eol: fc.constantFrom('\r\n', '\n'),
      }),
      { minLength: 1, maxLength: 5 },
    );
    const chunkSizesArb = fc.array(fc.integer({ min: 1, max: 5 }), { minLength: 1, maxLength: 20 });

    await fc.assert(
      fc.asyncProperty(msgArb, chunkSizesArb, async (frames, chunkSizes) => {
        const wire = frames
          .map(
            (f, i) =>
              `id: ${i + 1}${f.eol}event: ${f.event}${f.eol}data: ${JSON.stringify({ job_id: f.job_id, message: f.message })}${f.eol}${f.eol}`,
          )
          .join('');
        const encoded = new TextEncoder().encode(wire);
        const chunks = splitBytesBySizes(encoded, chunkSizes);
        const received: JobEventEnvelope[] = [];
        let calls = 0;

        vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
          calls += 1;
          if (calls > 1) return new Response(null, { status: 401 });
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              for (const chunk of chunks) controller.enqueue(chunk);
            },
          });
          return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
        });

        const stop = connectSSE(API_BASE, 'tok', (ev) => received.push(ev), { maxRetries: 0 });
        await waitFor(() => expect(received).toHaveLength(frames.length));
        stop();

        expect(received.map((e) => ({ event: e.event_type, job_id: e.job_id, message: e.message }))).toEqual(
          frames.map((f) => ({ event: f.event, job_id: f.job_id, message: f.message })),
        );
        for (const ev of received) {
          expect(ev.message ?? '').not.toContain('\uFFFD');
        }
        vi.restoreAllMocks();
      }),
      { numRuns: 25 },
    );
  });
});

describe('connectSSE fast-check Last-Event-ID monotonicity & deduplication', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('tracks Last-Event-ID monotonically across reconnects and omits stale duplicates', async () => {
    await fc.assert(
      fc.asyncProperty(
        fc.integer({ min: 1, max: 4 }),
        fc.integer({ min: 1, max: 4 }),
        async (firstBatchCount, secondBatchCount) => {
          const seenLastIds: Array<string | null> = [];
          const receivedMessages: string[] = [];
          let attempt = 0;
          const enc = new TextEncoder();

          vi.spyOn(globalThis, 'fetch').mockImplementation(async (_input, init) => {
            attempt += 1;
            seenLastIds.push(new Headers(init?.headers).get('last-event-id'));
            if (attempt === 1) {
              const stream = new ReadableStream<Uint8Array>({
                start(controller) {
                  for (let id = 1; id <= firstBatchCount; id += 1) {
                    controller.enqueue(
                      enc.encode(`id: ${id}\nevent: job.step\ndata: ${JSON.stringify({ job_id: 'j_mono', message: `m_${id}` })}\n\n`),
                    );
                  }
                  controller.close();
                },
              });
              return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
            }
            if (attempt === 2) {
              const stream = new ReadableStream<Uint8Array>({
                start(controller) {
                  for (let id = 1; id <= firstBatchCount + secondBatchCount; id += 1) {
                    controller.enqueue(
                      enc.encode(`id: ${id}\nevent: job.step\ndata: ${JSON.stringify({ job_id: 'j_mono', message: `m_${id}` })}\n\n`),
                    );
                  }
                  controller.close();
                },
              });
              return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
            }
            return new Response(null, { status: 401 });
          });

          const statuses: SSEConnectionStatus[] = [];
          const stop = connectSSE(API_BASE, 'tok', (ev) => receivedMessages.push(String(ev.message ?? '')), {
            baseDelayMs: 1,
            maxDelayMs: 2,
            maxRetries: 2,
            onStatusChange: (s) => statuses.push(s),
          });
          await waitFor(() => expect(statuses).toContain('error'));
          stop();

          expect(seenLastIds[0]).toBeNull();
          expect(seenLastIds[1]).toBe(String(firstBatchCount));
          expect(seenLastIds[2]).toBe(String(firstBatchCount + secondBatchCount));
          const expectedMessages = Array.from({ length: firstBatchCount + secondBatchCount }, (_, idx) => `m_${idx + 1}`);
          expect(receivedMessages).toEqual(expectedMessages);
          vi.restoreAllMocks();
        },
      ),
      { numRuns: 15 },
    );
  });

  it('drops stale numeric IDs, caps Last-Event-ID floor, and resets on engine.restarted', async () => {
    const seenLastIds: Array<string | null> = [];
    const delivered: string[] = [];
    let attempt = 0;
    const enc = new TextEncoder();

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_input, init) => {
      attempt += 1;
      seenLastIds.push(new Headers(init?.headers).get('last-event-id'));
      if (attempt === 1) {
        return new Response(
          new ReadableStream<Uint8Array>({
            start(c) {
              c.enqueue(enc.encode('id: 5\nevent: job.step\ndata: {"job_id":"j1","message":"five"}\n\n'));
              c.enqueue(enc.encode('id: 3\nevent: job.step\ndata: {"job_id":"j1","message":"stale3"}\n\n'));
              c.enqueue(enc.encode('id: evt-a\nevent: job.step\ndata: {"job_id":"j1","message":"evta-1"}\n\n'));
              c.enqueue(enc.encode('id: evt-a\nevent: job.step\ndata: {"job_id":"j1","message":"evta-dup"}\n\n'));
              c.close();
            },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        );
      }
      if (attempt === 2) {
        return new Response(
          new ReadableStream<Uint8Array>({
            start(c) {
              c.enqueue(enc.encode('id: 1\nevent: engine.restarted\ndata: {"message":"restarted"}\n\n'));
              c.enqueue(enc.encode('id: 2\nevent: job.started\ndata: {"job_id":"j2","message":"fresh2"}\n\n'));
              c.close();
            },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        );
      }
      return new Response(null, { status: 401 });
    });

    const statuses: SSEConnectionStatus[] = [];
    const stop = connectSSE(API_BASE, 'tok', (ev) => delivered.push(String(ev.message ?? '')), {
      baseDelayMs: 1,
      maxDelayMs: 2,
      maxRetries: 2,
      onStatusChange: (s) => statuses.push(s),
    });
    await waitFor(() => expect(statuses).toContain('error'));
    stop();

    expect(seenLastIds[0]).toBeNull();
    expect(seenLastIds[1]).toBe('5');
    expect(seenLastIds[2]).toBe('2');
    expect(delivered).toEqual(['five', 'evta-1', 'restarted', 'fresh2']);
  });
});

describe('connectSSE global vs job-filtered connection status tracking', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('does not mark global SSE status connected for jobId-filtered streams', async () => {
    const enc = new TextEncoder();
    const openStreams: ReadableStreamDefaultController<Uint8Array>[] = [];
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/jobs/events', () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({
            start(c) {
              openStreams.push(c);
              c.enqueue(enc.encode(': ok\n\n'));
            },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );

    const observed: boolean[] = [];
    const unsub = subscribeSSEStatus((live) => observed.push(live));
    const filteredStatuses: SSEConnectionStatus[] = [];
    const stopFiltered = connectSSE(API_BASE, 'tok', () => {}, {
      jobId: 'job_only_1',
      onStatusChange: (s) => filteredStatuses.push(s),
    });

    await waitFor(() => expect(filteredStatuses).toContain('connected'));
    expect(isSSEConnected()).toBe(false);
    expect(observed).toEqual([]);

    const globalStatuses: SSEConnectionStatus[] = [];
    const stopGlobal = connectSSE(API_BASE, 'tok', () => {}, {
      onStatusChange: (s) => globalStatuses.push(s),
    });
    await waitFor(() => expect(globalStatuses).toContain('connected'));
    expect(isSSEConnected()).toBe(true);
    expect(observed).toEqual([true]);

    stopGlobal();
    stopFiltered();
    openStreams.forEach((c) => c.close());
    unsub();
    expect(isSSEConnected()).toBe(false);
    expect(observed).toEqual([true, false]);
  });

  it('guards ctrl.signal.aborted in connectSSE onopen (F-107) and resets ID tracker on engine.resync (F-063)', async () => {
    // 1. Aborting immediately before fetch/onopen completes must not leak connectedStreamCount
    let streamCtrl!: ReadableStreamDefaultController<Uint8Array>;
    let resolveResp!: (r: Response) => void;
    server.use(
      http.get(
        `${API_BASE}/jobs/events`,
        () =>
          new Promise<Response>((r) => {
            resolveResp = r;
          }),
      ),
    );
    const statuses: SSEConnectionStatus[] = [];
    const disconnect = connectSSE(API_BASE, 'tok', () => {}, {
      onStatusChange: (s) => statuses.push(s),
    });
    await waitFor(() => expect(resolveResp).toBeTypeOf('function'));
    disconnect();
    resolveResp(
      new HttpResponse(
        new ReadableStream<Uint8Array>({ start(c) { streamCtrl = c; } }),
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
      ),
    );
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(isSSEConnected()).toBe(false);
    expect(statuses).not.toContain('connected');
    try { streamCtrl?.close(); } catch { /* ignore */ }

    // 2. Clean sidecar restart sends engine.resync; tracker must accept subsequent events 1..N
    let resyncCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const seenEvents: JobEventEnvelope[] = [];
    server.use(
      http.get(`${API_BASE}/jobs/events`, () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({ start(c) { resyncCtrl = c; c.enqueue(enc.encode(': ok\n\n')); } }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );
    const stopResync = connectSSE(API_BASE, 'tok', (ev) => { seenEvents.push(ev); });
    await waitFor(() => expect(resyncCtrl).toBeDefined());
    resyncCtrl.enqueue(enc.encode('id: 10\nevent: job.progress\ndata: {"job_id":"j1","progress":0.5}\n\n'));
    resyncCtrl.enqueue(enc.encode('id: 5\nevent: job.progress\ndata: {"job_id":"j1","progress":0.2}\n\n'));
    resyncCtrl.enqueue(enc.encode('event: engine.resync\ndata: {}\n\n'));
    resyncCtrl.enqueue(enc.encode('id: 1\nevent: job.started\ndata: {"job_id":"j2"}\n\n'));
    resyncCtrl.enqueue(enc.encode('id: 2\nevent: job.done\ndata: {"job_id":"j2"}\n\n'));
    await waitFor(() => expect(seenEvents.map((e) => e.event_type)).toEqual(['job.progress', 'engine.resync', 'job.started', 'job.done']));
    stopResync();
    resyncCtrl.close();
  });
});
