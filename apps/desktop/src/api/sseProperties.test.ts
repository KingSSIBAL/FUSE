import { describe, it, expect, vi, afterEach } from 'vitest';
import { waitFor } from '@testing-library/react';
import fc from 'fast-check';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import {
  connectSSE,
  isSSEConnected,
  subscribeSSEStatus,
  type JobEventEnvelope,
  type SSEConnectionStatus,
} from './sse';

const API_BASE = 'http://127.0.0.1:8001/api/v1';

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
              `id: ${i + 1}${f.eol}event: ${f.event}${f.eol}` +
              `data: ${JSON.stringify({ job_id: f.job_id, message: f.message })}${f.eol}${f.eol}`,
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
                    const payload = JSON.stringify({ job_id: 'j_mono', message: `m_${id}` });
                    controller.enqueue(enc.encode(`id: ${id}\nevent: job.step\ndata: ${payload}\n\n`));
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
                    const payload = JSON.stringify({ job_id: 'j_mono', message: `m_${id}` });
                    controller.enqueue(enc.encode(`id: ${id}\nevent: job.step\ndata: ${payload}\n\n`));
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
          const expectedMessages = Array.from(
            { length: firstBatchCount + secondBatchCount },
            (_, idx) => `m_${idx + 1}`,
          );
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

function closeStreamQuietly(controller: ReadableStreamDefaultController<Uint8Array> | undefined): void {
  try {
    controller?.close();
  } catch {
    /* already closed by MSW abort */
  }
}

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
    openStreams.forEach(closeStreamQuietly);
    unsub();
    expect(isSSEConnected()).toBe(false);
    expect(observed).toEqual([true, false]);
  });

  it('guards ctrl.signal.aborted in connectSSE onopen (F-107) and resets ID tracker on engine.resync (F-063)', async () => {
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
        new ReadableStream<Uint8Array>({
          start(c) {
            streamCtrl = c;
          },
        }),
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
      ),
    );
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(isSSEConnected()).toBe(false);
    expect(statuses).not.toContain('connected');
    closeStreamQuietly(streamCtrl);

    let resyncCtrl!: ReadableStreamDefaultController<Uint8Array>;
    const enc = new TextEncoder();
    const seenEvents: JobEventEnvelope[] = [];
    server.use(
      http.get(`${API_BASE}/jobs/events`, () =>
        new HttpResponse(
          new ReadableStream<Uint8Array>({
            start(c) {
              resyncCtrl = c;
              c.enqueue(enc.encode(': ok\n\n'));
            },
          }),
          { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
        ),
      ),
    );
    const stopResync = connectSSE(API_BASE, 'tok', (ev) => {
      seenEvents.push(ev);
    });
    await waitFor(() => expect(resyncCtrl).toBeDefined());
    resyncCtrl.enqueue(enc.encode('id: 10\nevent: job.progress\ndata: {"job_id":"j1","progress":0.5}\n\n'));
    resyncCtrl.enqueue(enc.encode('id: 5\nevent: job.progress\ndata: {"job_id":"j1","progress":0.2}\n\n'));
    resyncCtrl.enqueue(enc.encode('event: engine.resync\ndata: {}\n\n'));
    resyncCtrl.enqueue(enc.encode('id: 1\nevent: job.started\ndata: {"job_id":"j2"}\n\n'));
    resyncCtrl.enqueue(enc.encode('id: 2\nevent: job.done\ndata: {"job_id":"j2"}\n\n'));
    await waitFor(() =>
      expect(seenEvents.map((e) => e.event_type)).toEqual(['job.progress', 'engine.resync', 'job.started', 'job.done']),
    );
    stopResync();
    closeStreamQuietly(resyncCtrl);
  });
});

function sseStreamResponse(lines: string[], ctrlOut?: ReadableStreamDefaultController<Uint8Array>[]): Response {
  const enc = new TextEncoder();
  return new Response(
    new ReadableStream<Uint8Array>({
      start(c) {
        if (ctrlOut) ctrlOut.push(c);
        for (const line of lines) c.enqueue(enc.encode(line));
        if (!ctrlOut) c.close();
      },
    }),
    { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
  );
}

describe('connectSSE ID tracker eviction, trimming & numeric boundary guards', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('evicts non-numeric IDs in FIFO order after 256 entries and clears seenSet on engine.restarted', async () => {
    const enc = new TextEncoder();
    let ctrl!: ReadableStreamDefaultController<Uint8Array>;
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(
        new ReadableStream<Uint8Array>({
          start(c) {
            ctrl = c;
            c.enqueue(enc.encode(': ok\n\n'));
          },
        }),
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
      ),
    );
    const seen: string[] = [];
    const stop = connectSSE(API_BASE, 'tok', (ev) => seen.push(String(ev.message ?? '')));
    await waitFor(() => expect(ctrl).toBeDefined());

    for (let i = 1; i <= 256; i += 1) {
      ctrl.enqueue(enc.encode(`id: tok-${i}\nevent: job.step\ndata: {"message":"m-${i}"}\n\n`));
    }
    ctrl.enqueue(enc.encode('id: tok-1\nevent: job.step\ndata: {"message":"dup-1-before-evict"}\n\n'));
    ctrl.enqueue(enc.encode('id: tok-257\nevent: job.step\ndata: {"message":"m-257"}\n\n'));
    ctrl.enqueue(enc.encode('id: tok-1\nevent: job.step\ndata: {"message":"m-1-after-evict"}\n\n'));
    ctrl.enqueue(enc.encode('event: engine.restarted\ndata: {"message":"rst"}\n\n'));
    ctrl.enqueue(enc.encode('id: tok-257\nevent: job.step\ndata: {"message":"m-257-after-rst"}\n\n'));

    await waitFor(() => expect(seen).toContain('m-257-after-rst'));
    stop();
    closeStreamQuietly(ctrl);
    expect(seen).not.toContain('dup-1-before-evict');
    expect(seen).toContain('m-1-after-evict');
    expect(seen.filter((m) => m === 'm-257-after-rst')).toHaveLength(1);
  });

  it('trims whitespace IDs, rejects leading-zero equal numeric IDs, and ignores non-decimal or unsafe integers', async () => {
    const delivered: string[] = [];
    let attempt = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      attempt += 1;
      if (attempt === 1) {
        return sseStreamResponse([
          'id: evt-t \nevent: job.step\ndata: {"message":"trim-1"}\n\n',
          'id: evt-t\nevent: job.step\ndata: {"message":"trim-dup"}\n\n',
          'id: \t\nevent: job.step\ndata: {"message":"blank-1"}\n\n',
          'id: \t\nevent: job.step\ndata: {"message":"blank-2"}\n\n',
          'id: 1e2\nevent: job.step\ndata: {"message":"sci-100"}\n\n',
          'id: 99999999999999999999\nevent: job.step\ndata: {"message":"unsafe-big"}\n\n',
          'id: 5\nevent: job.step\ndata: {"message":"five"}\n\n',
          'id: 05\nevent: job.step\ndata: {"message":"zero-five-dup"}\n\n',
          'id: 10 \nevent: job.step\ndata: {"message":"ten-space"}\n\n',
          'id: 9\nevent: job.step\ndata: {"message":"nine-stale"}\n\n',
        ]);
      }
      return new Response(null, { status: 401 });
    });

    const statuses: SSEConnectionStatus[] = [];
    const stop = connectSSE(API_BASE, 'tok', (ev) => delivered.push(String(ev.message ?? '')), {
      baseDelayMs: 1,
      maxDelayMs: 2,
      maxRetries: 1,
      onStatusChange: (s) => statuses.push(s),
    });
    await waitFor(() => expect(statuses).toContain('error'));
    stop();
    expect(delivered).toEqual(['trim-1', 'blank-1', 'blank-2', 'sci-100', 'unsafe-big', 'five', 'ten-space']);
  });
});

describe('connectSSE engine.restarted ID tracking & applyHeaderFloor boundaries', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('tracks numeric/unsafe/non-decimal IDs on engine.restarted and preserves Last-Event-ID floor rules', async () => {
    const seenLastIds: Array<string | null> = [];
    const delivered: string[] = [];
    let attempt = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_input, init) => {
      attempt += 1;
      seenLastIds.push(new Headers(init?.headers).get('last-event-id'));
      if (attempt === 1) {
        return sseStreamResponse([
          'id: 10\nevent: engine.restarted\ndata: {"message":"rst-10"}\n\n',
          'id: 10\nevent: job.step\ndata: {"message":"dup-10"}\n\n',
          'id: 8\nevent: job.step\ndata: {"message":"stale-8"}\n\n',
          'id: 3\nevent: job.step\ndata: {"message":"stale-3"}\n\n',
        ]);
      }
      if (attempt === 2) {
        return sseStreamResponse([
          'id: 1e2\nevent: engine.restarted\ndata: {"message":"rst-sci"}\n\n',
          'id: 50\nevent: job.step\ndata: {"message":"fifty-ok"}\n\n',
          'id: 99999999999999999999\nevent: engine.restarted\ndata: {"message":"rst-unsafe"}\n\n',
          'id: 005\nevent: job.step\ndata: {"message":"zero-zero-five"}\n\n',
        ]);
      }
      if (attempt === 3) {
        return sseStreamResponse([
          'id: 5\nevent: engine.resync\ndata: {"message":"resync-5"}\n\n',
          'id: 99999999999999999999\nevent: job.step\ndata: {"message":"tail-unsafe"}\n\n',
        ]);
      }
      return new Response(null, { status: 401 });
    });

    const statuses: SSEConnectionStatus[] = [];
    const stop = connectSSE(API_BASE, 'tok', (ev) => delivered.push(String(ev.message ?? '')), {
      baseDelayMs: 1,
      maxDelayMs: 2,
      maxRetries: 3,
      onStatusChange: (s) => statuses.push(s),
    });
    await waitFor(() => expect(statuses).toContain('error'));
    stop();

    expect(seenLastIds).toEqual([null, '10', '005', '99999999999999999999']);
    expect(delivered).toEqual(['rst-10', 'rst-sci', 'fifty-ok', 'rst-unsafe', 'zero-zero-five', 'resync-5', 'tail-unsafe']);
  });
});

describe('connectSSE subscriber unsubscribe, error disconnect & abort guards', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('unsubscribes status listeners, keeps global connected when 2nd stream fails, and clears on drop', async () => {
    const enc = new TextEncoder();
    const openCtrls: ReadableStreamDefaultController<Uint8Array>[] = [];
    let reqCount = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      reqCount += 1;
      if (reqCount === 1) {
        return sseStreamResponse([': live-1\n\n'], openCtrls);
      }
      if (reqCount === 2) {
        return new Response(null, { status: 500 });
      }
      return new Response(
        new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(enc.encode(': live-3\n\n'));
            c.error(new Error('mid-stream drop'));
          },
        }),
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
      );
    });

    const subA: boolean[] = [];
    const unsubA = subscribeSSEStatus((live) => subA.push(live));
    const s1Statuses: SSEConnectionStatus[] = [];
    const stop1 = connectSSE(API_BASE, 'tok', () => {}, { onStatusChange: (s) => s1Statuses.push(s) });
    await waitFor(() => expect(s1Statuses).toContain('connected'));
    expect(subA).toEqual([true]);

    const s2Statuses: SSEConnectionStatus[] = [];
    const stop2 = connectSSE(API_BASE, 'tok', () => {}, {
      maxRetries: 0,
      onStatusChange: (s) => s2Statuses.push(s),
    });
    await waitFor(() => expect(s2Statuses).toContain('error'));
    stop2();
    expect(isSSEConnected()).toBe(true);
    expect(subA).toEqual([true]);

    unsubA();
    stop1();
    openCtrls.forEach(closeStreamQuietly);
    expect(isSSEConnected()).toBe(false);
    expect(subA).toEqual([true]);

    const subB: boolean[] = [];
    const unsubB = subscribeSSEStatus((live) => subB.push(live));
    const s3Statuses: SSEConnectionStatus[] = [];
    const stop3 = connectSSE(API_BASE, 'tok', () => {}, {
      baseDelayMs: 500,
      maxRetries: 1,
      onStatusChange: (s) => s3Statuses.push(s),
    });
    await waitFor(() => expect(s3Statuses).toContain('reconnecting'));
    expect(isSSEConnected()).toBe(false);
    expect(subB).toEqual([true, false]);
    stop3();
    unsubB();
  });

  it('ignores onopen/onmessage callbacks when ctrl.signal is aborted before fetch resolves or mid-chunk', async () => {
    let resolveDelayed!: (r: Response) => void;
    vi.spyOn(globalThis, 'fetch').mockImplementationOnce(
      () =>
        new Promise((res) => {
          resolveDelayed = res;
        }),
    );
    const statuses: SSEConnectionStatus[] = [];
    const stopDelayed = connectSSE(API_BASE, 'tok', () => {}, { onStatusChange: (s) => statuses.push(s) });
    await waitFor(() => expect(resolveDelayed).toBeTypeOf('function'));
    stopDelayed();
    resolveDelayed(sseStreamResponse([': late-open\n\n']));
    await Promise.resolve();
    await Promise.resolve();
    expect(isSSEConnected()).toBe(false);
    expect(statuses).toEqual(['connecting', 'disconnected']);

    const seen: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      sseStreamResponse([
        'event: job.started\ndata: {"message":"first"}\n\n' +
          'event: job.done\ndata: {"message":"second-ignored"}\n\n',
      ]),
    );
    const stopMid = connectSSE(API_BASE, 'tok', (ev) => {
      seen.push(String(ev.message ?? ''));
      stopMid();
    });
    await waitFor(() => expect(seen).toEqual(['first']));
    await Promise.resolve();
    expect(seen).toEqual(['first']);
  });
});
