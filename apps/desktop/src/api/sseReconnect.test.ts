import { describe, it, expect, vi, afterEach } from 'vitest';
import { waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { registerJobWatcher } from './client';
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

describe('SSE Last-Event-ID reconnect, EOF backoff & auth fast-fail', () => {
  afterEach(cleanupClientTest);

  it('replays Last-Event-ID on SSE reconnect and fails fast on 401/403', async () => {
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
              controller.enqueue(
                encoder.encode('id: evt-101\nevent: job.started\ndata: {"job_id":"j1","progress":0.1}\n\n'),
              );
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
