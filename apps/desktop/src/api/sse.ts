import { fetchEventSource, type EventSourceMessage } from '@microsoft/fetch-event-source';
import { z } from 'zod';

export type SSEConnectionStatus = 'disconnected' | 'connecting' | 'connected' | 'reconnecting' | 'error';

export const JobEventEnvelopeSchema = z.looseObject({
  event_type: z.string(),
  job_id: z.string().nullable().optional(),
  kind: z.string().nullable().optional(),
  progress: z.number().nullable().optional(),
  step: z.string().nullable().optional(),
  message: z.string().nullable().optional(),
  error: z.string().nullable().optional(),
  timestamp: z.string().nullable().optional(),
  // Coerce explicit null to undefined on fields stored as non-null optional in JobItemState/JobProgressPayload.
  data: z.record(z.string(), z.unknown()).nullable().transform((v) => v ?? undefined).optional(),
  units_done: z.number().nullable().transform((v) => v ?? undefined).optional(),
  units_total: z.number().nullable().transform((v) => v ?? undefined).optional(),
  eta_s: z.number().nullable().optional(),
  rows_out: z.number().nullable().optional(),
  chunk_key: z.string().nullable().optional(),
  status: z.string().nullable().optional(),
  row_count: z.number().nullable().optional(),
  duration_ms: z.number().nullable().optional(),
  params: z.record(z.string(), z.unknown()).nullable().optional(),
  interrupted_jobs: z.array(z.string()).nullable().optional(),
  available_bytes: z.number().nullable().optional(),
  threshold_bytes: z.number().nullable().optional(),
});

export type JobEventEnvelope = z.infer<typeof JobEventEnvelopeSchema>;

export interface HydratedJobSnapshot {
  id: string; kind: string; status: string; progress: number;
  eta_s?: number | null | undefined; error?: string | null | undefined;
  created_at: string; started_at?: string | null | undefined; finished_at?: string | null | undefined;
  params?: Record<string, unknown> | undefined;
}

export interface SSEClientOptions {
  baseDelayMs?: number |
  undefined;
  maxDelayMs?: number |
  undefined;
  maxRetries?: number |
  undefined;
  jobId?: string |
  undefined;
  onStatusChange?: ((status: SSEConnectionStatus, error?: Error | undefined) => void) | undefined;
  onJobsHydrated?: ((jobs: HydratedJobSnapshot[]) => void) | undefined;
}

export interface ConnectSSEConfig {
  baseUrl: string;
  token: string;
  onEvent: (e: JobEventEnvelope) => void;
  options?: SSEClientOptions |
  undefined;
}

class FatalSSEError extends Error { }

const MAX_SEEN_SSE_IDS = 256;
const NUMERIC_SSE_ID_RE = /^\d+$/;

let connectedStreamCount = 0;
const sseStatusSubscribers = new Set<(connected: boolean) => void>();

export function isSSEConnected(): boolean {
  return connectedStreamCount > 0;
}

export function subscribeSSEStatus(listener: (connected: boolean) => void): () => void {
  sseStatusSubscribers.add(listener);
  return () => {
    sseStatusSubscribers.delete(listener);
  };
}

function createSseIdTracker() {
  const seenQueue: string[] = [];
  const seenSet = new Set<string>();
  let lastNumericId: number | null = null;

  const reset = (): void => {
    seenQueue.length = 0;
    seenSet.clear();
    lastNumericId = null;
  };

  const record = (id: string): void => {
    seenSet.add(id);
    seenQueue.push(id);
    if (seenQueue.length > MAX_SEEN_SSE_IDS) {
      const evicted = seenQueue.shift();
      if (evicted !== undefined) seenSet.delete(evicted);
    }
  };

  return {
    accepts(rawId: string | undefined, eventType: string): boolean {
      const id = rawId?.trim() ?? '';
      if (eventType === 'engine.restarted' || eventType === 'engine.resync') {
        reset();
        if (id) {
          if (NUMERIC_SSE_ID_RE.test(id)) {
            const num = Number(id);
            if (Number.isSafeInteger(num)) lastNumericId = num;
          }
          record(id);
        }
        return true;
      }
      if (!id) return true;
      if (seenSet.has(id)) return false;
      if (NUMERIC_SSE_ID_RE.test(id)) {
        const num = Number(id);
        if (Number.isSafeInteger(num)) {
          if (lastNumericId !== null && num <= lastNumericId) return false;
          lastNumericId = num;
        }
      }
      record(id);
      return true;
    },
    applyHeaderFloor(init?: RequestInit): RequestInit | undefined {
      if (lastNumericId === null || !init?.headers) return init;
      const hdrs = new Headers(init.headers);
      const cur = hdrs.get('last-event-id');
      const curNum = cur && NUMERIC_SSE_ID_RE.test(cur) ? Number(cur) : null;
      if (curNum === null || curNum < lastNumericId) {
        hdrs.set('last-event-id', String(lastNumericId));
        return { ...init, headers: Object.fromEntries(hdrs.entries()) };
      }
      return init;
    },
  };
}

export function parseSSEMessage(msg: EventSourceMessage): JobEventEnvelope | null {
  if (!msg.data) return null;
  try {
    const raw: unknown = JSON.parse(msg.data);
    if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return null;
    const candidate = { ...raw } as Record<string, unknown>;
    if (!candidate['event_type'] && msg.event && msg.event !== 'message') candidate['event_type'] = msg.event;
    const parsed = JobEventEnvelopeSchema.safeParse(candidate);
    return parsed.success ? parsed.data : null;
  } catch { return null; }
}

export async function fetchJobsSnapshot(
  baseUrl: string,
  token?: string,
  signal?: AbortSignal,
): Promise<HydratedJobSnapshot[] | null> {
  const base = baseUrl.replace(/\/+$/, ''), apiRoot = base.endsWith('/api/v1') ? base : `${base}/api/v1`;
  const jr = await globalThis.fetch(`${apiRoot}/jobs`, {
    headers: token ? { Accept: 'application/json', Authorization: `Bearer ${token}` } : { Accept: 'application/json' },
    ...(signal ? { signal } : {}),
  });
  if (!jr.ok) return null;
  const d: unknown = await jr.json();
  if (Array.isArray(d)) return d as HydratedJobSnapshot[];
  if (typeof d !== 'object' || d === null) return null;
  const rec = d as Record<string, unknown>;
  const rows = rec['rows'] ?? rec['items'] ?? rec['jobs'];
  return Array.isArray(rows) ? (rows as HydratedJobSnapshot[]) : null;
}

export function connectSSE(
  baseUrlOrConfig: string | ConnectSSEConfig,
  tokenOrUndef?: string,
  onEventOrUndef?: (e: JobEventEnvelope) => void,
  optionsOrUndef?: SSEClientOptions,
): () => void {
  const cfg: ConnectSSEConfig = typeof baseUrlOrConfig === 'object'
    ? baseUrlOrConfig
    : {
      baseUrl: baseUrlOrConfig,
      token: tokenOrUndef ??
        '',
      onEvent: onEventOrUndef ??
        (() => { }),
      ...(optionsOrUndef
        ? { options: optionsOrUndef }
        : {})
    };
  const base = cfg.baseUrl.replace(/\/+$/, ''), apiRoot = base.endsWith('/api/v1') ? base : `${base}/api/v1`;
  const url = new URL(`${apiRoot}/jobs/events`);
  if (cfg.options?.jobId) url.searchParams.set('job_id', cfg.options.jobId);

  const ctrl = new AbortController();
  const headers: Record<string, string> = { Accept: 'text/event-stream', 'Cache-Control': 'no-cache' };
  if (cfg.token) headers['Authorization'] = `Bearer ${cfg.token}`;
  const idTracker = createSseIdTracker();
  let retries = 0;
  let markedConnected = false;

  const setStreamConnected = (live: boolean): void => {
    if (cfg.options?.jobId) return;
    if (live && ctrl.signal.aborted) return;
    if (live === markedConnected) return;
    markedConnected = live;
    connectedStreamCount = Math.max(0, connectedStreamCount + (live ? 1 : -1));
    const nowConnected = connectedStreamCount > 0;
    sseStatusSubscribers.forEach((fn) => fn(nowConnected));
  };

  cfg.options?.onStatusChange?.('connecting');
  void fetchEventSource(url.toString(), {
    method: 'GET', headers, signal: ctrl.signal, openWhenHidden: true,
    fetch: (input, init) => globalThis.fetch(input, idTracker.applyHeaderFloor(init)),
    async onopen(res) {
      if (ctrl.signal.aborted) return;
      if (res.status === 401 || res.status === 403) throw new FatalSSEError(`SSE HTTP Error ${res.status}`);
      if (!res.ok) throw new Error(`SSE HTTP Error ${res.status}`);
      if (ctrl.signal.aborted) return;
      retries = 0;
      setStreamConnected(true);
      cfg.options?.onStatusChange?.('connected');
      if (cfg.options?.onJobsHydrated && !ctrl.signal.aborted) {
        try {
          const rows = await fetchJobsSnapshot(apiRoot, cfg.token, ctrl.signal);
          if (rows && !ctrl.signal.aborted) cfg.options.onJobsHydrated(rows);
        } catch { /* Best-effort hydration on reconnect */ }
      }
    },
    onmessage(msg) {
      if (ctrl.signal.aborted) return;
      const ev = parseSSEMessage(msg);
      if (ev && idTracker.accepts(msg.id, ev.event_type)) cfg.onEvent(ev);
    },
    onclose() {
      setStreamConnected(false);
      if (!ctrl.signal.aborted) throw new Error('SSE stream closed unexpectedly');
    },
    onerror(err) {
      setStreamConnected(false);
      if (ctrl.signal.aborted) return;
      const error = err instanceof Error ? err : new Error(String(err));
      if (error instanceof FatalSSEError ||
        retries >= (cfg.options?.maxRetries ??
          Infinity)) {
        cfg.options?.onStatusChange?.(
          'error',
          error
        );
        throw error;
      }
      retries += 1;
      cfg.options?.onStatusChange?.('reconnecting', error);
      return Math.min(
        cfg.options?.maxDelayMs ??
        30000,
        (cfg.options?.baseDelayMs ??
          1000) * Math.pow(
            1.5,
            retries - 1
          )
      );
    },
  }).catch(() => {
    setStreamConnected(false);
  });

  return () => {
    ctrl.abort();
    setStreamConnected(false);
    cfg.options?.onStatusChange?.('disconnected');
  };
}
