import { isSSEConnected, subscribeSSEStatus } from './sse';

export interface EngineEndpoint {
  port: number;
  token: string;
  baseUrl: string;
  pid?: number | undefined;
  version?: string | undefined;
}

export interface ProblemDetails {
  type?: string | undefined;
  title?: string | undefined;
  status?: number | undefined;
  detail?: string | null | undefined;
  instance?: string | null | undefined;
  remediation?: string | undefined;
  code?: string | undefined;
  request_id?: string | null | undefined;
  job_id?: string | null | undefined;
  context?: Record<string, unknown> | undefined;
  [key: string]: unknown;
}

export class ApiError extends Error {
  public code?: string | undefined;
  public remediation?: string | undefined;
  public requestId?: string | undefined;
  public jobId?: string | undefined;

  constructor(public status: number, public problem: ProblemDetails | null, message?: string) {
    const remediation = problem?.remediation;
    const title = typeof problem?.title === 'string' ? problem.title.trim() : '';
    const detail = typeof problem?.detail === 'string' ? problem.detail.trim() : '';
    const problemMessage = title && detail && detail !== title ? `${title}: ${detail}` : title || detail;
    const baseMessage = message || problemMessage || `HTTP Error ${status}`;
    super(remediation ? `${baseMessage}\nRemediation: ${remediation}` : baseMessage);
    this.name = 'ApiError';
    this.code = typeof problem?.code === 'string' ? problem.code : undefined;
    this.remediation = remediation;
    this.requestId = typeof problem?.request_id === 'string' ? problem.request_id : undefined;
    this.jobId = typeof problem?.job_id === 'string' ? problem.job_id : undefined;
  }
}

export function isApiError(err: unknown): err is ApiError {
  return err instanceof ApiError;
}

export interface RequestOptions extends RequestInit {
  skipAuth?: boolean | undefined;
  params?: Record<string, string | number | boolean | undefined | null> | undefined;
  client?: ApiClient | undefined;
}

let activeClient: ApiClient | null = null;
export function setActiveApiClient(client: ApiClient | null): void {
  activeClient = client;
}

type JobStateSnap = {
  status?: string |
  undefined;
  error?: string |
  null |
  undefined;
  data?: Record<string, unknown> |
  undefined;
  cleared?: boolean |
  undefined
};
let watchJobStores: ((jobId: string, onUpdate: (snap: JobStateSnap) => void) => () => void) | null = null;
export function registerJobWatcher(fn: ((jobId: string, onUpdate: (snap: JobStateSnap) => void) => () => void) |
  null): void {
  watchJobStores = fn;
}

const DISCONNECTED_POLL_FALLBACK_MS = 1500;
const CANCEL_CHECK_INTERVAL_MS = 100;

export function waitForJob(
  client: ApiClient,
  jobId: string,
  isCancelled: () => boolean = () => false,
  pollMs?: number
): Promise<Record<string, unknown> |
  undefined> {
  const TERM = new Set(['done', 'completed', 'failed', 'cancelled', 'interrupted']);
  const intervalMs = pollMs ?? DISCONNECTED_POLL_FALLBACK_MS;
  return new Promise((resolve, reject) => {
    let settled = false, inFlight = false, rerunAfterFlight = false, errors = 0;
    let timer: ReturnType<typeof setInterval> | null = null;
    let cancelTimer: ReturnType<typeof setInterval> | null = null;
    let sseCatchupTimer: ReturnType<typeof setTimeout> | null = null;
    let unsub: (() => void) | null = null, unsubSse: (() => void) | null = null;
    const stopPolling = () => { if (timer) { clearInterval(timer); timer = null; } };
    const stopCatchup = () => { if (sseCatchupTimer) { clearTimeout(sseCatchupTimer); sseCatchupTimer = null; } };
    const done = (fn: () => void) => {
      if (settled) return;
      settled = true;
      stopPolling();
      stopCatchup();
      if (cancelTimer) { clearInterval(cancelTimer); cancelTimer = null; }
      unsubSse?.();
      unsub?.();
      fn();
    };
    const check = (status?: string, err?: string | null, data?: Record<string, unknown>, cleared?: boolean) => {
      if (isCancelled() || cleared) { done(() => resolve(undefined)); return; }
      const st = status?.toLowerCase();
      if (!st || !TERM.has(st)) return;
      if (st === 'done' || st === 'completed') done(() => resolve(data));
      else done(() => reject(Object.assign(new Error(err || `Job ${jobId} ${st}`), { status: st })));
    };
    const unsubFn = watchJobStores?.(jobId, (s) => check(s.status, s.error, s.data, s.cleared)) ?? null;
    if (settled) {
      unsubFn?.();
      return;
    }
    if (isCancelled()) {
      unsubFn?.();
      resolve(undefined);
      return;
    }
    unsub = unsubFn;
    const poll = (ensureFresh = false) => {
      if (settled) return;
      if (isCancelled()) { done(() => resolve(undefined)); return; }
      if (inFlight) {
        if (ensureFresh) rerunAfterFlight = true;
        return;
      }
      inFlight = true;
      void client.requestRaw<Record<string, unknown>>(`/api/v1/jobs/${encodeURIComponent(jobId)}`, { method: 'GET' })
        .then(({ data: r }) => {
          errors = 0;
          check(
            typeof r?.status === 'string'
              ? r.status
              : undefined,
            typeof (r?.error ??
              r?.detail) === 'string'
              ? String(r?.error ??
                r?.detail)
              : null,
            r
          );
        })
        .catch((err: unknown) => {
          if (settled) return;
          if (isCancelled()) { done(() => resolve(undefined)); return; }
          if (err instanceof ApiError &&
            err.status >= 400 &&
            err.status < 500 &&
            err.status !== 404) {
            done(() => reject(new Error(err.problem?.detail ||
              err.message)));
            return;
          }
          if (++errors >= 10)
            done(() => reject(new Error(err instanceof ApiError
              ? (err.problem?.detail ||
                err.message)
              : `Engine unreachable after ${errors} polling attempts for job ${jobId}`)));
        })
        .finally(() => {
          inFlight = false;
          if (rerunAfterFlight && !settled) {
            rerunAfterFlight = false;
            poll();
          }
        });
    };
    const startPolling = () => {
      if (settled || timer !== null) return;
      stopCatchup();
      timer = setInterval(() => { poll(); }, intervalMs);
      poll();
    };
    const scheduleSseCatchup = () => {
      if (settled || sseCatchupTimer !== null || timer !== null) return;
      sseCatchupTimer = setTimeout(() => {
        sseCatchupTimer = null;
        if (!settled && timer === null) poll();
      }, intervalMs);
    };
    cancelTimer = setInterval(() => {
      if (isCancelled()) done(() => resolve(undefined));
    }, Math.min(intervalMs, CANCEL_CHECK_INTERVAL_MS));
    if (unsub !== null) {
      unsubSse = subscribeSSEStatus((connected) => {
        if (connected) {
          stopPolling();
          stopCatchup();
          poll(true);
        } else {
          startPolling();
        }
      });
    }
    if (unsub === null || !isSSEConnected()) {
      startPolling();
    } else {
      scheduleSseCatchup();
    }
  });
}

export async function orvalFetch<T>(url: string, options?: RequestOptions): Promise<T> {
  const target = options?.client ?? activeClient;
  if (!target) throw new Error('Engine client not initialized');
  return (await target.requestRaw<unknown>(url, options)) as unknown as T;
}

type UnwrappedData<R extends { status: number; data: unknown }> =
  Extract<R, { status: 200 | 201 | 202 | 204 }> extends never
  ? R['data']
  : Extract<R, { status: 200 | 201 | 202 | 204 }>['data'];

export function unwrap<R extends { status: number; data: unknown }>(resp: R): UnwrappedData<R> {
  // eslint-disable-next-line @typescript-eslint/no-unnecessary-type-assertion
  return resp.data as UnwrappedData<R>;
}

async function parseErrorResponse(response: Response): Promise<never> {
  let problem: ProblemDetails | null = null;
  try {
    if ((response.headers.get('content-type') ||
      '').includes('json'))
      problem = (await response.json()) as ProblemDetails;
  } catch { /* non-JSON error body */ }
  throw new ApiError(
    response.status,
    problem,
    problem
      ? undefined
      : response.statusText ||
      `HTTP Error ${response.status}`
  );
}

export class ApiClient {
  public baseUrl: string;
  public token: string;

  constructor(public endpoint: EngineEndpoint) {
    this.baseUrl = endpoint.baseUrl.replace(/\/+$/, '');
    this.token = endpoint.token;
  }

  public buildUrl(path: string, params?: Record<string, string | number | boolean | undefined | null>): string {
    const clean = path.startsWith('/') ? path : `/${path}`;
    let target = this.baseUrl.endsWith('/api/v1') &&
      clean.startsWith('/api/v1')
      ? clean.slice('/api/v1'.length) ||
      '/'
      : clean;
    if (!target.startsWith('/')) target = `/${target}`;
    const url = new URL(`${this.baseUrl}${target}`);
    for (const [k, v] of Object.entries(params ??
      {}))
      if (v !== undefined &&
        v !== null)
        url.searchParams.set(
          k,
          String(v)
        );
    return url.toString();
  }

  // eslint-disable-next-line @typescript-eslint/no-unnecessary-type-parameters
  public async requestRaw<T>(
    path: string,
    options: RequestOptions = {},
  ): Promise<{ data: T; status: number; headers: Headers }> {
    const { skipAuth = false, params, headers: customHeaders, ...rest } = options;
    const fetchInit: RequestInit = { ...rest };
    delete (fetchInit as RequestOptions).client;
    const headers = new Headers(customHeaders);
    if (!headers.has('Accept')) headers.set('Accept', 'application/json');
    if (!skipAuth && this.token && !headers.has('Authorization')) headers.set('Authorization', `Bearer ${this.token}`);
    if (fetchInit.body &&
      typeof fetchInit.body === 'string' &&
      !headers.has('Content-Type'))
      headers.set(
        'Content-Type',
        'application/json'
      );
    const response = await globalThis.fetch(this.buildUrl(path, params), { ...fetchInit, headers });
    if (!response.ok) return parseErrorResponse(response);
    const { status, headers: resHeaders } = response;
    if (status === 204 || status === 205 || resHeaders.get('content-length') === '0') {
      return { data: undefined as unknown as T, status, headers: resHeaders };
    }
    const contentType = (resHeaders.get('content-type') ?? '').toLowerCase();
    if (contentType.startsWith('text/') || contentType.startsWith('application/csv')) {
      return { data: (await response.text()) as unknown as T, status, headers: resHeaders };
    }
    if (typeof response.text === 'function' && !contentType.includes('json')) {
      const rawText = await response.text();
      if (!rawText) return { data: undefined as unknown as T, status, headers: resHeaders };
      const parsed: unknown = JSON.parse(rawText);
      return { data: parsed as T, status, headers: resHeaders };
    }
    const parsed: unknown = await response.json();
    return { data: parsed as T, status, headers: resHeaders };
  }
}

export function createApiClient(endpoint: EngineEndpoint): ApiClient {
  const client = new ApiClient(endpoint);
  setActiveApiClient(client);
  return client;
}
