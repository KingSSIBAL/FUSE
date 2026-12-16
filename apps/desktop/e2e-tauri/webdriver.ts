/**
 * Zero-dependency W3C WebDriver HTTP client for Tauri WebView2 (`tauri-driver` + `msedgedriver`).
 * Uses Node's built-in `fetch` and erasable TypeScript syntax so it runs directly on Node 24+.
 */

export const W3C_ELEMENT_KEY = 'element-6066-11e4-a52e-4f735466cecf';

export type LocatorStrategy =
  | 'css selector'
  | 'link text'
  | 'partial link text'
  | 'tag name'
  | 'xpath';

export interface WebDriverClientOptions {
  baseUrl: string;
  defaultTimeoutMs?: number | undefined;
}

export interface WebDriverSessionOptions {
  application: string;
  args?: readonly string[] | undefined;
  timeoutMs?: number | undefined;
}

export interface WebDriverStatus {
  ready: boolean;
  message?: string | undefined;
}

export interface PollOptions {
  timeoutMs?: number | undefined;
  intervalMs?: number | undefined;
  description?: string | undefined;
}

export class WebDriverError extends Error {
  readonly status: number;
  readonly wdError: string;
  readonly wdMessage: string;

  constructor(status: number, wdError: string, wdMessage: string) {
    super(`WebDriver HTTP ${String(status)} [${wdError}]: ${wdMessage}`);
    this.name = 'WebDriverError';
    this.status = status;
    this.wdError = wdError;
    this.wdMessage = wdMessage;
  }
}

export class WebDriverTransportError extends Error {
  readonly method: string;
  readonly endpointPath: string;
  readonly url: string;
  readonly timeoutMs: number;
  readonly elapsedMs: number;
  readonly timedOut: boolean;

  constructor(
    method: string,
    endpointPath: string,
    url: string,
    timeoutMs: number,
    elapsedMs: number,
    cause: unknown,
  ) {
    const causeName = cause instanceof Error ? cause.name : typeof cause;
    const causeMessage = cause instanceof Error ? cause.message : String(cause);
    const timedOut = causeName === 'TimeoutError' || causeName === 'AbortError';
    const reason = timedOut ? `timed out after ${String(timeoutMs)}ms` : `transport failure after ${String(elapsedMs)}ms`;
    super(
      `WebDriver ${method} ${endpointPath} ${reason} (url=${url}, elapsed=${String(elapsedMs)}ms, cause=${causeName}: ${causeMessage})`,
      { cause },
    );
    this.name = 'WebDriverTransportError';
    this.method = method;
    this.endpointPath = endpointPath;
    this.url = url;
    this.timeoutMs = timeoutMs;
    this.elapsedMs = elapsedMs;
    this.timedOut = timedOut;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function extractSessionId(raw: unknown): string {
  if (isRecord(raw)) {
    if (isRecord(raw['value']) && typeof raw['value']['sessionId'] === 'string' && raw['value']['sessionId'].length > 0) {
      return raw['value']['sessionId'];
    }
    if (typeof raw['sessionId'] === 'string' && raw['sessionId'].length > 0) {
      return raw['sessionId'];
    }
  }
  throw new WebDriverError(500, 'invalid session response', 'W3C POST /session did not return a sessionId');
}

export function extractElementId(raw: unknown): string {
  if (isRecord(raw)) {
    const w3cId = raw[W3C_ELEMENT_KEY];
    if (typeof w3cId === 'string' && w3cId.length > 0) {
      return w3cId;
    }
    const legacyId = raw['ELEMENT'];
    if (typeof legacyId === 'string' && legacyId.length > 0) {
      return legacyId;
    }
  }
  throw new WebDriverError(500, 'invalid element response', 'W3C element lookup did not return an element identifier');
}

export function delay(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

export async function pollUntil<T>(
  probe: () => Promise<T>,
  predicate: (value: T) => boolean,
  options: PollOptions = {},
): Promise<T> {
  const timeoutMs = options.timeoutMs ?? 15_000;
  const intervalMs = options.intervalMs ?? 100;
  const description = options.description ?? 'condition';
  const deadline = Date.now() + timeoutMs;
  let lastError: unknown;
  let lastValue: T | undefined;
  let hasValue = false;

  while (Date.now() <= deadline) {
    try {
      const val = await probe();
      lastValue = val;
      hasValue = true;
      if (predicate(val)) {
        return val;
      }
    } catch (err) {
      lastError = err;
    }
    const remaining = deadline - Date.now();
    if (remaining <= 0) {
      break;
    }
    await delay(Math.min(intervalMs, remaining));
  }

  const detail = hasValue
    ? `last value=${JSON.stringify(lastValue)}`
    : lastError instanceof Error
      ? `last error=${lastError.message}`
      : 'no response received';
  throw new Error(`Timed out after ${String(timeoutMs)}ms waiting for ${description} (${detail})`);
}

export class WebDriverClient {
  readonly baseUrl: string;
  readonly defaultTimeoutMs: number;

  constructor(options: WebDriverClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, '');
    this.defaultTimeoutMs = options.defaultTimeoutMs ?? 30_000;
  }

  private async request(
    method: 'GET' | 'POST' | 'DELETE',
    endpointPath: string,
    body?: Record<string, unknown>,
    timeoutMs?: number,
  ): Promise<unknown> {
    const url = `${this.baseUrl}${endpointPath}`;
    const effectiveTimeoutMs = timeoutMs ?? this.defaultTimeoutMs;
    const startedAt = Date.now();
    const init: RequestInit = {
      method,
      headers: body !== undefined ? { 'Content-Type': 'application/json' } : {},
      signal: AbortSignal.timeout(effectiveTimeoutMs),
    };
    if (body !== undefined) {
      init.body = JSON.stringify(body);
    }

    let res: Response;
    let rawText: string;
    try {
      res = await fetch(url, init);
      rawText = await res.text();
    } catch (err) {
      throw new WebDriverTransportError(method, endpointPath, url, effectiveTimeoutMs, Date.now() - startedAt, err);
    }
    let parsed: unknown = null;
    if (rawText.length > 0) {
      try {
        parsed = JSON.parse(rawText) as unknown;
      } catch {
        parsed = rawText;
      }
    }

    if (!res.ok) {
      const errObj = isRecord(parsed) && isRecord(parsed['value']) ? parsed['value'] : isRecord(parsed) ? parsed : null;
      const wdError = typeof errObj?.['error'] === 'string' ? errObj['error'] : 'webdriver error';
      const wdMessage =
        typeof errObj?.['message'] === 'string'
          ? errObj['message']
          : typeof parsed === 'string' && parsed.length > 0
            ? parsed
            : res.statusText || 'Request failed';
      throw new WebDriverError(res.status, wdError, wdMessage);
    }

    return parsed;
  }

  async getStatus(timeoutMs = 2_000): Promise<WebDriverStatus> {
    const payload = await this.request('GET', '/status', undefined, timeoutMs);
    const value = isRecord(payload) && isRecord(payload['value']) ? payload['value'] : payload;
    const ready = isRecord(value) && value['ready'] === true;
    const message = isRecord(value) && typeof value['message'] === 'string' ? value['message'] : undefined;
    return message !== undefined ? { ready, message } : { ready };
  }

  async waitForReady(timeoutMs = 15_000, intervalMs = 150): Promise<void> {
    await pollUntil(() => this.getStatus(2_000), (st) => st.ready, {
      timeoutMs,
      intervalMs,
      description: `tauri-driver readiness at ${this.baseUrl}/status`,
    });
  }

  async createSession(options: WebDriverSessionOptions): Promise<string> {
    const tauriOptions: Record<string, unknown> = { application: options.application };
    if (options.args !== undefined && options.args.length > 0) {
      tauriOptions['args'] = [...options.args];
    }
    const payload = await this.request(
      'POST',
      '/session',
      {
        capabilities: {
          alwaysMatch: {
            'tauri:options': tauriOptions,
          },
        },
      },
      options.timeoutMs ?? 60_000,
    );
    return extractSessionId(payload);
  }

  async deleteSession(sessionId: string, timeoutMs = 10_000): Promise<void> {
    await this.request('DELETE', `/session/${encodeURIComponent(sessionId)}`, undefined, timeoutMs);
  }

  async closeWindow(sessionId: string, timeoutMs = 15_000): Promise<void> {
    await this.request('DELETE', `/session/${encodeURIComponent(sessionId)}/window`, undefined, timeoutMs);
  }

  async getUrl(sessionId: string, timeoutMs?: number): Promise<string> {
    const payload = await this.request('GET', `/session/${encodeURIComponent(sessionId)}/url`, undefined, timeoutMs);
    if (isRecord(payload) && typeof payload['value'] === 'string') {
      return payload['value'];
    }
    throw new WebDriverError(500, 'invalid url response', 'W3C GET /url did not return a string value');
  }

  async getTitle(sessionId: string, timeoutMs?: number): Promise<string> {
    const payload = await this.request('GET', `/session/${encodeURIComponent(sessionId)}/title`, undefined, timeoutMs);
    if (isRecord(payload) && typeof payload['value'] === 'string') {
      return payload['value'];
    }
    throw new WebDriverError(500, 'invalid title response', 'W3C GET /title did not return a string value');
  }

  async findElement(
    sessionId: string,
    using: LocatorStrategy,
    value: string,
    timeoutMs?: number,
  ): Promise<string> {
    const payload = await this.request(
      'POST',
      `/session/${encodeURIComponent(sessionId)}/element`,
      { using, value },
      timeoutMs,
    );
    const inner = isRecord(payload) ? payload['value'] : payload;
    return extractElementId(inner);
  }

  async click(sessionId: string, elementId: string, timeoutMs?: number): Promise<void> {
    await this.request(
      'POST',
      `/session/${encodeURIComponent(sessionId)}/element/${encodeURIComponent(elementId)}/click`,
      {},
      timeoutMs,
    );
  }

  async sendKeys(sessionId: string, elementId: string, text: string, timeoutMs?: number): Promise<void> {
    await this.request(
      'POST',
      `/session/${encodeURIComponent(sessionId)}/element/${encodeURIComponent(elementId)}/value`,
      { text, value: Array.from(text) },
      timeoutMs,
    );
  }

  async executeScript<T>(
    sessionId: string,
    script: string,
    args: readonly unknown[] = [],
    timeoutMs?: number,
  ): Promise<T> {
    const payload = await this.request(
      'POST',
      `/session/${encodeURIComponent(sessionId)}/execute/sync`,
      { script, args: [...args] },
      timeoutMs,
    );
    return (isRecord(payload) ? payload['value'] : payload) as T;
  }

  async executeAsyncScript<T>(
    sessionId: string,
    script: string,
    args: readonly unknown[] = [],
    timeoutMs = 30_000,
  ): Promise<T> {
    const payload = await this.request(
      'POST',
      `/session/${encodeURIComponent(sessionId)}/execute/async`,
      { script, args: [...args] },
      timeoutMs,
    );
    return (isRecord(payload) ? payload['value'] : payload) as T;
  }
}
