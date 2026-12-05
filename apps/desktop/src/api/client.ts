import { useMutation } from '@tanstack/react-query';
import { isSSEConnected, subscribeSSEStatus } from './sse';
import type {
  BenchmarkDatasetInfo,
  BenchmarkErrorsResponse,
  BlockingAnalyseResponse,
  BlockingRule,
  BlockingSuggestion,
  BlockingValidateResponse,
  BridgeItemResponse,
  BridgeResolveResponse,
  ChartResponse,
  ClusterDetailResponse,
  ClusterMetricsDetailResponse,
  ClusterSummaryItem,
  ComparisonCompileResponse,
  ComparisonConfig,
  ComparisonPaletteResponse,
  ComparisonTemplate,
  DashboardCurvesResponse,
  DashboardKpisResponse,
  DiagnosticsSnapshotResponse,
  EvaluationReportResponse,
  HealthResponse,
  HoldoutSampleDetailResponse,
  JobCancelResponse,
  JobResponse,
  JobResumeResponse,
  JobSubmitResponse,
  LabelImportResponse,
  LabelSetSummary,
  LabelSubmitResponse,
  LibraryCsvImportResponse,
  LoadDatasetResponse,
  MacroDefinition,
  MacroPreviewResponse,
  ModelComparisonResponse,
  ModelDeleteResponse,
  ModelPackageResponse,
  ModelVersionSummary,
  PagedResponseJobResponse,
  PagedResponseModelVersionSummary,
  PairsPreviewResponse,
  PredictStatusResponse,
  PreflightResponse,
  ProfileResponse,
  ProjectCloseResponse,
  ProjectConfigDetailResponse,
  ProjectDetailSummary,
  ProjectStagesResponse,
  ProjectStatusDetailResponse,
  QueryExecuteResponse,
  ReviewRoundDetailResponse,
  ReviewTicketResponse,
  SemanticTypesUpdateResponse,
  SourceMappingUpdateResponse,
  SourcePreviewResponse,
  SourceTruthColumnUpdateResponse,
  SourceUniqueIdUpdateResponse,
  SplinkSettingsJsonResponse,
  SynonymEntry,
  SynonymListResponse,
  SystemInfoResponse,
  TablePreviewResponse,
  TableSchemaResponse,
  TableSummary,
  WorksheetExportResponse,
} from './generated/model';

type StrictShape<T> = { [K in keyof T]: T[K] };

export interface GetPathResponseMap {
  '/health': HealthResponse;
  '/api/v1/health': HealthResponse;
  '/api/v1/system/info': SystemInfoResponse;
  '/api/v1/system/diagnostics-snapshot': DiagnosticsSnapshotResponse;
  '/api/v1/jobs': PagedResponseJobResponse;
  '/api/v1/jobs/{job_id}': JobResponse;
  '/api/v1/projects': ProjectDetailSummary[];
  '/api/v1/projects/status': ProjectStatusDetailResponse;
  '/api/v1/projects/stages': ProjectStagesResponse;
  '/api/v1/projects/config': StrictShape<ProjectConfigDetailResponse>;
  '/api/v1/projects/datasets': BenchmarkDatasetInfo[];
  '/api/v1/tables': TableSummary[];
  '/api/v1/tables/{table_name}/schema': TableSchemaResponse;
  '/api/v1/sources/{source_name}/preview': SourcePreviewResponse;
  '/api/v1/profile': ProfileResponse;
  '/api/v1/normalize/macros': MacroDefinition[];
  '/api/v1/libraries/synonyms': SynonymListResponse;
  '/api/v1/blocking/rules': BlockingRule[];
  '/api/v1/blocking/suggestions': BlockingSuggestion[];
  '/api/v1/comparisons': ComparisonConfig[];
  '/api/v1/comparisons/palette': ComparisonPaletteResponse;
  '/api/v1/comparisons/templates': Array<Omit<ComparisonTemplate, 'comparisons'> & { comparisons: Array<StrictShape<ComparisonConfig>> }>;
  '/api/v1/comparisons/settings-json': SplinkSettingsJsonResponse;
  '/api/v1/training/models': PagedResponseModelVersionSummary;
  '/api/v1/predict/status': PredictStatusResponse;
  '/api/v1/predict/pairs': PairsPreviewResponse;
  '/api/v1/charts/{kind}': ChartResponse;
  '/api/v1/review/label-sets': LabelSetSummary[];
  '/api/v1/review/rounds': ReviewRoundDetailResponse[];
  '/api/v1/review/tool-ticket': ReviewTicketResponse;
  '/api/v1/dashboard/kpis': DashboardKpisResponse;
  '/api/v1/dashboard/curves': DashboardCurvesResponse;
  '/api/v1/dashboard/cluster-metrics': ClusterMetricsDetailResponse;
  '/api/v1/dashboard/compare-models': ModelComparisonResponse;
  '/api/v1/dashboard/errors': BenchmarkErrorsResponse;
  '/api/v1/dashboard/report': EvaluationReportResponse;
  '/api/v1/outputs/model-package': StrictShape<ModelPackageResponse>;
  '/api/v1/outputs/clusters': ClusterSummaryItem[];
  '/api/v1/outputs/clusters/{cluster_id}': ClusterDetailResponse;
  '/api/v1/outputs/bridges': BridgeItemResponse[];
}

export interface PostPathResponseMap {
  '/api/v1/jobs/{job_id}/cancel': JobCancelResponse;
  '/api/v1/jobs/{job_id}/resume': JobResumeResponse;
  '/api/v1/projects/create': ProjectDetailSummary;
  '/api/v1/projects/open': ProjectDetailSummary;
  '/api/v1/projects/close': ProjectCloseResponse;
  '/api/v1/projects/datasets/{dataset_id}/load': LoadDatasetResponse;
  '/api/v1/grid/query': TablePreviewResponse;
  '/api/v1/queries/execute': QueryExecuteResponse;
  '/api/v1/sources': JobSubmitResponse;
  '/api/v1/sources/preview': SourcePreviewResponse;
  '/api/v1/profile': JobSubmitResponse;
  '/api/v1/normalize/macros/preview': MacroPreviewResponse;
  '/api/v1/normalize': JobSubmitResponse;
  '/api/v1/libraries/synonyms': SynonymEntry;
  '/api/v1/libraries/import-csv': LibraryCsvImportResponse;
  '/api/v1/blocking/validate': BlockingValidateResponse;
  '/api/v1/blocking/analyse': BlockingAnalyseResponse;
  '/api/v1/comparisons/compile': ComparisonCompileResponse;
  '/api/v1/training/run': JobSubmitResponse;
  '/api/v1/training/models/{version}/apply': ModelVersionSummary;
  '/api/v1/training/models/{version}/rollback': ModelVersionSummary;
  '/api/v1/predict/preflight': PreflightResponse;
  '/api/v1/predict': JobSubmitResponse;
  '/api/v1/predict/cluster': JobSubmitResponse;
  '/api/v1/charts/score-pair': ChartResponse;
  '/api/v1/review/label-sets': LabelSetSummary;
  '/api/v1/review/rounds': ReviewRoundDetailResponse;
  '/api/v1/review/rounds/{round_id}/retrain': JobSubmitResponse;
  '/api/v1/review/rounds/{round_id}/auto-label': ReviewRoundDetailResponse;
  '/api/v1/review/rounds/{round_id}/export-worksheet': WorksheetExportResponse;
  '/api/v1/review/holdout-sample': HoldoutSampleDetailResponse;
  '/api/v1/review/labels': LabelSubmitResponse;
  '/api/v1/review/labels/import': LabelImportResponse;
  '/api/v1/outputs/export': JobSubmitResponse;
  '/api/v1/outputs/export/excel': JobSubmitResponse;
  '/api/v1/outputs/incremental': JobSubmitResponse;
  '/api/v1/outputs/bridges/{bridge_id}/resolve': BridgeResolveResponse;
}

export interface PutPathResponseMap {
  '/api/v1/projects/settings': ProjectDetailSummary;
  '/api/v1/sources/mapping': SourceMappingUpdateResponse;
  '/api/v1/sources/unique-id': SourceUniqueIdUpdateResponse;
  '/api/v1/sources/truth-column': SourceTruthColumnUpdateResponse;
  '/api/v1/profile/semantic-types': SemanticTypesUpdateResponse;
  '/api/v1/normalize/macros': MacroDefinition[];
  '/api/v1/blocking/rules': BlockingRule[];
  '/api/v1/comparisons': ComparisonConfig[];
  '/api/v1/review/rounds/{round_id}/cursor': ReviewRoundDetailResponse;
}

export interface DeletePathResponseMap {
  '/api/v1/libraries/synonyms/{synonym_id}': undefined;
  '/api/v1/training/models/{version}': ModelDeleteResponse;
}

type GetTemplatePath =
  | `/api/v1/jobs/${string}`
  | `/api/v1/tables/${string}/schema`
  | `/api/v1/sources/${string}/preview`
  | `/api/v1/charts/${string}`
  | `/api/v1/outputs/clusters/${string}`;

type PostTemplatePath =
  | `/api/v1/jobs/${string}/cancel`
  | `/api/v1/jobs/${string}/resume`
  | `/api/v1/projects/datasets/${string}/load`
  | `/api/v1/training/models/${string}/apply`
  | `/api/v1/training/models/${string}/rollback`
  | `/api/v1/review/rounds/${string}/retrain`
  | `/api/v1/review/rounds/${string}/auto-label`
  | `/api/v1/review/rounds/${string}/export-worksheet`
  | `/api/v1/outputs/bridges/${string}/resolve`;

type PutTemplatePath = `/api/v1/review/rounds/${string}/cursor`;
type DeleteTemplatePath = `/api/v1/libraries/synonyms/${string}` | `/api/v1/training/models/${string}`;

type ResolveGetPath<P extends string> = P extends keyof GetPathResponseMap
  ? GetPathResponseMap[P]
  : P extends `/api/v1/tables/${string}/schema`
    ? TableSchemaResponse
    : P extends `/api/v1/sources/${string}/preview`
      ? SourcePreviewResponse
      : P extends `/api/v1/outputs/clusters/${string}`
        ? ClusterDetailResponse
        : P extends `/api/v1/charts/${string}`
          ? ChartResponse
          : P extends `/api/v1/jobs/${string}`
            ? JobResponse
            : Record<string, unknown>;

type ResolvePostPath<P extends string> = P extends keyof PostPathResponseMap
  ? PostPathResponseMap[P]
  : P extends `/api/v1/jobs/${string}/cancel`
    ? JobCancelResponse
    : P extends `/api/v1/jobs/${string}/resume`
      ? JobResumeResponse
      : P extends `/api/v1/projects/datasets/${string}/load`
        ? LoadDatasetResponse
        : P extends `/api/v1/training/models/${string}/apply`
          ? ModelVersionSummary
          : P extends `/api/v1/training/models/${string}/rollback`
            ? ModelVersionSummary
            : P extends `/api/v1/review/rounds/${string}/retrain`
              ? JobSubmitResponse
              : P extends `/api/v1/review/rounds/${string}/auto-label`
                ? ReviewRoundDetailResponse
                : P extends `/api/v1/review/rounds/${string}/export-worksheet`
                  ? WorksheetExportResponse
                  : P extends `/api/v1/outputs/bridges/${string}/resolve`
                    ? BridgeResolveResponse
                    : Record<string, unknown>;

type ResolvePutPath<P extends string> = P extends keyof PutPathResponseMap
  ? PutPathResponseMap[P]
  : P extends `/api/v1/review/rounds/${string}/cursor`
    ? ReviewRoundDetailResponse
    : Record<string, unknown>;

type ResolveDeletePath<P extends string> = P extends keyof DeletePathResponseMap
  ? DeletePathResponseMap[P]
  : P extends `/api/v1/training/models/${string}`
    ? ModelDeleteResponse
    : P extends `/api/v1/libraries/synonyms/${string}`
      ? undefined
      : undefined;

type ResolveQueryResponse<M extends string, P extends string> = Lowercase<M> extends 'get'
  ? ResolveGetPath<P>
  : Lowercase<M> extends 'post'
    ? ResolvePostPath<P>
    : Lowercase<M> extends 'put'
      ? ResolvePutPath<P>
      : Lowercase<M> extends 'delete'
        ? ResolveDeletePath<P>
        : Record<string, unknown>;

export interface ApiGetFn {
  <P extends keyof GetPathResponseMap | GetTemplatePath>(
    path: P,
    params?: RequestOptions['params'],
    options?: Omit<RequestOptions, 'method' | 'params'>,
  ): Promise<ResolveGetPath<P>>;
  <T = unknown>(
    path: string,
    params?: RequestOptions['params'],
    options?: Omit<RequestOptions, 'method' | 'params'>,
  ): Promise<T>;
}

export interface ApiPostFn {
  <P extends keyof PostPathResponseMap | PostTemplatePath>(
    path: P,
    body?: unknown,
    params?: RequestOptions['params'],
  ): Promise<ResolvePostPath<P>>;
  <T = unknown>(path: string, body?: unknown, params?: RequestOptions['params']): Promise<T>;
}

export interface ApiPutFn {
  <P extends keyof PutPathResponseMap | PutTemplatePath>(
    path: P,
    body?: unknown,
    params?: RequestOptions['params'],
  ): Promise<ResolvePutPath<P>>;
  <T = unknown>(path: string, body?: unknown, params?: RequestOptions['params']): Promise<T>;
}

export interface ApiDelFn {
  <P extends keyof DeletePathResponseMap | DeleteTemplatePath>(
    path: P,
    params?: RequestOptions['params'],
  ): Promise<ResolveDeletePath<P>>;
  <T = void>(path: string, params?: RequestOptions['params']): Promise<T>;
}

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
  public remediation?: string | undefined;
  public requestId?: string | undefined;
  public jobId?: string | undefined;

  constructor(public status: number, public problem: ProblemDetails | null, message?: string) {
    const remediation = problem?.remediation;
    const baseMessage = message || problem?.title || problem?.detail || `HTTP Error ${status}`;
    super(remediation ? `${baseMessage}\nRemediation: ${remediation}` : baseMessage);
    this.name = 'ApiError';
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
}

let activeClient: ApiClient | null = null;
export function setActiveApiClient(client: ApiClient | null): void {
  activeClient = client;
}

type JobStateSnap = { status?: string | undefined; error?: string | null | undefined; data?: Record<string, unknown> | undefined };
let watchJobStores: ((jobId: string, onUpdate: (snap: JobStateSnap) => void) => () => void) | null = null;
export function registerJobWatcher(fn: ((jobId: string, onUpdate: (snap: JobStateSnap) => void) => () => void) | null): void {
  watchJobStores = fn;
}

const DISCONNECTED_POLL_FALLBACK_MS = 1500;

export function waitForJob(client: ApiClient, jobId: string, isCancelled: () => boolean = () => false, pollMs?: number): Promise<Record<string, unknown> | undefined> {
  const TERM = new Set(['done', 'completed', 'failed', 'cancelled', 'interrupted']);
  const intervalMs = pollMs ?? DISCONNECTED_POLL_FALLBACK_MS;
  return new Promise((resolve, reject) => {
    let settled = false, inFlight = false, rerunAfterFlight = false, errors = 0, timer: ReturnType<typeof setInterval> | null = null, unsub: (() => void) | null = null, unsubSse: (() => void) | null = null;
    const stopPolling = () => { if (timer) { clearInterval(timer); timer = null; } };
    const done = (fn: () => void) => { if (settled) return; settled = true; stopPolling(); unsubSse?.(); unsub?.(); fn(); };
    const check = (status?: string, err?: string | null, data?: Record<string, unknown>) => {
      if (isCancelled()) { done(() => resolve(undefined)); return; }
      const st = status?.toLowerCase();
      if (!st || !TERM.has(st)) return;
      if (st === 'done' || st === 'completed') done(() => resolve(data));
      else done(() => reject(Object.assign(new Error(err || `Job ${jobId} ${st}`), { status: st })));
    };
    const unsubFn = watchJobStores?.(jobId, (s) => check(s.status, s.error, s.data)) ?? null;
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
      void client.get<Record<string, unknown>>(`/api/v1/jobs/${encodeURIComponent(jobId)}`)
        .then((r) => { errors = 0; check(typeof r?.status === 'string' ? r.status : undefined, typeof (r?.error ?? r?.detail) === 'string' ? String(r?.error ?? r?.detail) : null, r); })
        .catch((err: unknown) => {
          if (settled) return;
          if (isCancelled()) { done(() => resolve(undefined)); return; }
          if (err instanceof ApiError && err.status >= 400 && err.status < 500 && err.status !== 404) { done(() => reject(new Error(err.problem?.detail || err.message))); return; }
          if (++errors >= 10) done(() => reject(new Error(err instanceof ApiError ? (err.problem?.detail || err.message) : `Engine unreachable after ${errors} polling attempts for job ${jobId}`)));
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
      timer = setInterval(() => { poll(); }, intervalMs);
      poll();
    };
    if (unsub !== null) {
      unsubSse = subscribeSSEStatus((connected) => {
        if (connected) {
          stopPolling();
          poll(true);
        } else {
          startPolling();
        }
      });
    }
    if (unsub === null || !isSSEConnected()) {
      startPolling();
    }
  });
}

export async function orvalFetch<T>(url: string, options?: RequestInit): Promise<T> {
  if (!activeClient) throw new Error('Engine client not initialized');
  return (await activeClient.requestRaw<unknown>(url, options)) as unknown as T;
}

async function parseErrorResponse(response: Response): Promise<never> {
  let problem: ProblemDetails | null = null;
  try {
    if ((response.headers.get('content-type') || '').includes('json')) problem = (await response.json()) as ProblemDetails;
  } catch { /* non-JSON error body */ }
  throw new ApiError(response.status, problem, problem ? undefined : response.statusText || `HTTP Error ${response.status}`);
}

interface QueryOptionsParams {
  params?: { path?: Record<string, string | number>; query?: Record<string, string | number | boolean | undefined | null> };
  headers?: HeadersInit;
  body?: unknown;
  data?: unknown;
}

function resolvePathTemplate(path: string, pathParams?: Record<string, string | number>): string {
  let resolved = path;
  for (const [k, v] of Object.entries(pathParams ?? {})) resolved = resolved.replace(`{${k}}`, encodeURIComponent(String(v)));
  return resolved;
}

export class ApiClient {
  public baseUrl: string;
  public token: string;
  public readonly query = {
    queryOptions: <M extends string, P extends string>(method: M, path: P, init?: QueryOptionsParams) => {
      type TOut = ResolveQueryResponse<M, P>;
      const headers = new Headers(init?.headers);
      const skipAuth = headers.get('x-fuse-skip-auth') === '1';
      headers.delete('x-fuse-skip-auth');
      return {
        queryKey: [method, path, init] as const,
        queryFn: ({ signal }: { signal: AbortSignal; [key: string]: unknown }) =>
          this.request<TOut>(resolvePathTemplate(path, init?.params?.path), {
            method: method.toUpperCase(),
            ...(init?.params?.query ? { params: init.params.query } : {}),
            headers,
            skipAuth,
            signal,
          }),
      };
    },
    useMutation: <M extends string, P extends string>(method: M, path: P) =>
      useMutation({
        mutationFn: (vars?: QueryOptionsParams) => {
          const rawBody = vars?.body !== undefined ? vars.body : vars?.data;
          const body = rawBody !== undefined ? (typeof rawBody === 'string' ? rawBody : JSON.stringify(rawBody)) : undefined;
          return this.request<ResolveQueryResponse<M, P>>(resolvePathTemplate(path, vars?.params?.path), {
            method: method.toUpperCase(),
            ...(vars?.params?.query ? { params: vars.params.query } : {}),
            ...(vars?.headers ? { headers: vars.headers } : {}),
            ...(body !== undefined ? { body } : {}),
          });
        },
      }),
  };

  constructor(public endpoint: EngineEndpoint) {
    this.baseUrl = endpoint.baseUrl.replace(/\/+$/, '');
    this.token = endpoint.token;
  }

  public buildUrl(path: string, params?: Record<string, string | number | boolean | undefined | null>): string {
    const clean = path.startsWith('/') ? path : `/${path}`;
    let target = this.baseUrl.endsWith('/api/v1') && clean.startsWith('/api/v1') ? clean.slice('/api/v1'.length) || '/' : clean;
    if (!target.startsWith('/')) target = `/${target}`;
    const url = new URL(`${this.baseUrl}${target}`);
    for (const [k, v] of Object.entries(params ?? {})) if (v !== undefined && v !== null) url.searchParams.set(k, String(v));
    return url.toString();
  }

  // eslint-disable-next-line @typescript-eslint/no-unnecessary-type-parameters
  public async requestRaw<T>(
    path: string,
    options: RequestOptions = {},
  ): Promise<{ data: T; status: number; headers: Headers }> {
    const { skipAuth = false, params, headers: customHeaders, ...fetchInit } = options;
    const headers = new Headers(customHeaders);
    if (!headers.has('Accept')) headers.set('Accept', 'application/json');
    if (!skipAuth && this.token && !headers.has('Authorization')) headers.set('Authorization', `Bearer ${this.token}`);
    if (fetchInit.body && typeof fetchInit.body === 'string' && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json');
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

  public async request<T>(path: string, options: RequestOptions = {}): Promise<T> {
    return (await this.requestRaw<T>(path, options)).data;
  }

  public get: ApiGetFn = <T = unknown>(
    path: string,
    params?: RequestOptions['params'],
    options?: Omit<RequestOptions, 'method' | 'params'>,
  ): Promise<T> =>
    this.request<T>(path, { ...options, method: 'GET', ...(params ? { params } : {}) });

  public post: ApiPostFn = <T = unknown>(
    path: string,
    body?: unknown,
    params?: RequestOptions['params'],
  ): Promise<T> =>
    this.request<T>(path, { method: 'POST', ...(body !== undefined ? { body: JSON.stringify(body) } : {}), ...(params ? { params } : {}) });

  public put: ApiPutFn = <T = unknown>(
    path: string,
    body?: unknown,
    params?: RequestOptions['params'],
  ): Promise<T> =>
    this.request<T>(path, { method: 'PUT', ...(body !== undefined ? { body: JSON.stringify(body) } : {}), ...(params ? { params } : {}) });

  public del: ApiDelFn = <T = void>(
    path: string,
    params?: RequestOptions['params'],
  ): Promise<T> =>
    this.request<T>(path, { method: 'DELETE', ...(params ? { params } : {}) });
}

export function createApiClient(endpoint: EngineEndpoint): ApiClient {
  const client = new ApiClient(endpoint);
  setActiveApiClient(client);
  return client;
}

export const idleOpenapiQuery = new ApiClient({ port: 0, token: '', baseUrl: 'http://127.0.0.1:0' }).query;

export function withQueryKey<TData, TKey extends readonly unknown[]>(
  queryKey: TKey,
  opts: { queryFn: (ctx: never) => TData | Promise<TData> },
): { queryKey: TKey; queryFn: (ctx: { signal: AbortSignal }) => TData | Promise<TData> } {
  return { queryKey, queryFn: ({ signal }) => opts.queryFn({ signal } as never) };
}
