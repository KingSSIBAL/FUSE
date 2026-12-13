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
