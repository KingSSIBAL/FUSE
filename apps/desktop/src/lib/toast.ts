import { notifications } from '@mantine/notifications';
import { isApiError, type ProblemDetails } from '@/api/client';

const REMEDIATION_RE = /\r?\nRemediation:\s*([\s\S]*)$/;
const REMEDIATION_DURATION_MS = 8000;

export interface ParsedProblemError {
  summary: string;
  remediation?: string | undefined;
}

const cleanRemediation = (raw: string): string | undefined => {
  const cleaned = raw.trim().replace(/^Remediation:\s*/i, '').trim();
  return cleaned || undefined;
};

const splitInlineRemediation = (message: string): { title: string; body?: string } => {
  const match = REMEDIATION_RE.exec(message);
  if (!match) return { title: message };
  const title = message.slice(0, match.index).trim() || message;
  const rem = cleanRemediation(match[1] ?? '');
  return rem ? { title, body: `Remediation: ${rem}` } : { title };
};

const isProblemDetails = (val: unknown): val is ProblemDetails =>
  typeof val === 'object'
  && val !== null
  && !Array.isArray(val)
  && ('detail' in val || 'title' in val || 'remediation' in val || 'code' in val || 'status' in val);

const pickNonEmpty = (...values: Array<unknown>): string | undefined => {
  for (const val of values) {
    if (typeof val === 'string') {
      const trimmed = val.trim();
      if (trimmed) return trimmed;
    }
  }
  return undefined;
};

/** Extract a human-readable summary (preferring `detail` over `title`) and optional remediation from any error. */
export function parseProblemError(err: unknown): ParsedProblemError {
  if (isApiError(err)) {
    const inline = splitInlineRemediation(err.message);
    const summary = pickNonEmpty(
      err.problem?.detail,
      err.problem?.title,
      inline.title
    ) ||
      `HTTP Error ${String(err.status)}`;
    const rem = cleanRemediation(pickNonEmpty(err.remediation, err.problem?.remediation, inline.body) ?? '');
    return rem ? { summary, remediation: rem } : { summary };
  }
  if (!(err instanceof Error) && isProblemDetails(err)) {
    const summary = pickNonEmpty(err.detail, err.title) || 'Unexpected error';
    const rem = cleanRemediation(pickNonEmpty(err.remediation) ?? '');
    return rem ? { summary, remediation: rem } : { summary };
  }
  const raw = err instanceof Error
    ? (err.message ||
      err.name)
    : typeof err === 'string'
      ? err
      : typeof err === 'number' ||
        typeof err === 'boolean' ||
        typeof err === 'bigint'
        ? String(err)
        : '';
  const { title, body } = splitInlineRemediation(raw);
  const summary = title.trim() || 'Unexpected error';
  const rem = body ? cleanRemediation(body) : undefined;
  return rem ? { summary, remediation: rem } : { summary };
}

const emit = (
  color: string,
  title: string,
  description?: string,
  duration = 4000,
  id?: string,
  onClick?: () => void
): string =>
  notifications.show({
    ...(id
      ? { id }
      : {}),
    ...(onClick
      ? { onClick }
      : {}),
    color,
    title,
    message: description ??
      '',
    autoClose: duration
  });

const emitWithRemediation = (color: string, defaultDuration: number, message: string, description?: string): string => {
  if (description === undefined) {
    const { title, body } = splitInlineRemediation(message);
    return emit(color, title, body, body ? REMEDIATION_DURATION_MS : defaultDuration);
  }
  const hasRemediation = /^Remediation:/i.test(description.trim());
  return emit(color, message, description, hasRemediation ? REMEDIATION_DURATION_MS : defaultDuration);
};

const stripJobPrefix = (msg: string): string =>
  msg.replace(/^Job\s+[0-9a-f-]{8,}\s+(?:completed successfully|failed:\s*|was cancelled\s*)/i, '').trim() || msg;

export const showToast = {
  success: (message: string) => emit('teal', message, undefined, 4000),
  error: (message: string, description?: string) => emitWithRemediation('red', 6500, message, description),
  warning: (message: string, description?: string) => emitWithRemediation('orange', 4500, message, description),
  info: (message: string, description?: string) => emit('blue', message, description, 3500),
  problem: (prefix: string, err: unknown): string => {
    const { summary, remediation } = parseProblemError(err);
    const cleanPrefix = prefix.trim().replace(/:\s*$/, '');
    const title = cleanPrefix ? `${cleanPrefix}: ${summary}` : summary;
    return remediation ? showToast.error(title, `Remediation: ${remediation}`) : showToast.error(title);
  },
  job: (
    jobId: string,
    status: 'done' |
      'completed' |
      'failed' |
      'cancelled' |
      'interrupted',
    message: string,
    onClick?: () => void
  ) => {
    const toastId = jobId.startsWith('job-') ? jobId : `job-${jobId}`, clean = stripJobPrefix(message);
    if (status === 'done' ||
      status === 'completed')
      return emit(
        'teal',
        `Task completed: ${clean}`,
        undefined,
        3000,
        toastId,
        onClick
      );
    if (status === 'failed') return emit('red', `Task failed: ${clean}`, undefined, 6500, toastId, onClick);
    if (status === 'interrupted')
      return emit(
        'orange',
        `Task interrupted: ${clean}`,
        undefined,
        4000,
        toastId,
        onClick
      );
    return emit('orange', `Task cancelled: ${clean}`, undefined, 3500, toastId, onClick);
  },
};
