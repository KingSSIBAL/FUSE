// @vitest-environment node
import { afterEach, describe, expect, it, vi } from 'vitest';
import fc from 'fast-check';
import { notifications } from '@mantine/notifications';
import { ApiError } from '@/api/client';
import { parseProblemError, showToast } from './toast';

describe('showToast remediation splitting and problem handling', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('splits inline \\nRemediation: into title and message body with 8000ms autoClose for error and warning', () => {
    const spy = vi.spyOn(notifications, 'show').mockReturnValue('toast-1');

    showToast.error('Source unreadable\nRemediation: Check file permissions.');
    expect(spy).toHaveBeenNthCalledWith(1, {
      color: 'red',
      title: 'Source unreadable',
      message: 'Remediation: Check file permissions.',
      autoClose: 8000,
    });

    showToast.warning('High memory usage\nRemediation: Reduce batch size.');
    expect(spy).toHaveBeenNthCalledWith(2, {
      color: 'orange',
      title: 'High memory usage',
      message: 'Remediation: Reduce batch size.',
      autoClose: 8000,
    });
  });

  it('preserves explicit description and default durations when no remediation is present', () => {
    const spy = vi.spyOn(notifications, 'show').mockReturnValue('toast-2');

    showToast.error('Import failed', 'Custom detail body');
    expect(spy).toHaveBeenNthCalledWith(1, {
      color: 'red',
      title: 'Import failed',
      message: 'Custom detail body',
      autoClose: 6500,
    });

    showToast.error('Plain error');
    expect(spy).toHaveBeenNthCalledWith(2, {
      color: 'red',
      title: 'Plain error',
      message: '',
      autoClose: 6500,
    });

    showToast.warning('Plain warning');
    expect(spy).toHaveBeenNthCalledWith(3, {
      color: 'orange',
      title: 'Plain warning',
      message: '',
      autoClose: 4500,
    });
  });

  it('prefers problem.detail over problem.title in showToast.problem for ApiError and plain ProblemDetails', () => {
    const spy = vi.spyOn(notifications, 'show').mockReturnValue('toast-3');

    const apiErr = new ApiError(422, {
      title: 'INVALID_IDENTIFIER',
      status: 422,
      detail: "Column 'bad col' is not valid.",
      remediation: 'Choose an alphanumeric identifier.',
    });
    showToast.problem('Failed to ingest file', apiErr);
    expect(spy).toHaveBeenNthCalledWith(1, {
      color: 'red',
      title: "Failed to ingest file: Column 'bad col' is not valid.",
      message: 'Remediation: Choose an alphanumeric identifier.',
      autoClose: 8000,
    });

    showToast.problem('Preview failed', {
      title: 'PREVIEW_FAILED',
      status: 400,
      detail: 'Corrupt Parquet footer',
      remediation: 'Re-export the Parquet file.',
    });
    expect(spy).toHaveBeenNthCalledWith(2, {
      color: 'red',
      title: 'Preview failed: Corrupt Parquet footer',
      message: 'Remediation: Re-export the Parquet file.',
      autoClose: 8000,
    });

    showToast.problem('Preview failed', {
      title: 'Disk offline',
      status: 500,
      detail: null,
    });
    expect(spy).toHaveBeenNthCalledWith(3, {
      color: 'red',
      title: 'Preview failed: Disk offline',
      message: '',
      autoClose: 6500,
    });
  });

  it('handles Error instances and unknown values in showToast.problem and parseProblemError', () => {
    const spy = vi.spyOn(notifications, 'show').mockReturnValue('toast-4');

    showToast.problem('Dialog failed:', new Error('Permission denied\nRemediation: Run as owner.'));
    expect(spy).toHaveBeenNthCalledWith(1, {
      color: 'red',
      title: 'Dialog failed: Permission denied',
      message: 'Remediation: Run as owner.',
      autoClose: 8000,
    });

    showToast.problem('Import failed', 'Unexpected string error');
    expect(spy).toHaveBeenNthCalledWith(2, {
      color: 'red',
      title: 'Import failed: Unexpected string error',
      message: '',
      autoClose: 6500,
    });

    expect(parseProblemError(null)).toEqual({ summary: 'Unexpected error' });
    expect(parseProblemError(new ApiError(503, null, 'Engine busy'))).toEqual({ summary: 'Engine busy' });
    expect(parseProblemError(new ApiError(502, { status: 502 }, ''))).toEqual({ summary: 'HTTP Error 502' });
    expect(parseProblemError(['not-a-problem'])).toEqual({ summary: 'Unexpected error' });
    expect(parseProblemError(404)).toEqual({ summary: '404' });
    expect(parseProblemError(false)).toEqual({ summary: 'false' });
    expect(parseProblemError(42n)).toEqual({ summary: '42' });
    expect(parseProblemError(new TypeError(''))).toEqual({ summary: 'TypeError' });
    expect(parseProblemError({ title: '  ', detail: '' })).toEqual({ summary: 'Unexpected error' });
  });
});

describe('showToast success, info, and job status toasts', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('covers success, info, job status toasts, explicit Remediation description, and empty problem prefix', () => {
    const spy = vi.spyOn(notifications, 'show').mockReturnValue('toast-5');
    const onClick = vi.fn();

    showToast.success('Saved');
    expect(spy).toHaveBeenNthCalledWith(1, {
      color: 'teal',
      title: 'Saved',
      message: '',
      autoClose: 4000,
    });

    showToast.info('Indexing', '2 tables queued');
    expect(spy).toHaveBeenNthCalledWith(2, {
      color: 'blue',
      title: 'Indexing',
      message: '2 tables queued',
      autoClose: 3500,
    });

    showToast.error('Write failed', 'Remediation: Free disk space.');
    expect(spy).toHaveBeenNthCalledWith(3, {
      color: 'red',
      title: 'Write failed',
      message: 'Remediation: Free disk space.',
      autoClose: 8000,
    });

    showToast.problem('', '\nRemediation: Retry now.');
    expect(spy).toHaveBeenNthCalledWith(4, {
      color: 'red',
      title: 'Remediation: Retry now.',
      message: 'Remediation: Retry now.',
      autoClose: 8000,
    });

    showToast.job('12345678', 'done', 'Job 12345678 completed successfully', onClick);
    expect(spy).toHaveBeenNthCalledWith(5, {
      id: 'job-12345678',
      onClick,
      color: 'teal',
      title: 'Task completed: Job 12345678 completed successfully',
      message: '',
      autoClose: 3000,
    });

    showToast.job('job-abcdef01', 'completed', 'Job abcdef01 completed successfully done');
    expect(spy).toHaveBeenNthCalledWith(6, {
      id: 'job-abcdef01',
      color: 'teal',
      title: 'Task completed: done',
      message: '',
      autoClose: 3000,
    });

    showToast.job('deadbeef', 'failed', 'Job deadbeef failed: OOM');
    expect(spy).toHaveBeenNthCalledWith(7, {
      id: 'job-deadbeef',
      color: 'red',
      title: 'Task failed: OOM',
      message: '',
      autoClose: 6500,
    });

    showToast.job('cafebabe', 'interrupted', 'Sidecar exited');
    expect(spy).toHaveBeenNthCalledWith(8, {
      id: 'job-cafebabe',
      color: 'orange',
      title: 'Task interrupted: Sidecar exited',
      message: '',
      autoClose: 4000,
    });

    showToast.job('feedface', 'cancelled', 'Job feedface was cancelled by user');
    expect(spy).toHaveBeenNthCalledWith(9, {
      id: 'job-feedface',
      color: 'orange',
      title: 'Task cancelled: by user',
      message: '',
      autoClose: 3500,
    });
  });
});

describe('parseProblemError fast-check invariants', () => {
  it('always produces a non-empty summary and clean remediation across arbitrary unknown values', () => {
    fc.assert(
      fc.property(
        fc.oneof(
          fc.anything(),
          fc.string(),
          fc.integer(),
          fc.boolean(),
          fc.record({
            status: fc.integer({ min: 400, max: 599 }),
            title: fc.option(fc.string({ maxLength: 40 }), { nil: undefined }),
            detail: fc.option(fc.string({ maxLength: 40 }), { nil: null }),
            remediation: fc.option(fc.string({ maxLength: 40 }), { nil: null }),
          }),
        ),
        (input) => {
          const parsed = parseProblemError(input);
          expect(typeof parsed.summary).toBe('string');
          expect(parsed.summary.trim().length).toBeGreaterThan(0);
          if (parsed.remediation !== undefined) {
            expect(parsed.remediation.trim().length).toBeGreaterThan(0);
            expect(/^Remediation:/i.test(parsed.remediation)).toBe(false);
          }
        },
      ),
      { numRuns: 150 },
    );
  });

  it('extracts inline Remediation blocks and preserves ApiError detail/title precedence', () => {
    const nonEmptyText = fc
      .stringMatching(/^[A-Za-z0-9 .,_-]{1,30}$/)
      .filter((s) => s.trim().length > 0 && !/Remediation:/i.test(s));

    fc.assert(
      fc.property(nonEmptyText, nonEmptyText, fc.integer({ min: 400, max: 599 }), (summary, rem, status) => {
        const fromStr = parseProblemError(`${summary}\nRemediation: ${rem}`);
        expect(fromStr.summary).toBe(summary.trim());
        expect(fromStr.remediation).toBe(rem.trim());

        const apiErr = new ApiError(status, {
          status,
          title: 'FALLBACK_TITLE',
          detail: summary,
          remediation: `Remediation: ${rem}`,
        });
        const fromApi = parseProblemError(apiErr);
        expect(fromApi.summary).toBe(summary.trim());
        expect(fromApi.remediation).toBe(rem.trim());
      }),
      { numRuns: 100 },
    );
  });
});
