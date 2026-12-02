import { afterEach, describe, expect, it, vi } from 'vitest';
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
  });
});
