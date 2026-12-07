import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import * as clipboardMod from '@/lib/clipboard';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore, type JobItemState } from '@/state/useJobStore';
import { JobItemCard } from './JobItemCard';

function makeJob(overrides: Partial<JobItemState> = {}): JobItemState {
  return {
    id: 'job_card_1',
    kind: 'predict',
    status: 'running',
    progress: 0.4,
    currentStep: null,
    step: null,
    message: null,
    error: null,
    eta_s: null,
    createdAt: '2026-11-01T00:00:00Z',
    startedAt: '2026-11-01T00:00:00Z',
    finishedAt: '2026-11-01T00:02:05Z',
    params: {},
    ...overrides,
  };
}

describe('JobItemCard: rendering, live progress, clipboard & cancel/resume actions', () => {
  beforeEach(() => {
    useJobStore.getState().resetJobStore();
    useJobProgressStore.getState().resetProgress();
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders live progress, ETA, custom units, rowsOut, and handles copy ID success & failure', async () => {
    const user = userEvent.setup();
    const copySpy = vi.spyOn(clipboardMod, 'copyToClipboard').mockResolvedValueOnce(true).mockResolvedValueOnce(false);
    const toastOk = vi.spyOn(showToast, 'success').mockReturnValue('t1');
    const toastErr = vi.spyOn(showToast, 'error').mockReturnValue('t2');

    useJobProgressStore.setState({
      activeJobId: 'job_live',
      percentage: 67.4,
      eta_s: 125,
      unitsDone: 50,
      unitsTotal: 100,
    });
    const job = makeJob({
      id: 'job_live',
      kind: 'custom_kind',
      status: 'running',
      currentStep: 'Scoring chunks',
      rowsOut: 2500,
      data: { unit: 'pairs' },
    });

    renderWithProviders(<JobItemCard job={job} />);
    expect(screen.getByText('custom_kind')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Step: Scoring chunks')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('67%')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('50 / 100 pairs')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('(2,500 rows)')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('~2m 05s')).toBeInstanceOf(HTMLElement);

    const copyBtn = screen.getByRole('button', { name: 'Copy job ID' });
    await user.click(copyBtn);
    await waitFor(() => expect(screen.getByText('Copied')).toBeInstanceOf(HTMLElement));
    expect(toastOk).toHaveBeenCalledWith('Job ID copied to clipboard');

    await user.click(copyBtn);
    await waitFor(() => expect(toastErr).toHaveBeenCalledWith('Failed to copy job ID to clipboard'));
    expect(copySpy).toHaveBeenCalledTimes(2);
  });

  it('handles cancel and resume API actions (success + error) and failed diagnostic JSON copy', async () => {
    const user = userEvent.setup();
    vi.spyOn(clipboardMod, 'copyToClipboard').mockResolvedValueOnce(true).mockResolvedValueOnce(false);
    const toastOk = vi.spyOn(showToast, 'success').mockReturnValue('t1');
    const toastErr = vi.spyOn(showToast, 'error').mockReturnValue('t2');
    const toastProb = vi.spyOn(showToast, 'problem').mockReturnValue('t3');

    let cancelAttempts = 0;
    let resumeAttempts = 0;
    server.use(
      http.post('http://127.0.0.1:8001/api/v1/jobs/:jobId/cancel', () => {
        cancelAttempts += 1;
        return cancelAttempts === 1 ? HttpResponse.json({ cancelled: true }) : new HttpResponse(null, { status: 500 });
      }),
      http.post('http://127.0.0.1:8001/api/v1/jobs/:jobId/resume', () => {
        resumeAttempts += 1;
        return resumeAttempts === 1 ? HttpResponse.json({ resumed: true }) : new HttpResponse(null, { status: 500 });
      }),
    );

    const queuedJob = makeJob({
      id: 'job_q',
      status: 'queued',
      progress: Number.NaN,
      startedAt: '',
      createdAt: 'not-a-date',
      finishedAt: null,
      message: '',
    });
    const { rerender } = renderWithProviders(<JobItemCard job={queuedJob} />);
    expect(screen.getByText('Processing...')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('0%')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: 'Cancel Task' }));
    await waitFor(() => expect(cancelAttempts).toBe(1));
    await user.click(screen.getByRole('button', { name: 'Cancel Task' }));
    await waitFor(() => expect(toastProb).toHaveBeenCalledWith('Failed to cancel job', expect.anything()));

    const failedJob = makeJob({
      id: 'job_f',
      status: 'failed',
      step: 'score_chunk',
      error: 'C:\\Users\\Alice\\secret.csv failed',
      message: 'Failed on chunk',
      unitsDone: 1,
      unitsTotal: 2,
    });
    rerender(<JobItemCard job={failedJob} />);
    expect(screen.getByText('1 / 2 items')).toBeInstanceOf(HTMLElement);
    const diagBtn = screen.getByRole('button', { name: 'Copy Diagnostic JSON' });
    await user.click(diagBtn);
    await waitFor(() => expect(toastOk).toHaveBeenCalledWith('Job diagnostic JSON copied to clipboard'));
    await user.click(diagBtn);
    await waitFor(() => expect(toastErr).toHaveBeenCalledWith('Failed to copy job diagnostic JSON to clipboard'));

    await user.click(screen.getByRole('button', { name: 'Resume Task' }));
    await waitFor(() => expect(resumeAttempts).toBe(1));
    await user.click(screen.getByRole('button', { name: 'Resume Task' }));
    await waitFor(() => expect(toastProb).toHaveBeenCalledWith('Failed to resume job', expect.anything()));

    rerender(<JobItemCard job={makeJob({ status: 'completed', isCancelling: true, isResuming: true })} />);
    expect(screen.getByText('Done')).toBeInstanceOf(HTMLElement);
    rerender(<JobItemCard job={makeJob({ status: 'interrupted', isResuming: true })} />);
    expect(screen.getByRole('button', { name: 'Resuming...' })).toBeInstanceOf(HTMLElement);
    rerender(<JobItemCard job={makeJob({ status: 'running', isCancelling: true })} />);
    expect(screen.getByRole('button', { name: 'Cancelling...' })).toBeInstanceOf(HTMLElement);
  });
});
