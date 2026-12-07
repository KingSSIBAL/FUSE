import { describe, it, expect, beforeEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildSystemInfoResponse, getSystemInfoApiV1SystemInfoGetMockHandler } from '@/test/mswTyped';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { JobBar } from './JobBar';

function resetJobBarEnv(): void {
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
  server.use(
    getSystemInfoApiV1SystemInfoGetMockHandler(() =>
      buildSystemInfoResponse({ ram_total_bytes: 16_000_000_000, ram_available_bytes: 8_000_000_000 }),
    ),
  );
}

describe('JobBar status announcements, ETA formatting, drawer toggle, and job cancel', () => {
  beforeEach(resetJobBarEnv);

  it('renders idle, queued, running with ETA (<60s and >=60s), done, failed, cancelled, interrupted states', async () => {
    renderWithProviders(<JobBar />);
    expect(await screen.findByText(/RAM 50%/i)).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('status').textContent).toBe('Engine idle: No active jobs');

    act(() => {
      useJobProgressStore.setState({ activeJobId: 'j1', status: 'queued', percentage: 0, step: null, message: null });
    });
    expect(screen.getByRole('status').textContent).toBe('Job queued');

    act(() => {
      useJobProgressStore.setState({
        activeJobId: 'j1',
        status: 'running',
        percentage: 42,
        step: 'score_chunk',
        eta_s: 45,
        message: null,
      });
    });
    expect(screen.getByRole('status').textContent).toBe('Job running, step: score_chunk');
    expect(screen.getByText('42%')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('ETA 45s')).toBeInstanceOf(HTMLElement);

    act(() => {
      useJobProgressStore.setState({
        activeJobId: 'j1',
        status: 'running',
        percentage: 75,
        step: null,
        eta_s: 125,
        message: 'Scoring pairs',
      });
    });
    expect(screen.getByRole('status').textContent).toBe('Job running');
    expect(screen.getByText('ETA 2m 5s')).toBeInstanceOf(HTMLElement);

    act(() => {
      useJobProgressStore.setState({ activeJobId: 'j1', status: 'done', percentage: 100, message: null });
    });
    expect(screen.getByRole('status').textContent).toBe('Job completed successfully: Done');

    act(() => {
      useJobProgressStore.setState({ activeJobId: 'j1', status: 'failed', percentage: 0, message: 'Crash' });
    });
    expect(screen.getByRole('status').textContent).toBe('Job failed: Crash');

    act(() => {
      useJobProgressStore.setState({ activeJobId: 'j1', status: 'cancelled', percentage: 0, message: null });
    });
    expect(screen.getByRole('status').textContent).toBe('Job cancelled: Cancelled');

    act(() => {
      useJobProgressStore.setState({ activeJobId: 'j1', status: 'interrupted', percentage: 0, message: 'OOM' });
    });
    expect(screen.getByRole('status').textContent).toBe('Job interrupted: OOM');
  });

  it('toggles drawer and cancels active job (handling both success and error)', async () => {
    let shouldFail = true;
    const cancelSpy = vi.fn();
    server.use(
      http.post('*/api/v1/jobs/:id/cancel', ({ params }) => {
        cancelSpy(params.id);
        return shouldFail
          ? HttpResponse.json({ detail: 'Cannot cancel' }, { status: 400 })
          : HttpResponse.json({ status: 'cancelling' });
      }),
    );

    renderWithProviders(<JobBar />);
    await screen.findByText(/RAM 50%/i);

    fireEvent.click(screen.getByTestId('job-bar-drawer-toggle'));
    expect(useJobStore.getState().isDrawerOpen).toBe(true);
    fireEvent.click(screen.getByTestId('job-bar-drawer-toggle'));
    expect(useJobStore.getState().isDrawerOpen).toBe(false);

    act(() => {
      useJobProgressStore.getState().updateProgress({
        jobId: 'job_c1',
        status: 'running',
        progress: 0.5,
        eta_s: 0,
      });
    });

    const cancelBtn = screen.getByRole('button', { name: 'Cancel active job' }) as HTMLButtonElement;
    fireEvent.click(cancelBtn);
    await waitFor(() => {
      expect(cancelSpy).toHaveBeenCalledTimes(1);
      expect(cancelBtn.disabled).toBe(false);
    });

    shouldFail = false;
    fireEvent.click(cancelBtn);
    await waitFor(() => {
      expect(cancelSpy).toHaveBeenCalledTimes(2);
      expect(cancelBtn.disabled).toBe(false);
    });
  });
});
