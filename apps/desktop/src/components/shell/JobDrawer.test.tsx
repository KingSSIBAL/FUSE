import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { showToast } from '@/lib/toast';
import { useJobStore, type JobItemState } from '@/state/useJobStore';
import { JobDrawer } from './JobDrawer';

function makeJob(overrides: Partial<JobItemState> & Pick<JobItemState, 'id' | 'kind' | 'status'>): JobItemState {
  return {
    progress: 0,
    currentStep: null,
    step: null,
    message: null,
    error: null,
    eta_s: null,
    createdAt: '2026-12-13T00:00:00Z',
    startedAt: null,
    finishedAt: null,
    ...overrides,
  };
}

describe('JobDrawer cancel-all, clear-failed, low-memory alert, and filter controls', () => {
  beforeEach(() => {
    useJobStore.getState().resetJobStore();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('returns null when closed, dismisses low-memory banner, filters, clears failed jobs, and handles cancel-all success & partial failure', async () => {
    const infoSpy = vi.spyOn(showToast, 'info').mockReturnValue('i');
    const warnSpy = vi.spyOn(showToast, 'warning').mockReturnValue('w');

    const { container } = renderWithProviders(<JobDrawer />);
    expect(container.querySelector('[aria-label="Background Tasks Drawer"]')).toBeNull();

    let failSecond = false;
    server.use(
      http.post('*/api/v1/jobs/:id/cancel', ({ params }) => {
        if (failSecond && params.id === 'j_run_2') {
          return HttpResponse.json({ detail: 'cannot cancel' }, { status: 500 });
        }
        return HttpResponse.json({ status: 'cancelling' });
      }),
    );

    act(() => {
      useJobStore.setState({
        isDrawerOpen: true,
        isLowMemory: true,
        activeJobId: 'j_fail',
        selectedJobId: 'j_fail',
        activeJobIds: ['j_run_1'],
        recentJobIds: ['j_fail'],
        jobs: {
          j_run_1: makeJob({ id: 'j_run_1', kind: 'train', status: 'running', progress: 0.4 }),
          j_fail: makeJob({ id: 'j_fail', kind: 'predict', status: 'failed', error: 'boom' }),
        },
      });
    });

    // Low-memory banner dismiss
    fireEvent.click(await screen.findByRole('button', { name: 'Dismiss low host memory alert' }));
    expect(useJobStore.getState().isLowMemory).toBe(false);

    // Filter switching
    fireEvent.click(screen.getByRole('button', { name: 'failed' }));
    expect(useJobStore.getState().activeFilter).toBe('failed');
    fireEvent.click(screen.getByRole('button', { name: 'all' }));

    // Cancel All (1 active job -> singular toast)
    const cancelAllBtn = screen.getByRole('button', { name: 'Cancel all active jobs' });
    await waitFor(() => expect((cancelAllBtn as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(cancelAllBtn);
    await waitFor(() => expect(infoSpy).toHaveBeenCalledWith('Cancellation requested for 1 active job.'));

    // Partial failure with 2 active jobs -> warning toast
    failSecond = true;
    act(() => {
      useJobStore.setState((s) => ({
        activeJobIds: ['j_run_1', 'j_run_2'],
        jobs: {
          ...s.jobs,
          j_run_2: makeJob({ id: 'j_run_2', kind: 'cluster', status: 'queued' }),
        },
      }));
    });
    fireEvent.click(cancelAllBtn);
    await waitFor(() => expect(warnSpy).toHaveBeenCalledWith('Failed to cancel 1 of 2 active jobs.'));

    // Clear Failed removes j_fail and resets activeJobId/selectedJobId
    fireEvent.click(screen.getByRole('button', { name: 'Clear failed and cancelled jobs' }));
    expect(useJobStore.getState().jobs['j_fail']).toBeUndefined();
    expect(useJobStore.getState().activeJobId).toBeNull();
    expect(useJobStore.getState().selectedJobId).toBeNull();

    // Close drawer
    fireEvent.click(screen.getByRole('button', { name: 'Close background tasks drawer' }));
    expect(useJobStore.getState().isDrawerOpen).toBe(false);
  });
});
