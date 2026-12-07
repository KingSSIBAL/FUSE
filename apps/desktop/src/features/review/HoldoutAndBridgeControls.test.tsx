import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { isTauri } from '@tauri-apps/api/core';
import { save } from '@tauri-apps/plugin-dialog';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { showToast } from '@/lib/toast';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { HoldoutRoundBanner, HoldoutSampleButton } from './HoldoutAndBridgeControls';

vi.mock('@tauri-apps/api/core', () => ({
  isTauri: vi.fn(() => false),
  invoke: vi.fn(),
}));
vi.mock('@tauri-apps/plugin-dialog', () => ({
  save: vi.fn(),
  open: vi.fn(),
}));

describe('HoldoutSampleButton: ready, queued job, size select & error paths', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_h');
    useReviewStore.getState().resetReviewStore();
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('generates holdout immediately, queues async job, and reports failures with/without jobId', async () => {
    const user = userEvent.setup();
    const onReady = vi.fn();
    const onError = vi.fn();
    vi.spyOn(showToast, 'success').mockReturnValue('t1');
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('t2');

    let callCount = 0;
    server.use(
      http.post('http://127.0.0.1:8001/api/v1/review/holdout-sample', () => {
        callCount += 1;
        if (callCount === 1) {
          return HttpResponse.json({ status: 'ready', round_id: 'r_h1', message: 'Holdout ready' });
        }
        if (callCount === 2) {
          return HttpResponse.json({ status: 'queued', job_id: 'j_h2', round: { id: 'r_h2' } });
        }
        return new HttpResponse(null, { status: 500 });
      }),
      http.get('http://127.0.0.1:8001/api/v1/jobs/j_h2', () =>
        HttpResponse.json({ id: 'j_h2', kind: 'holdout_sample', status: 'done', progress: 1, params: {}, created_at: '2026-11-01T00:00:00Z' }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/training/models', () => HttpResponse.json({ rows: [], total: 0 })),
    );

    const { rerender } = renderWithProviders(
      <HoldoutSampleButton onHoldoutReady={onReady} onError={onError} forceResample />,
    );
    await user.selectOptions(screen.getByTestId('holdout-size-select'), '50');
    await user.selectOptions(screen.getByTestId('holdout-size-select'), '100');
    await user.click(screen.getByTestId('generate-holdout-btn'));
    await waitFor(() => expect(onReady).toHaveBeenCalledWith('r_h1'));

    rerender(<HoldoutSampleButton onHoldoutReady={onReady} onError={onError} />);
    await user.click(screen.getByTestId('generate-holdout-btn'));
    await waitFor(() => expect(onReady).toHaveBeenCalledWith('r_h2'));

    await user.click(screen.getByTestId('generate-holdout-btn'));
    await waitFor(() => expect(onError).toHaveBeenCalledTimes(1));
    expect(probSpy).toHaveBeenCalled();
  });
});

describe('HoldoutRoundBanner & HoldoutWorksheetControls: export & abort paths', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_w');
    useReviewStore.getState().resetReviewStore();
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('exports worksheet in web & Tauri modes, handles cancel/error, and aborts holdout', async () => {
    const user = userEvent.setup();
    const onImport = vi.fn();
    const onAborted = vi.fn();
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('t1');
    const infoSpy = vi.spyOn(showToast, 'info').mockReturnValue('t2');
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('t3');

    let exportCount = 0;
    let abortCount = 0;
    server.use(
      http.post('http://127.0.0.1:8001/api/v1/review/rounds/:roundId/export-worksheet', () => {
        exportCount += 1;
        if (exportCount <= 2) return HttpResponse.json({ row_count: 200, path: 'C:/tmp/ws.csv' });
        return new HttpResponse(null, { status: 500 });
      }),
      http.put('http://127.0.0.1:8001/api/v1/review/rounds/:roundId/cursor', () => {
        abortCount += 1;
        return abortCount === 1 ? HttpResponse.json({ status: 'aborted' }) : new HttpResponse(null, { status: 500 });
      }),
    );

    renderWithProviders(
      <HoldoutRoundBanner roundId="r_hold_1" onImportAnnotations={onImport} onAborted={onAborted} />,
    );
    await user.click(screen.getByTestId('import-annotations-btn'));
    expect(onImport).toHaveBeenCalledTimes(1);

    await user.selectOptions(screen.getByTestId('worksheet-format-select'), 'csv');
    await user.click(screen.getByTestId('export-worksheet-btn'));
    await waitFor(() => expect(okSpy).toHaveBeenCalledWith(expect.stringContaining('200 pairs')));

    vi.mocked(isTauri).mockReturnValue(true);
    vi.mocked(save).mockResolvedValueOnce(null).mockResolvedValueOnce('C:/tmp/picked.csv').mockResolvedValueOnce('C:/tmp/err.csv');
    await user.click(screen.getByTestId('export-worksheet-btn'));
    await user.click(screen.getByTestId('export-worksheet-btn'));
    await waitFor(() => expect(exportCount).toBe(2));

    await user.click(screen.getByTestId('export-worksheet-btn'));
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('Worksheet export failed', expect.anything()));

    await user.click(screen.getByTestId('abort-holdout-btn'));
    await waitFor(() => expect(onAborted).toHaveBeenCalledTimes(1));
    expect(infoSpy).toHaveBeenCalled();

    await user.click(screen.getByTestId('abort-holdout-btn'));
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('Failed to abort holdout round', expect.anything()));
  });

  it('covers 250 band size, xlsx worksheet format, explicit currentIndex, and queued holdout job cancellation', async () => {
    const user = userEvent.setup();
    const onReady = vi.fn();
    const onError = vi.fn();
    const onAborted = vi.fn();
    server.use(
      http.post('http://127.0.0.1:8001/api/v1/review/holdout-sample', () =>
        HttpResponse.json({ status: 'queued', job_id: 'j_h_can' }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/jobs/j_h_can', () =>
        HttpResponse.json({ id: 'j_h_can', kind: 'holdout_sample', status: 'cancelled', progress: 0, error: 'Cancelled' }),
      ),
      http.put('http://127.0.0.1:8001/api/v1/review/rounds/:roundId/cursor', () =>
        HttpResponse.json({ status: 'aborted' }),
      ),
    );

    renderWithProviders(
      <>
        <HoldoutSampleButton onHoldoutReady={onReady} onError={onError} />
        <HoldoutRoundBanner roundId="r_ho_idx" currentIndex={3} onImportAnnotations={vi.fn()} onAborted={onAborted} />
      </>,
    );
    await user.selectOptions(screen.getByTestId('holdout-size-select'), '50');
    await user.selectOptions(screen.getByTestId('holdout-size-select'), '250');
    await user.click(screen.getByTestId('generate-holdout-btn'));
    await waitFor(() => expect(onError).toHaveBeenCalledTimes(1));

    await user.selectOptions(screen.getByTestId('worksheet-format-select'), 'csv');
    await user.selectOptions(screen.getByTestId('worksheet-format-select'), 'xlsx');
    await user.click(screen.getByTestId('abort-holdout-btn'));
    await waitFor(() => expect(onAborted).toHaveBeenCalledTimes(1));
  });
});
