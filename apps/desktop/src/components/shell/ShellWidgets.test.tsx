import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, cleanup, fireEvent, renderHook, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { buildSystemInfoResponse, getSystemInfoApiV1SystemInfoGetMockHandler } from '@/test/mswTyped';
import { renderWithProviders, TEST_ENDPOINT } from '@/test/utils';
import { ApiClient } from '@/api/client';
import { commands } from '@/bindings';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { STAGE_HOTKEYS, useGlobalHotkeys } from '@/hooks/useGlobalHotkeys';
import { IntroDialog } from '@/components/onboarding/IntroDialog';
import { CommandPalette } from './CommandPalette';
import { JobDrawer } from './JobDrawer';
import { JobBar } from './JobBar';
import { PipelineVisualizer } from '@/components/pipeline/PipelineVisualizer';
import * as clipboardMod from '@/lib/clipboard';
import { exportSupportBundle } from '@/lib/diagnosticsBundle';
import { showToast } from '@/lib/toast';

const { isTauriSpy, saveDialogSpy } = vi.hoisted(() => ({
  isTauriSpy: vi.fn(() => false),
  saveDialogSpy: vi.fn<() => Promise<string | null>>(async () => null),
}));
vi.mock('@tauri-apps/api/core', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@tauri-apps/api/core')>()),
  isTauri: isTauriSpy,
}));
vi.mock('@tauri-apps/plugin-dialog', () => ({ save: saveDialogSpy }));

function resetWidgetsEnv(): void {
  isTauriSpy.mockReturnValue(false);
  localStorage.removeItem('fuse_intro_completed');
  localStorage.removeItem('fuse_reviewer_name');
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  server.use(getSystemInfoApiV1SystemInfoGetMockHandler(() => buildSystemInfoResponse()));
}

async function cleanupWidgetsEnv(): Promise<void> {
  vi.restoreAllMocks();
  cleanup();
  await act(async () => {});
}

describe('JobDrawer & JobBar controls, ETA formatting & concurrency', () => {
  beforeEach(resetWidgetsEnv);
  afterEach(cleanupWidgetsEnv);

  it('dispatches cancel and resume requests for running and interrupted jobs in JobDrawer', async () => {
    const user = userEvent.setup();
    const EngineContext = await import('@/context/EngineContext');
    vi.spyOn(EngineContext, 'useEngine').mockReturnValue({
      status: 'online',
      endpoint: TEST_ENDPOINT,
      client: new ApiClient(TEST_ENDPOINT),
      error: null,
      retryConnect: vi.fn(),
      isTauriMode: false,
    });
    const actions: string[] = [];
    server.use(
      http.post('*/api/v1/jobs/:id/:action', ({ params }) => {
        actions.push(`${String(params.id)}:${String(params.action)}`);
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    useJobStore.getState().hydrateJobs([
      { id: 'job_run_1', kind: 'predict', status: 'running', progress: 0.45, created_at: '2026-11-01T00:00:00Z' },
      { id: 'job_int_2', kind: 'cluster', status: 'interrupted', progress: 0.2, created_at: '2026-11-01T00:01:00Z' },
    ]);
    useJobStore.getState().setDrawerOpen(true);

    renderWithProviders(<JobDrawer />);

    await user.click(await screen.findByRole('button', { name: /Cancel Task/i }));
    await user.click(screen.getByRole('button', { name: /Resume Task/i }));

    await waitFor(() => {
      expect(actions).toEqual(['job_run_1:cancel', 'job_int_2:resume']);
    });
  });
});

describe('JobDrawer batch ergonomics (Cancel All & Clear Failed)', () => {
  beforeEach(resetWidgetsEnv);
  afterEach(cleanupWidgetsEnv);

  it('JobDrawer supports Cancel All for active jobs and Clear Failed for failed/cancelled jobs', async () => {
    const user = userEvent.setup();
    const EngineContext = await import('@/context/EngineContext');
    vi.spyOn(EngineContext, 'useEngine').mockReturnValue({
      status: 'online',
      endpoint: TEST_ENDPOINT,
      client: new ApiClient(TEST_ENDPOINT),
      error: null,
      retryConnect: vi.fn(),
      isTauriMode: false,
    });
    const cancelled: string[] = [];
    server.use(
      http.post('*/api/v1/jobs/:id/cancel', ({ params }) => {
        cancelled.push(String(params.id));
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    useJobStore.getState().hydrateJobs([
      { id: 'job_a1', kind: 'predict', status: 'running', progress: 0.4, created_at: '2026-11-01T00:00:00Z' },
      { id: 'job_a2', kind: 'cluster', status: 'queued', progress: 0, created_at: '2026-11-01T00:01:00Z' },
      { id: 'job_f1', kind: 'train', status: 'failed', progress: 0.2, error: 'OOM', created_at: '2026-11-01T00:02:00Z' },
      { id: 'job_c1', kind: 'export', status: 'cancelled', progress: 0.1, created_at: '2026-11-01T00:03:00Z' },
      { id: 'job_d1', kind: 'profile', status: 'completed', progress: 1, created_at: '2026-11-01T00:04:00Z' },
    ]);
    useJobStore.getState().setDrawerOpen(true);

    const { container } = renderWithProviders(<JobDrawer />);
    await user.click(await screen.findByRole('button', { name: 'Cancel all active jobs' }));
    await waitFor(() => expect(cancelled.sort()).toEqual(['job_a1', 'job_a2']));

    await user.click(screen.getByRole('button', { name: 'Clear failed and cancelled jobs' }));
    const remainingIds = Object.keys(useJobStore.getState().jobs);
    expect(remainingIds).not.toContain('job_f1');
    expect(remainingIds).not.toContain('job_c1');
    expect(remainingIds).toContain('job_d1');
    expect(await axe(container)).toHaveNoViolations();
  });

  it('JobBar disables cancel button during cancellation and toggles drawer with aria-expanded', async () => {
    const EngineContext = await import('@/context/EngineContext');
    vi.spyOn(EngineContext, 'useEngine').mockReturnValue({
      status: 'online',
      endpoint: TEST_ENDPOINT,
      client: new ApiClient(TEST_ENDPOINT),
      error: null,
      retryConnect: vi.fn(),
      isTauriMode: false,
    });
    let cancelCalls = 0;
    let resolveCancel: () => void = () => {};
    const cancelPromise = new Promise<void>((resolve) => {
      resolveCancel = resolve;
    });
    server.use(
      http.post('*/api/v1/jobs/:id/cancel', async () => {
        cancelCalls += 1;
        await cancelPromise;
        return HttpResponse.json({ status: 'ok' });
      }),
    );
    useJobProgressStore.getState().updateProgress({
      jobId: 'job_active_1',
      progress: 0.5,
      status: 'running',
      message: 'Running model',
      step: 'block_slice',
    });
    const { container } = renderWithProviders(<JobBar />);
    expect(await axe(container)).toHaveNoViolations();
    const jobBarFill = container.querySelector('[role="progressbar"] > div') as HTMLElement | null;
    expect(jobBarFill).not.toBeNull();
    expect(jobBarFill?.className).toContain('origin-left');
    expect(jobBarFill?.className).toContain('duration-150');
    expect(jobBarFill?.style.transform).toBe('scaleX(0.5)');
    expect(container.querySelector('[data-status-dot]')).not.toBeNull();

    const statusBtn = screen.getByRole('button', { name: /Running model/i });
    expect(statusBtn.getAttribute('aria-expanded')).toBe('false');
    expect(statusBtn.className).toContain('min-h-[28px]');
    fireEvent.click(statusBtn);
    expect(useJobStore.getState().isDrawerOpen).toBe(true);
    expect(statusBtn.getAttribute('aria-expanded')).toBe('true');
    fireEvent.click(statusBtn);
    expect(useJobStore.getState().isDrawerOpen).toBe(false);

    const toggleBtn = screen.getByRole('button', { name: 'Open job drawer' });
    expect(toggleBtn.getAttribute('aria-expanded')).toBe('false');
    fireEvent.click(toggleBtn);
    expect(useJobStore.getState().isDrawerOpen).toBe(true);
    const closeToggleBtn = screen.getByRole('button', { name: 'Close job drawer' });
    expect(closeToggleBtn.getAttribute('aria-expanded')).toBe('true');
    fireEvent.click(closeToggleBtn);

    const cancelBtn = screen.getByRole('button', { name: /cancel active job/i });
    expect(cancelBtn.hasAttribute('disabled')).toBe(false);
    fireEvent.click(cancelBtn);
    expect(cancelBtn.hasAttribute('disabled')).toBe(true);
    fireEvent.click(cancelBtn);
    fireEvent.click(cancelBtn);

    await waitFor(() => expect(cancelCalls).toBe(1));
    resolveCancel();
    await waitFor(() => expect(cancelBtn.hasAttribute('disabled')).toBe(false));
  });
});

describe('JobDrawer units/diagnostics & JobBar ETA live region', () => {
  beforeEach(resetWidgetsEnv);
  afterEach(cleanupWidgetsEnv);

  it('JobDrawer defaults null units to items, maps backend job kinds, and toasts on clipboard failure', async () => {
    vi.spyOn(clipboardMod, 'copyToClipboard').mockResolvedValue(false);
    const toastErrSpy = vi.spyOn(showToast, 'error').mockImplementation(() => 'err-toast');
    useJobStore.getState().hydrateJobs([
      { id: 'j_inc', kind: 'incremental_match', status: 'running', progress: 0.5, created_at: '2026-11-01T00:00:00Z' },
      { id: 'j_minc', kind: 'match_incremental', status: 'completed', progress: 1, created_at: '2026-11-01T00:01:00Z' },
      { id: 'j_ret', kind: 'train_retrain_round', status: 'completed', progress: 1, created_at: '2026-11-01T00:02:00Z' },
      { id: 'j_gui', kind: 'train_guided', status: 'failed', progress: 0.3, error: 'boom', created_at: '2026-11-01T00:03:00Z' },
    ]);
    const incJob = useJobStore.getState().jobs['j_inc'];
    if (incJob) {
      Object.assign(incJob, { unitsDone: 25, unitsTotal: 100, unit: null });
    }
    useJobStore.getState().setDrawerOpen(true);

    const { container } = renderWithProviders(
      <>
        <JobBar />
        <JobDrawer />
      </>,
    );
    expect(await axe(container)).toHaveNoViolations();
    const drawerDialog = screen.getByRole('dialog', { name: /Background Tasks/i });
    expect(drawerDialog.getAttribute('aria-modal')).toBe('true');
    expect(drawerDialog.style.boxShadow).toBe('0 4px 16px rgb(15 23 42 / 0.08)');
    expect(drawerDialog.className).not.toContain('shadow-2xl');
    const drawerRegion = screen.getByRole('region', { name: 'Background Tasks Drawer' });
    expect(drawerRegion).toBeInstanceOf(HTMLElement);
    const drawerFill = drawerRegion.querySelector('[role="progressbar"] > div') as HTMLElement | null;
    expect(drawerFill).not.toBeNull();
    expect(drawerFill?.className).toContain('duration-150');
    expect(drawerFill?.className).toContain('ease-out');
    expect(drawerFill?.style.transform).toBe('scaleX(0.5)');
    expect(screen.getByText(/25 \/ 100 items/i)).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/undefined/i)).toBeNull();
    expect(container.querySelector('[role="button"]')).toBeNull();
    expect(screen.getAllByRole('button', { name: /background tasks drawer/i })).toHaveLength(1);
    expect(screen.getAllByText('Incremental Match')).toHaveLength(2);
    expect(screen.getByText('Retrain Round')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Guided Train')).toBeInstanceOf(HTMLElement);

    fireEvent.click(screen.getAllByRole('button', { name: 'Copy job ID' })[0]!);
    fireEvent.click(screen.getByRole('button', { name: /Copy Diagnostic JSON/i }));
    await waitFor(() => expect(toastErrSpy).toHaveBeenCalledTimes(2));

    const closeDrawerBtn = screen.getByRole('button', { name: 'Close background tasks drawer' });
    closeDrawerBtn.focus();
    expect(document.activeElement).toBe(closeDrawerBtn);
    fireEvent.click(closeDrawerBtn);
    expect(useJobStore.getState().isDrawerOpen).toBe(false);
    expect(screen.queryByRole('region', { name: 'Background Tasks Drawer' })).toBeNull();
    expect(document.activeElement).toBe(screen.getByTestId('job-bar-drawer-toggle'));
  });

  it('JobBar formats ETA cleanly without 60s/NaN overflow and limits role=status live region to milestone announcements', () => {
    vi.useFakeTimers();
    try {
      const prog = useJobProgressStore.getState();
      act(() => {
        prog.updateProgress({ jobId: 'j_eta', progress: 0.5, eta_s: 59.6, status: 'running', message: 'Scoring pairs', step: 'block_slice' });
      });
      renderWithProviders(<JobBar />);
      expect(screen.getByText('ETA 1m 0s')).toBeInstanceOf(HTMLElement);
      const live = screen.getByRole('status');
      expect(live.textContent).toBe('Job running, step: block_slice');
      expect(live.textContent).not.toContain('50%');

      act(() => {
        prog.updateProgress({ jobId: 'j_eta', progress: 0.75, eta_s: 119.6, status: 'running', message: 'Scoring 75%', step: 'block_slice' });
        vi.advanceTimersByTime(250);
      });
      expect(screen.getByText('ETA 2m 0s')).toBeInstanceOf(HTMLElement);
      expect(live.textContent).toBe('Job running, step: block_slice');

      act(() => {
        prog.updateProgress({ jobId: 'j_eta', progress: 0.9, eta_s: Number.NaN, status: 'running', step: 'score_chunk' });
        vi.advanceTimersByTime(250);
      });
      expect(screen.queryByText(/ETA/)).toBeNull();
      expect(screen.queryByText(/NaN/)).toBeNull();
      expect(live.textContent).toBe('Job running, step: score_chunk');

      act(() => {
        prog.updateProgress({ jobId: 'j_eta', progress: 1, status: 'done' });
      });
      expect(live.textContent).toBe('Job completed successfully: Scoring 75%');
      act(() => {
        prog.resetProgress();
      });
      expect(live.textContent).toBe('Engine idle: No active jobs');
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('CommandPalette & PipelineVisualizer navigation', () => {
  beforeEach(resetWidgetsEnv);
  afterEach(cleanupWidgetsEnv);

  it('CommandPalette filters commands, guards locked stages, executes unlocked selection, and resets on close', async () => {
    useUIStore.getState().setSelectedProject('proj_pal', {
      id: 'proj_pal',
      name: 'Palette',
      path: 'C:/pal',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: false,
      labelCount: 0,
    });
    useUIStore.getState().setCommandPaletteOpen(true);

    renderWithProviders(<CommandPalette />);

    const input = (await screen.findByRole('combobox', { name: 'Search commands or stages' })) as HTMLInputElement;
    expect(screen.getByRole('listbox')).toBeInstanceOf(HTMLElement);
    const initialOptions = screen.getAllByRole('option');
    expect(initialOptions.length).toBeGreaterThan(0);
    for (const opt of initialOptions) {
      expect(opt.getAttribute('tabindex')).toBe('-1');
    }

    fireEvent.change(input, { target: { value: 'does_not_exist_xyz' } });
    expect(screen.getByText('No matching commands found.')).toBeInstanceOf(HTMLElement);

    fireEvent.change(input, { target: { value: 'Outputs & Clustering' } });
    const lockedOpt = screen.getByRole('option', { name: /Stage 4: Outputs & Clustering/i }) as HTMLButtonElement;
    expect(lockedOpt.disabled).toBe(true);
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(useUIStore.getState().commandPaletteOpen).toBe(true);

    fireEvent.change(input, { target: { value: 'Enter Review Focus Mode' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(useUIStore.getState().isFocusMode).toBe(true);
    expect(useUIStore.getState().activeStage).toBe('review');
    expect(useUIStore.getState().commandPaletteOpen).toBe(false);

    act(() => {
      useUIStore.getState().setCommandPaletteOpen(true);
    });
    const reopened = (await screen.findByRole('combobox', { name: 'Search commands or stages' })) as HTMLInputElement;
    expect(reopened.value).toBe('');

    let closedCalls = 0;
    server.use(
      http.post('*/api/v1/projects/close', () => {
        closedCalls += 1;
        return HttpResponse.json({ status: 'closed' });
      }),
    );
    fireEvent.change(reopened, { target: { value: 'Read-Only SQL Console' } });
    fireEvent.keyDown(reopened, { key: 'Enter' });
    expect(useUIStore.getState().activeModal).toBe('sql_console');

    act(() => {
      useUIStore.getState().setCommandPaletteOpen(true);
    });
    const forClose = (await screen.findByRole('combobox', { name: 'Search commands or stages' })) as HTMLInputElement;
    fireEvent.change(forClose, { target: { value: 'Close Workspace' } });
    fireEvent.keyDown(forClose, { key: 'Enter' });
    await waitFor(() => expect(closedCalls).toBe(1));
    expect(useUIStore.getState().selectedProject).toBeNull();
  });

  it('PipelineVisualizer routes incremental_match, retrain_round, score_full, score_pool, and train_labels cleanly', async () => {
    useUIStore.getState().setStageStatus('matching', 'ready');
    useUIStore.getState().setStageStatus('review', 'ready');
    useUIStore.getState().setStageStatus('outputs', 'ready');
    useJobStore.getState().hydrateJobs([
      { id: 'job_inc_1', kind: 'incremental_match', status: 'running', progress: 0.4, created_at: '2026-11-01T00:00:00Z' },
    ]);

    const { container, rerender } = renderWithProviders(<PipelineVisualizer />);
    expect(screen.getByRole('navigation', { name: 'Workspace pipeline overview' })).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('button', { name: /Output Exports - Status: running/i })).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();

    for (const kind of ['retrain_round', 'train_retrain_round', 'train_labels']) {
      act(() => {
        useJobStore.getState().resetJobStore();
        useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: `j_${kind}`, kind, progress: 0.4 });
      });
      rerender(<PipelineVisualizer />);
      expect(screen.getByRole('button', { name: /Review - Status: running/i })).toBeInstanceOf(HTMLElement);
      expect(screen.getByRole('button', { name: /Comparison Vectors - Status: ready/i })).toBeInstanceOf(HTMLElement);
    }

    act(() => {
      useJobStore.getState().resetJobStore();
      useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_sf', kind: 'score_full', step: 'block_slice', progress: 0.2 });
    });
    rerender(<PipelineVisualizer />);
    expect(screen.getByRole('button', { name: /Comparison Vectors - Status: running/i })).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('button', { name: /Blocking Buckets - Status: ready/i })).toBeInstanceOf(HTMLElement);
  });
});

describe('IntroDialog tour & hardware calibration check', () => {
  beforeEach(resetWidgetsEnv);
  afterEach(cleanupWidgetsEnv);

  it('IntroDialog persists completion on dismiss, preserves saved reviewer name, and triggers /api/v1/system/info calibration on Calibrate & Start', async () => {
    const user = userEvent.setup();
    let sysInfoCalls = 0;
    server.use(
      getSystemInfoApiV1SystemInfoGetMockHandler(() => {
        sysInfoCalls += 1;
        return buildSystemInfoResponse({ calibration: { rows_per_sec: 250000 } });
      }),
    );
    const EngineContext = await import('@/context/EngineContext');
    vi.spyOn(EngineContext, 'useEngine').mockReturnValue({
      status: 'online',
      endpoint: TEST_ENDPOINT,
      client: new ApiClient(TEST_ENDPOINT),
      error: null,
      retryConnect: vi.fn(),
      isTauriMode: false,
    });
    const onClose = vi.fn();
    const { rerender } = renderWithProviders(<IntroDialog isOpen onClose={onClose} />);
    await screen.findByText('Offline Entity-Resolution Workbench');
    fireEvent.click(document.querySelector('button.mantine-Modal-close')!);
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(localStorage.getItem('fuse_intro_completed')).toBe('true');

    rerender(<IntroDialog isOpen={false} />);
    localStorage.setItem('fuse_reviewer_name', 'Dr. Lin');
    localStorage.removeItem('fuse_intro_completed');
    act(() => {
      useUIStore.getState().openModal('intro');
    });
    for (let i = 0; i < 3; i += 1) {
      await user.click(await screen.findByRole('button', { name: 'Next' }));
    }
    const input = (await screen.findByLabelText(/Default Reviewer Name/i)) as HTMLInputElement;
    expect(input.value).toBe('Dr. Lin');
    const beforeCalibrateCalls = sysInfoCalls;
    await user.click(screen.getByRole('button', { name: 'Calibrate & Start' }));
    expect(localStorage.getItem('fuse_reviewer_name')).toBe('Dr. Lin');
    expect(localStorage.getItem('fuse_intro_completed')).toBe('true');
    expect(useUIStore.getState().activeModal).toBeNull();
    await waitFor(() => {
      expect(sysInfoCalls).toBeGreaterThan(beforeCalibrateCalls);
    });
  });
});

describe('exportSupportBundle & useGlobalHotkeys shortcuts', () => {
  beforeEach(resetWidgetsEnv);
  afterEach(cleanupWidgetsEnv);

  it('exportSupportBundle covers non-Tauri guard, canceled dialog, IPC error toast, and IPC success', async () => {
    const infoSpy = vi.spyOn(showToast, 'info').mockReturnValue('i');
    const errSpy = vi.spyOn(showToast, 'error').mockReturnValue('e');
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('s');
    const cmdSpy = vi.spyOn(commands, 'exportDiagnosticsBundle');

    expect(await exportSupportBundle()).toBeNull();
    expect(infoSpy).toHaveBeenCalledTimes(1);

    isTauriSpy.mockReturnValue(true);
    saveDialogSpy.mockResolvedValueOnce(null);
    expect(await exportSupportBundle()).toBeNull();
    expect(cmdSpy).not.toHaveBeenCalled();

    saveDialogSpy.mockResolvedValueOnce('C:\\diag.zip');
    cmdSpy.mockResolvedValueOnce({ status: 'error', error: 'disk full' });
    expect(await exportSupportBundle()).toBeNull();
    expect(errSpy).toHaveBeenCalledWith('Failed to export support bundle: disk full');

    saveDialogSpy.mockResolvedValueOnce('C:\\diag.zip');
    cmdSpy.mockResolvedValueOnce({ status: 'ok', data: 'C:\\diag.zip' });
    expect(await exportSupportBundle()).toBe('C:\\diag.zip');
    expect(okSpy).toHaveBeenCalledWith('Exported PII-redacted support bundle to C:\\diag.zip');
  });

  it('useGlobalHotkeys honors defaultPrevented, Escape priority, editable suppression, Ctrl+S/K, F1/?, and Shift guard', () => {
    expect(STAGE_HOTKEYS['5']).toBe('outputs');
    useUIStore.getState().setSelectedProject('proj_1', {
      id: 'proj_1',
      name: 'Demo',
      path: 'C:/proj_1',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 5,
    });
    useUIStore.getState().setActiveStage('projects');

    const { unmount } = renderHook(() => useGlobalHotkeys());
    let saves = 0;
    const onSave = (): void => {
      saves += 1;
    };
    window.addEventListener('fuse:save-active', onSave);
    const input = document.createElement('input');
    document.body.appendChild(input);
    try {
      useUIStore.getState().openModal('shortcuts');
      useJobStore.getState().setDrawerOpen(true);
      useUIStore.getState().setFocusMode(true);
      const preventedEsc = new KeyboardEvent('keydown', { key: 'Escape', cancelable: true });
      preventedEsc.preventDefault();
      window.dispatchEvent(preventedEsc);
      expect(useUIStore.getState().activeModal).toBe('shortcuts');

      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
      expect(useUIStore.getState().activeModal).toBeNull();
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
      expect(useJobStore.getState().isDrawerOpen).toBe(false);
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
      expect(useUIStore.getState().isFocusMode).toBe(false);

      for (const init of [{ key: '?' }, { key: 'F1' }, { key: 'k', ctrlKey: true }]) {
        input.dispatchEvent(new KeyboardEvent('keydown', { ...init, bubbles: true, cancelable: true }));
      }
      expect(useUIStore.getState().activeModal).toBeNull();

      input.dispatchEvent(new KeyboardEvent('keydown', { key: 's', ctrlKey: true, bubbles: true, cancelable: true }));
      expect(saves).toBe(1);

      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true, cancelable: true }));
      expect(useUIStore.getState().activeModal).toBe('command_palette');
      useUIStore.getState().closeModal();
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'F1', cancelable: true }));
      expect(useUIStore.getState()).toMatchObject({ activeModal: 'shortcuts', modalPayload: { isContextHelp: true } });
      useUIStore.getState().closeModal();
      window.dispatchEvent(new KeyboardEvent('keydown', { key: '?', cancelable: true }));
      expect(useUIStore.getState()).toMatchObject({ activeModal: 'shortcuts', modalPayload: null });
      useUIStore.getState().closeModal();

      window.dispatchEvent(new KeyboardEvent('keydown', { key: '1', code: 'Digit1', ctrlKey: true, shiftKey: true }));
      expect(useUIStore.getState().activeStage).toBe('projects');
      window.dispatchEvent(new KeyboardEvent('keydown', { key: '5', code: 'Digit5', ctrlKey: true, shiftKey: false }));
      expect(useUIStore.getState().activeStage).toBe('outputs');
    } finally {
      window.removeEventListener('fuse:save-active', onSave);
      input.remove();
      unmount();
    }
  });
});

describe('JobDrawer Clear Failed includes interrupted jobs', () => {
  beforeEach(resetWidgetsEnv);
  afterEach(cleanupWidgetsEnv);

  it('enables Clear Failed for interrupted jobs and removes failed, cancelled, and interrupted entries', () => {
    useJobStore.getState().hydrateJobs([
      { id: 'j_int', kind: 'train_em', status: 'interrupted', progress: 0.4, created_at: '2026-12-07T00:00:00Z' },
      { id: 'j_ok', kind: 'profile', status: 'completed', progress: 1, created_at: '2026-12-07T00:00:01Z' },
    ]);
    useJobStore.getState().setDrawerOpen(true);

    renderWithProviders(<JobDrawer />);
    const clearFailedBtn = screen.getByRole('button', { name: 'Clear failed and cancelled jobs' }) as HTMLButtonElement;
    expect(clearFailedBtn.disabled).toBe(false);
    fireEvent.click(clearFailedBtn);

    const remaining = useJobStore.getState().jobs;
    expect(remaining['j_int']).toBeUndefined();
    expect(remaining['j_ok']?.status).toBe('completed');
  });
});
