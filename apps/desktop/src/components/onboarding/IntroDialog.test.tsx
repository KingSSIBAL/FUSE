import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { cleanup, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { ApiClient } from '@/api/client';
import * as EngineContextMod from '@/context/EngineContext';
import { renderWithProviders, TEST_ENDPOINT } from '@/test/utils';
import { showToast } from '@/lib/toast';
import { useUIStore } from '@/state/useUIStore';
import { IntroDialog } from './IntroDialog';

describe('IntroDialog plain-English walkthrough & 1-click fake_1000 launch', () => {
  beforeEach(() => {
    localStorage.removeItem('fuse_intro_completed');
    localStorage.removeItem('fuse_reviewer_name');
    useUIStore.getState().resetUIStore();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    cleanup();
  });

  it('launches fake_1000 sample project in one click from Screen 4 and hydrates workspace', async () => {
    const user = userEvent.setup();
    vi.spyOn(EngineContextMod, 'useEngine').mockReturnValue({
      status: 'online',
      endpoint: TEST_ENDPOINT,
      client: new ApiClient(TEST_ENDPOINT),
      error: null,
      retryConnect: vi.fn(async () => {}),
      isTauriMode: false,
    });
    const successSpy = vi.spyOn(showToast, 'success').mockReturnValue('ok');
    let presetCalled = false;
    server.use(
      http.post('*/api/v1/projects/datasets/fake_1000/load', () => {
        presetCalled = true;
        return HttpResponse.json({
          status: 'ok',
          dataset: 'fake_1000',
          path: 'projects/preset_fake_1000',
          sources: ['fake_1000'],
          row_count: 1000,
          preset_applied: true,
          profile_job_ids: [],
        });
      }),
    );

    const onClose = vi.fn();
    const onComplete = vi.fn();
    const { container } = renderWithProviders(<IntroDialog isOpen onClose={onClose} onComplete={onComplete} />);

    expect(screen.getByText('Find and link matching records right on your computer')).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();

    for (let i = 0; i < 3; i += 1) {
      await user.click(screen.getByRole('button', { name: 'Next' }));
    }

    const tryBtn = await screen.findByTestId('intro-try-sample-btn');
    expect(tryBtn.textContent).toContain('Try Sample Project (fake_1000)');
    await user.click(tryBtn);

    await waitFor(() => expect(presetCalled).toBe(true));
    expect(useUIStore.getState().selectedProject).toBe('projects/preset_fake_1000');
    expect(useUIStore.getState().activeStage).toBe('ingest');
    expect(onComplete).toHaveBeenCalledWith('Analyst');
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(successSpy).toHaveBeenCalledWith(expect.stringContaining('fake_1000'));
    expect(localStorage.getItem('fuse_intro_completed')).toBe('true');
  });

  it('surfaces a problem toast when fake_1000 sample launch fails', async () => {
    const user = userEvent.setup();
    vi.spyOn(EngineContextMod, 'useEngine').mockReturnValue({
      status: 'online',
      endpoint: TEST_ENDPOINT,
      client: new ApiClient(TEST_ENDPOINT),
      error: null,
      retryConnect: vi.fn(async () => {}),
      isTauriMode: false,
    });
    const problemSpy = vi.spyOn(showToast, 'problem').mockReturnValue('err');
    server.use(
      http.post('*/api/v1/projects/datasets/fake_1000/load', () =>
        HttpResponse.json({ detail: 'Disk full' }, { status: 500 }),
      ),
    );

    renderWithProviders(<IntroDialog isOpen onClose={vi.fn()} />);
    for (let i = 0; i < 3; i += 1) {
      await user.click(screen.getByRole('button', { name: 'Next' }));
    }
    await user.click(await screen.findByTestId('intro-try-sample-btn'));
    await waitFor(() => expect(problemSpy).toHaveBeenCalledWith('Failed to launch sample project', expect.anything()));
    expect(localStorage.getItem('fuse_intro_completed')).toBeNull();
  });
});

describe('IntroDialog navigation, keyboard controls, and calibration submit', () => {
  beforeEach(() => {
    localStorage.removeItem('fuse_intro_completed');
    localStorage.removeItem('fuse_reviewer_name');
    useUIStore.getState().resetUIStore();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    cleanup();
  });

  it('supports keyboard/dot/Back navigation, reviewer name Enter submit, calibration check, and closed/offline states', async () => {
    const user = userEvent.setup();
    let sysInfoCalled = false;
    server.use(
      http.get('*/api/v1/system/info', () => {
        sysInfoCalled = true;
        return HttpResponse.json({ version: '0.9.0' });
      }),
    );

    // Closed state renders null
    const { rerender } = renderWithProviders(<IntroDialog isOpen={false} />);
    expect(screen.queryByRole('tablist', { name: 'Tour progress' })).toBeNull();

    // Reopen via activeModal='intro' with online engine
    vi.spyOn(EngineContextMod, 'useEngine').mockReturnValue({
      status: 'online',
      endpoint: TEST_ENDPOINT,
      client: new ApiClient(TEST_ENDPOINT),
      error: null,
      retryConnect: vi.fn(async () => {}),
      isTauriMode: false,
    });
    const onComplete = vi.fn();
    const onClose = vi.fn();
    useUIStore.getState().openModal('intro');
    rerender(<IntroDialog onClose={onClose} onComplete={onComplete} />);

    const tab1 = screen.getByRole('tab', { name: 'Screen 1 of 4' });
    await user.click(tab1);
    await user.keyboard('{ArrowRight}');
    expect(screen.getByText('The 4 Guided Stages')).toBeInstanceOf(HTMLElement);
    await user.keyboard('{ArrowLeft}');
    expect(screen.getByText('Offline Entity-Resolution Workbench')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('tab', { name: 'Screen 4 of 4' }));
    await user.click(screen.getByRole('button', { name: 'Back' }));
    expect(screen.getByText('Active Learning Review Loop')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: 'Next' }));

    const input = screen.getByLabelText(/Default Reviewer Name/i);
    await user.clear(input);
    await user.type(input, 'Grace Hopper{Enter}');

    await waitFor(() => expect(onComplete).toHaveBeenCalledWith('Grace Hopper'));
    expect(onClose).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(sysInfoCalled).toBe(true));
    expect(localStorage.getItem('fuse_reviewer_name')).toBe('Grace Hopper');
  });
});
