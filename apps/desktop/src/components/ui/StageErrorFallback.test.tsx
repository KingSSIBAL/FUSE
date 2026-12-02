import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { renderWithMantine } from '@/test/utils';
import { useUIStore, type ProjectMetadata } from '@/state/useUIStore';
import * as clipboardMod from '@/lib/clipboard';
import * as diagnosticsMod from '@/lib/diagnosticsBundle';
import { showToast } from '@/lib/toast';
import StageErrorFallback, { StageErrorFallback as NamedStageErrorFallback } from './StageErrorFallback';

const SAMPLE_PROJECT: ProjectMetadata = {
  id: 'proj_stage_err',
  name: 'Stage Error Project',
  path: 'C:/fuse/stage-err',
  linkMode: 'dedupe_only',
  activeModelVersion: 1,
  isModelApplied: true,
  hasSources: true,
  isProfiled: true,
  isNormalized: true,
  hasModel: true,
  hasPredictions: false,
  hasClusters: false,
  labelCount: 0,
};

describe('StageErrorFallback error parsing, actions, and accessibility', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    useUIStore.getState().resetUIStore();
  });

  it('exports default and named StageErrorFallback and handles primitive, Error, object, circular, and null details', async () => {
    expect(StageErrorFallback).toBe(NamedStageErrorFallback);
    const resetSpy = vi.fn();

    const { container, rerender } = renderWithMantine(
      <StageErrorFallback error={null} resetErrorBoundary={resetSpy} />,
    );
    const outerAlert = container.querySelector('[aria-live="assertive"]');
    expect(outerAlert?.getAttribute('role')).toBe('alert');
    expect(screen.getByText('Stage Error Encountered')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('An unexpected error occurred.')).toBeInstanceOf(HTMLElement);
    expect(
      screen.getByText("Click 'Recover View' to reinitialize the stage, or return to Projects."),
    ).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();

    rerender(<StageErrorFallback error="Plain string failure" resetErrorBoundary={resetSpy} />);
    expect(screen.getByText('Plain string failure')).toBeInstanceOf(HTMLElement);

    rerender(<StageErrorFallback error="" resetErrorBoundary={resetSpy} />);
    expect(screen.getByText('An unknown error occurred.')).toBeInstanceOf(HTMLElement);

    rerender(<StageErrorFallback error={new Error('Runtime crash')} resetErrorBoundary={resetSpy} />);
    expect(screen.getByText('Runtime crash')).toBeInstanceOf(HTMLElement);

    rerender(<StageErrorFallback error={{ detail: { column: 'email', reason: 'missing' } }} resetErrorBoundary={resetSpy} />);
    expect(screen.getByText(/"column": "email"/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/"reason": "missing"/)).toBeInstanceOf(HTMLElement);

    const circular: Record<string, unknown> = {};
    circular['self'] = circular;
    rerender(<StageErrorFallback error={{ detail: circular }} resetErrorBoundary={resetSpy} />);
    expect(screen.getByText('An unexpected error occurred.')).toBeInstanceOf(HTMLElement);

    rerender(<StageErrorFallback error={{ detail: null, title: 'Null Detail Error' }} resetErrorBoundary={resetSpy} />);
    expect(screen.getByText('Null Detail Error')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('An unexpected error occurred.')).toBeInstanceOf(HTMLElement);
  });

  it('extracts fallback top-level metadata, handles copy success/failure toasts, and triggers exportSupportBundle', async () => {
    const user = userEvent.setup();
    const copySpy = vi.spyOn(clipboardMod, 'copyToClipboard');
    const successToast = vi.spyOn(showToast, 'success').mockReturnValue('toast-ok');
    const errorToast = vi.spyOn(showToast, 'error').mockReturnValue('toast-err');
    const exportSpy = vi.spyOn(diagnosticsMod, 'exportSupportBundle').mockResolvedValue(null);
    const resetSpy = vi.fn();

    useUIStore.getState().setSelectedProject('proj_stage_err', SAMPLE_PROJECT);
    useUIStore.getState().setActiveStage('matching', 'blocking');

    const topLevelError = Object.assign(new Error('Gateway failure'), {
      remediation: 'Check alice@example.com config',
      status: 0,
      requestId: 'req_top_1',
      jobId: 'job_top_2',
      problem: null,
    });

    const { container } = renderWithMantine(
      <StageErrorFallback error={topLevelError} resetErrorBoundary={resetSpy} />,
    );
    expect(screen.getByText('Gateway failure')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Check alice@example.com config')).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();

    copySpy.mockResolvedValueOnce(true);
    await user.click(screen.getByRole('button', { name: 'Copy Diagnostic JSON' }));
    await waitFor(() => expect(successToast).toHaveBeenCalledWith('Diagnostic JSON copied to clipboard'));

    const copiedPayload = JSON.parse(copySpy.mock.calls[0]?.[0] ?? '{}') as Record<string, unknown>;
    expect(copiedPayload).toMatchObject({
      stage: 'matching',
      title: 'Stage Error Encountered',
      detail: 'Gateway failure',
      status: 0,
      request_id: 'req_top_1',
      job_id: 'job_top_2',
      remediation: 'Check [REDACTED_EMAIL] config',
    });
    expect(copiedPayload['code']).toBeUndefined();

    copySpy.mockResolvedValueOnce(false);
    await user.click(screen.getByRole('button', { name: 'Copy Diagnostic JSON' }));
    await waitFor(() => expect(errorToast).toHaveBeenCalledWith('Failed to copy diagnostic JSON to clipboard'));

    await user.click(screen.getByRole('button', { name: 'Export Support Bundle' }));
    expect(exportSpy).toHaveBeenCalledTimes(1);
  });

  it('omits optional diagnostic fields when absent and routes Return to Projects / Recover View based on activeStage', async () => {
    const user = userEvent.setup();
    const copySpy = vi.spyOn(clipboardMod, 'copyToClipboard').mockResolvedValue(true);
    const resetSpy = vi.fn();

    useUIStore.getState().setSelectedProject('proj_stage_err', SAMPLE_PROJECT);
    useUIStore.getState().setActiveStage('matching', 'blocking');

    renderWithMantine(<StageErrorFallback error={new Error('Simple fault')} resetErrorBoundary={resetSpy} />);

    await user.click(screen.getByRole('button', { name: 'Copy Diagnostic JSON' }));
    await waitFor(() => expect(copySpy).toHaveBeenCalledTimes(1));
    const minimalPayload = JSON.parse(copySpy.mock.calls[0]?.[0] ?? '{}') as Record<string, unknown>;
    expect('code' in minimalPayload).toBe(false);
    expect('status' in minimalPayload).toBe(false);
    expect('request_id' in minimalPayload).toBe(false);
    expect('job_id' in minimalPayload).toBe(false);
    expect('remediation' in minimalPayload).toBe(false);

    // Recover View on non-projects stage keeps current stage and selected project intact
    await user.click(screen.getByRole('button', { name: 'Recover View' }));
    expect(useUIStore.getState().activeStage).toBe('matching');
    expect(useUIStore.getState().selectedProject).toBe('proj_stage_err');
    expect(resetSpy).toHaveBeenCalledTimes(1);

    // Return to Projects from non-projects stage navigates to projects without clearing selectedProject
    await user.click(screen.getByRole('button', { name: 'Return to Projects' }));
    expect(useUIStore.getState().activeStage).toBe('projects');
    expect(useUIStore.getState().selectedProject).toBe('proj_stage_err');
    expect(resetSpy).toHaveBeenCalledTimes(2);

    // Recover View while already on projects resets UI store
    await user.click(screen.getByRole('button', { name: 'Recover View' }));
    expect(useUIStore.getState().selectedProject).toBeNull();
    expect(resetSpy).toHaveBeenCalledTimes(3);

    // Return to Projects while already on projects also resets UI store
    useUIStore.getState().setSelectedProject('proj_stage_err', SAMPLE_PROJECT);
    useUIStore.getState().setActiveStage('projects');
    expect(useUIStore.getState().activeStage).toBe('projects');
    await user.click(screen.getByRole('button', { name: 'Return to Projects' }));
    expect(useUIStore.getState().selectedProject).toBeNull();
    expect(resetSpy).toHaveBeenCalledTimes(4);
  });
});
