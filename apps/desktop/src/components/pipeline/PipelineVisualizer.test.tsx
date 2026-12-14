import React from 'react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, screen } from '@testing-library/react';
import { axe } from 'vitest-axe';
import { renderWithMantine } from '@/test/utils';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import { PipelineVisualizer } from './PipelineVisualizer';

describe('PipelineVisualizer: status derivation, keyboard navigation & stage selection', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useJobStore.getState().resetJobStore();
  });

  it('derives locked/done/stale/running statuses from store + active jobs and handles clicks & arrow keys', () => {
    useUIStore.getState().setSelectedProject('p_pipe', {
      id: 'p_pipe',
      name: 'Pipe',
      path: 'C:/p',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 0,
    });
    useUIStore.getState().setStageStatus('ingest', 'done');
    useUIStore.getState().setStageStatus('matching', 'running');
    useUIStore.getState().setStageStatus('review', 'stale');
    useUIStore.getState().setStageStatus('outputs', 'locked');
    useUIStore.getState().setActiveStage('matching', 'blocking');
    useJobStore.setState({
      activeJobIds: ['j1', 'j2'],
      jobs: {
        j1: {
          id: 'j1',
          kind: 'task',
          currentStep: null,
          step: 'macro_clean',
          message: null,
          error: null,
          eta_s: null,
          status: 'running',
          progress: 0.5,
          createdAt: '2026-11-01T00:00:00Z',
          startedAt: null,
          finishedAt: null,
          params: {},
        },
        j2: {
          id: 'j2',
          kind: '',
          currentStep: null,
          step: '',
          message: null,
          error: null,
          eta_s: null,
          status: 'running',
          progress: 0,
          createdAt: '2026-11-01T00:00:00Z',
          startedAt: null,
          finishedAt: null,
          params: {},
        },
      },
    });

    const onSelect = vi.fn();
    const { rerender } = renderWithMantine(<PipelineVisualizer onStageSelect={onSelect} />);

    expect(screen.getByRole('button', { name: /Normalization Macros - Status: running/i })).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('button', { name: /Blocking Buckets - Status: running/i })).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('button', { name: /Review - Status: stale/i })).toBeInstanceOf(HTMLElement);
    const lockedBtn = screen.getByRole('button', { name: /Output Exports - Status: locked/i });
    expect(lockedBtn.getAttribute('aria-disabled')).toBe('true');

    fireEvent.click(lockedBtn);
    expect(onSelect).not.toHaveBeenCalled();

    fireEvent.keyDown(lockedBtn, { key: 'Enter' });
    fireEvent.keyDown(lockedBtn, { key: 'ArrowRight' });
    const firstBtn = screen.getByRole('button', { name: /Ingest Sources - Status: done/i });
    expect(document.activeElement).toBe(firstBtn);
    fireEvent.keyDown(firstBtn, { key: 'ArrowLeft' });
    expect(document.activeElement).toBe(lockedBtn);

    fireEvent.click(firstBtn);
    expect(onSelect).toHaveBeenCalledWith('ingest');

    rerender(<PipelineVisualizer />);
    fireEvent.click(screen.getByRole('button', { name: /Comparison Vectors/i }));
    expect(useUIStore.getState().activeStage).toBe('matching');
  });

  it('ignores unrelated useUIStore changes via targeted selector and passes vitest-axe', async () => {
    const onRender = vi.fn();
    const { container } = renderWithMantine(
      <React.Profiler id="pipeline-visualizer" onRender={onRender}>
        <PipelineVisualizer />
      </React.Profiler>,
    );
    expect(await axe(container)).toHaveNoViolations();
    const baselineRenders = onRender.mock.calls.length;

    act(() => {
      useUIStore.getState().setTheme('dark');
      useUIStore.getState().openModal('about');
      useUIStore.getState().setSidebarCollapsed(true);
      useUIStore.getState().setCommandPaletteOpen(true);
    });
    expect(onRender).toHaveBeenCalledTimes(baselineRenders);

    act(() => {
      useUIStore.getState().setStageStatus('ingest', 'done');
    });
    expect(onRender).toHaveBeenCalledTimes(baselineRenders + 1);
    expect(screen.getByRole('button', { name: /Ingest Sources - Status: done/i })).toBeInstanceOf(HTMLElement);
  });
});
