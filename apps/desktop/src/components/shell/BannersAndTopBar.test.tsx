import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, act, cleanup, fireEvent, screen } from '@testing-library/react';
import { QueryClientProvider } from '@tanstack/react-query';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { server } from '@/test/setup';
import {
  buildPagedJobsResponse,
  buildSystemInfoResponse,
  getListJobsApiV1JobsGetMockHandler,
  getSystemInfoApiV1SystemInfoGetMockHandler,
} from '@/test/mswTyped';
import { EngineProvider } from '@/context/EngineContext';
import { createTestQueryClient, renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { AppShell, NextStepBanner, StalenessBanner } from './AppShell';
import App from '@/App';

function setupBannerEnv(): void {
  localStorage.removeItem('fuse_intro_completed');
  localStorage.removeItem('fuse_reviewer_name');
  document.documentElement.classList.remove('reduce-motion', 'dark', 'light');
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  server.use(
    getSystemInfoApiV1SystemInfoGetMockHandler(() => buildSystemInfoResponse()),
    getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
  );
}

async function teardownBannerEnv(): Promise<void> {
  cleanup();
  await act(async () => {});
}

describe('StalenessBanner routing & Focus Mode suppression', () => {
  beforeEach(setupBannerEnv);
  afterEach(teardownBannerEnv);

  it('uses h-screen overflow-hidden without backdrop-blur, hides StalenessBanner in Focus Mode, and routes incomplete steps', async () => {
    const user = userEvent.setup();
    useUIStore.getState().setSelectedProject('proj_recompute', {
      id: 'proj_recompute',
      name: 'Recompute',
      path: 'C:/rec',
      linkMode: 'dedupe_only',
      activeModelVersion: null,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: false,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });
    useUIStore.getState().setActiveStage('ingest', 'profile');
    useUIStore.getState().setStageStatus('ingest', 'stale', 'Source changed');

    const { container, rerender } = renderWithProviders(
      <AppShell>
        <div>Body</div>
      </AppShell>,
    );
    expect(container.querySelector('.h-screen.overflow-hidden')).not.toBeNull();
    expect(container.querySelector('header')?.className).not.toContain('backdrop-blur');

    await user.click(screen.getByRole('button', { name: /Recompute Artifacts/i }));
    expect(useUIStore.getState().activeStage).toBe('ingest');
    expect(useUIStore.getState().activeSubStep.ingest).toBe('macros');

    act(() => {
      useUIStore.getState().updateProjectMetadata({ isNormalized: true });
      useUIStore.getState().setActiveStage('matching', 'blocking');
      useUIStore.getState().setStageStatus('matching', 'stale', 'Blocking edited');
    });
    rerender(<StalenessBanner />);
    await user.click(screen.getByRole('button', { name: /Recompute Artifacts/i }));
    expect(useUIStore.getState().activeStage).toBe('matching');
    expect(useUIStore.getState().activeSubStep.matching).toBe('training');

    act(() => {
      useUIStore.getState().setFocusMode(true);
    });
    rerender(<StalenessBanner />);
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('StalenessBanner routes stale review stage with trained model to matching/predict instead of training', async () => {
    const user = userEvent.setup();
    useUIStore.getState().setSelectedProject('proj_rev_stale', {
      id: 'proj_rev_stale',
      name: 'RevStale',
      path: 'C:/rs',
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
    useUIStore.getState().setActiveStage('review', 'queue');
    useUIStore.getState().setStageStatus('review', 'stale', 'Model trained — re-run Predict & Cluster to update clusters.');

    renderWithProviders(<StalenessBanner />);
    await user.click(screen.getByRole('button', { name: /Recompute Artifacts/i }));
    expect(useUIStore.getState().activeStage).toBe('matching');
    expect(useUIStore.getState().activeSubStep.matching).toBe('predict');
  });
});

describe('StalenessBanner reason routing & Focus Mode chrome suppression', () => {
  beforeEach(setupBannerEnv);
  afterEach(teardownBannerEnv);

  it.each([
    ['Comparison levels modified', 'matching', 'training'],
    ['Link mode changed to link_only', 'matching', 'training'],
    ['Random seed changed to 99', 'matching', 'training'],
    ['Active model or review round modified', 'matching', 'training'],
    ['Normalized source_a materialized (100 rows)', 'matching', 'training'],
    ['Clerical label submitted', 'matching', 'training'],
    ['Labels imported', 'matching', 'training'],
    ['Simulation oracle auto-labeled pairs', 'matching', 'training'],
    ['Source files modified', 'ingest', 'profile'],
    ['Source mapping applied', 'ingest', 'profile'],
    ['Column mappings modified', 'ingest', 'profile'],
    ['Unique ID updated for src_a', 'ingest', 'profile'],
    ['Normalization macros modified', 'ingest', 'macros'],
    ['Normalization macro applied', 'ingest', 'macros'],
    ['Synonym overrides modified', 'ingest', 'macros'],
    ['Blocking rules modified', 'matching', 'predict'],
    ['Model v2 applied from clerical review', 'matching', 'predict'],
    ['Model rolled back to version v1', 'matching', 'predict'],
    ["Ground-truth column updated for 'src_a'", 'review', 'dashboard'],
  ] as const)('StalenessBanner routes "%s" when hasModel=true to %s/%s', (reason, expectedStage, expectedSubStep) => {
    useUIStore.getState().setSelectedProject('proj_reason', {
      id: 'proj_reason',
      name: 'Reasons',
      path: 'C:/reasons',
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
    useUIStore.getState().setActiveStage('outputs', 'clusters');
    useUIStore.getState().setStageStatus('outputs', 'stale', reason);

    renderWithProviders(<StalenessBanner />);
    fireEvent.click(screen.getByRole('button', { name: /Recompute Artifacts/i }));

    expect(useUIStore.getState().activeStage).toBe(expectedStage);
    expect(useUIStore.getState().activeSubStep[expectedStage]).toBe(expectedSubStep);
  });

  it('suppresses TopBar, StageSidebar, and JobBar in AppShell while Focus Mode is active', () => {
    useJobProgressStore.getState().updateProgress({ jobId: 'job_focus_1', progress: 0.5, status: 'running', message: 'Scoring' });
    const { container } = renderWithProviders(
      <AppShell>
        <div data-testid="review-overlay">Review Queue</div>
      </AppShell>,
    );
    expect(container.querySelector('header')).not.toBeNull();
    expect(screen.getByTestId('stage-nav-projects')).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('button', { name: 'Open job drawer' })).toBeInstanceOf(HTMLElement);

    act(() => {
      useUIStore.getState().setFocusMode(true);
    });
    expect(container.querySelector('header')).toBeNull();
    expect(screen.queryByTestId('stage-nav-projects')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Open job drawer' })).toBeNull();
    expect(screen.getByTestId('review-overlay')).toBeInstanceOf(HTMLElement);
    act(() => {
      useUIStore.getState().setFocusMode(false);
    });
    expect(container.querySelector('header')).not.toBeNull();
    expect(screen.getByTestId('stage-nav-projects')).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('button', { name: 'Open job drawer' })).toBeInstanceOf(HTMLElement);
  });
});

describe('StalenessBanner persisted origin, pre-model guard & onRecompute', () => {
  beforeEach(setupBannerEnv);
  afterEach(teardownBannerEnv);

  it('routes persisted StageStatusRecord.origin directly without string matching and enforces !hasModel on all predict routes', () => {
    useUIStore.getState().setSelectedProject('proj_origin', {
      id: 'proj_origin',
      name: 'Origin',
      path: 'C:/origin',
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
    useUIStore.getState().setActiveStage('outputs', 'clusters');
    useUIStore.getState().setStageStatus('outputs', 'stale', 'Opaque server message', 'normalize');

    const { rerender } = renderWithProviders(<StalenessBanner />);
    fireEvent.click(screen.getByRole('button', { name: /Recompute Artifacts/i }));
    expect(useUIStore.getState().activeStage).toBe('ingest');
    expect(useUIStore.getState().activeSubStep.ingest).toBe('macros');

    act(() => {
      useUIStore.getState().updateProjectMetadata({ hasModel: false });
      useUIStore.getState().setActiveStage('matching', 'blocking');
      useUIStore.getState().setStageStatus('matching', 'stale', 'Model v2 applied', 'predict');
    });
    rerender(<StalenessBanner />);
    fireEvent.click(screen.getByRole('button', { name: /Recompute Artifacts/i }));
    expect(useUIStore.getState().activeStage).toBe('matching');
    expect(useUIStore.getState().activeSubStep.matching).toBe('training');

    act(() => {
      useUIStore.getState().updateProjectMetadata({ hasSources: false, isNormalized: false });
      useUIStore.getState().setActiveStage('ingest', 'profile');
      useUIStore.getState().setStageStatus('ingest', 'stale', 'Missing source');
    });
    rerender(<StalenessBanner />);
    fireEvent.click(screen.getByRole('button', { name: /Recompute Artifacts/i }));
    expect(useUIStore.getState().activeStage).toBe('ingest');
    expect(useUIStore.getState().activeSubStep.ingest).toBe('sources');

    const customSpy = vi.fn();
    rerender(<StalenessBanner stageOverride="ingest" onRecompute={customSpy} />);
    fireEvent.click(screen.getByRole('button', { name: /Recompute Artifacts/i }));
    expect(customSpy).toHaveBeenCalledTimes(1);
  });

  it('NextStepBanner navigates with pendingAction', async () => {
    const user = userEvent.setup();
    useUIStore.getState().setSelectedProject('proj_next', {
      id: 'proj_next',
      name: 'Next',
      path: 'C:/next',
      linkMode: 'dedupe_only',
      activeModelVersion: null,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });
    useUIStore.getState().setActiveStage('ingest', 'sources');

    const { unmount } = renderWithProviders(<NextStepBanner />);
    await user.click(screen.getByRole('button', { name: 'Train Model' }));

    expect(useUIStore.getState().activeStage).toBe('matching');
    expect(useUIStore.getState().activeSubStep.matching).toBe('training');
    expect(useUIStore.getState().pendingAction).toBe('training');
    unmount();
  });
});

describe('TopBar merging-circles SVG, Follow Windows menu, zoom notice & CSS/App contracts', () => {
  beforeEach(setupBannerEnv);
  afterEach(teardownBannerEnv);

  it('renders 20x20 binary-orbit SVG logo, switches themePreference & fitToScreenZoom via TopBar menu, and dismisses zoom notice', async () => {
    const user = userEvent.setup();
    const origScreen = Object.getOwnPropertyDescriptor(window, 'screen');
    const origDpr = Object.getOwnPropertyDescriptor(window, 'devicePixelRatio');
    const origInnerW = Object.getOwnPropertyDescriptor(window, 'innerWidth');

    Object.defineProperty(window, 'screen', { value: { width: 1366, height: 768 }, configurable: true });
    Object.defineProperty(window, 'devicePixelRatio', { value: 1.25, configurable: true });
    Object.defineProperty(window, 'innerWidth', { value: 1093, configurable: true });

    try {
      useUIStore.getState().hydrateDisplayPreferences();
      const { container } = renderWithProviders(
        <AppShell>
          <div>Stage Body</div>
        </AppShell>,
      );

      const branding = container.querySelector('[data-tour="header-branding"]');
      const svg = branding?.querySelector('svg[aria-hidden="true"]');
      expect(svg).not.toBeNull();
      expect(svg?.getAttribute('width')).toBe('20');
      expect(svg?.getAttribute('height')).toBe('20');
      expect(svg?.getAttribute('viewBox')).toBe('0 0 24 24');
      expect(svg?.querySelectorAll('path').length).toBe(2);
      expect(svg?.querySelectorAll('circle').length).toBe(1);

      const zoomNotice = screen.getByRole('region', { name: 'Display scaling notice' });
      expect(zoomNotice.textContent).toContain('85%');
      await user.click(screen.getByRole('button', { name: 'Dismiss display zoom notice' }));
      expect(screen.queryByRole('region', { name: 'Display scaling notice' })).toBeNull();

      await user.click(screen.getByRole('button', { name: 'Display and theme options' }));
      expect(await axe(container)).toHaveNoViolations();
      await user.click(screen.getByText('Follow Windows'));
      expect(useUIStore.getState().themePreference).toBe('system');

      await user.click(screen.getByLabelText('Fit to screen (85% zoom)'));
      expect(useUIStore.getState().fitToScreenZoom).toBe(false);
      expect(document.documentElement.style.zoom).toBe('');
      expect(await axe(container)).toHaveNoViolations();
    } finally {
      if (origScreen) Object.defineProperty(window, 'screen', origScreen);
      if (origDpr) Object.defineProperty(window, 'devicePixelRatio', origDpr);
      if (origInnerW) Object.defineProperty(window, 'innerWidth', origInnerW);
      document.documentElement.style.zoom = '';
    }
  });

  it('injects single-source Mantine semantic CSS variables for both Light and Dark schemes on App mount', () => {
    const qc = createTestQueryClient();
    const { container } = render(
      <QueryClientProvider client={qc}>
        <EngineProvider>
          <App />
        </EngineProvider>
      </QueryClientProvider>,
    );
    const mantineStyles = Array.from(container.querySelectorAll('style[data-mantine-styles]'))
      .concat(Array.from(document.head.querySelectorAll('style[data-mantine-styles]')))
      .map((el) => el.textContent ?? '')
      .join('\n');
    expect(mantineStyles).toContain('--mantine-color-teal-filled: #0F766E');
    expect(mantineStyles).toContain('--mantine-color-teal-filled: #2DD4BF');
    expect(mantineStyles).toContain('--mantine-primary-color-filled: var(--mantine-color-teal-filled)');
    expect(mantineStyles).toContain('--mantine-color-placeholder: rgb(var(--subtle-foreground))');
    expect(mantineStyles).toContain('--mantine-color-dark-7: #111827');
  });
});
