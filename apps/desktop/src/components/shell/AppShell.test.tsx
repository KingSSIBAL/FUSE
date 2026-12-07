import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, cleanup, fireEvent, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { server } from '@/test/setup';
import {
  buildPagedJobsResponse,
  buildSystemInfoResponse,
  getListJobsApiV1JobsGetMockHandler,
  getSystemInfoApiV1SystemInfoGetMockHandler,
} from '@/test/mswTyped';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { AppShell, KeyboardShortcutsModal } from './AppShell';
import { StageSidebar } from './StageSidebar';
import App from '@/App';
import pkg from '../../../package.json';

function setupShellEnv(): void {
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

async function teardownShellEnv(): Promise<void> {
  cleanup();
  await act(async () => {});
}

describe('AppShell, App connection overlays & hotkey gating', () => {
  beforeEach(setupShellEnv);
  afterEach(teardownShellEnv);

  it('renders TopBar, NextStepBanner, StalenessBanner, StageSidebar badges, and passes vitest-axe', async () => {
    useUIStore.getState().setSelectedProject('proj_shell', {
      id: 'proj_shell',
      name: 'Civic Master',
      path: 'C:/civic',
      linkMode: 'link_and_dedupe',
      activeModelVersion: 2,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });
    useUIStore.getState().setActiveStage('matching', 'blocking');
    useUIStore.getState().setStageStatus('matching', 'stale', 'Normalization macro modified');

    const { container } = renderWithProviders(
      <AppShell>
        <div>Stage Content Body</div>
      </AppShell>,
    );

    expect(await screen.findByText('Civic Master')).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('topbar-seed-badge').textContent).toBe('Seed #42');
    expect(screen.getByText('Model v2 (Unapplied)')).toBeInstanceOf(HTMLElement);
    act(() => {
      useUIStore.getState().updateProjectMetadata({ seed: 99 });
    });
    expect(screen.getByTestId('topbar-seed-badge').textContent).toBe('Seed #99');
    expect(screen.getByRole('region', { name: 'Recommended next step' })).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('alert').textContent).toContain('Normalization macro modified');

    const matchingNav = screen.getByTestId('stage-nav-matching');
    expect(matchingNav.textContent).toContain('Stale');
    const outputsNav = screen.getByTestId('stage-nav-outputs') as HTMLButtonElement;
    expect(outputsNav.disabled).toBe(true);

    for (const label of [
      'Toggle light/dark theme',
      'Export PII-redacted support bundle',
      'Documentation and glossary',
      'Help and shortcuts (F1)',
    ]) {
      expect(screen.getByRole('button', { name: label }).style.getPropertyValue('--ai-size')).toBe('var(--ai-size-md)');
    }
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('App connection overlays & lazy stage Suspense', () => {
  beforeEach(setupShellEnv);
  afterEach(teardownShellEnv);

  it('App syncs dark class on error card in main, invokes retryConnect, and marks AppShell inert while connecting', async () => {
    const user = userEvent.setup();
    await import('@/stages/ProjectsView');
    useUIStore.getState().setTheme('dark');
    const retryConnect = vi.fn(async () => {});
    const EngineContext = await import('@/context/EngineContext');
    const spy = vi.spyOn(EngineContext, 'useEngine').mockReturnValue({
      status: 'error',
      endpoint: null,
      client: null,
      error: new Error('Sidecar crashed'),
      retryConnect,
      isTauriMode: false,
    });

    const { rerender } = renderWithProviders(<App />);
    const alert = screen.getByRole('alert');
    expect(alert.getAttribute('aria-live')).toBe('assertive');
    expect(alert.closest('main')).not.toBeNull();
    expect(alert.className).not.toContain('z-[300]');
    expect(alert.textContent).toContain('Engine Connection Error');
    expect(alert.textContent).toContain('Sidecar crashed');
    expect(document.documentElement.classList.contains('dark')).toBe(true);

    await user.click(screen.getByRole('button', { name: /Retry Connection/i }));
    expect(retryConnect).toHaveBeenCalledTimes(1);

    act(() => {
      useUIStore.getState().openModal('shortcuts');
      useUIStore.getState().setCommandPaletteOpen(true);
    });
    spy.mockReturnValue({
      status: 'connecting',
      endpoint: null,
      client: null,
      error: null,
      retryConnect,
      isTauriMode: false,
    });
    rerender(<App />);
    await act(async () => {});

    const connecting = screen.getByRole('status');
    expect(connecting.getAttribute('aria-live')).toBe('polite');
    expect(connecting.className).toContain('z-[300]');
    const hiddenWrapper = document.querySelector('[aria-hidden="true"]') as HTMLElement | null;
    expect(hiddenWrapper).not.toBeNull();
    expect(Boolean(hiddenWrapper?.inert || hiddenWrapper?.hasAttribute('inert'))).toBe(true);
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(screen.queryByText('Offline Entity-Resolution Workbench')).toBeNull();

    act(() => {
      useUIStore.getState().closeModal();
    });
    spy.mockReturnValue({
      status: 'online',
      endpoint: null,
      client: null,
      error: null,
      retryConnect,
      isTauriMode: false,
    });
    rerender(<App />);
    expect(await screen.findByText('Offline Entity-Resolution Workbench')).toBeInstanceOf(HTMLElement);

    spy.mockRestore();
  });

  it('renders static skeleton placeholder without spinners during App lazy stage Suspense', async () => {
    const EngineContext = await import('@/context/EngineContext');
    const spy = vi.spyOn(EngineContext, 'useEngine').mockReturnValue({
      status: 'online',
      endpoint: null,
      client: null,
      error: null,
      retryConnect: vi.fn(),
      isTauriMode: false,
    });
    useUIStore.getState().setSelectedProject('proj_suspense', {
      id: 'proj_suspense',
      name: 'Suspense Check',
      path: 'C:/suspense',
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
    useUIStore.getState().setActiveStage('matching');

    try {
      const { container } = renderWithProviders(<App />);
      const suspenseSkeleton = screen.queryByRole('status', { name: 'Loading stage workspace' });
      if (suspenseSkeleton) {
        expect(suspenseSkeleton.querySelector('.animate-spin')).toBeNull();
      }
      expect(container.querySelector('main .animate-spin')).toBeNull();
      await screen.findByText(/Matching Rules & Model Training/i, {}, { timeout: 15000 });
    } finally {
      spy.mockRestore();
    }
  }, 25_000);
});

describe('AppShell global hotkey gating & offline error modal access', () => {
  beforeEach(setupShellEnv);
  afterEach(teardownShellEnv);

  it('AppShell suppresses global hotkeys while connecting and enables them once online', async () => {
    const EngineContext = await import('@/context/EngineContext');
    const spy = vi.spyOn(EngineContext, 'useEngine').mockReturnValue({
      status: 'connecting',
      endpoint: null,
      client: null,
      error: null,
      retryConnect: vi.fn(),
      isTauriMode: false,
    });

    const { rerender } = renderWithProviders(
      <AppShell>
        <div>Body</div>
      </AppShell>,
    );
    act(() => {
      for (const init of [{ key: 'k', ctrlKey: true }, { key: 'F1' }, { key: '?' }, { key: 'j', ctrlKey: true }]) {
        window.dispatchEvent(new KeyboardEvent('keydown', { ...init, cancelable: true }));
      }
    });
    expect(useUIStore.getState().activeModal).toBeNull();
    expect(useJobStore.getState().isDrawerOpen).toBe(false);

    spy.mockReturnValue({
      status: 'online',
      endpoint: null,
      client: null,
      error: null,
      retryConnect: vi.fn(),
      isTauriMode: false,
    });
    rerender(
      <AppShell>
        <div>Body</div>
      </AppShell>,
    );
    act(() => {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true, cancelable: true }));
    });
    expect(useUIStore.getState().activeModal).toBe('command_palette');
    await screen.findByRole('combobox', { name: 'Search commands or stages' });

    spy.mockRestore();
  });

  it('opens About, Documentation, and Shortcuts modals via TopBar and F1/? hotkeys when status is error', async () => {
    const user = userEvent.setup();
    const EngineContext = await import('@/context/EngineContext');
    const spy = vi.spyOn(EngineContext, 'useEngine').mockReturnValue({
      status: 'error',
      endpoint: null,
      client: null,
      error: new Error('Sidecar startup timeout'),
      retryConnect: vi.fn(async () => {}),
      isTauriMode: false,
    });

    try {
      const { container } = renderWithProviders(<App />);
      expect(screen.getByRole('alert').textContent).toContain('Sidecar startup timeout');
      expect(await axe(container)).toHaveNoViolations();

      await user.click(screen.getByTestId('topbar-version-about-btn'));
      expect(useUIStore.getState().activeModal).toBe('about');
      expect(await screen.findByText('Reijel C. Agub')).toBeInstanceOf(HTMLElement);

      await user.click(screen.getByTestId('open-docs-btn'));
      expect(useUIStore.getState().activeModal).toBe('docs');
      expect(await screen.findByRole('region', { name: 'Offline documentation and glossary' })).toBeInstanceOf(HTMLElement);

      await user.click(screen.getByRole('button', { name: 'Close documentation drawer' }));
      expect(useUIStore.getState().activeModal).toBeNull();

      act(() => {
        document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'F1', bubbles: true, cancelable: true }));
      });
      expect(useUIStore.getState().activeModal).toBe('shortcuts');
      expect(await screen.findByText('Keyboard Shortcuts & Screen Guide')).toBeInstanceOf(HTMLElement);

      act(() => {
        document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
      });
      expect(useUIStore.getState().activeModal).toBeNull();

      act(() => {
        document.body.dispatchEvent(new KeyboardEvent('keydown', { key: '?', bubbles: true, cancelable: true }));
      });
      expect(useUIStore.getState().activeModal).toBe('shortcuts');

      act(() => {
        document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true, bubbles: true, cancelable: true }));
      });
      expect(useUIStore.getState().activeModal).toBe('shortcuts');
    } finally {
      spy.mockRestore();
    }
  });
});

describe('KeyboardShortcutsModal, matchMedia, StageSidebar a11y & About/Docs triggers', () => {
  beforeEach(setupShellEnv);
  afterEach(teardownShellEnv);

  it('KeyboardShortcutsModal restarts the product tour', async () => {
    const user = userEvent.setup();
    localStorage.setItem('fuse_intro_completed', 'true');
    useUIStore.getState().setSelectedProject('proj_next', {
      id: 'proj_next', name: 'Next', path: 'C:/next', linkMode: 'dedupe_only',
      activeModelVersion: null, isModelApplied: false, hasSources: true, isProfiled: true,
      isNormalized: true, hasModel: false, hasPredictions: false, hasClusters: false, labelCount: 0,
    });
    useUIStore.getState().setActiveStage('matching', 'blocking');
    useUIStore.getState().openModal('shortcuts');

    renderWithProviders(<KeyboardShortcutsModal />);
    expect(await screen.findByText(/Current Screen: Stage 2: Probabilistic Matching/i)).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('button', { name: 'Restart Product Tour' }));
    expect(localStorage.getItem('fuse_intro_completed')).toBeNull();
    expect(useUIStore.getState().activeStage).toBe('projects');
    expect(useUIStore.getState().activeModal).toBe('intro');
  });

  it('AppShell toggles reduce-motion on governor.low_memory and auto-collapses sidebar via matchMedia', () => {
    let listener: ((e: MediaQueryListEvent) => void) | undefined;
    const addEventListener = vi.fn((_ev: string, fn: (e: MediaQueryListEvent) => void) => {
      listener = fn;
    });
    const removeEventListener = vi.fn();
    const origMatchMedia = window.matchMedia;
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: query === '(max-width: 1439px)',
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: query === '(max-width: 1439px)' ? addEventListener : vi.fn(),
      removeEventListener: query === '(max-width: 1439px)' ? removeEventListener : vi.fn(),
      dispatchEvent: vi.fn(),
    }));

    try {
      const { unmount } = renderWithProviders(
        <AppShell>
          <div>Body</div>
        </AppShell>,
      );
      expect(useUIStore.getState().sidebarCollapsed).toBe(true);
      expect(document.documentElement.classList.contains('reduce-motion')).toBe(false);

      act(() => {
        useJobStore.getState().handleJobEvent({ event_type: 'governor.low_memory' });
      });
      expect(document.documentElement.classList.contains('reduce-motion')).toBe(true);

      act(() => {
        useJobStore.getState().dismissLowMemoryAlert();
      });
      expect(document.documentElement.classList.contains('reduce-motion')).toBe(false);

      act(() => {
        listener?.({ matches: false } as MediaQueryListEvent);
      });
      expect(useUIStore.getState().sidebarCollapsed).toBe(false);

      unmount();
      expect(removeEventListener).toHaveBeenCalledTimes(1);
    } finally {
      window.matchMedia = origMatchMedia;
    }
  });

  it('exposes StageSidebar aria-current, status/reason in aria-label, and locked tooltips', async () => {
    const ui = useUIStore.getState();
    ui.setSelectedProject('proj_nav', {
      id: 'proj_nav',
      name: 'Nav Demo',
      path: 'C:/nav',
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
    ui.setActiveStage('matching', 'blocking');

    const { container } = renderWithProviders(<StageSidebar />);
    expect(await axe(container)).toHaveNoViolations();

    const matchingBtn = screen.getByTestId('stage-nav-matching') as HTMLButtonElement;
    expect(matchingBtn.getAttribute('aria-current')).toBe('step');
    expect(matchingBtn.getAttribute('aria-label')).toContain('Ready');

    const reviewBtn = screen.getByTestId('stage-nav-review') as HTMLButtonElement;
    expect(reviewBtn.disabled).toBe(true);
    expect(reviewBtn.getAttribute('aria-current')).toBeNull();
    expect(reviewBtn.getAttribute('aria-label')).toContain('Locked: Score candidate pairs first');

    fireEvent.mouseEnter(reviewBtn.parentElement!);
    expect(await screen.findByText('Score candidate pairs first')).toBeInstanceOf(HTMLElement);
    fireEvent.mouseLeave(reviewBtn.parentElement!);

    act(() => {
      ui.setSidebarCollapsed(true);
    });
    const outputsBtn = screen.getByTestId('stage-nav-outputs') as HTMLButtonElement;
    expect(outputsBtn.disabled).toBe(true);
    fireEvent.mouseEnter(outputsBtn.parentElement!);
    expect(await screen.findByText('Run clustering first')).toBeInstanceOf(HTMLElement);
  });
});

describe('TopBar, DocumentationDrawer & AboutModal navigation', () => {
  beforeEach(setupShellEnv);
  afterEach(teardownShellEnv);

  it('wires TopBar version About button, TopBar Docs button, F1 footer cross-links, and CommandPalette docs/about actions', async () => {
    const user = userEvent.setup();
    useUIStore.getState().setSelectedProject('proj_docs_nav', {
      id: 'proj_docs_nav',
      name: 'Docs Nav',
      path: 'C:/docs_nav',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 2,
    });
    useUIStore.getState().setActiveStage('matching', 'blocking');

    const { container } = renderWithProviders(
      <AppShell>
        <div>Stage Content</div>
      </AppShell>,
    );

    const versionAboutBtn = screen.getByTestId('topbar-version-about-btn');
    expect(versionAboutBtn.getAttribute('aria-label')).toBe(`About FUSE v${pkg.version}`);
    expect(versionAboutBtn.className).toContain('min-h-[28px]');
    await user.click(versionAboutBtn);
    expect(useUIStore.getState().activeModal).toBe('about');

    await user.click(screen.getByTestId('open-docs-btn'));
    expect(useUIStore.getState().activeModal).toBe('docs');
    expect(useUIStore.getState().modalPayload).toEqual({ tab: 'stages', stage: 'matching' });
    const stageCard = await screen.findByTestId('stage-guide-matching');
    expect(stageCard.getAttribute('data-highlighted')).toBe('true');
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByRole('button', { name: 'Close documentation drawer' }));
    expect(useUIStore.getState().activeModal).toBeNull();

    await user.click(screen.getByRole('button', { name: 'Help and shortcuts (F1)' }));
    expect(await screen.findByText('Keyboard Shortcuts & Screen Guide')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Retrain model from completed review round')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: 'About FUSE' }));
    expect(useUIStore.getState().activeModal).toBe('about');

    act(() => {
      useUIStore.getState().openModal('shortcuts');
    });
    await user.click(await screen.findByRole('button', { name: 'Open documentation' }));
    expect(useUIStore.getState().activeModal).toBe('docs');
    expect(useUIStore.getState().modalPayload).toEqual({ tab: 'stages', stage: 'matching' });

    act(() => {
      useUIStore.getState().setCommandPaletteOpen(true);
    });
    const paletteInput = await screen.findByRole('combobox', { name: 'Search commands or stages' });
    fireEvent.change(paletteInput, { target: { value: 'Documentation & Splink Glossary' } });
    fireEvent.keyDown(paletteInput, { key: 'Enter' });
    expect(useUIStore.getState().activeModal).toBe('docs');
    expect(useUIStore.getState().modalPayload).toEqual({ tab: 'stages', stage: 'matching' });

    act(() => {
      useUIStore.getState().setCommandPaletteOpen(true);
    });
    const paletteForAbout = await screen.findByRole('combobox', { name: 'Search commands or stages' });
    fireEvent.change(paletteForAbout, { target: { value: 'About FUSE & Attribution' } });
    fireEvent.keyDown(paletteForAbout, { key: 'Enter' });
    expect(useUIStore.getState().activeModal).toBe('about');
    expect(await screen.findByText('Reijel C. Agub')).toBeInstanceOf(HTMLElement);
  }, 25_000);

  it('lazy-mounts AboutModal from topbar-version-about-btn and switches into DocumentationDrawer via Open documentation', async () => {
    const user = userEvent.setup();
    useUIStore.getState().setSelectedProject('proj_about_docs', {
      id: 'proj_about_docs',
      name: 'About Docs',
      path: 'C:/about_docs',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 1,
    });
    useUIStore.getState().setActiveStage('review', 'queue');

    renderWithProviders(
      <AppShell>
        <div>Review Stage Content</div>
      </AppShell>,
    );

    await user.click(screen.getByTestId('topbar-version-about-btn'));
    expect(await screen.findByText('Reijel C. Agub')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('@KingSSIBAL')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('button', { name: 'Open documentation' }));
    expect(useUIStore.getState().activeModal).toBe('docs');
    expect(useUIStore.getState().modalPayload).toEqual({ tab: 'stages', stage: 'review' });
    const reviewGuide = await screen.findByTestId('stage-guide-review');
    expect(reviewGuide.getAttribute('data-highlighted')).toBe('true');
    expect(screen.queryByText('Creator & lead engineer · Copyright © 2026 Reijel C. Agub')).toBeNull();
  });
});
