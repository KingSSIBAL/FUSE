import React, { Suspense, useEffect } from 'react';
import { ErrorBoundary } from 'react-error-boundary';
import { useWindowEvent } from '@mantine/hooks';
import { StageErrorFallback } from '@/components/ui/StageErrorFallback';
import { useEngine } from '@/context/EngineContext';
import { useGlobalHotkeys } from '@/hooks/useGlobalHotkeys';
import { useJobEventSync } from '@/hooks/useJobEventSync';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import { DisplayZoomNotice, NextStepBanner, StalenessBanner, type StalenessBannerProps } from './Banners';
import { CommandPalette } from './CommandPalette';
import { JobBar } from './JobBar';
import { JobDrawer } from './JobDrawer';
import { KeyboardShortcutsModal } from './KeyboardShortcutsModal';
import { StageSidebar } from './StageSidebar';
import { TopBar } from './TopBar';

const LazySqlConsoleModal = React.lazy(() => import('./SqlConsoleModal'));
const LazyDocumentationDrawer = React.lazy(() => import('./DocumentationDrawer'));
const LazyAboutModal = React.lazy(() => import('./AboutModal'));

export { KeyboardShortcutsModal, NextStepBanner, StalenessBanner, TopBar, type StalenessBannerProps };

const isEditableTarget = (el: EventTarget | null): boolean =>
  el instanceof HTMLElement && (['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName) || el.isContentEditable);

function OfflineHelpHotkeys(): null {
  useWindowEvent('keydown', (e: KeyboardEvent) => {
    if (e.defaultPrevented || typeof e.key !== 'string') return;
    const ui = useUIStore.getState();
    const jobs = useJobStore.getState();
    const mod = e.ctrlKey || e.metaKey;
    if (e.key === 'Escape') {
      if (ui.activeModal) {
        e.preventDefault();
        ui.closeModal();
      } else if (jobs.isDrawerOpen) {
        e.preventDefault();
        jobs.setDrawerOpen(false);
      }
      return;
    }
    if (isEditableTarget(e.target)) return;
    if (e.key === 'F1') {
      e.preventDefault();
      ui.openModal('shortcuts', { isContextHelp: true });
      return;
    }
    if (!mod && !e.altKey && e.key === '?') {
      e.preventDefault();
      ui.openModal('shortcuts');
    }
  });
  return null;
}

function OnlineHotkeys(): null {
  useGlobalHotkeys();
  return null;
}

export interface AppShellProps {
  children: React.ReactNode;
}

export function AppShell({ children }: AppShellProps): React.JSX.Element {
  const { status } = useEngine();
  const activeStage = useUIStore((s) => s.activeStage);
  const sqlConsoleOpen = useUIStore((s) => s.activeModal === 'sql_console');
  const docsOpen = useUIStore((s) => s.activeModal === 'docs');
  const aboutOpen = useUIStore((s) => s.activeModal === 'about');
  const openModal = useUIStore((s) => s.openModal);
  const closeModal = useUIStore((s) => s.closeModal);
  const isFocusMode = useUIStore((s) => s.isFocusMode);
  const setSidebarCollapsed = useUIStore((s) => s.setSidebarCollapsed);
  const isLowMemory = useJobStore((s) => s.isLowMemory);
  const hideChrome = isFocusMode && status !== 'error';
  useJobEventSync();

  useEffect(() => {
    if (typeof document !== 'undefined') document.documentElement.classList.toggle('reduce-motion', isLowMemory);
  }, [isLowMemory]);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mql = window.matchMedia('(max-width: 1439px)');
    const onChange = (e: MediaQueryListEvent | MediaQueryList): void => setSidebarCollapsed(e.matches);
    onChange(mql);
    mql.addEventListener('change', onChange);
    return () => mql.removeEventListener('change', onChange);
  }, [setSidebarCollapsed]);

  return (
    <div
      className={
        'flex flex-col h-screen overflow-hidden bg-background text-foreground ' +
        'selection:bg-primary selection:text-primary-foreground'
      }
    >
      {!hideChrome && <TopBar />}
      <div className="flex flex-1 overflow-hidden">
        {!hideChrome && <StageSidebar />}
        <main className="flex-1 flex flex-col overflow-y-auto bg-background scroll-smooth scroll-pt-16 scroll-pb-12">
          <DisplayZoomNotice />
          {status !== 'error' && (
            <>
              <NextStepBanner />
              <StalenessBanner />
            </>
          )}
          <div
            key={activeStage}
            className="flex-1 p-6 max-w-7xl w-full mx-auto transition-opacity duration-150 ease-out"
          >
            <ErrorBoundary FallbackComponent={StageErrorFallback}>{children}</ErrorBoundary>
          </div>
        </main>
      </div>
      {!hideChrome && <JobBar />}
      <JobDrawer />
      <KeyboardShortcutsModal />
      {docsOpen && (
        <Suspense fallback={null}>
          <LazyDocumentationDrawer />
        </Suspense>
      )}
      {aboutOpen && (
        <Suspense fallback={null}>
          <LazyAboutModal
            opened
            onClose={closeModal}
            onOpenDocs={() => openModal('docs', { tab: 'stages', stage: activeStage })}
          />
        </Suspense>
      )}
      {status === 'error' && <OfflineHelpHotkeys />}
      {status === 'online' && (
        <>
          <OnlineHotkeys />
          <CommandPalette />
          {sqlConsoleOpen && (
            <Suspense fallback={null}>
              <LazySqlConsoleModal />
            </Suspense>
          )}
        </>
      )}
    </div>
  );
}
