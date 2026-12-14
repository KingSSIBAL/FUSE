import React, { Suspense, useEffect, useId } from 'react';
import { ErrorBoundary, type FallbackProps } from 'react-error-boundary';
import { Alert, Button, CloseButton, Group, Modal } from '@mantine/core';
import { useWindowEvent } from '@mantine/hooks';
import { AlertTriangle, Loader2, RotateCcw } from 'lucide-react';
import { StageErrorFallback } from '@/components/ui/StageErrorFallback';
import { useEngine } from '@/context/EngineContext';
import { useGlobalHotkeys } from '@/hooks/useGlobalHotkeys';
import { useJobEventSync } from '@/hooks/useJobEventSync';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import { DisplayZoomNotice, NextStepBanner, StalenessBanner } from './Banners';
import { CommandPalette } from './CommandPalette';
import { JobBar } from './JobBar';
import { JobDrawer } from './JobDrawer';
import { KeyboardShortcutsModal } from './KeyboardShortcutsModal';
import { StageSidebar } from './StageSidebar';
import { TopBar } from './TopBar';

const LazySqlConsoleModal = React.lazy(() => import('./SqlConsoleModal'));
const LazyDocumentationDrawer = React.lazy(() => import('./DocumentationDrawer'));
const LazyAboutModal = React.lazy(() => import('./AboutModal'));

export { KeyboardShortcutsModal, NextStepBanner, StalenessBanner, TopBar };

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

interface ModalErrorFallbackProps extends FallbackProps {
  label: string;
  onDismiss: () => void;
}

function ModalErrorFallback({
  error,
  resetErrorBoundary,
  label,
  onDismiss,
}: ModalErrorFallbackProps): React.JSX.Element {
  const titleId = useId();
  const message =
    error instanceof Error ? error.message : 'An unexpected error occurred while loading this dialog.';
  const handleClose = (): void => {
    onDismiss();
    resetErrorBoundary();
  };
  return (
    <Modal opened onClose={handleClose} withCloseButton={false} aria-labelledby={titleId} centered size="md">
      <div className="space-y-4">
        <div className="flex items-center justify-between gap-2">
          <h2 id={titleId} className="text-sm font-semibold text-foreground">
            {label} Error
          </h2>
          <CloseButton aria-label={`Close ${label} Error`} onClick={handleClose} />
        </div>
        <Alert
          color="red"
          variant="light"
          aria-live="assertive"
          title={`Failed to load ${label}`}
          icon={<AlertTriangle className="w-4 h-4" aria-hidden="true" />}
        >
          <p className="text-xs break-words">{message}</p>
        </Alert>
        <Group justify="flex-end" gap="xs">
          <Button size="xs" variant="default" onClick={handleClose}>
            Close
          </Button>
          <Button size="xs" leftSection={<RotateCcw className="w-3.5 h-3.5" />} onClick={resetErrorBoundary}>
            Retry
          </Button>
        </Group>
      </div>
    </Modal>
  );
}

function ModalLoadingFallback({ label }: { label: string }): React.JSX.Element {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-label={`Loading ${label}`}
      className={
        'fixed bottom-12 right-4 z-[250] flex items-center gap-2 rounded-md border border-border ' +
        'bg-card px-3 py-2 text-xs text-foreground shadow-md'
      }
    >
      <Loader2 className="w-3.5 h-3.5 animate-spin motion-reduce:animate-none text-primary" aria-hidden="true" />
      <span>Loading {label}…</span>
    </div>
  );
}

interface LazyModalBoundaryProps {
  label: string;
  onDismiss: () => void;
  children: React.ReactNode;
}

function LazyModalBoundary({ label, onDismiss, children }: LazyModalBoundaryProps): React.JSX.Element {
  return (
    <ErrorBoundary
      fallbackRender={(props) => <ModalErrorFallback {...props} label={label} onDismiss={onDismiss} />}
    >
      <Suspense fallback={<ModalLoadingFallback label={label} />}>{children}</Suspense>
    </ErrorBoundary>
  );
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
      <a
        href="#main-content"
        className={
          'sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-[400] ' +
          'focus:px-3 focus:py-2 focus:rounded-md focus:bg-primary focus:text-primary-foreground ' +
          'focus:text-sm focus:font-semibold focus:shadow-md ' +
          'focus:outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2 focus:ring-offset-background'
        }
      >
        Skip to main content
      </a>
      {!hideChrome && <TopBar />}
      <div className="flex flex-1 overflow-hidden">
        {!hideChrome && <StageSidebar />}
        <main
          id="main-content"
          tabIndex={-1}
          className="flex-1 flex flex-col overflow-y-auto bg-background scroll-smooth scroll-pt-16 scroll-pb-12 focus:outline-none"
        >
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
        <LazyModalBoundary label="Documentation" onDismiss={closeModal}>
          <LazyDocumentationDrawer />
        </LazyModalBoundary>
      )}
      {aboutOpen && (
        <LazyModalBoundary label="About FUSE" onDismiss={closeModal}>
          <LazyAboutModal
            opened
            onClose={closeModal}
            onOpenDocs={() => openModal('docs', { tab: 'stages', stage: activeStage })}
          />
        </LazyModalBoundary>
      )}
      {status === 'error' && <OfflineHelpHotkeys />}
      {status === 'online' && (
        <>
          <OnlineHotkeys />
          <CommandPalette />
          {sqlConsoleOpen && (
            <LazyModalBoundary label="SQL Console" onDismiss={closeModal}>
              <LazySqlConsoleModal />
            </LazyModalBoundary>
          )}
        </>
      )}
    </div>
  );
}
