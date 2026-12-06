import React, { Suspense, lazy, useEffect, useRef } from 'react';
import { ErrorBoundary } from 'react-error-boundary';
import { Button, MantineProvider } from '@mantine/core';
import { Notifications } from '@mantine/notifications';
import { RefreshCw, AlertCircle, RotateCcw } from 'lucide-react';
import { useEngine } from './context/EngineContext';
import { useUIStore } from './state/useUIStore';
import { AppShell } from './components/shell/AppShell';
import { StageErrorFallback } from '@/components/ui/StageErrorFallback';
import { fuseCssVariablesResolver, fuseTheme } from './theme';

const ProjectsView = lazy(() => import('./stages/ProjectsView').then((m) => ({ default: m.ProjectsView })));
const IngestView = lazy(() => import('./stages/IngestView').then((m) => ({ default: m.IngestView })));
const MatchingView = lazy(() => import('./stages/MatchingView').then((m) => ({ default: m.MatchingView })));
const ReviewView = lazy(() => import('./stages/ReviewView').then((m) => ({ default: m.ReviewView })));
const OutputsView = lazy(() => import('./stages/OutputsView').then((m) => ({ default: m.OutputsView })));

function StageSuspenseSkeleton(): React.JSX.Element {
  return (
    <div role="status" aria-label="Loading stage workspace" className="space-y-4 py-6">
      <div className="h-7 w-56 rounded-md bg-muted" />
      <div className="h-28 w-full rounded-lg border border-border bg-card p-4 space-y-3">
        <div className="h-4 w-1/3 rounded bg-muted" />
        <div className="h-3 w-2/3 rounded bg-muted" />
      </div>
      <div className="h-48 w-full rounded-lg border border-border bg-card p-4 space-y-3">
        <div className="h-4 w-1/4 rounded bg-muted" />
        <div className="h-24 w-full rounded bg-muted/60" />
      </div>
    </div>
  );
}

export default function App(): React.JSX.Element {
  const { status, error, retryConnect } = useEngine();
  const activeStage = useUIStore((s) => s.activeStage);
  const theme = useUIStore((s) => s.theme);
  const shellWrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (typeof document !== 'undefined') {
      document.documentElement.classList.toggle('dark', theme === 'dark');
      document.documentElement.classList.toggle('light', theme === 'light');
    }
  }, [theme]);

  useEffect(() => {
    if (shellWrapRef.current) shellWrapRef.current.inert = status === 'connecting';
  }, [status]);

  return (
    <MantineProvider theme={fuseTheme} cssVariablesResolver={fuseCssVariablesResolver} forceColorScheme={theme}>
      <Notifications position="bottom-right" mb={36} limit={2} />
      <ErrorBoundary FallbackComponent={StageErrorFallback}>
        {status === 'connecting' && (
          <div
            role="status"
            aria-live="polite"
            className="fixed inset-0 z-[300] flex flex-col items-center justify-center bg-background/95 p-6"
          >
            <div className="flex flex-col items-center max-w-md text-center space-y-4">
              <RefreshCw className="w-10 h-10 text-primary animate-spin" />
              <h2 className="text-xl font-bold text-foreground">Connecting to FUSE Engine...</h2>
              <p className="text-sm text-muted-foreground">Initializing Windows Job Object supervisor and verifying IPC handshake.</p>
            </div>
          </div>
        )}
        <div ref={shellWrapRef} aria-hidden={status === 'connecting' || undefined}>
          <AppShell>
            {status === 'error' && (
              <div
                role="alert"
                aria-live="assertive"
                className="flex flex-1 flex-col items-center justify-center py-16 px-6"
              >
                <div className="flex flex-col items-center max-w-md text-center space-y-4 rounded-xl border border-border bg-card p-8 shadow-sm">
                  <AlertCircle className="w-10 h-10 text-destructive" aria-hidden="true" />
                  <h1 className="text-xl font-bold text-foreground">Engine Connection Error</h1>
                  <p className="text-sm text-muted-foreground">
                    {error?.message ||
                      'Failed to connect to FUSE Engine sidecar.'}
                  </p>
                  <Button
                    leftSection={<RotateCcw className="w-4 h-4" />}
                    onClick={() => void retryConnect()}
                  >Retry Connection</Button>
                </div>
              </div>
            )}
            {status === 'online' && (
              <Suspense fallback={<StageSuspenseSkeleton />}>
                {activeStage === 'projects' && <ProjectsView />}
                {activeStage === 'ingest' && <IngestView />}
                {activeStage === 'matching' && <MatchingView />}
                {activeStage === 'review' && <ReviewView />}
                {activeStage === 'outputs' && <OutputsView />}
              </Suspense>
            )}
          </AppShell>
        </div>
      </ErrorBoundary>
    </MantineProvider>
  );
}
