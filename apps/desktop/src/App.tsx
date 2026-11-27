import React, { Suspense, lazy, useEffect, useRef } from 'react';
import { ErrorBoundary } from 'react-error-boundary';
import {
  Alert,
  Button,
  Drawer,
  MantineProvider,
  Modal,
  Notification,
  createTheme,
  defaultVariantColorsResolver,
  parseThemeColor,
  type CSSVariablesResolver,
} from '@mantine/core';
import { Notifications } from '@mantine/notifications';
import { RefreshCw, AlertCircle, RotateCcw } from 'lucide-react';
import { useEngine } from './context/EngineContext';
import { useUIStore } from './state/useUIStore';
import { AppShell } from './components/shell/AppShell';
import { StageErrorFallback } from '@/components/ui/StageErrorFallback';

const ProjectsView = lazy(() => import('./stages/ProjectsView').then((m) => ({ default: m.ProjectsView })));
const IngestView = lazy(() => import('./stages/IngestView').then((m) => ({ default: m.IngestView })));
const MatchingView = lazy(() => import('./stages/MatchingView').then((m) => ({ default: m.MatchingView })));
const ReviewView = lazy(() => import('./stages/ReviewView').then((m) => ({ default: m.ReviewView })));
const OutputsView = lazy(() => import('./stages/OutputsView').then((m) => ({ default: m.OutputsView })));

const DARK_SHADES = ['#E5E7EB', '#CBD5E1', '#9CA3AF', '#94A3B8', '#334155', '#1E293B', '#111827', '#111827', '#0B1220', '#060B14'] as const;

type HueSpec = readonly [
  name: string,
  filled: string,
  hover: string,
  contrast: string,
  lightBg: string,
  lightHover: string,
  lightColor: string,
  text?: string,
];

function buildHueCssVariables(specs: readonly HueSpec[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [name, filled, hover, contrast, lightBg, lightHover, lightColor, text] of specs) {
    const textHex = text ?? filled;
    out[`--mantine-color-${name}-filled`] = filled;
    out[`--mantine-color-${name}-filled-hover`] = hover;
    out[`--mantine-color-${name}-filled-contrast`] = contrast;
    out[`--mantine-color-${name}-light`] = lightBg;
    out[`--mantine-color-${name}-light-hover`] = lightHover;
    out[`--mantine-color-${name}-light-color`] = lightColor;
    out[`--mantine-color-${name}-text`] = textHex;
    out[`--mantine-color-${name}-outline`] = textHex;
  }
  return out;
}

const SHARED_SEMANTIC_VARS: Record<string, string> = {
  '--mantine-color-text': 'rgb(var(--foreground))',
  '--mantine-color-body': 'rgb(var(--card))',
  '--mantine-color-dimmed': 'rgb(var(--muted-foreground))',
  '--mantine-color-placeholder': 'rgb(var(--subtle-foreground))',
  '--mantine-color-anchor': 'rgb(var(--primary))',
  '--mantine-color-default': 'rgb(var(--card))',
  '--mantine-color-default-hover': 'rgb(var(--muted))',
  '--mantine-color-default-color': 'rgb(var(--foreground))',
  '--mantine-color-default-border': 'rgb(var(--input))',
  '--mantine-primary-color-filled': 'var(--mantine-color-teal-filled)',
  '--mantine-primary-color-filled-hover': 'var(--mantine-color-teal-filled-hover)',
  '--mantine-primary-color-light': 'var(--mantine-color-teal-light)',
  '--mantine-primary-color-light-hover': 'var(--mantine-color-teal-light-hover)',
  '--mantine-primary-color-light-color': 'var(--mantine-color-teal-light-color)',
};

const LIGHT_HUES: readonly HueSpec[] = [
  ['teal', '#0F766E', '#115E59', '#FFFFFF', 'rgba(15, 118, 110, 0.10)', 'rgba(15, 118, 110, 0.16)', '#115E59'],
  ['red', '#B91C1C', '#991B1B', '#FFFFFF', 'rgba(185, 28, 28, 0.10)', 'rgba(185, 28, 28, 0.15)', '#991B1B'],
  ['blue', '#1D4ED8', '#1E40AF', '#FFFFFF', 'rgba(29, 78, 216, 0.10)', 'rgba(29, 78, 216, 0.15)', '#1E40AF'],
  ['indigo', '#4338CA', '#3730A3', '#FFFFFF', 'rgba(67, 56, 202, 0.10)', 'rgba(67, 56, 202, 0.15)', '#3730A3'],
  ['grape', '#7E22CE', '#6B21A8', '#FFFFFF', 'rgba(126, 34, 206, 0.10)', 'rgba(126, 34, 206, 0.15)', '#6B21A8'],
  ['gray', '#475569', '#334155', '#FFFFFF', 'rgba(71, 85, 105, 0.10)', 'rgba(71, 85, 105, 0.15)', '#334155'],
  ['orange', '#C2410C', '#9A3412', '#FFFFFF', 'rgba(194, 65, 12, 0.10)', 'rgba(194, 65, 12, 0.15)', '#9A3412', '#9A3412'],
  ['yellow', '#92400E', '#78350F', '#FFFFFF', 'rgba(245, 158, 11, 0.16)', 'rgba(245, 158, 11, 0.24)', '#78350F'],
];

const DARK_HUES: readonly HueSpec[] = [
  ['teal', '#2DD4BF', '#5EEAD4', '#042F2E', 'rgba(45, 212, 191, 0.15)', 'rgba(45, 212, 191, 0.22)', '#5EEAD4'],
  ['red', '#F87171', '#FCA5A5', '#111827', 'rgba(248, 113, 113, 0.16)', 'rgba(248, 113, 113, 0.24)', '#FCA5A5'],
  ['blue', '#60A5FA', '#93C5FD', '#0B1220', 'rgba(96, 165, 250, 0.16)', 'rgba(96, 165, 250, 0.24)', '#93C5FD'],
  ['indigo', '#818CF8', '#A5B4FC', '#0B1220', 'rgba(129, 140, 248, 0.16)', 'rgba(129, 140, 248, 0.24)', '#A5B4FC'],
  ['grape', '#C084FC', '#D8B4FE', '#0B1220', 'rgba(192, 132, 252, 0.16)', 'rgba(192, 132, 252, 0.24)', '#D8B4FE'],
  ['gray', '#334155', '#475569', '#F8FAFC', 'rgba(148, 163, 184, 0.16)', 'rgba(148, 163, 184, 0.24)', '#CBD5E1', '#9CA3AF'],
  ['orange', '#FB923C', '#FDBA74', '#0B1220', 'rgba(251, 146, 60, 0.16)', 'rgba(251, 146, 60, 0.24)', '#FDBA74'],
  ['yellow', '#FBBF24', '#FCD34D', '#0B1220', 'rgba(251, 191, 36, 0.16)', 'rgba(251, 191, 36, 0.24)', '#FCD34D'],
];

const DARK_SHADE_VARS: Record<string, string> = Object.fromEntries(
  DARK_SHADES.map((hex, i) => [`--mantine-color-dark-${String(i)}`, hex]),
);

const RESOLVED_LIGHT_VARS: Record<string, string> = {
  '--mantine-primary-color-contrast': '#FFFFFF',
  '--mantine-color-error': '#B91C1C',
  ...SHARED_SEMANTIC_VARS,
  ...buildHueCssVariables(LIGHT_HUES),
};

const RESOLVED_DARK_VARS: Record<string, string> = {
  '--mantine-primary-color-contrast': '#042F2E',
  '--mantine-color-error': '#F87171',
  ...SHARED_SEMANTIC_VARS,
  ...DARK_SHADE_VARS,
  ...buildHueCssVariables(DARK_HUES),
};

const fuseCssVariablesResolver: CSSVariablesResolver = () => ({
  variables: {},
  light: RESOLVED_LIGHT_VARS,
  dark: RESOLVED_DARK_VARS,
});

const fuseTheme = createTheme({
  primaryColor: 'teal',
  primaryShade: { light: 6, dark: 4 },
  fontFamily: "'Inter Variable', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
  fontFamilyMonospace: "'JetBrains Mono Variable', monospace",
  defaultRadius: 'md',
  colors: {
    teal: ['#F0FDFA', '#CCFBF1', '#99F6E4', '#5EEAD4', '#2DD4BF', '#14B8A6', '#0F766E', '#115E59', '#134E4A', '#042F2E'],
    red: ['#FEF2F2', '#FEE2E2', '#FECACA', '#FCA5A5', '#F87171', '#EF4444', '#B91C1C', '#991B1B', '#7F1D1D', '#450A0A'],
    blue: ['#EFF6FF', '#DBEAFE', '#BFDBFE', '#93C5FD', '#60A5FA', '#3B82F6', '#1D4ED8', '#1E40AF', '#1E3A8A', '#172554'],
    indigo: ['#EEF2FF', '#E0E7FF', '#C7D2FE', '#A5B4FC', '#818CF8', '#6366F1', '#4338CA', '#3730A3', '#312E81', '#1E1B4B'],
    grape: ['#FAF5FF', '#F3E8FF', '#E9D5FF', '#D8B4FE', '#C084FC', '#A855F7', '#7E22CE', '#6B21A8', '#581C87', '#3B0764'],
    gray: ['#F8FAFC', '#F1F5F9', '#E2E8F0', '#CBD5E1', '#9CA3AF', '#64748B', '#475569', '#334155', '#1F2937', '#0F172A'],
    orange: ['#FFF7ED', '#FFEDD5', '#FED7AA', '#FDBA74', '#FB923C', '#EA580C', '#C2410C', '#9A3412', '#7C2D12', '#431407'],
    yellow: ['#FFFBEB', '#FEF3C7', '#FDE68A', '#FCD34D', '#FBBF24', '#D97706', '#92400E', '#78350F', '#652B0D', '#451A03'],
    dark: [...DARK_SHADES],
  },
  variantColorResolver: (input) => {
    const resolved = defaultVariantColorsResolver(input);
    const parsed = parseThemeColor({ color: input.color, theme: input.theme });
    if (input.variant === 'filled' && parsed.isThemeColor && parsed.shade === undefined) {
      return {
        ...resolved,
        color: `var(--mantine-color-${parsed.color}-filled-contrast, var(--mantine-color-white))`,
      };
    }
    return resolved;
  },
  components: {
    Modal: Modal.extend({ defaultProps: { closeButtonProps: { 'aria-label': 'Close dialog' } } }),
    Drawer: Drawer.extend({ defaultProps: { closeButtonProps: { 'aria-label': 'Close drawer' } } }),
    Notification: Notification.extend({ defaultProps: { closeButtonProps: { 'aria-label': 'Close notification' } } }),
    Alert: Alert.extend({ defaultProps: { closeButtonLabel: 'Close alert' } }),
  },
});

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
          <div role="status" aria-live="polite" className="fixed inset-0 z-[300] flex flex-col items-center justify-center bg-background/95 p-6">
            <div className="flex flex-col items-center max-w-md text-center space-y-4">
              <RefreshCw className="w-10 h-10 text-primary animate-spin" />
              <h2 className="text-xl font-bold text-foreground">Connecting to FUSE Engine...</h2>
              <p className="text-sm text-muted-foreground">Initializing Windows Job Object supervisor and verifying IPC handshake.</p>
            </div>
          </div>
        )}
        {status === 'error' && (
          <div role="alert" aria-live="assertive" className="fixed inset-0 z-[300] flex flex-col items-center justify-center bg-background/95 p-6">
            <div className="flex flex-col items-center max-w-md text-center space-y-4">
              <AlertCircle className="w-10 h-10 text-destructive" />
              <h2 className="text-xl font-bold text-foreground">Engine Connection Error</h2>
              <p className="text-sm text-muted-foreground">{error?.message || 'Failed to connect to FUSE Engine sidecar.'}</p>
              <Button leftSection={<RotateCcw className="w-4 h-4" />} onClick={() => void retryConnect()}>Retry Connection</Button>
            </div>
          </div>
        )}
        {(status === 'online' || status === 'connecting') && (
          <div ref={shellWrapRef} aria-hidden={status === 'connecting' || undefined}>
            <AppShell>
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
        )}
      </ErrorBoundary>
    </MantineProvider>
  );
}
