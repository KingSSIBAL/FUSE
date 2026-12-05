import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { DEFAULT_THEME, mergeMantineTheme } from '@mantine/core';
import App from './App';
import { fuseCssVariablesResolver, fuseTheme } from './theme';
import { useUIStore } from './state/useUIStore';
import * as EngineCtx from './context/EngineContext';

describe('theme.ts & App.tsx root states (PA1-A8-10)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    useUIStore.getState().resetUIStore();
  });

  it('resolves light/dark semantic CSS variables and filled theme contrast in fuseTheme', () => {
    const merged = mergeMantineTheme(DEFAULT_THEME, fuseTheme);
    const vars = fuseCssVariablesResolver(merged);
    expect(vars.light['--mantine-primary-color-contrast']).toBe('#FFFFFF');
    expect(vars.dark['--mantine-primary-color-contrast']).toBe('#042F2E');
    expect(vars.light['--mantine-color-teal-filled']).toBe('#0F766E');
    expect(vars.dark['--mantine-color-teal-filled']).toBe('#2DD4BF');

    const filled = merged.variantColorResolver({ color: 'teal', theme: merged, variant: 'filled' });
    expect(filled.color).toContain('--mantine-color-teal-filled-contrast');
    const outline = merged.variantColorResolver({ color: 'teal', theme: merged, variant: 'outline' });
    expect(outline.color).not.toContain('--mantine-color-teal-filled-contrast');
  });

  it('renders connecting and error overlays and invokes retryConnect on Retry Connection', () => {
    const retryConnect = vi.fn(async () => {});
    const useEngineSpy = vi.spyOn(EngineCtx, 'useEngine').mockReturnValue({
      endpoint: null,
      status: 'connecting',
      error: null,
      isTauriMode: false,
      client: null,
      retryConnect,
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const { rerender, unmount } = render(
      <QueryClientProvider client={qc}>
        <App />
      </QueryClientProvider>,
    );
    expect(screen.getByText('Connecting to FUSE Engine...')).toBeInstanceOf(HTMLElement);

    useEngineSpy.mockReturnValue({
      endpoint: null,
      status: 'error',
      error: new Error('Sidecar port unreachable'),
      isTauriMode: false,
      client: null,
      retryConnect,
    });
    rerender(
      <QueryClientProvider client={qc}>
        <App />
      </QueryClientProvider>,
    );
    expect(screen.getByText('Sidecar port unreachable')).toBeInstanceOf(HTMLElement);
    fireEvent.click(screen.getByRole('button', { name: 'Retry Connection' }));
    expect(retryConnect).toHaveBeenCalledTimes(1);
    unmount();
  });
});
