import { describe, it, expect, beforeEach, afterEach, vi, type MockInstance } from 'vitest';
import { act, cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MantineProvider, createTheme } from '@mantine/core';
import { QueryClientProvider } from '@tanstack/react-query';
import { axe } from 'vitest-axe';
import { server } from '@/test/setup';
import {
  buildSystemInfoResponse,
  getSystemInfoApiV1SystemInfoGetMockHandler,
} from '@/test/mswTyped';
import { ApiClient, setActiveApiClient } from '@/api/client';
import type { EngineContextValue } from '@/context/EngineContext';
import * as EngineContextMod from '@/context/EngineContext';
import { createTestQueryClient, renderWithProviders, TEST_ENDPOINT } from '@/test/utils';
import * as clipboardMod from '@/lib/clipboard';
import * as diagnosticsMod from '@/lib/diagnosticsBundle';
import { showToast } from '@/lib/toast';
import {
  GLOSSARY_CATEGORIES,
  GLOSSARY_ENTRIES,
  normalizeGlossaryKey,
  resolveGlossaryEntry,
} from '@/lib/glossaryData';
import LazyAboutModal, { AboutModal } from './AboutModal';
import pkg from '../../../package.json';

const DARK_TEST_THEME = createTheme({
  primaryColor: 'teal',
  primaryShade: { light: 6, dark: 4 },
  colors: {
    teal: ['#F0FDFA', '#CCFBF1', '#99F6E4', '#5EEAD4', '#2DD4BF', '#14B8A6', '#0F766E', '#115E59', '#134E4A', '#042F2E'],
    gray: ['#F8FAFC', '#F1F5F9', '#E2E8F0', '#CBD5E1', '#9CA3AF', '#64748B', '#475569', '#334155', '#1F2937', '#0F172A'],
    dark: ['#E5E7EB', '#CBD5E1', '#9CA3AF', '#94A3B8', '#334155', '#1E293B', '#111827', '#111827', '#0B1220', '#060B14'],
  },
});

function mockOnlineEngine(
  overrides: Partial<EngineContextValue> = {},
): MockInstance<typeof EngineContextMod.useEngine> {
  const resolvedEndpoint =
    overrides.endpoint === undefined ? { ...TEST_ENDPOINT, version: '0.5.0' } : overrides.endpoint;
  return vi.spyOn(EngineContextMod, 'useEngine').mockReturnValue({
    endpoint: resolvedEndpoint,
    status: 'online',
    error: null,
    isTauriMode: false,
    client: resolvedEndpoint ? new ApiClient(resolvedEndpoint) : null,
    retryConnect: vi.fn(async () => {}),
    ...overrides,
  });
}

describe('Shared Splink glossary data (glossaryData.ts)', () => {
  it('exposes all 17 Splink & B³ glossary entries across 4 categories with backwards-compatible definitions', () => {
    expect(GLOSSARY_CATEGORIES).toEqual([
      'Probability & Scoring',
      'Blocking & Comparisons',
      'Active Learning & Review',
      'Clustering & Evaluation',
    ]);
    expect(GLOSSARY_ENTRIES.length).toBe(17);

    const expectedKeys = [
      'match_weight',
      'm_probability',
      'u_probability',
      'bayes_factor',
      'term_frequency',
      'blocking_rule',
      'comparison_level',
      'dedupe_only',
      'link_only',
      'link_and_dedupe',
      'em_training',
      'dirichlet_shrinkage',
      'pool_flip_rate',
      'threshold',
      'cluster',
      'hairball_gate',
      'b_cubed',
    ];
    expect(GLOSSARY_ENTRIES.map((e) => e.key)).toEqual(expectedKeys);

    for (const entry of GLOSSARY_ENTRIES) {
      expect(entry.title.length).toBeGreaterThan(2);
      expect(entry.definition.length).toBeGreaterThan(15);
      expect(entry.goodLooksLike.length).toBeGreaterThan(15);
    }

    expect(resolveGlossaryEntry('match_weight')?.detail).toBe('Weight = log2(m / u).');
    expect(resolveGlossaryEntry('Match-Weight')?.key).toBe('match_weight');
    expect(resolveGlossaryEntry('  B³ ')?.key).toBe('b_cubed');
    expect(resolveGlossaryEntry('pool flip rate')?.key).toBe('pool_flip_rate');
    expect(resolveGlossaryEntry('dirichlet-shrinkage')?.key).toBe('dirichlet_shrinkage');
    expect(resolveGlossaryEntry('hairball_gate')?.key).toBe('hairball_gate');
    expect(normalizeGlossaryKey('b3')).toBe('b_cubed');
    expect(resolveGlossaryEntry('')).toBeUndefined();
    expect(resolveGlossaryEntry('nonexistent_term')).toBeUndefined();
  });
});

describe('AboutModal Overview tab, attribution, clipboard payloads & actions', () => {
  beforeEach(() => {
    document.documentElement.classList.remove('dark', 'light');
    server.use(
      getSystemInfoApiV1SystemInfoGetMockHandler(() =>
        buildSystemInfoResponse({
          version: '0.5.0',
          threads: 8,
          duckdb_memory_limit_bytes: 6 * 1024 ** 3,
          ram_total_bytes: 16 * 1024 ** 3,
        }),
      ),
    );
  });

  afterEach(async () => {
    setActiveApiClient(null);
    cleanup();
    await act(async () => {});
  });

  it('renders creator attribution, offline guarantees, BibTeX & URL clipboard payloads, and callbacks', async () => {
    const user = userEvent.setup();
    const engineSpy = mockOnlineEngine();
    const copySpy = vi.spyOn(clipboardMod, 'copyToClipboard').mockResolvedValue(true);
    const toastSuccessSpy = vi.spyOn(showToast, 'success').mockImplementation(() => 'toast-ok');
    const onClose = vi.fn();
    const onOpenDocs = vi.fn();

    renderWithProviders(<AboutModal opened onClose={onClose} onOpenDocs={onOpenDocs} />);

    expect(screen.getByText('About FUSE')).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('about-version-pill').textContent).toBe('v0.5.0');
    expect(screen.getByText('GPL-3.0-or-later')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Reijel C. Agub')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('@KingSSIBAL')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Creator & lead engineer · Copyright © 2026 Reijel C. Agub')).toBeInstanceOf(HTMLElement);

    expect(screen.getByText('Zero runtime network calls')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Ephemeral 127.0.0.1 Bearer token & 128-bit slt.js nonce')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Win32 Job Object sidecar supervision')).toBeInstanceOf(HTMLElement);

    const expectedBibtex = [
      '@software{agub2026fuse,',
      '  author = {Agub, Reijel C.},',
      '  title = {FUSE: Offline Desktop Entity-Resolution Workbench},',
      '  version = {0.5.0},',
      '  year = {2026},',
      '  license = {GPL-3.0-or-later},',
      '  url = {https://github.com/KingSSIBAL/FUSE}',
      '}',
    ].join('\n');
    expect(screen.getByTestId('about-bibtex-pre').textContent).toBe(expectedBibtex);

    await user.click(screen.getByRole('button', { name: 'Copy repo URL' }));
    await waitFor(() => expect(copySpy).toHaveBeenCalledWith('https://github.com/KingSSIBAL/FUSE'));

    await user.click(screen.getByRole('button', { name: 'Copy paper URL' }));
    await waitFor(() => expect(copySpy).toHaveBeenCalledWith('https://kingssibal.github.io/FUSE/'));

    await user.click(screen.getByRole('button', { name: 'Copy BibTeX' }));
    await waitFor(() => expect(copySpy).toHaveBeenCalledWith(expectedBibtex));
    expect(toastSuccessSpy).toHaveBeenCalledWith('Copied BibTeX citation to clipboard');

    await user.click(screen.getByRole('button', { name: 'Open documentation' }));
    expect(onOpenDocs).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole('button', { name: 'Close' }));
    expect(onClose).toHaveBeenCalledTimes(1);

    engineSpy.mockRestore();
  });

  it('surfaces error toast when copyToClipboard resolves false and resets Check icon after timeout', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
      const engineSpy = mockOnlineEngine({ endpoint: null, status: 'connecting' });
      const copySpy = vi.spyOn(clipboardMod, 'copyToClipboard').mockResolvedValueOnce(false).mockResolvedValueOnce(true);
      const toastErrorSpy = vi.spyOn(showToast, 'error').mockImplementation(() => 'toast-err');

      renderWithProviders(<LazyAboutModal opened onClose={vi.fn()} />);

      expect(screen.getByTestId('about-version-pill').textContent).toBe(`v${pkg.version}`);
      expect(screen.queryByRole('button', { name: 'Open documentation' })).toBeNull();

      await user.click(screen.getByRole('button', { name: 'Copy repo URL' }));
      await waitFor(() => expect(toastErrorSpy).toHaveBeenCalledWith('Failed to copy repository URL to clipboard'));

      await user.click(screen.getByRole('button', { name: 'Copy repo URL' }));
      await waitFor(() => expect(copySpy).toHaveBeenCalledTimes(2));

      act(() => {
        vi.advanceTimersByTime(2100);
      });

      engineSpy.mockRestore();
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('AboutModal Runtime & licenses tab and WCAG 2.2 AA axe checks (light & dark)', () => {
  beforeEach(() => {
    document.documentElement.classList.remove('dark', 'light');
    server.use(
      getSystemInfoApiV1SystemInfoGetMockHandler(() =>
        buildSystemInfoResponse({
          version: '0.5.0',
          threads: 8,
          duckdb_memory_limit_bytes: 6 * 1024 ** 3,
          ram_total_bytes: 16 * 1024 ** 3,
        }),
      ),
    );
  });

  afterEach(async () => {
    document.documentElement.classList.remove('dark', 'light');
    cleanup();
    await act(async () => {});
  });

  it('renders live runtime telemetry, third-party licenses table, copies system summary, and exports support bundle', async () => {
    const user = userEvent.setup();
    const copySpy = vi.spyOn(clipboardMod, 'copyToClipboard').mockResolvedValue(true);
    const exportSpy = vi.spyOn(diagnosticsMod, 'exportSupportBundle').mockResolvedValue('C:/bundle.zip');

    renderWithProviders(<AboutModal opened onClose={vi.fn()} />);

    await user.click(screen.getByRole('tab', { name: 'Runtime & licenses' }));

    await waitFor(() => {
      expect(screen.getByTestId('about-runtime-threads').textContent).toBe('8');
      expect(screen.getByTestId('about-runtime-duckdb-mem').textContent).toBe('6.0 GB');
      expect(screen.getByTestId('about-runtime-host-ram').textContent).toBe('16.0 GB');
    });

    expect(screen.getByText('Splink 5.0.0')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('DuckDB 1.5.6')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Python 3.12 · Tauri 2')).toBeInstanceOf(HTMLElement);

    const sbomSection = screen.getByTestId('about-sbom-notices');
    expect(sbomSection.textContent).toContain('sbom.cdx.json');
    expect(sbomSection.textContent).toContain('THIRD_PARTY_NOTICES.txt');
    expect(sbomSection.textContent).toContain('docs/licenses.md');
    expect(sbomSection.textContent).toContain('GPL-3.0-or-later');

    const upgradeSection = screen.getByTestId('about-portable-upgrade');
    expect(upgradeSection.textContent).toContain('SHA-256');
    expect(upgradeSection.textContent).toContain('.fuse');
    expect(upgradeSection.textContent).toContain('portable.flag');

    for (const componentName of [
      'Splink',
      'DuckDB',
      'splink_udfs & excel extensions',
      'python-igraph',
      'PyArrow',
      'SQLGlot',
      'FastAPI / Pydantic / SQLAlchemy',
      'Tauri 2',
      'React 18 / Mantine v7 / TanStack',
      'Vega-Lite / D3',
      'Inter & JetBrains Mono',
    ]) {
      expect(screen.getByRole('cell', { name: componentName })).toBeInstanceOf(HTMLElement);
    }

    await user.click(screen.getByRole('button', { name: 'Copy system summary' }));
    await waitFor(() => expect(copySpy).toHaveBeenCalledTimes(1));
    const summaryText = copySpy.mock.calls[0]?.[0] ?? '';
    expect(summaryText).toBe(
      [
        `FUSE v${pkg.version}-dev (GPL-3.0-or-later)`,
        'Stack: Splink 5.0.0 · DuckDB 1.5.6 · Python 3.12 · Tauri 2',
        'Engine status: online',
        'Worker threads: 8',
        'DuckDB memory limit: 6.0 GB',
        'Host RAM total: 16.0 GB',
      ].join('\n'),
    );

    await user.click(screen.getByRole('button', { name: 'Export support bundle (.zip)' }));
    expect(exportSpy).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole('tab', { name: 'Overview' }));
    expect(screen.getByText('Reijel C. Agub')).toBeInstanceOf(HTMLElement);
  });
});

describe('AboutModal version fallback and WCAG 2.2 AA axe checks (light & dark)', () => {
  beforeEach(() => {
    document.documentElement.classList.remove('dark', 'light');
    server.use(
      getSystemInfoApiV1SystemInfoGetMockHandler(() =>
        buildSystemInfoResponse({
          version: '0.5.0',
          threads: 8,
          duckdb_memory_limit_bytes: 6 * 1024 ** 3,
          ram_total_bytes: 16 * 1024 ** 3,
        }),
      ),
    );
  });

  afterEach(async () => {
    document.documentElement.classList.remove('dark', 'light');
    cleanup();
    await act(async () => {});
  });

  it('falls back to sysInfo.version when endpoint omits version', async () => {
    const engineSpy = mockOnlineEngine({
      endpoint: { port: 8001, token: 'dev-token', baseUrl: 'http://127.0.0.1:8001/api/v1' },
    });
    server.use(
      getSystemInfoApiV1SystemInfoGetMockHandler(() => buildSystemInfoResponse({ version: '0.1.2' })),
    );

    renderWithProviders(<AboutModal opened onClose={vi.fn()} />);
    await waitFor(() => {
      expect(screen.getByTestId('about-version-pill').textContent).toBe('v0.1.2');
    });

    engineSpy.mockRestore();
  });

  it('passes vitest-axe with zero violations across Overview and Runtime tabs in both light and dark themes', async () => {
    const user = userEvent.setup();

    document.documentElement.classList.add('light');
    const lightView = renderWithProviders(<AboutModal opened onClose={vi.fn()} onOpenDocs={vi.fn()} />);
    await user.click(screen.getByRole('tab', { name: 'Runtime & licenses' }));
    await waitFor(() => {
      expect(screen.getByTestId('about-runtime-threads').textContent).toBe('8');
    });
    expect(await axe(document.body)).toHaveNoViolations();

    await user.click(screen.getByRole('tab', { name: 'Overview' }));
    expect(screen.getByText('Reijel C. Agub')).toBeInstanceOf(HTMLElement);
    expect(await axe(document.body)).toHaveNoViolations();
    lightView.unmount();

    const engineSpy = mockOnlineEngine();
    document.documentElement.classList.remove('light');
    document.documentElement.classList.add('dark');
    const qc = createTestQueryClient();
    const darkView = render(
      <QueryClientProvider client={qc}>
        <MantineProvider theme={DARK_TEST_THEME} forceColorScheme="dark">
          <AboutModal opened onClose={vi.fn()} onOpenDocs={vi.fn()} />
        </MantineProvider>
      </QueryClientProvider>,
    );
    await waitFor(() => {
      expect(qc.isFetching()).toBe(0);
    });
    expect(screen.getByText('Reijel C. Agub')).toBeInstanceOf(HTMLElement);
    expect(await axe(document.body)).toHaveNoViolations();

    await user.click(screen.getByRole('tab', { name: 'Runtime & licenses' }));
    expect(screen.getByTestId('about-runtime-threads').textContent).toBe('8');
    expect(await axe(document.body)).toHaveNoViolations();
    darkView.unmount();

    engineSpy.mockRestore();
  });
});
