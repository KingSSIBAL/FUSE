import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, cleanup, fireEvent, screen, waitFor } from '@testing-library/react';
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
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { GLOSSARY_ENTRIES } from '@/lib/glossaryData';
import { DocumentationDrawer } from './DocumentationDrawer';
import * as clipboardMod from '@/lib/clipboard';
import * as diagMod from '@/lib/diagnosticsBundle';
import { showToast } from '@/lib/toast';
import App from '@/App';

const EXPECTED_GLOSSARY_KEYS = [
  'match_weight',
  'm_probability',
  'u_probability',
  'bayes_factor',
  'blocking_rule',
  'comparison_level',
  'term_frequency',
  'em_training',
  'threshold',
  'cluster',
  'dedupe_only',
  'link_only',
  'link_and_dedupe',
  'b_cubed',
  'pool_flip_rate',
  'dirichlet_shrinkage',
  'hairball_gate',
] as const;

function resetDocsEnv(): void {
  localStorage.setItem('fuse_intro_completed', 'true');
  document.documentElement.classList.remove('dark', 'light', 'reduce-motion');
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  server.use(
    getSystemInfoApiV1SystemInfoGetMockHandler(() => buildSystemInfoResponse()),
    getListJobsApiV1JobsGetMockHandler(() => buildPagedJobsResponse()),
  );
}

async function cleanupDocsEnv(): Promise<void> {
  vi.restoreAllMocks();
  cleanup();
  await act(async () => {});
}

describe('DocumentationDrawer tabs, deep-linking, search & SQL actions', () => {
  beforeEach(resetDocsEnv);
  afterEach(cleanupDocsEnv);

  it('renders Quickstart 5 steps, all 5 Stage guides with active highlight, and all 17 Splink glossary terms', async () => {
    const user = userEvent.setup();
    useUIStore.getState().setSelectedProject('proj_docs', {
      id: 'proj_docs',
      name: 'Docs Project',
      path: 'C:/docs',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 5,
    });
    useUIStore.getState().setActiveStage('review', 'queue');
    useUIStore.getState().openModal('docs', { tab: 'quickstart' });

    renderWithProviders(<DocumentationDrawer />);

    expect(screen.getByRole('heading', { name: /Create a workspace or load a Splink 5 preset/i })).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('heading', { name: /@distinct_values macros/i })).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('heading', { name: /sentinel-hoisted comparisons, and fast EM/i })).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('heading', { name: /Adjudicate uncertain pairs in Focus Mode until pool_flip_rate < 1%/i })).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('heading', { name: /OWASP-sanitized exports/i })).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('tab', { name: /Stage guides/i }));
    for (const stageId of ['projects', 'ingest', 'matching', 'review', 'outputs'] as const) {
      expect(screen.getByTestId(`stage-guide-${stageId}`)).toBeInstanceOf(HTMLElement);
    }
    expect(screen.getByTestId('stage-guide-review').getAttribute('data-highlighted')).toBe('true');
    expect(screen.getByTestId('stage-guide-projects').getAttribute('data-highlighted')).toBe('false');

    await user.click(screen.getByRole('tab', { name: /Splink glossary/i }));
    expect(GLOSSARY_ENTRIES).toHaveLength(17);
    for (const key of EXPECTED_GLOSSARY_KEYS) {
      expect(screen.getByTestId(`glossary-card-${key}`)).toBeInstanceOf(HTMLElement);
    }

    await user.click(screen.getByRole('tab', { name: /Stage guides/i }));
    const goButtons = screen.getAllByRole('button', { name: 'Go to stage' });
    await user.click(goButtons[0]!);
    expect(useUIStore.getState().activeStage).toBe('projects');
    expect(useUIStore.getState().activeModal).toBeNull();
  });

  it('deep-links from GlossaryTerm Learn more into Splink glossary tab and highlights + scrolls to target term', async () => {
    const user = userEvent.setup();
    const scrollSpy = vi.fn();
    const origScroll = HTMLElement.prototype.scrollIntoView;
    HTMLElement.prototype.scrollIntoView = scrollSpy;

    try {
      renderWithProviders(
        <div>
          <GlossaryTerm term="pool_flip_rate" displayText="Pool flip rate" />
          <DocumentationDrawer />
        </div>,
      );

      expect(screen.queryByRole('region', { name: 'Offline documentation and glossary' })).toBeNull();
      await user.click(screen.getByRole('button', { name: 'Pool flip rate' }));
      await user.click(screen.getByRole('button', { name: /Learn more/i }));

      expect(screen.getByRole('region', { name: 'Offline documentation and glossary' })).toBeInstanceOf(HTMLElement);
      const glossaryTab = screen.getByRole('tab', { name: /Splink glossary/i });
      expect(glossaryTab.getAttribute('aria-selected')).toBe('true');

      const card = screen.getByTestId('glossary-card-pool_flip_rate');
      expect(card.getAttribute('data-highlighted')).toBe('true');
      expect(card.textContent).toContain('Selected term');
      expect(scrollSpy).toHaveBeenCalled();
    } finally {
      HTMLElement.prototype.scrollIntoView = origScroll;
    }
  });

  it('filters across guides and glossary in real time and clears empty-search state cleanly', async () => {
    const user = userEvent.setup();
    useUIStore.getState().openModal('docs', { tab: 'stages', stage: 'projects' });

    renderWithProviders(<DocumentationDrawer />);
    const searchInput = screen.getByRole('textbox', { name: 'Search documentation and glossary' }) as HTMLInputElement;

    fireEvent.change(searchInput, { target: { value: 'm_hat = (n_pos + 20.0' } });
    const glossaryTab = screen.getByRole('tab', { name: /Splink glossary/i });
    expect(glossaryTab.getAttribute('aria-selected')).toBe('true');
    expect(screen.getByTestId('glossary-card-dirichlet_shrinkage')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByTestId('glossary-card-match_weight')).toBeNull();

    await user.click(screen.getByRole('button', { name: 'Clear documentation search' }));
    expect(searchInput.value).toBe('');
    expect(screen.getByTestId('glossary-card-match_weight')).toBeInstanceOf(HTMLElement);

    fireEvent.change(searchInput, { target: { value: 'nonexistent_token_9999' } });
    expect(screen.getByText(/No guides, glossary terms, or SQL views match/i)).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: 'Clear search filter' }));
    expect(searchInput.value).toBe('');
    expect(screen.getByTestId('glossary-card-b_cubed')).toBeInstanceOf(HTMLElement);
  });
});

describe('DocumentationDrawer SQL actions, bundle export & Light/Dark WCAG 2.2 AA', () => {
  beforeEach(resetDocsEnv);
  afterEach(cleanupDocsEnv);

  it('copies DuckDB view sample SQL with toast feedback, exports support bundle, and opens SQL console or About modal', async () => {
    const user = userEvent.setup();
    const copySpy = vi.spyOn(clipboardMod, 'copyToClipboard').mockResolvedValueOnce(true).mockResolvedValueOnce(false);
    const toastOk = vi.spyOn(showToast, 'success').mockReturnValue('ok');
    const toastErr = vi.spyOn(showToast, 'error').mockReturnValue('err');
    const bundleSpy = vi.spyOn(diagMod, 'exportSupportBundle').mockResolvedValue(null);

    useUIStore.getState().setSelectedProject('proj_sql_docs', {
      id: 'proj_sql_docs',
      name: 'SQL Docs',
      path: 'C:/sqldocs',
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
    useUIStore.getState().openModal('docs', { tab: 'sql' });

    renderWithProviders(<DocumentationDrawer />);

    for (const viewPattern of [
      'profile_<source>',
      'norm_<source>',
      'tf_<col>',
      'clusters / clusters_v<N>',
      'scored_pairs / scored_v<N>',
    ]) {
      expect(screen.getByText(viewPattern)).toBeInstanceOf(HTMLElement);
    }
    expect(screen.queryByTestId('copy-sql-labels_current')).toBeNull();
    expect(screen.getByText('Clerical labels added or imported (labels_current)')).toBeInstanceOf(HTMLElement);
    expect(screen.getByRole('table')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/4 GB–8 GB RAM/i)).toBeInstanceOf(HTMLElement);

    const copyProfileBtn = screen.getByTestId('copy-sql-profile');
    await user.click(copyProfileBtn);
    await waitFor(() => expect(copySpy).toHaveBeenCalledTimes(1));
    expect(copySpy.mock.calls[0]?.[0]).toContain('FROM profile_default');
    expect(toastOk).toHaveBeenCalledWith('Sample SQL query copied to clipboard');
    expect(copyProfileBtn.textContent).toContain('Copied');

    await user.click(screen.getByTestId('copy-sql-scored_pairs'));
    await waitFor(() => expect(toastErr).toHaveBeenCalledWith('Failed to copy SQL query to clipboard'));
    expect(copySpy.mock.calls[1]?.[0]).toBe(
      'SELECT source_dataset_l, unique_id_l, source_dataset_r, unique_id_r, match_weight, match_probability FROM scored_pairs ORDER BY match_weight DESC LIMIT 50;',
    );

    await user.click(screen.getByRole('button', { name: /Export support bundle \(\.zip\)/i }));
    expect(bundleSpy).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole('button', { name: 'Open SQL console' }));
    expect(useUIStore.getState().activeModal).toBe('sql_console');

    act(() => {
      useUIStore.getState().openModal('docs', { tab: 'quickstart' });
    });
    await user.click(await screen.findByRole('button', { name: 'About FUSE' }));
    expect(useUIStore.getState().activeModal).toBe('about');
  });

  it('passes vitest-axe with zero violations across all tabs in both Light and Dark themes', async () => {
    const user = userEvent.setup();
    await import('@/stages/ProjectsView');
    const EngineContext = await import('@/context/EngineContext');
    const spy = vi.spyOn(EngineContext, 'useEngine').mockReturnValue({
      status: 'online',
      endpoint: { port: 8001, token: 'tok', baseUrl: 'http://127.0.0.1:8001/api/v1', version: '0.1.0' },
      client: null,
      error: null,
      retryConnect: vi.fn(),
      isTauriMode: false,
    });

    try {
      useUIStore.getState().setTheme('light');
      useUIStore.getState().openModal('docs', { tab: 'quickstart' });
      const { container } = renderWithProviders(<App />);
      await screen.findByRole('dialog', { name: /Documentation & Splink glossary/i });
      await screen.findByRole('region', { name: 'Offline documentation and glossary' });
      expect(await axe(container)).toHaveNoViolations();

      await user.click(screen.getByRole('tab', { name: /Stage guides/i }));
      expect(await axe(container)).toHaveNoViolations();

      await user.click(screen.getByRole('tab', { name: /Splink glossary/i }));
      expect(await axe(container)).toHaveNoViolations();

      await user.click(screen.getByRole('tab', { name: /SQL & troubleshooting/i }));
      expect(await axe(container)).toHaveNoViolations();

      act(() => {
        useUIStore.getState().setTheme('dark');
      });
      expect(document.documentElement.classList.contains('dark')).toBe(true);
      expect(await axe(container)).toHaveNoViolations();

      await user.click(screen.getByRole('tab', { name: /Splink glossary/i }));
      expect(await axe(container)).toHaveNoViolations();
    } finally {
      spy.mockRestore();
    }
  }, 30_000);
});
