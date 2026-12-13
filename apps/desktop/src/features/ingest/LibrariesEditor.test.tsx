import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { isTauri } from '@tauri-apps/api/core';
import { open, save } from '@tauri-apps/plugin-dialog';
import { server } from '@/test/setup';
import {
  buildSynonymEntry,
  buildSynonymListResponse,
  getCreateSynonymApiV1LibrariesSynonymsPostMockHandler,
  getImportLibraryCsvApiV1LibrariesImportCsvPostMockHandler,
  getListSynonymsApiV1LibrariesSynonymsGetMockHandler,
  typedProblemResponse,
} from '@/test/mswTyped';
import { renderWithProviders } from '@/test/utils';
import { useUIStore, type ProjectMetadata } from '@/state/useUIStore';
import { showToast } from '@/lib/toast';
import { LibrariesEditor } from './LibrariesEditor';

vi.mock('@tauri-apps/api/core', () => ({ isTauri: vi.fn(() => false) }));
vi.mock('@tauri-apps/plugin-dialog', () => ({ open: vi.fn(), save: vi.fn() }));

function seedProj(id: string, overrides: Partial<ProjectMetadata> = {}): void {
  useUIStore.getState().setSelectedProject(id, {
    id,
    name: id,
    path: `C:/${id}`,
    linkMode: 'dedupe_only',
    activeModelVersion: null,
    isModelApplied: false,
    hasSources: true,
    isProfiled: false,
    isNormalized: false,
    hasModel: false,
    hasPredictions: false,
    hasClusters: false,
    labelCount: 0,
    ...overrides,
  });
}

describe('LibrariesEditor CRUD, filtering, pagination & accessibility', () => {
  beforeEach(() => {
    vi.mocked(isTauri).mockReturnValue(false);
    vi.mocked(save).mockReset();
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('deletes project override, imports CSV, and passes vitest-axe WCAG 2.2 AA checks', async () => {
    const user = userEvent.setup();
    let deletedId = '';
    let importParams = '';
    seedProj('proj_libs');
    server.use(
      getListSynonymsApiV1LibrariesSynonymsGetMockHandler(() =>
        buildSynonymListResponse([
          buildSynonymEntry({ id: 'syn_del_1', category: 'project_custom', term: 'corp', canonical: 'Corporation', scope: 'project' }),
        ]),
      ),
      http.delete('*/api/v1/libraries/synonyms/:id', ({ params }) => {
        deletedId = String(params.id);
        return new HttpResponse(null, { status: 204 });
      }),
      getImportLibraryCsvApiV1LibrariesImportCsvPostMockHandler(({ request }) => {
        importParams = request.url;
        return { count: 5, category: 'project_custom' };
      }),
    );

    const { container } = renderWithProviders(<LibrariesEditor />);
    await user.click(await screen.findByRole('button', { name: 'Delete mapping corp' }));
    await waitFor(() => expect(deletedId).toBe('syn_del_1'));
    expect(await axe(container)).toHaveNoViolations();

    vi.mocked(open).mockResolvedValueOnce('C:/data/synonyms.csv');
    await user.click(screen.getByTestId('import-library-csv-btn'));
    await waitFor(() => expect(importParams).toContain('file_path=C%3A%2Fdata%2Fsynonyms.csv'));
  });

  it('filters/paginates LibrariesEditor, refreshes All (N) after filtered mutation, and surfaces open() dialog errors', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const seenUrls: string[] = [];
    let allTotalServer = 120;
    seedProj('proj_lib_filters');
    server.use(
      getListSynonymsApiV1LibrariesSynonymsGetMockHandler(({ request }) => {
        seenUrls.push(request.url);
        const sp = new URL(request.url).searchParams;
        const scope = sp.get('scope');
        const q = sp.get('query');
        const offset = Number(sp.get('offset') ?? '0');
        if (scope === 'project') {
          return buildSynonymListResponse([
            buildSynonymEntry({ id: 'p1', category: 'project_custom', term: q || 'llc', canonical: 'LLC', scope: 'project' }),
          ]);
        }
        return buildSynonymListResponse(
          [buildSynonymEntry({ id: `g_${String(offset)}`, category: 'company_suffixes', term: `term_${String(offset)}`, canonical: 'Canon', scope: 'global' })],
          { total: allTotalServer },
        );
      }),
      http.delete('*/api/v1/libraries/synonyms/:id', () => {
        allTotalServer = 119;
        return new HttpResponse(null, { status: 204 });
      }),
    );

    renderWithProviders(<LibrariesEditor />);
    expect(await screen.findByText('All (120)')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: 'Next' }));
    expect(await screen.findByText('term_100')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: 'Previous' }));
    expect(await screen.findByText('term_0')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByText('Project Overrides'));
    expect(await screen.findByText('llc')).toBeInstanceOf(HTMLElement);
    fireEvent.change(screen.getByLabelText('Search synonyms'), { target: { value: 'holdings' } });
    await waitFor(() => expect(seenUrls.some((u) => u.includes('query=holdings'))).toBe(true));

    await user.click(await screen.findByRole('button', { name: 'Delete mapping holdings' }));
    expect(await screen.findByText('All (119)')).toBeInstanceOf(HTMLElement);

    vi.mocked(open).mockRejectedValueOnce(new Error('Native dialog crashed'));
    await user.click(screen.getByTestId('import-library-csv-btn'));
    await waitFor(() =>
      expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Failed to open file dialog: Native dialog crashed')),
    );
  });
});

describe('LibrariesEditor override deduplication & conflict replacement', () => {
  beforeEach(() => {
    vi.mocked(isTauri).mockReturnValue(false);
    vi.mocked(save).mockReset();
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('deduplicates synonym overrides, upserts atomically in 1 POST, overrides Global Seeds (LIB-01), and exports CSV (LIB-05)', async () => {
    const user = userEvent.setup();
    server.use(
      getListSynonymsApiV1LibrariesSynonymsGetMockHandler(() =>
        buildSynonymListResponse([
          buildSynonymEntry({ id: '1', category: 'project_custom', term: 'corp', canonical: 'Corporation', scope: 'project' }),
          buildSynonymEntry({ id: '1', category: 'project_custom', term: 'corp_dup_id', canonical: 'DupId', scope: 'project' }),
          buildSynonymEntry({ id: '2', category: 'project_custom', term: 'CORP', canonical: 'Different Canonical', scope: 'project' }),
          buildSynonymEntry({ id: '3', category: 'company_suffixes', term: 'limited', canonical: 'Limited', scope: 'global' }),
        ]),
      ),
    );
    const { unmount } = renderWithProviders(<LibrariesEditor />);
    expect(await screen.findByText('corp')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('limited')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('corp_dup_id')).toBeNull();
    expect(screen.queryByText('Different Canonical')).toBeNull();
    unmount();

    const postBodies: Array<{ category: string; term: string; canonical: string; scope: string }> = [];
    let deleteCalled = false;
    const exportUrls: string[] = [];
    server.use(
      getListSynonymsApiV1LibrariesSynonymsGetMockHandler(() =>
        buildSynonymListResponse(
          [buildSynonymEntry({ id: 'seed_ltd', category: 'company_suffixes', term: 'limited', canonical: 'Limited', scope: 'global' })],
          { total: 150 },
        ),
      ),
      getCreateSynonymApiV1LibrariesSynonymsPostMockHandler(async ({ request }) => {
        const b = (await request.json()) as { category: string; term: string; canonical: string; scope: string };
        postBodies.push(b);
        return buildSynonymEntry({ id: 'syn_ltd', category: b.category, term: b.term, canonical: b.canonical, scope: 'project' });
      }),
      http.delete('*/api/v1/libraries/synonyms/:id', () => {
        deleteCalled = true;
        return new HttpResponse(null, { status: 204 });
      }),
      http.get('*/api/v1/libraries/export-csv', ({ request }) => {
        exportUrls.push(request.url);
        if (new URL(request.url).searchParams.get('destination_path')) {
          return HttpResponse.json({ status: 'exported', path: 'C:/exports/lib.csv', count: 12 });
        }
        return new HttpResponse('category,term,canonical\ncompany_suffixes,limited,Ltd\n', {
          status: 200,
          headers: { 'Content-Type': 'text/csv' },
        });
      }),
    );

    renderWithProviders(<LibrariesEditor />);
    expect(await screen.findByText('Page 1 of 2 (150 entries)')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByTestId('override-seed-limited-btn'));
    expect((screen.getByLabelText('Raw synonym variant') as HTMLInputElement).value).toBe('limited');
    expect((screen.getByLabelText('Synonym category') as HTMLSelectElement).value).toBe('company_suffixes');
    fireEvent.change(screen.getByLabelText('Canonical replacement term'), { target: { value: 'Ltd' } });
    await user.click(screen.getByRole('button', { name: 'Add Override' }));

    await waitFor(() => expect(postBodies).toEqual([{ category: 'company_suffixes', term: 'limited', canonical: 'Ltd', variants: ['limited'], scope: 'project' }]));
    expect(deleteCalled).toBe(false);

    const createObjSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:lib-csv');
    const revokeObjSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    await user.click(screen.getByTestId('export-library-csv-btn'));
    await waitFor(() => expect(exportUrls).toHaveLength(1));
    expect(clickSpy).toHaveBeenCalledTimes(1);
    createObjSpy.mockRestore();
    revokeObjSpy.mockRestore();
    clickSpy.mockRestore();

    vi.mocked(isTauri).mockReturnValue(true);
    vi.mocked(save).mockResolvedValueOnce('C:/exports/lib.csv');
    await user.click(screen.getByTestId('export-library-csv-btn'));
    await waitFor(() => expect(exportUrls).toHaveLength(2));
    expect(exportUrls[1]).toContain('destination_path=C%3A%2Fexports%2Flib.csv');
    vi.mocked(isTauri).mockReturnValue(false);
  });
});

describe('LibrariesEditor race conditions & mutation error handling', () => {
  beforeEach(() => {
    vi.mocked(isTauri).mockReturnValue(false);
    vi.mocked(save).mockReset();
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('aborts and ignores stale out-of-order responses in useLibraries loadEntries', async () => {
    const user = userEvent.setup();
    seedProj('proj_lib_race');
    let firstSignal: AbortSignal | undefined;
    let resolveFirst: (() => void) | undefined;
    let firstHandlerDone = false;
    const firstGate = new Promise<void>((resolve) => {
      resolveFirst = resolve;
    });

    server.use(
      http.get('*/api/v1/libraries/synonyms', async ({ request }) => {
        if (new URL(request.url).searchParams.get('scope') === 'project') {
          return HttpResponse.json(
            buildSynonymListResponse([
              buildSynonymEntry({ id: 'fresh_1', category: 'project_custom', term: 'fresh_project_term', canonical: 'Fresh', scope: 'project' }),
            ]),
          );
        }
        firstSignal = request.signal;
        try {
          await firstGate;
          return HttpResponse.json(
            buildSynonymListResponse(
              [buildSynonymEntry({ id: 'stale_1', category: 'project_custom', term: 'stale_all_term', canonical: 'Stale', scope: 'global' })],
              { total: 99 },
            ),
          );
        } finally {
          firstHandlerDone = true;
        }
      }),
    );

    renderWithProviders(<LibrariesEditor />);
    await waitFor(() => expect(firstSignal).toBeDefined());
    await user.click(screen.getByText('Project Overrides'));
    expect(await screen.findByText('fresh_project_term')).toBeInstanceOf(HTMLElement);
    expect(firstSignal?.aborted).toBe(true);
    resolveFirst?.();
    await waitFor(() => expect(firstHandlerDone).toBe(true));
    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByText('fresh_project_term')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('stale_all_term')).toBeNull();
  });
});

describe('LibrariesEditor mutation error handling & project switch guard', () => {
  beforeEach(() => {
    vi.mocked(isTauri).mockReturnValue(false);
    vi.mocked(save).mockReset();
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('surfaces failed create/delete/import toasts and guards mid-mutation project switch', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const okSpy = vi.spyOn(showToast, 'success');
    let slowAddResolve: ((v: Response) => void) | undefined;
    let failMode = true;
    let postResponses = 0;

    const onMocked = ({ request }: { request: Request }): void => {
      if (request.url.endsWith('/api/v1/libraries/synonyms') && request.method === 'POST') {
        postResponses += 1;
      }
    };
    server.events.on('response:mocked', onMocked);

    seedProj('proj_lib_err_1', { isNormalized: true });
    server.use(
      getListSynonymsApiV1LibrariesSynonymsGetMockHandler(() =>
        buildSynonymListResponse([
          buildSynonymEntry({ id: 'del_err', category: 'project_custom', term: 'inc', canonical: 'Inc', scope: 'project' }),
        ]),
      ),
      http.post('*/api/v1/libraries/synonyms', () =>
        failMode
          ? typedProblemResponse({ status: 500, detail: 'DB locked' })
          : new Promise<Response>((r) => {
              slowAddResolve = r;
            }),
      ),
      http.delete('*/api/v1/libraries/synonyms/:id', () =>
        typedProblemResponse({ status: 500, detail: 'Cannot delete' }),
      ),
      http.post('*/api/v1/libraries/import-csv', () =>
        typedProblemResponse({ status: 400, detail: 'Malformed CSV' }),
      ),
    );

    try {
      renderWithProviders(<LibrariesEditor />);
      await user.click(await screen.findByRole('button', { name: 'Delete mapping inc' }));
      await waitFor(() =>
        expect(errSpy).toHaveBeenCalledWith(
          'Failed to delete library entry: Cannot delete',
          'Remediation: Inspect request parameters and retry.',
        ),
      );

      vi.mocked(open).mockResolvedValueOnce('C:/bad.csv');
      await user.click(screen.getByTestId('import-library-csv-btn'));
      await waitFor(() =>
        expect(errSpy).toHaveBeenCalledWith(
          'Failed to import library CSV: Malformed CSV',
          'Remediation: Inspect request parameters and retry.',
        ),
      );

      fireEvent.change(screen.getByLabelText('Raw synonym variant'), { target: { value: 'llc' } });
      fireEvent.change(screen.getByLabelText('Canonical replacement term'), { target: { value: 'LLC' } });
      await user.click(screen.getByRole('button', { name: 'Add Override' }));
      await waitFor(() =>
        expect(errSpy).toHaveBeenCalledWith(
          'Failed to add synonym override: DB locked',
          'Remediation: Inspect request parameters and retry.',
        ),
      );
      expect(useUIStore.getState().projectMetadata?.isNormalized).toBe(true);

      failMode = false;
      okSpy.mockClear();
      await user.click(screen.getByRole('button', { name: 'Add Override' }));
      await waitFor(() => expect(slowAddResolve).toBeDefined());
      act(() => {
        seedProj('proj_lib_err_2', { isNormalized: true });
      });
      slowAddResolve?.(
        HttpResponse.json(
          buildSynonymEntry({ id: 's_ok', category: 'project_custom', term: 'llc', canonical: 'LLC', scope: 'project' }),
        ),
      );
      await waitFor(() => expect(postResponses).toBe(2));
      await act(async () => {
        await Promise.resolve();
      });
      expect(useUIStore.getState().projectMetadata?.isNormalized).toBe(true);
      expect(okSpy).not.toHaveBeenCalled();
    } finally {
      server.events.removeListener('response:mocked', onMocked);
    }
  });

});

describe('LibrariesEditor fuse:save-active shortcut (W3-S5-06)', () => {
  beforeEach(() => {
    vi.mocked(isTauri).mockReturnValue(false);
    vi.mocked(save).mockReset();
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('submits draft synonym override on fuse:save-active (Ctrl+S) unless a modal is open (W3-S5-06)', async () => {
    const postBodies: unknown[] = [];
    seedProj('proj_lib_save');
    server.use(
      getListSynonymsApiV1LibrariesSynonymsGetMockHandler(() => buildSynonymListResponse([])),
      getCreateSynonymApiV1LibrariesSynonymsPostMockHandler(async ({ request }) => {
        const b = await request.json();
        postBodies.push(b);
        return buildSynonymEntry({ id: 'syn_ctrl_s', category: 'project_custom', term: String(b.term), canonical: String(b.canonical), scope: 'project' });
      }),
    );

    renderWithProviders(<LibrariesEditor />);
    await screen.findByText('No standardization entries found for the selected tier.');

    fireEvent.change(screen.getByLabelText('Raw synonym variant'), { target: { value: 'inc.' } });
    fireEvent.change(screen.getByLabelText('Canonical replacement term'), { target: { value: 'Incorporated' } });

    useUIStore.getState().openModal('about');
    const modalSaveEv = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(modalSaveEv);
    expect(modalSaveEv.defaultPrevented).toBe(false);
    expect(postBodies).toHaveLength(0);

    useUIStore.getState().closeModal();
    const saveEv = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(saveEv);
    expect(saveEv.defaultPrevented).toBe(true);

    await waitFor(() =>
      expect(postBodies).toEqual([
        { category: 'project_custom', term: 'inc.', canonical: 'Incorporated', variants: ['inc.'], scope: 'project' },
      ]),
    );
  });
});
