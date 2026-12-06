import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildProjectConfig } from '@/test/mswTyped';
import { useUIStore, type ProjectMetadata } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { showToast } from '@/lib/toast';
import { ProfileView } from './ingest/ProfileView';

const seedProj = (id: string, overrides: Partial<ProjectMetadata> = {}) => {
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
};

const resetStoreEnv = () => {
  useUIStore.getState().resetUIStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
  vi.clearAllMocks();
};

describe('ProfileView source selection retention across doneAt refreshes', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('preserves selectedSource across doneAt refreshes in ProfileView and resets on selectedProject change', async () => {
    const user = userEvent.setup();
    let configSettled = 0;
    let profileSettled = 0;

    seedProj('proj_prof_keep', { isProfiled: true });
    server.use(
      http.get('*/api/v1/projects/config', () => {
        configSettled += 1;
        return HttpResponse.json(
          buildProjectConfig({ sources: [{ name: 'src_a' }, { name: 'src_b' }] }),
        );
      }),
      http.get('*/api/v1/profile', ({ request }) => {
        profileSettled += 1;
        const src = new URL(request.url).searchParams.get('source_name') ?? 'src_a';
        return HttpResponse.json({
          source: src,
          columns: [
            {
              column: src === 'src_b' ? 'col_b' : 'col_a',
              dtype: 'VARCHAR',
              total_count: 10,
              null_count: 0,
              distinct_count: 10,
            },
          ],
          sample_rows: [{ val: src }],
        });
      }),
    );

    renderWithProviders(<ProfileView />);
    const tabB = await screen.findByRole('tab', { name: 'src_b' });
    await user.click(tabB);

    expect(await screen.findByText('col_b', { selector: 'td' })).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(configSettled).toBeGreaterThanOrEqual(1);
      expect(profileSettled).toBeGreaterThanOrEqual(2);
    });
    expect(tabB.getAttribute('aria-selected')).toBe('true');

    const prevCfg = configSettled;
    const prevProf = profileSettled;
    act(() => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'job_prof_done', progress: 1, status: 'done' });
    });
    await waitFor(() => {
      expect(configSettled).toBeGreaterThan(prevCfg);
      expect(profileSettled).toBeGreaterThan(prevProf);
    });
    expect(screen.getByRole('tab', { name: 'src_b' }).getAttribute('aria-selected')).toBe('true');
    expect(screen.getByText('col_b', { selector: 'td' })).toBeInstanceOf(HTMLElement);

    const beforeSwitchCfg = configSettled;
    const beforeSwitchProf = profileSettled;
    act(() => {
      seedProj('proj_prof_next', { isProfiled: true });
    });
    await waitFor(() => {
      expect(configSettled).toBeGreaterThan(beforeSwitchCfg);
      expect(profileSettled).toBeGreaterThan(beforeSwitchProf);
      expect(screen.getByRole('tab', { name: 'src_a' }).getAttribute('aria-selected')).toBe('true');
    });
  });
});

describe('ProfileView project switch profile guards and pagination', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('does not fetch old source profile on project switch, resets samplePageIndex, and keeps table on empty search', async () => {
    const user = userEvent.setup();
    const profileCalls: Array<{ project: string | null; source: string | null }> = [];
    const rows = (p: string) =>
      Array.from({ length: 12 }, (_, i) => ({ name: `${p}_${String(i + 1)}` }));

    seedProj('proj_p1', { isProfiled: true });
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              {
                name:
                  useUIStore.getState().selectedProject === 'proj_p2' ? 'new_src' : 'old_src',
              },
            ],
          }),
        ),
      ),
      http.get('*/api/v1/profile', ({ request }) => {
        const src = new URL(request.url).searchParams.get('source_name');
        profileCalls.push({ project: useUIStore.getState().selectedProject, source: src });
        return HttpResponse.json({
          source: src ?? '',
          columns: [
            {
              column: 'name',
              dtype: 'VARCHAR',
              total_count: 12,
              null_count: 0,
              distinct_count: 12,
            },
          ],
        });
      }),
      http.post('*/api/v1/grid/query', async ({ request }) => {
        const body = (await request.json()) as { table_name: string; offset?: number; limit?: number };
        const p = body.table_name.includes('new_src') ? 'new' : 'old';
        const all = rows(p);
        const off = body.offset ?? 0;
        const lim = body.limit ?? 10;
        return HttpResponse.json({
          table_name: body.table_name,
          columns: ['name'],
          rows: all.slice(off, off + lim),
          total_rows: all.length,
        });
      }),
    );

    renderWithProviders(<ProfileView />);
    expect(await screen.findByText('old_1')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('button', { name: 'Next page' }));
    expect(await screen.findByText('Page 2 of 2')).toBeInstanceOf(HTMLElement);

    const searchInput = screen.getByLabelText('Search columns');
    await user.type(searchInput, 'zzz_missing');
    expect(await screen.findByText('No columns match filter')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByTestId('run-profile-btn')).toBeNull();
    expect(screen.queryByText(/No column profiles available/)).toBeNull();

    act(() => {
      seedProj('proj_p2', { isProfiled: true });
    });
    expect(await screen.findByText('new_1')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Page 1 of 2')).toBeInstanceOf(HTMLElement);
    expect(
      profileCalls.filter((c) => c.project === 'proj_p2').map((c) => c.source),
    ).toEqual(['new_src']);
  });
});

describe('ProfileView 500 error toasts and junk confusable badges', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('toasts 500 GET /api/v1/profile errors without preview fallback and renders Junk/Confusables alert badges', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    let failGet = true;
    let previewCalls = 0;
    let configSettled = 0;
    let profileSettled = 0;

    seedProj('proj_prof_500_junk', { isProfiled: true });
    server.use(
      http.get('*/api/v1/projects/config', () => {
        configSettled += 1;
        return HttpResponse.json(buildProjectConfig({ sources: [{ name: 'src_err' }] }));
      }),
      http.get('*/api/v1/sources/:src/preview', () => {
        previewCalls += 1;
        return HttpResponse.json({ rows: [{ dirty_col: 'prev' }] });
      }),
      http.get('*/api/v1/profile', () => {
        profileSettled += 1;
        if (failGet) {
          return HttpResponse.json({ detail: 'Corrupt profile parquet' }, { status: 500 });
        }
        return HttpResponse.json({
          source: 'src_err',
          columns: [
            {
              column: 'dirty_col',
              dtype: 'VARCHAR',
              total_count: 20,
              null_count: 0,
              distinct_count: 15,
              junk_stats: { placeholder_count: 4, mixed_script_count: 3 },
            },
            {
              column: 'clean_col',
              dtype: 'VARCHAR',
              total_count: 20,
              null_count: 0,
              distinct_count: 20,
              junk_stats: { placeholder_count: 0, mixed_script_count: 0 },
            },
          ],
          sample_rows: [{ dirty_col: 'N/A', clean_col: 'ok' }],
        });
      }),
    );

    renderWithProviders(<ProfileView />);
    await waitFor(() => {
      expect(configSettled).toBeGreaterThanOrEqual(1);
      expect(profileSettled).toBeGreaterThanOrEqual(1);
    });
    expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Failed to load profile summary:'));
    expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Corrupt profile parquet'));
    expect(await screen.findByText(/No column profiles available/)).toBeInstanceOf(HTMLElement);
    expect(previewCalls).toBe(0);

    failGet = false;
    act(() => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'job_prof_recovered', progress: 1, status: 'done' });
    });
    await waitFor(() => {
      expect(configSettled).toBeGreaterThanOrEqual(2);
      expect(profileSettled).toBeGreaterThanOrEqual(2);
    });

    const dirtyToggle = await screen.findByRole('button', {
      name: 'Toggle details for dirty_col',
    });
    await user.click(dirtyToggle);
    expect(await screen.findByText('Junk: 4')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Confusables: 3')).toBeInstanceOf(HTMLElement);

    await user.click(dirtyToggle);
    const cleanToggle = screen.getByRole('button', { name: 'Toggle details for clean_col' });
    await user.click(cleanToggle);
    expect(cleanToggle.getAttribute('aria-expanded')).toBe('true');
    expect(screen.queryByText(/Junk:/)).toBeNull();
    expect(screen.queryByText(/Confusables:/)).toBeNull();
  });
});

describe('ProfileView semantic type stale updates on 200 PUT', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('marks matching stale and toasts success on 200 PUT semantic-types', async () => {
    const okSpy = vi.spyOn(showToast, 'success');
    let semPutSettled = 0;
    seedProj('proj_sem_ok_1', { isProfiled: true, isNormalized: true });
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ sources: [{ name: 's1' }] })),
      ),
      http.get('*/api/v1/profile', () =>
        HttpResponse.json({
          source: 's1',
          columns: [{ column: 'email', dtype: 'VARCHAR', suggested_semantic_type: 'person_name', total_count: 10, null_count: 0, distinct_count: 10 }],
          sample_rows: [{ email: 'x@y.z' }],
        }),
      ),
      http.put('*/api/v1/profile/semantic-types', () => {
        semPutSettled += 1;
        return HttpResponse.json({ status: 'ok' });
      }),
    );
    renderWithProviders(<ProfileView />);
    const semSelect = (await screen.findByLabelText('Semantic type for email')) as HTMLSelectElement;
    fireEvent.change(semSelect, { target: { value: 'phone' } });
    await waitFor(() => {
      expect(semPutSettled).toBe(1);
    });
    expect(useUIStore.getState().stageStatuses.matching).toEqual({
      status: 'stale',
      reason: 'Semantic type updated for email',
      origin: 'ingest',
    });
    expect(okSpy).toHaveBeenCalledWith('Updated semantic type for "email" to phone.');
  });
});

describe('ProfileView semantic type project-switch side-effect suppression', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('suppresses late 200 and 500 semantic-types side effects after project switch', async () => {
    const okSpy = vi.spyOn(showToast, 'success');
    const errSpy = vi.spyOn(showToast, 'error');
    const pendingPuts: Array<(v: Response) => void> = [];
    let semPutSettled = 0;
    let configSettled = 0;
    let profileSettled = 0;
    seedProj('proj_sem_ok_1', { isProfiled: true, isNormalized: true });
    server.use(
      http.get('*/api/v1/projects/config', () => {
        configSettled += 1;
        return HttpResponse.json(buildProjectConfig({ sources: [{ name: 's1' }] }));
      }),
      http.get('*/api/v1/profile', () => {
        profileSettled += 1;
        return HttpResponse.json({
          source: 's1',
          columns: [{ column: 'email', dtype: 'VARCHAR', suggested_semantic_type: useUIStore.getState().selectedProject === 'proj_sem_ok_3' ? 'date' : 'person_name', total_count: 10, null_count: 0, distinct_count: 10 }],
          sample_rows: [{ email: 'x@y.z' }],
        });
      }),
      http.put('*/api/v1/profile/semantic-types', () => new Promise<Response>((resolve) => { pendingPuts.push((res) => { semPutSettled += 1; resolve(res); }); })),
    );
    renderWithProviders(<ProfileView />);
    const semSelect = (await screen.findByLabelText('Semantic type for email')) as HTMLSelectElement;
    const prevCfg = configSettled;
    const prevProf = profileSettled;
    fireEvent.change(semSelect, { target: { value: 'email' } });
    await waitFor(() => expect(pendingPuts).toHaveLength(1));
    act(() => seedProj('proj_sem_ok_2', { isProfiled: true, isNormalized: true }));
    pendingPuts[0]?.(HttpResponse.json({ status: 'ok' }));
    await waitFor(() => {
      expect(semPutSettled).toBe(1);
      expect(configSettled).toBeGreaterThan(prevCfg);
      expect(profileSettled).toBeGreaterThan(prevProf);
    });
    expect(okSpy).not.toHaveBeenCalled();
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');

    fireEvent.change(await screen.findByLabelText('Semantic type for email'), { target: { value: 'phone' } });
    await waitFor(() => expect(pendingPuts).toHaveLength(2));
    const prevCfg2 = configSettled;
    const prevProf2 = profileSettled;
    act(() => seedProj('proj_sem_ok_3', { isProfiled: true, isNormalized: true }));
    await waitFor(() => {
      expect(configSettled).toBeGreaterThan(prevCfg2);
      expect(profileSettled).toBeGreaterThan(prevProf2);
      expect((screen.getByLabelText('Semantic type for email') as HTMLSelectElement).value).toBe('date');
    });
    pendingPuts[1]?.(HttpResponse.json({ detail: 'Late semantic 500' }, { status: 500 }));
    await waitFor(() => expect(semPutSettled).toBe(2));
    await act(async () => { await Promise.resolve(); });
    expect(errSpy).not.toHaveBeenCalled();
    expect((screen.getByLabelText('Semantic type for email') as HTMLSelectElement).value).toBe('date');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');
  });
});

describe('ProfileView lazy completeness and column profile charts', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('lazily fetches completeness chart (with All Sources toggle) and column profile chart (with ColumnExpression apply)', async () => {
    const user = userEvent.setup();
    const compSources: Array<string | null> = [];
    const profCalls: Array<{ src: string | null; col: string | null }> = [];

    seedProj('proj_exp', { linkMode: 'link_only', isProfiled: true });

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({ sources: [{ name: 'src_a' }, { name: 'src_b' }] }),
        ),
      ),
      http.get('*/api/v1/profile', () =>
        HttpResponse.json({
          source: 'src_a',
          columns: [
            {
              column: 'postcode',
              dtype: 'VARCHAR',
              total_count: 10,
              null_count: 1,
              distinct_count: 9,
            },
          ],
          sample_rows: [],
        }),
      ),
      http.get('*/api/v1/sources/:src/preview', () => HttpResponse.json({ rows: [] })),
      http.get('*/api/v1/charts/completeness', ({ request }) => {
        compSources.push(new URL(request.url).searchParams.get('source_name'));
        return HttpResponse.json({
          kind: 'completeness',
          spec: {
            mark: 'bar',
            data: { values: [{ column_name: 'postcode', completeness: 0.9 }] },
          },
        });
      }),
      http.get('*/api/v1/charts/profile_column', ({ request }) => {
        const u = new URL(request.url);
        const col = u.searchParams.get('column');
        profCalls.push({ src: u.searchParams.get('source_name'), col });
        return HttpResponse.json({
          kind: 'profile_column',
          spec: { mark: 'bar', data: { values: [{ value: col ?? 'postcode', count: 10 }] } },
        });
      }),
    );

    renderWithProviders(<ProfileView />);
    const showBtn = await screen.findByRole('button', { name: 'Show Completeness Chart' });
    expect(compSources).toEqual([]);
    expect(profCalls).toEqual([]);

    await user.click(showBtn);
    expect(
      await screen.findByRole('heading', { name: 'Splink 5 column completeness chart' }),
    ).toBeInstanceOf(HTMLElement);
    expect(compSources).toEqual(['src_a']);

    await user.click(screen.getByText('All Sources'));
    await waitFor(() => {
      expect(compSources).toEqual(['src_a', '__all__']);
    });

    await user.click(screen.getByRole('button', { name: 'Hide Completeness Chart' }));
    await user.click(screen.getByRole('button', { name: 'Toggle details for postcode' }));
    expect(
      await screen.findByRole('heading', { name: 'Splink 5 profile chart for postcode' }),
    ).toBeInstanceOf(HTMLElement);
    expect(profCalls).toEqual([{ src: 'src_a', col: 'postcode' }]);

    const exprInput = screen.getByLabelText('Profile expression for postcode');
    await user.clear(exprInput);
    await user.type(exprInput, 'substr(postcode, 1, 4)');
    await user.click(screen.getByRole('button', { name: 'Apply' }));

    expect(
      await screen.findByRole('heading', {
        name: 'Splink 5 profile chart for substr(postcode, 1, 4)',
      }),
    ).toBeInstanceOf(HTMLElement);
    expect(profCalls).toEqual([
      { src: 'src_a', col: 'postcode' },
      { src: 'src_a', col: 'substr(postcode, 1, 4)' },
    ]);
  });
});

describe('ProfileView ARIA tablist keyboard navigation', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('implements ARIA tablist without non-tab children, aria-controls="source-profile-tabpanel", and roving keyboard navigation', async () => {
    const user = userEvent.setup();
    seedProj('proj_roving_tabs', { isProfiled: true });
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [{ name: 'src_a' }, { name: 'src_b' }, { name: 'src_c' }],
          }),
        ),
      ),
      http.get('*/api/v1/profile', ({ request }) => {
        const src = new URL(request.url).searchParams.get('source_name') ?? 'src_a';
        return HttpResponse.json({
          source: src,
          columns: [{ column: `col_${src}`, dtype: 'VARCHAR', total_count: 5, null_count: 0, distinct_count: 5 }],
          sample_rows: [],
        });
      }),
    );

    const { container } = renderWithProviders(<ProfileView />);
    const tablist = await screen.findByRole('tablist', { name: 'Source dataset selector' });
    expect(Array.from(tablist.children).every((el) => el.getAttribute('role') === 'tab')).toBe(true);

    const tabA = screen.getByRole('tab', { name: 'src_a' });
    const tabB = screen.getByRole('tab', { name: 'src_b' });
    const tabC = screen.getByRole('tab', { name: 'src_c' });
    const tabpanel = screen.getByRole('tabpanel');
    expect(tabpanel.id).toBe('source-profile-tabpanel');
    expect(tabA.getAttribute('aria-controls')).toBe('source-profile-tabpanel');
    expect(tabA.tabIndex).toBe(0);
    expect(tabB.tabIndex).toBe(-1);
    expect(tabC.tabIndex).toBe(-1);

    tabA.focus();
    await user.keyboard('{ArrowRight}');
    expect(document.activeElement).toBe(tabB);
    expect(tabB.getAttribute('aria-selected')).toBe('true');
    expect(tabB.tabIndex).toBe(0);
    expect(tabA.tabIndex).toBe(-1);

    await user.keyboard('{End}');
    expect(document.activeElement).toBe(tabC);
    expect(tabC.getAttribute('aria-selected')).toBe('true');

    await user.keyboard('{Home}');
    expect(document.activeElement).toBe(tabA);
    expect(tabA.getAttribute('aria-selected')).toBe('true');

    await user.keyboard('{ArrowLeft}');
    expect(document.activeElement).toBe(tabC);
    expect(tabC.getAttribute('aria-selected')).toBe('true');
    expect(await axe(container)).toHaveNoViolations();
  });
});
