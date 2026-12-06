import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildJobSubmitResponse, buildProjectConfig } from '@/test/mswTyped';
import { useUIStore, type ProjectMetadata } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { showToast } from '@/lib/toast';
import { IngestView } from './IngestView';
import { ColumnMappingEditor, buildLoadedPairs } from './ingest/ColumnMappingEditor';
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

describe('ColumnMappingEditor cross-source column alignment', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('aligns cross-source columns & displays column profiles in IngestView', async () => {
    const user = userEvent.setup();
    const savedMappings: Array<Record<string, unknown>> = [];
    seedProj('proj_link', { name: 'Linkage Demo', linkMode: 'link_only', isProfiled: true });
    useUIStore.getState().setActiveSubStep('ingest', 'mapping');

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              {
                name: 'src_a',
                columns: ['first_name', 'surname'],
                mapping: { first_name: 'first_name', surname: 'surname' },
              },
              {
                name: 'src_b',
                columns: ['given_name', 'family_name'],
                mapping: { given_name: 'first_name', family_name: 'surname' },
              },
            ],
          }),
        ),
      ),
      http.get('*/api/v1/tables/:table/schema', ({ params }) =>
        HttpResponse.json({
          columns: String(params.table).includes('a')
            ? [{ name: 'first_name' }, { name: 'surname' }]
            : [{ name: 'given_name' }, { name: 'family_name' }],
        }),
      ),
      http.put('*/api/v1/sources/mapping', async ({ request }) => {
        savedMappings.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
      http.get('*/api/v1/profile', () =>
        HttpResponse.json({
          source: 'src_a',
          columns: [
            {
              column: 'first_name',
              dtype: 'VARCHAR',
              total_count: 100,
              null_count: 2,
              distinct_count: 85,
            },
          ],
        }),
      ),
      http.post('*/api/v1/grid/query', () =>
        HttpResponse.json({
          table_name: 'src_src_a',
          columns: ['first_name'],
          rows: [{ first_name: 'Alice' }],
          total_rows: 1,
        }),
      ),
    );

    renderWithProviders(<IngestView />);
    expect(await screen.findByText('Cross-Source Column Alignment')).toBeInstanceOf(HTMLElement);
    const saveBtn = await screen.findByTestId('save-column-mappings-btn');
    await waitFor(() => {
      expect((saveBtn as HTMLButtonElement).disabled).toBe(false);
    });
    const canonInput = screen.getByLabelText('Canonical column name for first_name');
    fireEvent.change(canonInput, { target: { value: 'person_given_name' } });
    const saveEv = new CustomEvent('fuse:save-active', { cancelable: true });
    act(() => {
      window.dispatchEvent(saveEv);
    });
    expect(saveEv.defaultPrevented).toBe(true);
    await waitFor(() => {
      expect(savedMappings).toEqual([
        { source_name: 'src_a', mapping: { first_name: 'person_given_name', surname: 'surname' } },
        { source_name: 'src_b', mapping: { given_name: 'person_given_name', family_name: 'surname' } },
      ]);
      expect(saveBtn.hasAttribute('data-loading')).toBe(false);
    });

    await user.click(screen.getByRole('tab', { name: 'Profile' }));
    expect(await screen.findByText('Column Quality Profile')).toBeInstanceOf(HTMLElement);
    expect((await screen.findAllByText('98.0%')).length).toBeGreaterThanOrEqual(1);
    expect(await screen.findByText('Alice')).toBeInstanceOf(HTMLElement);
  });
});

describe('ProfileView WCAG single-source compliance', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('omits role="tabpanel" for single-source dataset in ProfileView (WCAG 2.2 AA)', async () => {
    seedProj('proj_single', { name: 'Single Source Demo', isProfiled: true });
    useUIStore.getState().setActiveSubStep('ingest', 'profile');

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ sources: [{ name: 'single_table' }] })),
      ),
      http.get('*/api/v1/profile', () =>
        HttpResponse.json({
          source: 'single_table',
          columns: [
            {
              column: 'id',
              dtype: 'INTEGER',
              total_count: 50,
              null_count: 0,
              distinct_count: 50,
            },
          ],
          sample_rows: [{ id: 1 }],
        }),
      ),
    );

    const { container } = renderWithProviders(<IngestView />);
    expect(await screen.findByText(/Sample Records Preview \(single_table\)/)).toBeInstanceOf(
      HTMLElement,
    );
    expect(await screen.findByText('id', { selector: 'td' })).toBeInstanceOf(HTMLElement);
    expect(screen.queryByRole('tablist', { name: 'Source dataset selector' })).toBeNull();
    expect(container.querySelector('div[role="tabpanel"]:not([id])')).toBeNull();
  });
});

describe('ProfileView background profiling error recovery', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('recovers from POST /api/v1/profile 500 error and registers background profiling job_id on success', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    let failProf = true;
    let profileSettled = 0;
    let getProfSettled = 0;
    let previewSettled = 0;

    seedProj('proj_prof', { name: 'Profiling Demo' });
    useUIStore.getState().setActiveSubStep('ingest', 'profile');

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ sources: [{ name: 'src_profile' }] })),
      ),
      http.get('*/api/v1/profile', () => {
        getProfSettled += 1;
        return HttpResponse.json({ source: 'src_profile', columns: [], sample_rows: [] });
      }),
      http.get('*/api/v1/sources/:src/preview', () => {
        previewSettled += 1;
        return HttpResponse.json({ rows: [] });
      }),
      http.post('*/api/v1/profile', () => {
        profileSettled += 1;
        if (failProf) {
          return HttpResponse.json({ detail: 'DuckDB OOM' }, { status: 500 });
        }
        return HttpResponse.json(
          buildJobSubmitResponse({ job_id: 'job_prof_abc123' }),
          { status: 202 },
        );
      }),
    );

    renderWithProviders(<IngestView />);
    const runBtn = await screen.findByTestId('run-profile-btn');
    await waitFor(() => {
      expect(getProfSettled).toBeGreaterThanOrEqual(1);
    });
    expect(previewSettled).toBe(0);

    await user.click(runBtn);
    await waitFor(() => {
      expect(profileSettled).toBe(1);
      expect(runBtn.hasAttribute('data-loading')).toBe(false);
    });
    expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('DuckDB OOM'));
    expect(useJobProgressStore.getState().activeJobId).toBeNull();

    failProf = false;
    await user.click(runBtn);
    await waitFor(() => {
      expect(profileSettled).toBe(2);
      expect(runBtn.hasAttribute('data-loading')).toBe(false);
      expect(useJobProgressStore.getState().activeJobId).toBe('job_prof_abc123');
      expect(useJobProgressStore.getState().status).toBe('queued');
    });
  });
});

describe('ProfileView semantic-type rollback across source switches', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('guards semantic-type rollback across source switches in ProfileView', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    let semPutSettled = false;
    let resolveSemPut: ((v: Response) => void) | undefined;

    seedProj('proj_sem_1', { isProfiled: true, isNormalized: true });

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_a', unique_id_col: 'id' },
              { name: 'src_b', unique_id_col: 'id' },
            ],
          }),
        ),
      ),
      http.get('*/api/v1/profile', ({ request }) => {
        const src = new URL(request.url).searchParams.get('source_name') ?? 'src_a';
        return HttpResponse.json({
          source: src,
          columns: [
            {
              column: 'email',
              dtype: 'VARCHAR',
              suggested_semantic_type: src === 'src_b' ? 'email' : 'person_name',
              total_count: 10,
              null_count: 0,
              distinct_count: 10,
            },
          ],
          sample_rows: [{ email: 'x@y.z' }],
        });
      }),
      http.put('*/api/v1/profile/semantic-types', () => {
        return new Promise<Response>((resolve) => {
          resolveSemPut = (res: Response) => {
            semPutSettled = true;
            resolve(res);
          };
        });
      }),
    );

    renderWithProviders(<ProfileView />);
    const semSelect = (await screen.findByLabelText('Semantic type for email')) as HTMLSelectElement;
    expect(semSelect.value).toBe('person_name');
    fireEvent.change(semSelect, { target: { value: 'phone' } });
    await waitFor(() => {
      expect(resolveSemPut).toBeDefined();
    });

    await user.click(screen.getByRole('tab', { name: 'src_b' }));
    await waitFor(() => {
      const selectB = screen.getByLabelText('Semantic type for email') as HTMLSelectElement;
      expect(selectB.value).toBe('email');
    });

    resolveSemPut?.(HttpResponse.json({ detail: 'Failed' }, { status: 500 }));
    await waitFor(() => {
      expect(semPutSettled).toBe(true);
    });

    expect((screen.getByLabelText('Semantic type for email') as HTMLSelectElement).value).toBe('email');
    expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Failed to update semantic type:'));
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');
  });
});

describe('ProfileView empty sources recovery from 500', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('guards empty sources and recovers ProfileView from GET /api/v1/projects/config 500 errors', async () => {
    let profileCalledForDefault = false;
    let cfgMode: 'empty' | 'fail' | 'ok' = 'empty';
    let cfgSettled = 0;
    let profSettled = 0;

    server.use(
      http.get('*/api/v1/projects/config', () => {
        cfgSettled += 1;
        if (cfgMode === 'fail') {
          return HttpResponse.json({ detail: 'Config read error' }, { status: 500 });
        }
        return HttpResponse.json(
          buildProjectConfig({
            sources: cfgMode === 'ok' ? [{ name: 'src_rec' }] : [],
          }),
        );
      }),
      http.get('*/api/v1/profile', ({ request }) => {
        profSettled += 1;
        if (new URL(request.url).searchParams.get('source_name') === 'default') {
          profileCalledForDefault = true;
        }
        return HttpResponse.json({
          source: 'src_rec',
          columns: [
            { column: 'rec_col', dtype: 'VARCHAR', total_count: 5, null_count: 0, distinct_count: 5 },
          ],
          sample_rows: [{ rec_col: 'v' }],
        });
      }),
    );

    renderWithProviders(<ProfileView />);
    expect(await screen.findByText(/No column profiles available/)).toBeInstanceOf(HTMLElement);
    expect(profileCalledForDefault).toBe(false);

    cfgMode = 'fail';
    const prevCfg = cfgSettled;
    act(() => {
      seedProj('proj_cfg_rec', { isProfiled: true });
    });
    await waitFor(() => {
      expect(cfgSettled).toBeGreaterThan(prevCfg);
    });
    expect(await screen.findByText(/No column profiles available/)).toBeInstanceOf(HTMLElement);
    expect((screen.getByTestId('run-profile-btn') as HTMLButtonElement).disabled).toBe(true);

    cfgMode = 'ok';
    act(() => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'job_cfg_ok', progress: 1, status: 'done' });
    });
    expect(await screen.findByText('rec_col', { selector: 'td' })).toBeInstanceOf(HTMLElement);

    cfgMode = 'fail';
    const prevCfg2 = cfgSettled;
    const prevProf2 = profSettled;
    act(() => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'job_cfg_keep', progress: 1, status: 'done' });
    });
    await waitFor(() => {
      expect(cfgSettled).toBeGreaterThan(prevCfg2);
      expect(profSettled).toBeGreaterThan(prevProf2);
    });
    expect(screen.getByText('rec_col', { selector: 'td' })).toBeInstanceOf(HTMLElement);
  });
});

describe('ProfileView completeness progress bar accessibility', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('provides accessible name with column name and percentage for ProfileView completeness progress bars (PROFILE-PROGRESS-A11Y)', async () => {
    let getProfSettled = 0;
    let previewSettled = 0;

    seedProj('proj_a11y', { name: 'A11y Demo', isProfiled: true });
    useUIStore.getState().setActiveSubStep('ingest', 'profile');

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ sources: [{ name: 'src_demo' }] })),
      ),
      http.get('*/api/v1/profile', () => {
        getProfSettled += 1;
        return HttpResponse.json({
          source: 'src_demo',
          columns: [
            {
              column: 'first_name',
              dtype: 'VARCHAR',
              total_count: 100,
              null_count: 5,
              distinct_count: 80,
            },
            {
              column: 'email_address',
              dtype: 'VARCHAR',
              total_count: 100,
              null_count: 0,
              distinct_count: 100,
            },
          ],
          sample_rows: [],
        });
      }),
      http.get('*/api/v1/sources/:src/preview', () => {
        previewSettled += 1;
        return HttpResponse.json({ rows: [] });
      }),
    );

    renderWithProviders(<IngestView />);
    expect(
      await screen.findByRole('progressbar', { name: 'Completeness for first_name: 95.0%' }),
    ).toBeInstanceOf(HTMLElement);
    expect(
      await screen.findByRole('progressbar', { name: 'Completeness for email_address: 100.0%' }),
    ).toBeInstanceOf(HTMLElement);

    await waitFor(() => {
      expect(getProfSettled).toBeGreaterThanOrEqual(1);
    });
    expect(previewSettled).toBe(0);
  });
});

describe('ColumnMappingEditor raw config column preference', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('prefers raw config columns on post-mapping ColumnMappingEditor reload without extra schema calls and renders (unlisted) option', async () => {
    let schemaCalls = 0;
    let unlisted = false;
    seedProj('proj_map', { linkMode: 'link_only' });

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              {
                name: 'src_a',
                columns: ['__row', 'first_name', 'cluster'],
                unique_id_col: 'id',
                truth_col: 'cluster',
                mapping: { first_name: 'first_name' },
              },
              {
                name: 'src_b',
                columns: [unlisted ? 'current_name' : 'given_name', 'cluster'],
                unique_id_col: 'id',
                truth_col: 'cluster',
                mapping: { given_name: 'first_name' },
              },
            ],
          }),
        ),
      ),
      http.get('*/api/v1/tables/:table/schema', () => {
        schemaCalls += 1;
        return HttpResponse.json({ columns: [{ name: 'first_name' }] });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    expect(await screen.findByDisplayValue('given_name')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/\(unlisted\)/)).toBeNull();
    expect(schemaCalls).toBe(0);

    unlisted = true;
    act(() => {
      seedProj('proj_map_unlisted', { linkMode: 'link_only' });
    });
    expect(await screen.findByRole('option', { name: 'given_name (unlisted)' })).toBeInstanceOf(
      HTMLElement,
    );
    expect(
      (screen.getByLabelText('Target column for first_name') as HTMLSelectElement).value,
    ).toBe('given_name');
    expect(schemaCalls).toBe(0);
  });
});

describe('ProfileView expanded statistics and preview fallback', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders ProfileView expanded stats (bounds/avg/patterns) and shows PROFILE_IN_PROGRESS state without /preview calls', async () => {
    const user = userEvent.setup();
    seedProj('proj_prof_stats', { isProfiled: true });
    useUIStore.getState().setActiveSubStep('ingest', 'profile');
    let returnInProgress = false;
    let previewCalls = 0;

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ sources: [{ name: 'src_stats' }] })),
      ),
      http.get('*/api/v1/profile', () =>
        returnInProgress
          ? HttpResponse.json(
              {
                code: 'PROFILE_IN_PROGRESS',
                title: 'Profiling in progress',
                status: 404,
                detail: "Profiling for 'src_stats' is currently in progress (status: running, progress: 45%).",
              },
              { status: 404, headers: { 'Content-Type': 'application/problem+json' } },
            )
          : HttpResponse.json({
              source: 'src_stats',
              columns: [
                {
                  column: 'email',
                  dtype: 'VARCHAR',
                  total_count: 10,
                  null_count: 0,
                  distinct_count: 10,
                  min_value: 'a@b.co',
                  max_value: 'z@y.io',
                  avg_string_length: 12.5,
                  patterns: ['email'],
                  junk_stats: { detected_patterns: ['rfc5321'] },
                },
              ],
            }),
      ),
      http.get('*/api/v1/sources/:src/preview', () => {
        previewCalls += 1;
        return HttpResponse.json({ rows: [{ email: 'fallback@example.com' }] });
      }),
    );

    const { rerender } = renderWithProviders(<IngestView />);
    const toggleBtn = await screen.findByRole('button', { name: 'Toggle details for email' });
    await user.click(toggleBtn);

    expect(await screen.findByText(/12\.5/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/\[a@b\.co\.\.z@y\.io\]/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/email, rfc5321/)).toBeInstanceOf(HTMLElement);
    expect(previewCalls).toBe(0);

    returnInProgress = true;
    act(() => {
      seedProj('proj_prof_404', { isProfiled: false });
      useUIStore.getState().setActiveSubStep('ingest', 'profile');
    });
    rerender(<IngestView />);
    const inProgCard = await screen.findByTestId('profile-in-progress-state');
    expect(inProgCard.textContent).toContain('Profiling in Progress');
    expect(inProgCard.textContent).toContain('progress: 45%');
    expect(previewCalls).toBe(0);
  });
});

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

describe('ColumnMappingEditor reload on doneAt and dirty state skipping', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('reloads clean ColumnMappingEditor on doneAt, skips config reload while dirty, and renders 0.0% distinct on empty profile', async () => {
    const user = userEvent.setup();
    let stage = 0;
    let configStarted = 0;
    let configSettled = 0;
    let previewSettled = 0;

    seedProj('proj_map_done', { linkMode: 'link_only', isProfiled: true });
    useUIStore.getState().setActiveSubStep('ingest', 'mapping');

    server.use(
      http.get('*/api/v1/projects/config', () => {
        configStarted += 1;
        configSettled += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources:
              stage === 0
                ? [{ name: 's_a', columns: ['col_l'] }]
                : [
                    { name: 's_a', columns: ['col_l'] },
                    {
                      name: 's_b',
                      columns: stage === 1 ? ['col_r', 'col_r2'] : ['col_r2'],
                    },
                  ],
          }),
        );
      }),
      http.get('*/api/v1/profile', () =>
        HttpResponse.json({
          source: 's_a',
          columns: [{ column: 'empty_col', dtype: 'VARCHAR' }],
          sample_rows: [],
        }),
      ),
      http.get('*/api/v1/sources/:src/preview', () => {
        previewSettled += 1;
        return HttpResponse.json({ rows: [] });
      }),
    );

    renderWithProviders(<IngestView />);
    expect(await screen.findByText(/No column mappings configured/)).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(configSettled).toBeGreaterThanOrEqual(1);
    });

    const prevSettled = configSettled;
    stage = 1;
    act(() => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'job_ing_done', progress: 1, status: 'done' });
    });
    await waitFor(() => {
      expect(configSettled).toBeGreaterThan(prevSettled);
    });

    fireEvent.change(await screen.findByLabelText('Target column for col_l'), {
      target: { value: 'col_r' },
    });

    const startedBeforeDirtyDone = configStarted;
    const settledBeforeDirtyDone = configSettled;
    stage = 2;
    act(() => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'job_ing_done_2', progress: 1, status: 'done' });
    });
    await act(async () => {
      await Promise.resolve();
    });

    expect(configStarted).toBe(startedBeforeDirtyDone);
    expect(configSettled).toBe(settledBeforeDirtyDone);
    expect((screen.getByLabelText('Target column for col_l') as HTMLSelectElement).value).toBe(
      'col_r',
    );

    await user.click(screen.getByRole('tab', { name: 'Profile' }));
    expect(await screen.findByText('0 (0.0%)')).toBeInstanceOf(HTMLElement);
    expect(previewSettled).toBe(0);
  });
});

describe('ColumnMappingEditor duplicate right mapping guards', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('prevents duplicate right mappings, guards secondary source switching, avoids mount double-load on doneAt, disables toggle without right col, and omits reorder buttons', async () => {
    let configCalls = 0;
    let resolveSrcB: (() => void) | undefined;
    let srcBStarted = false;
    let srcBSettled = 0;

    const srcBGate = new Promise<void>((r) => {
      resolveSrcB = r;
    });
    useJobProgressStore
      .getState()
      .updateProgress({ jobId: 'prev_job', progress: 1, status: 'done' });
    seedProj('proj_map_guards', { linkMode: 'link_only' });

    server.use(
      http.get('*/api/v1/projects/config', () => {
        configCalls += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_a', columns: ['first_name', 'last_name'], mapping: {} },
              { name: 'src_b', mapping: {} },
              { name: 'src_c', mapping: {} },
            ],
          }),
        );
      }),
      http.get('*/api/v1/tables/:table/schema', async ({ params }) => {
        const t = String(params.table);
        if (t.includes('src_b') && configCalls >= 3) {
          srcBStarted = true;
          await srcBGate;
        }
        srcBSettled += 1;
        return HttpResponse.json({
          columns: t.includes('src_b')
            ? [{ name: 'b_first' }, { name: 'b_last' }]
            : [{ name: 'c_first' }, { name: 'c_last' }],
        });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    const firstSelect = (await screen.findByLabelText(
      'Target column for first_name',
    )) as HTMLSelectElement;
    expect(configCalls).toBe(1);
    expect(screen.queryByRole('button', { name: /Move column/i })).toBeNull();
    expect((screen.getAllByTestId('toggle-mapped-btn')[0] as HTMLButtonElement).disabled).toBe(
      true,
    );

    fireEvent.change(firstSelect, { target: { value: 'b_first' } });
    expect((screen.getAllByTestId('toggle-mapped-btn')[0] as HTMLButtonElement).disabled).toBe(
      false,
    );
    fireEvent.change(screen.getByLabelText('Target column for last_name'), {
      target: { value: 'b_first' },
    });
    expect(
      await screen.findByText(/Duplicate target column selection \(b_first\)/),
    ).toBeInstanceOf(HTMLElement);
    expect(
      (screen.getByTestId('save-column-mappings-btn') as HTMLButtonElement).disabled,
    ).toBe(true);

    const srcSelect = screen.getByLabelText('Select secondary source to align');
    fireEvent.change(srcSelect, { target: { value: 'src_c' } });
    await waitFor(() => {
      expect(screen.getAllByRole('option', { name: 'c_first' }).length).toBeGreaterThan(0);
    });

    fireEvent.change(srcSelect, { target: { value: 'src_b' } });
    await waitFor(() => {
      expect(srcBStarted).toBe(true);
    });

    fireEvent.change(srcSelect, { target: { value: 'src_c' } });
    await waitFor(() => {
      expect(screen.getAllByRole('option', { name: 'c_first' }).length).toBeGreaterThan(0);
    });

    resolveSrcB?.();
    await waitFor(() => {
      expect(srcBSettled).toBeGreaterThanOrEqual(2);
    });
    expect(screen.getAllByRole('option', { name: 'c_first' }).length).toBeGreaterThan(0);
    expect(screen.queryAllByRole('option', { name: 'b_first' })).toHaveLength(0);
  });
});

describe('ProfileView column sorting and semantic-type rollback', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('sorts ProfileView columns and rolls back semantic type on PUT failure without marking matching stale', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    seedProj('proj_prof_sort', { isProfiled: true, isNormalized: true });

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ sources: [{ name: 's1' }] })),
      ),
      http.get('*/api/v1/profile', () =>
        HttpResponse.json({
          source: 's1',
          columns: [
            {
              column: 'alpha',
              dtype: 'VARCHAR',
              suggested_semantic_type: 'person_name',
              total_count: 100,
              null_count: 50,
              distinct_count: 10,
            },
            {
              column: 'zeta',
              dtype: 'VARCHAR',
              suggested_semantic_type: 'email',
              total_count: 100,
              null_count: 0,
              distinct_count: 100,
            },
          ],
          sample_rows: [{ alpha: 'A', zeta: 'a@b.c' }],
        }),
      ),
      http.put('*/api/v1/profile/semantic-types', () =>
        HttpResponse.json({ detail: 'Server error' }, { status: 500 }),
      ),
    );

    renderWithProviders(<ProfileView />);
    expect(await screen.findByText('alpha', { selector: 'td' })).toBeInstanceOf(HTMLElement);

    const compBtn = screen.getByRole('button', { name: 'Completeness' });
    await user.click(compBtn);
    const compHeader = screen.getByRole('columnheader', { name: 'Completeness' });
    expect(compHeader.getAttribute('aria-sort')).toBe('descending');

    await user.click(compBtn);
    expect(compHeader.getAttribute('aria-sort')).toBe('ascending');

    const semSelect = screen.getByLabelText('Semantic type for alpha') as HTMLSelectElement;
    expect(semSelect.value).toBe('person_name');
    fireEvent.change(semSelect, { target: { value: 'phone' } });

    await waitFor(() => {
      expect(semSelect.value).toBe('person_name');
      expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Server error'));
    });
    expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Failed to update semantic type:'));
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');
  });
});

describe('buildLoadedPairs pure logic and anchor column matching', () => {
  it('skips orphan existingR canonical keys in buildLoadedPairs and anchors matching left columns', () => {
    const pairs = buildLoadedPairs(
      ['', 'first_name', 'surname'],
      { '': 'bad_canon', first_name: 'canon_first' },
      {
        given_name: 'canon_first',
        fam_name: 'surname',
        ghost_col: 'orphan_canon',
        bad_r: 'bad_canon',
      },
    );
    expect(pairs.every((p) => p.sourceLCol !== '')).toBe(true);
    expect(pairs).toEqual([
      {
        id: 'm_0',
        sourceLCol: 'first_name',
        sourceRCol: 'given_name',
        canonicalName: 'canon_first',
        semanticType: 'text',
        isMapped: true,
      },
      {
        id: 'm_1',
        sourceLCol: 'surname',
        sourceRCol: 'fam_name',
        canonicalName: 'surname',
        semanticType: 'text',
        isMapped: true,
      },
    ]);

    const autoPairs = buildLoadedPairs(
      ['given_name', 'surname', 'cluster'],
      {},
      {},
      ['given_name', 'SURNAME', 'cluster'],
    );
    expect(autoPairs).toEqual([
      {
        id: 'm_0',
        sourceLCol: 'given_name',
        sourceRCol: 'given_name',
        canonicalName: 'given_name',
        semanticType: 'text',
        isMapped: true,
      },
      {
        id: 'm_1',
        sourceLCol: 'surname',
        sourceRCol: 'SURNAME',
        canonicalName: 'surname',
        semanticType: 'text',
        isMapped: true,
      },
    ]);

    const thirdSrcPairs = buildLoadedPairs(
      ['given_name', 'surname'],
      { given_name: 'given_name', surname: 'surname' },
      {},
      ['given_name', 'SURNAME'],
    );
    expect(thirdSrcPairs.map((p) => [p.sourceLCol, p.sourceRCol, p.isMapped])).toEqual([
      ['given_name', 'given_name', true],
      ['surname', 'SURNAME', true],
    ]);
  });
});

describe('ColumnMappingEditor canonical collision and reserved column guards', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('guards handleSaveMappings against canonical collisions and reserved columns', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const putCalls: Array<{ source_name: string; mapping: Record<string, string> }> = [];

    seedProj('proj_map_val', { linkMode: 'link_only', isNormalized: true });

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_a', columns: ['first-name', 'first.name', '--row'], mapping: {} },
              { name: 'src_b', columns: ['r1', 'r2'], mapping: {} },
            ],
          }),
        ),
      ),
      http.put('*/api/v1/sources/mapping', async ({ request }) => {
        const b = (await request.json()) as {
          source_name: string;
          mapping: Record<string, string>;
        };
        putCalls.push(b);
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    fireEvent.change(await screen.findByLabelText('Target column for --row'), {
      target: { value: 'r1' },
    });
    const saveBtn = screen.getByTestId('save-column-mappings-btn');
    await user.click(saveBtn);
    expect(errSpy).toHaveBeenCalledWith('Canonical column name "__row" is reserved.');
    expect(putCalls).toHaveLength(0);

    fireEvent.change(screen.getByLabelText('Target column for --row'), { target: { value: '' } });
    fireEvent.change(screen.getByLabelText('Target column for first-name'), {
      target: { value: 'r1' },
    });
    fireEvent.change(screen.getByLabelText('Target column for first.name'), {
      target: { value: 'r2' },
    });
    await user.click(saveBtn);
    expect(errSpy).toHaveBeenCalledWith('Duplicate canonical column name (first_name).');
    expect(putCalls).toHaveLength(0);
  });
});

describe('ColumnMappingEditor secondary PUT failure and mid-save project switch', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('guards handleSaveMappings against secondary PUT failure and mid-save project switch', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const putCalls: Array<{ source_name: string; mapping: Record<string, string> }> = [];
    const pendingPuts: Array<(v: Response) => void> = [];
    let mode: 'fail_second' | 'slow_first' = 'fail_second';
    let putSettledCount = 0;
    let configSettled = 0;

    seedProj('proj_map_put', { linkMode: 'link_only', isNormalized: true });

    server.use(
      http.get('*/api/v1/projects/config', () => {
        configSettled += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_a', columns: ['first-name', 'first.name'], mapping: {} },
              { name: 'src_b', columns: ['r1', 'r2'], mapping: {} },
            ],
          }),
        );
      }),
      http.put('*/api/v1/sources/mapping', async ({ request }) => {
        const b = (await request.json()) as {
          source_name: string;
          mapping: Record<string, string>;
        };
        putCalls.push(b);
        if (mode === 'slow_first' && b.source_name === 'src_a') {
          return new Promise<Response>((r) => {
            pendingPuts.push((res) => {
              putSettledCount += 1;
              r(res);
            });
          });
        }
        putSettledCount += 1;
        if (mode === 'fail_second' && b.source_name === 'src_b') {
          return HttpResponse.json({ detail: 'Spoke write failed' }, { status: 500 });
        }
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    const { unmount } = renderWithProviders(<ColumnMappingEditor />);
    const saveBtn = screen.getByTestId('save-column-mappings-btn');

    fireEvent.change(await screen.findByLabelText('Target column for first-name'), {
      target: { value: 'r1' },
    });
    await user.click(saveBtn);
    await waitFor(() => {
      expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Failed to save mappings'));
    });
    expect(useUIStore.getState().stageStatuses.matching.status).not.toBe('stale');

    mode = 'slow_first';
    fireEvent.change(screen.getByLabelText('Target column for first-name'), {
      target: { value: '' },
    });
    fireEvent.change(screen.getByLabelText('Target column for first.name'), {
      target: { value: 'r2' },
    });
    await user.click(saveBtn);
    await waitFor(() => {
      expect(pendingPuts).toHaveLength(1);
    });
    expect(putCalls.at(-1)?.mapping).toEqual({ 'first.name': 'first_name' });

    const prevCfg = configSettled;
    act(() => {
      seedProj('proj_map_put_2', { linkMode: 'link_only', isNormalized: true });
    });
    pendingPuts[0]?.(HttpResponse.json({ status: 'ok' }));
    await waitFor(() => {
      expect(putSettledCount).toBe(3);
      expect(configSettled).toBeGreaterThan(prevCfg);
    });
    expect(putCalls.filter((p) => p.source_name === 'src_b')).toHaveLength(1);
    expect(useUIStore.getState().stageStatuses.matching.status).not.toBe('stale');

    errSpy.mockClear();
    fireEvent.change(await screen.findByLabelText('Target column for first.name'), {
      target: { value: 'r2' },
    });
    await user.click(screen.getByTestId('save-column-mappings-btn'));
    await waitFor(() => {
      expect(pendingPuts).toHaveLength(2);
    });

    const prevCfg2 = configSettled;
    act(() => {
      seedProj('proj_map_put_3', { linkMode: 'link_only', isNormalized: true });
    });
    pendingPuts[1]?.(HttpResponse.json({ detail: 'Late mapping 500' }, { status: 500 }));
    await waitFor(() => {
      expect(putSettledCount).toBe(4);
      expect(configSettled).toBeGreaterThan(prevCfg2);
    });
    await act(async () => {
      await Promise.resolve();
    });
    expect(errSpy).not.toHaveBeenCalled();
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');
    unmount();
  });
});

describe('ColumnMappingEditor spoke mapping unmap and toggleMapped', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('retains shared canonical left mappings across spokes and unmaps orphaned ones via toggleMapped', async () => {
    const user = userEvent.setup();
    const okSpy = vi.spyOn(showToast, 'success');
    const putCalls: Array<{ source_name: string; mapping: Record<string, string> }> = [];

    seedProj('proj_spoke_unlink', { linkMode: 'link_only' });
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              {
                name: 'src_a',
                columns: ['first_name', 'last_name'],
                mapping: { first_name: 'first_name', last_name: 'last_name' },
              },
              {
                name: 'src_b',
                columns: ['b_first', 'b_last'],
                mapping: { b_first: 'first_name', b_last: 'last_name' },
              },
              { name: 'src_c', columns: ['c_first'], mapping: { c_first: 'first_name' } },
            ],
          }),
        ),
      ),
      http.put('*/api/v1/sources/mapping', async ({ request }) => {
        putCalls.push(
          (await request.json()) as { source_name: string; mapping: Record<string, string> },
        );
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    const toggles = await screen.findAllByTestId('toggle-mapped-btn');
    await user.click(toggles[0]!);
    await user.click(toggles[1]!);
    expect(toggles[0]!.textContent).toBe('Ignored');

    await user.click(screen.getByTestId('save-column-mappings-btn'));
    await waitFor(() => {
      expect(okSpy).toHaveBeenCalledTimes(1);
    });
    expect(putCalls).toEqual([
      { source_name: 'src_a', mapping: { first_name: 'first_name' } },
      { source_name: 'src_b', mapping: {} },
    ]);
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

describe('ColumnMappingEditor table schema fallback and primary failure aborts', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('falls back to src_<name> table schemas and aborts before spoke PUT on primary mapping PUT failure', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const okSpy = vi.spyOn(showToast, 'success');
    const schemaTables: string[] = [];
    const putCalls: Array<{ source_name: string; mapping: Record<string, string> }> = [];
    let putSettled = 0;

    seedProj('proj_map_src_fb_fail', { linkMode: 'link_only', isNormalized: true });

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [{ name: 'alpha', mapping: {} }, { name: 'beta', mapping: {} }],
          }),
        ),
      ),
      http.get('*/api/v1/tables/:table/schema', ({ params }) => {
        const t = String(params.table);
        schemaTables.push(t);
        if (t === 'src_alpha') {
          return HttpResponse.json({ columns: [{ name: 'a_first' }, { name: '__row' }] });
        }
        return t === 'src_beta'
          ? HttpResponse.json({ columns: [{ name: 'b_first' }, { name: 'cluster' }] })
          : HttpResponse.json({ detail: 'Table missing' }, { status: 404 });
      }),
      http.put('*/api/v1/sources/mapping', async ({ request }) => {
        putSettled += 1;
        const b = (await request.json()) as {
          source_name: string;
          mapping: Record<string, string>;
        };
        putCalls.push(b);
        return b.source_name === 'alpha'
          ? HttpResponse.json({ detail: 'Anchor write failed' }, { status: 500 })
          : HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    const rSelect = (await screen.findByLabelText(
      'Target column for a_first',
    )) as HTMLSelectElement;
    expect(schemaTables).toEqual(
      expect.arrayContaining(['alpha', 'src_alpha', 'beta', 'src_beta']),
    );
    expect(screen.getAllByRole('option', { name: 'b_first' })).toHaveLength(1);

    fireEvent.change(rSelect, { target: { value: 'b_first' } });
    const saveBtn = screen.getByTestId('save-column-mappings-btn');
    await user.click(saveBtn);

    await waitFor(() => {
      expect(putSettled).toBe(1);
    });
    expect(saveBtn.hasAttribute('data-loading')).toBe(false);
    expect(putCalls).toEqual([{ source_name: 'alpha', mapping: { a_first: 'a_first' } }]);
    expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Failed to save mappings'));
    expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Anchor write failed'));
    expect(okSpy).not.toHaveBeenCalled();
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');
  });
});

describe('ProfileView semantic type stale updates on 200 PUT', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('marks matching stale and toasts success on 200 PUT semantic-types, and suppresses 200/500 side effects on project switch', async () => {
    const okSpy = vi.spyOn(showToast, 'success');
    const errSpy = vi.spyOn(showToast, 'error');
    const pendingPuts: Array<(v: Response) => void> = [];
    let semPutSettled = 0;
    let configSettled = 0;
    let profileSettled = 0;
    let putCount = 0;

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
          columns: [
            {
              column: 'email',
              dtype: 'VARCHAR',
              suggested_semantic_type:
                useUIStore.getState().selectedProject === 'proj_sem_ok_3'
                  ? 'date'
                  : 'person_name',
              total_count: 10,
              null_count: 0,
              distinct_count: 10,
            },
          ],
          sample_rows: [{ email: 'x@y.z' }],
        });
      }),
      http.put('*/api/v1/profile/semantic-types', () => {
        putCount += 1;
        if (putCount === 1) {
          semPutSettled += 1;
          return HttpResponse.json({ status: 'ok' });
        }
        return new Promise<Response>((resolve) => {
          pendingPuts.push((res) => {
            semPutSettled += 1;
            resolve(res);
          });
        });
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

    okSpy.mockClear();
    const prevCfg = configSettled;
    const prevProf = profileSettled;
    fireEvent.change(semSelect, { target: { value: 'email' } });
    await waitFor(() => {
      expect(pendingPuts).toHaveLength(1);
    });

    act(() => {
      seedProj('proj_sem_ok_2', { isProfiled: true, isNormalized: true });
    });
    pendingPuts[0]?.(HttpResponse.json({ status: 'ok' }));
    await waitFor(() => {
      expect(semPutSettled).toBe(2);
      expect(configSettled).toBeGreaterThan(prevCfg);
      expect(profileSettled).toBeGreaterThan(prevProf);
    });
    expect(okSpy).not.toHaveBeenCalled();
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');

    fireEvent.change(await screen.findByLabelText('Semantic type for email'), {
      target: { value: 'phone' },
    });
    await waitFor(() => {
      expect(pendingPuts).toHaveLength(2);
    });

    const prevCfg2 = configSettled;
    const prevProf2 = profileSettled;
    act(() => {
      seedProj('proj_sem_ok_3', { isProfiled: true, isNormalized: true });
    });
    await waitFor(() => {
      expect(configSettled).toBeGreaterThan(prevCfg2);
      expect(profileSettled).toBeGreaterThan(prevProf2);
      expect(
        (screen.getByLabelText('Semantic type for email') as HTMLSelectElement).value,
      ).toBe('date');
    });

    pendingPuts[1]?.(HttpResponse.json({ detail: 'Late semantic 500' }, { status: 500 }));
    await waitFor(() => {
      expect(semPutSettled).toBe(3);
    });
    await act(async () => {
      await Promise.resolve();
    });
    expect(errSpy).not.toHaveBeenCalled();
    expect((screen.getByLabelText('Semantic type for email') as HTMLSelectElement).value).toBe(
      'date',
    );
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

  it('ignores fuse:save-active in ColumnMappingEditor while a modal is open (F-007)', async () => {
    let mappingSaves = 0;
    seedProj('proj_map_modal', { linkMode: 'link_only' });
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_a', columns: ['first_name'], mapping: { first_name: 'first_name' } },
              { name: 'src_b', columns: ['given_name'], mapping: { given_name: 'first_name' } },
            ],
          }),
        ),
      ),
      http.get('*/api/v1/tables/:table/schema', () => HttpResponse.json({ columns: [{ name: 'first_name' }] })),
      http.put('*/api/v1/sources/mapping', () => {
        mappingSaves += 1;
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    const saveBtn = (await screen.findByTestId('save-column-mappings-btn')) as HTMLButtonElement;
    await waitFor(() => expect(saveBtn.disabled).toBe(false));

    useUIStore.getState().openModal('about');
    act(() => {
      window.dispatchEvent(new CustomEvent('fuse:save-active'));
    });
    await act(async () => {
      await Promise.resolve();
    });
    expect(mappingSaves).toBe(0);

    useUIStore.getState().closeModal();
    act(() => {
      window.dispatchEvent(new CustomEvent('fuse:save-active'));
    });
    await waitFor(() => expect(mappingSaves).toBe(2));
  });
});
