import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildJobSubmitResponse, buildProjectConfig } from '@/test/mswTyped';
import { useUIStore, type ProjectMetadata } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { showToast } from '@/lib/toast';
import { IngestView } from '../IngestView';
import { ProfileView } from './ProfileView';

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

  it('virtualizes wide schemas (>25 columns) in ProfileTable instead of mounting every column row', async () => {
    seedProj('proj_wide', { isProfiled: true });
    const wideCols = Array.from({ length: 80 }, (_, idx) => ({
      column: `col_${String(idx + 1).padStart(3, '0')}`,
      dtype: 'VARCHAR',
      total_count: 100,
      null_count: 0,
      distinct_count: 50,
    }));
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ sources: [{ name: 'wide_src' }] })),
      ),
      http.get('*/api/v1/profile', () =>
        HttpResponse.json({ source: 'wide_src', columns: wideCols, sample_rows: [] }),
      ),
    );
    renderWithProviders(<ProfileView />);
    expect(await screen.findByText('col_001', { selector: 'td' })).toBeInstanceOf(HTMLElement);
    const region = screen.getByRole('region', { name: 'Column quality profiles' });
    expect(region.querySelectorAll('tbody tr').length).toBeLessThan(40);
  });
});
