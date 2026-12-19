import { useState } from 'react';
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { open } from '@tauri-apps/plugin-dialog';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { showToast } from '@/lib/toast';
import {
  buildBenchmarkDatasetInfo,
  buildProjectConfig,
  buildProjectStatusResponse,
  buildProjectSummary,
  buildSystemInfoResponse,
  typedProblemResponse,
} from '@/test/mswTyped';
import { SampleRecordsCard } from '@/features/ingest/ExploratoryCharts';
import { NewProjectWizard, ProjectsView } from './ProjectsView';

vi.mock('@tauri-apps/plugin-dialog', () => ({ open: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ isTauri: vi.fn(() => false) }));

describe('NewProjectWizard step navigation and create error recovery', () => {
  beforeEach(() => {
    localStorage.setItem('fuse_intro_completed', 'true');
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  it('selects step-2 link mode, handles Browse fallback, surfaces create failure without closing, and warns on settings failure', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const warnSpy = vi.spyOn(showToast, 'warning');
    const onClose = vi.fn();
    let failCreate = true;
    let savedSettings: Record<string, unknown> | null = null;
    let failSettings = true;

    server.use(
      http.post('*/api/v1/projects/create', async ({ request }) => {
        if (failCreate) {
          return typedProblemResponse({ status: 409, detail: 'Path locked' });
        }
        const body = (await request.json()) as { path: string };
        return HttpResponse.json({ id: 'proj_wiz_1', path: body.path });
      }),
      http.put('*/api/v1/projects/settings', async ({ request }) => {
        savedSettings = (await request.json()) as Record<string, unknown>;
        if (failSettings) {
          return typedProblemResponse({ status: 500, detail: 'Read-only' });
        }
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    const { container } = renderWithProviders(<NewProjectWizard isOpen onClose={onClose} />);
    expect(await axe(container)).toHaveNoViolations();

    // Step 1: enter name and trigger Browse dialog rejection fallback path
    const folderHint = screen.getByText(/Empty or new folder/i);
    expect(screen.getByLabelText('Project Folder').getAttribute('aria-describedby')).toContain(folderHint.id);
    await user.type(await screen.findByLabelText('Project Name'), 'Entity Link Q3');
    vi.mocked(open).mockRejectedValueOnce(new Error('Dialog unavailable'));
    await user.click(screen.getByRole('button', { name: 'Browse' }));
    await waitFor(() => {
      const folderInput = screen.getByLabelText('Project Folder') as HTMLInputElement;
      expect(folderInput.value).toBe('C:/FUSE_Projects/entity_link_q3');
    });

    // Advance to Step 2, verify Back works, re-enter Step 2, and select Link & Dedupe
    await user.click(screen.getByRole('button', { name: 'Continue' }));
    expect(await screen.findByText(/Step 2 of 3/)).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: 'Back' }));
    expect(await screen.findByLabelText('Project Name')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: 'Continue' }));
    await user.click(await screen.findByRole('radio', { name: /Link & Dedupe/i }));

    // Step 3: first submit fails POST /api/v1/projects/create -> stays open and reports error
    await user.click(screen.getByRole('button', { name: 'Continue' }));
    await user.type(await screen.findByLabelText('Default Reviewer Handle'), 'erin');
    await user.click(screen.getByRole('button', { name: 'Create Workspace' }));
    await waitFor(() => {
      expect(errSpy).toHaveBeenCalledWith(
        'Failed to create project: Path locked',
        'Remediation: Inspect request parameters and retry.',
      );
    });
    expect(onClose).not.toHaveBeenCalled();
    expect(useUIStore.getState().selectedProject).toBeNull();

    // Retry submit: create succeeds, settings PUT fails -> warns and still activates link_and_dedupe workspace
    failCreate = false;
    await user.click(screen.getByRole('button', { name: 'Create Workspace' }));
    await waitFor(() => {
      expect(onClose).toHaveBeenCalledTimes(1);
    });
    expect(savedSettings).toEqual({ link_mode: 'link_and_dedupe', default_reviewer: 'erin' });
    expect(warnSpy).toHaveBeenCalledWith('Project created, but link mode could not be saved.');
    expect(useUIStore.getState().projectMetadata).toMatchObject({ id: 'proj_wiz_1', linkMode: 'link_and_dedupe' });

    failSettings = false;
  });

  it('returns to Step 1 when create fails with PROJECT_DIR_NOT_EMPTY', async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    server.use(
      http.post('*/api/v1/projects/create', () =>
        typedProblemResponse({
          status: 400,
          code: 'PROJECT_DIR_NOT_EMPTY',
          detail: 'Target directory already exists and is not empty',
          remediation: 'Choose an empty or new folder, or rename the project if using the default projects directory.',
        }),
      ),
    );
    renderWithProviders(<NewProjectWizard isOpen onClose={onClose} />);
    await user.type(await screen.findByLabelText('Project Name'), 'Existing Folder Test');
    await user.click(screen.getByRole('button', { name: 'Continue' }));
    await user.click(await screen.findByRole('button', { name: 'Continue' }));
    await user.click(await screen.findByRole('button', { name: 'Create Workspace' }));
    expect(await screen.findByText(/Step 1 of 3/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByLabelText('Project Folder')).toBeInstanceOf(HTMLInputElement);
    expect(onClose).not.toHaveBeenCalled();
  });
});

describe('ProjectsView retry and governor disk meter', () => {
  beforeEach(() => {
    localStorage.setItem('fuse_intro_completed', 'true');
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  it('renders ProjectsView load error alert and retries on Retry click', async () => {
    const user = userEvent.setup();
    let failList = true;
    server.use(
      http.get('*/api/v1/projects', () => {
        if (failList) {
          return typedProblemResponse({ status: 503, detail: 'SQLite busy' });
        }
        return HttpResponse.json([
          buildProjectSummary({
            id: 'p_ok',
            name: 'Recovered Workspace',
            path: 'C:/Data/rec',
          }),
        ]);
      }),
      http.get('*/api/v1/system/info', () => HttpResponse.json(buildSystemInfoResponse())),
      http.get('*/api/v1/projects/status', () => HttpResponse.json(buildProjectStatusResponse())),
    );

    const { container } = renderWithProviders(<ProjectsView />);
    const retryBtn = await screen.findByRole('button', { name: 'Retry' });
    failList = false;
    await user.click(retryBtn);
    expect(await screen.findByText('Recovered Workspace')).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('ProjectsView datasets and SampleRecordsCard paging via /grid/query', () => {
  beforeEach(() => {
    localStorage.setItem('fuse_intro_completed', 'true');
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  it('uses disk_total_bytes in governor meter, loads /projects/datasets, and pages + sorts SampleRecordsCard via /grid/query', async () => {
    const user = userEvent.setup();
    const gridBodies: Array<{
      table_name: string;
      offset?: number;
      limit?: number;
      sort_col?: string;
      sort_dir?: string;
    }> = [];

    server.use(
      http.get('*/api/v1/projects', () => HttpResponse.json([])),
      http.get('*/api/v1/system/info', () =>
        HttpResponse.json(
          buildSystemInfoResponse({
            ram_total_bytes: 16 * 1024 ** 3,
            ram_available_bytes: 8 * 1024 ** 3,
          }),
        ),
      ),
      http.get('*/api/v1/projects/status', () =>
        HttpResponse.json(
          buildProjectStatusResponse({
            is_open: true,
            disk_free_bytes: 500 * 1024 ** 3,
            disk_total_bytes: 1000 * 1024 ** 3,
          }),
        ),
      ),
      http.get('*/api/v1/projects/datasets', () =>
        HttpResponse.json([
          buildBenchmarkDatasetInfo({
            name: 'custom_bench',
            description: 'Server dataset',
            row_count: 1234,
            cluster_count: 456,
            mode: 'dedupe_only',
          }),
        ]),
      ),
      http.post('*/api/v1/grid/query', async ({ request }) => {
        const body = (await request.json()) as {
          table_name: string;
          offset?: number;
          limit?: number;
          sort_col?: string;
          sort_dir?: string;
        };
        gridBodies.push(body);
        return HttpResponse.json({
          columns: ['first_name'],
          rows: [{ first_name: body.sort_dir === 'asc' ? 'Ada' : `Row_${String(body.offset ?? 0)}` }],
          total_rows: 25,
        });
      }),
    );

    const { container } = renderWithProviders(<ProjectsView />);
    const diskMeter = await screen.findByRole('progressbar', { name: 'Available disk storage space' });
    await waitFor(() => {
      expect(diskMeter.getAttribute('aria-valuenow')).toBe('50');
    });

    await user.click(screen.getByRole('button', { name: /Try a Splink 5 Preset/i }));
    expect(await screen.findByText('Server dataset')).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();

    function SampleHarness(): React.JSX.Element {
      const [page, setPage] = useState(0);
      return (
        <SampleRecordsCard
          activeSource="src_a"
          projectMatched
          displayedColumns={['first_name']}
          sampleRecords={[]}
          samplePageIndex={page}
          onPageChange={setPage}
          doneAt={1}
        />
      );
    }
    const sampleRes = renderWithProviders(<SampleHarness />);
    expect(await screen.findByText('Row_0')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: 'Next page' }));
    expect(await screen.findByText('Row_10')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('columnheader', { name: 'first_name' }));
    expect(screen.queryByRole('columnheader', { name: 'First Name' })).toBeNull();
    expect(await screen.findByText('Ada')).toBeInstanceOf(HTMLElement);
    expect(sampleRes.container.querySelector('[role="region"][aria-label="Data Grid"]')?.parentElement?.className).toContain('focus-visible');
    expect(gridBodies).toEqual([
      { table_name: 'src_src_a', offset: 0, limit: 10 },
      { table_name: 'src_src_a', offset: 10, limit: 10 },
      { table_name: 'src_src_a', offset: 0, limit: 10, sort_col: 'first_name', sort_dir: 'asc' },
    ]);
    expect(await axe(sampleRes.container)).toHaveNoViolations();
  });
});

describe('ProjectsView h1 title, static skeletons & PipelineVisualizer layout', () => {
  beforeEach(() => {
    localStorage.setItem('fuse_intro_completed', 'true');
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  it('renders h1 screen title, static loading skeletons without spinner, and non-clipping PipelineVisualizer container', async () => {
    let resolveList!: (res: Response) => void;
    server.use(
      http.get('*/api/v1/projects', () => new Promise<Response>((r) => { resolveList = r; })),
      http.get('*/api/v1/system/info', () => HttpResponse.json(buildSystemInfoResponse())),
      http.get('*/api/v1/projects/status', () => HttpResponse.json(buildProjectStatusResponse())),
    );

    const { container } = renderWithProviders(<ProjectsView />);
    expect(await screen.findByRole('heading', { level: 1, name: 'Workspaces & Projects' })).toBeInstanceOf(HTMLElement);
    const loadingStatus = screen.getByRole('status');
    expect(loadingStatus.querySelector('.animate-spin')).toBeNull();
    expect(await axe(container)).toHaveNoViolations();

    resolveList(HttpResponse.json([buildProjectSummary({ id: 'p_1', name: 'Workspace One', path: 'C:/Data/w1' })]));
    expect(await screen.findByText('Workspace One')).toBeInstanceOf(HTMLElement);

    useUIStore.getState().setSelectedProject('p_1', {
      id: 'p_1',
      name: 'Workspace One',
      path: 'C:/Data/w1',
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
    });
    const pipelineNav = await screen.findByRole('navigation', { name: 'Workspace pipeline overview' });
    const wrapperCls = pipelineNav.parentElement?.className ?? '';
    expect(wrapperCls).toContain('min-h-[14rem]');
    expect(wrapperCls).not.toContain('h-56');
    expect(wrapperCls).not.toContain('overflow-hidden');
  });
});

describe('ProjectsView Close Workspace & stale normalize reopen gate', () => {
  beforeEach(() => {
    localStorage.setItem('fuse_intro_completed', 'true');
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  it('closes active workspace via POST /api/v1/projects/close while keeping recent_projects visible, and gates isNormalized on reopen', async () => {
    const user = userEvent.setup();
    let closeCalls = 0;
    server.use(
      http.get('*/api/v1/projects', () =>
        HttpResponse.json([
          buildProjectSummary({ id: 'C:/Data/recent_1', name: 'Recent Customer ER', path: 'C:/Data/recent_1' }),
        ]),
      ),
      http.post('*/api/v1/projects/close', () => {
        closeCalls += 1;
        return HttpResponse.json({ status: 'closed' });
      }),
      http.post('*/api/v1/projects/open', () =>
        HttpResponse.json({ path: 'C:/Data/recent_1', name: 'Recent Customer ER', has_sources: true, is_normalized: true }),
      ),
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            name: 'Recent Customer ER',
            sources: [{ name: 's1', path: 'C:/s1.csv' }],
            macros: [{ id: 'm1', name: 'n', input_column: 'name', output_column: 'name', steps: [] }],
          }),
        ),
      ),
      http.get('*/api/v1/projects/stages', () =>
        HttpResponse.json({
          stages: {
            ingest: { stale: false },
            normalize: { stale: true, reason: 'Macros modified' },
          },
        }),
      ),
      http.get('*/api/v1/projects/status', () => HttpResponse.json(buildProjectStatusResponse())),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({})),
      http.get('*/api/v1/system/info', () => HttpResponse.json(buildSystemInfoResponse())),
    );

    renderWithProviders(<ProjectsView />);
    expect(await screen.findByText('Recent Customer ER')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('button', { name: 'Open' }));
    await waitFor(() => {
      expect(useUIStore.getState().selectedProject).toBe('C:/Data/recent_1');
    });
    expect(useUIStore.getState().projectMetadata?.isNormalized).toBe(false);
    expect(useUIStore.getState().isStageUnlocked('matching')).toBe(false);

    useUIStore.getState().setActiveStage('projects');
    const closeBtn = await screen.findByTestId('close-workspace-btn');
    await user.click(closeBtn);

    await waitFor(() => {
      expect(closeCalls).toBe(1);
      expect(useUIStore.getState().selectedProject).toBeNull();
    });
    expect(await screen.findByText('Recent Customer ER')).toBeInstanceOf(HTMLElement);
  });
});

describe('ProjectsView unified seed: wizard Step 3, reopen hydration, Active Workspace seed input & fuse:save-active (W3-S5-06)', () => {
  beforeEach(() => {
    localStorage.setItem('fuse_intro_completed', 'true');
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  it('submits custom wizard seed when non-42, wires Step 3 fuse:save-active (Ctrl+S), and passes Step 3 vitest-axe', async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    let savedSettings: Record<string, unknown> | null = null;

    server.use(
      http.post('*/api/v1/projects/create', async ({ request }) => {
        const body = (await request.json()) as { path: string };
        return HttpResponse.json({ id: 'proj_wiz_seed', path: body.path });
      }),
      http.put('*/api/v1/projects/settings', async ({ request }) => {
        savedSettings = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    const { container } = renderWithProviders(<NewProjectWizard isOpen onClose={onClose} />);
    await user.type(await screen.findByLabelText('Project Name'), 'Seeded Wizard');

    // Step 1 ignores fuse:save-active
    const step1SaveEv = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(step1SaveEv);
    expect(step1SaveEv.defaultPrevented).toBe(false);

    await user.click(screen.getByRole('button', { name: 'Continue' }));
    await user.click(await screen.findByRole('button', { name: 'Continue' }));

    const wizSeedInput = (await screen.findByLabelText('Random Sampling Seed')) as HTMLInputElement;
    expect(wizSeedInput.value).toBe('42');
    expect(await axe(container)).toHaveNoViolations();

    await user.clear(wizSeedInput);
    await user.type(wizSeedInput, '1337');

    // Step 3 submits via fuse:save-active (Ctrl+S)
    const step3SaveEv = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(step3SaveEv);
    expect(step3SaveEv.defaultPrevented).toBe(true);

    await waitFor(() => {
      expect(onClose).toHaveBeenCalledTimes(1);
    });
    expect(savedSettings).toEqual({ link_mode: 'dedupe_only', seed: 1337 });
    expect(useUIStore.getState().projectMetadata?.seed).toBe(1337);

    // When PUT /projects/settings fails on custom seed, UI seed falls back to disk default (42)
    onClose.mockClear();
    server.use(http.put('*/api/v1/projects/settings', () => typedProblemResponse({ status: 500, detail: 'Disk write failed' })));
    await user.type(await screen.findByLabelText('Project Name'), 'Fallback Seed Wizard');
    await user.click(screen.getByRole('button', { name: 'Continue' }));
    await user.click(await screen.findByRole('button', { name: 'Continue' }));
    const failSeedInput = (await screen.findByLabelText('Random Sampling Seed')) as HTMLInputElement;
    await user.clear(failSeedInput);
    await user.type(failSeedInput, '888');
    await user.click(screen.getByRole('button', { name: 'Create Workspace' }));
    await waitFor(() => {
      expect(onClose).toHaveBeenCalledTimes(1);
    });
    expect(useUIStore.getState().projectMetadata?.seed).toBe(42);
  });

});

describe('ProjectsView active workspace seed & fuse:save-active (W3-S5-06)', () => {
  beforeEach(() => {
    localStorage.setItem('fuse_intro_completed', 'true');
    useUIStore.getState().resetUIStore();
    vi.clearAllMocks();
  });

  it('hydrates cfg.seed on open and commits active-project-seed-input on Enter, blur, and fuse:save-active (Ctrl+S) with vitest-axe', async () => {
    const user = userEvent.setup();
    const settingsCalls: Array<Record<string, unknown>> = [];

    server.use(
      http.get('*/api/v1/projects', () =>
        HttpResponse.json([
          buildProjectSummary({ id: 'C:/Data/seeded_proj', name: 'Seeded Project', path: 'C:/Data/seeded_proj' }),
        ]),
      ),
      http.post('*/api/v1/projects/open', () =>
        HttpResponse.json({ path: 'C:/Data/seeded_proj', name: 'Seeded Project', has_sources: true, is_normalized: true }),
      ),
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            name: 'Seeded Project',
            seed: 777,
            sources: [{ name: 's1', path: 'C:/s1.csv' }],
            macros: [{ id: 'm1', name: 'n', input_column: 'name', output_column: 'name', steps: [] }],
          }),
        ),
      ),
      http.get('*/api/v1/projects/stages', () => HttpResponse.json({ stages: {} })),
      http.get('*/api/v1/projects/status', () => HttpResponse.json(buildProjectStatusResponse())),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({})),
      http.get('*/api/v1/system/info', () => HttpResponse.json(buildSystemInfoResponse())),
      http.put('*/api/v1/projects/settings', async ({ request }) => {
        settingsCalls.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    const { container } = renderWithProviders(<ProjectsView />);
    await user.click(await screen.findByRole('button', { name: 'Open' }));
    await waitFor(() => {
      expect(useUIStore.getState().projectMetadata?.seed).toBe(777);
    });

    useUIStore.getState().setActiveStage('projects');
    const seedInput = (await screen.findByTestId('active-project-seed-input')) as HTMLInputElement;
    expect(seedInput.value).toBe('777');
    expect(await axe(container)).toHaveNoViolations();

    await user.clear(seedInput);
    await user.type(seedInput, '99{Enter}');
    await waitFor(() => {
      expect(settingsCalls).toEqual([{ seed: 99 }]);
    });
    expect(useUIStore.getState().projectMetadata?.seed).toBe(99);
    expect(useUIStore.getState().stageStatuses.matching).toEqual({
      status: 'stale',
      reason: 'Random seed changed to 99',
    });

    await user.clear(seedInput);
    await user.type(seedInput, '2026');
    await user.tab();
    await waitFor(() => {
      expect(settingsCalls).toEqual([{ seed: 99 }, { seed: 2026 }]);
    });
    expect(useUIStore.getState().projectMetadata?.seed).toBe(2026);

    // Edit draftSeed without blurring and commit via fuse:save-active (Ctrl+S), ignoring while modal open
    await user.clear(seedInput);
    await user.type(seedInput, '4096');
    useUIStore.getState().openModal('about');
    const suppressedEv = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(suppressedEv);
    expect(suppressedEv.defaultPrevented).toBe(false);
    expect(settingsCalls).toHaveLength(2);

    useUIStore.getState().closeModal();
    const saveEv = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(saveEv);
    expect(saveEv.defaultPrevented).toBe(true);
    await waitFor(() => {
      expect(settingsCalls).toEqual([{ seed: 99 }, { seed: 2026 }, { seed: 4096 }]);
    });
    expect(useUIStore.getState().projectMetadata?.seed).toBe(4096);
  });
});
