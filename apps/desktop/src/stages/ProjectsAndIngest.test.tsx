import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore, type ProjectMetadata } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { open } from '@tauri-apps/plugin-dialog';
import { showToast } from '@/lib/toast';
import {
  buildModelVersionSummary,
  buildProjectConfig,
  buildProjectStatusResponse,
  buildProjectSummary,
  buildSystemInfoResponse,
  typedProblemResponse
} from '@/test/mswTyped';
import { ProjectsView } from './ProjectsView';

vi.mock('@tauri-apps/plugin-dialog', () => ({ open: vi.fn() }));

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

const settled = { info: 0, status: 0, models: 0 };

function resetTestEnv() {
  localStorage.setItem('fuse_intro_completed', 'true');
  localStorage.removeItem('fuse_reviewer_name');
  useUIStore.getState().resetUIStore();
  useReviewStore.getState().resetReviewStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
  vi.clearAllMocks();
  settled.info = 0;
  settled.status = 0;
  settled.models = 0;
  server.use(
    http.get('*/api/v1/system/info', () => {
      settled.info += 1;
      return HttpResponse.json(buildSystemInfoResponse());
    }),
    http.get('*/api/v1/projects/status', () => {
      settled.status += 1;
      return HttpResponse.json(buildProjectStatusResponse({ disk_total_bytes: 0 }));
    }),
    http.get('*/api/v1/training/models', () => {
      settled.models += 1;
      return HttpResponse.json([]);
    }),
  );
}

describe('ProjectsView preset error and filter interactions', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('queues profile_job_ids on preset load, filters ProjectList, ignores canceled folder open, and toasts preset/open errors', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    let openCalls = 0;
    let failPreset = false;
    let projectsCalls = 0;
    server.use(
      http.get('*/api/v1/projects', () => {
        projectsCalls += 1;
        return HttpResponse.json([
          buildProjectSummary({ id: 'p_alpha', name: 'Alpha Clinic', path: 'C:/Data/alpha' }),
          buildProjectSummary({ id: 'p_beta', name: 'Beta Registry', path: 'C:/Data/beta_records' }),
        ]);
      }),
      http.post('*/api/v1/projects/datasets/fake_1000/load', () => {
        if (failPreset) {
          return typedProblemResponse({ status: 500, detail: 'Disk full' });
        }
        return HttpResponse.json({ path: 'projects/preset_fake_1000', profile_job_ids: ['job_prof_preset_1'] });
      }),
      http.post('*/api/v1/projects/open', () => {
        openCalls += 1;
        return typedProblemResponse({ status: 500, detail: 'Corrupt sqlite' });
      }),
    );

    renderWithProviders(<ProjectsView />);
    expect(await screen.findByText('Alpha Clinic')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Beta Registry')).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(projectsCalls >= 1 && settled.info >= 1 && settled.status >= 1).toBe(true);
    });

    const searchInput = screen.getByLabelText('Filter projects');
    await user.type(searchInput, 'beta_records');
    expect(screen.queryByText('Alpha Clinic')).toBeNull();
    expect(screen.getByText('Beta Registry')).toBeInstanceOf(HTMLElement);
    await user.clear(searchInput);
    await user.type(searchInput, 'zzz_missing');
    expect(screen.getByText('No projects matched your search criteria.')).toBeInstanceOf(HTMLElement);

    vi.mocked(open).mockResolvedValueOnce(null);
    await user.click(screen.getByRole('button', { name: 'Open Folder' }));
    await waitFor(() => {
      expect(open).toHaveBeenCalledTimes(1);
    });
    expect(openCalls).toBe(0);

    vi.mocked(open).mockResolvedValueOnce('C:/Data/bad_dir');
    await user.click(screen.getByRole('button', { name: 'Open Folder' }));
    await waitFor(() => {
      expect(errSpy).toHaveBeenCalledWith(
        'Failed to open project directory: Corrupt sqlite',
        'Remediation: Inspect request parameters and retry.',
      );
    });
    expect(openCalls).toBe(1);

    failPreset = true;
    await user.click(screen.getByTestId('open-preset-modal-btn'));
    await user.click(await screen.findByTestId('load-preset-fake_1000-btn'));
    await waitFor(() => {
      expect(errSpy).toHaveBeenCalledWith(
        'Failed to load preset: Disk full',
        'Remediation: Inspect request parameters and retry.',
      );
    });
    expect(useUIStore.getState().selectedProject).toBeNull();

    failPreset = false;
    await user.click(screen.getByTestId('load-preset-fake_1000-btn'));
    await waitFor(() => {
      expect(useUIStore.getState().projectMetadata).toMatchObject({ id: 'projects/preset_fake_1000', isProfiled: false });
    });
    expect(useJobProgressStore.getState().status).toBe('idle');
    await waitFor(() => {
      expect(projectsCalls >= 2 && settled.info >= 2 && settled.status >= 2).toBe(true);
    });
  });
});

describe('ProjectsView partial open and browse fallback', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('hydrates project metadata when /projects/stages fails (500) on open and populates NewProjectWizard Browse path', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const okSpy = vi.spyOn(showToast, 'success');
    server.use(
      http.get('*/api/v1/projects', () =>
        HttpResponse.json([
          buildProjectSummary({ id: 'p_ready', name: 'Ready Workspace', path: 'C:/Data/ready' }),
        ]),
      ),
      http.get('*/api/v1/projects/status', () => {
        settled.status += 1;
        return HttpResponse.json(buildProjectStatusResponse({ sources_count: 1, disk_total_bytes: 0 }));
      }),
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            name: 'Partial Open',
            link_mode: 'link_only',
            default_reviewer: 'eve',
            sources: [{ name: 's1', path: 'C:/s1.csv', row_count: 750 }],
          }),
        ),
      ),
      http.get('*/api/v1/projects/stages', () => typedProblemResponse({ status: 500, detail: 'Stages unavailable' })),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ full_ready: true, scored_pairs_count: 120, model_version: 'v2' })),
      http.get('*/api/v1/training/models', () => {
        settled.models += 1;
        return HttpResponse.json([]);
      }),
      http.post('*/api/v1/projects/open', () =>
        HttpResponse.json({ path: 'C:/Data/partial_open', name: 'Partial Open', link_mode: 'link_only', has_sources: true, label_count: 4 }),
      ),
    );

    renderWithProviders(<ProjectsView />);
    expect(await screen.findByText('Ready Workspace')).toBeInstanceOf(HTMLElement);
    vi.mocked(open).mockResolvedValueOnce('C:/Data/partial_open');
    await user.click(screen.getByRole('button', { name: 'Open Folder' }));
    await waitFor(() => {
      expect(settled.models).toBe(1);
      expect(useUIStore.getState().projectMetadata).toMatchObject({
        id: 'C:/Data/partial_open',
        name: 'Partial Open',
        linkMode: 'link_only',
        hasSources: true,
        totalRows: 750,
        labelCount: 4,
        hasPredictions: true,
        hasModel: true,
        activeModelVersion: 2,
      });
    });
    expect(useUIStore.getState().activeStage).toBe('ingest');
    expect(useReviewStore.getState().reviewerId).toBe('eve');
    expect(okSpy).toHaveBeenCalledWith('Opened project "Partial Open".');
    expect(errSpy).not.toHaveBeenCalled();

    act(() => {
      useUIStore.getState().setActiveStage('projects');
    });
    await user.click(screen.getByTestId('new-project-btn'));
    vi.mocked(open).mockResolvedValueOnce('D:/Workspaces/custom_dir');
    await user.click(await screen.findByRole('button', { name: 'Browse' }));
    await waitFor(() => {
      const folderInput = screen.getByLabelText('Project Folder') as HTMLInputElement;
      expect(folderInput.value).toBe('D:/Workspaces/custom_dir');
    });
  });
});

describe('ProjectsView inactive project card open and link mode update', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('opens inactive project card on click, updates active-project-link-mode-select, and shows Low Disk and Healthy badges', async () => {
    const user = userEvent.setup();
    const okSpy = vi.spyOn(showToast, 'success');
    const openedPaths: string[] = [];
    let settingsBody: Record<string, unknown> | null = null;
    seedProj('proj_active', { name: 'Active Workspace', path: 'C:/Data/active', linkMode: 'dedupe_only' });
    server.use(
      http.get('*/api/v1/projects', () =>
        HttpResponse.json([
          buildProjectSummary({ id: 'proj_inactive', name: 'Inactive Archive', path: 'C:/Data/inactive' }),
        ]),
      ),
      http.get('*/api/v1/health', () => HttpResponse.json({ status: 'ok' })),
      http.get('*/api/v1/system/info', () => {
        settled.info += 1;
        return HttpResponse.json(
          buildSystemInfoResponse({
            version: '0.1.0',
            ram_total_bytes: 16 * 1024 ** 3,
            ram_available_bytes: 8 * 1024 ** 3,
            threads: 4,
            is_low_memory: false,
          }),
        );
      }),
      http.get('*/api/v1/projects/status', () => {
        settled.status += 1;
        return HttpResponse.json(
          buildProjectStatusResponse({
            is_open: true,
            disk_free_bytes: 1 * 1024 ** 3,
            sources_count: 1,
            disk_total_bytes: 0,
          }),
        );
      }),
      http.put('*/api/v1/projects/settings', async ({ request }) => {
        settingsBody = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ status: 'ok' });
      }),
      http.post('*/api/v1/projects/open', async ({ request }) => {
        const body = (await request.json()) as { path: string };
        openedPaths.push(body.path);
        return HttpResponse.json({ path: body.path, name: 'Inactive Archive', has_sources: true });
      }),
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ name: 'Inactive Archive', link_mode: 'dedupe_only', seed: 512, sources: [{ name: 's1', path: 'C:/s1.csv', row_count: 300 }] })),
      ),
      http.get('*/api/v1/projects/stages', () => HttpResponse.json({})),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({})),
      http.get('*/api/v1/training/models', () => {
        settled.models += 1;
        return HttpResponse.json([]);
      }),
    );

    renderWithProviders(<ProjectsView />);
    expect(await screen.findByText('Inactive Archive')).toBeInstanceOf(HTMLElement);
    expect(await screen.findByText('Low Disk')).toBeInstanceOf(HTMLElement);
    expect(await screen.findByText('Healthy')).toBeInstanceOf(HTMLElement);

    await user.selectOptions(screen.getByTestId('active-project-link-mode-select'), 'link_only');
    await waitFor(() => {
      expect(settingsBody).toEqual({ link_mode: 'link_only' });
    });
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');
    expect(okSpy).toHaveBeenCalledWith('Link mode updated to link_only.');

    const openButtons = screen.getAllByRole('button', { name: 'Open' });
    expect(openButtons).toHaveLength(2);
    await user.click(openButtons[1]!);
    await waitFor(() => {
      expect(openedPaths).toEqual(['C:/Data/inactive']);
    });
    await waitFor(() => {
      expect(settled.models).toBe(1);
      expect(useUIStore.getState().projectMetadata).toMatchObject({
        id: 'C:/Data/inactive',
        name: 'Inactive Archive',
        seed: 512,
        totalRows: 300,
      });
    });
  });
});

describe('ProjectsView offline retry & FUSE tour', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('handles engine connection error retry, Refresh refetch, FUSE Tour dialog open, and settings Diagnostics open state', async () => {
    const user = userEvent.setup();
    let failHealth = true;
    let projectCalls = 0;
    useUIStore.getState().setActiveStage('projects', 'settings');
    server.use(
      http.get('*/api/v1/health', () => {
        if (failHealth) {
          return typedProblemResponse({ status: 503, detail: 'Engine offline' });
        }
        return HttpResponse.json({ status: 'ok', version: '0.1.0' });
      }),
      http.get('*/api/v1/projects', () => {
        projectCalls += 1;
        return HttpResponse.json([
          buildProjectSummary({
            id: `p_${projectCalls}`,
            name: projectCalls === 1 ? 'Initial Workspace' : 'Refreshed Workspace',
            path: 'C:/Data/w1',
          }),
        ]);
      }),
    );
    const { queryClient } = renderWithProviders(<ProjectsView />);
    expect(await screen.findByText('Failed to establish connection with FUSE Engine')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/Diagnostics: engine & memory governor/i).closest('details')?.open).toBe(true);

    failHealth = false;
    await user.click(screen.getByRole('button', { name: 'Retry Connection' }));
    expect(await screen.findByText('Initial Workspace')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('Failed to establish connection with FUSE Engine')).toBeNull();
    await waitFor(() => {
      expect(settled.info >= 1 && settled.status >= 1).toBe(true);
    });

    await user.click(screen.getByRole('button', { name: 'Refresh projects list' }));
    expect(await screen.findByText('Refreshed Workspace')).toBeInstanceOf(HTMLElement);
    expect(projectCalls).toBeGreaterThanOrEqual(2);

    await user.click(screen.getByRole('button', { name: 'Open FUSE Tour dialog' }));
    expect(await screen.findByText('Offline Entity-Resolution Workbench')).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(queryClient.isFetching()).toBe(0);
    });
  });

  it('completes syncActiveModelMetadata on project reopen even when ProjectsView unmounts immediately (F-104)', async () => {
    const user = userEvent.setup();
    let resolveModels!: (res: Response) => void;
    server.use(
      http.get('*/api/v1/projects', () =>
        HttpResponse.json([
          buildProjectSummary({ id: 'C:/Data/reopened', name: 'Reopened Project', path: 'C:/Data/reopened' }),
        ]),
      ),
      http.post('*/api/v1/projects/open', () =>
        HttpResponse.json({
          id: 'C:/Data/reopened',
          name: 'Reopened Project',
          path: 'C:/Data/reopened',
          has_sources: true,
          is_profiled: true,
          is_normalized: true,
          has_model: true,
          has_predictions: true,
          has_clusters: false,
        }),
      ),
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ name: 'Reopened Project', link_mode: 'dedupe_only' })),
      ),
      http.get('*/api/v1/training/models', () => new Promise<Response>((r) => { resolveModels = r; })),
    );

    const view = renderWithProviders(<ProjectsView />);
    const openBtn = await screen.findByRole('button', { name: 'Open' });
    await user.click(openBtn);
    await waitFor(() => expect(useUIStore.getState().selectedProject).toBe('C:/Data/reopened'));
    await waitFor(() => expect(resolveModels).toBeTypeOf('function'));

    // Simulate App.tsx switching away from ProjectsView upon project open
    view.unmount();

    await act(async () => {
      resolveModels(HttpResponse.json({ rows: [buildModelVersionSummary({ version: 'v2', applied: true })] }));
      await Promise.resolve();
    });
    await waitFor(() => {
      expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(2);
      expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);
    });
  });
});
