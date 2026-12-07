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
import {
  buildModelVersionSummary,
  buildProjectConfig,
  buildProjectStatusResponse,
  buildProjectSummary,
  buildSystemInfoResponse
} from '@/test/mswTyped';
import { ProjectsView, normalizePath } from '../ProjectsView';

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

describe('ProjectsView model version fallback', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('correctly falls back activeModelVersion when loading projects and opening project directory', async () => {
    const user = userEvent.setup();
    server.use(
      http.get('*/api/v1/projects', () =>
        HttpResponse.json([
          { id: 'p1', name: 'No Model', path: 'C:/Data/p1', hasModel: false, activeModelVersion: 3 },
          { id: 'p2', name: 'Model With Ver', path: 'C:/Data/p2', hasModel: true, activeModelVersion: 2 },
          { id: 'p3', name: 'Model Default Ver', path: 'C:/Data/p3', hasModel: true, activeModelVersion: null },
        ]),
      ),
      http.post('*/api/v1/projects/open', () =>
        HttpResponse.json({ path: 'C:/Data/opened_no_model', has_model: false, active_model_version: 5 }),
      ),
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      http.get('*/api/v1/projects/stages', () => HttpResponse.json({})),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({})),
      http.get('*/api/v1/training/models', () => {
        settled.models += 1;
        return HttpResponse.json([]);
      }),
    );
    renderWithProviders(<ProjectsView />);
    expect(await screen.findByText('No Model')).toBeInstanceOf(HTMLElement);
    expect(await screen.findByText('Model With Ver')).toBeInstanceOf(HTMLElement);
    expect(await screen.findByText('Model Default Ver')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('Model v3')).toBeNull();
    expect(screen.getByText('Model v2')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Model v1')).toBeInstanceOf(HTMLElement);
    vi.mocked(open).mockResolvedValueOnce('C:/Data/opened_no_model');
    await user.click(screen.getByRole('button', { name: 'Open Folder' }));
    await waitFor(() => {
      expect(settled.models).toBe(1);
      expect(useUIStore.getState().projectMetadata).toMatchObject({
        id: 'C:/Data/opened_no_model',
        hasModel: false,
        activeModelVersion: null,
      });
    });
  });
});

describe('ProjectsView path normalization duplicate prevention', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('normalizes slashes and case to prevent Windows path duplicates in ProjectsView (PROJECTS-WIN-PATH-DUPE)', async () => {
    expect(normalizePath('C:\\Users\\Data\\Project')).toBe('c:/users/data/project');
    expect(normalizePath('c:/users/data/project/')).toBe('c:/users/data/project/');
    seedProj('proj_active', { name: 'Active Project', path: 'C:/Data/Hospital_Registry' });
    server.use(
      http.get('*/api/v1/projects', () =>
        HttpResponse.json([
          { id: 'proj_dup', name: 'Duplicate Hospital', path: 'c:\\data\\hospital_registry', linkMode: 'dedupe_only' },
          { id: 'proj_unique', name: 'Unique Patient Linkage', path: 'C:/Data/Other_Project', linkMode: 'dedupe_only' },
        ]),
      ),
    );
    renderWithProviders(<ProjectsView />);
    expect(await screen.findByText('Active Project')).toBeInstanceOf(HTMLElement);
    expect(await screen.findByText('Unique Patient Linkage')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('Duplicate Hospital')).toBeNull();
    await waitFor(() => {
      expect(settled.info >= 1 && settled.status >= 1).toBe(true);
    });
  });
});

describe('ProjectsView matching unlock without macros', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('keeps matching unlocked when reopening a project with macros: [] and trained model or blocking rules', async () => {
    const user = userEvent.setup();
    let openCfg: Record<string, unknown> = {
      name: 'No Macros Trained',
      sources: [{ name: 's1' }],
      macros: [],
      blocking: [{ rule_sql: 'l."id" = r."id"' }],
      comparisons: [],
    };
    let openRes: Record<string, unknown> = { path: 'C:/Data/no_macros_trained', has_model: true };
    server.use(
      http.get('*/api/v1/projects', () =>
        HttpResponse.json([
          buildProjectSummary({
            id: 'dummy',
            name: 'Existing Dummy',
            path: 'C:/Data/dummy',
          }),
        ]),
      ),
      http.get('*/api/v1/projects/status', () => {
        settled.status += 1;
        return HttpResponse.json(buildProjectStatusResponse({ sources_count: 1, disk_total_bytes: 0 }));
      }),
      http.get('*/api/v1/projects/stages', () => HttpResponse.json({})),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({})),
      http.get('*/api/v1/training/models', () => {
        settled.models += 1;
        return HttpResponse.json([]);
      }),
      http.post('*/api/v1/projects/open', () => HttpResponse.json(openRes)),
      http.get('*/api/v1/projects/config', () => HttpResponse.json(openCfg)),
    );
    renderWithProviders(<ProjectsView />);
    expect(await screen.findByText('Existing Dummy')).toBeInstanceOf(HTMLElement);
    vi.mocked(open).mockResolvedValueOnce('C:/Data/no_macros_trained');
    await user.click(screen.getByRole('button', { name: 'Open Folder' }));
    await waitFor(() => {
      expect(settled.models).toBe(1);
      expect(useUIStore.getState().projectMetadata?.isNormalized).toBe(true);
      expect(useUIStore.getState().isStageUnlocked('matching')).toBe(true);
    });

    openCfg = {
      name: 'No Macros Blocking Only',
      sources: [{ name: 's1' }],
      macros: [],
      blocking: [{ rule_sql: 'l."id" = r."id"' }],
      comparisons: [],
    };
    openRes = { path: 'C:/Data/no_macros_blocking', has_model: false };
    vi.mocked(open).mockResolvedValueOnce('C:/Data/no_macros_blocking');
    await user.click(screen.getByRole('button', { name: 'Open Folder' }));
    await waitFor(() => {
      expect(settled.models).toBe(2);
      expect(useUIStore.getState().projectMetadata).toMatchObject({
        id: 'C:/Data/no_macros_blocking',
        isNormalized: true,
      });
      expect(useUIStore.getState().isStageUnlocked('matching')).toBe(true);
    });
  });
});

describe('ProjectsView model sync and reviewer on intro', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('syncs active model metadata on open, syncs reviewer on IntroDialog & preset load, and guards restricted localStorage', async () => {
    const user = userEvent.setup();
    const origGet = localStorage.getItem.bind(localStorage);
    vi.spyOn(localStorage, 'getItem').mockImplementation((k: string) => {
      if (k === 'fuse_intro_completed') {
        throw new Error('Denied');
      }
      return origGet(k);
    });
    server.use(
      http.get('*/api/v1/projects', () => HttpResponse.json([])),
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [{ name: 's1', path: 'C:/s1.csv' }] }))),
      http.get('*/api/v1/projects/stages', () => HttpResponse.json({})),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({})),
      http.post('*/api/v1/projects/datasets/fake_1000/load', () =>
        HttpResponse.json({ path: 'projects/preset_fake_1000' }),
      ),
      http.post('*/api/v1/projects/open', () => HttpResponse.json({ path: 'C:/Data/model_sync' })),
      http.get('*/api/v1/training/models', () => {
        settled.models += 1;
        return HttpResponse.json([
          buildModelVersionSummary({
            version: 'v3',
            applied: true,
            threshold_weight: 2.5,
          }),
        ]);
      }),
    );
    const { queryClient } = renderWithProviders(<ProjectsView />);
    for (let i = 0; i < 3; i += 1) {
      await user.click(await screen.findByRole('button', { name: 'Next' }));
    }
    const reviewerInput = await screen.findByLabelText(/Default Reviewer Name/i);
    await user.clear(reviewerInput);
    await user.type(reviewerInput, 'dana');
    await user.click(screen.getByRole('button', { name: 'Calibrate & Start' }));
    expect(useReviewStore.getState().reviewerId).toBe('dana');
    await waitFor(() => {
      expect(settled.info >= 1 && settled.status >= 1).toBe(true);
    });

    await user.click(screen.getByTestId('open-preset-modal-btn'));
    await user.click(await screen.findByTestId('load-preset-fake_1000-btn'));
    await waitFor(() => {
      expect(useUIStore.getState().selectedProject).toBe('projects/preset_fake_1000');
      expect(screen.queryByTestId('load-preset-fake_1000-btn')).toBeNull();
      expect(settled.info >= 2 && settled.status >= 2).toBe(true);
      expect(queryClient.isFetching()).toBe(0);
    });
    expect(useReviewStore.getState().reviewerId).toBe('dana');

    vi.mocked(open).mockResolvedValueOnce('C:/Data/model_sync');
    await user.click(screen.getByRole('button', { name: 'Open Folder' }));
    await waitFor(() => {
      expect(settled.models).toBe(1);
      expect(settled.info >= 3 && settled.status >= 3).toBe(true);
      expect(useUIStore.getState().projectMetadata).toMatchObject({
        id: 'C:/Data/model_sync',
        hasModel: true,
        isModelApplied: true,
        activeModelVersion: 3,
        decisionThreshold: 2.5,
      });
      expect(queryClient.isFetching()).toBe(0);
    });
  });
});

describe('ProjectsView draft handling and folder creation', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('short-circuits reopening active draft, restores stage staleness & reviewer, and sanitizes Windows folder slugs', async () => {
    const user = userEvent.setup();
    let openCalls = 0;
    let createBody: Record<string, unknown> | null = null;
    let settingsSettled = false;
    seedProj('proj_draft', { name: 'Draft', path: 'C:/Draft', hasSources: false });
    localStorage.setItem('fuse_reviewer_name', 'alice');
    server.use(
      http.get('*/api/v1/projects', () => HttpResponse.json([])),
      http.get('*/api/v1/projects/status', () => {
        settled.status += 1;
        return HttpResponse.json(buildProjectStatusResponse({ sources_count: 1, disk_total_bytes: 0 }));
      }),
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            name: 'Opened',
            default_reviewer: 'bob',
            sources: [{ name: 's1', path: 'C:/s1.csv', row_count: 1200 }],
          }),
        ),
      ),
      http.get('*/api/v1/projects/stages', () =>
        HttpResponse.json({
          stages: {
            ingest: { stage: 'ingest', stale: false },
            blocking: { stage: 'blocking', stale: true, reason: 'Rules edited' },
          },
        }),
      ),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ full_ready: true })),
      http.get('*/api/v1/training/models', () => {
        settled.models += 1;
        return HttpResponse.json([]);
      }),
      http.post('*/api/v1/projects/open', () => {
        openCalls += 1;
        return HttpResponse.json({ path: 'C:/Opened' });
      }),
      http.post('*/api/v1/projects/create', async ({ request }) => {
        createBody = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ id: 'C:/Created', path: String(createBody.path) });
      }),
      http.put('*/api/v1/projects/settings', () => {
        settingsSettled = true;
        return HttpResponse.json({ status: 'ok' });
      }),
    );
    renderWithProviders(<ProjectsView />);
    await user.click(await screen.findByRole('button', { name: 'Open' }));
    expect(openCalls).toBe(0);
    expect(useUIStore.getState().activeStage).toBe('ingest');

    act(() => {
      useUIStore.getState().setActiveStage('projects');
    });
    vi.mocked(open).mockResolvedValueOnce('C:/Opened');
    await user.click(screen.getByRole('button', { name: 'Open Folder' }));
    await waitFor(() => {
      expect(settled.models).toBe(1);
      expect(useUIStore.getState().projectMetadata?.totalRows).toBe(1200);
      expect(useUIStore.getState().stageStatuses.matching).toEqual({ status: 'stale', reason: 'Rules edited' });
      expect(useReviewStore.getState().reviewerId).toBe('bob');
    });

    act(() => {
      useUIStore.getState().setActiveStage('projects');
    });
    await user.click(screen.getByTestId('new-project-btn'));
    await user.type(await screen.findByLabelText('Project Name'), 'Sales: Q1/Q2');
    await user.click(screen.getByRole('button', { name: 'Continue' }));
    await user.click(screen.getByRole('button', { name: 'Continue' }));
    const handleInput = (await screen.findByLabelText('Default Reviewer Handle')) as HTMLInputElement;
    expect(handleInput.value).toBe('bob');
    await user.click(screen.getByRole('button', { name: 'Create Workspace' }));
    await waitFor(() => {
      expect(createBody?.path).toBe('projects/sales_q1_q2');
      expect(settingsSettled).toBe(true);
      expect(useUIStore.getState().activeStage).toBe('ingest');
    });
  });
});

describe('useProjectsLoader error handling, dialog cancel, and partial metadata failures', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('handles dialog cancellation, dialog throw, open error, and partial metadata rejections', async () => {
    const user = userEvent.setup();
    let failOpen = false;
    server.use(
      http.get('*/api/v1/projects', () => HttpResponse.json([])),
      http.post('*/api/v1/projects/open', () =>
        failOpen ? HttpResponse.json({ detail: 'Cannot open' }, { status: 400 }) : HttpResponse.json({ path: 'C:/Data/partial_meta' }),
      ),
      http.get('*/api/v1/projects/config', () => HttpResponse.json({ detail: 'No cfg' }, { status: 404 })),
      http.get('*/api/v1/projects/status', () => HttpResponse.json({ detail: 'No st' }, { status: 404 })),
      http.get('*/api/v1/projects/stages', () => HttpResponse.json({ detail: 'No stg' }, { status: 404 })),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ detail: 'No pred' }, { status: 404 })),
      http.get('*/api/v1/training/models', () => HttpResponse.json([])),
    );

    renderWithProviders(<ProjectsView />);
    await waitFor(() => expect(settled.info >= 1).toBe(true));
    const getOpenBtn = () => screen.getByRole('button', { name: 'Open Folder' }) as HTMLButtonElement;
    await waitFor(() => expect(getOpenBtn().disabled).toBe(false));

    // 1. Dialog returns null (user cancelled)
    vi.mocked(open).mockResolvedValueOnce(null);
    await user.click(getOpenBtn());
    await waitFor(() => {
      expect(vi.mocked(open)).toHaveBeenCalledTimes(1);
      expect(getOpenBtn().disabled).toBe(false);
    });
    expect(useUIStore.getState().selectedProject).toBeNull();

    // 2. Dialog throws error -> swallowed cleanly
    vi.mocked(open).mockRejectedValueOnce(new Error('picker failed'));
    await user.click(getOpenBtn());
    await waitFor(() => {
      expect(vi.mocked(open)).toHaveBeenCalledTimes(2);
      expect(getOpenBtn().disabled).toBe(false);
    });
    expect(useUIStore.getState().selectedProject).toBeNull();

    // 3. Open project fails with 400
    failOpen = true;
    vi.mocked(open).mockResolvedValueOnce('C:/Data/broken_proj');
    await user.click(getOpenBtn());
    await waitFor(() => {
      expect(vi.mocked(open)).toHaveBeenCalledTimes(3);
      expect(getOpenBtn().disabled).toBe(false);
    });
    expect(useUIStore.getState().selectedProject).toBeNull();

    // 4. Open project succeeds even when all 4 secondary metadata endpoints reject
    failOpen = false;
    vi.mocked(open).mockResolvedValueOnce('C:/Data/partial_meta');
    await user.click(getOpenBtn());
    await waitFor(() => {
      expect(useUIStore.getState().selectedProject).toBe('C:/Data/partial_meta');
    });
  });

  it('handles preset load failure cleanly without selecting project', async () => {
    const user = userEvent.setup();
    server.use(
      http.get('*/api/v1/projects', () => HttpResponse.json([])),
      http.post('*/api/v1/projects/datasets/fake_1000/load', () =>
        HttpResponse.json({ detail: 'Preset missing' }, { status: 400 }),
      ),
    );
    renderWithProviders(<ProjectsView />);
    await waitFor(() => expect(settled.info >= 1).toBe(true));
    await user.click(await screen.findByTestId('open-preset-modal-btn'));
    const loadBtn = await screen.findByTestId('load-preset-fake_1000-btn');
    await user.click(loadBtn);
    await waitFor(() => {
      expect((loadBtn as HTMLButtonElement).disabled).toBe(false);
    });
    expect(useUIStore.getState().selectedProject).toBeNull();
  });
});
