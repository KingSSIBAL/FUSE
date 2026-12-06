import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import {
  buildProjectStatusResponse,
  buildProjectSummary,
  buildSystemInfoResponse
} from '@/test/mswTyped';
import { ProjectsView, SystemGovernorCards } from '../ProjectsView';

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

describe('SystemGovernorCards RAM Low RAM warning', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders project list, loads fake_1000 preset, and surfaces SystemGovernorCards Low RAM warning', async () => {
    const user = userEvent.setup();
    let presetLoaded = false;
    server.use(
      http.get('*/api/v1/projects', () =>
        HttpResponse.json([
          buildProjectSummary({
            id: 'proj_1',
            name: 'Hospital Registry',
            path: 'C:/Data/hosp',
          }),
        ]),
      ),
      http.post('*/api/v1/projects/datasets/fake_1000/load', () => {
        presetLoaded = true;
        return HttpResponse.json({ path: 'projects/preset_fake_1000' });
      }),
      http.get('*/api/v1/system/info', () => {
        settled.info += 1;
        return HttpResponse.json(
          buildSystemInfoResponse({
            version: '0.1.0',
            ram_total_bytes: 16 * 1024 ** 3,
            ram_available_bytes: 1 * 1024 ** 3,
            duckdb_memory_usage_bytes: 512 * 1024 ** 2,
            duckdb_memory_limit_bytes: 4 * 1024 ** 3,
            threads: 8,
            is_low_memory: true,
          }),
        );
      }),
      http.get('*/api/v1/projects/status', () => {
        settled.status += 1;
        return HttpResponse.json(buildProjectStatusResponse({ disk_free_bytes: 10 * 1024 ** 3, disk_total_bytes: 0 }));
      }),
    );

    const { queryClient, container } = renderWithProviders(<ProjectsView />);

    expect(await screen.findByText('Hospital Registry', undefined, { timeout: 5000 })).toBeInstanceOf(HTMLElement);
    expect(await screen.findByText('Low RAM', undefined, { timeout: 5000 })).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(settled.info >= 1 && settled.status >= 1).toBe(true);
    });

    await user.click(screen.getByTestId('open-preset-modal-btn'));
    await user.click(await screen.findByTestId('load-preset-fake_1000-btn'));
    await waitFor(() => {
      expect(presetLoaded).toBe(true);
      expect(useUIStore.getState().activeStage).toBe('ingest');
      expect(useUIStore.getState().projectMetadata?.seed).toBe(42);
      expect(screen.queryByTestId('load-preset-fake_1000-btn')).toBeNull();
      expect(settled.info >= 2 && settled.status >= 2).toBe(true);
      expect(queryClient.isFetching()).toBe(0);
    });
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('SystemGovernorCards RAM 100% and progressbar check', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('handles ram_available_bytes === 0 as 100% RAM usage and renders progressbar directly without role="meter"', async () => {
    server.use(
      http.get('*/api/v1/system/info', () => {
        settled.info += 1;
        return HttpResponse.json(
          buildSystemInfoResponse({
            version: '0.1.0',
            ram_total_bytes: 16 * 1024 ** 3,
            ram_available_bytes: 0,
            duckdb_memory_usage_bytes: 512 * 1024 ** 2,
            duckdb_memory_limit_bytes: 4 * 1024 ** 3,
            threads: 8,
            is_low_memory: true,
          }),
        );
      }),
      http.get('*/api/v1/projects/status', () => {
        settled.status += 1;
        return HttpResponse.json(buildProjectStatusResponse({ disk_free_bytes: 10 * 1024 ** 3, disk_total_bytes: 0 }));
      }),
    );
    renderWithProviders(<SystemGovernorCards />);
    expect(await screen.findByText('100%')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByRole('meter')).toBeNull();
    await waitFor(() => {
      expect(settled.info >= 1 && settled.status >= 1).toBe(true);
    });
  });
});

describe('SystemGovernorCards Disk clamp between 0 and 100', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('clamps diskPct calculation between 0 and 100 in SystemGovernorCards', async () => {
    server.use(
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
        return HttpResponse.json({ disk_free_bytes: 100 * 1024 ** 3 });
      }),
    );
    renderWithProviders(<SystemGovernorCards />);
    const diskMeter = await screen.findByLabelText('Available disk storage space');
    await waitFor(() => {
      expect(settled.info >= 1 && settled.status >= 1).toBe(true);
      expect(diskMeter.getAttribute('aria-valuenow')).toBe('100');
    });
  });
});

describe('SystemGovernorCards closed project measuring state', () => {
  beforeEach(resetTestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('treats closed-project disk_free_bytes as null in SystemGovernorCards without Low Disk warning', async () => {
    server.use(
      http.get('*/api/v1/system/info', () => {
        settled.info += 1;
        return HttpResponse.json(
          buildSystemInfoResponse({
            version: '0.1.0',
            ram_total_bytes: 16 * 1024 ** 3,
            ram_available_bytes: 8 * 1024 ** 3,
            duckdb_memory_usage_bytes: 0,
            duckdb_memory_limit_bytes: 4 * 1024 ** 3,
            threads: 4,
            is_low_memory: false,
            disk_free_bytes: null as unknown as number,
          }),
        );
      }),
      http.get('*/api/v1/projects/status', () => {
        settled.status += 1;
        return HttpResponse.json({ is_open: false, disk_free_bytes: 0 });
      }),
    );
    renderWithProviders(<SystemGovernorCards />);
    expect(await screen.findByText('Threads: 4')).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(settled.info >= 1 && settled.status >= 1).toBe(true);
    });
    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByText('Measuring...')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('Low Disk')).toBeNull();
    expect(screen.queryByText('0 B')).toBeNull();
    expect(screen.getAllByText('Optimal').length).toBeGreaterThanOrEqual(2);
  });
});
