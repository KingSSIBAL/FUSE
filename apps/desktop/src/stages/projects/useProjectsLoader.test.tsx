import React from 'react';
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { open } from '@tauri-apps/plugin-dialog';
import { ApiClient } from '@/api/client';
import { showToast } from '@/lib/toast';
import { useUIStore } from '@/state/useUIStore';
import { server } from '@/test/setup';
import { TEST_ENDPOINT } from '@/test/utils';
import { useProjectsLoader } from './useProjectsLoader';
import type { SplinkPreset } from './projectHelpers';

vi.mock('@tauri-apps/plugin-dialog', () => ({ open: vi.fn() }));

const PRESET: SplinkPreset = {
  id: 'fake_1000',
  title: 'Fake 1000',
  desc: 'Synthetic people dataset',
  linkMode: 'dedupe_only',
  rows: 1000,
  clusters: 250,
};

function makeWrapper() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={qc}>{children}</QueryClientProvider>
  );
}

describe('useProjectsLoader preset loading and directory opening', () => {
  beforeEach(() => {
    vi.mocked(open).mockReset();
    useUIStore.getState().resetUIStore();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('guards null client for both preset load and directory open', async () => {
    const errSpy = vi.spyOn(showToast, 'error').mockReturnValue('e');
    const { result } = renderHook(() => useProjectsLoader(null), { wrapper: makeWrapper() });

    await act(async () => {
      await result.current.handleLoadPreset(PRESET);
      await result.current.handleOpenDirectory('C:/demo');
    });

    expect(errSpy).toHaveBeenCalledWith('Engine client not connected. Cannot load preset.');
    expect(errSpy).toHaveBeenCalledWith('Engine client not connected.');
    expect(result.current.projectsList).toEqual([]);
  });

  it('loads preset with fallback project_path and surfaces error toast on failure', async () => {
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('ok');
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('err');
    const onSuccess = vi.fn();
    let calls = 0;
    server.use(
      http.get('*/api/v1/projects', () => HttpResponse.json([])),
      http.post('*/api/v1/projects/datasets/fake_1000/load', () => {
        calls += 1;
        if (calls === 1) return HttpResponse.json({ project_path: 'C:/presets/fake_1000', profile_job_ids: ['j1'] });
        return HttpResponse.json({ detail: 'Disk full' }, { status: 500 });
      }),
    );

    const client = new ApiClient(TEST_ENDPOINT);
    const { result } = renderHook(() => useProjectsLoader(client), { wrapper: makeWrapper() });

    await act(async () => {
      await result.current.handleLoadPreset(PRESET, onSuccess);
    });
    expect(onSuccess).toHaveBeenCalledTimes(1);
    expect(okSpy).toHaveBeenCalledWith(expect.stringContaining('fake_1000'));
    expect(useUIStore.getState().selectedProject).toBe('C:/presets/fake_1000');

    await act(async () => {
      await result.current.handleLoadPreset(PRESET);
    });
    expect(probSpy).toHaveBeenCalledWith('Failed to load preset', expect.anything());
  });

  it('opens project via Tauri dialog, handles cancel/dialog throw, marks stale stages, and reports open error', async () => {
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('ok');
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('err');
    let openCalls = 0;
    server.use(
      http.get('*/api/v1/projects', () => HttpResponse.json([])),
      http.post('*/api/v1/projects/open', () => {
        openCalls += 1;
        if (openCalls === 1) return HttpResponse.json({ name: 'DemoProj', path: 'C:/demo.fuse' });
        return HttpResponse.json({ detail: 'Locked' }, { status: 423 });
      }),
      http.get('*/api/v1/projects/config', () => HttpResponse.json({ default_reviewer: 'Ada' })),
      http.get('*/api/v1/projects/status', () => HttpResponse.json({ detail: 'err' }, { status: 500 })),
      http.get('*/api/v1/projects/stages', () =>
        HttpResponse.json({
          stages: {
            ingest: { status: 'done', stale: true, reason: 'Source changed' },
            unknown_stage: { status: 'done', stale: true, reason: 'Ignored' },
          },
        }),
      ),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ detail: 'err' }, { status: 500 })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [], total: 0 })),
    );

    const client = new ApiClient(TEST_ENDPOINT);
    const { result } = renderHook(() => useProjectsLoader(client), { wrapper: makeWrapper() });

    // Dialog returns null -> no-op
    vi.mocked(open).mockResolvedValueOnce(null);
    await act(async () => {
      await result.current.handleOpenDirectory();
    });
    expect(openCalls).toBe(0);

    // Dialog throws -> silently caught, no-op
    vi.mocked(open).mockRejectedValueOnce(new Error('dialog unavailable'));
    await act(async () => {
      await result.current.handleOpenDirectory();
    });
    expect(openCalls).toBe(0);

    // Dialog returns trimmed path -> opens, tolerates partial sub-query failures, marks stale stage
    vi.mocked(open).mockResolvedValueOnce('  C:/demo.fuse  ');
    await act(async () => {
      await result.current.handleOpenDirectory();
    });
    await waitFor(() => expect(okSpy).toHaveBeenCalledWith('Opened project "DemoProj".'));
    expect(useUIStore.getState().stageStatuses.ingest.status).toBe('stale');

    // Direct open failure surfaces problem toast
    await act(async () => {
      await result.current.handleOpenDirectory('C:/locked.fuse');
    });
    expect(probSpy).toHaveBeenCalledWith('Failed to open project directory', expect.anything());
  });
});
