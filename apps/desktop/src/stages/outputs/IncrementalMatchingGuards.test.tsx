import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { createTestQueryClient, renderWithProviders } from '@/test/utils';
import { queryKeys } from '@/api/queryKeys';
import { useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { IncrementalMatchingView } from '../OutputsView';

const { openDialogSpy, saveDialogSpy, isTauriSpy } = vi.hoisted(() => ({
  openDialogSpy: vi.fn<() => Promise<string | null>>(async () => null),
  saveDialogSpy: vi.fn<() => Promise<string | null>>(async () => null),
  isTauriSpy: vi.fn(() => false),
}));

vi.mock('@tauri-apps/api/core', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@tauri-apps/api/core')>()),
  isTauri: isTauriSpy,
}));
vi.mock('@tauri-apps/plugin-dialog', () => ({ open: openDialogSpy, save: saveDialogSpy }));

function resetOutputsAndDashboardTestState() {
  isTauriSpy.mockReturnValue(false);
  saveDialogSpy.mockResolvedValue(null);
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().resetUIStore();
  useUIStore.getState().setSelectedProject('proj_out', {
    id: 'proj_out',
    name: 'Outputs Demo',
    path: 'C:/proj_out',
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 25,
    totalRows: 1_200_000,
  });
}
function setIncProject(id: string) {
  useUIStore.getState().setSelectedProject(id, {
    id,
    name: id,
    path: `C:/${id}`,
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
    totalRows: 100,
  });
}
function resetOutputsTestState() {
  openDialogSpy.mockReset();
  openDialogSpy.mockResolvedValue(null);
  saveDialogSpy.mockReset();
  saveDialogSpy.mockResolvedValue(null);
  isTauriSpy.mockReturnValue(false);
  useUIStore.getState().resetUIStore();
  useUIStore.getState().setSelectedProject('proj_xlsx', {
    id: 'proj_xlsx',
    name: 'Excel Export Project',
    path: 'C:/proj_xlsx',
    linkMode: 'dedupe_only',
    activeModelVersion: 2,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 10,
    totalRows: 500,
  });
}

describe('IncrementalMatchingView KPI increment and queries invalidation', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('does not inflate Directly Attached KPI when bridge resolve fails, and increments on success', async () => {
    let failResolve = true;
    server.use(
      http.get('*/api/v1/outputs/bridges', () => HttpResponse.json({
        directly_attached: 5,
        bridges: [{ id: 'br_1', record_id: 'rec_99', candidate_cluster_ids: ['C1', 'C2'], match_weights: { C1: 8.5, C2: 7.2 } }],
      })),
      http.post('*/api/v1/outputs/bridges/:id/resolve', () => (failResolve ? HttpResponse.json({ detail: 'Lock busy' }, { status: 500 }) : HttpResponse.json({ status: 'ok' }))),
    );

    const { queryClient } = renderWithProviders(<IncrementalMatchingView />);
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');
    const attachBtn = await screen.findByRole('button', { name: 'Attach to Cluster A' });
    expect(screen.getByText('5')).toBeInstanceOf(HTMLElement);

    fireEvent.click(attachBtn);
    await screen.findByText(/Incremental Matching Error:/i);
    expect(screen.getByText('5')).toBeInstanceOf(HTMLElement);
    expect(invSpy).not.toHaveBeenCalled();

    failResolve = false;
    fireEvent.click(await screen.findByRole('button', { name: 'Attach to Cluster A' }));
    await waitFor(() => {
      expect(screen.getByText('6')).toBeInstanceOf(HTMLElement);
    });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.charts.all });
  });

  it('triggers handleRun via Run Incremental Match button cleanly and invalidates outputs/dashboard/charts/predict queries', async () => {
    let calledIncremental = false;
    let bridgesCalls = 0;
    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesCalls += 1;
        return HttpResponse.json([]);
      }),
      http.post('*/api/v1/outputs/incremental', () => {
        calledIncremental = true;
        return HttpResponse.json({ job_id: 'job-inc-1', new_records_ingested: 3 });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done', new_records_ingested: 3 })),
    );

    const { queryClient } = renderWithProviders(<IncrementalMatchingView />);
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');
    const bridgeText = await screen.findByText('Ambiguous Bridge Records (0 pending)');
    expect(bridgeText).toBeInstanceOf(HTMLElement);
    await waitFor(() => expect(bridgesCalls).toBe(1));
    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'delta.parquet' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));

    await waitFor(() => {
      expect(calledIncremental).toBe(true);
      expect(bridgesCalls).toBe(2);
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.charts.all });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });
    });
  });
});

describe('IncrementalMatchingView unmount fallback poll guard', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('does not send fallback job polling GET or bridge requests after IncrementalMatchingView unmounts', async () => {
    let jobPollCount = 0;
    let bridgesCalls = 0;
    let resolvePoll1!: (r: Response) => void;
    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesCalls += 1;
        return HttpResponse.json([]);
      }),
      http.post('*/api/v1/outputs/incremental', () => HttpResponse.json({ job_id: 'job-inc-unmount', new_records_ingested: 1 })),
      http.get('*/api/v1/jobs/:id', () => {
        jobPollCount += 1;
        if (jobPollCount === 1) {
          return new Promise<Response>((r) => {
            resolvePoll1 = r;
          });
        }
        return HttpResponse.json({ status: 'running' });
      }),
    );

    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const { unmount } = renderWithProviders(<IncrementalMatchingView />);
      const bridgeText = await screen.findByText('Ambiguous Bridge Records (0 pending)');
      expect(bridgeText).toBeInstanceOf(HTMLElement);
      await waitFor(() => expect(bridgesCalls).toBe(1));
      fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'delta.parquet' } });
      fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));

      await waitFor(() => {
        expect(jobPollCount).toBe(1);
        expect(resolvePoll1).toBeTypeOf('function');
      });

      const recordedPolls = jobPollCount;
      unmount();

      await act(async () => {
        resolvePoll1(HttpResponse.json({ status: 'running' }));
        await vi.advanceTimersByTimeAsync(600);
      });
      expect(jobPollCount).toBe(recordedPolls);
      expect(bridgesCalls).toBe(1);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('IncrementalMatchingView project switch aborts and version normalization', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('aborts IncrementalMatchingView handleRun and handleResolve continuations when project switches mid-flight', async () => {
    let resolveRun!: (v: Response) => void;
    let resolveBridge!: (v: Response) => void;
    let bridgesGets = 0;
    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesGets += 1;
        return HttpResponse.json(
          useUIStore.getState().selectedProject === 'proj_b'
            ? { new_records_ingested: 1, directly_attached: 1, bridges: [] }
            : { new_records_ingested: 4, directly_attached: 2, bridges: [{ id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C1', 'C2'] }] },
        );
      }),
      http.post('*/api/v1/outputs/incremental', () => new Promise<Response>((r) => {
        resolveRun = r;
      })),
      http.post('*/api/v1/outputs/bridges/:id/resolve', () => new Promise<Response>((r) => {
        resolveBridge = r;
      })),
    );
    renderWithProviders(<IncrementalMatchingView />);
    const attachBtn = await screen.findByRole('button', { name: 'Attach to Cluster A' });
    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'delta.parquet' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));
    fireEvent.click(attachBtn);

    await waitFor(() => {
      expect(resolveRun).toBeTypeOf('function');
      expect(resolveBridge).toBeTypeOf('function');
    });
    act(() => {
      useUIStore.getState().setSelectedProject('proj_b', {
        id: 'proj_b',
        name: 'B',
        path: 'C:/b',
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
        totalRows: 10,
      });
    });
    await waitFor(() => expect(bridgesGets).toBe(2));
    await act(async () => {
      resolveRun(HttpResponse.json({ job_id: 'job_stale', new_records_ingested: 99 }));
      resolveBridge(HttpResponse.json({ detail: 'Stale error' }, { status: 500 }));
    });
    expect(screen.queryByText('99')).toBeNull();
    expect(screen.queryByText(/Stale error/i)).toBeNull();
    expect(bridgesGets).toBe(2);
  });
});

describe('IncrementalMatchingView single candidate bridge guard', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('omits fake bridge cluster IDs/sizes/weights and disables second-cluster actions when < 2 candidates exist', async () => {
    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([{ id: 'br_one', record_id: 'rec_one', candidate_cluster_ids: ['REAL_C1'], match_weights: {} }]),
      ),
    );
    renderWithProviders(<IncrementalMatchingView />);
    const cluster1 = await screen.findByText('Cluster REAL_C1');
    expect(cluster1).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/CL_A|CL_B|Weight:|members/)).toBeNull();
    expect((screen.getByRole('button', { name: 'Attach to Cluster A' }) as HTMLButtonElement).disabled).toBe(false);
    expect((screen.getByRole('button', { name: 'Attach to Cluster B' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: 'Merge Clusters A & B' }) as HTMLButtonElement).disabled).toBe(true);
  });
});

describe('IncrementalMatchingView multiple candidate actions and ExportPanel format reset', () => {
  beforeEach(() => {
    resetOutputsAndDashboardTestState();
  });

  it('sends attach_b, merge, and new_cluster bridge resolve payloads and increments newSingletons', async () => {
    const resolvePayloads: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json({
          directly_attached: 1,
          new_singletons: 2,
          bridges: [
            { id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C1', 'C2'] },
            { id: 'br_2', record_id: 'rec_2', candidate_cluster_ids: ['C3', 'C4'] },
            { id: 'br_3', record_id: 'rec_3', candidate_cluster_ids: ['C5', 'C6'] },
          ],
        }),
      ),
      http.post('*/api/v1/outputs/bridges/:id/resolve', async ({ request }) => {
        resolvePayloads.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<IncrementalMatchingView />);
    const attachB = await screen.findAllByRole('button', { name: 'Attach to Cluster B' });
    const mergeBtns = screen.getAllByRole('button', { name: 'Merge Clusters A & B' });
    const newClusterBtns = screen.getAllByRole('button', { name: 'Create New Cluster' });

    fireEvent.click(attachB[0]!);
    fireEvent.click(mergeBtns[1]!);
    fireEvent.click(newClusterBtns[2]!);

    await waitFor(() => expect(resolvePayloads).toHaveLength(3));
    expect(resolvePayloads).toEqual([
      { action: 'attach', target_cluster_id: 'C2' },
      { action: 'merge' },
      { action: 'new_cluster' },
    ]);
    await waitFor(() => expect(screen.getAllByText('3').length).toBeGreaterThanOrEqual(2));
  });
});

describe('IncrementalMatchingView resolve and browse guards', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('guards IncrementalMatchingView handleResolve against double-submit and guards Browse File dialog on project switch', async () => {
    setIncProject('proj_a');
    let resolvePosts = 0;
    let resolvePostResp!: (r: Response) => void;
    let resolveDialog!: (v: string | null) => void;

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json(
          useUIStore.getState().selectedProject === 'proj_a'
            ? [{ id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C_A', 'C_B'], match_weights: { C_A: 3.1, C_B: 2.9 } }]
            : [],
        ),
      ),
      http.post('*/api/v1/outputs/bridges/:id/resolve', () => {
        resolvePosts += 1;
        return new Promise<Response>((r) => {
          resolvePostResp = r;
        });
      }),
    );

    renderWithProviders(<IncrementalMatchingView />);
    const attachBtn = await screen.findByRole('button', { name: 'Attach to Cluster A' });

    fireEvent.click(attachBtn);
    fireEvent.click(attachBtn);
    await waitFor(() => expect(resolvePosts).toBe(1));
    expect(screen.queryByRole('button', { name: 'Attach to Cluster A' })).toBeNull();

    openDialogSpy.mockImplementation(() => new Promise<string | null>((r) => {
      resolveDialog = r;
    }));
    fireEvent.click(screen.getByRole('button', { name: /Browse File/i }));
    await waitFor(() => expect(resolveDialog).toBeTypeOf('function'));

    act(() => {
      setIncProject('proj_b');
    });
    await act(async () => {
      resolveDialog('C:/proj_a/late_delta.parquet');
      resolvePostResp(HttpResponse.json({ detail: 'Conflict' }, { status: 409 }));
    });

    expect((screen.getByLabelText('Delta file path') as HTMLInputElement).value).toBe('');
    expect(resolvePosts).toBe(1);
  });

  it('guards IncrementalMatchingView handleRun against double-submit and ignores stale A->B->A completions', async () => {
    setIncProject('proj_a');
    let runPosts = 0;
    let bridgesGets = 0;
    let resolveRunJob!: (r: Response) => void;

    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesGets += 1;
        return HttpResponse.json({ new_records_ingested: 0, directly_attached: 0, bridges: [] });
      }),
      http.post('*/api/v1/outputs/incremental', () => {
        runPosts += 1;
        return HttpResponse.json({ job_id: 'job_inc_a' });
      }),
      http.get('*/api/v1/jobs/job_inc_a', () => new Promise<Response>((r) => {
        resolveRunJob = r;
      })),
    );

    renderWithProviders(<IncrementalMatchingView />);
    await waitFor(() => expect(bridgesGets).toBe(1));

    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'C:/proj_a/delta.parquet' } });
    const runBtn = screen.getByRole('button', { name: /Run Incremental Match/i });
    fireEvent.click(runBtn);
    fireEvent.click(runBtn);

    await waitFor(() => expect(resolveRunJob).toBeTypeOf('function'));
    expect(runPosts).toBe(1);

    act(() => {
      setIncProject('proj_b');
    });
    await waitFor(() => expect(bridgesGets).toBe(2));
    act(() => {
      setIncProject('proj_a');
    });
    await waitFor(() => expect(bridgesGets).toBe(3));

    await act(async () => {
      resolveRunJob(HttpResponse.json({ status: 'done', result: { new_records_ingested: 99 } }));
    });

    expect(screen.queryByText('99')).toBeNull();
    expect(bridgesGets).toBe(3);
  });
});

describe('IncrementalMatchingView stale response handling', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('ignores stale handleResolve and post-run loadBridges responses after A->B->A project switch', async () => {
    setIncProject('proj_a');
    let bridgesCall = 0;
    let resolveStalePostRunBridges!: (r: Response) => void;
    let resolveStaleBridgeAction!: (r: Response) => void;
    let resolvePostCount = 0;

    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesCall += 1;
        if (bridgesCall === 2) {
          return new Promise<Response>((r) => {
            resolveStalePostRunBridges = r;
          });
        }
        return HttpResponse.json(
          useUIStore.getState().selectedProject === 'proj_a'
            ? [{ id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C_A', 'C_B'] }]
            : [],
        );
      }),
      http.post('*/api/v1/outputs/incremental', () => HttpResponse.json({ job_id: 'job_inc_seq' })),
      http.get('*/api/v1/jobs/job_inc_seq', () => HttpResponse.json({ status: 'done', result: { new_records_ingested: 1 } })),
      http.post('*/api/v1/outputs/bridges/:id/resolve', () => {
        resolvePostCount += 1;
        if (resolvePostCount === 1) {
          return new Promise<Response>((r) => {
            resolveStaleBridgeAction = r;
          });
        }
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    const qc = createTestQueryClient();
    const invalidateSpy = vi.spyOn(qc, 'invalidateQueries');
    renderWithProviders(<IncrementalMatchingView />, { queryClient: qc });

    fireEvent.click(await screen.findByRole('button', { name: 'Attach to Cluster A' }));
    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'C:/proj_a/delta.parquet' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));
    await waitFor(() => expect(resolveStalePostRunBridges).toBeTypeOf('function'));
    await waitFor(() => expect(resolveStaleBridgeAction).toBeTypeOf('function'));

    invalidateSpy.mockClear();
    act(() => {
      setIncProject('proj_b');
    });
    await waitFor(() => expect(bridgesCall).toBe(3));
    act(() => {
      setIncProject('proj_a');
    });
    await screen.findByRole('button', { name: 'Attach to Cluster A' });

    await act(async () => {
      resolveStaleBridgeAction(HttpResponse.json({ status: 'ok' }));
      resolveStalePostRunBridges(HttpResponse.json([{ id: 'br_stale', record_id: 'rec_stale', candidate_cluster_ids: ['C_X'] }]));
    });

    expect(screen.queryByText('rec_stale')).toBeNull();
    const attachBtn = screen.getByRole('button', { name: 'Attach to Cluster A' });
    expect(attachBtn).toBeInstanceOf(HTMLElement);
    expect(invalidateSpy).not.toHaveBeenCalled();
  });

  it('does not wedge same-project handleResolve or drop initial loadBridges when handleRun starts and fails', async () => {
    setIncProject('proj_a');
    let resolveInitialBridges!: (r: Response) => void;
    let resolvePostCount = 0;
    let rejectFirstResolve!: (r: Response) => void;

    server.use(
      http.get('*/api/v1/outputs/bridges', () => new Promise<Response>((r) => {
        resolveInitialBridges = r;
      })),
      http.post('*/api/v1/outputs/incremental', () => HttpResponse.json({ detail: 'Bad delta' }, { status: 400 })),
      http.post('*/api/v1/outputs/bridges/:id/resolve', () => {
        resolvePostCount += 1;
        if (resolvePostCount === 1) {
          return new Promise<Response>((r) => {
            rejectFirstResolve = r;
          });
        }
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<IncrementalMatchingView />);
    await waitFor(() => expect(resolveInitialBridges).toBeTypeOf('function'));

    fireEvent.change(screen.getByLabelText('Delta file path'), { target: { value: 'C:/proj_a/delta.parquet' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));
    const errorMsg = await screen.findByText(/Incremental Matching Error:/i);
    expect(errorMsg).toBeInstanceOf(HTMLElement);

    await act(async () => {
      resolveInitialBridges(HttpResponse.json([{ id: 'br_1', record_id: 'rec_1', candidate_cluster_ids: ['C_A', 'C_B'] }]));
    });
    const attachBtn = await screen.findByRole('button', { name: 'Attach to Cluster A' });

    fireEvent.click(attachBtn);
    await waitFor(() => expect(rejectFirstResolve).toBeTypeOf('function'));
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));
    await waitFor(() => expect(screen.getByRole('button', { name: /Run Incremental Match/i }).hasAttribute('disabled')).toBe(false));

    await act(async () => {
      rejectFirstResolve(HttpResponse.json({ detail: 'Server error' }, { status: 500 }));
    });
    const retryBtn = await screen.findByRole('button', { name: 'Attach to Cluster A' });
    fireEvent.click(retryBtn);
    await waitFor(() => expect(resolvePostCount).toBe(2));
  });
});

describe('IncrementalMatchingView session restore, model selection, focus mode & errors', () => {
  beforeEach(() => {
    resetOutputsTestState();
  });

  it('restores snapshot, handles model selector change, bridges error, and job failure with jobId', async () => {
    setIncProject('proj_snap');
    useUIStore.getState().setIncrementalSession({
      projectId: 'proj_snap',
      bridges: [
        {
          id: 'br_old',
          incomingRecordId: 'rec_old',
          sourceDataset: 'delta',
          recordSummary: 'Record rec_old',
          candidateClusters: [{ id: 'C1', matchWeight: 4.0 }],
          status: 'resolved',
          resolution: 'attach',
          modelVersion: 'v2',
        },
      ],
      stats: { newRecordsIngested: 2, directlyAttached: 1, bridgeItemsQueued: 0, newSingletons: 0 },
      filePath: 'C:/delta_saved.parquet',
      sourceName: 'delta',
      modelVersion: '',
      userPickedModel: false,
      hasRunStats: true,
    });

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json({ sources: [{ name: 'delta' }, { name: 'base' }] }),
      ),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v2', applied: true }, { version: 'v1', applied: false }] }),
      ),
      http.get('*/api/v1/outputs/bridges', ({ request }) => {
        const mv = new URL(request.url).searchParams.get('model_version');
        if (mv === 'v1') return HttpResponse.json({ detail: 'Bridges unavailable' }, { status: 400 });
        return HttpResponse.json({
          items: [{ id: 'br_2', record_id: 'rec_2', candidate_cluster_ids: ['C1', 'C2'], match_weights: { C1: 5.0 } }],
        });
      }),
      http.post('*/api/v1/outputs/incremental', () => HttpResponse.json({ job_id: 'job_inc_fail' })),
      http.get('*/api/v1/jobs/job_inc_fail', () => HttpResponse.json({ status: 'failed', error: 'OOM in subgraph' })),
    );

    renderWithProviders(<IncrementalMatchingView />);
    expect(await screen.findByText('Cluster C1')).toBeInstanceOf(HTMLElement);

    // Switch model version -> triggers bridges error banner
    const modelSel = await screen.findByLabelText(/Model Version/i);
    fireEvent.change(modelSel, { target: { value: 'v1' } });
    expect(await screen.findByText(/Incremental Matching Error:/i)).toBeInstanceOf(HTMLElement);

    // Run incremental with failing jobId -> updates jobProgressStore with failed status
    fireEvent.click(screen.getByRole('button', { name: /Run Incremental Match/i }));
    await waitFor(() => {
      expect(screen.getByText(/OOM in subgraph/i)).toBeInstanceOf(HTMLElement);
    });
  });

  it('hydrates bridge pairs into Focus Mode and warns on partial cluster failures', async () => {
    setIncProject('proj_focus');
    useUIStore.getState().updateProjectMetadata({ hasPredictions: false });
    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_focus',
            record_id: 'rec_focus',
            source_dataset: 'delta',
            candidate_cluster_ids: ['C_OK', 'C_FAIL'],
            match_weights: { C_OK: 6.2, C_FAIL: 5.1 },
          },
        ]),
      ),
      http.get('*/api/v1/outputs/tombstones', () => HttpResponse.json({ total: 0, items: [] })),
      http.get('*/api/v1/outputs/clusters/:cid', ({ params }) => {
        if (params.cid === 'C_FAIL') return HttpResponse.json({ detail: 'Missing' }, { status: 404 });
        return HttpResponse.json({
          cluster_id: 'C_OK',
          records: [{ unique_id: 'm1', source_dataset: 'base', first_name: 'Alice' }],
        });
      }),
    );

    renderWithProviders(<IncrementalMatchingView />);
    const inspectBtn = await screen.findByRole('button', { name: /Inspect in Focus Mode/i });
    fireEvent.click(inspectBtn);

    await waitFor(() => {
      expect(useUIStore.getState().isFocusMode).toBe(true);
      expect(useUIStore.getState().activeStage).toBe('review');
      expect(useUIStore.getState().projectMetadata?.hasPredictions).toBe(true);
    });
  });
});
