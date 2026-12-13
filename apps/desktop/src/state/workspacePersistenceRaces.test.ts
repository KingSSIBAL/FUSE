// @vitest-environment node
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { QueryClient } from '@tanstack/react-query';
import { ApiClient, waitForJob } from '@/api/client';
import { queryKeys } from '@/api/queryKeys';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from './useJobProgressStore';
import { useJobStore } from './useJobStore';
import { useReviewStore, generatePairKey } from './useReviewStore';
import { useUIStore, persistLinkModeChange, persistSeedChange, setActiveQueryClient } from './useUIStore';

function resetStores(): void {
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useReviewStore.getState().resetReviewStore();
}

const mockReqClient = (fn: (path: string, body: never) => Promise<unknown>) =>
  ({
    requestRaw: async (url: string, opts?: RequestInit) => ({
      data:
        typeof opts?.body === 'string'
          ? await fn(url, JSON.parse(opts.body) as never)
          : await (fn as (path: string) => Promise<unknown>)(url),
      status: 200,
      headers: new Headers(),
    }),
  }) as never;

describe('workspacePersistence: out-of-order PUT failure then older PUT success', () => {
  beforeEach(resetStores);
  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('restores seq 1 state and updates baseline when seq 2 fails before seq 1 succeeds', async () => {
    vi.spyOn(showToast, 'success').mockReturnValue('ok');
    vi.spyOn(showToast, 'error').mockReturnValue('err');
    const qc = new QueryClient();
    setActiveQueryClient(qc);
    const invSpy = vi.spyOn(qc, 'invalidateQueries');

    useUIStore.getState().setSelectedProject('p_ooo', {
      id: 'p_ooo',
      name: 'OutOfOrder',
      path: 'C:/ooo',
      linkMode: 'dedupe_only',
      seed: 42,
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 0,
    });
    useUIStore.getState().setStageStatus('matching', 'done');
    useUIStore.getState().setStageStatus('outputs', 'ready');

    let resolveLm1!: (v: unknown) => void;
    let rejectLm2!: (e: Error) => void;
    const pLm1 = persistLinkModeChange(
      mockReqClient(() => new Promise((r) => { resolveLm1 = r; })),
      'link_only',
      qc,
    );
    const pLm2 = persistLinkModeChange(
      mockReqClient(() => new Promise((_, r) => { rejectLm2 = r; })),
      'link_and_dedupe',
      qc,
    );

    rejectLm2(new Error('fail-seq2'));
    await pLm2;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('dedupe_only');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(invSpy).not.toHaveBeenCalled();

    resolveLm1({});
    await pLm1;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('stale');
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.predict.all });

    await persistLinkModeChange(
      mockReqClient(async () => {
        throw new Error('fail-seq3');
      }),
      'link_and_dedupe',
      qc,
    );
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');

    invSpy.mockClear();
    useUIStore.getState().setStageStatus('matching', 'done');
    let resolveSd1!: (v: unknown) => void;
    let rejectSd2!: (e: Error) => void;
    const pSd1 = persistSeedChange(
      mockReqClient(() => new Promise((r) => { resolveSd1 = r; })),
      777,
      qc,
    );
    const pSd2 = persistSeedChange(
      mockReqClient(() => new Promise((_, r) => { rejectSd2 = r; })),
      999,
      qc,
    );
    rejectSd2(new Error('fail-seed-seq2'));
    await pSd2;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(42);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');

    resolveSd1({});
    await pSd1;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(777);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });
  });
});

describe('workspacePersistence: cross-store project races (F-065, F-066, F-088)', () => {
  beforeEach(resetStores);
  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('drops absent ghost active jobs in hydrateJobs (F-065) and blocks A->B->A retry race (F-066)', async () => {
    const js = useJobStore.getState();
    js.handleJobEvent({ event_type: 'job.started', job_id: 'ghost_prev_proj', kind: 'profile', progress: 0.4 });
    expect(useJobStore.getState().activeJobIds).toContain('ghost_prev_proj');
    js.hydrateJobs([
      { id: 'cur_active', kind: 'normalize', status: 'running', progress: 0.2, created_at: '2026-11-01T00:00:00Z' },
    ]);
    expect(useJobStore.getState().activeJobIds).toEqual(['cur_active']);
    expect(useJobStore.getState().jobs['ghost_prev_proj']).toBeUndefined();

    useUIStore.getState().setSelectedProject('proj_a');
    useReviewStore.getState().setCandidatePairs([
      { uid_l: '1', uid_r: '2', src_l: 'src', src_r: 'src' },
      { uid_l: '3', uid_r: '4', src_l: 'src', src_r: 'src' },
    ]);
    useReviewStore.getState().recordDecision({ uid_l: '1', uid_r: '2', src_l: 'src', src_r: 'src' }, 'match');
    useReviewStore.getState().recordDecision({ uid_l: '3', uid_r: '4', src_l: 'src', src_r: 'src' }, 'match');
    useReviewStore.getState().markSubmissionFailed(generatePairKey('1', '2', 'src', 'src'), 'offline');
    useReviewStore.getState().markSubmissionFailed(generatePairKey('3', '4', 'src', 'src'), 'offline');
    let persistedCount = 0;
    let releaseFirst!: () => void;
    let markFirstStarted!: () => void;
    const firstStarted = new Promise<void>((r) => {
      markFirstStarted = r;
    });
    const persistFn = async () => {
      persistedCount += 1;
      if (persistedCount === 1) {
        markFirstStarted();
        await new Promise<void>((r) => {
          releaseFirst = r;
        });
      }
    };
    const retryPromise = useReviewStore.getState().retryFailedSubmissions(persistFn);
    await firstStarted;

    useUIStore.getState().setSelectedProject('proj_b');
    useUIStore.getState().setSelectedProject('proj_a');
    releaseFirst();
    await retryPromise;
    expect(persistedCount).toBe(1);

    useJobStore
      .getState()
      .handleJobEvent({ event_type: 'job.started', job_id: 'job_clear_wait', kind: 'profile', progress: 0.1 });
    const dummyClient = new ApiClient({ port: 8001, baseUrl: 'http://127.0.0.1:8001/api/v1', token: 't' });
    const clearWait = waitForJob(dummyClient, 'job_clear_wait', () => false, 60_000);
    useJobStore.getState().clearJobs();
    await expect(clearWait).resolves.toBeUndefined();
  });
});
