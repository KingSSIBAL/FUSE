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
import { closeActiveWorkspace, isProjectScopedQueryKey } from './workspacePersistence';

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

function setupWorkspacePersistenceMutTest(): void {
  resetStores();
  vi.spyOn(showToast, 'success').mockReturnValue('ok');
  vi.spyOn(showToast, 'error').mockReturnValue('err');
  vi.spyOn(showToast, 'problem').mockReturnValue('err');
  vi.spyOn(showToast, 'info').mockReturnValue('info');
  useUIStore.getState().setSelectedProject('proj_mut', {
    id: 'proj_mut',
    name: 'Proj Mut',
    path: 'C:/proj_mut',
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
  useUIStore.getState().setStageStatus('review', 'done');
  useUIStore.getState().setStageStatus('outputs', 'done');
}

describe('workspacePersistence mutation-killing key & offline edge cases', () => {
  beforeEach(setupWorkspacePersistenceMutTest);

  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('covers all isProjectScopedQueryKey branches', () => {
    expect(isProjectScopedQueryKey([123])).toBe(false);
    expect(isProjectScopedQueryKey(['system', 'info'])).toBe(false);
    expect(isProjectScopedQueryKey(['system', '/api/v1/tables'])).toBe(false);
    expect(isProjectScopedQueryKey(['projects', 'list'])).toBe(false);
    expect(isProjectScopedQueryKey(['projects', 'config'])).toBe(true);
    expect(isProjectScopedQueryKey(['jobs', '1'])).toBe(true);
    expect(isProjectScopedQueryKey(['/api/v1/tables'])).toBe(true);
    expect(isProjectScopedQueryKey(['/api/v1/health'])).toBe(false);
    expect(isProjectScopedQueryKey(['custom', '/api/v1/tables'])).toBe(true);
    expect(isProjectScopedQueryKey(['custom', '/api/v1/health'])).toBe(false);
    expect(isProjectScopedQueryKey(['custom', 'not-api'])).toBe(false);
    expect(isProjectScopedQueryKey(['custom', 99])).toBe(false);
    expect(isProjectScopedQueryKey(['/api/v1/'])).toBe(true);
    expect(isProjectScopedQueryKey(['foo/api/v1/'])).toBe(false);
  });

  it('closeActiveWorkspace cancels only project-scoped queries and resets review store', async () => {
    const qc = new QueryClient();
    qc.setQueryData(['jobs'], 1);
    qc.setQueryData(['system'], 2);
    const jobsQuery = qc.getQueryCache().find({ queryKey: ['jobs'] });
    const sysQuery = qc.getQueryCache().find({ queryKey: ['system'] });
    const cancelSpy = vi.spyOn(qc, 'cancelQueries');
    const resetReviewSpy = vi.spyOn(useReviewStore.getState(), 'resetReviewStore');

    const ok = await closeActiveWorkspace(null, qc);
    expect(ok).toBe(true);
    expect(resetReviewSpy).toHaveBeenCalledTimes(1);
    const pred = cancelSpy.mock.calls[0]?.[0]?.predicate;
    expect(jobsQuery).toBeDefined();
    expect(sysQuery).toBeDefined();
    if (jobsQuery && sysQuery) {
      expect(pred?.(jobsQuery)).toBe(true);
      expect(pred?.(sysQuery)).toBe(false);
    }
    expect(qc.getQueryData(['jobs'])).toBeUndefined();
    expect(qc.getQueryData(['system'])).toBe(2);
  });

  it('handles offline (client === null) persistLinkModeChange and persistSeedChange and null projectMetadata', async () => {
    await persistLinkModeChange(null, 'link_only', null);
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');

    await persistSeedChange(null, 99, null);
    expect(useUIStore.getState().projectMetadata?.seed).toBe(99);

    useUIStore.setState({ projectMetadata: null });
    const failingClient = mockReqClient(() => Promise.reject(new Error('boom')));
    await persistLinkModeChange(failingClient, 'link_and_dedupe', null);
    expect(useUIStore.getState().projectMetadata).toBeNull();
    await persistSeedChange(failingClient, 77, null);
    expect(useUIStore.getState().projectMetadata).toBeNull();
  });
});

describe('workspacePersistence mutation-killing race & rollback cases', () => {
  beforeEach(setupWorkspacePersistenceMutTest);

  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('handles req1 succeeding while req2 in-flight then req2 failing (rolls back to req1 baseline and invalidates)', async () => {
    const qc = new QueryClient();
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    let res1!: (v: unknown) => void;
    let rej2!: (e: Error) => void;

    const p1 = persistLinkModeChange(mockReqClient(() => new Promise((r) => { res1 = r; })), 'link_only', qc);
    const p2 = persistLinkModeChange(mockReqClient(() => new Promise((_, j) => { rej2 = j; })), 'link_and_dedupe', qc);

    res1({ ok: true });
    await p1;
    expect(invSpy).not.toHaveBeenCalled();

    rej2(new Error('req2 failed'));
    await p2;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');
    expect(invSpy).toHaveBeenCalled();
  });

  it('handles out-of-order success: req2 resolves before req1 (req1 does not overwrite req2)', async () => {
    const qc = new QueryClient();
    let res1!: (v: unknown) => void;
    let res2!: (v: unknown) => void;

    const p1 = persistLinkModeChange(mockReqClient(() => new Promise((r) => { res1 = r; })), 'link_only', qc);
    const p2 = persistLinkModeChange(mockReqClient(() => new Promise((r) => { res2 = r; })), 'link_and_dedupe', qc);

    res2({ ok: true });
    await p2;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_and_dedupe');

    res1({ ok: true });
    await p1;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_and_dedupe');
  });

  it('ignores stale completion after workspace switch to same project id (epoch change) and clears baseline when inFlight returns to 0', async () => {
    const qc = new QueryClient();
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    let res1!: (v: unknown) => void;

    const p1 = persistLinkModeChange(mockReqClient(() => new Promise((r) => { res1 = r; })), 'link_only', qc);
    // Switch away then back to same project -> increments projectStateEpoch
    const meta = useUIStore.getState().projectMetadata!;
    useUIStore.getState().setSelectedProject(null);
    useUIStore.getState().setSelectedProject('proj_mut', {
      ...meta,
      linkMode: 'dedupe_only',
    });
    res1({ ok: true });
    await p1;
    expect(invSpy).not.toHaveBeenCalled();
  });

  it('clears baseline after success and failure so subsequent requests snapshot fresh metadata and restores outputs stage', async () => {
    const qc = new QueryClient();
    const okToast = vi.spyOn(showToast, 'success');

    // 1. Single failing request restores outputs stage status ('done') and clears baseline
    await persistLinkModeChange(mockReqClient(() => Promise.reject(new Error('err1'))), 'link_only', qc);
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('done');

    // External metadata update after failure -> next failing request must roll back to 'link_only', NOT old 'dedupe_only'
    useUIStore.getState().updateProjectMetadata({ linkMode: 'link_only' });
    await persistLinkModeChange(mockReqClient(() => Promise.reject(new Error('err2'))), 'link_and_dedupe', qc);
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');

    // 2. Single succeeding request clears baseline; external update then failing request rolls back to external value
    okToast.mockClear();
    await persistLinkModeChange(mockReqClient(() => Promise.resolve({ ok: true })), 'dedupe_only', qc);
    expect(okToast).toHaveBeenCalledTimes(1);
    useUIStore.getState().updateProjectMetadata({ linkMode: 'link_and_dedupe' });
    await persistLinkModeChange(mockReqClient(() => Promise.reject(new Error('err3'))), 'link_only', qc);
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_and_dedupe');
  });

  it('does not show success toast when superseded req1 succeeds after req2 fails, nor invalidate when req1 resolves after req2 succeeded', async () => {
    const qc = new QueryClient();
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const okToast = vi.spyOn(showToast, 'success');

    // Case A: req2 fails first, then req1 succeeds -> seq !== slot.seq so NO success toast
    let res1!: (v: unknown) => void;
    let rej2!: (e: Error) => void;
    const p1 = persistLinkModeChange(mockReqClient(() => new Promise((r) => { res1 = r; })), 'link_only', qc);
    const p2 = persistLinkModeChange(mockReqClient(() => new Promise((_, j) => { rej2 = j; })), 'link_and_dedupe', qc);
    rej2(new Error('fail2'));
    await p2;
    okToast.mockClear();
    res1({ ok: true });
    await p1;
    expect(okToast).not.toHaveBeenCalled();

    // Case B: req2 succeeds first, then req1 succeeds -> seq < appliedSeq so NO extra invalidation or toast
    let resA!: (v: unknown) => void;
    let resB!: (v: unknown) => void;
    const pA = persistLinkModeChange(mockReqClient(() => new Promise((r) => { resA = r; })), 'dedupe_only', qc);
    const pB = persistLinkModeChange(mockReqClient(() => new Promise((r) => { resB = r; })), 'link_and_dedupe', qc);
    resB({ ok: true });
    await pB;
    invSpy.mockClear();
    okToast.mockClear();
    resA({ ok: true });
    await pA;
    expect(invSpy).not.toHaveBeenCalled();
    expect(okToast).not.toHaveBeenCalled();
  });
});

describe('workspacePersistence mutation-killing offline & workspace identity guards', () => {
  beforeEach(setupWorkspacePersistenceMutTest);

  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('advances seq and clears activeSeqs on offline update while online request is in flight', async () => {
    const qc = new QueryClient();
    const okToast = vi.spyOn(showToast, 'success');
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    let res1!: (v: unknown) => void;

    const p1 = persistLinkModeChange(mockReqClient(() => new Promise((r) => { res1 = r; })), 'link_only', qc);
    await persistLinkModeChange(null, 'link_and_dedupe', qc);
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_and_dedupe');

    res1({ ok: true });
    await p1;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_and_dedupe');
    expect(okToast).not.toHaveBeenCalled();
    expect(invSpy).not.toHaveBeenCalled();

    await persistLinkModeChange(mockReqClient(() => Promise.resolve({ ok: true })), 'dedupe_only', qc);
    useUIStore.getState().updateProjectMetadata({ linkMode: 'link_only' });
    await persistLinkModeChange(mockReqClient(() => Promise.reject(new Error('err'))), 'link_and_dedupe', qc);
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');
  });

  it('guards isSameWorkspace on selectedProject & slot.projectId and resets slot when projectId changes at same epoch', async () => {
    const qc = new QueryClient();
    const okToast = vi.spyOn(showToast, 'success');
    const problemToast = vi.spyOn(showToast, 'problem');
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const baseMeta = useUIStore.getState().projectMetadata!;

    let res1!: (v: unknown) => void;
    const p1 = persistLinkModeChange(mockReqClient(() => new Promise((r) => { res1 = r; })), 'link_only', qc);
    useUIStore.setState({ selectedProject: 'other_direct' });
    res1({ ok: true });
    await p1;
    expect(okToast).not.toHaveBeenCalled();
    expect(invSpy).not.toHaveBeenCalled();

    useUIStore.setState({ selectedProject: 'proj_mut', projectMetadata: baseMeta });
    let res2!: (v: unknown) => void;
    const p2 = persistLinkModeChange(mockReqClient(() => new Promise((r) => { res2 = r; })), 'link_only', qc);
    useUIStore.setState({ selectedProject: 'proj_b', projectMetadata: { ...baseMeta, id: 'proj_b' } });
    await persistLinkModeChange(mockReqClient(() => Promise.resolve({ ok: true })), 'link_and_dedupe', qc);
    okToast.mockClear();
    invSpy.mockClear();
    useUIStore.setState({ selectedProject: 'proj_mut', projectMetadata: baseMeta });
    res2({ ok: true });
    await p2;
    expect(okToast).not.toHaveBeenCalled();
    expect(invSpy).not.toHaveBeenCalled();

    useUIStore.setState({ selectedProject: 'proj_c', projectMetadata: { ...baseMeta, id: 'proj_c', linkMode: 'link_only' } });
    problemToast.mockClear();
    await persistLinkModeChange(mockReqClient(() => Promise.reject(new Error('fail-c'))), 'link_and_dedupe', qc);
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');
    expect(problemToast).toHaveBeenCalledTimes(1);
  });
});

describe('workspacePersistence mutation-killing ordering, baseline & null-meta guards', () => {
  beforeEach(setupWorkspacePersistenceMutTest);

  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('guards appliedSeq downgrade, intermediate optimistic metadata, and non-stale single success', async () => {
    const qc = new QueryClient();
    let res1!: (v: unknown) => void;
    let res2!: (v: unknown) => void;
    const p1 = persistSeedChange(mockReqClient(() => new Promise((r) => { res1 = r; })), 101, qc);
    const p2 = persistSeedChange(mockReqClient(() => new Promise((r) => { res2 = r; })), 202, qc);
    res1({ ok: true });
    await p1;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(202);
    res2({ ok: true });
    await p2;

    let resA!: (v: unknown) => void;
    let resB!: (v: unknown) => void;
    let rejC!: (e: Error) => void;
    const pA = persistSeedChange(mockReqClient(() => new Promise((r) => { resA = r; })), 111, qc);
    const pB = persistSeedChange(mockReqClient(() => new Promise((r) => { resB = r; })), 222, qc);
    const pC = persistSeedChange(mockReqClient(() => new Promise((_, j) => { rejC = j; })), 333, qc);
    resB({ ok: true });
    await pB;
    resA({ ok: true });
    await pA;
    rejC(new Error('fail-c'));
    await pC;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(222);

    let resSingle!: (v: unknown) => void;
    const pSingle = persistSeedChange(mockReqClient(() => new Promise((r) => { resSingle = r; })), 444, qc);
    useUIStore.getState().setStageStatus('matching', 'done');
    resSingle({ ok: true });
    await pSingle;
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
  });

  it('keeps baseline while older request in flight and skips metadata rollback when hasValue is false', async () => {
    const qc = new QueryClient();
    let rej1!: (e: Error) => void;
    let rej2!: (e: Error) => void;
    const p1 = persistSeedChange(mockReqClient(() => new Promise((_, j) => { rej1 = j; })), 101, qc);
    const p2 = persistSeedChange(mockReqClient(() => new Promise((_, j) => { rej2 = j; })), 202, qc);
    rej2(new Error('fail-2'));
    await p2;

    useUIStore.getState().updateProjectMetadata({ seed: 555 });
    useUIStore.getState().setStageStatus('matching', 'stale');
    rej1(new Error('fail-1'));
    await p1;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(42);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');

    useUIStore.setState({ projectMetadata: null });
    const updateSpy = vi.spyOn(useUIStore.getState(), 'updateProjectMetadata');
    await persistLinkModeChange(mockReqClient(() => Promise.reject(new Error('fail-null'))), 'link_only', qc);
    expect(updateSpy).toHaveBeenCalledTimes(1);
  });
});
