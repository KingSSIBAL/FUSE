// @vitest-environment node
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { QueryClient } from '@tanstack/react-query';
import { queryKeys } from '@/api/queryKeys';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from './useJobProgressStore';
import { useJobStore } from './useJobStore';
import { useReviewStore } from './useReviewStore';
import {
  useUIStore,
  clampSeed,
  closeActiveWorkspace,
  invalidateMatchingCaches,
  persistLinkModeChange,
  persistSeedChange,
  setActiveQueryClient,
} from './useUIStore';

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

describe('workspacePersistence: persistLinkModeChange, persistSeedChange & guidance', () => {
  beforeEach(resetStores);

  it('skips persistLinkModeChange rollback on superseded sequence and walks getNextStepGuidance', async () => {
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('ok');
    const errSpy = vi.spyOn(showToast, 'error').mockReturnValue('err');
    const meta = {
      id: 'p_a',
      name: 'A',
      path: 'C:/a',
      linkMode: 'dedupe_only' as const,
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: false,
      isProfiled: false,
      isNormalized: false,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    };
    const ui = useUIStore.getState();
    ui.setSelectedProject('p_a', meta);
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Import Source');
    ui.updateProjectMetadata({ hasSources: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Profile Columns');
    ui.updateProjectMetadata({ isProfiled: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Configure Normalization');
    ui.updateProjectMetadata({ isNormalized: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Train Model');
    ui.updateProjectMetadata({ hasModel: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Predict & Cluster');
    ui.updateProjectMetadata({ hasPredictions: true, hasClusters: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Start Review Round');
    useUIStore.getState().setStageStatus('outputs', 'ready');
    ui.updateProjectMetadata({ labelCount: 3, isModelApplied: false });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Apply Model');
    ui.updateProjectMetadata({ isModelApplied: true });
    expect(ui.getNextStepGuidance()?.actionLabel).toBe('Export Results');

    let rej1!: (e: Error) => void;
    let rej3!: (e: Error) => void;
    const p1 = persistLinkModeChange(
      mockReqClient(() => new Promise((_, r) => { rej1 = r; })),
      'link_only',
    );
    await persistLinkModeChange(mockReqClient(async () => ({})), 'link_and_dedupe');
    rej1(new Error('superseded'));
    await p1;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_and_dedupe');
    expect(errSpy).not.toHaveBeenCalled();
    expect(okSpy).toHaveBeenCalledTimes(1);

    const p3 = persistLinkModeChange(
      mockReqClient(() => new Promise((_, r) => { rej3 = r; })),
      'dedupe_only',
    );
    ui.setSelectedProject('p_b', {
      ...meta,
      id: 'p_b',
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      linkMode: 'link_only',
    });
    rej3(new Error('switched'));
    await p3;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');

    await persistLinkModeChange(
      mockReqClient(async () => {
        throw new Error('boom');
      }),
      'dedupe_only',
    );
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');
    expect(errSpy).toHaveBeenCalledWith('Failed to update link mode: boom');
    okSpy.mockRestore();
    errSpy.mockRestore();
  });
});

describe('workspacePersistence: clampSeed & persistSeedChange invalidation', () => {
  beforeEach(resetStores);

  it('clamps seeds, marks unlocked downstream stages stale, invalidates config query, and rolls back', async () => {
    expect(clampSeed(42.9)).toBe(42);
    expect(clampSeed(-15)).toBe(0);
    expect(clampSeed(3_000_000_000)).toBe(2147483647);
    expect(clampSeed(Number.NaN)).toBe(42);
    expect(clampSeed(Number.POSITIVE_INFINITY)).toBe(42);

    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('ok');
    const errSpy = vi.spyOn(showToast, 'error').mockReturnValue('err');
    const ui = useUIStore.getState();
    ui.setSelectedProject('p_default_meta');
    expect(useUIStore.getState().projectMetadata?.seed).toBe(42);

    const noopPut = vi.fn(async () => ({}));
    await persistSeedChange(mockReqClient(noopPut), 42.7);
    expect(noopPut).not.toHaveBeenCalled();

    ui.setSelectedProject('p_seed', {
      id: 'p_seed',
      name: 'Seed Workspace',
      path: 'C:/seed',
      linkMode: 'dedupe_only',
      seed: 42,
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: false,
      labelCount: 0,
    });

    const qc = new QueryClient();
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    const putPayloads: Array<Record<string, unknown>> = [];
    await persistSeedChange(
      mockReqClient(async (_url: string, body: Record<string, unknown>) => {
        putPayloads.push(body);
        return {};
      }),
      99.8,
      qc,
    );
    expect(putPayloads).toEqual([{ seed: 99 }]);
    expect(useUIStore.getState().projectMetadata?.seed).toBe(99);
    expect(useUIStore.getState().stageStatuses.matching).toEqual({
      status: 'stale',
      reason: 'Random seed changed to 99',
    });
    expect(useUIStore.getState().stageStatuses.review).toEqual({
      status: 'stale',
      reason: 'Random seed changed to 99',
    });
    expect(useUIStore.getState().stageStatuses.outputs.status).toBe('locked');
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.config() });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.charts.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.profile.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.dashboard.all });
    expect(okSpy).toHaveBeenCalledWith('Random seed updated to 99.');

    let rejStale!: (e: Error) => void;
    const pStale = persistSeedChange(
      mockReqClient(() => new Promise((_, r) => { rejStale = r; })),
      101,
    );
    await persistSeedChange(mockReqClient(async () => ({})), 202);
    rejStale(new Error('superseded'));
    await pStale;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(202);
    expect(errSpy).not.toHaveBeenCalled();

    ui.setStageStatus('matching', 'done');
    ui.setStageStatus('review', 'ready');
    await persistSeedChange(
      mockReqClient(async () => {
        throw new Error('disk locked');
      }),
      303,
    );
    expect(useUIStore.getState().projectMetadata?.seed).toBe(202);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('ready');
    expect(errSpy).toHaveBeenCalledWith('Failed to update random seed: disk locked');

    okSpy.mockRestore();
    errSpy.mockRestore();
  });
});

describe('workspacePersistence: caches, closeActiveWorkspace & settings race guards', () => {
  beforeEach(resetStores);
  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('exercises invalidateMatchingCaches, closeActiveWorkspace, and settings race guards', async () => {
    const infoSpy = vi.spyOn(showToast, 'info').mockReturnValue('info');
    const errSpy = vi.spyOn(showToast, 'error').mockReturnValue('err');

    invalidateMatchingCaches(null);
    const qc = new QueryClient();
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    invalidateMatchingCaches(qc);
    for (const key of [
      queryKeys.training.all,
      queryKeys.charts.all,
      queryKeys.dashboard.all,
      queryKeys.outputs.all,
      queryKeys.predict.all,
    ]) {
      expect(invSpy).toHaveBeenCalledWith({ queryKey: key });
    }

    useUIStore.getState().setSelectedProject('p_close', {
      id: 'p_close',
      name: 'Hospital',
      path: 'C:/h',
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
      labelCount: 2,
    });
    useUIStore.getState().openModal('about');
    useReviewStore.getState().setActiveRound('r1', 'ls1', ['default:1:default:2']);
    useJobStore.getState().handleJobEvent({ event_type: 'job.started', job_id: 'j_c', kind: 'profile', progress: 0.5 });
    useJobProgressStore.getState().updateProgress({ jobId: 'j_c', progress: 0.5, status: 'running' });

    const postSpy = vi.fn(async () => ({}));
    invSpy.mockClear();
    expect(await closeActiveWorkspace(mockReqClient(postSpy), qc)).toBe(true);
    expect(postSpy).toHaveBeenCalledWith('/api/v1/projects/close');
    expect(useUIStore.getState().selectedProject).toBeNull();
    expect(useUIStore.getState().activeModal).toBeNull();
    expect(useReviewStore.getState().activeRoundId).toBeNull();
    expect(useJobStore.getState().jobs).toEqual({});
    expect(useJobProgressStore.getState().activeJobId).toBeNull();
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.list() });
    expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.projects.status() });
    expect(infoSpy).toHaveBeenCalledWith('Closed workspace "Hospital".');

    expect(await closeActiveWorkspace(null, null)).toBe(true);
    expect(infoSpy).toHaveBeenCalledWith('Closed active workspace.');

    expect(
      await closeActiveWorkspace(
        mockReqClient(async () => {
          throw new Error('busy');
        }),
        qc,
      ),
    ).toBe(false);
    expect(errSpy).toHaveBeenCalledWith('Failed to close workspace: busy');
  });
});

describe('workspacePersistence: linkMode & seed superseding race guards', () => {
  beforeEach(resetStores);
  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('skips toast & invalidation on project switch during in-flight linkMode and seed PUTs', async () => {
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('ok');
    vi.spyOn(showToast, 'error').mockReturnValue('err');
    const qc = new QueryClient();
    const invSpy = vi.spyOn(qc, 'invalidateQueries');

    useUIStore.getState().setSelectedProject('p_lm', {
      id: 'p_lm',
      name: 'LM',
      path: 'C:/lm',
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
    useUIStore.getState().setStageStatus('review', 'ready');
    useUIStore.getState().setStageStatus('outputs', 'ready');

    let resolveSuperseded!: () => void;
    const putCalls: unknown[] = [];
    const pSup = persistLinkModeChange(
      mockReqClient((_u: string, b: unknown) => {
        putCalls.push(b);
        return new Promise<void>((r) => {
          resolveSuperseded = r;
        });
      }),
      'link_only',
    );
    expect(putCalls).toEqual([{ link_mode: 'link_only' }]);
    useUIStore.getState().setSelectedProject(null);
    resolveSuperseded();
    await pSup;
    expect(okSpy).not.toHaveBeenCalled();

    useUIStore.getState().setSelectedProject('p_lm2', {
      id: 'p_lm2',
      name: 'LM2',
      path: 'C:/lm2',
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
    await persistLinkModeChange(
      mockReqClient(async () => {
        throw new Error('fail-lm');
      }),
      'link_only',
    );
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');

    let resolveSeed!: () => void;
    invSpy.mockClear();
    okSpy.mockClear();
    const pSeedSwitched = persistSeedChange(
      mockReqClient(() => new Promise<void>((r) => { resolveSeed = r; })),
      777,
      qc,
    );
    useUIStore.getState().setSelectedProject('p_other');
    resolveSeed();
    await pSeedSwitched;
    expect(okSpy).not.toHaveBeenCalled();
    expect(invSpy).not.toHaveBeenCalled();
  });
});

describe('workspacePersistence: cache eviction & rapid rollback baselines', () => {
  beforeEach(resetStores);
  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('cancels and removes project-scoped caches in closeActiveWorkspace while keeping shell caches', async () => {
    const qc = new QueryClient();
    qc.setQueryData(queryKeys.projects.config(), { name: 'OldProj' });
    qc.setQueryData(queryKeys.tables.all, [{ name: 'raw_a' }]);
    qc.setQueryData(queryKeys.outputs.all, [{ cluster_id: 'c1' }]);
    qc.setQueryData(['get', '/api/v1/comparisons', undefined], [{ column: 'first_name' }]);
    qc.setQueryData(queryKeys.system.info(), { version: '0.5.0' });
    qc.setQueryData(queryKeys.projects.list(), []);
    qc.setQueryData(['get', '/api/v1/projects/datasets', undefined], [{ id: 'fake_1000' }]);

    const cancelSpy = vi.spyOn(qc, 'cancelQueries');
    const removeSpy = vi.spyOn(qc, 'removeQueries');
    vi.spyOn(showToast, 'info').mockReturnValue('i');
    vi.spyOn(showToast, 'error').mockReturnValue('e');

    useUIStore.getState().setSelectedProject('p_mem', {
      id: 'p_mem',
      name: 'MemProj',
      path: 'C:/mem',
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
    });

    expect(
      await closeActiveWorkspace(
        mockReqClient(async () => {
          throw new Error('locked');
        }),
        qc,
      ),
    ).toBe(false);
    expect(qc.getQueryData(queryKeys.tables.all)).toEqual([{ name: 'raw_a' }]);

    expect(await closeActiveWorkspace(mockReqClient(async () => ({})), qc)).toBe(true);
    expect(cancelSpy).toHaveBeenCalled();
    expect(removeSpy).toHaveBeenCalled();
    expect(qc.getQueryData(queryKeys.projects.config())).toBeUndefined();
    expect(qc.getQueryData(queryKeys.tables.all)).toBeUndefined();
    expect(qc.getQueryData(queryKeys.outputs.all)).toBeUndefined();
    expect(qc.getQueryData(['get', '/api/v1/comparisons', undefined])).toBeUndefined();
    expect(qc.getQueryData(queryKeys.system.info())).toEqual({ version: '0.5.0' });
    expect(qc.getQueryData(['get', '/api/v1/projects/datasets', undefined])).toEqual([{ id: 'fake_1000' }]);
  });
});

describe('workspacePersistence: confirmed rollback baseline across rapid toggles', () => {
  beforeEach(resetStores);
  afterEach(() => {
    setActiveQueryClient(null);
    vi.restoreAllMocks();
  });

  it('invalidates config & matching caches in persistLinkModeChange and preserves confirmed rollback baseline', async () => {
    vi.spyOn(showToast, 'success').mockReturnValue('ok');
    vi.spyOn(showToast, 'error').mockReturnValue('err');
    const qc = new QueryClient();
    setActiveQueryClient(qc);
    const invSpy = vi.spyOn(qc, 'invalidateQueries');

    useUIStore.getState().setSelectedProject('p_rapid', {
      id: 'p_rapid',
      name: 'Rapid',
      path: 'C:/r',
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

    await persistLinkModeChange(mockReqClient(async () => ({})), 'link_only');
    for (const key of [
      queryKeys.projects.config(),
      queryKeys.training.all,
      queryKeys.charts.all,
      queryKeys.dashboard.all,
      queryKeys.outputs.all,
      queryKeys.predict.all,
    ]) {
      expect(invSpy).toHaveBeenCalledWith({ queryKey: key });
    }

    useUIStore.getState().setStageStatus('matching', 'done');
    let rejectFirstLm!: (e: Error) => void;
    const pLm1 = persistLinkModeChange(
      mockReqClient(() => new Promise((_, r) => { rejectFirstLm = r; })),
      'link_and_dedupe',
    );
    const pLm2 = persistLinkModeChange(
      mockReqClient(async () => {
        throw new Error('fail-c');
      }),
      'dedupe_only',
    );
    await pLm2;
    rejectFirstLm(new Error('late-b'));
    await pLm1;
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_only');
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');

    let rejectFirstSeed!: (e: Error) => void;
    const pSd1 = persistSeedChange(
      mockReqClient(() => new Promise((_, r) => { rejectFirstSeed = r; })),
      100,
      qc,
    );
    const pSd2 = persistSeedChange(
      mockReqClient(async () => {
        throw new Error('fail-seed-c');
      }),
      200,
      qc,
    );
    await pSd2;
    rejectFirstSeed(new Error('late-seed-b'));
    await pSd1;
    expect(useUIStore.getState().projectMetadata?.seed).toBe(42);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
  });
});

