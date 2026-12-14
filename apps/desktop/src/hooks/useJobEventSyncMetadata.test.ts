// @vitest-environment node
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import { syncActiveModelMetadata } from './useJobEventSync';

function resetAll(): void {
  useUIStore.getState().resetUIStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
}

describe('syncActiveModelMetadata array/rows parsing & cancellation', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('covers syncActiveModelMetadata array/rows parsing, ^v version fallback, cancellation, and switch guard', async () => {
    useUIStore.getState().setSelectedProject('p_sync', {
      id: 'p_sync',
      name: 'Sync',
      path: 'C:/s',
      linkMode: 'dedupe_only',
      activeModelVersion: null,
      isModelApplied: false,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: false,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
      decisionThreshold: 1.5,
    });

    await syncActiveModelMetadata({
      requestRaw: async () => ({
        data: [
          { version: 1, applied: false, threshold_weight: 0.5 },
          { version: 'v7', applied: true, threshold_weight: 3.25 },
        ],
        status: 200,
        headers: new Headers(),
      }),
    } as never);
    expect(useUIStore.getState().projectMetadata).toMatchObject({
      activeModelVersion: 7,
      hasModel: true,
      isModelApplied: true,
      decisionThreshold: 3.25,
    });

    await syncActiveModelMetadata({
      requestRaw: async () => ({
        data: { rows: [{ version: '1v2', threshold_weight: Number.NaN }] },
        status: 200,
        headers: new Headers(),
      }),
    } as never);
    expect(useUIStore.getState().projectMetadata).toMatchObject({
      activeModelVersion: 1,
      isModelApplied: true,
      decisionThreshold: 3.25,
    });

    await syncActiveModelMetadata({
      requestRaw: async () => ({
        data: { rows: [{ version: 1, applied: false }, { applied: true }] },
        status: 200,
        headers: new Headers(),
      }),
    } as never);
    expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(2);
    await syncActiveModelMetadata({
      requestRaw: async () => ({
        data: { rows: [{ version: 1, applied: false }, { version: 'abc', applied: true }] },
        status: 200,
        headers: new Headers(),
      }),
    } as never);
    expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(2);

    await syncActiveModelMetadata(
      {
        requestRaw: async () => ({
          data: [{ version: 99, applied: true, threshold_weight: 9.9 }],
          status: 200,
          headers: new Headers(),
        }),
      } as never,
      () => true,
    );
    expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBe(2);

    let resolveFetch!: (v: unknown) => void;
    const inflight = syncActiveModelMetadata({
      requestRaw: async () => ({
        data: await new Promise((r) => {
          resolveFetch = r;
        }),
        status: 200,
        headers: new Headers(),
      }),
    } as never);
    useUIStore.getState().setSelectedProject('p_other');
    resolveFetch([{ version: 88, applied: true }]);
    await inflight;
    expect(useUIStore.getState().projectMetadata?.activeModelVersion).toBeNull();
  });
});

describe('syncActiveModelMetadata rollback vs review-retrain applied status', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('keeps rolled-back v1 marked applied across reopen while flagging fresh review retrains', async () => {
    useUIStore.getState().setSelectedProject('proj_rb_sync', {
      id: 'proj_rb_sync',
      name: 'Rollback Sync',
      path: 'C:/rb',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 6,
    });
    useUIStore.getState().setStageStatus('outputs', 'ready');

    await syncActiveModelMetadata({
      requestRaw: async () => ({
        data: {
          rows: [
            { version: 'v2', kind: 'em', parent_version: 'v1', applied: false, threshold_weight: 4.1 },
            { version: 'v1', kind: 'em', parent_version: null, applied: true, threshold_weight: 2.5 },
          ],
        },
        status: 200,
        headers: new Headers(),
      }),
    } as never);
    expect(useUIStore.getState().projectMetadata).toMatchObject({
      activeModelVersion: 1,
      isModelApplied: true,
      decisionThreshold: 2.5,
    });

    const labelsRows = {
      rows: [
        { version: 'v2', kind: 'labels', parent_version: 'v1', applied: false, threshold_weight: 3.3 },
        { version: 'v1', kind: 'em', parent_version: null, applied: true, threshold_weight: 2.5 },
      ],
    };
    await syncActiveModelMetadata({
      requestRaw: async () => ({ data: labelsRows, status: 200, headers: new Headers() }),
    } as never);
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(false);

    useUIStore.getState().setStageStatus('outputs', 'stale', 'Model rolled back to version v1', 'train');
    await syncActiveModelMetadata({
      requestRaw: async () => ({ data: labelsRows, status: 200, headers: new Headers() }),
    } as never);
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);

    useUIStore.getState().setStageStatus('outputs', 'stale', 'Model version rolled back to v1');
    await syncActiveModelMetadata({
      requestRaw: async () => ({ data: labelsRows, status: 200, headers: new Headers() }),
    } as never);
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);
  });
});

describe('syncActiveModelMetadata version & kind boundary checks', () => {
  beforeEach(resetAll);
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetAll();
  });

  it('trims kind, compares versions strictly (>), requires applied===false, and uses i+1 fallback', async () => {
    useUIStore.getState().setSelectedProject('proj_bounds', {
      id: 'proj_bounds',
      name: 'Bounds',
      path: 'C:/b',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: false,
      hasClusters: false,
      labelCount: 0,
    });
    const makeClient = (rows: unknown[]) =>
      ({
        requestRaw: async () => ({ data: { rows }, status: 200, headers: new Headers() }),
      }) as never;

    // Trimmed & uppercased kind matches review retrain
    await syncActiveModelMetadata(
      makeClient([
        { version: 'v2', kind: ' LABELS ', applied: false },
        { version: 'v1', kind: 'em', applied: true },
      ]),
    );
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(false);

    // Same version unapplied retrain is NOT newer (> ver, not >=)
    await syncActiveModelMetadata(
      makeClient([
        { version: 'v2', kind: 'em', applied: true },
        { version: 'v2', kind: 'labels', applied: false },
      ]),
    );
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);

    // Older unapplied retrain is NOT newer (> ver, not true)
    await syncActiveModelMetadata(
      makeClient([
        { version: 'v2', kind: 'em', applied: true },
        { version: 'v1', kind: 'labels', applied: false },
      ]),
    );
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);

    // Newer APPLIED retrain does NOT mark model unapplied (applied === false)
    await syncActiveModelMetadata(
      makeClient([
        { version: 'v2', kind: 'em', applied: true },
        { version: 'v3', kind: 'labels', applied: true },
      ]),
    );
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(true);

    // Fallback version uses i + 1 (not i - 1): index 1 -> 2 > 1
    await syncActiveModelMetadata(
      makeClient([
        { version: 'v1', kind: 'em', applied: true },
        { kind: 'labels', applied: false },
      ]),
    );
    expect(useUIStore.getState().projectMetadata?.isModelApplied).toBe(false);
  });
});
