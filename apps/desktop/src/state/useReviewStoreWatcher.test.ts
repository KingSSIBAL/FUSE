// @vitest-environment node
import { describe, it, expect, vi, afterEach } from 'vitest';

const ENTRY_ACTIONS = [
  'setActiveProjectId',
  'setActiveRound',
  'startBridgeInspection',
  'setCandidatePairs',
  'resetReviewStore',
] as const;

describe('useReviewStore: project watcher bootstrap & guard', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.doUnmock('./useUIStore');
    vi.resetModules();
  });

  it('returns undefined from initActiveProjectWatcher when useUIStore.subscribe is unavailable', async () => {
    vi.resetModules();
    vi.doMock('./useUIStore', () => ({
      getProjectStateEpoch: () => 0,
      useUIStore: {},
    }));
    const { initActiveProjectWatcher } = await import('./useReviewStore');
    expect(initActiveProjectWatcher()).toBeUndefined();
  });

  it.each(ENTRY_ACTIONS)('lazily attaches project watcher from %s when microtask has not fired', async (action) => {
    vi.resetModules();
    const origQueueMicrotask = globalThis.queueMicrotask;
    vi.stubGlobal('queueMicrotask', (cb: VoidFunction) => {
      if (cb.toString().includes('ensureProjectWatcher')) return;
      origQueueMicrotask(cb);
    });
    vi.doMock('./useUIStore', async () => {
      const { create } = await import('zustand');
      const useUIStore = create<{ selectedProject: string | null; setSelectedProject: (p: string | null) => void }>(
        (set) => ({
          selectedProject: null,
          setSelectedProject: (selectedProject) => set({ selectedProject }),
        }),
      );
      return { getProjectStateEpoch: () => 0, useUIStore };
    });

    const { useUIStore } = await import('./useUIStore');
    const { useReviewStore } = await import('./useReviewStore');
    const state = useReviewStore.getState();
    if (action === 'setActiveProjectId') state.setActiveProjectId('p_init');
    if (action === 'setActiveRound') state.setActiveRound('r1', 'ls1', ['default:1:default:2']);
    if (action === 'startBridgeInspection') state.startBridgeInspection({ bridgeId: 'b1', pairs: [] });
    if (action === 'setCandidatePairs') state.setCandidatePairs([{ uid_l: '1', uid_r: '2' }]);
    if (action === 'resetReviewStore') state.resetReviewStore();

    useUIStore.getState().setSelectedProject(`proj_via_${action}`);
    expect(useReviewStore.getState().activeProjectId).toBe(`proj_via_${action}`);
  });
});
