import React, { StrictMode, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, cleanup, fireEvent, render, renderHook, screen } from '@testing-library/react';
import { useUIStore } from '@/state/useUIStore';
import { useProjectGuard } from './useProjectGuard';

function switchProject(id: string): void {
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
  });
}

function GuardedButtonHarness({
  onChangeSpy,
}: {
  onChangeSpy: () => void;
}): React.JSX.Element {
  const [locked, setLocked] = useState(false);
  const busyRef = useRef(false);
  const pendingRef = useRef<(() => void) | null>(null);
  const { captureGuard } = useProjectGuard(() => {
    busyRef.current = false;
    setLocked(false);
    onChangeSpy();
  });

  const startAction = (): void => {
    if (busyRef.current) return;
    busyRef.current = true;
    setLocked(true);
    const isStale = captureGuard();
    pendingRef.current = () => {
      if (!isStale()) {
        busyRef.current = false;
        setLocked(false);
      }
    };
  };

  return (
    <div>
      <button type="button" disabled={locked} onClick={startAction}>
        {locked ? 'Running' : 'Run Action'}
      </button>
      <button type="button" onClick={() => pendingRef.current?.()}>
        Settle InFlight
      </button>
    </div>
  );
}

function setupProjectGuardTest(): void {
  useUIStore.getState().resetUIStore();
  switchProject('proj_a');
}

function teardownProjectGuardTest(): void {
  cleanup();
  useUIStore.getState().resetUIStore();
}

describe('useProjectGuard synchronous A -> B -> A batch handling', () => {
  beforeEach(setupProjectGuardTest);
  afterEach(teardownProjectGuardTest);

  it('invokes onProjectChange and unlocks action buttons when switching A -> B -> A in one synchronous batch', () => {
    const onChangeSpy = vi.fn();
    const { unmount } = render(<GuardedButtonHarness onChangeSpy={onChangeSpy} />);
    expect(onChangeSpy).not.toHaveBeenCalled();

    const actionBtn = screen.getByRole('button', { name: 'Run Action' }) as HTMLButtonElement;
    fireEvent.click(actionBtn);
    expect(actionBtn.disabled).toBe(true);
    expect(actionBtn.textContent).toBe('Running');

    act(() => {
      switchProject('proj_b');
      switchProject('proj_a');
    });

    expect(onChangeSpy).toHaveBeenCalledTimes(1);
    expect(actionBtn.disabled).toBe(false);
    expect(actionBtn.textContent).toBe('Run Action');

    fireEvent.click(screen.getByRole('button', { name: 'Settle InFlight' }));
    expect(actionBtn.disabled).toBe(false);

    fireEvent.click(actionBtn);
    expect(actionBtn.disabled).toBe(true);
    unmount();
  });
});

describe('useProjectGuard field tracking, unmount cleanup & pre-mount switches', () => {
  beforeEach(setupProjectGuardTest);
  afterEach(teardownProjectGuardTest);

  it('tracks single-field changes, unrelated updates, monotonic seqRef, and unmount cleanup', () => {
    const onChangeSpy = vi.fn();
    const mountedSnapshots: boolean[] = [];
    const { result, rerender, unmount } = renderHook(() => {
      const guard = useProjectGuard(onChangeSpy);
      mountedSnapshots.push(guard.mountedRef.current);
      return guard;
    });

    expect(mountedSnapshots[0]).toBe(true);
    expect(result.current.seqRef.current).toBe(0);
    expect(result.current.selectedProject).toBe('proj_a');
    expect(result.current.currentProjectId).toBe('proj_a');
    expect(result.current.projectRef.current).toBe('proj_a');
    const guardAtA = result.current.captureGuard();
    expect(guardAtA()).toBe(false);

    act(() => {
      useUIStore.getState().setFocusMode(true);
    });
    rerender();
    expect(onChangeSpy).toHaveBeenCalledTimes(0);
    expect(result.current.seqRef.current).toBe(0);
    expect(guardAtA()).toBe(false);

    act(() => {
      useUIStore.setState({ selectedProject: 'proj_b' });
    });
    expect(onChangeSpy).toHaveBeenCalledTimes(1);
    expect(result.current.seqRef.current).toBe(1);
    expect(result.current.selectedProject).toBe('proj_b');
    expect(result.current.projectRef.current).toBe('proj_b');
    expect(guardAtA()).toBe(true);

    act(() => {
      useUIStore.getState().setFocusMode(false);
    });
    rerender();
    expect(onChangeSpy).toHaveBeenCalledTimes(1);
    expect(result.current.seqRef.current).toBe(1);

    const guardAtB = result.current.captureGuard();
    expect(guardAtB()).toBe(false);
    act(() => {
      useUIStore.setState({ currentProjectId: 'proj_b' });
    });
    expect(onChangeSpy).toHaveBeenCalledTimes(2);
    expect(result.current.seqRef.current).toBe(2);
    expect(result.current.currentProjectId).toBe('proj_b');
    expect(guardAtB()).toBe(true);

    const guardBeforeUnmount = result.current.captureGuard();
    unmount();
    expect(result.current.mountedRef.current).toBe(false);
    expect(result.current.seqRef.current).toBe(3);
    expect(guardBeforeUnmount()).toBe(true);
    expect(result.current.captureGuard()()).toBe(true);

    act(() => {
      switchProject('proj_c');
    });
    expect(result.current.seqRef.current).toBe(3);
    expect(onChangeSpy).toHaveBeenCalledTimes(2);
  });

  it('syncs pre-mount sibling switches for both selectedProject-only and currentProjectId-only updates', () => {
    const runSiblingCase = (mutate: () => void): void => {
      const spy = vi.fn();
      let consumerSeq = -1;
      function SiblingMutator(): null {
        useEffect(() => {
          mutate();
        }, []);
        return null;
      }
      function GuardConsumer(): null {
        const guard = useProjectGuard(spy);
        consumerSeq = guard.seqRef.current;
        return null;
      }
      const tree = render(
        <>
          <SiblingMutator />
          <GuardConsumer />
        </>,
      );
      expect(consumerSeq).toBe(1);
      expect(spy).toHaveBeenCalledTimes(2);
      tree.unmount();
    };

    runSiblingCase(() => switchProject('proj_d'));
    runSiblingCase(() => useUIStore.setState({ selectedProject: 'proj_e_sel' }));
    runSiblingCase(() => useUIStore.setState({ currentProjectId: 'proj_f_id' }));
  });
});

describe('useProjectGuard reqProj/reqId captureGuard & StrictMode stability', () => {
  beforeEach(setupProjectGuardTest);
  afterEach(teardownProjectGuardTest);

  it('stays mounted and avoids spurious callback invocations under StrictMode', () => {
    const strictSpy = vi.fn();
    const strictSnap: { capture: (() => () => boolean) | null; mounted: boolean } = {
      capture: null,
      mounted: false,
    };
    function StrictConsumer(): null {
      const guard = useProjectGuard(strictSpy);
      strictSnap.capture = guard.captureGuard;
      strictSnap.mounted = guard.mountedRef.current;
      return null;
    }
    const strictTree = render(
      <StrictMode>
        <StrictConsumer />
      </StrictMode>,
    );
    expect(strictSnap.mounted).toBe(true);
    expect(strictSpy).not.toHaveBeenCalled();
    const postMountGuard = strictSnap.capture?.();
    expect(postMountGuard?.()).toBe(false);
    strictTree.unmount();
  });

  it('detects direct selectedProject and currentProjectId mutations via captureGuard before effects subscribe', () => {
    const projSnapshots: boolean[] = [];
    function RenderGuardCapture(): null {
      const { captureGuard, mountedRef, seqRef } = useProjectGuard();
      const captureRef = useRef(captureGuard);
      captureRef.current = captureGuard;
      useLayoutEffect(() => {
        const preEffectGuard = captureRef.current();
        const epBefore = seqRef.current;
        useUIStore.setState({ selectedProject: 'proj_layout_sel' });
        if (mountedRef.current && seqRef.current === epBefore) {
          projSnapshots.push(preEffectGuard());
        }
      }, [mountedRef, seqRef]);
      return null;
    }
    const projTree = render(<RenderGuardCapture />);
    expect(projSnapshots).toEqual([true]);
    projTree.unmount();

    const idSnapshots: boolean[] = [];
    function RenderIdGuardCapture(): null {
      const { captureGuard, mountedRef, seqRef } = useProjectGuard();
      const captureRef = useRef(captureGuard);
      captureRef.current = captureGuard;
      useLayoutEffect(() => {
        const preEffectGuard = captureRef.current();
        const epBefore = seqRef.current;
        useUIStore.setState({ currentProjectId: 'proj_layout_id' });
        if (mountedRef.current && seqRef.current === epBefore) {
          idSnapshots.push(preEffectGuard());
        }
      }, [mountedRef, seqRef]);
      return null;
    }
    const idTree = render(<RenderIdGuardCapture />);
    expect(idSnapshots).toEqual([true]);
    idTree.unmount();
  });
});
