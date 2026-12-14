import React, { useEffect, useRef, useState } from 'react';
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

describe('useProjectGuard synchronous A -> B -> A batch handling', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    switchProject('proj_a');
  });

  afterEach(() => {
    cleanup();
    useUIStore.getState().resetUIStore();
  });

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

  it('tracks single-field changes, monotonic seqRef, unmount cleanup, and pre-mount switches', () => {
    const onChangeSpy = vi.fn();
    const mountedSnapshots: boolean[] = [];
    const { result, unmount } = renderHook(() => {
      const guard = useProjectGuard(onChangeSpy);
      mountedSnapshots.push(guard.mountedRef.current);
      return guard;
    });

    expect(mountedSnapshots[0]).toBe(true);
    expect(result.current.seqRef.current).toBe(0);
    const guardAtA = result.current.captureGuard();
    expect(guardAtA()).toBe(false);

    act(() => {
      useUIStore.setState({ selectedProject: 'proj_b' });
    });
    expect(onChangeSpy).toHaveBeenCalledTimes(1);
    expect(result.current.seqRef.current).toBe(1);
    expect(guardAtA()).toBe(true);

    const guardAtB = result.current.captureGuard();
    expect(guardAtB()).toBe(false);
    act(() => {
      useUIStore.setState({ currentProjectId: 'proj_b' });
    });
    expect(onChangeSpy).toHaveBeenCalledTimes(2);
    expect(result.current.seqRef.current).toBe(2);
    expect(guardAtB()).toBe(true);

    const guardBeforeUnmount = result.current.captureGuard();
    unmount();
    expect(result.current.mountedRef.current).toBe(false);
    expect(result.current.seqRef.current).toBe(3);
    expect(guardBeforeUnmount()).toBe(true);
    const guardAfterUnmount = result.current.captureGuard();
    expect(guardAfterUnmount()).toBe(true);

    act(() => {
      switchProject('proj_c');
    });
    expect(result.current.seqRef.current).toBe(3);
    expect(onChangeSpy).toHaveBeenCalledTimes(2);

    const siblingSpy = vi.fn();
    function SiblingMutator(): null {
      useEffect(() => {
        switchProject('proj_d');
      }, []);
      return null;
    }
    function GuardConsumer(): null {
      useProjectGuard(siblingSpy);
      return null;
    }
    const tree = render(
      <>
        <SiblingMutator />
        <GuardConsumer />
      </>,
    );
    expect(siblingSpy).toHaveBeenCalledTimes(1);
    tree.unmount();
  });
});
