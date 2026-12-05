import { useCallback, useEffect, useRef, useState } from 'react';
import { useUIStore } from '@/state/useUIStore';

export function useProjectGuard(onProjectChange?: () => void) {
  const selectedProject = useUIStore((s) => s.selectedProject);
  const currentProjectId = useUIStore((s) => s.currentProjectId);
  const [epoch, setEpoch] = useState(0);
  const mountedRef = useRef(true);
  const seqRef = useRef(0);
  const projectRef = useRef(selectedProject);
  projectRef.current = selectedProject;
  const lastSeenRef = useRef({ sel: selectedProject, id: currentProjectId });
  const prevEffectRef = useRef({ sel: selectedProject, id: currentProjectId, ep: 0 });
  const cbRef = useRef(onProjectChange);
  cbRef.current = onProjectChange;

  useEffect(() => {
    mountedRef.current = true;
    prevEffectRef.current.ep = seqRef.current;
    const syncRefs = (sel: string | null, id: string | null): void => {
      if (lastSeenRef.current.sel !== sel || lastSeenRef.current.id !== id) {
        lastSeenRef.current = { sel, id };
        seqRef.current += 1;
        setEpoch(seqRef.current);
      }
    };
    const now = useUIStore.getState();
    syncRefs(now.selectedProject, now.currentProjectId);
    const unsub = useUIStore.subscribe((s) => {
      syncRefs(s.selectedProject, s.currentProjectId);
    });
    return () => {
      mountedRef.current = false;
      seqRef.current += 1;
      unsub();
    };
  }, []);

  useEffect(() => {
    if (
      prevEffectRef.current.ep !== seqRef.current ||
      prevEffectRef.current.sel !== selectedProject ||
      prevEffectRef.current.id !== currentProjectId
    ) {
      prevEffectRef.current = { sel: selectedProject, id: currentProjectId, ep: seqRef.current };
      cbRef.current?.();
    }
  }, [epoch, selectedProject, currentProjectId]);

  const captureGuard = useCallback(() => {
    const ep = seqRef.current;
    const reqProj = useUIStore.getState().selectedProject;
    const reqId = useUIStore.getState().currentProjectId;
    return (): boolean => {
      const st = useUIStore.getState();
      return (
        !mountedRef.current ||
        seqRef.current !== ep ||
        st.selectedProject !== reqProj ||
        st.currentProjectId !== reqId
      );
    };
  }, []);

  return { selectedProject, currentProjectId, projectRef, mountedRef, seqRef, captureGuard };
}
