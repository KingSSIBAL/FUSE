import React, { createContext, useContext, useEffect, useLayoutEffect, useState, useCallback, useMemo, useRef } from 'react';
import { QueryClientContext } from '@tanstack/react-query';
import { isTauri } from '@tauri-apps/api/core';
import { ApiClient, setActiveApiClient, type EngineEndpoint } from '../api/client';
import { healthCheckApiV1HealthGet, openProjectApiV1ProjectsOpenPost } from '../api/generated/endpoints';
import * as bindings from '../bindings';
import type { EngineEndpoint as BindingsEngineEndpoint } from '../bindings';
import pkg from '../../package.json';
import { showToast } from '../lib/toast';
import { useJobStore } from '../state/useJobStore';
import { useJobProgressStore } from '../state/useJobProgressStore';
import { useReviewStore } from '../state/useReviewStore';
import { setActiveQueryClient, useUIStore } from '../state/useUIStore';

export type EngineStatus = 'connecting' | 'online' | 'error';
export interface EngineContextValue {
  endpoint: EngineEndpoint | null;
  status: EngineStatus;
  error: Error | null;
  isTauriMode: boolean;
  restartSeq?: number | undefined;
  client: ApiClient | null;
  retryConnect: () => Promise<void>;
}
export interface EngineProviderProps { children: React.ReactNode; }

const APP_VERSION: string = pkg.version;
const toEndpoint = (raw: BindingsEngineEndpoint): EngineEndpoint => ({
  port: raw.port,
  token: raw.token,
  baseUrl: raw.base_url || `http://127.0.0.1:${raw.port}/api/v1`,
  pid: raw.pid,
  version: raw.version || APP_VERSION,
});
const endpointKey = (ep: EngineEndpoint): string => `${String(ep.port)}:${ep.token}:${String(ep.pid ?? '')}`;
const EngineContext = createContext<EngineContextValue | null>(null);

async function recoverAfterRestart(
  restartedClient: ApiClient,
  reason: string,
  isStale: () => boolean,
): Promise<boolean> {
  useJobStore.getState().handleJobEvent({ event_type: 'engine.restarted', message: reason });
  useJobProgressStore.getState().resetProgress();
  const prevMeta = useUIStore.getState().projectMetadata;
  if (prevMeta?.path) {
    try {
      await openProjectApiV1ProjectsOpenPost({ path: prevMeta.path }, undefined, { client: restartedClient });
    } catch (reopenErr: unknown) {
      if (isStale()) return false;
      useUIStore.getState().resetUIStore();
      useReviewStore.getState().resetReviewStore();
      useJobStore.getState().clearJobs();
      showToast.problem(
        `Failed to reopen workspace "${prevMeta.name ||
        prevMeta.path}" after engine restart`,
        reopenErr
      );
    }
  }
  return !isStale();
}

export const EngineProvider: React.FC<EngineProviderProps> = ({ children }) => {
  const queryClient = useContext(QueryClientContext);
  const [endpoint, setEndpoint] = useState<EngineEndpoint | null>(null);
  const [status, setStatus] = useState<EngineStatus>('connecting');
  const [error, setError] = useState<Error | null>(null);
  const [restartCounter, setRestartCounter] = useState(0);
  const mountedRef = useRef(true);
  const restartedRef = useRef(false);
  const restartSeqRef = useRef(0);
  const manualRestartInFlightRef = useRef(false);
  const lastHandledEndpointKeyRef = useRef<string | null>(null);
  const isTauriMode = isTauri();

  const connect = useCallback(async () => {
    if (!mountedRef.current) return;
    const seq = ++restartSeqRef.current;
    setStatus((prev) => (prev === 'online' ? prev : 'connecting'));
    setError(null);
    try {
      let resolved: EngineEndpoint;
      try {
        if (isTauriMode) {
          const res = await bindings.commands.getEngineEndpoint();
          if (!mountedRef.current || seq !== restartSeqRef.current) return;
          if (res.status === 'error') throw new Error(res.error);
          resolved = toEndpoint(res.data);
        } else {
          const sp = typeof window !== 'undefined'
            ? new URLSearchParams(window.location.search)
            : null,
            portParam = sp?.get('port');
          const rawUrl = (sp?.get('engine_url') ||
            sp?.get('engineUrl') ||
            (portParam
              ? `http://127.0.0.1:${portParam}`
              : '') ||
            (import.meta.env.VITE_ENGINE_URL as string |
              undefined) ||
            'http://127.0.0.1:8001').replace(
              /\/+$/,
              ''
            );
          const baseUrl = rawUrl.endsWith('/api/v1') ? rawUrl : `${rawUrl}/api/v1`;
          let port = 8001;
          try {
            const p = new URL(baseUrl).port;
            if (p)
              port = parseInt(
                p,
                10
              );
          } catch { /* ignore */ }
          resolved = {
            port,
            token: sp?.get('token') ||
              (import.meta.env.VITE_ENGINE_TOKEN as string) ||
              'dev-token',
            baseUrl,
            version: `${APP_VERSION}-dev`
          };
        }
        await healthCheckApiV1HealthGet({ client: new ApiClient(resolved), skipAuth: true });
        if (!mountedRef.current || seq !== restartSeqRef.current) return;
        lastHandledEndpointKeyRef.current = endpointKey(resolved);
      } catch (probeErr) {
        if (!mountedRef.current || seq !== restartSeqRef.current) return;
        if (!isTauriMode || typeof bindings.commands.restartEngine !== 'function') throw probeErr;
        manualRestartInFlightRef.current = true;
        try {
          const restartRes = await bindings.commands.restartEngine();
          if (!mountedRef.current || seq !== restartSeqRef.current) return;
          if (restartRes.status === 'error') throw new Error(restartRes.error, { cause: probeErr });
          resolved = toEndpoint(restartRes.data);
          lastHandledEndpointKeyRef.current = endpointKey(resolved);
        } finally {
          manualRestartInFlightRef.current = false;
        }
        const restartedClient = new ApiClient(resolved);
        await healthCheckApiV1HealthGet({ client: restartedClient, skipAuth: true });
        if (!mountedRef.current || seq !== restartSeqRef.current) return;
        const ok = await recoverAfterRestart(
          restartedClient,
          'Engine sidecar restarted after health check failure',
          () => !mountedRef.current || seq !== restartSeqRef.current,
        );
        if (!ok) return;
        restartedRef.current = true;
        setActiveApiClient(restartedClient);
        setRestartCounter((n) => n + 1);
      }
      if (!mountedRef.current || seq !== restartSeqRef.current) return;
      setEndpoint((prev) => (prev &&
        prev.port === resolved.port &&
        prev.token === resolved.token &&
        prev.baseUrl === resolved.baseUrl
        ? prev
        : resolved));
      setError(null);
      setStatus('online');
    } catch (err) {
      if (!mountedRef.current || seq !== restartSeqRef.current) return;
      setEndpoint(null); setError(err instanceof Error ? err : new Error(String(err))); setStatus('error');
    }
  }, [isTauriMode]);

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);
  useEffect(() => {
    setActiveQueryClient(queryClient ?? null);
    return () => { setActiveQueryClient(null); };
  }, [queryClient]);
  useEffect(() => { void connect(); }, [connect]);
  useEffect(() => {
    if (!isTauriMode) return;
    let cancelled = false;
    const unlisteners: Array<() => void> = [];
    const onEngineRestarted = (ev: { payload: BindingsEngineEndpoint }): void => {
      if (cancelled || !mountedRef.current) return;
      const next = toEndpoint(ev.payload);
      const key = endpointKey(next);
      if (manualRestartInFlightRef.current || key === lastHandledEndpointKeyRef.current) return;
      lastHandledEndpointKeyRef.current = key;
      const seq = ++restartSeqRef.current;
      const isStale = () => cancelled || !mountedRef.current || seq !== restartSeqRef.current;
      const restartedClient = new ApiClient(next);
      void healthCheckApiV1HealthGet({ client: restartedClient, skipAuth: true })
        .then(async () => {
          if (isStale()) return;
          const ok = await recoverAfterRestart(
            restartedClient,
            'Engine sidecar restarted after unexpected termination',
            isStale,
          );
          if (!ok) return;
          restartedRef.current = true;
          setActiveApiClient(restartedClient);
          setEndpoint(next);
          setError(null);
          setStatus('online');
          setRestartCounter((n) => n + 1);
        })
        .catch((err: unknown) => {
          if (isStale()) return;
          lastHandledEndpointKeyRef.current = null;
          setEndpoint(null);
          setError(err instanceof Error ? err : new Error(String(err)));
          setStatus('error');
        });
    };
    const onWatchdogTripped = (ev: { payload: number }): void => {
      if (cancelled || !mountedRef.current) return;
      restartSeqRef.current += 1;
      lastHandledEndpointKeyRef.current = null;
      const attempts = Number.isFinite(ev.payload) ? ev.payload : 5;
      useJobProgressStore.getState().resetProgress();
      setEndpoint(null);
      setError(new Error(`Engine sidecar stopped responding after ${String(attempts)} restart attempts. Click Retry Connection to restart.`));
      setStatus('error');
    };
    const typedEvents = 'events' in bindings ? bindings.events : undefined;
    const attachListeners = typedEvents
      ? Promise.all([
        typedEvents.engineRestarted.listen(onEngineRestarted),
        typedEvents.engineWatchdogTripped.listen(onWatchdogTripped),
      ])
      : import('@tauri-apps/api/event').then(({ listen }) =>
        Promise.all([
          listen<BindingsEngineEndpoint>('engine-restarted', onEngineRestarted),
          listen<number>('engine-watchdog-tripped', onWatchdogTripped),
        ]),
      );
    void attachListeners
      .then((fns) => {
        if (cancelled) fns.forEach((fn) => fn());
        else unlisteners.push(...fns);
      })
      .catch((listenErr: unknown) => {
        if (cancelled || !mountedRef.current) return;
        console.error('[EngineContext] Failed to attach Tauri sidecar lifecycle listeners:', listenErr);
      });
    return () => {
      cancelled = true;
      unlisteners.forEach((fn) => fn());
    };
  }, [isTauriMode]);

  const clientRef = useRef<ApiClient | null>(null);
  const client = useMemo(
    () => (status === 'online' && endpoint ? new ApiClient(endpoint) : null),
    [status, endpoint],
  );
  // Sync module-level activeClient before child useEffect hooks fire, without mutating during render.
  useLayoutEffect(() => {
    clientRef.current = client;
    setActiveApiClient(client);
    return () => {
      if (clientRef.current === client) {
        clientRef.current = null;
        setActiveApiClient(null);
      }
    };
  }, [client]);
  useEffect(() => {
    if (client && restartedRef.current) {
      restartedRef.current = false;
      void queryClient?.resetQueries();
    }
  }, [client, queryClient]);
  const value = useMemo<EngineContextValue>(
    () => ({
      endpoint,
      status,
      error,
      isTauriMode,
      restartSeq: restartCounter,
      client,
      retryConnect: connect
    }),
    [
      endpoint,
      status,
      error,
      isTauriMode,
      restartCounter,
      client,
      connect
    ]
  );
  return <EngineContext.Provider value={value}>{children}</EngineContext.Provider>;
};

// eslint-disable-next-line react-refresh/only-export-components
export function useEngine(): EngineContextValue {
  const ctx = useContext(EngineContext);
  if (!ctx) throw new Error('useEngine must be used within an EngineProvider');
  return ctx;
}
