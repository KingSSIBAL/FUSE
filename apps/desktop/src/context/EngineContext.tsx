import React, { createContext, useContext, useEffect, useState, useCallback, useMemo, useRef } from 'react';
import { QueryClientContext } from '@tanstack/react-query';
import { isTauri } from '@tauri-apps/api/core';
import { ApiClient, setActiveApiClient, type EngineEndpoint, type HealthResponse } from '../api/client';
import { commands } from '../bindings';
import { useJobStore } from '../state/useJobStore';
import { useJobProgressStore } from '../state/useJobProgressStore';
import { useReviewStore } from '../state/useReviewStore';
import { useUIStore } from '../state/useUIStore';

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

interface RawEndpointIPC { port: number; token: string; pid: number; base_url?: string; baseUrl?: string; version?: string; }
const toEndpoint = (raw: RawEndpointIPC): EngineEndpoint => ({ port: raw.port, token: raw.token, baseUrl: raw.baseUrl || raw.base_url || `http://127.0.0.1:${raw.port}/api/v1`, pid: raw.pid, version: raw.version || '0.3.0' });
const EngineContext = createContext<EngineContextValue | null>(null);

export const EngineProvider: React.FC<EngineProviderProps> = ({ children }) => {
  const queryClient = useContext(QueryClientContext);
  const [endpoint, setEndpoint] = useState<EngineEndpoint | null>(null);
  const [status, setStatus] = useState<EngineStatus>('connecting');
  const [error, setError] = useState<Error | null>(null);
  const [restartCounter, setRestartCounter] = useState(0);
  const mountedRef = useRef(true);
  const restartedRef = useRef(false);
  const restartSeqRef = useRef(0);
  const isTauriMode = isTauri();

  const connect = useCallback(async () => {
    if (!mountedRef.current) return;
    const seq = ++restartSeqRef.current;
    setStatus((prev) => (prev === 'online' ? prev : 'connecting')); setError(null);
    try {
      let resolved: EngineEndpoint;
      try {
        if (isTauriMode) {
          const res = await commands.getEngineEndpoint();
          if (!mountedRef.current || seq !== restartSeqRef.current) return;
          if (res.status === 'error') throw new Error(res.error);
          resolved = toEndpoint(res.data);
        } else {
          const sp = typeof window !== 'undefined' ? new URLSearchParams(window.location.search) : null, portParam = sp?.get('port');
          const rawUrl = (sp?.get('engine_url') || sp?.get('engineUrl') || (portParam ? `http://127.0.0.1:${portParam}` : '') || (import.meta.env.VITE_ENGINE_URL as string | undefined) || 'http://127.0.0.1:8001').replace(/\/+$/, '');
          const baseUrl = rawUrl.endsWith('/api/v1') ? rawUrl : `${rawUrl}/api/v1`;
          let port = 8001; try { const p = new URL(baseUrl).port; if (p) port = parseInt(p, 10); } catch { /* ignore */ }
          resolved = { port, token: sp?.get('token') || (import.meta.env.VITE_ENGINE_TOKEN as string) || 'dev-token', baseUrl, version: '0.3.0-dev' };
        }
        await new ApiClient(resolved).get<HealthResponse>('/api/v1/health', undefined, { skipAuth: true });
      } catch (probeErr) {
        if (!mountedRef.current || seq !== restartSeqRef.current) return;
        if (!isTauriMode || typeof commands.restartEngine !== 'function') throw probeErr;
        const restartRes = await commands.restartEngine();
        if (!mountedRef.current || seq !== restartSeqRef.current) return;
        if (restartRes.status === 'error') throw new Error(restartRes.error);
        resolved = toEndpoint(restartRes.data);
        const restartedClient = new ApiClient(resolved);
        await restartedClient.get<HealthResponse>('/api/v1/health', undefined, { skipAuth: true });
        if (!mountedRef.current || seq !== restartSeqRef.current) return;
        useJobStore.getState().handleJobEvent({ event_type: 'engine.restarted', message: 'Engine sidecar restarted after health check failure' });
        useJobProgressStore.getState().resetProgress();
        const openPath = useUIStore.getState().projectMetadata?.path;
        if (openPath) {
          try {
            await restartedClient.post('/api/v1/projects/open', { path: openPath });
          } catch {
            if (!mountedRef.current || seq !== restartSeqRef.current) return;
            useUIStore.getState().resetUIStore();
            useReviewStore.getState().resetReviewStore();
          }
        }
        if (!mountedRef.current || seq !== restartSeqRef.current) return;
        restartedRef.current = true;
        setActiveApiClient(restartedClient);
        setRestartCounter((n) => n + 1);
      }
      if (!mountedRef.current || seq !== restartSeqRef.current) return;
      setEndpoint((prev) => (prev && prev.port === resolved.port && prev.token === resolved.token && prev.baseUrl === resolved.baseUrl ? prev : resolved));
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
  useEffect(() => { void connect(); }, [connect]);
  useEffect(() => {
    if (!isTauriMode) return;
    let cancelled = false;
    const unlisteners: Array<() => void> = [];
    void import('@tauri-apps/api/event')
      .then(({ listen }) =>
        Promise.all([
          listen<RawEndpointIPC>('engine-restarted', (ev) => {
            if (cancelled || !mountedRef.current) return;
            const seq = ++restartSeqRef.current;
            const next = toEndpoint(ev.payload);
            useJobStore.getState().handleJobEvent({ event_type: 'engine.restarted', message: 'Engine sidecar restarted after unexpected termination' });
            useJobProgressStore.getState().resetProgress();
            void (async () => {
              const path = useUIStore.getState().projectMetadata?.path;
              if (path) {
                try { await new ApiClient(next).post('/api/v1/projects/open', { path }); }
                catch {
                  if (cancelled || !mountedRef.current || seq !== restartSeqRef.current) return;
                  useUIStore.getState().resetUIStore();
                  useReviewStore.getState().resetReviewStore();
                }
              }
              if (!cancelled && mountedRef.current && seq === restartSeqRef.current) {
                restartedRef.current = true;
                setEndpoint(next);
                setError(null);
                setStatus('online');
                setRestartCounter((n) => n + 1);
              }
            })();
          }),
          listen<number>('engine-watchdog-tripped', (ev) => {
            if (cancelled || !mountedRef.current) return;
            restartSeqRef.current += 1;
            const attempts = typeof ev.payload === 'number' && Number.isFinite(ev.payload) ? ev.payload : 5;
            useJobProgressStore.getState().resetProgress();
            setEndpoint(null);
            setError(new Error(`Engine sidecar stopped responding after ${String(attempts)} restart attempts. Click Retry Connection to restart.`));
            setStatus('error');
          }),
        ]),
      )
      .then((fns) => {
        if (cancelled) fns.forEach((fn) => fn());
        else unlisteners.push(...fns);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
      unlisteners.forEach((fn) => fn());
    };
  }, [isTauriMode]);

  const client = useMemo(() => (status === 'online' && endpoint ? new ApiClient(endpoint) : null), [status, endpoint]);
  useEffect(() => {
    setActiveApiClient(client);
    if (client && restartedRef.current) { restartedRef.current = false; void queryClient?.resetQueries(); }
    return () => { setActiveApiClient(null); };
  }, [client, queryClient]);
  const value = useMemo<EngineContextValue>(() => ({ endpoint, status, error, isTauriMode, restartSeq: restartCounter, client, retryConnect: connect }), [endpoint, status, error, isTauriMode, restartCounter, client, connect]);
  return <EngineContext.Provider value={value}>{children}</EngineContext.Provider>;
};

// eslint-disable-next-line react-refresh/only-export-components
export function useEngine(): EngineContextValue {
  const ctx = useContext(EngineContext);
  if (!ctx) throw new Error('useEngine must be used within an EngineProvider');
  return ctx;
}
