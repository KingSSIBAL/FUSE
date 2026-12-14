import { useCallback, useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { useEngine } from '../context/EngineContext';
import { connectSSE, fetchJobsSnapshot, type HydratedJobSnapshot, type JobEventEnvelope } from '../api/sse';
import { useJobStore } from '../state/useJobStore';
import { showToast } from '../lib/toast';
import { ApiClient, unwrap, type EngineEndpoint } from '../api/client';
import { listModelsApiV1TrainingModelsGet } from '../api/generated/endpoints';
import { markDownstreamStale } from '../lib/columnUtils';
import { isTerm } from '../state/jobStoreUtils';
import { useJobProgressStore } from '../state/useJobProgressStore';
import { getProjectStateEpoch, useUIStore } from '../state/useUIStore';
import { queryKeys } from '../api/queryKeys';

type ModelRow = {
  version?: number | string;
  kind?: string | null;
  parent_version?: string | null;
  applied?: boolean;
  threshold_weight?: number | null;
};
let modelSyncSeq = 0;

function parseModelVersion(raw: number | string | undefined, fallback: number): number {
  return typeof raw === 'number'
    ? raw
    : typeof raw === 'string'
      ? parseInt(raw.replace(/^v/i, ''), 10) || fallback
      : fallback;
}

function isReviewRetrainKind(kind: string | null | undefined): boolean {
  const k = (kind ?? '').trim().toLowerCase();
  return k === 'labels' || k.includes('retrain');
}

export async function syncActiveModelMetadata(
  client: ApiClient,
  isCancelled: () => boolean = () => false,
): Promise<void> {
  const reqProject = useUIStore.getState().selectedProject;
  const startEpoch = getProjectStateEpoch();
  const seq = ++modelSyncSeq;
  try {
    const modelsRes = unwrap(await listModelsApiV1TrainingModelsGet(
      undefined,
      { client }
    )) as { rows?: ModelRow[] } |
      ModelRow[];
    if (
      isCancelled() ||
      seq !== modelSyncSeq ||
      getProjectStateEpoch() !== startEpoch ||
      useUIStore.getState().selectedProject !== reqProject
    ) return;
    const list = Array.isArray(modelsRes) ? modelsRes : (modelsRes?.rows ?? []);
    const activeModel = list.find((item) => item.applied) ?? list[0];
    if (!activeModel) return;
    const idx = list.indexOf(activeModel);
    const ver = parseModelVersion(activeModel.version, idx + 1);
    const outStage = useUIStore.getState().stageStatuses.outputs;
    const wasRolledBack = outStage.origin === 'train' || /rolled back/i.test(outStage.reason ?? '');
    const hasNewerUnapplied =
      !wasRolledBack &&
      list.some(
        (item, i) =>
          item.applied === false &&
          isReviewRetrainKind(item.kind) &&
          parseModelVersion(item.version, i + 1) > ver,
      );
    useUIStore.getState().updateProjectMetadata({
      activeModelVersion: ver,
      hasModel: true,
      isModelApplied: hasNewerUnapplied ? false : (activeModel.applied ?? true),
      ...(typeof activeModel.threshold_weight === 'number' && Number.isFinite(activeModel.threshold_weight)
        ? { decisionThreshold: activeModel.threshold_weight }
        : {}),
    });
  } catch { /* non-fatal if models fetch fails */ }
}

function invalidateByKind(qc: ReturnType<typeof useQueryClient>, rawKind: string | null | undefined): void {
  const k = (rawKind ||
    '').toLowerCase(),
    inv = (key: readonly unknown[]) => void qc.invalidateQueries({ queryKey: key });
  const invDownstream = () => [
    queryKeys.dashboard.all,
    queryKeys.review.all,
    queryKeys.outputs.all,
    queryKeys.charts.all
  ].forEach(inv);
  const setMeta = (patch: Parameters<ReturnType<typeof useUIStore.getState>['updateProjectMetadata']>[0]) => useUIStore.getState().updateProjectMetadata(patch);
  if (k.includes('profile')) { inv(queryKeys.profile.all); inv(queryKeys.charts.all); setMeta({ isProfiled: true }); }
  else if (k.includes('block')) inv(queryKeys.blocking.all);
  else if (k.includes('norm')) {
    inv(queryKeys.normalize.all);
    inv(queryKeys.charts.all);
    setMeta({ isNormalized: true });
  }
  else if (k.includes('ingest') ||
    k.includes('import')) {
    [
      queryKeys.tables.all,
      queryKeys.sources.all,
      queryKeys.projects.config(),
      queryKeys.charts.all
    ].forEach(inv);
    setMeta({ hasSources: true });
  }
  else if (k.includes('train') || k.includes('retrain')) {
    const isRetrain = k.includes('retrain');
    inv(queryKeys.training.all);
    inv(queryKeys.predict.all);
    setMeta({ hasModel: true, isModelApplied: !isRetrain });
    markDownstreamStale(
      isRetrain ? 'review' : 'train',
      isRetrain
        ? 'Model retrained — apply updated weights in Review before re-scoring.'
        : 'Model trained — re-run Predict & Cluster to update clusters.',
    );
    invDownstream();
  }
  else if (k.includes('incremental_match') ||
    k.includes('match_incremental'))
    [
      queryKeys.outputs.all,
      queryKeys.dashboard.all,
      queryKeys.charts.all,
      queryKeys.predict.all,
      queryKeys.tables.all
    ].forEach(inv);
  else if (k.includes('score_pool'))
    [
      queryKeys.predict.all,
      queryKeys.review.all,
      queryKeys.dashboard.all,
      queryKeys.charts.all
    ].forEach(inv);
  else if (k.includes('predict') || k.includes('score') || k.includes('cluster') || k.includes('match')) {
    inv(queryKeys.predict.all);
    const isCluster = k.includes('cluster') || k.includes('predict_full') || k.includes('match');
    setMeta(isCluster ? { hasPredictions: true, hasClusters: true } : { hasPredictions: true });
    const ui = useUIStore.getState();
    if (ui.stageStatuses.review.status === 'stale' &&
      ui.isStageUnlocked('review'))
      ui.setStageStatus(
        'review',
        'ready'
      );
    if (isCluster && ui.isStageUnlocked('matching')) ui.setStageStatus('matching', 'done');
    if (isCluster && ui.isStageUnlocked('outputs')) ui.setStageStatus('outputs', 'ready');
    invDownstream();
  } else if (k.includes('review')) inv(queryKeys.review.all);
  else if (k.includes('export')) { inv(queryKeys.outputs.all); inv(queryKeys.charts.all); }
  else {
    [
      queryKeys.sources.all,
      queryKeys.training.all,
      queryKeys.profile.all,
      queryKeys.predict.all
    ].forEach(inv);
    invDownstream();
  }
}

const SSE_RECONNECT_DELAY_MS = 2000;
const MAX_TOASTED_JOB_IDS = 256;

function owningStageForLongJob(kLow: string): 'matching' | 'review' | 'outputs' | null {
  if (kLow === 'score_pool') return null;
  if (kLow.includes('retrain')) return 'review';
  if (kLow.includes('train') || kLow.includes('predict') || kLow.includes('cluster') || kLow === 'score_full') {
    return 'matching';
  }
  if (kLow.includes('export') || kLow.includes('incremental')) return 'outputs';
  return null;
}

function normalizeProjectId(value: string): string {
  return value.trim().replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();
}

function isEventForCurrentProject(ev: JobEventEnvelope): boolean {
  const rawPid = ev['project_id'];
  if (typeof rawPid !== 'string' || !rawPid.trim()) return true;
  const selected = useUIStore.getState().selectedProject;
  if (!selected) return false;
  return normalizeProjectId(rawPid) === normalizeProjectId(selected);
}

export function useJobEventSync(endpointProp?: EngineEndpoint | null): void {
  const queryClient = useQueryClient();
  const {
    client: engineClient,
    endpoint: engineEndpoint,
    status: engineStatus,
    isTauriMode,
    restartSeq,
    retryConnect
  } = useEngine();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const endpoint = endpointProp !== undefined ? endpointProp : engineEndpoint;
  const status = endpointProp !== undefined ? (endpointProp ? 'online' : 'connecting') : engineStatus;
  const baseUrl = endpoint?.baseUrl;
  const token = endpoint?.token;
  const engineClientRef = useRef(engineClient);
  engineClientRef.current = engineClient;
  const resolveClient = useCallback((): ApiClient | null => {
    if (endpointProp === undefined && engineClientRef.current) return engineClientRef.current;
    return baseUrl ? new ApiClient({ port: endpoint?.port ?? 0, baseUrl, token: token ?? '' }) : null;
  }, [baseUrl, endpoint?.port, endpointProp, token]);
  const handleJobEvent = useJobStore((s) => s.handleJobEvent), setDrawerOpen = useJobStore((s) => s.setDrawerOpen);
  const disconnectRef = useRef<(() => void) | null>(null);
  const toastedTerminalJobsRef = useRef<Set<string>>(new Set());
  const initialHydrationProjectRef = useRef<string | null | undefined>(undefined);
  const [reconnectSeq, setReconnectSeq] = useState(0);

  const applyHydratedJobs = useCallback(
    (
      jobs: HydratedJobSnapshot[],
      isCancelled: () => boolean = () => false
    ): void => {
      if (isCancelled()) return;
      const terminated = useJobStore.getState().hydrateJobs(jobs);
      if (terminated.length === 0) return;
      void queryClient.invalidateQueries({ queryKey: queryKeys.jobs.all });
      void queryClient.invalidateQueries({ queryKey: queryKeys.projects.status() });
      let hasCompleted = false;
      let hasTrained = false;
      const tsById = new Map(jobs.map((j) => [j.id, j.finished_at ?? j.created_at]));
      const chronological = [...terminated].sort((a, b) => {
        const sa = tsById.get(a.id) ?? '', sb = tsById.get(b.id) ?? '';
        const ta = Date.parse(sa), tb = Date.parse(sb);
        return Number.isFinite(ta) && Number.isFinite(tb) ? ta - tb : sa.localeCompare(sb);
      });
      for (const tj of chronological) {
        void queryClient.invalidateQueries({ queryKey: queryKeys.jobs.detail(tj.id) });
        if (tj.status === 'completed' || tj.status === 'done') {
          hasCompleted = true;
          invalidateByKind(queryClient, tj.kind);
          const tk = (tj.kind || '').toLowerCase();
          if (tk.includes('train') || tk.includes('retrain')) hasTrained = true;
        }
      }
      if (hasCompleted) void queryClient.invalidateQueries({ queryKey: queryKeys.projects.config() });
      const syncClient = hasTrained ? resolveClient() : null;
      if (syncClient) void syncActiveModelMetadata(syncClient, isCancelled);
    },
    [queryClient, resolveClient]
  );

  useEffect(() => {
    if (status !== 'online' || !baseUrl) { disconnectRef.current?.(); disconnectRef.current = null; return; }
    let disposed = false;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    const hydrateCtrls = new Set<AbortController>();
    initialHydrationProjectRef.current = useUIStore.getState().selectedProject;
    const syncModels = (): void => {
      const syncClient = resolveClient();
      if (syncClient) void syncActiveModelMetadata(syncClient, () => disposed);
    };
    const hydrateNow = (): void => {
      const targetProj = useUIStore.getState().selectedProject;
      const startEpoch = getProjectStateEpoch();
      const ctrl = new AbortController();
      hydrateCtrls.add(ctrl);
      const isHydrateStale = (): boolean =>
        disposed ||
        ctrl.signal.aborted ||
        getProjectStateEpoch() !== startEpoch ||
        useUIStore.getState().selectedProject !== targetProj;
      void fetchJobsSnapshot(baseUrl, token, ctrl.signal)
        .then((rows) => {
          if (rows && !isHydrateStale()) {
            applyHydratedJobs(rows, isHydrateStale);
          }
        })
        .catch(() => { })
        .finally(() => {
          hydrateCtrls.delete(ctrl);
        });
    };
    const scheduleReconnect = (): void => {
      if (disposed || reconnectTimer !== null) return;
      reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        if (!disposed) setReconnectSeq((n) => n + 1);
      }, SSE_RECONNECT_DELAY_MS);
    };
    const onEvent = (ev: JobEventEnvelope): void => {
      if (!isEventForCurrentProject(ev)) return;
      if (ev.event_type === 'engine.resync') {
        void queryClient.invalidateQueries({ queryKey: queryKeys.jobs.all });
        void queryClient.invalidateQueries({ queryKey: queryKeys.projects.status() });
        hydrateNow();
        return;
      }
      if (ev.event_type !== 'job.progress') handleJobEvent(ev);
      if (ev.event_type === 'engine.restarted') {
        useJobProgressStore.getState().resetProgress();
        void queryClient.invalidateQueries({ queryKey: queryKeys.jobs.all });
        void queryClient.invalidateQueries({ queryKey: queryKeys.projects.status() });
        hydrateNow();
        return;
      }
      const progressState = useJobProgressStore.getState();
      const activeId = progressState.activeJobId;
      const jobId = ev.job_id ?? 'unknown';
      const storedStatus = ev.job_id ? useJobStore.getState().jobs[ev.job_id]?.status : undefined;
      const isAlreadyTerminal = storedStatus !== undefined && isTerm(storedStatus);
      const isTerminal = ev.event_type === 'job.failed' ||
        ev.event_type === 'job.cancelled' ||
        ev.event_type === 'job.interrupted';
      if (
        (ev.event_type === 'job.progress' || ev.event_type === 'job.started' || ev.event_type === 'job.step') &&
        !isAlreadyTerminal
      ) {
        const progress = ev.progress ??
          (ev.event_type === 'job.step' &&
            activeId === jobId
            ? progressState.progress
            : 0);
        progressState.updateProgress({
          jobId,
          progress,
          eta_s: ev.eta_s ??
            undefined,
          message: ev.message ||
            undefined,
          step: ev.step ||
            undefined,
          unitsDone: ev.units_done,
          unitsTotal: ev.units_total,
          status: 'running'
        });
      } else if (ev.event_type === 'job.done' && (!activeId || activeId === ev.job_id)) {
        progressState.updateProgress({ jobId, progress: 1.0, status: 'done' });
      } else if (isTerminal && (!activeId || activeId === ev.job_id)) {
        progressState.updateProgress({
          jobId,
          status: ev.event_type === 'job.failed'
            ? 'failed'
            : ev.event_type === 'job.interrupted'
              ? 'interrupted'
              : 'cancelled',
          message: ev.error ||
            ev.message ||
            null,
          step: ev.step ||
            undefined,
          progress: 0
        });
      }
      const kind = ev.kind ?? (ev.job_id ? useJobStore.getState().jobs[ev.job_id]?.kind : undefined);
      if (ev.event_type === 'job.step' || ev.event_type === 'job.done' || isTerminal) {
        void queryClient.invalidateQueries({ queryKey: queryKeys.jobs.all });
        if (ev.job_id) void queryClient.invalidateQueries({ queryKey: queryKeys.jobs.detail(ev.job_id) });
        if (ev.event_type === 'job.done' ||
          isTerminal)
          void queryClient.invalidateQueries({ queryKey: queryKeys.projects.status() });
        if (ev.event_type === 'job.done') void queryClient.invalidateQueries({ queryKey: queryKeys.projects.config() });
        if (ev.event_type === 'job.done') {
          invalidateByKind(queryClient, kind);
          const k = (kind || '').toLowerCase();
          if (k.includes('train') || k.includes('retrain')) syncModels();
        }
      }
      if ((ev.event_type === 'job.done' || isTerminal) && ev.job_id) {
        const toastKey = `${ev.job_id}:${ev.event_type}`;
        if (!toastedTerminalJobsRef.current.has(toastKey)) {
          if (toastedTerminalJobsRef.current.size >= MAX_TOASTED_JOB_IDS) {
            const first = toastedTerminalJobsRef.current.values().next().value;
            if (first !== undefined) toastedTerminalJobsRef.current.delete(first);
          }
          const openDrawer = () => { setDrawerOpen(true); }, kLow = (kind || '').toLowerCase();
          const title = kLow === 'profile'
            ? 'Column profiling'
            : kLow === 'normalize'
              ? 'Normalization'
              : (kLow === 'ingest' || kLow === 'import')
                ? 'Source ingestion'
                : (kind ? kind.charAt(0).toUpperCase() + kind.slice(1).replace(/_/g, ' ') : 'Task');
          if (ev.event_type === 'job.done') {
            const ownerStage = owningStageForLongJob(kLow);
            const isCrossTabLongJob = ownerStage !== null && useUIStore.getState().activeStage !== ownerStage;
            if (kLow === 'profile' || kLow === 'normalize' || kLow === 'ingest' || kLow === 'import' || isCrossTabLongJob) {
              toastedTerminalJobsRef.current.add(toastKey);
              showToast.job(ev.job_id, 'done', `${title} completed.`, openDrawer);
            }
          } else if (ev.event_type === 'job.failed') {
            toastedTerminalJobsRef.current.add(toastKey);
            showToast.job(ev.job_id, 'failed', ev.error || ev.message || `${title} failed with error`, openDrawer);
          } else if (ev.event_type === 'job.interrupted') {
            toastedTerminalJobsRef.current.add(toastKey);
            showToast.job(ev.job_id, 'interrupted', ev.message || `${title} interrupted`, openDrawer);
          } else {
            toastedTerminalJobsRef.current.add(toastKey);
            showToast.job(ev.job_id, 'cancelled', ev.message || `${title} cancelled by user`, openDrawer);
          }
        }
      } else if (ev.event_type === 'governor.low_memory')
        showToast.warning(
          'Memory Governor Alert',
          'Available RAM is low. DuckDB query memory clamped.'
        );
    };
    disconnectRef.current = connectSSE(baseUrl, token, onEvent, {
      maxRetries: 8,
      onStatusChange: (s) => {
        if (disposed || status !== 'online') return;
        if (s === 'connected') { hydrateNow(); return; }
        if (s !== 'error') return;
        if (endpointProp === undefined && isTauriMode) void retryConnect().finally(scheduleReconnect);
        else scheduleReconnect();
      },
    });
    return () => {
      disposed = true;
      hydrateCtrls.forEach((c) => c.abort());
      hydrateCtrls.clear();
      if (reconnectTimer !== null) { clearTimeout(reconnectTimer); reconnectTimer = null; }
      disconnectRef.current?.();
      disconnectRef.current = null;
    };
  }, [
    baseUrl,
    token,
    endpointProp,
    status,
    isTauriMode,
    retryConnect,
    queryClient,
    handleJobEvent,
    setDrawerOpen,
    reconnectSeq,
    applyHydratedJobs,
    resolveClient
  ]);

  useEffect(() => {
    if (status !== 'online' || !baseUrl || !selectedProject) {
      initialHydrationProjectRef.current = selectedProject;
      return;
    }
    if (initialHydrationProjectRef.current === selectedProject && restartSeq === 0) return;
    initialHydrationProjectRef.current = selectedProject;
    const startEpoch = getProjectStateEpoch();
    const ctrl = new AbortController();
    const isProjHydrateStale = (): boolean =>
      ctrl.signal.aborted ||
      getProjectStateEpoch() !== startEpoch ||
      useUIStore.getState().selectedProject !== selectedProject;
    void fetchJobsSnapshot(baseUrl, token, ctrl.signal).then((rows) => {
      if (rows && !isProjHydrateStale()) {
        applyHydratedJobs(rows, isProjHydrateStale);
      }
    }).catch(() => { });
    return () => { ctrl.abort(); };
  }, [status, baseUrl, token, selectedProject, restartSeq, applyHydratedJobs]);
}
