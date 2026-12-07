import type { QueryClient } from '@tanstack/react-query';
import type { ApiClient } from '@/api/client';
import {
  closeProjectApiV1ProjectsClosePost,
  updateProjectSettingsApiV1ProjectsSettingsPut
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from './useJobProgressStore';
import { useJobStore } from './useJobStore';
import { useReviewStore } from './useReviewStore';
import {
  getProjectStateEpoch,
  useUIStore,
  type LinkMode,
  type PipelineStage,
  type ProjectMetadata,
  type StageStatusRecord,
} from './useUIStore';

const DOWNSTREAM_STAGES: readonly PipelineStage[] = ['matching', 'review', 'outputs'];

const PROJECT_QUERY_ROOTS = new Set([
  'jobs',
  'tables',
  'sources',
  'profile',
  'normalize',
  'blocking',
  'comparisons',
  'libraries',
  'training',
  'predict',
  'review',
  'dashboard',
  'outputs',
  'charts',
  'grid',
  'queries',
]);

const SHELL_ENDPOINTS = new Set([
  '/health',
  '/api/v1/health',
  '/api/v1/system/info',
  '/api/v1/projects',
  '/api/v1/projects/status',
  '/api/v1/projects/datasets',
]);

let activeQueryClient: QueryClient | null = null;

export function setActiveQueryClient(qc: QueryClient | null): void {
  activeQueryClient = qc;
}

function resolveQueryClient(explicit?: QueryClient | null): QueryClient | null {
  return explicit !== undefined ? explicit : activeQueryClient;
}

export function isProjectScopedQueryKey(queryKey: readonly unknown[]): boolean {
  const first = queryKey[0];
  const second = queryKey[1];
  if (typeof first !== 'string' || first === 'system') return false;
  if (first === 'projects') return second === 'config';
  if (PROJECT_QUERY_ROOTS.has(first)) return true;
  const path = first.startsWith('/api/v1/')
    ? first
    : typeof second === 'string' && second.startsWith('/api/v1/')
      ? second
      : null;
  return path !== null && !SHELL_ENDPOINTS.has(path);
}

export const clampSeed = (v: number): number =>
  Number.isFinite(v) ? Math.max(0, Math.min(2147483647, Math.floor(v))) : 42;

export function invalidateMatchingCaches(qc?: QueryClient | null): void {
  const target = resolveQueryClient(qc);
  if (!target) return;
  for (const queryKey of [
    queryKeys.training.all,
    queryKeys.charts.all,
    queryKeys.dashboard.all,
    queryKeys.outputs.all,
    queryKeys.predict.all,
  ]) {
    void target.invalidateQueries({ queryKey });
  }
}

export async function closeActiveWorkspace(
  client: ApiClient | null,
  queryClient?: QueryClient | null,
): Promise<boolean> {
  const prevName = useUIStore.getState().projectMetadata?.name;
  const qc = resolveQueryClient(queryClient);
  try {
    if (qc) {
      await qc.cancelQueries({ predicate: (q) => isProjectScopedQueryKey(q.queryKey) });
    }
    if (client) await closeProjectApiV1ProjectsClosePost({ client });
    useUIStore.getState().closeModal();
    useUIStore.getState().setSelectedProject(null);
    useReviewStore.getState().resetReviewStore();
    useJobStore.getState().clearJobs();
    useJobProgressStore.getState().resetProgress();
    if (qc) {
      qc.removeQueries({ predicate: (q) => isProjectScopedQueryKey(q.queryKey) });
      await qc.invalidateQueries({ queryKey: queryKeys.projects.list() });
      void qc.invalidateQueries({ queryKey: queryKeys.projects.status() });
    }
    showToast.info(prevName ? `Closed workspace "${prevName}".` : 'Closed active workspace.');
    return true;
  } catch (err: unknown) {
    showToast.problem('Failed to close workspace', err);
    return false;
  }
}

interface SettingBaseline<T> {
  value: T;
  hasValue: boolean;
  stageStatuses: Record<PipelineStage, StageStatusRecord>;
}

interface SettingSlot<T> {
  epoch: number;
  projectId: string | null;
  seq: number;
  appliedSeq: number;
  inFlight: number;
  activeSeqs: Set<number>;
  baseline: SettingBaseline<T> | null;
}

function createSettingSlot<T>(): SettingSlot<T> {
  return {
    epoch: -1,
    projectId: null,
    seq: 0,
    appliedSeq: 0,
    inFlight: 0,
    activeSeqs: new Set<number>(),
    baseline: null,
  };
}

const linkModeSlot = createSettingSlot<LinkMode | undefined>();
const seedSlot = createSettingSlot<number>();

function resetSlotForWorkspace<T>(slot: SettingSlot<T>, epoch: number, projectId: string | null): void {
  if (slot.epoch === epoch && slot.projectId === projectId) return;
  slot.epoch = epoch;
  slot.projectId = projectId;
  slot.seq = 0;
  slot.appliedSeq = 0;
  slot.inFlight = 0;
  slot.activeSeqs.clear();
  slot.baseline = null;
}

function hasNewerPendingOrApplied<T>(slot: SettingSlot<T>, seq: number): boolean {
  if (slot.appliedSeq > seq) return true;
  for (const active of slot.activeSeqs) {
    if (active > seq) return true;
  }
  return false;
}

function cloneStageStatuses(
  statuses: Record<PipelineStage, StageStatusRecord>,
): Record<PipelineStage, StageStatusRecord> {
  return {
    projects: { ...statuses.projects },
    ingest: { ...statuses.ingest },
    matching: { ...statuses.matching },
    review: { ...statuses.review },
    outputs: { ...statuses.outputs },
  };
}

function markDownstreamStagesStale(reason: string): void {
  for (const st of DOWNSTREAM_STAGES) {
    if (useUIStore.getState().isStageUnlocked(st)) {
      useUIStore.getState().setStageStatus(st, 'stale', reason);
    }
  }
}

function restoreDownstreamStages(saved: Record<PipelineStage, StageStatusRecord>): void {
  for (const st of DOWNSTREAM_STAGES) {
    useUIStore.getState().setStageStatus(st, saved[st].status, saved[st].reason, saved[st].origin);
  }
}

interface PersistSettingConfig<T> {
  slot: SettingSlot<T>;
  client: ApiClient | null;
  queryClient: QueryClient | null | undefined;
  currentValue: T;
  hasCurrentValue: boolean;
  nextValue: T;
  staleReason: string;
  body: Record<string, unknown>;
  buildPatch: (val: T) => Partial<ProjectMetadata>;
  invalidate: (qc: QueryClient) => void;
  successMessage: string;
  errorLabel: string;
}

async function persistWorkspaceSetting<T>(cfg: PersistSettingConfig<T>): Promise<void> {
  const { slot, client, nextValue, currentValue } = cfg;
  if (nextValue === currentValue) return;
  const s = useUIStore.getState();
  const reqProject = s.selectedProject;
  const reqEpoch = getProjectStateEpoch();
  resetSlotForWorkspace(slot, reqEpoch, reqProject);

  if (!client) {
    slot.seq += 1;
    slot.appliedSeq = slot.seq;
    slot.inFlight = 0;
    slot.activeSeqs.clear();
    slot.baseline = null;
    s.updateProjectMetadata(cfg.buildPatch(nextValue));
    markDownstreamStagesStale(cfg.staleReason);
    return;
  }

  if (slot.inFlight === 0 || !slot.baseline) {
    slot.baseline = {
      value: currentValue,
      hasValue: cfg.hasCurrentValue,
      stageStatuses: cloneStageStatuses(s.stageStatuses),
    };
  }
  const initialAppliedSeq = slot.appliedSeq;
  const seq = ++slot.seq;
  slot.inFlight += 1;
  slot.activeSeqs.add(seq);

  s.updateProjectMetadata(cfg.buildPatch(nextValue));
  markDownstreamStagesStale(cfg.staleReason);
  const optimisticStatuses = cloneStageStatuses(useUIStore.getState().stageStatuses);

  const isSameWorkspace = (): boolean =>
    getProjectStateEpoch() === reqEpoch &&
    useUIStore.getState().selectedProject === reqProject &&
    slot.epoch === reqEpoch &&
    slot.projectId === reqProject;
  const qc = resolveQueryClient(cfg.queryClient);

  try {
    await updateProjectSettingsApiV1ProjectsSettingsPut(cfg.body, { client });
    if (!isSameWorkspace()) return;
    slot.activeSeqs.delete(seq);
    slot.inFlight = slot.activeSeqs.size;
    if (seq > slot.appliedSeq) {
      const isLatestOutcome = !hasNewerPendingOrApplied(slot, seq);
      slot.appliedSeq = seq;
      if (isLatestOutcome && seq !== slot.seq) {
        useUIStore.getState().updateProjectMetadata(cfg.buildPatch(nextValue));
        markDownstreamStagesStale(cfg.staleReason);
      }
      slot.baseline = {
        value: nextValue,
        hasValue: true,
        stageStatuses: isLatestOutcome
          ? cloneStageStatuses(useUIStore.getState().stageStatuses)
          : optimisticStatuses,
      };
      if (isLatestOutcome) {
        if (qc) cfg.invalidate(qc);
        if (seq === slot.seq) showToast.success(cfg.successMessage);
      }
    }
    if (slot.inFlight === 0) slot.baseline = null;
  } catch (err: unknown) {
    if (!isSameWorkspace()) return;
    slot.activeSeqs.delete(seq);
    slot.inFlight = slot.activeSeqs.size;
    if (!hasNewerPendingOrApplied(slot, seq)) {
      const base = slot.baseline;
      if (base) {
        if (base.hasValue) {
          useUIStore.getState().updateProjectMetadata(cfg.buildPatch(base.value));
        }
        restoreDownstreamStages(base.stageStatuses);
        if (qc && slot.appliedSeq > initialAppliedSeq) cfg.invalidate(qc);
      }
      showToast.problem(`Failed to update ${cfg.errorLabel}`, err);
    }
    if (slot.inFlight === 0) slot.baseline = null;
  }
}

export async function persistLinkModeChange(
  client: ApiClient | null,
  newMode: LinkMode,
  queryClient?: QueryClient | null,
): Promise<void> {
  const prevMode = useUIStore.getState().projectMetadata?.linkMode;
  await persistWorkspaceSetting<LinkMode | undefined>({
    slot: linkModeSlot,
    client,
    queryClient,
    currentValue: prevMode,
    hasCurrentValue: prevMode !== undefined,
    nextValue: newMode,
    staleReason: `Link mode changed to ${newMode}`,
    body: { link_mode: newMode },
    buildPatch: (val) => (val !== undefined ? { linkMode: val } : {}),
    invalidate: (qc) => {
      void qc.invalidateQueries({ queryKey: queryKeys.projects.config() });
      invalidateMatchingCaches(qc);
    },
    successMessage: `Link mode updated to ${newMode}.`,
    errorLabel: 'link mode',
  });
}

export async function persistSeedChange(
  client: ApiClient | null,
  newSeed: number,
  queryClient?: QueryClient | null,
): Promise<void> {
  const cleanSeed = clampSeed(newSeed);
  const prevSeed = useUIStore.getState().projectMetadata?.seed ?? 42;
  await persistWorkspaceSetting<number>({
    slot: seedSlot,
    client,
    queryClient,
    currentValue: prevSeed,
    hasCurrentValue: true,
    nextValue: cleanSeed,
    staleReason: `Random seed changed to ${String(cleanSeed)}`,
    body: { seed: cleanSeed },
    buildPatch: (val) => ({ seed: val }),
    invalidate: (qc) => {
      for (const key of [
        queryKeys.projects.config(),
        queryKeys.charts.all,
        queryKeys.profile.all,
        queryKeys.outputs.all,
        queryKeys.dashboard.all,
      ]) {
        void qc.invalidateQueries({ queryKey: key });
      }
    },
    successMessage: `Random seed updated to ${String(cleanSeed)}.`,
    errorLabel: 'random seed',
  });
}
