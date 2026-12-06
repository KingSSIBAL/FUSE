import { useCallback, useEffect, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { open } from '@tauri-apps/plugin-dialog';
import { unwrap, type ApiClient } from '@/api/client';
import {
  getPredictStatusApiV1PredictStatusGet,
  getProjectConfigApiV1ProjectsConfigGet,
  getProjectStagesApiV1ProjectsStagesGet,
  getProjectStatusApiV1ProjectsStatusGet,
  listRecentProjectsApiV1ProjectsGet,
  loadProjectDatasetApiV1ProjectsDatasetsDatasetIdLoadPost,
  openProjectApiV1ProjectsOpenPost,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { syncActiveModelMetadata } from '@/hooks/useJobEventSync';
import { asStr } from '@/lib/format';
import { showToast } from '@/lib/toast';
import { getProjectStateEpoch, useUIStore, type ProjectMetadata } from '@/state/useUIStore';
import {
  activateWorkspace,
  buildOpenedProjectMetadata,
  mapRecentProjectCard,
  readOptionalProp,
  STAGE_MAP,
  syncReviewer,
  type ProjectCardItem,
  type SplinkPreset,
} from './projectHelpers';

export function useProjectsLoader(client: ApiClient | null) {
  const queryClient = useQueryClient();
  const [loadingPresetId, setLoadingPresetId] = useState<string | null>(null);
  const [isOpeningProject, setIsOpeningProject] = useState(false);
  const openingRef = useRef(false);
  const openSeqRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      openingRef.current = false;
      openSeqRef.current += 1;
    };
  }, []);

  const { data: projectsList = [], isLoading, isError, error, refetch, isRefetching } = useQuery<ProjectCardItem[]>({
    queryKey: queryKeys.projects.list(),
    enabled: Boolean(client),
    queryFn: async () =>
      !client ? [] : unwrap(await listRecentProjectsApiV1ProjectsGet({ client })).map(mapRecentProjectCard),
  });

  const handleLoadPreset = useCallback(
    async (preset: SplinkPreset, onSuccess?: () => void) => {
      if (openingRef.current) return;
      if (!client) {
        showToast.error('Engine client not connected. Cannot load preset.');
        return;
      }
      openingRef.current = true;
      const seq = ++openSeqRef.current;
      const isStale = () => !mountedRef.current || openSeqRef.current !== seq;
      setLoadingPresetId(preset.id);
      setIsOpeningProject(true);
      try {
        const res = unwrap(
          await loadProjectDatasetApiV1ProjectsDatasetsDatasetIdLoadPost(
            preset.id,
            undefined,
            { create_or_switch: true },
            { client },
          ),
        );
        if (isStale()) return;
        const path =
          asStr(res?.path) || asStr(readOptionalProp(res, 'project_path')) || `projects/preset_${preset.id}`;
        const meta: ProjectMetadata = {
          id: path,
          name: preset.id,
          path,
          linkMode: preset.linkMode,
          seed: 42,
          activeModelVersion: null,
          isModelApplied: false,
          hasSources: true,
          isProfiled: !res?.profile_job_ids?.length,
          isNormalized: true,
          hasModel: false,
          hasPredictions: false,
          hasClusters: false,
          labelCount: 0,
          totalRows: preset.rows,
        };
        activateWorkspace(queryClient, meta, 'profile');
        showToast.success(`Loaded Splink 5 preset "${preset.id}" (${preset.rows.toLocaleString()} rows).`);
        onSuccess?.();
      } catch (err: unknown) {
        if (!isStale()) showToast.problem('Failed to load preset', err);
      } finally {
        if (openSeqRef.current === seq) {
          openingRef.current = false;
          if (mountedRef.current) {
            setLoadingPresetId(null);
            setIsOpeningProject(false);
          }
        }
      }
    },
    [client, queryClient],
  );

  const handleOpenDirectory = useCallback(
    async (directPath?: string) => {
      if (openingRef.current) return;
      if (!client) {
        showToast.error('Engine client not connected.');
        return;
      }
      openingRef.current = true;
      const seq = ++openSeqRef.current;
      const isStale = () => !mountedRef.current || openSeqRef.current !== seq;
      setIsOpeningProject(true);
      try {
        let selectedPath = directPath;
        if (!selectedPath) {
          try {
            const c = await open({ directory: true, multiple: false, title: 'Open FUSE Project Directory' });
            if (typeof c === 'string' && c.trim()) selectedPath = c.trim();
          } catch {
            /* ignore */
          }
        }
        if (isStale() || !selectedPath) return;
        const res = unwrap(await openProjectApiV1ProjectsOpenPost({ path: selectedPath }, undefined, { client }));
        if (isStale()) return;
        const [cfgRes, statusRes, stagesRes, predRes] = await Promise.allSettled([
          getProjectConfigApiV1ProjectsConfigGet({ client }).then(unwrap),
          getProjectStatusApiV1ProjectsStatusGet({ client }).then(unwrap),
          getProjectStagesApiV1ProjectsStagesGet({ client }).then(unwrap),
          getPredictStatusApiV1PredictStatusGet({ client }).then(unwrap),
        ]);
        if (isStale()) return;
        const cfg = cfgRes.status === 'fulfilled' ? cfgRes.value : null;
        const st = statusRes.status === 'fulfilled' ? statusRes.value : null;
        const stg = stagesRes.status === 'fulfilled' ? stagesRes.value : null;
        const pred = predRes.status === 'fulfilled' ? predRes.value : null;
        const meta = buildOpenedProjectMetadata({ selectedPath, res, cfg, st, stages: stg?.stages, pred });
        activateWorkspace(queryClient, meta, 'sources');
        const openEpoch = getProjectStateEpoch();
        void syncActiveModelMetadata(
          client,
          () => getProjectStateEpoch() !== openEpoch || useUIStore.getState().selectedProject !== meta.id,
        );
        syncReviewer(cfg?.default_reviewer);
        for (const [k, entry] of Object.entries(stg?.stages ?? {})) {
          const feStage = STAGE_MAP[k];
          if (feStage && entry?.stale && useUIStore.getState().isStageUnlocked(feStage)) {
            useUIStore.getState().setStageStatus(feStage, 'stale', entry.reason ?? undefined);
          }
        }
        showToast.success(`Opened project "${meta.name}".`);
      } catch (err: unknown) {
        if (!isStale()) showToast.problem('Failed to open project directory', err);
      } finally {
        if (openSeqRef.current === seq) {
          openingRef.current = false;
          if (mountedRef.current) setIsOpeningProject(false);
        }
      }
    },
    [client, queryClient],
  );

  return {
    projectsList,
    loadingPresetId,
    isOpeningProject,
    handleLoadPreset,
    handleOpenDirectory,
    isLoading,
    isError,
    error,
    refetch,
    isRefetching,
  };
}
