import { unwrap, waitForJob, type ApiClient } from '@/api/client';
import {
  cancelJobApiV1JobsJobIdCancelPost,
  submitClusteringApiV1PredictClusterPost,
  submitPredictApiV1PredictPost,
} from '@/api/generated/endpoints';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';

export type PredictClusterMethod = 'connected_components' | 'single_best_links' | 'correlation_clustering';
export type PredictClusterTiesMethod = 'lowest_id' | 'drop' | 'highest_weight' | 'random';

export interface RunPredictClusterParams {
  client: ApiClient;
  modelVersion: string;
  threshold: number;
  getThreshold?: (() => number) | undefined;
  skipPredict?: boolean | undefined;
  autoThreshold?: boolean | undefined;
  clusterMethod: PredictClusterMethod;
  tiesMethod?: PredictClusterTiesMethod | undefined;
  hairballNodeCutoff?: number | undefined;
  selectJobsInStore?: boolean | undefined;
  markClusterDoneInProgress?: boolean | undefined;
  isStale: () => boolean;
}

export interface RunPredictClusterResult {
  cancelled: boolean;
}

export class PredictClusterJobError extends Error {
  public readonly jobId: string | null;
  public readonly jobStatus: string | undefined;

  constructor(err: unknown, jobId: string | null) {
    super(err instanceof Error ? err.message : String(err));
    this.name = 'PredictClusterJobError';
    this.jobId = jobId;
    this.jobStatus = (err as { status?: string } | null)?.status;
  }
}

export async function runPredictAndClusterPipeline(
  params: RunPredictClusterParams,
): Promise<RunPredictClusterResult> {
  const {
    client,
    modelVersion,
    threshold,
    getThreshold,
    skipPredict = false,
    autoThreshold = false,
    clusterMethod,
    tiesMethod = 'lowest_id',
    hairballNodeCutoff = 500,
    selectJobsInStore = false,
    markClusterDoneInProgress = false,
    isStale,
  } = params;

  let activeJobId: string | null = null;
  const cancelActive = (): void => {
    if (!activeJobId) return;
    const id = activeJobId;
    activeJobId = null;
    void cancelJobApiV1JobsJobIdCancelPost(id, { client }).catch(() => { });
  };

  const runStage = async (
    submitFn: () => Promise<{ job_id: string }>,
    markDone: boolean,
  ): Promise<boolean> => {
    const res = submitFn();
    const { job_id } = await res;
    activeJobId = job_id;
    if (isStale()) {
      cancelActive();
      return false;
    }
    if (selectJobsInStore) useJobStore.getState().selectJob(job_id);
    useJobProgressStore.getState().updateProgress({ jobId: job_id, progress: 0, status: 'queued' });
    await waitForJob(client, job_id, isStale);
    if (isStale()) {
      cancelActive();
      return false;
    }
    activeJobId = null;
    if (markDone) {
      useJobProgressStore.getState().updateProgress({ jobId: job_id, progress: 1, status: 'done' });
    }
    return true;
  };

  try {
    if (!skipPredict) {
      const ok = await runStage(
        () =>
          submitPredictApiV1PredictPost(
            {
              model_version: modelVersion,
              mode: 'full',
              threshold_match_weight: getThreshold
                ? getThreshold()
                : threshold
            },
            { client },
          ).then(unwrap),
        false,
      );
      if (!ok) return { cancelled: true };
    }
    const ok = await runStage(
      () =>
        submitClusteringApiV1PredictClusterPost(
          {
            model_version: modelVersion,
            threshold_match_weight: getThreshold ? getThreshold() : threshold,
            auto_threshold: autoThreshold,
            method: clusterMethod,
            ties_method: tiesMethod,
            hairball_node_cutoff: hairballNodeCutoff,
          },
          { client },
        ).then(unwrap),
      markClusterDoneInProgress,
    );
    return { cancelled: !ok };
  } catch (err: unknown) {
    const failedJobId = activeJobId;
    cancelActive();
    if (isStale()) return { cancelled: true };
    throw new PredictClusterJobError(err, failedJobId);
  }
}
