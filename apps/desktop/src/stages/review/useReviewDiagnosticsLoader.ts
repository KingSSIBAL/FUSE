import { useEffect, useMemo, useState, type MutableRefObject } from 'react';
import type { QueryClient } from '@tanstack/react-query';
import { unwrap, type ApiClient } from '@/api/client';
import {
  getProjectConfigApiV1ProjectsConfigGet,
  listModelsApiV1TrainingModelsGet,
  previewScoredPairsApiV1PredictPairsGet,
} from '@/api/generated/endpoints';
import type {
  ModelVersionSummary,
  PairsPreviewResponse,
  ProjectConfigDetailResponse,
  ScoredPairPreviewItem,
} from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import {
  findActiveModelVersion,
  findPairProbabilityFromPreview,
  parseBayesFactorMonotonicity,
  parseBetaCalibrationStatus,
  parseCleanlabExcludedCount,
  parseLttThresholds,
  parseScorePairProbability,
} from '@/features/review/reviewDiagnostics';
import type { CandidatePair } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { extractModelRows } from './reviewSessionHelpers';

export function useReviewDiagnosticsLoader(p: {
  client: ApiClient | null;
  qc: QueryClient | undefined;
  currentProjectId: string | null;
  refreshKey: number;
  activeModelVer: string | undefined;
  modelOutVersion: string | null | undefined;
  scoresVisible: boolean;
  isBlindLocked: boolean;
  totalPairs: number;
  activePair: CandidatePair | null;
  applyBetaInPreview: boolean;
  mountedRef: MutableRefObject<boolean>;
  seqRef: MutableRefObject<number>;
}) {
  const {
    client,
    qc,
    currentProjectId,
    refreshKey,
    activeModelVer,
    modelOutVersion,
    scoresVisible,
    isBlindLocked,
    totalPairs,
    activePair,
    applyBetaInPreview,
    mountedRef,
    seqRef,
  } = p;

  const [modelsList, setModelsList] = useState<ModelVersionSummary[]>([]);
  const [projectConfig, setProjectConfig] = useState<ProjectConfigDetailResponse | null>(null);
  const [previewPairs, setPreviewPairs] = useState<ScoredPairPreviewItem[]>([]);
  const [previewLoadedKey, setPreviewLoadedKey] = useState<string | null>(null);
  const [fallbackPairProb, setFallbackPairProb] = useState<number | null>(null);

  useEffect(() => {
    setModelsList([]);
    setProjectConfig(null);
    setPreviewPairs([]);
    setPreviewLoadedKey(null);
    setFallbackPairProb(null);
  }, [currentProjectId]);

  useEffect(() => {
    if (!client) return;
    let cancelled = false;
    const guard = seqRef.current;
    const reqProj = currentProjectId;
    const stale = () =>
      cancelled ||
      !mountedRef.current ||
      guard !== seqRef.current ||
      useUIStore.getState().currentProjectId !== reqProj;
    const mFn = () => listModelsApiV1TrainingModelsGet(undefined, { client }).then(unwrap);
    const cFn = () => getProjectConfigApiV1ProjectsConfigGet({ client }).then(unwrap);
    void Promise.resolve(
      qc
        ? qc.fetchQuery({ queryKey: [...queryKeys.training.models(), reqProj] as const, queryFn: mFn, staleTime: 0 })
        : mFn(),
    )
      .then((res) => {
        if (!stale()) setModelsList(extractModelRows(res));
      })
      .catch(() => {});
    void Promise.resolve(
      qc
        ? qc.fetchQuery({
            queryKey: [...queryKeys.projects.config(reqProj ?? undefined)] as const,
            queryFn: cFn,
            staleTime: 0,
          })
        : cFn(),
    )
      .then((cfg) => {
        if (!stale() && cfg) setProjectConfig(cfg);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [client, qc, currentProjectId, refreshKey, modelOutVersion, mountedRef, seqRef]);

  const activeModel = useMemo(
    () => findActiveModelVersion(modelsList, activeModelVer),
    [modelsList, activeModelVer],
  );
  const certifiedLtt = useMemo(
    () => parseLttThresholds({ config: projectConfig, activeModelMetrics: activeModel?.metrics }),
    [projectConfig, activeModel?.metrics],
  );
  const betaCalibration = useMemo(
    () => parseBetaCalibrationStatus(activeModel?.metrics),
    [activeModel?.metrics],
  );
  const bayesMonotonicity = useMemo(
    () => parseBayesFactorMonotonicity(activeModel?.metrics),
    [activeModel?.metrics],
  );
  const cleanlabExcludedCount = useMemo(
    () => parseCleanlabExcludedCount(activeModel?.metrics),
    [activeModel?.metrics],
  );

  const curPreviewKey = `${currentProjectId ?? ''}|${activeModelVer ?? 'active'}|${applyBetaInPreview ? 'beta' : 'raw'}|${refreshKey}`;

  useEffect(() => {
    if (!client || !scoresVisible || isBlindLocked || totalPairs === 0 || (!certifiedLtt && !applyBetaInPreview)) {
      setPreviewPairs([]);
      setPreviewLoadedKey(null);
      return;
    }
    let cancelled = false;
    const guard = seqRef.current;
    const reqProj = currentProjectId;
    const stale = () =>
      cancelled ||
      !mountedRef.current ||
      guard !== seqRef.current ||
      useUIStore.getState().currentProjectId !== reqProj;
    const fetchFn = async (): Promise<ScoredPairPreviewItem[]> => {
      const res = applyBetaInPreview
        ? unwrap(
            await client.requestRaw<PairsPreviewResponse>('/api/v1/predict/pairs', {
              method: 'GET',
              params: {
                limit: 200,
                ...(activeModelVer ? { model_version: activeModelVer } : {}),
                use_beta_calibration: true,
              },
            }),
          )
        : unwrap(
            await previewScoredPairsApiV1PredictPairsGet(
              { limit: 200, ...(activeModelVer ? { model_version: activeModelVer } : {}) },
              { client },
            ),
          );
      return Array.isArray(res?.rows) ? res.rows : [];
    };
    void Promise.resolve(
      qc
        ? qc.fetchQuery({
            queryKey: [
              ...queryKeys.predict.all,
              'review-pairs-preview',
              reqProj,
              activeModelVer ?? 'active',
              applyBetaInPreview ? 'beta' : 'raw',
            ] as const,
            queryFn: fetchFn,
            staleTime: 0,
          })
        : fetchFn(),
    )
      .then((rows) => {
        if (!stale()) {
          setPreviewPairs(rows);
          setPreviewLoadedKey(curPreviewKey);
        }
      })
      .catch(() => {
        if (!stale()) {
          setPreviewPairs([]);
          setPreviewLoadedKey(curPreviewKey);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [
    client,
    qc,
    scoresVisible,
    isBlindLocked,
    totalPairs,
    certifiedLtt,
    applyBetaInPreview,
    activeModelVer,
    currentProjectId,
    refreshKey,
    curPreviewKey,
    mountedRef,
    seqRef,
  ]);

  const previewPairProb = useMemo(() => {
    if (!scoresVisible || isBlindLocked || !activePair || activePair.isClusterSynthetic) return null;
    return findPairProbabilityFromPreview(previewPairs, activePair, applyBetaInPreview);
  }, [scoresVisible, isBlindLocked, activePair, previewPairs, applyBetaInPreview]);

  useEffect(() => {
    if (
      !client ||
      !scoresVisible ||
      isBlindLocked ||
      !activePair ||
      activePair.isClusterSynthetic ||
      (!certifiedLtt && !applyBetaInPreview) ||
      previewLoadedKey !== curPreviewKey ||
      previewPairProb !== null
    ) {
      setFallbackPairProb(null);
      return;
    }
    setFallbackPairProb(null);
    let cancelled = false;
    const guard = seqRef.current;
    const reqProj = currentProjectId;
    const stale = () =>
      cancelled ||
      !mountedRef.current ||
      guard !== seqRef.current ||
      useUIStore.getState().currentProjectId !== reqProj;
    const scoreFn = async (): Promise<number | null> => {
      const res = unwrap(
        await client.requestRaw<Record<string, unknown>>('/api/v1/predict/score-pair', {
          method: 'POST',
          body: JSON.stringify({
            uid_l: activePair.uid_l,
            src_l: activePair.src_l || 'default',
            uid_r: activePair.uid_r,
            src_r: activePair.src_r || 'default',
            ...(activeModelVer ? { model_version: activeModelVer } : {}),
            use_beta_calibration: applyBetaInPreview,
          }),
        }),
      );
      return parseScorePairProbability(res, applyBetaInPreview);
    };
    void Promise.resolve(
      qc
        ? qc.fetchQuery({
            queryKey: [
              ...queryKeys.predict.all,
              'review-score-pair',
              reqProj,
              activeModelVer ?? 'active',
              activePair.uid_l,
              activePair.src_l ?? 'default',
              activePair.uid_r,
              activePair.src_r ?? 'default',
              applyBetaInPreview ? 'beta' : 'raw',
            ] as const,
            queryFn: scoreFn,
            staleTime: 0,
          })
        : scoreFn(),
    )
      .then((probVal) => {
        if (!stale()) setFallbackPairProb(probVal);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [
    client,
    qc,
    scoresVisible,
    isBlindLocked,
    activePair,
    certifiedLtt,
    applyBetaInPreview,
    previewPairProb,
    previewLoadedKey,
    curPreviewKey,
    activeModelVer,
    currentProjectId,
    refreshKey,
    mountedRef,
    seqRef,
  ]);

  const activePairProbability = useMemo(() => {
    if (!scoresVisible || isBlindLocked || !activePair || activePair.isClusterSynthetic) return null;
    if (previewPairProb !== null) return previewPairProb;
    if (fallbackPairProb !== null) return fallbackPairProb;
    if (typeof activePair.matchProbability === 'number' && Number.isFinite(activePair.matchProbability)) {
      return activePair.matchProbability;
    }
    if (typeof activePair.matchWeight === 'number' && Number.isFinite(activePair.matchWeight)) {
      return 1 / (1 + Math.pow(2, -activePair.matchWeight));
    }
    return null;
  }, [scoresVisible, isBlindLocked, activePair, previewPairProb, fallbackPairProb]);

  return {
    certifiedLtt,
    betaCalibration,
    bayesMonotonicity,
    cleanlabExcludedCount,
    activePairProbability,
  };
}
