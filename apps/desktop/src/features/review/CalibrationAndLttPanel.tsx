import React, { useCallback, useContext, useMemo, useRef, useState } from 'react';
import { Stack } from '@mantine/core';
import { QueryClientContext, useQuery } from '@tanstack/react-query';
import { unwrap } from '@/api/client';
import {
  calibrateBetaApiV1ReviewCalibrateBetaPost,
  certifyLttThresholdsEndpointApiV1ReviewLttThresholdsPost,
  getLabelNoiseApiV1ReviewLabelNoiseGet,
  getProjectConfigApiV1ProjectsConfigGet,
  listModelsApiV1TrainingModelsGet,
} from '@/api/generated/endpoints';
import type {
  BetaCalibrationResponse,
  LabelNoiseResponse,
  LttThresholdsResponse,
  ModelVersionSummary,
  PagedResponseModelVersionSummary,
} from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { showToast } from '@/lib/toast';
import { useUIStore } from '@/state/useUIStore';
import { BetaCalibrationSection } from './BetaCalibrationSection';
import { LabelNoiseSection } from './LabelNoiseSection';
import { LttThresholdsSection } from './LttThresholdsSection';
import { BayesMonotonicityAlert } from './ReviewDiagnosticControls';
import {
  findActiveModelVersion,
  parseBayesFactorMonotonicity,
  parseBetaCalibrationStatus,
  parseCleanlabExcludedCount,
  parseLttThresholds,
} from './reviewDiagnostics';

export function CalibrationAndLttPanel({
  onDiagnosticsUpdated,
}: {
  onDiagnosticsUpdated?: (() => void) | undefined;
} = {}): React.JSX.Element {
  const { client } = useEngine();
  const qc = useContext(QueryClientContext);
  const currentProjectId = useUIStore((s) => s.currentProjectId);
  const activeVerNum = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const [noiseData, setNoiseData] = useState<LabelNoiseResponse | null>(null);
  const [suspectedOnly, setSuspectedOnly] = useState(true);
  const [noiseLoading, setNoiseLoading] = useState(false);

  const [maxEta, setMaxEta] = useState<number>(0.3);
  const [excludeSuspected, setExcludeSuspected] = useState(false);
  const [betaData, setBetaData] = useState<BetaCalibrationResponse | null>(null);
  const [betaLoading, setBetaLoading] = useState(false);

  const [alphaFdr, setAlphaFdr] = useState<number>(0.05);
  const [alphaFnr, setAlphaFnr] = useState<number>(0.05);
  const [delta, setDelta] = useState<number>(0.05);
  const [gridSteps, setGridSteps] = useState<number>(100);
  const [useBeta, setUseBeta] = useState(true);
  const [lttData, setLttData] = useState<LttThresholdsResponse | null>(null);
  const [lttLoading, setLttLoading] = useState(false);

  const noiseSeqRef = useRef(0);
  const betaSeqRef = useRef(0);
  const lttSeqRef = useRef(0);

  const { captureGuard } = useProjectGuard(() => {
    noiseSeqRef.current += 1;
    betaSeqRef.current += 1;
    lttSeqRef.current += 1;
    setNoiseData(null);
    setBetaData(null);
    setLttData(null);
    setNoiseLoading(false);
    setBetaLoading(false);
    setLttLoading(false);
  });

  const handleScanNoise = useCallback(async () => {
    if (!client) return;
    const isProjectStale = captureGuard();
    const seq = ++noiseSeqRef.current;
    const isStale = () => isProjectStale() || seq !== noiseSeqRef.current;
    setNoiseLoading(true);
    try {
      const data = unwrap(await getLabelNoiseApiV1ReviewLabelNoiseGet(undefined, { client }));
      if (isStale()) return;
      setNoiseData(data);
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Failed to scan label noise', e);
    } finally {
      if (!isStale()) setNoiseLoading(false);
    }
  }, [captureGuard, client]);

  const handleFitBeta = useCallback(async () => {
    if (!client) return;
    const isProjectStale = captureGuard();
    const seq = ++betaSeqRef.current;
    const isStale = () => isProjectStale() || seq !== betaSeqRef.current;
    setBetaLoading(true);
    try {
      const data = unwrap(
        await calibrateBetaApiV1ReviewCalibrateBetaPost(
          { max_eta: maxEta, exclude_suspected_mislabels: excludeSuspected },
          { client },
        ),
      );
      if (isStale()) return;
      setBetaData(data);
      void qc?.invalidateQueries({ queryKey: queryKeys.training.models() });
      onDiagnosticsUpdated?.();
      showToast.success('Noise-aware Beta calibration updated.');
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Beta calibration failed', e);
    } finally {
      if (!isStale()) setBetaLoading(false);
    }
  }, [captureGuard, client, excludeSuspected, maxEta, onDiagnosticsUpdated, qc]);

  const handleCertifyLtt = useCallback(async () => {
    if (!client) return;
    const isProjectStale = captureGuard();
    const seq = ++lttSeqRef.current;
    const isStale = () => isProjectStale() || seq !== lttSeqRef.current;
    setLttLoading(true);
    try {
      const data = unwrap(
        await certifyLttThresholdsEndpointApiV1ReviewLttThresholdsPost(
          {
            alpha_fdr: alphaFdr,
            alpha_fnr: alphaFnr,
            delta,
            grid_steps: gridSteps,
            use_beta_calibration: useBeta,
          },
          { client },
        ),
      );
      if (isStale()) return;
      setLttData(data);
      if (data.certified) {
        void qc?.invalidateQueries({ queryKey: queryKeys.training.models() });
        void qc?.invalidateQueries({ queryKey: queryKeys.projects.config(currentProjectId ?? undefined) });
        onDiagnosticsUpdated?.();
        showToast.success('Certified 3-zone LTT thresholds persisted.');
      }
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('LTT threshold certification failed', e);
    } finally {
      if (!isStale()) setLttLoading(false);
    }
  }, [alphaFdr, alphaFnr, captureGuard, client, currentProjectId, delta, gridSteps, onDiagnosticsUpdated, qc, useBeta]);

  const { data: modelsRes } = useQuery<PagedResponseModelVersionSummary | ModelVersionSummary[] | null>({
    queryKey: [...queryKeys.training.models(), currentProjectId ?? 'none'],
    queryFn: async () => {
      if (!client) return null;
      return unwrap(await listModelsApiV1TrainingModelsGet(undefined, { client }));
    },
    enabled: Boolean(client),
  });

  const { data: projectCfg } = useQuery({
    queryKey: queryKeys.projects.config(currentProjectId ?? undefined),
    queryFn: async () => (client ? unwrap(await getProjectConfigApiV1ProjectsConfigGet({ client })) : null),
    enabled: Boolean(client),
  });

  const modelRows = useMemo(() => {
    if (!modelsRes) return [];
    if (Array.isArray(modelsRes)) return modelsRes;
    if (Array.isArray(modelsRes.rows)) return modelsRes.rows;
    const items = (modelsRes as { items?: unknown }).items;
    return Array.isArray(items) ? (items as ModelVersionSummary[]) : [];
  }, [modelsRes]);

  const activeModel = useMemo(
    () =>
      findActiveModelVersion(
        modelRows,
        activeVerNum != null ? `v${String(activeVerNum)}` : undefined,
      ),
    [modelRows, activeVerNum],
  );
  const persistedBeta = useMemo(() => parseBetaCalibrationStatus(activeModel?.metrics), [activeModel?.metrics]);
  const persistedLtt = useMemo(
    () => parseLttThresholds({ config: projectCfg, activeModelMetrics: activeModel?.metrics, sessionLtt: lttData }),
    [projectCfg, activeModel?.metrics, lttData],
  );
  const bayesMonotonicity = useMemo(
    () => parseBayesFactorMonotonicity(activeModel?.metrics),
    [activeModel?.metrics],
  );
  const cleanlabExcludedCount = useMemo(
    () => parseCleanlabExcludedCount(activeModel?.metrics),
    [activeModel?.metrics],
  );

  const visibleNoiseItems = (noiseData?.items ?? []).filter((it) => !suspectedOnly || Boolean(it.suspected_mislabel));

  return (
    <Stack gap="md" data-testid="calibration-ltt-panel">
      <BayesMonotonicityAlert monotonicity={bayesMonotonicity} />
      <LabelNoiseSection
        noiseData={noiseData}
        visibleNoiseItems={visibleNoiseItems}
        suspectedOnly={suspectedOnly}
        cleanlabExcludedCount={cleanlabExcludedCount}
        loading={noiseLoading}
        disabled={!client}
        onSuspectedOnlyChange={setSuspectedOnly}
        onScanNoise={() => void handleScanNoise()}
      />
      <BetaCalibrationSection
        betaData={betaData}
        persistedBeta={persistedBeta}
        maxEta={maxEta}
        excludeSuspected={excludeSuspected}
        loading={betaLoading}
        disabled={!client}
        onMaxEtaChange={setMaxEta}
        onExcludeSuspectedChange={setExcludeSuspected}
        onFitBeta={() => void handleFitBeta()}
      />
      <LttThresholdsSection
        lttData={lttData}
        persistedLtt={persistedLtt}
        alphaFdr={alphaFdr}
        alphaFnr={alphaFnr}
        delta={delta}
        gridSteps={gridSteps}
        useBeta={useBeta}
        loading={lttLoading}
        disabled={!client}
        onAlphaFdrChange={setAlphaFdr}
        onAlphaFnrChange={setAlphaFnr}
        onDeltaChange={setDelta}
        onGridStepsChange={setGridSteps}
        onUseBetaChange={setUseBeta}
        onCertifyLtt={() => void handleCertifyLtt()}
      />
    </Stack>
  );
}
