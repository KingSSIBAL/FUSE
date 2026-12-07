import React, { useMemo, useState } from 'react';
import { Stack } from '@mantine/core';
import { useQuery } from '@tanstack/react-query';
import { ApiError, unwrap } from '@/api/client';
import {
  compareModelsApiV1DashboardCompareModelsGet,
  getDashboardErrorsApiV1DashboardErrorsGet,
  listModelsApiV1TrainingModelsGet,
} from '@/api/generated/endpoints';
import type { BenchmarkErrorPair, ModelVersionSummary } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { normalizeModelVer } from '@/lib/format';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { ModelErrorsDrilldownCard } from './ModelErrorsDrilldownCard';
import { ModelParamDiffCard, type ComparisonDiff, type PriorDiff } from './ModelParamDiffCard';
import type { ModelComparisonResponseParameterDiffs } from '@/api/generated/model';

function parseParameterDiffs(raw: ModelComparisonResponseParameterDiffs | undefined): {
  priorDiff: PriorDiff | undefined;
  comparisons: ComparisonDiff[];
} {
  if (!raw || typeof raw !== 'object') return { priorDiff: undefined, comparisons: [] };
  const priorRaw = raw['probability_two_random_records_match'];
  const priorDiff = priorRaw && typeof priorRaw === 'object' ? (priorRaw as PriorDiff) : undefined;
  const cmpRaw = raw['comparisons'];
  const comparisons = Array.isArray(cmpRaw) ? (cmpRaw as ComparisonDiff[]) : [];
  return { priorDiff, comparisons };
}

export function ModelDiffAndErrorsPanel({
  defaultEvalMode = 'auto',
}: {
  defaultEvalMode?: 'auto' | 'holdout' | 'training' | undefined;
} = {}): React.JSX.Element {
  const { client } = useEngine();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const activeVer = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const holdoutInProgress = useReviewStore(
    (s) => s.queueSource === 'holdout' && s.candidatePairs.length > 0 && s.labelledCount < s.candidatePairs.length,
  );

  const [verSel, setVerSel] = useState<{ proj: string | null; left: string; right: string }>({
    proj: selectedProject,
    left: '',
    right: '',
  });
  const [changedOnly, setChangedOnly] = useState(false);
  const [evalSel, setEvalSel] = useState<{
    proj: string | null;
    base: 'auto' | 'holdout' | 'training';
    mode: 'auto' | 'holdout' | 'training';
  }>({ proj: selectedProject, base: defaultEvalMode, mode: defaultEvalMode });
  const [errFilter, setErrFilter] = useState<'all' | 'false_positive' | 'false_negative'>('all');
  const [inspected, setInspected] = useState<{ proj: string | null; pair: BenchmarkErrorPair } | null>(null);
  const evalMode =
    evalSel.proj === selectedProject && evalSel.base === defaultEvalMode ? evalSel.mode : defaultEvalMode;

  const { data: modelList = [] } = useQuery({
    queryKey: [...queryKeys.training.models(), 'diff-panel', selectedProject],
    queryFn: async (): Promise<string[]> => {
      if (!client) return [];
      try {
        const res = unwrap(await listModelsApiV1TrainingModelsGet(undefined, { client }));
        const rows: ModelVersionSummary[] = Array.isArray(res) ? res : (res?.rows ?? []);
        return rows.map((r) => r.version ?? '').filter(Boolean);
      } catch {
        return [];
      }
    },
    enabled: Boolean(client),
    retry: false,
  });

  const matchedActive =
    activeVer != null ? modelList.find((v) => normalizeModelVer(v) === normalizeModelVer(activeVer)) : undefined;
  const defRight = matchedActive ?? modelList[0] ?? '';
  const defLeft = modelList.find((v) => normalizeModelVer(v) !== normalizeModelVer(defRight)) ?? defRight;
  const resolveSel = (sel: string, fb: string): string =>
    (verSel.proj === selectedProject && sel
      ? modelList.find((v) => v === sel || normalizeModelVer(v) === normalizeModelVer(sel))
      : undefined) ?? fb;
  const leftVer = resolveSel(verSel.left, defLeft);
  const rightVer = resolveSel(verSel.right, defRight);

  const { data: cmpData, error: cmpError } = useQuery({
    queryKey: [...queryKeys.dashboard.all, 'compare-models', selectedProject, leftVer, rightVer],
    queryFn: async () => {
      if (!client || !leftVer || !rightVer) return null;
      return unwrap(
        await compareModelsApiV1DashboardCompareModelsGet(
          { left_version: leftVer, right_version: rightVer },
          { client },
        ),
      );
    },
    enabled: Boolean(client) && Boolean(leftVer) && Boolean(rightVer),
    retry: false,
  });

  const { data: errData, error: errError } = useQuery({
    queryKey: [...queryKeys.dashboard.all, 'errors', selectedProject, rightVer || 'active', evalMode],
    queryFn: async () => {
      if (!client) return null;
      return unwrap(
        await getDashboardErrorsApiV1DashboardErrorsGet(
          { ...(rightVer ? { model_version: rightVer } : {}), evaluation_mode: evalMode },
          { client },
        ),
      );
    },
    enabled: Boolean(client) && !holdoutInProgress,
    retry: false,
  });

  const metricDeltas = useMemo(() => Object.entries(cmpData?.metric_deltas ?? {}), [cmpData]);
  const { priorDiff, comparisons } = useMemo(() => parseParameterDiffs(cmpData?.parameter_diffs), [cmpData]);

  const filteredErrors = useMemo(() => {
    const list = errData?.errors ?? [];
    return errFilter === 'all' ? list : list.filter((e) => e.error_type === errFilter);
  }, [errData, errFilter]);

  const blindLocked =
    holdoutInProgress || (errError instanceof ApiError && errError.problem?.code === 'HOLDOUT_BLIND_LOCKED');
  const activeInspected = !blindLocked && inspected?.proj === selectedProject ? inspected.pair : null;

  return (
    <Stack gap="md">
      <ModelParamDiffCard
        modelList={modelList}
        leftVer={leftVer}
        rightVer={rightVer}
        changedOnly={changedOnly}
        cmpError={cmpError}
        metricDeltas={metricDeltas}
        priorDiff={priorDiff}
        comparisons={comparisons}
        onSelectLeft={(v) => setVerSel({ proj: selectedProject, left: v, right: rightVer })}
        onSelectRight={(v) => setVerSel({ proj: selectedProject, left: leftVer, right: v })}
        onChangedOnly={setChangedOnly}
      />
      <ModelErrorsDrilldownCard
        blindLocked={blindLocked}
        errData={errData}
        errError={errError}
        evalMode={evalMode}
        errFilter={errFilter}
        filteredErrors={filteredErrors}
        activeInspected={activeInspected}
        rightVer={rightVer}
        onEvalModeChange={(mode) => setEvalSel({ proj: selectedProject, base: defaultEvalMode, mode })}
        onErrFilterChange={setErrFilter}
        onInspectPair={(pair) => setInspected({ proj: selectedProject, pair })}
      />
    </Stack>
  );
}
