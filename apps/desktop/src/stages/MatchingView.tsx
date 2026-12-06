import React, { useEffect, useRef } from 'react';
import { Activity, Cpu, Filter, GitMerge, Lock, Network, Sliders } from 'lucide-react';
import { Alert, Group, Stack, Tabs, Text, Title } from '@mantine/core';
import { useQuery } from '@tanstack/react-query';
import { unwrap } from '@/api/client';
import { getPredictStatusApiV1PredictStatusGet } from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { queryKeys } from '@/api/queryKeys';
import { useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { BlockingEditor } from '@/features/matching/BlockingEditor';
import { ComparisonBuilder } from '@/features/matching/ComparisonBuilder';
import { ModelDiffAndErrorsPanel } from '@/charts/ModelDiffAndErrorsPanel';
import { DiagnosticsChartsCard } from '@/features/matching/TrainingOptionsPanel';
import { TrainingPanel } from './matching/TrainingPanel';
import { PredictClusterSlider } from './matching/PredictClusterSlider';

const MATCHING_LOCK_TOKENS = [
  'import',
  'normalize',
  'train',
  'retrain',
  'predict',
  'score_full',
  'score_pool',
  'cluster'
] as const;

function isMatchingLockingJobKind(kind: string): boolean {
  const low = kind.trim().toLowerCase();
  return MATCHING_LOCK_TOKENS.some((t) => low === t || low.startsWith(`${t}_`));
}

export function MatchingView(): React.JSX.Element {
  const matchingSubStep = useUIStore((s) => s.activeSubStep.matching);
  const setActiveSubStep = useUIStore((s) => s.setActiveSubStep);
  const updateProjectMetadata = useUIStore((s) => s.updateProjectMetadata);
  const hasModel = useUIStore((s) => Boolean(s.projectMetadata?.hasModel));
  const metaHasPreds = useUIStore((s) => Boolean(s.projectMetadata?.hasPredictions));
  const metaHasClusters = useUIStore((s) => Boolean(s.projectMetadata?.hasClusters));
  const selectedProject = useUIStore((s) => s.selectedProject);
  const jobStatus = useJobProgressStore((s) => s.status);
  const activeJobStep = useJobProgressStore((s) => s.step);
  const activeJobKind = useJobStore((s) => {
    const id = s.activeJobId ?? s.recentJobIds[0];
    return id ? (s.jobs[id]?.kind ?? null) : null;
  });
  const lockingJob = useJobStore((s) => {
    for (const id of s.activeJobIds) {
      const j = s.jobs[id];
      if (j && (j.status === 'running' || j.status === 'queued') && isMatchingLockingJobKind(j.kind)) return j;
    }
    for (const j of Object.values(s.jobs)) {
      if ((j.status === 'running' || j.status === 'queued') && isMatchingLockingJobKind(j.kind)) return j;
    }
    return null;
  });
  const isMatchingLocked = Boolean(lockingJob);
  const { client } = useEngine();

  const { data: predictStatus } = useQuery({
    queryKey: [...queryKeys.predict.status(), selectedProject],
    queryFn: async ({ signal }) => unwrap(await getPredictStatusApiV1PredictStatusGet({
      client: client ??
        undefined,
      signal
    })),
    enabled: Boolean(client),
    retry: false,
  });
  const statusHasPreds = Boolean(
    predictStatus &&
    ((predictStatus.scored_pairs_count ??
      0) > 0 ||
      predictStatus.full_ready ||
      predictStatus.pool_ready),
  );
  const canDiagnostics = hasModel || metaHasPreds || statusHasPreds;
  const rawSub = matchingSubStep || 'blocking';
  const currentTab = rawSub === 'diagnostics' && !canDiagnostics ? 'predict' : rawSub;

  useEffect(() => {
    if (!predictStatus) return;
    const hasClusters = (predictStatus.clusters_count ?? 0) > 0;
    if ((statusHasPreds && !metaHasPreds) || (hasClusters && !metaHasClusters)) {
      updateProjectMetadata({
        ...(statusHasPreds ? { hasPredictions: true } : {}),
        ...(hasClusters ? { hasClusters: true } : {}),
      });
    }
  }, [predictStatus, metaHasPreds, metaHasClusters, statusHasPreds, updateProjectMetadata]);

  const prevStatusRef = useRef(jobStatus);

  useEffect(() => {
    const prev = prevStatusRef.current;
    prevStatusRef.current = jobStatus;
    const tag = activeJobKind || activeJobStep;
    if (prev !== 'done' &&
      jobStatus === 'done' &&
      tag &&
      !/score_pool|incremental_match|match_incremental/i.test(tag)) {
      if (/cluster|predict_full/i.test(tag)) {
        updateProjectMetadata({ hasPredictions: true, hasClusters: true });
        useUIStore.getState().setStageStatus('matching', 'done');
      } else if (/predict|score/i.test(tag)) {
        updateProjectMetadata({ hasPredictions: true });
      }
    }
  }, [jobStatus, activeJobKind, activeJobStep, updateProjectMetadata]);

  return (
    <Stack gap="md">
      <div className="pb-2 border-b border-border">
        <Group gap="xs">
          <GitMerge className="w-5 h-5 text-primary shrink-0" aria-hidden="true" />
          <Title
            order={1}
            fz={24}
            lh="32px"
            fw={600}
            className="text-foreground"
          >Matching Rules &amp; Model Training</Title>
        </Group>
        <Text size="xs" c="dimmed" mt={2}>
          Construct <GlossaryTerm term="blocking_rule">blocking rules</GlossaryTerm>, comparison levels, train Splink 5 models, and score clusters
        </Text>
      </div>
      <Tabs keepMounted={false} value={currentTab} onChange={(val) => { if (val) setActiveSubStep('matching', val); }}>
        <Tabs.List>
          <Tabs.Tab value="blocking" leftSection={<Filter size={14} aria-hidden="true" />}>Blocking Rules</Tabs.Tab>
          <Tabs.Tab
            value="comparisons"
            leftSection={<Sliders
              size={14}
              aria-hidden="true"
            />}
          >Comparison Levels</Tabs.Tab>
          <Tabs.Tab value="training" leftSection={<Cpu size={14} aria-hidden="true" />}>Training</Tabs.Tab>
          <Tabs.Tab
            value="predict"
            leftSection={<Network
              size={14}
              aria-hidden="true"
            />}
          >Predict &amp; Cluster</Tabs.Tab>
          <Tabs.Tab
            value="diagnostics"
            disabled={!canDiagnostics}
            leftSection={<Activity
              size={14}
              aria-hidden="true"
            />}
          >
            {canDiagnostics ? 'Diagnostics' : 'Diagnostics (Train or Predict first)'}
          </Tabs.Tab>
        </Tabs.List>
        {isMatchingLocked && lockingJob && currentTab !== 'diagnostics' && (
          <Alert
            color="blue"
            icon={<Lock
              size={16}
              aria-hidden="true"
            />}
            role="status"
            data-testid="config-soft-lock-banner"
            mt="sm"
          >
            <Text size="xs">Configuration is read-only while &apos;{lockingJob.kind}&apos; job is in progress. Editing resumes automatically when the job finishes.</Text>
          </Alert>
        )}
        <Tabs.Panel value="blocking" pt="sm">
          <fieldset
            disabled={isMatchingLocked}
            className="min-w-0 border-0 p-0 m-0"
          >
            <BlockingEditor disabled={isMatchingLocked} />
          </fieldset>
        </Tabs.Panel>
        <Tabs.Panel value="comparisons" pt="sm">
          <fieldset
            disabled={isMatchingLocked}
            className="min-w-0 border-0 p-0 m-0"
          >
            <ComparisonBuilder disabled={isMatchingLocked} />
          </fieldset>
        </Tabs.Panel>
        <Tabs.Panel value="training" pt="sm" keepMounted>
          <fieldset disabled={isMatchingLocked} className="min-w-0 border-0 p-0 m-0">
            <TrainingPanel
              isActive={currentTab === 'training'}
              onModelApplied={(ver) => {
                updateProjectMetadata({
                  hasModel: true,
                  activeModelVersion: ver,
                  isModelApplied: true
                });
              }}
            />
          </fieldset>
        </Tabs.Panel>
        <Tabs.Panel value="predict" pt="sm" keepMounted>
          <PredictClusterSlider
            isActive={currentTab === 'predict'}
            isLocked={isMatchingLocked}
            onRunPredict={(th) => {
              updateProjectMetadata({ hasPredictions: true, hasClusters: true, decisionThreshold: th });
              useUIStore.getState().setStageStatus('matching', 'done');
            }}
          />
        </Tabs.Panel>
        <Tabs.Panel value="diagnostics" pt="sm">
          <Stack gap="md">
            <Title order={2} className="sr-only">Model diagnostics</Title>
            <DiagnosticsChartsCard />
            <ModelDiffAndErrorsPanel />
          </Stack>
        </Tabs.Panel>
      </Tabs>
    </Stack>
  );
}
