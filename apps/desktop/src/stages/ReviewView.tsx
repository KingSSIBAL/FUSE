import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, Button, Group, Paper, Stack, Tabs, Text, Title } from '@mantine/core';
import { useHotkeys } from '@mantine/hooks';
import { useShallow } from 'zustand/react/shallow';
import {
  Activity,
  AlertCircle,
  ArrowRight,
  CheckSquare,
  FileUp,
  History,
  PlusCircle,
  Sliders,
  Sparkles,
} from 'lucide-react';
import { useEngine } from '@/context/EngineContext';
import { AccuracyDashboard, PairwiseLabelImportModal } from '@/features/dashboard/AccuracyDashboard';
import { CalibrationAndLttPanel } from '@/features/review/CalibrationAndLttPanel';
import { BayesMonotonicityAlert, RoundSamplingOptions } from '@/features/review/ReviewDiagnosticControls';
import {
  BridgeInspectionBanner,
  HoldoutRoundBanner,
  HoldoutSampleButton,
} from '@/features/review/HoldoutAndBridgeControls';
import { ReviewActionsBar, ReviewHeaderBar, RoundSummaryCard } from '@/features/review/ReviewRoundControls';
import { type SltBridgeHandle, type SltDecisionPayload } from '@/features/review/SltIframeBridge';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { ReviewFocusModeView } from './review/ReviewFocusModeView';
import { ReviewQueueTabPanel, ReviewRoundsTabPanel } from './review/ReviewQueueAndRoundsTabs';
import { useReviewSession } from './review/useReviewRoundLoader';

export function ReviewView(): React.JSX.Element {
  const { currentTab, setActiveSubStep, isFocusMode, setFocusMode } = useUIStore(
    useShallow((s) => ({
      currentTab: s.activeSubStep.review || 'queue',
      setActiveSubStep: s.setActiveSubStep,
      isFocusMode: s.isFocusMode,
      setFocusMode: s.setFocusMode,
    })),
  );
  const { client, endpoint, status: engineStatus } = useEngine();
  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const bridgeRef = useRef<SltBridgeHandle | null>(null);
  const [allCols, setAllCols] = useState<string[]>([]);
  const [visCols, setVisCols] = useState<string[] | null>(null);
  const [importOpen, setImportOpen] = useState(false);
  const [importKind, setImportKind] = useState<'imported' | 'holdout'>('imported');
  const [dashDefaultMode, setDashDefaultMode] = useState<'auto' | 'holdout'>('auto');
  const handlePostDecision = useCallback((payload: SltDecisionPayload) => {
    bridgeRef.current?.postDecision(payload);
  }, []);

  const s = useReviewSession({
    client,
    endpoint,
    engineStatus,
    onPostDecision: handlePostDecision,
    isFocusMode,
    currentTab,
  });
  useEffect(() => {
    setAllCols([]);
    setVisCols(null);
    setImportKind('imported');
    setDashDefaultMode('auto');
  }, [s.currentProjectId]);

  const targetRoundId = s.activeRoundId || s.activeRoundData?.id || null;
  const storeQueueSource = useReviewStore((st) => st.queueSource);
  const activePairQueueSource =
    (s.activePair as { queue_source?: string | null } | null)?.queue_source ?? (storeQueueSource || null);
  const serverDone =
    s.activeRoundData?.labeled_count != null
      ? s.activeRoundData.labeled_count >= s.totalPairs
      : s.activeRoundData?.current_index != null && s.activeRoundData.current_index >= s.totalPairs;
  const isFinished =
    !s.isBridgeMode &&
    s.totalPairs > 0 &&
    (s.activeRoundData?.status === 'ready_to_retrain' ||
      s.activeRoundData?.status === 'completed' ||
      serverDone ||
      s.labelledCount >= s.totalPairs) &&
    !s.hasPendingSubmissions;
  const hotkeysActive = (isFocusMode || currentTab === 'queue') && s.totalPairs > 0 && !isFinished && !importOpen;
  const canRetrainHotkey =
    (isFocusMode || currentTab === 'queue') &&
    !importOpen &&
    !s.isHoldout &&
    !s.isBridgeMode &&
    !s.hasPendingSubmissions &&
    Boolean(targetRoundId) &&
    !s.activeRoundData?.model_out_version &&
    !(s.retrain.isPending || s.retrain.isPolling || s.isRetrainJob) &&
    (isFinished || s.labelledCount > 0);
  const hk = (fn: () => void) => () => {
    if (!hotkeysActive || useUIStore.getState().activeModal !== null) return;
    fn();
  };
  useHotkeys([
    ['m', hk(() => s.handleDecision('match'))],
    ['y', hk(() => s.handleDecision('match'))],
    ['1', hk(() => s.handleDecision('match'))],
    ['n', hk(() => s.handleDecision('non_match'))],
    ['2', hk(() => s.handleDecision('non_match'))],
    ['u', hk(() => s.handleDecision('unsure'))],
    ['3', hk(() => s.handleDecision('unsure'))],
    ['ArrowRight', hk(s.advanceNext)],
    ['ArrowLeft', hk(s.advancePrev)],
    ['Backspace', hk(s.advancePrev)],
    ['mod+z', hk(s.advancePrev)],
    [
      'b',
      hk(() => {
        if (!s.isBlindLocked) s.toggleHideScores();
      }),
    ],
    [
      'r',
      () => {
        if (canRetrainHotkey && targetRoundId && useUIStore.getState().activeModal === null) {
          s.retrain.mutate(
            s.excludeSuspectedOnRetrain
              ? { roundId: targetRoundId, excludeSuspectedMislabels: true }
              : targetRoundId,
          );
        }
      },
    ],
  ]);

  const roundLabel =
    s.activeRoundData?.round_number != null
      ? `Round ${String(s.activeRoundData.round_number)}`
      : s.activeRoundId
        ? /^[0-9a-f-]{20,}$/i.test(s.activeRoundId)
          ? 'Round 1'
          : `Round ${s.activeRoundId}`
        : null;
  const cleanVer = (s.activeModelVer ?? '1').replace(/^v/i, '') || '1';
  const openHoldoutReady = (rid?: string | null) => {
    s.selectRound(rid ?? null, true);
    setActiveSubStep('review', 'queue');
  };
  const openHoldoutImport = () => {
    setImportKind('holdout');
    setImportOpen(true);
  };
  const returnToBridgeQueue = () => {
    setFocusMode(false);
    useReviewStore.getState().resetReviewStore();
    useUIStore.getState().setActiveStage('outputs', 'incremental');
  };
  const samplingOptionsEl = (
    <RoundSamplingOptions
      samplingStrategy={s.samplingStrategy}
      onSamplingStrategyChange={s.setSamplingStrategy}
      lttClericalOnly={s.lttClericalOnly}
      onLttClericalOnlyChange={s.setLttClericalOnly}
      certifiedLtt={s.certifiedLtt}
    />
  );
  const summaryLabels = Math.max(s.labelledCount, s.activeRoundData?.labeled_count ?? 0);
  const summaryEl = (onNext: () => void) => (
    <RoundSummaryCard
      summary={{
        roundNumber: s.activeRoundData?.round_number ?? 1,
        modelVersion: cleanVer,
        labelsAdded: summaryLabels,
        totalLabels: summaryLabels,
        poolPairFlips: s.activeRoundData?.pool_pair_flips ?? 0,
        poolFlipRate: s.activeRoundData?.pool_flip_rate ?? null,
        prevPoolFlipRate: s.prevCompletedFlipRate,
        thresholdWeightDrift: s.activeRoundData?.threshold_weight_drift ?? 0,
        currentF1: s.activeRoundData?.current_f1 ?? -1,
        f1Ci95: s.activeRoundData?.f1_ci95 ?? null,
        ci95: s.activeRoundData?.ci_95 ?? null,
        ...(s.activeRoundData?.n_unsure !== undefined ? { nUnsure: s.activeRoundData.n_unsure } : {}),
        f1ManskiLower: s.activeRoundData?.f1_manski_lower ?? null,
        f1ManskiUpper: s.activeRoundData?.f1_manski_upper ?? null,
        precisionCi95: s.activeRoundData?.precision_ci_95 ?? null,
        recallCi95: s.activeRoundData?.recall_ci_95 ?? null,
        ...(s.activeRoundData?.n_per_band !== undefined ? { nPerBand: s.activeRoundData.n_per_band } : {}),
        isRetrained: Boolean(s.activeRoundData?.model_out_version),
        ...(s.activeRoundData?.delta_f1 !== undefined ? { deltaF1: s.activeRoundData.delta_f1 } : {}),
        oasisMetrics: s.activeRoundData?.oasis_metrics ?? null,
        bayesMonotonicity: s.bayesMonotonicity,
        cleanlabExcludedCount: s.cleanlabExcludedCount,
      }}
      isHoldout={s.isHoldout}
      roundId={targetRoundId}
      excludeSuspectedOnRetrain={s.excludeSuspectedOnRetrain}
      onExcludeSuspectedOnRetrainChange={s.setExcludeSuspectedOnRetrain}
      roundSamplingSlot={samplingOptionsEl}
      onImportAnnotations={openHoldoutImport}
      onRetrain={
        !s.isHoldout && targetRoundId
          ? () =>
              s.retrain.mutate(
                s.excludeSuspectedOnRetrain
                  ? { roundId: targetRoundId, excludeSuspectedMislabels: true }
                  : targetRoundId,
              )
          : undefined
      }
      isRetraining={s.retrain.isPending || s.retrain.isPolling || s.isRetrainJob}
      isStartingNext={s.isStartingRound}
      isApplying={s.isApplying}
      isAlreadyApplied={s.isOutApplied}
      hasFreshClusters={s.hasFreshClusters}
      onNextRound={onNext}
      onApplyModel={() => {
        void s.handleApplyModel();
      }}
      onViewClusters={() => {
        setFocusMode(false);
        useUIStore.getState().setActiveStage('outputs', 'clusters');
      }}
      onFinishReview={() => {
        setFocusMode(false);
        setDashDefaultMode(s.isHoldout ? 'holdout' : 'auto');
        setActiveSubStep('review', 'dashboard');
      }}
    />
  );
  const isRoundComplete =
    Boolean(s.activeRoundData) &&
    (isFinished ||
      s.activeRoundData?.status === 'finished' ||
      s.activeRoundData?.status === 'ready_to_retrain' ||
      s.activeRoundData?.status === 'completed' ||
      s.activeRoundData?.status === 'retrained');
  const handleColumnsDiscovered = useCallback((a: string[], v: string[]) => {
    setAllCols(a);
    setVisCols((p) => (p !== null ? p.filter((c) => a.includes(c)) : v));
  }, []);
  const showQueueControls = isFocusMode || currentTab === 'queue';
  const emptyQueueEl = (
    <Paper withBorder p="xl" className="text-center">
      <Stack align="center" gap="sm">
        <Title order={2} size="h3">
          No pairs in review queue
        </Title>
        <Text size="xs" c="dimmed" maw={420}>
          Start a review round, generate a 4-band holdout dataset, or import external pairwise labels.
        </Text>
        {samplingOptionsEl}
        <Group gap="xs" justify="center" wrap="wrap">
          <Button
            size="xs"
            data-testid="start-review-round-btn"
            loading={s.isStartingRound}
            disabled={s.isStartingRound}
            leftSection={<PlusCircle size={14} />}
            onClick={() => {
              void s.handleStartRound();
            }}
          >
            Start Review Round
          </Button>
          <HoldoutSampleButton onHoldoutReady={openHoldoutReady} onError={s.setRoundsError} />
          <Button
            size="xs"
            variant="default"
            data-testid="import-labels-btn"
            leftSection={<FileUp size={14} />}
            onClick={() => {
              setImportKind('imported');
              setImportOpen(true);
            }}
          >
            Import External Labels
          </Button>
          <Button
            size="xs"
            variant="default"
            onClick={() => {
              setFocusMode(false);
              useUIStore.getState().setActiveStage('matching', 'predict');
            }}
          >
            Go to Predict Stage
          </Button>
        </Group>
      </Stack>
    </Paper>
  );
  const actionsEl = (
    <ReviewActionsBar
      onMatch={() => s.handleDecision('match')}
      onNonMatch={() => s.handleDecision('non_match')}
      onUnsure={() => s.handleDecision('unsure')}
      onNext={s.advanceNext}
      onPrev={s.advancePrev}
      canPrev={s.activePairIndex > 0}
      canNext={s.activePairIndex < s.totalPairs - 1}
      currentDecision={s.currentDecision}
      disabled={Boolean(s.activePair?.isClusterSynthetic)}
    />
  );
  const bannersEl = (
    <>
      {s.isBridgeMode && (
        <BridgeInspectionBanner
          bridgeId={s.activeBridgeId}
          modelVersion={s.activeModelVer}
          scoresVisible={s.scoresVisible}
          onReturn={returnToBridgeQueue}
        />
      )}
      {s.isHoldout && targetRoundId && (
        <HoldoutRoundBanner
          roundId={targetRoundId}
          currentIndex={s.activeRoundId === targetRoundId ? s.activePairIndex : s.activeRoundData?.current_index}
          onImportAnnotations={openHoldoutImport}
          onAborted={() => s.selectRound(null, false)}
        />
      )}
    </>
  );
  const toggleCol = useCallback(
    (c: string) =>
      setVisCols((p) => {
        const cur = p ?? allCols;
        return cur.includes(c) ? cur.filter((x) => x !== c) : [...cur, c];
      }),
    [allCols],
  );
  const headerInner = (
    <ReviewHeaderBar
      isFocusMode={isFocusMode}
      roundLabel={roundLabel}
      isHoldout={s.isHoldout}
      isBridgeMode={s.isBridgeMode}
      showQueueControls={showQueueControls}
      totalPairs={s.totalPairs}
      activePairIndex={s.activePairIndex}
      labelledCount={s.labelledCount}
      queueSource={activePairQueueSource}
      allCols={allCols}
      visCols={visCols}
      onToggleCol={toggleCol}
      isBlindLocked={s.isBlindLocked}
      hideScores={s.hideScores}
      onToggleScores={s.toggleHideScores}
      onToggleFocus={() => setFocusMode(!isFocusMode)}
      onHoldoutReady={openHoldoutReady}
      onError={s.setRoundsError}
      activePairProbability={s.activePairProbability}
      certifiedLtt={s.certifiedLtt}
      betaCalibration={s.betaCalibration}
      applyBetaInPreview={s.applyBetaInPreview}
      onApplyBetaInPreviewChange={s.setApplyBetaInPreview}
    />
  );
  const alertsEl = (
    <>
      {!isFinished && (isFocusMode || currentTab !== 'calibration') && (
        <BayesMonotonicityAlert monotonicity={s.bayesMonotonicity} />
      )}
      {s.roundsError && (
        <Alert color="orange" icon={<AlertCircle size={16} />} role="alert">
          Review Rounds Error: {s.roundsError}
        </Alert>
      )}
      {(s.failedCount > 0 || s.lastSubmissionError !== null) && (
        <Alert color="orange" icon={<AlertCircle size={16} />} role="alert">
          <Group justify="space-between">
            <Text size="xs">
              {s.failedCount > 0
                ? `${s.failedCount.toLocaleString('en-US')} label submission(s) failed.`
                : `Label error: ${s.lastSubmissionError ?? 'Unknown'}`}
            </Text>
            <Button
              size="xs"
              variant="default"
              onClick={() => {
                const roundIdAtStart = useReviewStore.getState().activeRoundId;
                void useReviewStore
                  .getState()
                  .retryFailedSubmissions(s.persistEntry)
                  .then(() => s.tryCompleteRound(roundIdAtStart));
              }}
            >
              Retry Failed Labels
            </Button>
          </Group>
        </Alert>
      )}
      {s.convergedFlipRate != null && !isFinished && (isFocusMode || currentTab !== 'rounds') && (
        <Alert color="blue" icon={<Sparkles size={16} />} role="alert">
          <Group justify="space-between" wrap="wrap" gap="xs">
            <Text size="xs">
              <strong>Model convergence reached:</strong> Pool flip rate is{' '}
              <strong>{(s.convergedFlipRate * 100).toFixed(2)}%</strong> (&lt; 1.0%) across 2 consecutive rounds.
            </Text>
            <Group gap="xs">
              <Button
                size="xs"
                data-testid="apply-model-convergence-btn"
                loading={s.isApplying}
                disabled={s.isApplying}
                rightSection={<ArrowRight size={13} />}
                onClick={() => {
                  void s.handleApplyModel();
                }}
              >
                Apply &amp; Cluster
              </Button>
              <Button
                size="xs"
                variant="default"
                disabled={s.isApplying}
                onClick={() => {
                  void s.handleApplyModel(true);
                }}
              >
                Finish &amp; View Clusters
              </Button>
            </Group>
          </Group>
        </Alert>
      )}
    </>
  );

  if (isFocusMode) {
    return (
      <ReviewFocusModeView
        session={s}
        client={client}
        iframeRef={iframeRef}
        bridgeRef={bridgeRef}
        visCols={visCols}
        isFinished={isFinished}
        importOpen={importOpen}
        importKind={importKind}
        targetRoundId={targetRoundId}
        headerInner={headerInner}
        alertsEl={alertsEl}
        bannersEl={bannersEl}
        emptyQueueEl={emptyQueueEl}
        actionsEl={actionsEl}
        summaryEl={summaryEl}
        onColumnsDiscovered={handleColumnsDiscovered}
        onCloseImport={() => setImportOpen(false)}
      />
    );
  }

  return (
    <div className="space-y-4 flex flex-col min-h-[calc(100vh-160px)]">
      <Paper withBorder p="sm" radius="md">
        {headerInner}
      </Paper>
      {alertsEl}
      <Tabs keepMounted={false} value={currentTab} onChange={(v) => { if (v) setActiveSubStep('review', v); }}>
        <Tabs.List>
          <Tabs.Tab value="queue" leftSection={<CheckSquare size={14} />}>
            Interactive Queue
          </Tabs.Tab>
          <Tabs.Tab value="rounds" leftSection={<History size={14} />}>
            Review Rounds
          </Tabs.Tab>
          <Tabs.Tab value="dashboard" leftSection={<Activity size={14} />}>
            Accuracy Dashboard
          </Tabs.Tab>
          <Tabs.Tab value="calibration" leftSection={<Sliders size={14} />}>
            Calibration &amp; LTT
          </Tabs.Tab>
        </Tabs.List>
        <Tabs.Panel value="queue" pt="sm">
          <ReviewQueueTabPanel
            session={s}
            iframeRef={iframeRef}
            bridgeRef={bridgeRef}
            visCols={visCols}
            isFinished={isFinished}
            emptyQueueEl={emptyQueueEl}
            bannersEl={bannersEl}
            actionsEl={actionsEl}
            summaryEl={summaryEl}
            onColumnsDiscovered={handleColumnsDiscovered}
          />
        </Tabs.Panel>
        <Tabs.Panel value="rounds" pt="sm">
          <ReviewRoundsTabPanel
            session={s}
            isRoundComplete={isRoundComplete}
            summaryEl={summaryEl}
            setQueueTab={() => setActiveSubStep('review', 'queue')}
            onHoldoutReady={openHoldoutReady}
          />
        </Tabs.Panel>
        <Tabs.Panel value="dashboard" pt="sm">
          <AccuracyDashboard defaultEvalMode={dashDefaultMode} />
        </Tabs.Panel>
        <Tabs.Panel value="calibration" pt="sm">
          <CalibrationAndLttPanel onDiagnosticsUpdated={s.triggerRefresh} />
        </Tabs.Panel>
      </Tabs>
      <PairwiseLabelImportModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        client={client}
        defaultKind={s.isHoldout ? 'holdout' : importKind}
        roundId={s.isHoldout ? targetRoundId : null}
        onSuccess={s.triggerRefresh}
      />
    </div>
  );
}
