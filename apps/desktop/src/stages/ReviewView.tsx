import React, { useState, useRef, useEffect, useCallback } from 'react';
import { Alert, Badge, Button, Group, Paper, Stack, Tabs, Text, Title } from '@mantine/core';
import { useHotkeys } from '@mantine/hooks';
import { useShallow } from 'zustand/react/shallow';
import {
  ArrowRight,
  CheckSquare,
  Activity,
  History,
  AlertCircle,
  Sparkles,
  Award,
  PlusCircle,
  FileUp,
  Sliders
} from 'lucide-react';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { useEngine } from '@/context/EngineContext';
import { SltIframeBridge, type SltBridgeHandle, type SltDecisionPayload } from '@/features/review/SltIframeBridge';
import {
  BridgeInspectionBanner,
  HoldoutRoundBanner,
  HoldoutSampleButton
} from '@/features/review/HoldoutAndBridgeControls';
import { CalibrationAndLttPanel } from '@/features/review/CalibrationAndLttPanel';
import {
  FocusReviewSplit,
  FocusShortcutStrip,
  PriorRoundsTable,
  ReviewActionsBar,
  ReviewHeaderBar,
  RoundSummaryCard
} from '@/features/review/ReviewRoundControls';
import {
  AccuracyDashboard,
  PairwiseLabelImportModal,
  WaterfallChartViewer
} from '@/features/dashboard/AccuracyDashboard';
import { useReviewSession } from './review/useReviewRoundLoader';

export function ReviewView(): React.JSX.Element {
  const { currentTab, setActiveSubStep, isFocusMode, setFocusMode } = useUIStore(
    useShallow((s) => ({
      currentTab: s.activeSubStep.review || 'queue', setActiveSubStep: s.setActiveSubStep,
      isFocusMode: s.isFocusMode, setFocusMode: s.setFocusMode,
    })),
  );
  const { client, endpoint, status: engineStatus } = useEngine();
  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const bridgeRef = useRef<SltBridgeHandle | null>(null);
  const [allCols, setAllCols] = useState<string[]>([]), [visCols, setVisCols] = useState<string[] | null>(null);
  const [importOpen, setImportOpen] = useState(false),
    [importKind, setImportKind] = useState<'imported' |
      'holdout'>('imported');
  const [dashDefaultMode, setDashDefaultMode] = useState<'auto' | 'holdout'>('auto');
  const handlePostDecision = useCallback(
    (payload: SltDecisionPayload) => {
      bridgeRef.current?.postDecision(payload);
    },
    []
  );

  const s = useReviewSession({
    client,
    endpoint,
    engineStatus,
    onPostDecision: handlePostDecision,
    isFocusMode,
    currentTab
  });
  useEffect(
    () => {
      setAllCols([]);
      setVisCols(null);
      setImportKind('imported');
      setDashDefaultMode('auto');
    },
    [s.currentProjectId]
  );

  const targetRoundId = s.activeRoundId || s.activeRoundData?.id || null;
  const storeQueueSource = useReviewStore((st) => st.queueSource);
  const activePairQueueSource = (s.activePair as {
    queue_source?: string |
    null
  } |
    null)?.queue_source ??
    (storeQueueSource ||
      null);
  const serverDone = s.activeRoundData?.labeled_count != null
    ? s.activeRoundData.labeled_count >= s.totalPairs
    : (s.activeRoundData?.current_index != null &&
      s.activeRoundData.current_index >= s.totalPairs);
  const isFinished = !s.isBridgeMode &&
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
    if (!hotkeysActive ||
      useUIStore.getState().activeModal !== null)
      return;
    fn();
  };
  useHotkeys([
    [
      'm',
      hk(() => s.handleDecision('match'))
    ], [
      'y',
      hk(() => s.handleDecision('match'))
    ], [
      '1',
      hk(() => s.handleDecision('match'))
    ],
    ['n', hk(() => s.handleDecision('non_match'))], ['2', hk(() => s.handleDecision('non_match'))],
    ['u', hk(() => s.handleDecision('unsure'))], ['3', hk(() => s.handleDecision('unsure'))],
    [
      'ArrowRight',
      hk(s.advanceNext)
    ], [
      'ArrowLeft',
      hk(s.advancePrev)
    ], [
      'Backspace',
      hk(s.advancePrev)
    ], [
      'mod+z',
      hk(s.advancePrev)
    ],
    ['b', hk(() => { if (!s.isBlindLocked) s.toggleHideScores(); })],
    ['r', () => {
      if (canRetrainHotkey && targetRoundId && useUIStore.getState().activeModal === null) {
        s.retrain.mutate(targetRoundId);
      }
    }],
  ]);

  const roundLabel = s.activeRoundData?.round_number != null
    ? `Round ${String(s.activeRoundData.round_number)}`
    : s.activeRoundId
      ? (/^[0-9a-f-]{20,}$/i.test(s.activeRoundId)
        ? 'Round 1'
        : `Round ${s.activeRoundId}`)
      : null;
  const cleanVer = (s.activeModelVer ?? '1').replace(/^v/i, '') || '1';
  const openHoldoutReady = (rid?: string |
    null) => {
    s.selectRound(
      rid ??
      null,
      true
    );
    setActiveSubStep(
      'review',
      'queue'
    );
  };
  const openHoldoutImport = () => { setImportKind('holdout'); setImportOpen(true); };
  const returnToBridgeQueue = () => {
    setFocusMode(false);
    useReviewStore.getState().resetReviewStore();
    useUIStore.getState().setActiveStage(
      'outputs',
      'incremental'
    );
  };
  const summaryLabels = Math.max(s.labelledCount, s.activeRoundData?.labeled_count ?? 0);
  const summaryEl = (onNext: () => void) => (
    <RoundSummaryCard
      summary={{
        roundNumber: s.activeRoundData?.round_number ??
          1,
        modelVersion: cleanVer,
        labelsAdded: summaryLabels,
        totalLabels: summaryLabels,
        poolPairFlips: s.activeRoundData?.pool_pair_flips ??
          0,
        poolFlipRate: s.activeRoundData?.pool_flip_rate ??
          null,
        prevPoolFlipRate: s.prevCompletedFlipRate,
        thresholdWeightDrift: s.activeRoundData?.threshold_weight_drift ??
          0,
        currentF1: s.activeRoundData?.current_f1 ??
          -1,
        f1Ci95: s.activeRoundData?.f1_ci95 ??
          null,
        ci95: s.activeRoundData?.ci_95 ??
          null,
        ...(s.activeRoundData?.n_unsure !== undefined
          ? { nUnsure: s.activeRoundData.n_unsure }
          : {}),
        f1ManskiLower: s.activeRoundData?.f1_manski_lower ??
          null,
        f1ManskiUpper: s.activeRoundData?.f1_manski_upper ??
          null,
        precisionCi95: s.activeRoundData?.precision_ci_95 ??
          null,
        recallCi95: s.activeRoundData?.recall_ci_95 ??
          null,
        ...(s.activeRoundData?.n_per_band !== undefined
          ? { nPerBand: s.activeRoundData.n_per_band }
          : {}),
        isRetrained: Boolean(s.activeRoundData?.model_out_version),
        ...(s.activeRoundData?.delta_f1 !== undefined
          ? { deltaF1: s.activeRoundData.delta_f1 }
          : {})
      }}
      isHoldout={s.isHoldout}
      roundId={targetRoundId}
      onImportAnnotations={openHoldoutImport}
      onRetrain={!s.isHoldout &&
        targetRoundId
        ? () => s.retrain.mutate(targetRoundId)
        : undefined}
      isRetraining={s.retrain.isPending ||
        s.retrain.isPolling ||
        s.isRetrainJob}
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
        useUIStore.getState().setActiveStage(
          'outputs',
          'clusters'
        );
      }}
      onFinishReview={() => {
        setFocusMode(false);
        setDashDefaultMode(s.isHoldout
          ? 'holdout'
          : 'auto');
        setActiveSubStep(
          'review',
          'dashboard'
        );
      }}
    />
  );
  const isRoundComplete = Boolean(s.activeRoundData) &&
    (isFinished ||
      s.activeRoundData?.status === 'finished' ||
      s.activeRoundData?.status === 'ready_to_retrain' ||
      s.activeRoundData?.status === 'completed' ||
      s.activeRoundData?.status === 'retrained');
  const handleColumnsDiscovered = useCallback(
    (
      a: string[],
      v: string[]
    ) => {
      setAllCols(a);
      setVisCols((p) => (p !== null
        ? p.filter((c) => a.includes(c))
        : v));
    },
    []
  );
  const showQueueControls = isFocusMode || currentTab === 'queue';
  const emptyQueueEl = (
    <Paper
      withBorder
      p="xl"
      className="text-center"
    >
      <Stack
        align="center"
        gap="sm"
      >
        <Title
          order={2}
          size="h3"
        >No pairs in review queue</Title>
        <Text
          size="xs"
          c="dimmed"
          maw={420}
        >Start a review round, generate a 4-band holdout dataset, or import external pairwise labels.</Text>
        <Group
          gap="xs"
          justify="center"
          wrap="wrap"
        >
          <Button
            size="xs"
            data-testid="start-review-round-btn"
            loading={s.isStartingRound}
            disabled={s.isStartingRound}
            leftSection={<PlusCircle size={14} />}
            onClick={() => {
              void s.handleStartRound();
            }}
          >Start Review Round</Button>
          <HoldoutSampleButton
            onHoldoutReady={openHoldoutReady}
            onError={s.setRoundsError}
          />
          <Button
            size="xs"
            variant="default"
            data-testid="import-labels-btn"
            leftSection={<FileUp size={14} />}
            onClick={() => {
              setImportKind('imported');
              setImportOpen(true);
            }}
          >Import External Labels</Button>
          <Button
            size="xs"
            variant="default"
            onClick={() => {
              setFocusMode(false);
              useUIStore.getState().setActiveStage(
                'matching',
                'predict'
              );
            }}
          >Go to Predict Stage</Button>
        </Group>
      </Stack>
    </Paper>
  );
  const actionsEl = <ReviewActionsBar
    onMatch={() => s.handleDecision('match')}
    onNonMatch={() => s.handleDecision('non_match')}
    onUnsure={() => s.handleDecision('unsure')}
    onNext={s.advanceNext}
    onPrev={s.advancePrev}
    canPrev={s.activePairIndex > 0}
    canNext={s.activePairIndex < s.totalPairs - 1}
    currentDecision={s.currentDecision}
    disabled={Boolean(s.activePair?.isClusterSynthetic)}
  />;
  const bannersEl = (
    <>
      {s.isBridgeMode &&
        <BridgeInspectionBanner
          bridgeId={s.activeBridgeId}
          modelVersion={s.activeModelVer}
          scoresVisible={s.scoresVisible}
          onReturn={returnToBridgeQueue}
        />}
      {s.isHoldout &&
        targetRoundId &&
        <HoldoutRoundBanner
          roundId={targetRoundId}
          currentIndex={s.activeRoundId === targetRoundId
            ? s.activePairIndex
            : s.activeRoundData?.current_index}
          onImportAnnotations={openHoldoutImport}
          onAborted={() => s.selectRound(
            null,
            false
          )}
        />}
    </>
  );

  const toggleCol = useCallback(
    (c: string) => setVisCols((p) => {
      const cur = p ??
        allCols;
      return cur.includes(c)
        ? cur.filter((x) => x !== c)
        : [
          ...cur,
          c
        ];
    }),
    [allCols]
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
    />
  );

  const alertsEl = (
    <>
      {s.roundsError &&
        <Alert
          color="orange"
          icon={<AlertCircle size={16} />}
          role="alert"
        >Review Rounds Error: {s.roundsError}</Alert>}
      {(s.failedCount > 0 || s.lastSubmissionError !== null) && (
        <Alert
          color="orange"
          icon={<AlertCircle size={16} />}
          role="alert"
        >
          <Group justify="space-between">
            <Text size="xs">
              {s.failedCount > 0
                ? `${s.failedCount.toLocaleString('en-US')} label submission(s) failed.`
                : `Label error: ${s.lastSubmissionError ??
                'Unknown'}`}
            </Text>
            <Button
              size="xs"
              variant="default"
              onClick={() => {
                const roundIdAtStart = useReviewStore.getState().activeRoundId;
                void useReviewStore.getState().retryFailedSubmissions(s.persistEntry).then(() => s.tryCompleteRound(roundIdAtStart));
              }}
            >Retry Failed Labels</Button>
          </Group>
        </Alert>
      )}
      {s.convergedFlipRate != null && !isFinished && (isFocusMode || currentTab !== 'rounds') && (
        <Alert
          color="blue"
          icon={<Sparkles size={16} />}
          role="alert"
        >
          <Group
            justify="space-between"
            wrap="wrap"
            gap="xs"
          >
            <Text size="xs"><strong>Model convergence reached:</strong> Pool flip rate is <strong>{(s.convergedFlipRate * 100).toFixed(2)}%</strong> (&lt; 1.0%) across 2 consecutive rounds.</Text>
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
              >Apply &amp; Cluster</Button>
              <Button
                size="xs"
                variant="default"
                disabled={s.isApplying}
                onClick={() => {
                  void s.handleApplyModel(true);
                }}
              >Finish &amp; View Clusters</Button>
            </Group>
          </Group>
        </Alert>
      )}
    </>
  );

  if (isFocusMode) {
    const blindTitle = s.isBlindLocked
      ? 'Blind holdout quarantine active'
      : s.activePair?.isClusterSynthetic
        ? 'Bridge cluster candidate'
        : 'Match scores hidden';
    const blindHint = s.isBlindLocked
      ? 'Match weights and waterfall charts stay hidden while a 4-band holdout dataset is in progress.'
      : s.activePair?.isClusterSynthetic
        ? 'Use the bridge resolution controls above to merge, attach, or split this record.'
        : 'Scores start hidden to reduce anchoring bias. Press B or toggle Blind Mode to inspect the waterfall.';
    const sltFocusEl = <SltIframeBridge
      className="h-full min-h-0 flex-1"
      ticketUrl={s.iframeUrl}
      ticketNonce={s.nonce}
      ticketError={s.ticketError}
      expectedOrigin={s.expectedOrigin}
      iframeRef={iframeRef}
      bridgeRef={bridgeRef}
      scoresVisible={s.scoresVisible}
      visibleColumns={visCols}
      activePair={s.activePair}
      onRetryTicket={() => {
        void s.refreshTicket();
      }}
      onLabelsValidated={s.handleIframeLabels}
      onColumnsDiscovered={handleColumnsDiscovered}
    />;
    const wfFocusEl = s.scoresVisible &&
      s.activePair &&
      !s.activePair.isClusterSynthetic
      ? <WaterfallChartViewer
        uid_l={s.activePair.uid_l}
        uid_r={s.activePair.uid_r}
        {...(s.activePair.src_l
          ? { src_l: s.activePair.src_l }
          : {})}
        {...(s.activePair.src_r
          ? { src_r: s.activePair.src_r }
          : {})}
        height={170}
      />
      : null;
    return (
      <div className="fixed inset-0 z-40 h-screen w-screen overflow-hidden flex flex-col bg-background">
        <div className="min-h-14 shrink-0 border-b border-border bg-card px-4 py-2 flex items-center">
          {headerInner}
        </div>
        <div className="flex-1 min-h-0 flex flex-col gap-2 px-4 py-3 overflow-hidden">
          {alertsEl}
          {bannersEl}
          {s.totalPairs === 0 ? <div className="flex-1 min-h-0 flex items-center justify-center">
            {emptyQueueEl}
          </div> : isFinished ? <div className="flex-1 min-h-0 overflow-y-auto">
            {summaryEl(() => {
              void s.handleStartRound();
            })}
          </div> : (
            <FocusReviewSplit
              leftPane={sltFocusEl}
              waterfallSlot={wfFocusEl}
              blindTitle={blindTitle}
              blindHint={blindHint}
              noteValue={s.activeNote}
              noteDisabled={Boolean(s.activePair?.isClusterSynthetic)}
              onNoteChange={s.handleNoteChange}
              actionsSlot={actionsEl}
            />
          )}
        </div>
        <FocusShortcutStrip />
        <PairwiseLabelImportModal
          open={importOpen}
          onClose={() => setImportOpen(false)}
          client={client}
          defaultKind={s.isHoldout
            ? 'holdout'
            : importKind}
          roundId={s.isHoldout
            ? targetRoundId
            : null}
          onSuccess={s.triggerRefresh}
        />
      </div>
    );
  }

  return (
    <div className="space-y-4 flex flex-col min-h-[calc(100vh-160px)]">
      <Paper withBorder p="sm" radius="md">{headerInner}</Paper>
      {alertsEl}
      <Tabs keepMounted={false} value={currentTab} onChange={(v) => { if (v) setActiveSubStep('review', v); }}>
        <Tabs.List>
          <Tabs.Tab
            value="queue"
            leftSection={<CheckSquare size={14} />}
          >Interactive Queue</Tabs.Tab>
          <Tabs.Tab
            value="rounds"
            leftSection={<History size={14} />}
          >Review Rounds</Tabs.Tab>
          <Tabs.Tab
            value="dashboard"
            leftSection={<Activity size={14} />}
          >Accuracy Dashboard</Tabs.Tab>
          <Tabs.Tab
            value="calibration"
            leftSection={<Sliders size={14} />}
          >Calibration &amp; LTT</Tabs.Tab>
        </Tabs.List>
        <Tabs.Panel value="queue" pt="sm">
          {s.totalPairs === 0 ? emptyQueueEl : isFinished ? summaryEl(() => { void s.handleStartRound(); }) : (
            <Stack gap="sm">
              {bannersEl}
              {s.activeRoundId &&
                Boolean(s.truthCol) &&
                <Paper
                  withBorder
                  p="xs"
                >
                  <Group
                    justify="space-between"
                    wrap="wrap"
                    gap="xs"
                  >
                    <Group gap="xs">
                      <Award size={14} />
                      <Text size="xs">Simulate oracle clerical review from ground-truth <code>
                        {s.truthCol}
                      </code>:</Text>
                    </Group>
                    <Button
                      size="xs"
                      variant="default"
                      data-testid="auto-label-round-btn"
                      loading={s.isAutoLabeling}
                      disabled={s.isAutoLabeling}
                      onClick={s.handleAutoLabel}
                    >Auto-Label Round (Answer Key)</Button>
                  </Group>
                </Paper>}
              <SltIframeBridge
                className="h-[340px]"
                ticketUrl={s.iframeUrl}
                ticketNonce={s.nonce}
                ticketError={s.ticketError}
                expectedOrigin={s.expectedOrigin}
                iframeRef={iframeRef}
                bridgeRef={bridgeRef}
                scoresVisible={s.scoresVisible}
                visibleColumns={visCols}
                activePair={s.activePair}
                onRetryTicket={() => {
                  void s.refreshTicket();
                }}
                onLabelsValidated={s.handleIframeLabels}
                onColumnsDiscovered={handleColumnsDiscovered}
              />
              {s.scoresVisible &&
                s.activePair &&
                !s.activePair.isClusterSynthetic &&
                <Paper
                  withBorder
                  p="sm"
                >
                  <WaterfallChartViewer
                    uid_l={s.activePair.uid_l}
                    uid_r={s.activePair.uid_r}
                    {...(s.activePair.src_l
                      ? { src_l: s.activePair.src_l }
                      : {})}
                    {...(s.activePair.src_r
                      ? { src_r: s.activePair.src_r }
                      : {})}
                    height={190}
                  />
                </Paper>}
              {actionsEl}
            </Stack>
          )}
        </Tabs.Panel>
        <Tabs.Panel value="rounds" pt="sm">
          <Stack gap="md">
            {isRoundComplete ? summaryEl(() => {
              void s.handleStartRound();
              setActiveSubStep(
                'review',
                'queue'
              );
            }) : !s.activeRoundData ? (
              <Paper
                withBorder
                p="md"
                radius="md"
              >
                <Group
                  justify="space-between"
                  wrap="wrap"
                  gap="sm"
                >
                  <div>
                    <Text
                      fw={700}
                      size="sm"
                    >
                      {s.roundsList.length === 0
                        ? 'No Review Rounds Yet'
                        : 'No active review round'}
                    </Text>
                    <Text
                      size="xs"
                      c="dimmed"
                    >Start an active-learning review round or generate a 4-band holdout dataset.</Text>
                  </div>
                  <Group gap="xs">
                    <HoldoutSampleButton
                      onHoldoutReady={openHoldoutReady}
                      onError={s.setRoundsError}
                    />
                    <Button
                      size="xs"
                      loading={s.isStartingRound}
                      disabled={s.isStartingRound}
                      leftSection={<PlusCircle size={14} />}
                      onClick={() => {
                        void s.handleStartRound();
                        setActiveSubStep(
                          'review',
                          'queue'
                        );
                      }}
                    >Start Review Round</Button>
                  </Group>
                </Group>
              </Paper>
            ) : (
              <Paper
                withBorder
                p="md"
                radius="md"
              >
                <Group
                  justify="space-between"
                  wrap="wrap"
                  gap="sm"
                >
                  <div>
                    <Group gap="xs">
                      <Text
                        fw={700}
                        size="sm"
                      >Review Round {s.activeRoundData?.round_number ??
                        1} In Progress</Text>
                      <Badge
                        size="xs"
                        color="blue"
                      >
                        {s.activeRoundData?.status ??
                          'in_progress'}
                      </Badge>
                      {s.isHoldout &&
                        <Badge
                          size="xs"
                          color="grape"
                          variant="light"
                        >Holdout Dataset</Badge>}
                    </Group>
                    <Text
                      size="xs"
                      c="dimmed"
                      ff="monospace"
                      className="tabular-nums"
                    >
                      {s.totalPairs > 0
                        ? `${s.labelledCount.toLocaleString('en-US')} of ${s.totalPairs.toLocaleString('en-US')} pairs labeled`
                        : 'Resume labeling in the Interactive Queue'}
                    </Text>
                  </div>
                  <Group gap="xs">
                    <Button
                      size="xs"
                      rightSection={<ArrowRight size={14} />}
                      onClick={() => setActiveSubStep(
                        'review',
                        'queue'
                      )}
                    >Resume Review Queue</Button>
                  </Group>
                </Group>
              </Paper>
            )}
            {s.roundsList.length > 0 &&
              <PriorRoundsTable
                roundsList={s.roundsList}
                activeRoundId={s.activeRoundData?.id}
                onSelectRound={(
                  id,
                  ho
                ) => {
                  s.selectRound(
                    id,
                    ho
                  );
                  setActiveSubStep(
                    'review',
                    'queue'
                  );
                }}
                onHoldoutReady={openHoldoutReady}
                onError={s.setRoundsError}
              />}
          </Stack>
        </Tabs.Panel>
        <Tabs.Panel value="dashboard" pt="sm"><AccuracyDashboard defaultEvalMode={dashDefaultMode} /></Tabs.Panel>
        <Tabs.Panel value="calibration" pt="sm"><CalibrationAndLttPanel /></Tabs.Panel>
      </Tabs>
      <PairwiseLabelImportModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        client={client}
        defaultKind={s.isHoldout
          ? 'holdout'
          : importKind}
        roundId={s.isHoldout
          ? targetRoundId
          : null}
        onSuccess={s.triggerRefresh}
      />
    </div>
  );
}
