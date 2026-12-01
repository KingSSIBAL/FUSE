import React, { useState, useRef, useEffect, useCallback, useMemo, useContext } from 'react';
import { Alert, Badge, Button, Group, Paper, Stack, Tabs, Text, Title } from '@mantine/core';
import { useHotkeys } from '@mantine/hooks';
import { QueryClientContext } from '@tanstack/react-query';
import { useShallow } from 'zustand/react/shallow';
import { ArrowRight, CheckSquare, Activity, History, AlertCircle, Sparkles, Award, PlusCircle, FileUp } from 'lucide-react';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore, formatTicketRecordId, generatePairKey, isHoldoutRound, resolveRoundStabilization } from '@/state/useReviewStore';
import { useJobStore } from '@/state/useJobStore';
import { useEngine } from '@/context/EngineContext';
import { SltIframeBridge } from '@/features/review/SltIframeBridge';
import { BridgeInspectionBanner, FocusReviewSplit, FocusShortcutStrip, HoldoutRoundBanner, HoldoutSampleButton, PriorRoundsTable, ReviewActionsBar, ReviewHeaderBar, RoundSummaryCard, useRetrainRound, useReviewTicket } from '@/features/review/ReviewRoundControls';
import { AccuracyDashboard, PairwiseLabelImportModal, WaterfallChartViewer } from '@/features/dashboard/AccuracyDashboard';
import { getExistingLabel, normalizeModelVer, resumeKey, resumedIdxByRound, priorLabeledByRound, decidedIdxByRound } from './review/reviewHelpers';
import { useReviewRoundLoader } from './review/useReviewRoundLoader';
import { useReviewLabelActions } from './review/useReviewLabelActions';

export function ReviewView(): React.JSX.Element {
  const { currentTab, setActiveSubStep, isFocusMode, setFocusMode, currentProjectId, pendingAction, projMeta, outputsStatus } = useUIStore(
    useShallow((s) => ({
      currentTab: s.activeSubStep.review || 'queue', setActiveSubStep: s.setActiveSubStep, isFocusMode: s.isFocusMode, setFocusMode: s.setFocusMode,
      currentProjectId: s.currentProjectId, pendingAction: s.pendingAction, projMeta: s.projectMetadata, outputsStatus: s.stageStatuses.outputs.status,
    })),
  );
  const { activeRoundId, activeBridgeId, queueSource, candidatePairs, activePairIndex, labelledCount, hideScores, toggleHideScores } = useReviewStore(
    useShallow((s) => ({
      activeRoundId: s.activeRoundId, activeBridgeId: s.activeBridgeId, queueSource: s.queueSource, candidatePairs: s.candidatePairs,
      activePairIndex: s.activePairIndex, labelledCount: s.labelledCount, hideScores: s.hideScores, toggleHideScores: s.toggleHideScores,
    })),
  );
  const failedCount = useReviewStore((s) => Object.values(s.pendingSubmissions).filter((sub) => sub.status === 'failed').length);
  const hasPendingSubmissions = useReviewStore((s) => Object.keys(s.pendingSubmissions).length > 0);
  const lastSubmissionError = useReviewStore((s) => (s.submissionErrors.length > 0 ? (s.submissionErrors[s.submissionErrors.length - 1]?.error ?? 'Unknown') : null));

  const { client, endpoint, status: engineStatus } = useEngine(), qc = useContext(QueryClientContext), iframeRef = useRef<HTMLIFrameElement | null>(null);
  const mountedRef = useRef(true), queueSeqRef = useRef(0);
  const resumedIdxRef = useRef(resumedIdxByRound.get(resumeKey(currentProjectId, activeRoundId)) ?? 0);
  const priorLabeledRef = useRef<number | null>(priorLabeledByRound.get(resumeKey(currentProjectId, activeRoundId)) ?? null);
  const decidedIdxRef = useRef<ReadonlySet<number> | null>(decidedIdxByRound.get(resumeKey(currentProjectId, activeRoundId)) ?? null);
  const syncRoundRef = useRef<((roundId: string | null, currentIndex: number, labeledCount: number) => void) | null>(null);
  const [allCols, setAllCols] = useState<string[]>([]), [visCols, setVisCols] = useState<string[] | null>(null), [importOpen, setImportOpen] = useState(false), [importKind, setImportKind] = useState<'imported' | 'holdout'>('imported'), [dashDefaultMode, setDashDefaultMode] = useState<'auto' | 'holdout'>('auto');

  useEffect(() => {
    mountedRef.current = true;
    const unsub = useUIStore.subscribe((s, p) => { if (s.currentProjectId !== p.currentProjectId) queueSeqRef.current += 1; });
    return () => { mountedRef.current = false; queueSeqRef.current += 1; unsub(); };
  }, []);
  useEffect(() => { setAllCols([]); setVisCols(null); setImportKind('imported'); setDashDefaultMode('auto'); }, [currentProjectId]);

  const totalPairs = candidatePairs.length, activePair = totalPairs > 0 ? (candidatePairs[activePairIndex] ?? candidatePairs[0] ?? null) : null;
  const activePairKey = activePair ? generatePairKey(activePair.uid_l, activePair.uid_r, activePair.src_l, activePair.src_r) : null;
  const currentDecision = useReviewStore((s) => (!activePair ? null : (getExistingLabel(s, activePair.uid_l, activePair.uid_r, activePair.src_l, activePair.src_r)?.decision ?? null)));
  const activeNote = useReviewStore((s) => (!activePairKey || !activePair ? '' : (s.notesByPairKey[activePairKey] ?? getExistingLabel(s, activePair.uid_l, activePair.uid_r, activePair.src_l, activePair.src_r)?.note ?? '')));

  const { roundsError, setRoundsError, activeRoundData, roundsList, truthCol, triggerRefresh, selectRound, syncRoundProgress, handleStartRound, isStartingRound } = useReviewRoundLoader(client, resumedIdxRef, priorLabeledRef, decidedIdxRef);
  syncRoundRef.current = syncRoundProgress;
  const retrain = useRetrainRound(triggerRefresh);
  const isRetrainJob = useJobStore((s) => Object.values(s.jobs).some((j) => j.kind === 'retrain_round' && (j.status === 'running' || j.status === 'queued')));
  const hasInProgressHoldout = useMemo(() => roundsList.some((r) => isHoldoutRound(r) && (r.status ?? 'in_progress') === 'in_progress'), [roundsList]);
  const isHoldout = Boolean(activeRoundData?.is_holdout) || queueSource === 'holdout';
  const isBlindLocked = isHoldout || hasInProgressHoldout;
  const isBridgeMode = queueSource === 'bridge';
  const scoresVisible = !isBlindLocked && !hideScores;
  const activeModelVer = activeRoundData?.model_out_version ?? activeRoundData?.model_in_version ?? (projMeta?.activeModelVersion ? `v${String(projMeta.activeModelVersion).replace(/^v/i, '')}` : undefined);
  useEffect(() => { if (isBlindLocked && !hideScores) useReviewStore.setState({ hideScores: true }); }, [isBlindLocked, hideScores]);

  const ticketRecordId = !activePair ? null : (isBridgeMode && activePair.isClusterSynthetic ? (activePair.src_l && activePair.src_l !== 'default' ? `${activePair.src_l}:${activePair.uid_l}` : activePair.uid_l) : formatTicketRecordId(activePair));
  const { iframeUrl, nonce, error: ticketError, refreshTicket } = useReviewTicket({ recordId: ticketRecordId, modelVersion: activeModelVer, roundId: activeRoundId, queueSource: isBridgeMode ? 'bridge' : undefined, bridgeId: isBridgeMode ? activeBridgeId : undefined, scoresVisible, currentProjectId, enabled: (isFocusMode || currentTab === 'queue') && (isBridgeMode || Boolean(roundsError) || !activeRoundId || activeRoundData?.id === activeRoundId) });
  const expectedOrigin = useMemo(() => {
    const base = typeof window !== 'undefined' ? window.location.origin : 'http://localhost';
    for (const c of [endpoint?.baseUrl, iframeUrl]) { if (c) try { return new URL(c, base).origin; } catch { /* ignore */ } }
    return base;
  }, [endpoint?.baseUrl, iframeUrl]);

  const {
    handleNoteChange, advanceNext, advancePrev, persistEntry, handleIframeLabels,
    handleDecision, handleApplyModel, handleAutoLabel, tryCompleteRound, isAutoLabeling, isApplying,
  } = useReviewLabelActions({
    client, qc, engineStatus, currentProjectId, iframeRef, nonce, activePairKey,
    activeModelVer, activeRoundData, totalPairs, isBlindLocked, hideScores, triggerRefresh,
    setRoundsError, resumedIdxRef, priorLabeledRef, decidedIdxRef, syncRoundRef,
  });

  useEffect(() => () => { queueSeqRef.current += 1; }, [currentProjectId]);
  useEffect(() => {
    if (!client || useUIStore.getState().pendingAction !== 'queue') return;
    const seq = ++queueSeqRef.current, reqProject = useUIStore.getState().currentProjectId;
    useUIStore.getState().setPendingAction(null);
    void client.get<Array<{ status: string; label_set_kind?: string | null; metrics_delta?: unknown }>>('/api/v1/review/rounds').then((r) => {
      if (!mountedRef.current || seq !== queueSeqRef.current || useUIStore.getState().currentProjectId !== reqProject) return;
      if (!r.some((x) => !isHoldoutRound(x) && (x.status === 'in_progress' || x.status === 'ready_to_retrain'))) void handleStartRound();
    }).catch(() => {});
  }, [client, pendingAction, currentProjectId, handleStartRound]);

  const serverDone = activeRoundData?.labeled_count != null ? activeRoundData.labeled_count >= totalPairs : (activeRoundData?.current_index != null && activeRoundData.current_index >= totalPairs);
  const isFinished = !isBridgeMode && totalPairs > 0 && (activeRoundData?.status === 'ready_to_retrain' || activeRoundData?.status === 'completed' || serverDone || labelledCount >= totalPairs) && !hasPendingSubmissions;
  const hotkeysActive = (isFocusMode || currentTab === 'queue') && totalPairs > 0 && !isFinished && !importOpen;
  const hk = (fn: () => void) => () => { if (!hotkeysActive || useUIStore.getState().activeModal !== null) return; fn(); };
  useHotkeys([
    ['m', hk(() => handleDecision('match'))], ['y', hk(() => handleDecision('match'))], ['1', hk(() => handleDecision('match'))],
    ['n', hk(() => handleDecision('non_match'))], ['2', hk(() => handleDecision('non_match'))],
    ['u', hk(() => handleDecision('unsure'))], ['3', hk(() => handleDecision('unsure'))],
    ['ArrowRight', hk(advanceNext)], ['ArrowLeft', hk(advancePrev)], ['Backspace', hk(advancePrev)], ['mod+z', hk(advancePrev)],
    ['b', hk(() => { if (!isBlindLocked) toggleHideScores(); })],
  ]);

  const roundLabel = activeRoundData?.round_number != null ? `Round ${String(activeRoundData.round_number)}` : activeRoundId ? (/^[0-9a-f-]{20,}$/i.test(activeRoundId) ? 'Round 1' : `Round ${activeRoundId}`) : null;
  const targetRoundId = activeRoundId || activeRoundData?.id || null;
  const cleanVer = (activeModelVer ?? '1').replace(/^v/i, '') || '1';
  const isOutApplied = Boolean(activeRoundData?.model_out_version && projMeta?.isModelApplied && projMeta.activeModelVersion != null && normalizeModelVer(projMeta.activeModelVersion) === normalizeModelVer(activeRoundData.model_out_version));
  const hasFreshClusters = Boolean(isOutApplied && projMeta?.hasClusters && outputsStatus !== 'stale');
  const openHoldoutReady = (rid?: string | null) => { selectRound(rid ?? null, true); setActiveSubStep('review', 'queue'); };
  const openHoldoutImport = () => { setImportKind('holdout'); setImportOpen(true); };
  const returnToBridgeQueue = () => { setFocusMode(false); useReviewStore.getState().resetReviewStore(); useUIStore.getState().setActiveStage('outputs', 'incremental'); };
  const { prevPoolFlipRate: prevCompletedFlipRate, convergedFlipRate } = useMemo(
    () => resolveRoundStabilization(roundsList, activeRoundData?.id, activeRoundData?.pool_flip_rate, isHoldout, isBridgeMode),
    [roundsList, activeRoundData?.id, activeRoundData?.pool_flip_rate, isHoldout, isBridgeMode],
  );
  const summaryLabels = Math.max(labelledCount, activeRoundData?.labeled_count ?? 0);
  const summaryEl = (onNext: () => void) => (
    <RoundSummaryCard summary={{ roundNumber: activeRoundData?.round_number ?? 1, modelVersion: cleanVer, labelsAdded: summaryLabels, totalLabels: summaryLabels, poolPairFlips: activeRoundData?.pool_pair_flips ?? 0, poolFlipRate: activeRoundData?.pool_flip_rate ?? null, prevPoolFlipRate: prevCompletedFlipRate, thresholdWeightDrift: activeRoundData?.threshold_weight_drift ?? 0, currentF1: activeRoundData?.current_f1 ?? -1, f1Ci95: activeRoundData?.f1_ci95 ?? null, ci95: activeRoundData?.ci_95 ?? null, ...(activeRoundData?.n_per_band !== undefined ? { nPerBand: activeRoundData.n_per_band } : {}), isRetrained: Boolean(activeRoundData?.model_out_version), ...(activeRoundData?.delta_f1 !== undefined ? { deltaF1: activeRoundData.delta_f1 } : {}) }} isHoldout={isHoldout} roundId={targetRoundId} onImportAnnotations={openHoldoutImport} onRetrain={!isHoldout && targetRoundId ? () => retrain.mutate(targetRoundId) : undefined} isRetraining={retrain.isPending || retrain.isPolling || isRetrainJob} isStartingNext={isStartingRound} isApplying={isApplying} isAlreadyApplied={isOutApplied} hasFreshClusters={hasFreshClusters} onNextRound={onNext} onApplyModel={() => { void handleApplyModel(); }} onViewClusters={() => { setFocusMode(false); useUIStore.getState().setActiveStage('outputs', 'clusters'); }} onFinishReview={() => { setFocusMode(false); setDashDefaultMode(isHoldout ? 'holdout' : 'auto'); setActiveSubStep('review', 'dashboard'); }} />
  );
  const isRoundComplete = Boolean(activeRoundData) && (isFinished || activeRoundData?.status === 'finished' || activeRoundData?.status === 'ready_to_retrain' || activeRoundData?.status === 'completed' || activeRoundData?.status === 'retrained');
  const handleColumnsDiscovered = useCallback((a: string[], v: string[]) => { setAllCols(a); setVisCols((p) => (p !== null ? p.filter((c) => a.includes(c)) : v)); }, []);
  const showQueueControls = isFocusMode || currentTab === 'queue';
  const emptyQueueEl = (
    <Paper withBorder p="xl" className="text-center"><Stack align="center" gap="sm"><Title order={2} size="h3">No pairs in review queue</Title><Text size="xs" c="dimmed" maw={420}>Start a review round, generate a 4-band holdout dataset, or import external pairwise labels.</Text><Group gap="xs" justify="center" wrap="wrap"><Button size="xs" data-testid="start-review-round-btn" loading={isStartingRound} disabled={isStartingRound} leftSection={<PlusCircle size={14} />} onClick={() => { void handleStartRound(); }}>Start Review Round</Button><HoldoutSampleButton onHoldoutReady={openHoldoutReady} onError={setRoundsError} /><Button size="xs" variant="default" data-testid="import-labels-btn" leftSection={<FileUp size={14} />} onClick={() => { setImportKind('imported'); setImportOpen(true); }}>Import External Labels</Button><Button size="xs" variant="default" onClick={() => { setFocusMode(false); useUIStore.getState().setActiveStage('matching', 'predict'); }}>Go to Predict Stage</Button></Group></Stack></Paper>
  );
  const actionsEl = <ReviewActionsBar onMatch={() => handleDecision('match')} onNonMatch={() => handleDecision('non_match')} onUnsure={() => handleDecision('unsure')} onNext={advanceNext} onPrev={advancePrev} canPrev={activePairIndex > 0} canNext={activePairIndex < totalPairs - 1} currentDecision={currentDecision} disabled={Boolean(activePair?.isClusterSynthetic)} />;
  const bannersEl = (
    <>
      {isBridgeMode && <BridgeInspectionBanner bridgeId={activeBridgeId} modelVersion={activeModelVer} scoresVisible={scoresVisible} onReturn={returnToBridgeQueue} />}
      {isHoldout && targetRoundId && <HoldoutRoundBanner roundId={targetRoundId} currentIndex={activeRoundId === targetRoundId ? activePairIndex : activeRoundData?.current_index} onImportAnnotations={openHoldoutImport} onAborted={() => selectRound(null, false)} />}
    </>
  );

  const toggleCol = useCallback((c: string) => setVisCols((p) => { const cur = p ?? allCols; return cur.includes(c) ? cur.filter((x) => x !== c) : [...cur, c]; }), [allCols]);
  const headerInner = (
    <ReviewHeaderBar isFocusMode={isFocusMode} roundLabel={roundLabel} isHoldout={isHoldout} isBridgeMode={isBridgeMode} showQueueControls={showQueueControls} totalPairs={totalPairs} activePairIndex={activePairIndex} allCols={allCols} visCols={visCols} onToggleCol={toggleCol} isBlindLocked={isBlindLocked} hideScores={hideScores} onToggleScores={toggleHideScores} onToggleFocus={() => setFocusMode(!isFocusMode)} onHoldoutReady={openHoldoutReady} onError={setRoundsError} />
  );

  const alertsEl = (
    <>
      {roundsError && <Alert color="orange" icon={<AlertCircle size={16} />} role="alert">Review Rounds Error: {roundsError}</Alert>}
      {(failedCount > 0 || lastSubmissionError !== null) && (
        <Alert color="orange" icon={<AlertCircle size={16} />} role="alert"><Group justify="space-between"><Text size="xs">{failedCount > 0 ? `${failedCount.toLocaleString('en-US')} label submission(s) failed.` : `Label error: ${lastSubmissionError ?? 'Unknown'}`}</Text><Button size="xs" variant="default" onClick={() => { const roundIdAtStart = useReviewStore.getState().activeRoundId; void useReviewStore.getState().retryFailedSubmissions(persistEntry).then(() => tryCompleteRound(roundIdAtStart)); }}>Retry Failed Labels</Button></Group></Alert>
      )}
      {convergedFlipRate != null && !isFinished && (isFocusMode || currentTab !== 'rounds') && (
        <Alert color="blue" icon={<Sparkles size={16} />} role="alert"><Group justify="space-between" wrap="wrap" gap="xs"><Text size="xs"><strong>Model convergence reached:</strong> Pool flip rate is <strong>{(convergedFlipRate * 100).toFixed(2)}%</strong> (&lt; 1.0%) across 2 consecutive rounds.</Text><Group gap="xs"><Button size="xs" data-testid="apply-model-convergence-btn" loading={isApplying} disabled={isApplying} rightSection={<ArrowRight size={13} />} onClick={() => { void handleApplyModel(); }}>Apply &amp; Cluster</Button><Button size="xs" variant="default" disabled={isApplying} onClick={() => { void handleApplyModel(true); }}>Finish &amp; View Clusters</Button></Group></Group></Alert>
      )}
    </>
  );

  if (isFocusMode) {
    const blindTitle = isBlindLocked ? 'Blind holdout quarantine active' : activePair?.isClusterSynthetic ? 'Bridge cluster candidate' : 'Match scores hidden';
    const blindHint = isBlindLocked ? 'Match weights and waterfall charts stay hidden while a 4-band holdout dataset is in progress.' : activePair?.isClusterSynthetic ? 'Use the bridge resolution controls above to merge, attach, or split this record.' : 'Scores start hidden to reduce anchoring bias. Press B or toggle Blind Mode to inspect the waterfall.';
    const sltFocusEl = <SltIframeBridge className="h-full min-h-0 flex-1" ticketUrl={iframeUrl} ticketNonce={nonce} ticketError={ticketError} expectedOrigin={expectedOrigin} iframeRef={iframeRef} scoresVisible={scoresVisible} visibleColumns={visCols} activePair={activePair} onRetryTicket={() => { void refreshTicket(); }} onLabelsValidated={handleIframeLabels} onColumnsDiscovered={handleColumnsDiscovered} />;
    const wfFocusEl = scoresVisible && activePair && !activePair.isClusterSynthetic ? <WaterfallChartViewer uid_l={activePair.uid_l} uid_r={activePair.uid_r} {...(activePair.src_l ? { src_l: activePair.src_l } : {})} {...(activePair.src_r ? { src_r: activePair.src_r } : {})} height={170} /> : null;
    return (
      <div className="fixed inset-0 z-40 h-screen w-screen overflow-hidden flex flex-col bg-background">
        <div className="min-h-14 shrink-0 border-b border-border bg-card px-4 py-2 flex items-center">{headerInner}</div>
        <div className="flex-1 min-h-0 flex flex-col gap-2 px-4 py-3 overflow-hidden">
          {alertsEl}
          {bannersEl}
          {totalPairs === 0 ? <div className="flex-1 min-h-0 flex items-center justify-center">{emptyQueueEl}</div> : isFinished ? <div className="flex-1 min-h-0 overflow-y-auto">{summaryEl(() => { void handleStartRound(); })}</div> : (
            <FocusReviewSplit leftPane={sltFocusEl} waterfallSlot={wfFocusEl} blindTitle={blindTitle} blindHint={blindHint} noteValue={activeNote} noteDisabled={Boolean(activePair?.isClusterSynthetic)} onNoteChange={handleNoteChange} actionsSlot={actionsEl} />
          )}
        </div>
        <FocusShortcutStrip />
        <PairwiseLabelImportModal open={importOpen} onClose={() => setImportOpen(false)} client={client} defaultKind={isHoldout ? 'holdout' : importKind} roundId={isHoldout ? targetRoundId : null} onSuccess={triggerRefresh} />
      </div>
    );
  }

  return (
    <div className="space-y-4 flex flex-col min-h-[calc(100vh-160px)]">
      <Paper withBorder p="sm" radius="md">{headerInner}</Paper>
      {alertsEl}
      <Tabs keepMounted={false} value={currentTab} onChange={(v) => { if (v) setActiveSubStep('review', v); }}>
        <Tabs.List><Tabs.Tab value="queue" leftSection={<CheckSquare size={14} />}>Interactive Queue</Tabs.Tab><Tabs.Tab value="rounds" leftSection={<History size={14} />}>Review Rounds</Tabs.Tab><Tabs.Tab value="dashboard" leftSection={<Activity size={14} />}>Accuracy Dashboard</Tabs.Tab></Tabs.List>
        <Tabs.Panel value="queue" pt="sm">
          {totalPairs === 0 ? emptyQueueEl : isFinished ? summaryEl(() => { void handleStartRound(); }) : (
            <Stack gap="sm">
              {bannersEl}
              {activeRoundId && truthCol !== null && <Paper withBorder p="xs"><Group justify="space-between" wrap="wrap" gap="xs"><Group gap="xs"><Award size={14} /><Text size="xs">Simulate oracle clerical review from ground-truth <code>{truthCol || 'cluster'}</code>:</Text></Group><Button size="xs" variant="default" data-testid="auto-label-round-btn" loading={isAutoLabeling} disabled={isAutoLabeling} onClick={handleAutoLabel}>Auto-Label Round (Answer Key)</Button></Group></Paper>}
              <SltIframeBridge className="h-[340px]" ticketUrl={iframeUrl} ticketNonce={nonce} ticketError={ticketError} expectedOrigin={expectedOrigin} iframeRef={iframeRef} scoresVisible={scoresVisible} visibleColumns={visCols} activePair={activePair} onRetryTicket={() => { void refreshTicket(); }} onLabelsValidated={handleIframeLabels} onColumnsDiscovered={handleColumnsDiscovered} />
              {scoresVisible && activePair && !activePair.isClusterSynthetic && <Paper withBorder p="sm"><WaterfallChartViewer uid_l={activePair.uid_l} uid_r={activePair.uid_r} {...(activePair.src_l ? { src_l: activePair.src_l } : {})} {...(activePair.src_r ? { src_r: activePair.src_r } : {})} height={190} /></Paper>}
              {actionsEl}
            </Stack>
          )}
        </Tabs.Panel>
        <Tabs.Panel value="rounds" pt="sm">
          <Stack gap="md">
            {isRoundComplete ? summaryEl(() => { void handleStartRound(); setActiveSubStep('review', 'queue'); }) : !activeRoundData ? (
              <Paper withBorder p="md" radius="md"><Group justify="space-between" wrap="wrap" gap="sm"><div><Text fw={700} size="sm">{roundsList.length === 0 ? 'No Review Rounds Yet' : 'No active review round'}</Text><Text size="xs" c="dimmed">Start an active-learning review round or generate a 4-band holdout dataset.</Text></div><Group gap="xs"><HoldoutSampleButton onHoldoutReady={openHoldoutReady} onError={setRoundsError} /><Button size="xs" loading={isStartingRound} disabled={isStartingRound} leftSection={<PlusCircle size={14} />} onClick={() => { void handleStartRound(); setActiveSubStep('review', 'queue'); }}>Start Review Round</Button></Group></Group></Paper>
            ) : (
              <Paper withBorder p="md" radius="md"><Group justify="space-between" wrap="wrap" gap="sm"><div><Group gap="xs"><Text fw={700} size="sm">Review Round {activeRoundData?.round_number ?? 1} In Progress</Text><Badge size="xs" color="blue">{activeRoundData?.status ?? 'in_progress'}</Badge>{isHoldout && <Badge size="xs" color="grape" variant="light">Holdout Dataset</Badge>}</Group><Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">{totalPairs > 0 ? `${labelledCount.toLocaleString('en-US')} of ${totalPairs.toLocaleString('en-US')} pairs labeled` : 'Resume labeling in the Interactive Queue'}</Text></div><Group gap="xs"><Button size="xs" rightSection={<ArrowRight size={14} />} onClick={() => setActiveSubStep('review', 'queue')}>Resume Review Queue</Button></Group></Group></Paper>
            )}
            {roundsList.length > 0 && <PriorRoundsTable roundsList={roundsList} activeRoundId={activeRoundData?.id} onSelectRound={(id, ho) => { selectRound(id, ho); setActiveSubStep('review', 'queue'); }} onHoldoutReady={openHoldoutReady} onError={setRoundsError} />}
          </Stack>
        </Tabs.Panel>
        <Tabs.Panel value="dashboard" pt="sm"><AccuracyDashboard defaultEvalMode={dashDefaultMode} /></Tabs.Panel>
      </Tabs>
      <PairwiseLabelImportModal open={importOpen} onClose={() => setImportOpen(false)} client={client} defaultKind={isHoldout ? 'holdout' : importKind} roundId={isHoldout ? targetRoundId : null} onSuccess={triggerRefresh} />
    </div>
  );
}
