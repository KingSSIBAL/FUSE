import React from 'react';
import { PairwiseLabelImportModal, WaterfallChartViewer } from '@/features/dashboard/AccuracyDashboard';
import { FocusReviewSplit, FocusShortcutStrip } from '@/features/review/ReviewRoundControls';
import { SltIframeBridge, type SltBridgeHandle } from '@/features/review/SltIframeBridge';
import type { ApiClient } from '@/api/client';
import type { useReviewSession } from './useReviewRoundLoader';

export interface ReviewFocusModeViewProps {
  session: ReturnType<typeof useReviewSession>;
  client: ApiClient | null;
  iframeRef: React.MutableRefObject<HTMLIFrameElement | null>;
  bridgeRef: React.MutableRefObject<SltBridgeHandle | null>;
  visCols: string[] | null;
  isFinished: boolean;
  importOpen: boolean;
  importKind: 'imported' | 'holdout';
  targetRoundId: string | null;
  headerInner: React.ReactNode;
  alertsEl: React.ReactNode;
  bannersEl: React.ReactNode;
  emptyQueueEl: React.ReactNode;
  actionsEl: React.ReactNode;
  summaryEl: (onNext: () => void) => React.ReactNode;
  onColumnsDiscovered: (all: string[], visible: string[]) => void;
  onCloseImport: () => void;
}

export function ReviewFocusModeView({
  session: s,
  client,
  iframeRef,
  bridgeRef,
  visCols,
  isFinished,
  importOpen,
  importKind,
  targetRoundId,
  headerInner,
  alertsEl,
  bannersEl,
  emptyQueueEl,
  actionsEl,
  summaryEl,
  onColumnsDiscovered,
  onCloseImport,
}: ReviewFocusModeViewProps): React.JSX.Element {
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

  const sltFocusEl = (
    <SltIframeBridge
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
      onColumnsDiscovered={onColumnsDiscovered}
    />
  );

  const wfFocusEl =
    s.scoresVisible && s.activePair && !s.activePair.isClusterSynthetic ? (
      <WaterfallChartViewer
        uid_l={s.activePair.uid_l}
        uid_r={s.activePair.uid_r}
        {...(s.activePair.src_l ? { src_l: s.activePair.src_l } : {})}
        {...(s.activePair.src_r ? { src_r: s.activePair.src_r } : {})}
        height={170}
      />
    ) : null;

  return (
    <div className="fixed inset-0 z-40 h-screen w-screen overflow-hidden flex flex-col bg-background">
      <div className="min-h-14 shrink-0 border-b border-border bg-card px-4 py-2 flex items-center">{headerInner}</div>
      <div className="flex-1 min-h-0 flex flex-col gap-2 px-4 py-3 overflow-hidden">
        {alertsEl}
        {bannersEl}
        {s.totalPairs === 0 ? (
          <div className="flex-1 min-h-0 flex items-center justify-center">{emptyQueueEl}</div>
        ) : isFinished ? (
          <div className="flex-1 min-h-0 overflow-y-auto">
            {summaryEl(() => {
              void s.handleStartRound();
            })}
          </div>
        ) : (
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
        onClose={onCloseImport}
        client={client}
        defaultKind={s.isHoldout ? 'holdout' : importKind}
        roundId={s.isHoldout ? targetRoundId : null}
        onSuccess={s.triggerRefresh}
      />
    </div>
  );
}
