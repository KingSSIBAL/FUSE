import React from 'react';
import { Badge, Button, Group, Paper, Stack, Text } from '@mantine/core';
import { ArrowRight, Award, PlusCircle } from 'lucide-react';
import { WaterfallChartViewer } from '@/features/dashboard/AccuracyDashboard';
import { HoldoutSampleButton } from '@/features/review/HoldoutAndBridgeControls';
import { OasisMetricsReadout, RoundSamplingOptions } from '@/features/review/ReviewDiagnosticControls';
import { PriorRoundsTable } from '@/features/review/ReviewRoundControls';
import { SltIframeBridge, type SltBridgeHandle } from '@/features/review/SltIframeBridge';
import type { useReviewSession } from './useReviewRoundLoader';

export interface ReviewQueueTabPanelProps {
  session: ReturnType<typeof useReviewSession>;
  iframeRef: React.MutableRefObject<HTMLIFrameElement | null>;
  bridgeRef: React.MutableRefObject<SltBridgeHandle | null>;
  visCols: string[] | null;
  isFinished: boolean;
  emptyQueueEl: React.ReactNode;
  bannersEl: React.ReactNode;
  actionsEl: React.ReactNode;
  summaryEl: (onNext: () => void) => React.ReactNode;
  onColumnsDiscovered: (all: string[], visible: string[]) => void;
}

export function ReviewQueueTabPanel({
  session: s,
  iframeRef,
  bridgeRef,
  visCols,
  isFinished,
  emptyQueueEl,
  bannersEl,
  actionsEl,
  summaryEl,
  onColumnsDiscovered,
}: ReviewQueueTabPanelProps): React.JSX.Element {
  if (s.totalPairs === 0) return <>{emptyQueueEl}</>;
  if (isFinished) {
    return (
      <>
        {summaryEl(() => {
          void s.handleStartRound();
        })}
      </>
    );
  }
  return (
    <Stack gap="sm">
      {bannersEl}
      {s.activeRoundId && Boolean(s.truthCol) && (
        <Paper withBorder p="xs">
          <Group justify="space-between" wrap="wrap" gap="xs">
            <Group gap="xs">
              <Award size={14} />
              <Text size="xs">
                Simulate oracle clerical review from ground-truth <code>{s.truthCol}</code>:
              </Text>
            </Group>
            <Button
              size="xs"
              variant="default"
              data-testid="auto-label-round-btn"
              loading={s.isAutoLabeling}
              disabled={s.isAutoLabeling}
              onClick={s.handleAutoLabel}
            >
              Auto-Label Round (Answer Key)
            </Button>
          </Group>
        </Paper>
      )}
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
        onColumnsDiscovered={onColumnsDiscovered}
      />
      {s.scoresVisible && s.activePair && !s.activePair.isClusterSynthetic && (
        <Paper withBorder p="sm">
          <WaterfallChartViewer
            uid_l={s.activePair.uid_l}
            uid_r={s.activePair.uid_r}
            {...(s.activePair.src_l ? { src_l: s.activePair.src_l } : {})}
            {...(s.activePair.src_r ? { src_r: s.activePair.src_r } : {})}
            height={190}
          />
        </Paper>
      )}
      {actionsEl}
    </Stack>
  );
}

export interface ReviewRoundsTabPanelProps {
  session: ReturnType<typeof useReviewSession>;
  isRoundComplete: boolean;
  summaryEl: (onNext: () => void) => React.ReactNode;
  setQueueTab: () => void;
  onHoldoutReady: (rid?: string | null) => void;
}

export function ReviewRoundsTabPanel({
  session: s,
  isRoundComplete,
  summaryEl,
  setQueueTab,
  onHoldoutReady,
}: ReviewRoundsTabPanelProps): React.JSX.Element {
  return (
    <Stack gap="md">
      {isRoundComplete ? (
        summaryEl(() => {
          void s.handleStartRound();
          setQueueTab();
        })
      ) : !s.activeRoundData ? (
        <Paper withBorder p="md" radius="md">
          <Stack gap="sm">
            <Group justify="space-between" wrap="wrap" gap="sm">
              <div>
                <Text fw={700} size="sm">
                  {s.roundsList.length === 0 ? 'No Review Rounds Yet' : 'No active review round'}
                </Text>
                <Text size="xs" c="dimmed">
                  Start an active-learning review round or generate a 4-band holdout dataset.
                </Text>
              </div>
              <Group gap="xs">
                <HoldoutSampleButton onHoldoutReady={onHoldoutReady} onError={s.setRoundsError} />
                <Button
                  size="xs"
                  loading={s.isStartingRound}
                  disabled={s.isStartingRound}
                  leftSection={<PlusCircle size={14} />}
                  onClick={() => {
                    void s.handleStartRound();
                    setQueueTab();
                  }}
                >
                  Start Review Round
                </Button>
              </Group>
            </Group>
            {typeof s.setSamplingStrategy === 'function' && (
              <RoundSamplingOptions
                samplingStrategy={s.samplingStrategy ?? 'cte'}
                onSamplingStrategyChange={s.setSamplingStrategy}
                lttClericalOnly={s.lttClericalOnly ?? false}
                onLttClericalOnlyChange={s.setLttClericalOnly}
                certifiedLtt={s.certifiedLtt ?? null}
              />
            )}
          </Stack>
        </Paper>
      ) : (
        <Paper withBorder p="md" radius="md">
          <Stack gap="sm">
            <Group justify="space-between" wrap="wrap" gap="sm">
              <div>
                <Group gap="xs">
                  <Text fw={700} size="sm">
                    Review Round {s.activeRoundData?.round_number ?? 1} In Progress
                  </Text>
                  <Badge size="xs" color="blue">
                    {s.activeRoundData?.status ?? 'in_progress'}
                  </Badge>
                  {s.isHoldout && (
                    <Badge size="xs" color="grape" variant="light">
                      Holdout Dataset
                    </Badge>
                  )}
                </Group>
                <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
                  {s.totalPairs > 0
                    ? `${s.labelledCount.toLocaleString('en-US')} of ${s.totalPairs.toLocaleString('en-US')} pairs labeled`
                    : 'Resume labeling in the Interactive Queue'}
                </Text>
              </div>
              <Group gap="xs">
                <Button size="xs" rightSection={<ArrowRight size={14} />} onClick={setQueueTab}>
                  Resume Review Queue
                </Button>
              </Group>
            </Group>
            {!s.isHoldout && s.activeRoundData?.oasis_metrics && (
              <OasisMetricsReadout metrics={s.activeRoundData.oasis_metrics} />
            )}
          </Stack>
        </Paper>
      )}
      {s.roundsList.length > 0 && (
        <PriorRoundsTable
          roundsList={s.roundsList}
          activeRoundId={s.activeRoundData?.id}
          onSelectRound={(id, ho) => {
            s.selectRound(id, ho);
            setQueueTab();
          }}
          onHoldoutReady={onHoldoutReady}
          onError={s.setRoundsError}
        />
      )}
    </Stack>
  );
}
