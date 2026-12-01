import React from 'react';
import { Alert, Badge, Button, Group, Paper, SimpleGrid, Stack, Table, Text, Title, Tooltip } from '@mantine/core';
import { AlertTriangle, ArrowRight, CheckCircle2, RefreshCw, RotateCcw, Sparkles } from 'lucide-react';
import type { ReviewRoundSchema } from '@/api/client';
import { isHoldoutRound, isLowFlipRate } from '@/state/useReviewStore';
import { HoldoutSampleButton, HoldoutWorksheetControls } from './HoldoutAndBridgeControls';

export function RoundSummaryCard({
  summary,
  onRetrain,
  isRetraining = false,
  isStartingNext = false,
  isApplying = false,
  isAlreadyApplied = false,
  hasFreshClusters = false,
  isHoldout = false,
  roundId,
  onImportAnnotations,
  onNextRound,
  onApplyModel,
  onViewClusters,
  onFinishReview,
}: {
  summary: { roundNumber: number; modelVersion: string; labelsAdded: number; totalLabels: number; poolPairFlips: number; poolFlipRate: number | null; prevPoolFlipRate?: number | null | undefined; thresholdWeightDrift: number; currentF1: number; f1Ci95?: number | null | undefined; ci95?: { lower: number; upper: number } | null | undefined; nPerBand?: number | undefined; deltaF1?: number | undefined; isRetrained?: boolean | undefined };
  onRetrain?: (() => void) | undefined;
  isRetraining?: boolean | undefined;
  isStartingNext?: boolean | undefined;
  isApplying?: boolean | undefined;
  isAlreadyApplied?: boolean | undefined;
  hasFreshClusters?: boolean | undefined;
  isHoldout?: boolean | undefined;
  roundId?: string | null | undefined;
  onImportAnnotations?: (() => void) | undefined;
  onNextRound: () => void;
  onApplyModel: () => void;
  onViewClusters?: (() => void) | undefined;
  onFinishReview: () => void;
}): React.JSX.Element {
  const r = summary.poolFlipRate, okR = !isHoldout && r != null && Number.isFinite(r), isStab = !isHoldout && summary.isRetrained !== false && isLowFlipRate(r) && isLowFlipRate(summary.prevPoolFlipRate);
  const d = summary.thresholdWeightDrift, okD = !isHoldout && Number.isFinite(d), highDrift = okD && Math.abs(d) > 3.0;
  const f1Txt = Number.isFinite(summary.currentF1) && summary.currentF1 >= 0 ? summary.currentF1.toFixed(3) : '—';
  const hw = summary.f1Ci95, hasCi = isHoldout && typeof hw === 'number' && Number.isFinite(hw) && f1Txt !== '—';
  const ciSub = !hasCi || hw == null ? undefined : (summary.currentF1 - hw < 0 || summary.currentF1 + hw > 1 ? `[${Math.max(0, summary.ci95 ? summary.ci95.lower : summary.currentF1 - hw).toFixed(3)}, ${Math.min(1, summary.ci95 ? summary.ci95.upper : summary.currentF1 + hw).toFixed(3)}] (approx. 95% CI, delta method)` : `±${hw.toFixed(3)} (approx. 95% CI, delta method)`);
  const bandN = typeof summary.nPerBand === 'number' && summary.nPerBand > 0 ? summary.nPerBand : 250;
  const df1 = !isHoldout && typeof summary.deltaF1 === 'number' && Number.isFinite(summary.deltaF1) ? summary.deltaF1 : undefined;
  const flipsTxt = isHoldout || summary.isRetrained === false || !Number.isFinite(summary.poolPairFlips) ? '—' : summary.poolPairFlips.toLocaleString('en-US');
  const rateTxt = okR && r != null ? `${(r * 100).toFixed(2)}%` : '—', driftTxt = okD ? `${d > 0 ? '+' : ''}${d.toFixed(1)}` : '—';
  const added = Number.isFinite(summary.labelsAdded) ? summary.labelsAdded : 0, addedFmt = added.toLocaleString('en-US');
  const cards = isHoldout
    ? ([
        ['Pairs annotated', addedFmt, `Pairs annotated: ${addedFmt}`, undefined],
        ['Sampling design', `4 × ${bandN.toLocaleString('en-US')}`, `Sampling design: 4 by ${bandN.toLocaleString('en-US')} stratified bands`, undefined],
        ['Review mode', 'Blind', 'Review mode: Blind', undefined],
        ['Estimated HT F1', f1Txt, `Estimated Horvitz-Thompson F1: ${f1Txt}`, ciSub],
      ] as const)
    : ([
        ['Pool pair flips', flipsTxt, `Pool pair flips: ${flipsTxt}`, undefined],
        ['Pool flip rate', rateTxt, `Pool flip rate: ${rateTxt}`, undefined],
        ['Weight drift', driftTxt, `Weight drift: ${driftTxt}`, undefined],
        ['Estimated F1', f1Txt, `Estimated F1: ${f1Txt}`, df1 !== undefined ? `${df1 >= 0 ? '+' : ''}${df1.toFixed(3)} this round` : undefined],
      ] as const);

  return (
    <Paper withBorder p="md" radius="md" role="region" aria-label={`Review Round ${String(summary.roundNumber)} Summary`}>
      <Stack gap="md">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <Sparkles className="w-5 h-5 text-primary" />
            <Title order={2} size="sm">Review Round {summary.roundNumber} Complete</Title>
            {isHoldout && <Badge color="grape" variant="light" data-testid="holdout-quarantine-badge">Holdout Dataset (Quarantined from Training)</Badge>}
          </Group>
          <Badge variant="light" className="tabular-nums" aria-label={`${addedFmt} labels incorporated`}>+{addedFmt} Labels Incorporated</Badge>
        </Group>
        <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="sm" role="group" aria-label="Review round metrics">
          {cards.map(([title, val, aria, sub]) => (
            <Paper key={title} withBorder p="xs" aria-label={aria}>
              <Text size="xs" c="dimmed" fw={600}>{title}</Text>
              <Text fw={700} ff="monospace" size="lg" className="tabular-nums">{val}</Text>
              {sub && <Text size="xs" ff="monospace" className="tabular-nums">{sub}</Text>}
            </Paper>
          ))}
        </SimpleGrid>
        {isStab && <Alert color="teal" icon={<CheckCircle2 size={16} />} title="Stop guidance: model has stabilized" role="status" aria-label="Model stabilization guidance">Pool flip rate is under 1% ({rateTxt}) across 2 consecutive rounds. You can safely apply the model and proceed to export.</Alert>}
        {highDrift && <Alert color="orange" icon={<AlertTriangle size={16} />} title="Notice: Threshold Drift > 3.0 Points" role="alert" aria-label="High threshold drift alert">The decision threshold shifted by {d.toFixed(1)} match weight points.</Alert>}
        <Group justify="space-between" wrap="wrap" gap="xs" pt="xs">
          <Button size="xs" variant="default" onClick={onFinishReview}>{isHoldout ? 'View Holdout Evaluation' : 'Stop Reviewing'}</Button>
          {isHoldout ? (
            <Group gap="xs" wrap="wrap">
              {roundId && onImportAnnotations && <HoldoutWorksheetControls roundId={roundId} onImportAnnotations={onImportAnnotations} />}
              <Tooltip label="Holdout evaluation datasets are quarantined from model training to prevent data leakage. For generated stratified rounds, HT-expanded confusion totals are design-unbiased under the sampling assumptions while F1 and other ratio metrics are estimates covering blocker-generated eligible candidate pairs only—not all possible pairs or blocker recall.">
                <span className="inline-flex" data-testid="retrain-quarantine-tooltip-wrap">
                  <Button size="xs" data-testid="retrain-round-btn" disabled leftSection={<RefreshCw size={14} />}>Retrain Model</Button>
                </span>
              </Tooltip>
            </Group>
          ) : Boolean(onRetrain) && !summary.isRetrained ? (
            <Button size="xs" data-testid="retrain-round-btn" loading={isRetraining} leftSection={<RefreshCw size={14} />} onClick={onRetrain}>{isRetraining ? 'Retraining...' : 'Retrain Model'}</Button>
          ) : (
            <Group gap="xs">
              <Button size="xs" variant="default" loading={isStartingNext} disabled={isStartingNext} rightSection={<ArrowRight size={14} />} onClick={onNextRound}>Next Review Batch</Button>
              <Button size="xs" data-testid="apply-model-btn" loading={isApplying} disabled={isApplying} leftSection={<RotateCcw size={14} />} onClick={onApplyModel}>{isApplying ? 'Scoring & Clustering...' : (isAlreadyApplied ? `Score & Cluster Model v${summary.modelVersion}` : `Apply & Cluster Model v${summary.modelVersion}`)}</Button>
              {hasFreshClusters && onViewClusters && !isApplying && <Button size="xs" variant="default" data-testid="view-clusters-review-btn" rightSection={<ArrowRight size={14} />} onClick={onViewClusters}>View Clusters</Button>}
            </Group>
          )}
        </Group>
      </Stack>
    </Paper>
  );
}

export function PriorRoundsTable({
  roundsList,
  activeRoundId,
  onSelectRound,
  onHoldoutReady,
  onError,
}: {
  roundsList: ReviewRoundSchema[];
  activeRoundId?: string | null | undefined;
  onSelectRound: (roundId: string, isHoldout: boolean) => void;
  onHoldoutReady: (roundId?: string | null) => void;
  onError?: ((msg: string) => void) | undefined;
}): React.JSX.Element {
  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="xs">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <Title order={2} size="sm">Prior Review Rounds</Title>
            <Badge variant="light" size="xs" className="tabular-nums">{roundsList.length.toLocaleString('en-US')} Round{roundsList.length > 1 ? 's' : ''}</Badge>
          </Group>
          <HoldoutSampleButton onHoldoutReady={onHoldoutReady} onError={onError} forceResample={roundsList.some((x) => isHoldoutRound(x))} />
        </Group>
        <Table striped highlightOnHover withTableBorder withColumnBorders fz="xs" aria-label="Prior review rounds table" data-testid="review-rounds-table">
          <Table.Thead>
            <Table.Tr><Table.Th>Round</Table.Th><Table.Th>Status</Table.Th><Table.Th>Model in → out</Table.Th><Table.Th ta="right" style={{ textAlign: 'right' }}>Pairs / labels</Table.Th><Table.Th ta="right" style={{ textAlign: 'right' }}>Pool flips</Table.Th><Table.Th ta="right" style={{ textAlign: 'right' }}>Flip rate</Table.Th></Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {roundsList.map((r, idx) => {
              const rWithNum = r as ReviewRoundSchema & { round_number?: number | undefined };
              const rNum = typeof rWithNum.round_number === 'number' ? rWithNum.round_number : roundsList.filter((x) => (x.started_at ?? '') <= (r.started_at ?? '')).length;
              const holdout = isHoldoutRound(r);
              const mIn = typeof r.model_in_version === 'string' && r.model_in_version ? r.model_in_version : '—', mOut = typeof r.model_out_version === 'string' && r.model_out_version ? r.model_out_version : '—';
              const flips = !holdout && typeof r.pool_pair_flips === 'number' ? r.pool_pair_flips.toLocaleString('en-US') : '—', rate = !holdout && typeof r.pool_flip_rate === 'number' ? `${(r.pool_flip_rate * 100).toFixed(2)}%` : '—';
              const pairsCount = Array.isArray(r.record_ids) ? r.record_ids.length : 0, labeled = typeof r.labeled_count === 'number' ? r.labeled_count : (typeof r.current_index === 'number' ? r.current_index : pairsCount);
              const isCurrent = Boolean(activeRoundId && r.id === activeRoundId);
              return (
                <Table.Tr key={r.id || idx}>
                  <Table.Td ff="monospace" fw={600} className="tabular-nums">
                    <Group gap={6} wrap="nowrap">
                      <span>Round {rNum}</span>
                      {holdout && <Badge size="xs" color="grape" variant="light">Holdout</Badge>}
                      {!isCurrent && r.id && r.status !== 'aborted' && <Button size="compact-xs" variant="subtle" onClick={() => onSelectRound(r.id, holdout)}>Open</Button>}
                    </Group>
                  </Table.Td>
                  <Table.Td><Badge size="xs" color={r.status === 'completed' ? 'teal' : r.status === 'ready_to_retrain' ? 'indigo' : r.status === 'in_progress' ? 'blue' : 'gray'}>{r.status}</Badge></Table.Td>
                  <Table.Td ff="monospace" className="tabular-nums">{mIn} → {mOut}</Table.Td>
                  <Table.Td ta="right" style={{ textAlign: 'right' }} ff="monospace" className="tabular-nums">{labeled.toLocaleString('en-US')} / {pairsCount.toLocaleString('en-US')}</Table.Td>
                  <Table.Td ta="right" style={{ textAlign: 'right' }} ff="monospace" className="tabular-nums">{flips}</Table.Td>
                  <Table.Td ta="right" style={{ textAlign: 'right' }} ff="monospace" className="tabular-nums">{rate}</Table.Td>
                </Table.Tr>
              );
            })}
          </Table.Tbody>
        </Table>
      </Stack>
    </Paper>
  );
}
