import React from 'react';
import {
  Alert,
  Badge,
  Button,
  Group,
  Paper,
  SimpleGrid,
  Stack,
  Switch,
  Text,
  Title,
  Tooltip,
} from '@mantine/core';
import { AlertTriangle, ArrowRight, CheckCircle2, RefreshCw, RotateCcw, Sparkles } from 'lucide-react';
import type { OasisActiveInferenceMetrics } from '@/api/generated/model';
import { isLowFlipRate } from '@/state/useReviewStore';
import { HoldoutWorksheetControls } from './HoldoutAndBridgeControls';
import { BayesMonotonicityAlert, OasisMetricsReadout } from './ReviewDiagnosticControls';
import type { BayesFactorMonotonicityState } from './reviewDiagnostics';

function formatRoundHoldoutCi(
  f1: number,
  hw: number | null,
  ci95: { lower: number; upper: number } | null,
): string | undefined {
  if (hw == null) {
    return ci95
      ? `[${Math.max(0, ci95.lower).toFixed(3)}, ${Math.min(1, ci95.upper).toFixed(3)}] (approx. 95% CI)`
      : undefined;
  }
  if (f1 - hw < 0 || f1 + hw > 1) {
    const lo = Math.max(0, ci95 ? ci95.lower : f1 - hw).toFixed(3);
    const hi = Math.min(1, ci95 ? ci95.upper : f1 + hw).toFixed(3);
    return `[${lo}, ${hi}] (approx. 95% CI, delta method)`;
  }
  return `±${hw.toFixed(3)} (approx. 95% CI, delta method)`;
}

function formatRoundCiPair(ci: { lower: number; upper: number } | null | undefined): string | null {
  if (!ci || !Number.isFinite(ci.lower) || !Number.isFinite(ci.upper)) return null;
  return `[${Math.max(0, ci.lower).toFixed(3)}, ${Math.min(1, ci.upper).toFixed(3)}]`;
}

export interface RoundSummaryData {
  roundNumber: number;
  modelVersion: string;
  labelsAdded: number;
  totalLabels: number;
  poolPairFlips: number;
  poolFlipRate: number | null;
  prevPoolFlipRate?: number | null | undefined;
  thresholdWeightDrift: number;
  currentF1: number;
  f1Ci95?: number | null | undefined;
  ci95?: { lower: number; upper: number } | null | undefined;
  f1ManskiLower?: number | null | undefined;
  f1ManskiUpper?: number | null | undefined;
  nUnsure?: number | undefined;
  precisionCi95?: { lower: number; upper: number } | null | undefined;
  recallCi95?: { lower: number; upper: number } | null | undefined;
  nPerBand?: number | undefined;
  deltaF1?: number | undefined;
  isRetrained?: boolean | undefined;
  oasisMetrics?: OasisActiveInferenceMetrics | null | undefined;
  bayesMonotonicity?: BayesFactorMonotonicityState | null | undefined;
  cleanlabExcludedCount?: number | undefined;
}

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
  excludeSuspectedOnRetrain = false,
  onExcludeSuspectedOnRetrainChange,
  roundSamplingSlot,
  onImportAnnotations,
  onNextRound,
  onApplyModel,
  onViewClusters,
  onFinishReview,
}: {
  summary: RoundSummaryData;
  onRetrain?: (() => void) | undefined;
  isRetraining?: boolean | undefined;
  isStartingNext?: boolean | undefined;
  isApplying?: boolean | undefined;
  isAlreadyApplied?: boolean | undefined;
  hasFreshClusters?: boolean | undefined;
  isHoldout?: boolean | undefined;
  roundId?: string | null | undefined;
  excludeSuspectedOnRetrain?: boolean | undefined;
  onExcludeSuspectedOnRetrainChange?: ((checked: boolean) => void) | undefined;
  roundSamplingSlot?: React.ReactNode | undefined;
  onImportAnnotations?: (() => void) | undefined;
  onNextRound: () => void;
  onApplyModel: () => void;
  onViewClusters?: (() => void) | undefined;
  onFinishReview: () => void;
}): React.JSX.Element {
  const r = summary.poolFlipRate;
  const okR = !isHoldout && r != null && Number.isFinite(r);
  const isStab =
    !isHoldout && summary.isRetrained !== false && isLowFlipRate(r) && isLowFlipRate(summary.prevPoolFlipRate);
  const d = summary.thresholdWeightDrift;
  const okD = !isHoldout && Number.isFinite(d);
  const highDrift = okD && Math.abs(d) > 3.0;
  const f1Txt = Number.isFinite(summary.currentF1) && summary.currentF1 >= 0 ? summary.currentF1.toFixed(3) : '—';
  const hw = typeof summary.f1Ci95 === 'number' && Number.isFinite(summary.f1Ci95) ? summary.f1Ci95 : null;
  const ciObj =
    summary.ci95 && Number.isFinite(summary.ci95.lower) && Number.isFinite(summary.ci95.upper) ? summary.ci95 : null;
  const ciSub = isHoldout && f1Txt !== '—' ? formatRoundHoldoutCi(summary.currentF1, hw, ciObj) : undefined;
  const manskiTxt =
    isHoldout &&
    (summary.nUnsure ?? 0) > 0 &&
    typeof summary.f1ManskiLower === 'number' &&
    typeof summary.f1ManskiUpper === 'number'
      ? formatRoundCiPair({ lower: summary.f1ManskiLower, upper: summary.f1ManskiUpper })
      : null;
  const precCiTxt = isHoldout ? formatRoundCiPair(summary.precisionCi95) : null;
  const recCiTxt = isHoldout ? formatRoundCiPair(summary.recallCi95) : null;
  const bandN = typeof summary.nPerBand === 'number' && summary.nPerBand > 0 ? summary.nPerBand : 250;
  const df1 = !isHoldout && typeof summary.deltaF1 === 'number' && Number.isFinite(summary.deltaF1)
    ? summary.deltaF1
    : undefined;
  const flipsTxt =
    isHoldout || summary.isRetrained === false || !Number.isFinite(summary.poolPairFlips)
      ? '—'
      : summary.poolPairFlips.toLocaleString('en-US');
  const rateTxt = okR && r != null ? `${(r * 100).toFixed(2)}%` : '—';
  const driftTxt = okD ? `${d > 0 ? '+' : ''}${d.toFixed(1)}` : '—';
  const added = Number.isFinite(summary.labelsAdded) ? summary.labelsAdded : 0;
  const addedFmt = added.toLocaleString('en-US');
  const cards = isHoldout
    ? ([
        ['Pairs annotated', addedFmt, `Pairs annotated: ${addedFmt}`, undefined],
        [
          'Sampling design',
          `4 × ${bandN.toLocaleString('en-US')}`,
          `Sampling design: 4 by ${bandN.toLocaleString('en-US')} stratified bands`,
          undefined,
        ],
        ['Review mode', 'Blind', 'Review mode: Blind', undefined],
        ['Estimated HT F1', f1Txt, `Estimated Horvitz-Thompson F1: ${f1Txt}`, ciSub],
      ] as const)
    : ([
        ['Pool pair flips', flipsTxt, `Pool pair flips: ${flipsTxt}`, undefined],
        ['Pool flip rate', rateTxt, `Pool flip rate: ${rateTxt}`, undefined],
        ['Weight drift', driftTxt, `Weight drift: ${driftTxt}`, undefined],
        [
          'Estimated F1',
          f1Txt,
          `Estimated F1: ${f1Txt}`,
          df1 !== undefined ? `${df1 >= 0 ? '+' : ''}${df1.toFixed(3)} this round` : undefined,
        ],
      ] as const);

  return (
    <Paper
      withBorder
      p="md"
      radius="md"
      role="region"
      aria-label={`Review Round ${String(summary.roundNumber)} Summary`}
    >
      <Stack gap="md">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <Sparkles className="w-5 h-5 text-primary" />
            <Title order={2} size="sm">
              Review Round {summary.roundNumber} Complete
            </Title>
            {isHoldout && (
              <Badge color="grape" variant="light" data-testid="holdout-quarantine-badge">
                Holdout Dataset (Quarantined from Training)
              </Badge>
            )}
            {!isHoldout && (summary.cleanlabExcludedCount ?? 0) > 0 && (
              <Badge color="blue" variant="light" size="xs" data-testid="cleanlab-excluded-badge">
                Cleanlab excluded {summary.cleanlabExcludedCount} suspected mislabels
              </Badge>
            )}
          </Group>
          <Badge variant="light" className="tabular-nums" aria-label={`${addedFmt} labels incorporated`}>
            +{addedFmt} Labels Incorporated
          </Badge>
        </Group>
        <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="sm" role="group" aria-label="Review round metrics">
          {cards.map(([title, val, aria, sub]) => (
            <Paper key={title} withBorder p="xs" aria-label={aria}>
              <Text size="xs" c="dimmed" fw={600}>
                {title}
              </Text>
              <Text fw={700} ff="monospace" size="lg" className="tabular-nums">
                {val}
              </Text>
              {sub && (
                <Text size="xs" ff="monospace" className="tabular-nums">
                  {sub}
                </Text>
              )}
              {title === 'Estimated HT F1' && manskiTxt && (
                <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums" data-testid="holdout-manski-bounds">
                  Manski Unsure bounds: {manskiTxt}
                </Text>
              )}
              {title === 'Estimated HT F1' && precCiTxt && (
                <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums" data-testid="round-precision-ci95">
                  P 95% CI: {precCiTxt}
                </Text>
              )}
              {title === 'Estimated HT F1' && recCiTxt && (
                <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums" data-testid="round-recall-ci95">
                  R 95% CI: {recCiTxt}
                </Text>
              )}
            </Paper>
          ))}
        </SimpleGrid>
        {!isHoldout && summary.oasisMetrics && <OasisMetricsReadout metrics={summary.oasisMetrics} />}
        {!isHoldout && summary.bayesMonotonicity && (
          <BayesMonotonicityAlert monotonicity={summary.bayesMonotonicity} />
        )}
        {isStab && (
          <Alert
            color="teal"
            icon={<CheckCircle2 size={16} />}
            title="Stop guidance: model has stabilized"
            role="status"
            aria-label="Model stabilization guidance"
          >
            Pool flip rate is under 1% ({rateTxt}) across 2 consecutive rounds. You can safely apply the model and
            proceed to export.
          </Alert>
        )}
        {highDrift && (
          <Alert
            color="orange"
            icon={<AlertTriangle size={16} />}
            title="Notice: Threshold Drift > 3.0 Points"
            role="alert"
            aria-label="High threshold drift alert"
          >
            The decision threshold shifted by {d.toFixed(1)} match weight points.
          </Alert>
        )}
        <Group justify="space-between" wrap="wrap" gap="xs" pt="xs">
          <Button size="xs" variant="default" onClick={onFinishReview}>
            {isHoldout ? 'View Holdout Evaluation' : 'Stop Reviewing'}
          </Button>
          {isHoldout ? (
            <Group gap="xs" wrap="wrap">
              {roundId && onImportAnnotations && (
                <HoldoutWorksheetControls roundId={roundId} onImportAnnotations={onImportAnnotations} />
              )}
              <Tooltip
                label={
                  'Holdout evaluation datasets are quarantined from model training to prevent data leakage. ' +
                  'For generated stratified rounds, HT-expanded confusion totals are design-unbiased under the ' +
                  'sampling assumptions while F1 and other ratio metrics are estimates covering blocker-generated ' +
                  'eligible candidate pairs only—not all possible pairs or blocker recall.'
                }
              >
                <span className="inline-flex" data-testid="retrain-quarantine-tooltip-wrap">
                  <Button size="xs" data-testid="retrain-round-btn" disabled leftSection={<RefreshCw size={14} />}>
                    Retrain Model
                  </Button>
                </span>
              </Tooltip>
            </Group>
          ) : Boolean(onRetrain) && !summary.isRetrained ? (
            <Group gap="sm" wrap="wrap">
              {onExcludeSuspectedOnRetrainChange && (
                <Switch
                  size="xs"
                  label="Exclude Cleanlab suspected mislabels on retrain"
                  checked={excludeSuspectedOnRetrain}
                  onChange={(e) => onExcludeSuspectedOnRetrainChange(e.currentTarget.checked)}
                  data-testid="exclude-cleanlab-retrain-switch"
                />
              )}
              <Button
                size="xs"
                data-testid="retrain-round-btn"
                loading={isRetraining}
                leftSection={<RefreshCw size={14} />}
                onClick={onRetrain}
              >
                {isRetraining ? 'Retraining...' : 'Retrain Model'}
              </Button>
            </Group>
          ) : (
            <Stack gap="xs" align="flex-end">
              {roundSamplingSlot}
              <Group gap="xs">
                <Button
                  size="xs"
                  variant="default"
                  loading={isStartingNext}
                  disabled={isStartingNext}
                  rightSection={<ArrowRight size={14} />}
                  onClick={onNextRound}
                >
                  Next Review Batch
                </Button>
                <Button
                  size="xs"
                  data-testid="apply-model-btn"
                  loading={isApplying}
                  disabled={isApplying}
                  leftSection={<RotateCcw size={14} />}
                  onClick={onApplyModel}
                >
                  {isApplying
                    ? 'Scoring & Clustering...'
                    : isAlreadyApplied
                      ? `Score & Cluster Model v${summary.modelVersion}`
                      : `Apply & Cluster Model v${summary.modelVersion}`}
                </Button>
                {hasFreshClusters && onViewClusters && !isApplying && (
                  <Button
                    size="xs"
                    variant="default"
                    data-testid="view-clusters-review-btn"
                    rightSection={<ArrowRight size={14} />}
                    onClick={onViewClusters}
                  >
                    View Clusters
                  </Button>
                )}
              </Group>
            </Stack>
          )}
        </Group>
      </Stack>
    </Paper>
  );
}
