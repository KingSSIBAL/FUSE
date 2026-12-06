import React from 'react';
import {
  Alert,
  Badge,
  Button,
  Group,
  Menu,
  Paper,
  Progress,
  SimpleGrid,
  Stack,
  Table,
  Text,
  TextInput,
  Title,
  Tooltip
} from '@mantine/core';
import {
  AlertTriangle, ArrowLeft, ArrowRight, Check, CheckCircle2, CheckSquare, Columns, Eye, EyeOff,
  HelpCircle, Maximize2, Minimize2, RefreshCw, RotateCcw, Sparkles, X,
} from 'lucide-react';
import type { ReviewRoundDetailResponse } from '@/api/generated/model';
import { isHoldoutRound, isLowFlipRate } from '@/state/useReviewStore';
import { HoldoutSampleButton, HoldoutWorksheetControls } from './HoldoutAndBridgeControls';

const FOCUS_SHORTCUTS: ReadonlyArray<readonly [string, string]> = [
  ['M', 'Match'], ['N', 'Non-match'], ['U', 'Unsure'], ['←/→', 'Prev/Next'],
  ['B', 'Toggle scores'], ['R', 'Retrain'], ['?', 'Shortcuts'], ['Esc', 'Exit focus'],
];

export function ReviewHeaderBar(p: {
  isFocusMode: boolean;
  roundLabel: string |
  null;
  isHoldout: boolean;
  isBridgeMode: boolean;
  showQueueControls: boolean;
  totalPairs: number;
  activePairIndex: number;
  labelledCount?: number |
  undefined;
  queueSource?: string |
  null |
  undefined;
  allCols: string[];
  visCols: string[] | null;
  onToggleCol: (col: string) => void;
  isBlindLocked: boolean;
  hideScores: boolean;
  onToggleScores: () => void;
  onToggleFocus: () => void;
  onHoldoutReady: (rid?: string |
    null) => void;
  onError: (msg: string) => void;
}): React.JSX.Element {
  const {
    isFocusMode,
    roundLabel,
    isHoldout,
    isBridgeMode,
    showQueueControls,
    totalPairs,
    activePairIndex,
    labelledCount = 0,
    queueSource,
    allCols,
    visCols,
    onToggleCol,
    isBlindLocked,
    hideScores,
    onToggleScores,
    onToggleFocus,
    onHoldoutReady,
    onError
  } = p;
  const safeLabeled = Math.min(Math.max(0, labelledCount), Math.max(0, totalPairs));
  return (
    <Group justify="space-between" wrap="wrap" gap="sm" className="w-full">
      <Group gap="sm">
        <CheckSquare className="w-5 h-5 text-done shrink-0" />
        <div>
          <Group gap="xs">
            <Title
              order={1}
              className={isFocusMode
                ? 'text-base font-semibold leading-6'
                : 'text-2xl font-semibold leading-8'}
            >Clerical Review Queue</Title>
            {roundLabel && <Badge variant="outline" size="xs">{roundLabel}</Badge>}
            {isHoldout &&
              <Badge
                color="grape"
                variant="light"
                size="xs"
                data-testid="holdout-dataset-badge"
              >Holdout Dataset (Quarantined from Training)</Badge>}
            {isBridgeMode &&
              <Badge
                color="blue"
                variant="light"
                size="xs"
                data-testid="bridge-header-badge"
              >Bridge Candidate Inspection</Badge>}
            {isFocusMode && showQueueControls && totalPairs > 0 && queueSource && (
              <Badge
                variant="light"
                color="gray"
                size="xs"
                data-testid="focus-queue-source-badge"
              >source: {queueSource}</Badge>
            )}
          </Group>
          <Group gap="xs" wrap="wrap" align="center">
            <Text size="xs" c="dimmed" {...(showQueueControls ? { ff: 'monospace', className: 'tabular-nums' } : {})}>
              {showQueueControls
                ? (totalPairs > 0
                  ? `Pair ${String(Math.min(
                    activePairIndex + 1,
                    totalPairs
                  ))} of ${String(totalPairs)}`
                  : 'No pairs queued')
                : 'Review round convergence & model accuracy evaluation'}
            </Text>
            {isFocusMode && showQueueControls && totalPairs > 0 && (
              <Group gap={6} align="center" data-testid="focus-progress-group">
                <Text size="xs" c="dimmed" ff="monospace" className="tabular-nums">
                  Labeled {String(safeLabeled)} / {String(totalPairs)}
                </Text>
                <Progress
                  value={Math.round((safeLabeled / totalPairs) * 100)}
                  size="sm"
                  w={88}
                  aria-label="Review round labeling progress"
                />
              </Group>
            )}
          </Group>
        </div>
      </Group>
      {showQueueControls && (
        <Group gap="xs">
          {!isFocusMode &&
            totalPairs > 0 &&
            !isHoldout &&
            !isBridgeMode &&
            <HoldoutSampleButton
              onHoldoutReady={onHoldoutReady}
              onError={onError}
            />}
          {allCols.length > 0 && (
            <Menu shadow="md" width={220} closeOnItemClick={false}>
              <Menu.Target>
                <Button
                  size="xs"
                  variant="default"
                  data-testid="review-columns-dropdown"
                  leftSection={<Columns size={14} />}
                >Columns ({(visCols ??
                  allCols).length}/{allCols.length})</Button>
              </Menu.Target>
              <Menu.Dropdown>
                {allCols.map((c) => {
                  const checked = (visCols ?? allCols).includes(c);
                  return (
                    <button
                      key={c}
                      type="button"
                      role="menuitemcheckbox"
                      aria-checked={checked}
                      data-menu-item
                      className="w-full min-h-[28px] flex items-center gap-2 px-2 py-1.5 text-xs text-foreground rounded hover:bg-muted text-left"
                      onClick={() => onToggleCol(c)}
                    >
                      <Check
                        size={14}
                        aria-hidden="true"
                        className={checked
                          ? 'opacity-100'
                          : 'opacity-0'}
                      /><span>
                        {c}
                      </span>
                    </button>
                  );
                })}
              </Menu.Dropdown>
            </Menu>
          )}
          {isBlindLocked ? (
            <Tooltip label="Blind review is enforced while a holdout dataset is active: confidence scores and match weights are hidden to prevent annotator bias.">
              <span className="inline-flex">
                <Button
                  size="xs"
                  variant="default"
                  data-testid="toggle-blind-scores-btn"
                  aria-pressed={false}
                  disabled
                  leftSection={<EyeOff size={14} />}
                >Blind Mode (Locked)</Button>
              </span>
            </Tooltip>
          ) : (
            <Button
              size="xs"
              variant="default"
              data-testid="toggle-blind-scores-btn"
              aria-pressed={!hideScores}
              onClick={onToggleScores}
              leftSection={!hideScores
                ? <Eye size={14} />
                : <EyeOff size={14} />}
            >
              {!hideScores
                ? 'Scores Visible'
                : 'Blind Mode (Hidden)'}
            </Button>
          )}
          <Button
            size="xs"
            variant="default"
            data-testid="toggle-focus-mode-btn"
            aria-pressed={isFocusMode}
            onClick={onToggleFocus}
            leftSection={isFocusMode
              ? <Minimize2 size={14} />
              : <Maximize2 size={14} />}
          >
            {isFocusMode
              ? 'Exit Focus'
              : 'Focus Mode'}
          </Button>
        </Group>
      )}
    </Group>
  );
}

export function FocusShortcutStrip(): React.JSX.Element {
  return (
    <div
      data-testid="focus-shortcut-strip"
      aria-label="Focus mode keyboard shortcuts"
      className="h-8 shrink-0 border-t border-border bg-muted px-4 flex items-center justify-between gap-3 text-xs text-muted-foreground overflow-x-auto whitespace-nowrap"
    >
      <div className="flex items-center gap-3">
        {FOCUS_SHORTCUTS.map(([keyLabel, actionLabel], idx) => (
          <React.Fragment key={keyLabel}>
            {idx > 0 && <span aria-hidden="true" className="text-subtle">·</span>}
            <span className="inline-flex items-center gap-1.5">
              <kbd className="px-1.5 py-0.5 rounded bg-card border border-border font-mono text-xs text-foreground">
                {keyLabel}
              </kbd>
              <span>
                {actionLabel}
              </span>
            </span>
          </React.Fragment>
        ))}
      </div>
    </div>
  );
}

export function FocusReviewSplit(p: {
  leftPane: React.ReactNode; waterfallSlot: React.ReactNode | null; blindTitle: string; blindHint: string;
  noteValue: string; noteDisabled: boolean; onNoteChange: (val: string) => void; actionsSlot: React.ReactNode;
}): React.JSX.Element {
  const { leftPane, waterfallSlot, blindTitle, blindHint, noteValue, noteDisabled, onNoteChange, actionsSlot } = p;
  return (
    <div data-testid="focus-mode-split" className="flex-1 min-h-0 grid grid-cols-[1fr_minmax(320px,30%)] gap-4">
      <div className="min-w-0 min-h-0 flex flex-col">{leftPane}</div>
      <div className="min-w-0 min-h-0 flex flex-col justify-between gap-3 overflow-y-auto">
        {waterfallSlot ? (
          <Paper withBorder p="sm" radius="md" className="flex-1 min-h-0 overflow-y-auto">{waterfallSlot}</Paper>
        ) : (
          <Paper withBorder p="sm" radius="md" className="flex-1 min-h-0 flex flex-col justify-center gap-1.5">
            <Group gap="xs">
              <EyeOff
                size={15}
                className="text-muted-foreground shrink-0"
              />
              <Text
                size="xs"
                fw={600}
              >
                {blindTitle}
              </Text>
            </Group>
            <Text size="xs" c="dimmed">{blindHint}</Text>
          </Paper>
        )}
        <Paper withBorder p="xs" radius="md" className="shrink-0">
          <TextInput
            size="xs"
            label="Clerical review note"
            data-testid="review-note-input"
            placeholder="Add optional rationale for this pair..."
            value={noteValue}
            disabled={noteDisabled}
            onChange={(e) => onNoteChange(e.currentTarget.value)}
          />
        </Paper>
        <div className="shrink-0">{actionsSlot}</div>
      </div>
    </div>
  );
}

export function ReviewActionsBar(p: {
  onMatch: () => void;
  onNonMatch: () => void;
  onUnsure: () => void;
  onNext?: (() => void) |
  undefined;
  onPrev?: (() => void) |
  undefined;
  canPrev?: boolean |
  undefined;
  canNext?: boolean |
  undefined;
  currentDecision?: 'match' |
  'non_match' |
  'unsure' |
  null |
  undefined;
  disabled?: boolean |
  undefined;
}): React.JSX.Element {
  const {
    onMatch,
    onNonMatch,
    onUnsure,
    onNext,
    onPrev,
    canPrev = false,
    canNext = true,
    currentDecision = null,
    disabled = false
  } = p;
  const lbl = currentDecision === 'match'
    ? 'Match'
    : currentDecision === 'non_match'
      ? 'Non-Match'
      : currentDecision === 'unsure'
        ? 'Unsure'
        : null;
  const badgeTone = currentDecision === 'match'
    ? 'bg-match-tint text-match border-match/30'
    : currentDecision === 'non_match'
      ? 'bg-nonmatch-tint text-nonmatch border-nonmatch/30'
      : 'bg-unsure-tint text-unsure border-border';
  return (
    <Paper withBorder p="sm" radius="md">
      <Group justify="space-between" wrap="wrap" gap="sm">
        <Group gap="xs">
          <Button
            size="xs"
            variant="default"
            data-testid="decision-prev-btn"
            onClick={onPrev}
            disabled={!canPrev ||
              disabled}
            leftSection={<ArrowLeft size={14} />}
          >Previous</Button>
          <Button
            size="xs"
            variant="default"
            data-testid="decision-next-btn"
            onClick={onNext}
            disabled={!canNext ||
              disabled}
            rightSection={<ArrowRight size={14} />}
          >Next</Button>
          {lbl && (
            <span
              data-testid="current-decision-badge"
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-semibold border ${badgeTone}`}
            >
              {currentDecision === 'match'
                ? <Check
                  size={12}
                  aria-hidden="true"
                />
                : currentDecision === 'non_match'
                  ? <X
                    size={12}
                    aria-hidden="true"
                  />
                  : <HelpCircle
                    size={12}
                    aria-hidden="true"
                  />}
              <span>Labeled: {lbl}</span>
            </span>
          )}
        </Group>
        <Group gap="xs">
          <Button
            size="xs"
            color="blue"
            data-testid="decision-match-btn"
            onClick={onMatch}
            disabled={disabled}
            leftSection={<Check size={15} />}
            className={`bg-match text-card hover:bg-match/90 font-semibold ${currentDecision === 'match'
              ? 'ring-2 ring-ring'
              : ''}`}
          >[M] Match</Button>
          <Button
            size="xs"
            color="orange"
            data-testid="decision-non-match-btn"
            onClick={onNonMatch}
            disabled={disabled}
            leftSection={<X size={15} />}
            className={`bg-nonmatch text-card hover:bg-nonmatch/90 font-semibold ${currentDecision === 'non_match'
              ? 'ring-2 ring-ring'
              : ''}`}
          >[N] Non-Match</Button>
          <Button
            size="xs"
            color="gray"
            variant="default"
            data-testid="decision-unsure-btn"
            onClick={onUnsure}
            disabled={disabled}
            leftSection={<HelpCircle size={15} />}
            className={`bg-unsure-tint text-unsure border-border hover:bg-muted font-semibold ${currentDecision === 'unsure'
              ? 'ring-2 ring-ring'
              : ''}`}
          >[U] Unsure</Button>
        </Group>
      </Group>
    </Paper>
  );
}

function formatRoundHoldoutCi(
  f1: number,
  hw: number |
    null,
  ci95: {
    lower: number;
    upper: number
  } |
    null
): string |
  undefined {
  if (hw == null) {
    return ci95
      ? `[${Math.max(
        0,
        ci95.lower
      ).toFixed(3)}, ${Math.min(
        1,
        ci95.upper
      ).toFixed(3)}] (approx. 95% CI)`
      : undefined;
  }
  if (f1 - hw < 0 || f1 + hw > 1) {
    return `[${Math.max(
      0,
      ci95
        ? ci95.lower
        : f1 - hw
    ).toFixed(3)}, ${Math.min(
      1,
      ci95
        ? ci95.upper
        : f1 + hw
    ).toFixed(3)}] (approx. 95% CI, delta method)`;
  }
  return `±${hw.toFixed(3)} (approx. 95% CI, delta method)`;
}

function formatRoundCiPair(ci: { lower: number; upper: number } | null | undefined): string | null {
  if (!ci || !Number.isFinite(ci.lower) || !Number.isFinite(ci.upper)) return null;
  return `[${Math.max(0, ci.lower).toFixed(3)}, ${Math.min(1, ci.upper).toFixed(3)}]`;
}

export function RoundSummaryCard({
  summary, onRetrain, isRetraining = false, isStartingNext = false, isApplying = false, isAlreadyApplied = false,
  hasFreshClusters = false, isHoldout = false, roundId, onImportAnnotations, onNextRound, onApplyModel, onViewClusters, onFinishReview,
}: {
  summary: {
    roundNumber: number;
    modelVersion: string;
    labelsAdded: number;
    totalLabels: number;
    poolPairFlips: number;
    poolFlipRate: number |
    null;
    prevPoolFlipRate?: number |
    null |
    undefined;
    thresholdWeightDrift: number;
    currentF1: number;
    f1Ci95?: number | null | undefined;
    ci95?: { lower: number; upper: number } | null | undefined;
    f1ManskiLower?: number | null | undefined;
    f1ManskiUpper?: number | null | undefined;
    nUnsure?: number | undefined;
    precisionCi95?: {
      lower: number;
      upper: number
    } |
    null |
    undefined;
    recallCi95?: {
      lower: number;
      upper: number
    } |
    null |
    undefined;
    nPerBand?: number | undefined;
    deltaF1?: number | undefined;
    isRetrained?: boolean | undefined;
  };
  onRetrain?: (() => void) | undefined; isRetraining?: boolean | undefined; isStartingNext?: boolean | undefined;
  isApplying?: boolean | undefined; isAlreadyApplied?: boolean | undefined; hasFreshClusters?: boolean | undefined;
  isHoldout?: boolean | undefined; roundId?: string | null | undefined; onImportAnnotations?: (() => void) | undefined;
  onNextRound: () => void; onApplyModel: () => void; onViewClusters?: (() => void) |
  undefined; onFinishReview: () => void;
}): React.JSX.Element {
  const r = summary.poolFlipRate,
    okR = !isHoldout &&
      r != null &&
      Number.isFinite(r),
    isStab = !isHoldout &&
      summary.isRetrained !== false &&
      isLowFlipRate(r) &&
      isLowFlipRate(summary.prevPoolFlipRate);
  const d = summary.thresholdWeightDrift, okD = !isHoldout && Number.isFinite(d), highDrift = okD && Math.abs(d) > 3.0;
  const f1Txt = Number.isFinite(summary.currentF1) && summary.currentF1 >= 0 ? summary.currentF1.toFixed(3) : '—';
  const hw = typeof summary.f1Ci95 === 'number' && Number.isFinite(summary.f1Ci95) ? summary.f1Ci95 : null;
  const ciObj = summary.ci95 &&
    Number.isFinite(summary.ci95.lower) &&
    Number.isFinite(summary.ci95.upper)
    ? summary.ci95
    : null;
  const ciSub = isHoldout && f1Txt !== '—' ? formatRoundHoldoutCi(summary.currentF1, hw, ciObj) : undefined;
  const manskiTxt = isHoldout &&
    (summary.nUnsure ??
      0) > 0 &&
    typeof summary.f1ManskiLower === 'number' &&
    typeof summary.f1ManskiUpper === 'number'
    ? formatRoundCiPair({ lower: summary.f1ManskiLower, upper: summary.f1ManskiUpper })
    : null;
  const precCiTxt = isHoldout ? formatRoundCiPair(summary.precisionCi95) : null;
  const recCiTxt = isHoldout ? formatRoundCiPair(summary.recallCi95) : null;
  const bandN = typeof summary.nPerBand === 'number' && summary.nPerBand > 0 ? summary.nPerBand : 250;
  const df1 = !isHoldout &&
    typeof summary.deltaF1 === 'number' &&
    Number.isFinite(summary.deltaF1)
    ? summary.deltaF1
    : undefined;
  const flipsTxt = isHoldout ||
    summary.isRetrained === false ||
    !Number.isFinite(summary.poolPairFlips)
    ? '—'
    : summary.poolPairFlips.toLocaleString('en-US');
  const rateTxt = okR &&
    r != null
    ? `${(r * 100).toFixed(2)}%`
    : '—',
    driftTxt = okD
      ? `${d > 0
        ? '+'
        : ''}${d.toFixed(1)}`
      : '—';
  const added = Number.isFinite(summary.labelsAdded)
    ? summary.labelsAdded
    : 0,
    addedFmt = added.toLocaleString('en-US');
  const cards = isHoldout
    ? ([
      ['Pairs annotated', addedFmt, `Pairs annotated: ${addedFmt}`, undefined],
      [
        'Sampling design',
        `4 × ${bandN.toLocaleString('en-US')}`,
        `Sampling design: 4 by ${bandN.toLocaleString('en-US')} stratified bands`,
        undefined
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
        df1 !== undefined
          ? `${df1 >= 0
            ? '+'
            : ''}${df1.toFixed(3)} this round`
          : undefined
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
            <Title order={2} size="sm">Review Round {summary.roundNumber} Complete</Title>
            {isHoldout &&
              <Badge
                color="grape"
                variant="light"
                data-testid="holdout-quarantine-badge"
              >Holdout Dataset (Quarantined from Training)</Badge>}
          </Group>
          <Badge
            variant="light"
            className="tabular-nums"
            aria-label={`${addedFmt} labels incorporated`}
          >+{addedFmt} Labels Incorporated</Badge>
        </Group>
        <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="sm" role="group" aria-label="Review round metrics">
          {cards.map(([title, val, aria, sub]) => (
            <Paper key={title} withBorder p="xs" aria-label={aria}>
              <Text size="xs" c="dimmed" fw={600}>{title}</Text>
              <Text fw={700} ff="monospace" size="lg" className="tabular-nums">{val}</Text>
              {sub && <Text size="xs" ff="monospace" className="tabular-nums">{sub}</Text>}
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
        {isStab &&
          <Alert
            color="teal"
            icon={<CheckCircle2 size={16} />}
            title="Stop guidance: model has stabilized"
            role="status"
            aria-label="Model stabilization guidance"
          >Pool flip rate is under 1% ({rateTxt}) across 2 consecutive rounds. You can safely apply the model and proceed to export.</Alert>}
        {highDrift &&
          <Alert
            color="orange"
            icon={<AlertTriangle size={16} />}
            title="Notice: Threshold Drift > 3.0 Points"
            role="alert"
            aria-label="High threshold drift alert"
          >The decision threshold shifted by {d.toFixed(1)} match weight points.</Alert>}
        <Group justify="space-between" wrap="wrap" gap="xs" pt="xs">
          <Button
            size="xs"
            variant="default"
            onClick={onFinishReview}
          >
            {isHoldout
              ? 'View Holdout Evaluation'
              : 'Stop Reviewing'}
          </Button>
          {isHoldout ? (
            <Group gap="xs" wrap="wrap">
              {roundId &&
                onImportAnnotations &&
                <HoldoutWorksheetControls
                  roundId={roundId}
                  onImportAnnotations={onImportAnnotations}
                />}
              <Tooltip label="Holdout evaluation datasets are quarantined from model training to prevent data leakage. For generated stratified rounds, HT-expanded confusion totals are design-unbiased under the sampling assumptions while F1 and other ratio metrics are estimates covering blocker-generated eligible candidate pairs only—not all possible pairs or blocker recall.">
                <span className="inline-flex" data-testid="retrain-quarantine-tooltip-wrap">
                  <Button
                    size="xs"
                    data-testid="retrain-round-btn"
                    disabled
                    leftSection={<RefreshCw size={14} />}
                  >Retrain Model</Button>
                </span>
              </Tooltip>
            </Group>
          ) : Boolean(onRetrain) && !summary.isRetrained ? (
            <Button
              size="xs"
              data-testid="retrain-round-btn"
              loading={isRetraining}
              leftSection={<RefreshCw size={14} />}
              onClick={onRetrain}
            >
              {isRetraining
                ? 'Retraining...'
                : 'Retrain Model'}
            </Button>
          ) : (
            <Group gap="xs">
              <Button
                size="xs"
                variant="default"
                loading={isStartingNext}
                disabled={isStartingNext}
                rightSection={<ArrowRight size={14} />}
                onClick={onNextRound}
              >Next Review Batch</Button>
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
                  : (isAlreadyApplied
                    ? `Score & Cluster Model v${summary.modelVersion}`
                    : `Apply & Cluster Model v${summary.modelVersion}`)}
              </Button>
              {hasFreshClusters &&
                onViewClusters &&
                !isApplying &&
                <Button
                  size="xs"
                  variant="default"
                  data-testid="view-clusters-review-btn"
                  rightSection={<ArrowRight size={14} />}
                  onClick={onViewClusters}
                >View Clusters</Button>}
            </Group>
          )}
        </Group>
      </Stack>
    </Paper>
  );
}

export function PriorRoundsTable({
  roundsList, activeRoundId, onSelectRound, onHoldoutReady, onError,
}: {
  roundsList: ReviewRoundDetailResponse[]; activeRoundId?: string | null | undefined;
  onSelectRound: (roundId: string, isHoldout: boolean) => void;
  onHoldoutReady: (roundId?: string | null) => void; onError?: ((msg: string) => void) | undefined;
}): React.JSX.Element {
  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="xs">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <Title order={2} size="sm">Prior Review Rounds</Title>
            <Badge
              variant="light"
              size="xs"
              className="tabular-nums"
            >{roundsList.length.toLocaleString('en-US')} Round{roundsList.length > 1
              ? 's'
              : ''}</Badge>
          </Group>
          <HoldoutSampleButton
            onHoldoutReady={onHoldoutReady}
            onError={onError}
            forceResample={roundsList.some((x) => isHoldoutRound(x))}
          />
        </Group>
        <Table
          striped
          highlightOnHover
          withTableBorder
          withColumnBorders
          fz="xs"
          aria-label="Prior review rounds table"
          data-testid="review-rounds-table"
        >
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Round</Table.Th>
              <Table.Th>Status</Table.Th>
              <Table.Th>Model in → out</Table.Th>
              <Table.Th
                ta="right"
                style={{ textAlign: 'right' }}
              >Pairs / labels</Table.Th>
              <Table.Th
                ta="right"
                style={{ textAlign: 'right' }}
              >Pool flips</Table.Th>
              <Table.Th
                ta="right"
                style={{ textAlign: 'right' }}
              >Flip rate</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {roundsList.map((r, idx) => {
              const rWithNum = r as ReviewRoundDetailResponse & { round_number?: number | undefined };
              const rNum = typeof rWithNum.round_number === 'number'
                ? rWithNum.round_number
                : roundsList.filter((x) => (x.started_at ??
                  '') <= (r.started_at ??
                    '')).length;
              const holdout = isHoldoutRound(r);
              const mIn = typeof r.model_in_version === 'string' &&
                r.model_in_version
                ? r.model_in_version
                : '—',
                mOut = typeof r.model_out_version === 'string' &&
                  r.model_out_version
                  ? r.model_out_version
                  : '—';
              const flips = !holdout &&
                typeof r.pool_pair_flips === 'number'
                ? r.pool_pair_flips.toLocaleString('en-US')
                : '—',
                rate = !holdout &&
                  typeof r.pool_flip_rate === 'number'
                  ? `${(r.pool_flip_rate * 100).toFixed(2)}%`
                  : '—';
              const pairsCount = Array.isArray(r.record_ids)
                ? r.record_ids.length
                : 0,
                labeled = typeof r.labeled_count === 'number'
                  ? r.labeled_count
                  : (typeof r.current_index === 'number'
                    ? r.current_index
                    : pairsCount);
              const isCurrent = Boolean(activeRoundId && r.id === activeRoundId);
              return (
                <Table.Tr key={r.id || idx}>
                  <Table.Td ff="monospace" fw={600} className="tabular-nums">
                    <Group gap={6} wrap="nowrap">
                      <span>Round {rNum}</span>
                      {holdout && <Badge size="xs" color="grape" variant="light">Holdout</Badge>}
                      {!isCurrent &&
                        r.id &&
                        r.status !== 'aborted' &&
                        <Button
                          size="compact-xs"
                          variant="subtle"
                          onClick={() => onSelectRound(
                            r.id,
                            holdout
                          )}
                        >Open</Button>}
                    </Group>
                  </Table.Td>
                  <Table.Td>
                    <Badge
                      size="xs"
                      color={r.status === 'completed'
                        ? 'teal'
                        : r.status === 'ready_to_retrain'
                          ? 'indigo'
                          : r.status === 'in_progress'
                            ? 'blue'
                            : 'gray'}
                    >
                      {r.status}
                    </Badge>
                  </Table.Td>
                  <Table.Td ff="monospace" className="tabular-nums">{mIn} → {mOut}</Table.Td>
                  <Table.Td
                    ta="right"
                    style={{ textAlign: 'right' }}
                    ff="monospace"
                    className="tabular-nums"
                  >{labeled.toLocaleString('en-US')} / {pairsCount.toLocaleString('en-US')}</Table.Td>
                  <Table.Td
                    ta="right"
                    style={{ textAlign: 'right' }}
                    ff="monospace"
                    className="tabular-nums"
                  >
                    {flips}
                  </Table.Td>
                  <Table.Td
                    ta="right"
                    style={{ textAlign: 'right' }}
                    ff="monospace"
                    className="tabular-nums"
                  >
                    {rate}
                  </Table.Td>
                </Table.Tr>
              );
            })}
          </Table.Tbody>
        </Table>
      </Stack>
    </Paper>
  );
}
