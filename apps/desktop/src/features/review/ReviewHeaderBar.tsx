import React from 'react';
import { Badge, Button, Group, Menu, Progress, Switch, Text, Title, Tooltip } from '@mantine/core';
import { Check, CheckSquare, Columns, Eye, EyeOff, Maximize2, Minimize2 } from 'lucide-react';
import { HoldoutSampleButton } from './HoldoutAndBridgeControls';
import { LttZoneBadge } from './ReviewDiagnosticControls';
import type { BetaCalibrationStatus, CertifiedLttThresholds } from './reviewDiagnostics';

export function ReviewHeaderBar(p: {
  isFocusMode: boolean;
  roundLabel: string | null;
  isHoldout: boolean;
  isBridgeMode: boolean;
  showQueueControls: boolean;
  totalPairs: number;
  activePairIndex: number;
  labelledCount?: number | undefined;
  queueSource?: string | null | undefined;
  allCols: string[];
  visCols: string[] | null;
  onToggleCol: (col: string) => void;
  isBlindLocked: boolean;
  hideScores: boolean;
  onToggleScores: () => void;
  onToggleFocus: () => void;
  onHoldoutReady: (rid?: string | null) => void;
  onError: (msg: string) => void;
  activePairProbability?: number | null | undefined;
  certifiedLtt?: CertifiedLttThresholds | null | undefined;
  betaCalibration?: BetaCalibrationStatus | null | undefined;
  applyBetaInPreview?: boolean | undefined;
  onApplyBetaInPreviewChange?: ((checked: boolean) => void) | undefined;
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
    onError,
    activePairProbability,
    certifiedLtt = null,
    betaCalibration = null,
    applyBetaInPreview = false,
    onApplyBetaInPreviewChange,
  } = p;
  const safeLabeled = Math.min(Math.max(0, labelledCount), Math.max(0, totalPairs));
  const scoresVisible = !isBlindLocked && !hideScores;
  return (
    <Group justify="space-between" wrap="wrap" gap="sm" className="w-full">
      <Group gap="sm">
        <CheckSquare className="w-5 h-5 text-done shrink-0" />
        <div>
          <Group gap="xs">
            <Title
              order={1}
              className={isFocusMode ? 'text-base font-semibold leading-6' : 'text-2xl font-semibold leading-8'}
            >
              Clerical Review Queue
            </Title>
            {roundLabel && <Badge variant="outline" size="xs">{roundLabel}</Badge>}
            {isHoldout && (
              <Badge color="grape" variant="light" size="xs" data-testid="holdout-dataset-badge">
                Holdout Dataset (Quarantined from Training)
              </Badge>
            )}
            {isBridgeMode && (
              <Badge color="blue" variant="light" size="xs" data-testid="bridge-header-badge">
                Bridge Candidate Inspection
              </Badge>
            )}
            {isFocusMode && showQueueControls && totalPairs > 0 && queueSource && (
              <Badge variant="light" color="gray" size="xs" data-testid="focus-queue-source-badge">
                source: {queueSource}
              </Badge>
            )}
            <LttZoneBadge
              probability={activePairProbability}
              ltt={certifiedLtt}
              scoresVisible={showQueueControls && totalPairs > 0 && scoresVisible}
            />
            {showQueueControls &&
              totalPairs > 0 &&
              scoresVisible &&
              applyBetaInPreview &&
              !certifiedLtt &&
              activePairProbability !== null &&
              activePairProbability !== undefined &&
              Number.isFinite(activePairProbability) && (
                <Badge size="xs" color="blue" variant="light" data-testid="beta-calibrated-prob-badge">
                  Calibrated p: {(activePairProbability * 100).toFixed(1)}%
                </Badge>
              )}
            {showQueueControls && !isBlindLocked && betaCalibration && (
              <Badge size="xs" color="blue" variant="light" data-testid="beta-calibration-active-badge">
                Beta Calibration Active
              </Badge>
            )}
          </Group>
          <Group gap="xs" wrap="wrap" align="center">
            <Text size="xs" c="dimmed" {...(showQueueControls ? { ff: 'monospace', className: 'tabular-nums' } : {})}>
              {showQueueControls
                ? totalPairs > 0
                  ? `Pair ${String(Math.min(activePairIndex + 1, totalPairs))} of ${String(totalPairs)}`
                  : 'No pairs queued'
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
          {!isBlindLocked && betaCalibration && onApplyBetaInPreviewChange && (
            <Switch
              size="xs"
              label="Apply Beta in preview"
              checked={applyBetaInPreview}
              onChange={(e) => onApplyBetaInPreviewChange(e.currentTarget.checked)}
              data-testid="apply-beta-preview-switch"
            />
          )}
          {!isFocusMode && totalPairs > 0 && !isHoldout && !isBridgeMode && (
            <HoldoutSampleButton onHoldoutReady={onHoldoutReady} onError={onError} />
          )}
          {allCols.length > 0 && (
            <Menu shadow="md" width={220} closeOnItemClick={false}>
              <Menu.Target>
                <Button
                  size="xs"
                  variant="default"
                  data-testid="review-columns-dropdown"
                  leftSection={<Columns size={14} />}
                >
                  Columns ({(visCols ?? allCols).length}/{allCols.length})
                </Button>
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
                      <Check size={14} aria-hidden="true" className={checked ? 'opacity-100' : 'opacity-0'} />
                      <span>{c}</span>
                    </button>
                  );
                })}
              </Menu.Dropdown>
            </Menu>
          )}
          {isBlindLocked ? (
            <Tooltip
              label={
                'Blind review is enforced while a holdout dataset is active: ' +
                'confidence scores and match weights are hidden to prevent annotator bias.'
              }
            >
              <span className="inline-flex">
                <Button
                  size="xs"
                  variant="default"
                  data-testid="toggle-blind-scores-btn"
                  aria-pressed={false}
                  disabled
                  leftSection={<EyeOff size={14} />}
                >
                  Blind Mode (Locked)
                </Button>
              </span>
            </Tooltip>
          ) : (
            <Button
              size="xs"
              variant="default"
              data-testid="toggle-blind-scores-btn"
              aria-pressed={!hideScores}
              onClick={onToggleScores}
              leftSection={!hideScores ? <Eye size={14} /> : <EyeOff size={14} />}
            >
              {!hideScores ? 'Scores Visible' : 'Blind Mode (Hidden)'}
            </Button>
          )}
          <Button
            size="xs"
            variant="default"
            data-testid="toggle-focus-mode-btn"
            aria-pressed={isFocusMode}
            onClick={onToggleFocus}
            leftSection={isFocusMode ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
          >
            {isFocusMode ? 'Exit Focus' : 'Focus Mode'}
          </Button>
        </Group>
      )}
    </Group>
  );
}
