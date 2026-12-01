import React from 'react';
import { Badge, Button, Group, Menu, Paper, Text, TextInput, Title, Tooltip } from '@mantine/core';
import { ArrowLeft, ArrowRight, Check, CheckSquare, Columns, Eye, EyeOff, HelpCircle, Maximize2, Minimize2, X } from 'lucide-react';
import { HoldoutSampleButton } from './HoldoutAndBridgeControls';

const FOCUS_SHORTCUTS: ReadonlyArray<readonly [string, string]> = [
  ['M', 'Match'],
  ['N', 'Non-match'],
  ['U', 'Unsure'],
  ['←/→', 'Prev/Next'],
  ['B', 'Toggle scores'],
  ['?', 'Shortcuts'],
  ['Esc', 'Exit focus'],
];

export function ReviewHeaderBar(p: {
  isFocusMode: boolean; roundLabel: string | null; isHoldout: boolean; isBridgeMode: boolean; showQueueControls: boolean;
  totalPairs: number; activePairIndex: number; allCols: string[]; visCols: string[] | null;
  onToggleCol: (col: string) => void; isBlindLocked: boolean; hideScores: boolean;
  onToggleScores: () => void; onToggleFocus: () => void; onHoldoutReady: (rid?: string | null) => void; onError: (msg: string) => void;
}): React.JSX.Element {
  const { isFocusMode, roundLabel, isHoldout, isBridgeMode, showQueueControls, totalPairs, activePairIndex, allCols, visCols, onToggleCol, isBlindLocked, hideScores, onToggleScores, onToggleFocus, onHoldoutReady, onError } = p;
  return (
    <Group justify="space-between" wrap="wrap" gap="sm" className="w-full">
      <Group gap="sm">
        <CheckSquare className="w-5 h-5 text-done shrink-0" />
        <div>
          <Group gap="xs"><Title order={1} className={isFocusMode ? 'text-base font-semibold leading-6' : 'text-2xl font-semibold leading-8'}>Clerical Review Queue</Title>{roundLabel && <Badge variant="outline" size="xs">{roundLabel}</Badge>}{isHoldout && <Badge color="grape" variant="light" size="xs" data-testid="holdout-dataset-badge">Holdout Dataset (Quarantined from Training)</Badge>}{isBridgeMode && <Badge color="blue" variant="light" size="xs" data-testid="bridge-header-badge">Bridge Candidate Inspection</Badge>}</Group>
          <Text size="xs" c="dimmed" {...(showQueueControls ? { ff: 'monospace', className: 'tabular-nums' } : {})}>{showQueueControls ? (totalPairs > 0 ? `Pair ${String(Math.min(activePairIndex + 1, totalPairs))} of ${String(totalPairs)}` : 'No pairs queued') : 'Review round convergence & model accuracy evaluation'}</Text>
        </div>
      </Group>
      {showQueueControls && (
        <Group gap="xs">
          {!isFocusMode && totalPairs > 0 && !isHoldout && !isBridgeMode && <HoldoutSampleButton onHoldoutReady={onHoldoutReady} onError={onError} />}
          {allCols.length > 0 && (
            <Menu shadow="md" width={220} closeOnItemClick={false}>
              <Menu.Target><Button size="xs" variant="default" data-testid="review-columns-dropdown" leftSection={<Columns size={14} />}>Columns ({(visCols ?? allCols).length}/{allCols.length})</Button></Menu.Target>
              <Menu.Dropdown>
                {allCols.map((c) => {
                  const checked = (visCols ?? allCols).includes(c);
                  return (
                    <button key={c} type="button" role="menuitemcheckbox" aria-checked={checked} data-menu-item className="w-full min-h-[28px] flex items-center gap-2 px-2 py-1.5 text-xs text-foreground rounded hover:bg-muted text-left" onClick={() => onToggleCol(c)}>
                      <Check size={14} aria-hidden="true" className={checked ? 'opacity-100' : 'opacity-0'} /><span>{c}</span>
                    </button>
                  );
                })}
              </Menu.Dropdown>
            </Menu>
          )}
          {isBlindLocked ? (
            <Tooltip label="Blind review is enforced while a holdout dataset is active: confidence scores and match weights are hidden to prevent annotator bias.">
              <span className="inline-flex"><Button size="xs" variant="default" data-testid="toggle-blind-scores-btn" aria-pressed={false} disabled leftSection={<EyeOff size={14} />}>Blind Mode (Locked)</Button></span>
            </Tooltip>
          ) : (
            <Button size="xs" variant="default" data-testid="toggle-blind-scores-btn" aria-pressed={!hideScores} onClick={onToggleScores} leftSection={!hideScores ? <Eye size={14} /> : <EyeOff size={14} />}>{!hideScores ? 'Scores Visible' : 'Blind Mode (Hidden)'}</Button>
          )}
          <Button size="xs" variant="default" data-testid="toggle-focus-mode-btn" aria-pressed={isFocusMode} onClick={onToggleFocus} leftSection={isFocusMode ? <Minimize2 size={14} /> : <Maximize2 size={14} />}>{isFocusMode ? 'Exit Focus' : 'Focus Mode'}</Button>
        </Group>
      )}
    </Group>
  );
}

export function FocusShortcutStrip(): React.JSX.Element {
  return (
    <div data-testid="focus-shortcut-strip" aria-label="Focus mode keyboard shortcuts" className="h-8 shrink-0 border-t border-border bg-muted px-4 flex items-center justify-between gap-3 text-xs text-muted-foreground overflow-x-auto whitespace-nowrap">
      <div className="flex items-center gap-3">
        {FOCUS_SHORTCUTS.map(([keyLabel, actionLabel], idx) => (
          <React.Fragment key={keyLabel}>
            {idx > 0 && <span aria-hidden="true" className="text-subtle">·</span>}
            <span className="inline-flex items-center gap-1.5"><kbd className="px-1.5 py-0.5 rounded bg-card border border-border font-mono text-xs text-foreground">{keyLabel}</kbd><span>{actionLabel}</span></span>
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
            <Group gap="xs"><EyeOff size={15} className="text-muted-foreground shrink-0" /><Text size="xs" fw={600}>{blindTitle}</Text></Group>
            <Text size="xs" c="dimmed">{blindHint}</Text>
          </Paper>
        )}
        <Paper withBorder p="xs" radius="md" className="shrink-0">
          <TextInput size="xs" label="Clerical review note" data-testid="review-note-input" placeholder="Add optional rationale for this pair..." value={noteValue} disabled={noteDisabled} onChange={(e) => onNoteChange(e.currentTarget.value)} />
        </Paper>
        <div className="shrink-0">{actionsSlot}</div>
      </div>
    </div>
  );
}

export function ReviewActionsBar(p: {
  onMatch: () => void; onNonMatch: () => void; onUnsure: () => void; onNext?: (() => void) | undefined; onPrev?: (() => void) | undefined;
  canPrev?: boolean | undefined; canNext?: boolean | undefined; currentDecision?: 'match' | 'non_match' | 'unsure' | null | undefined; disabled?: boolean | undefined;
}): React.JSX.Element {
  const { onMatch, onNonMatch, onUnsure, onNext, onPrev, canPrev = false, canNext = true, currentDecision = null, disabled = false } = p;
  const lbl = currentDecision === 'match' ? 'Match' : currentDecision === 'non_match' ? 'Non-Match' : currentDecision === 'unsure' ? 'Unsure' : null;
  const badgeTone = currentDecision === 'match' ? 'bg-match-tint text-match border-match/30' : currentDecision === 'non_match' ? 'bg-nonmatch-tint text-nonmatch border-nonmatch/30' : 'bg-unsure-tint text-unsure border-border';
  return (
    <Paper withBorder p="sm" radius="md">
      <Group justify="space-between" wrap="wrap" gap="sm">
        <Group gap="xs">
          <Button size="xs" variant="default" data-testid="decision-prev-btn" onClick={onPrev} disabled={!canPrev || disabled} leftSection={<ArrowLeft size={14} />}>Previous</Button>
          <Button size="xs" variant="default" data-testid="decision-next-btn" onClick={onNext} disabled={!canNext || disabled} rightSection={<ArrowRight size={14} />}>Next</Button>
          {lbl && (
            <span data-testid="current-decision-badge" className={`inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-semibold border ${badgeTone}`}>
              {currentDecision === 'match' ? <Check size={12} aria-hidden="true" /> : currentDecision === 'non_match' ? <X size={12} aria-hidden="true" /> : <HelpCircle size={12} aria-hidden="true" />}
              <span>Labeled: {lbl}</span>
            </span>
          )}
        </Group>
        <Group gap="xs">
          <Button size="xs" color="blue" data-testid="decision-match-btn" onClick={onMatch} disabled={disabled} leftSection={<Check size={15} />} className={`bg-match text-card hover:bg-match/90 font-semibold ${currentDecision === 'match' ? 'ring-2 ring-ring' : ''}`}>[M] Match</Button>
          <Button size="xs" color="orange" data-testid="decision-non-match-btn" onClick={onNonMatch} disabled={disabled} leftSection={<X size={15} />} className={`bg-nonmatch text-card hover:bg-nonmatch/90 font-semibold ${currentDecision === 'non_match' ? 'ring-2 ring-ring' : ''}`}>[N] Non-Match</Button>
          <Button size="xs" color="gray" variant="default" data-testid="decision-unsure-btn" onClick={onUnsure} disabled={disabled} leftSection={<HelpCircle size={15} />} className={`bg-unsure-tint text-unsure border-border hover:bg-muted font-semibold ${currentDecision === 'unsure' ? 'ring-2 ring-ring' : ''}`}>[U] Unsure</Button>
        </Group>
      </Group>
    </Paper>
  );
}
