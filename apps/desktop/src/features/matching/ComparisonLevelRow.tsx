import React from 'react';
import { ActionIcon, Badge, Card, Code, Group, NumberInput, Switch, Text } from '@mantine/core';
import { GripVertical, Trash2 } from 'lucide-react';
import type { SortableItemControls } from '@/components/common/SortableList';
import { type ComparisonLevelItem, isValidProb } from './comparisonLevelBuilders';
import { inferTfColumnFromSql, isExactComparisonLevel } from './comparisonLevelEnvelope';

interface ComparisonLevelRowProps {
  level: ComparisonLevelItem;
  controls: SortableItemControls;
  selectedCol: string;
  probDrafts: Record<string, string | number>;
  onUpdateLevel: (id: string, patch: Partial<ComparisonLevelItem>) => void;
  onProbChange: (level: ComparisonLevelItem, kind: 'm' | 'u', val: string | number) => void;
  onClearProbDraft: (key: string) => void;
  onDeleteLevel: (id: string) => void;
}

export function ComparisonLevelRow({
  level,
  controls: c,
  selectedCol,
  probDrafts,
  onUpdateLevel,
  onProbChange,
  onClearProbDraft,
  onDeleteLevel,
}: ComparisonLevelRowProps): React.JSX.Element {
  const weightText = level.matchWeight > 0 ? `+${level.matchWeight.toFixed(1)}` : level.matchWeight.toFixed(1);
  const showTfSwitch =
    !c.isPinned &&
    (isExactComparisonLevel(
      level.tfAdjustmentColumn || inferTfColumnFromSql(level.sqlCondition) || selectedCol,
      level.sqlCondition,
    ) ||
      Boolean(level.tfAdjustment));

  return (
    <Card withBorder padding="xs" radius="md">
      <Group justify="space-between" wrap="nowrap" align="flex-start" gap="xs">
        <Group gap="xs" wrap="wrap" className="flex-1 min-w-0">
          {!c.isPinned ? (
            <button
              type="button"
              {...c.dragHandleProps}
              className="cursor-grab text-muted-foreground hover:text-foreground p-1 min-w-[28px] min-h-[28px] shrink-0 inline-flex items-center justify-center rounded focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
              aria-label={`Drag level ${level.label} to reorder`}
            >
              <GripVertical size={14} aria-hidden="true" />
            </button>
          ) : (
            <div className="w-7 shrink-0" />
          )}
          <Text size="xs" ff="monospace" c="dimmed" className="shrink-0 tabular-nums">
            {c.index + 1}.
          </Text>
          <Text size="xs" fw={600} className="truncate max-w-[200px]">
            {level.label}
          </Text>
          {!level.isTerminalElse ? (
            <Code
              fz="xs"
              title={level.sqlCondition}
              className="truncate max-w-[280px] xl:max-w-[440px] inline-block align-bottom"
            >
              {level.sqlCondition}
            </Code>
          ) : null}
          {level.isSentinelHoisted ? (
            <Badge size="xs" variant="light">
              Null Level
            </Badge>
          ) : null}
          {level.isTerminalElse ? (
            <Badge size="xs" color="gray" variant="outline">
              Terminal ELSE
            </Badge>
          ) : null}
          {level.tfAdjustment ? (
            <Badge size="xs" color="blue" variant="light">
              TF
            </Badge>
          ) : null}
        </Group>
        <Group gap={4} wrap="nowrap" className="shrink-0">
          <Badge
            size="sm"
            color={level.matchWeight > 0 ? 'blue' : level.matchWeight < 0 ? 'orange' : 'gray'}
            variant="light"
            className="tabular-nums"
            aria-label={`Match weight ${weightText}`}
          >
            {weightText}
          </Badge>
          {showTfSwitch ? (
            <Switch
              size="xs"
              label="TF"
              checked={Boolean(level.tfAdjustment)}
              aria-label={`Toggle TF adjustment on level ${c.index + 1}`}
              onChange={(e) => {
                const checked = e.currentTarget.checked;
                const nextTfCol = checked
                  ? level.tfAdjustmentColumn || inferTfColumnFromSql(level.sqlCondition) || selectedCol
                  : undefined;
                onUpdateLevel(level.id, {
                  tfAdjustment: checked,
                  tfAdjustmentColumn:
                    checked && (nextTfCol !== selectedCol || Boolean(level.tfAdjustmentColumn))
                      ? nextTfCol
                      : undefined,
                });
              }}
            />
          ) : null}
          {c.moveButtons}
          {!c.isPinned && c.total > 3 ? (
            <ActionIcon
              variant="subtle"
              color="red"
              size="sm"
              aria-label={`Delete level ${c.index + 1} (${level.label})`}
              onClick={() => onDeleteLevel(level.id)}
            >
              <Trash2 size={14} aria-hidden="true" />
            </ActionIcon>
          ) : null}
        </Group>
      </Group>
      {!level.isSentinelHoisted ? (
        <Group gap="sm" mt={6} pl={32} align="flex-end" wrap="wrap">
          <NumberInput
            size="xs"
            w={100}
            label="m"
            placeholder="auto"
            min={0.000001}
            max={0.999999}
            step={0.01}
            decimalScale={6}
            clampBehavior="none"
            aria-label="m probability"
            value={probDrafts[`${level.id}:m`] ?? (isValidProb(level.mProbability) ? level.mProbability : '')}
            onChange={(val) => onProbChange(level, 'm', val)}
            onBlur={() => onClearProbDraft(`${level.id}:m`)}
          />
          <Switch
            size="xs"
            label="Fix m"
            disabled={!isValidProb(level.mProbability)}
            checked={isValidProb(level.mProbability) && Boolean(level.fixMProbability)}
            aria-label={`Fix m probability on level ${c.index + 1}`}
            onChange={(e) => onUpdateLevel(level.id, { fixMProbability: e.currentTarget.checked })}
          />
          <NumberInput
            size="xs"
            w={100}
            label="u"
            placeholder="auto"
            min={0.000001}
            max={0.999999}
            step={0.01}
            decimalScale={6}
            clampBehavior="none"
            aria-label="u probability"
            value={probDrafts[`${level.id}:u`] ?? (isValidProb(level.uProbability) ? level.uProbability : '')}
            onChange={(val) => onProbChange(level, 'u', val)}
            onBlur={() => onClearProbDraft(`${level.id}:u`)}
          />
          <Switch
            size="xs"
            label="Fix u"
            disabled={!isValidProb(level.uProbability)}
            checked={isValidProb(level.uProbability) && Boolean(level.fixUProbability)}
            aria-label={`Fix u probability on level ${c.index + 1}`}
            onChange={(e) => onUpdateLevel(level.id, { fixUProbability: e.currentTarget.checked })}
          />
          {level.tfAdjustment ? (
            <>
              <NumberInput
                size="xs"
                w={100}
                label="TF weight"
                placeholder="1.0"
                min={0}
                max={1}
                step={0.1}
                decimalScale={2}
                aria-label={`TF adjustment weight on level ${c.index + 1}`}
                value={level.tfAdjustmentWeight ?? ''}
                onChange={(val) =>
                  onUpdateLevel(level.id, {
                    tfAdjustmentWeight: typeof val === 'number' && Number.isFinite(val) ? val : undefined,
                  })
                }
              />
              <NumberInput
                size="xs"
                w={110}
                label="TF min u"
                placeholder="0.001"
                min={0}
                max={1}
                step={0.001}
                decimalScale={4}
                aria-label={`TF minimum u value on level ${c.index + 1}`}
                value={level.tfMinimumUValue ?? ''}
                onChange={(val) =>
                  onUpdateLevel(level.id, {
                    tfMinimumUValue: typeof val === 'number' && Number.isFinite(val) ? val : undefined,
                  })
                }
              />
            </>
          ) : null}
        </Group>
      ) : null}
    </Card>
  );
}
