import React, { useState } from 'react';
import { ActionIcon, Badge, Button, Group, NativeSelect, Switch, Text, TextInput } from '@mantine/core';
import { GripVertical, Trash2 } from 'lucide-react';
import type { SortableItemControls } from '@/components/common/SortableList';
import { InlineLibraryPanel } from './InlineLibraryPanel';
import {
  type MacroStepConfig,
  paramStr,
  SELECT_PARAMS,
  STEP_DEFAULT_LABELS,
  STEP_DESCRIPTIONS,
} from './useMacroPipeline';

interface MacroStepItemCardProps {
  step: MacroStepConfig;
  controls: SortableItemControls;
  onUpdateParams: (id: string, p: Record<string, unknown>) => void;
  onCommitParams: () => void;
  onCommitOnEnter: (e: React.KeyboardEvent) => void;
  onToggleEnabled: (id: string) => void;
  onDelete: (id: string) => void;
  onLibraryChange?: (() => void) | undefined;
}

export function MacroStepItemCard({
  step,
  controls: ctrl,
  onUpdateParams,
  onCommitParams,
  onCommitOnEnter,
  onToggleEnabled,
  onDelete,
  onLibraryChange,
}: MacroStepItemCardProps): React.JSX.Element {
  const [libraryOpen, setLibraryOpen] = useState(false);
  const displayLabel = step.label || STEP_DEFAULT_LABELS[step.stepType] || step.stepType;
  const desc =
    (typeof step.params?.description === 'string' ? step.params.description : undefined) ??
    STEP_DESCRIPTIONS[step.stepType];
  const params = step.params ?? {};
  const selDef = SELECT_PARAMS[step.stepType];
  const sqlVal = paramStr(params.sql_expression ?? params.expression ?? params.sql);
  const synonymCategory = paramStr(params.category, 'company_suffixes');

  return (
    <div
      className={`p-2.5 rounded-lg border border-border flex flex-col gap-2 ${
        step.enabled ? 'bg-card' : 'bg-muted/40 border-dashed'
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <Group gap="xs" wrap="nowrap" className="min-w-0 flex-1">
        <button
          type="button"
          {...ctrl.dragHandleProps}
          className="cursor-grab text-muted-foreground hover:text-foreground p-1 min-w-[28px] min-h-[28px] inline-flex items-center justify-center rounded focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
          aria-label={`Drag step ${displayLabel}`}
        >
          <GripVertical className="w-4 h-4" />
        </button>
        <span className="text-xs font-mono text-muted-foreground w-4">{ctrl.index + 1}.</span>
        <div className="min-w-0 flex-1">
          <Group gap="xs">
            <Text size="xs" fw={600}>
              {displayLabel}
            </Text>
            <Badge size="xs" variant="outline">
              {step.stepType}
            </Badge>
          </Group>
          {desc && (
            <Text size="xs" c="dimmed">
              {desc}
            </Text>
          )}
          {selDef && (
            <Group gap="xs" mt={4}>
              <Text size="xs" c="dimmed">
                {selDef.label}
              </Text>
              <NativeSelect
                size="xs"
                aria-label={selDef.aria}
                value={paramStr(params[selDef.key], selDef.def)}
                data={selDef.data}
                onChange={(e) => {
                  onUpdateParams(step.id, { ...params, [selDef.key]: e.currentTarget.value });
                  onCommitParams();
                }}
              />
              {step.stepType === 'synonym_lookup' && (
                <Button
                  size="compact-xs"
                  variant={libraryOpen ? 'light' : 'default'}
                  aria-expanded={libraryOpen}
                  onClick={() => setLibraryOpen((open) => !open)}
                >
                  Edit Library
                </Button>
              )}
            </Group>
          )}
          {step.stepType === 'null_if' && (
            <TextInput
              size="xs"
              mt={4}
              aria-label="Values to nullify"
              value={paramStr(params.values, '""')}
              onChange={(e) => onUpdateParams(step.id, { ...params, values: e.currentTarget.value })}
              onBlur={onCommitParams}
              onKeyDown={onCommitOnEnter}
              className="max-w-xs font-mono"
            />
          )}
          {step.stepType === 'regex_replace' && (
            <Group gap="xs" mt={4}>
              <TextInput
                size="xs"
                aria-label="Regex pattern"
                placeholder="Pattern"
                value={paramStr(params.pattern)}
                onChange={(e) => onUpdateParams(step.id, { ...params, pattern: e.currentTarget.value })}
                onBlur={onCommitParams}
                onKeyDown={onCommitOnEnter}
                className="w-36 font-mono"
              />
              <TextInput
                size="xs"
                aria-label="Regex replacement"
                placeholder="Replacement"
                value={paramStr(params.replacement)}
                onChange={(e) => onUpdateParams(step.id, { ...params, replacement: e.currentTarget.value })}
                onBlur={onCommitParams}
                onKeyDown={onCommitOnEnter}
                className="w-28 font-mono"
              />
            </Group>
          )}
          {step.stepType === 'custom_sql' && (
            <TextInput
              size="xs"
              mt={4}
              aria-label="Custom SQL expression"
              placeholder="e.g. lower({col})"
              value={sqlVal}
              onChange={(e) => {
                const v = e.currentTarget.value;
                onUpdateParams(step.id, { ...params, sql_expression: v, expression: v, sql: v });
              }}
              onBlur={onCommitParams}
              onKeyDown={onCommitOnEnter}
              className="max-w-sm font-mono"
            />
          )}
        </div>
      </Group>
      <Group gap={4} wrap="nowrap">
        {ctrl.moveButtons}
        <Switch
          size="xs"
          checked={step.enabled}
          onChange={() => onToggleEnabled(step.id)}
          aria-label={`Toggle ${displayLabel}`}
        />
        <ActionIcon
          variant="subtle"
          color="red"
          size="sm"
          onClick={() => onDelete(step.id)}
          aria-label={`Delete ${displayLabel}`}
        >
          <Trash2 className="w-3.5 h-3.5" />
        </ActionIcon>
      </Group>
      </div>
      {step.stepType === 'synonym_lookup' && libraryOpen && (
        <InlineLibraryPanel
          category={synonymCategory}
          expanded={libraryOpen}
          onLibraryChange={onLibraryChange}
        />
      )}
    </div>
  );
}
