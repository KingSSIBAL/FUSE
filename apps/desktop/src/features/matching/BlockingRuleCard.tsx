import React from 'react';
import { ActionIcon, Badge, Card, Code, Group, MultiSelect, Popover, Switch, Text } from '@mantine/core';
import { AlertTriangle, CheckCircle2, GripVertical, Layers, Trash2 } from 'lucide-react';
import type { SortableItemControls } from '@/components/common/SortableList';
import type { BlockingRuleItem } from './blockingRuleSql';

interface BlockingRuleCardProps {
  rule: BlockingRuleItem;
  controls: SortableItemControls;
  allCols: string[];
  onExplodeChange: (ruleId: string, vals: string[]) => void;
  onToggleEnabled: (ruleId: string) => void;
  onDelete: (ruleId: string) => void;
}

export function BlockingRuleCard({
  rule,
  controls: c,
  allCols,
  onExplodeChange,
  onToggleEnabled,
  onDelete,
}: BlockingRuleCardProps): React.JSX.Element {
  return (
    <Card
      role="listitem"
      className={rule.enabled ? '' : 'bg-muted/40 border-dashed'}
      withBorder
      padding="xs"
      radius="md"
    >
      <Group justify="space-between" wrap="nowrap" align="flex-start" gap="xs">
        <Group gap="xs" wrap="wrap" className="flex-1 min-w-0">
          <button
            type="button"
            {...c.dragHandleProps}
            className="cursor-grab text-muted-foreground hover:text-foreground p-1 min-w-[28px] min-h-[28px] shrink-0 inline-flex items-center justify-center rounded focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
            aria-label={`Drag rule ${rule.description || rule.id} to reorder`}
          >
            <GripVertical size={14} aria-hidden="true" />
          </button>
          <Text size="xs" ff="monospace" c="dimmed" className="shrink-0 tabular-nums">
            {c.index + 1}.
          </Text>
          <Text
            size="xs"
            fw={600}
            td={rule.enabled ? undefined : 'line-through'}
            className="truncate max-w-[220px]"
          >
            {rule.description}
          </Text>
          <Code
            fz="xs"
            title={rule.sql}
            className="truncate max-w-[280px] xl:max-w-[440px] inline-block align-bottom"
          >
            {rule.sql}
          </Code>
          <Badge
            size="xs"
            color={rule.isEquiJoinAnchored ? 'teal' : 'orange'}
            leftSection={rule.isEquiJoinAnchored ? <CheckCircle2 size={11} /> : <AlertTriangle size={11} />}
          >
            {rule.isEquiJoinAnchored ? 'Equi-Join Anchored' : 'Missing Equality Anchor'}
          </Badge>
          {rule.arraysToExplode?.length ? (
            <Badge size="xs" variant="light">
              explode: {rule.arraysToExplode.join(', ')}
            </Badge>
          ) : null}
          {rule.enabled && typeof rule.skewEstimate === 'number' && rule.skewEstimate >= 0.05 ? (
            <Badge
              size="xs"
              color={rule.skewEstimate >= 0.2 ? 'orange' : 'yellow'}
              variant="light"
              leftSection={<AlertTriangle size={11} aria-hidden="true" />}
              title={`Largest block contains ${(rule.skewEstimate * 100).toFixed(1)}% of records`}
            >
              {rule.skewEstimate >= 0.2 ? 'High Skew' : 'Skew Warning'} ({(rule.skewEstimate * 100).toFixed(1)}%)
            </Badge>
          ) : null}
          <Text size="xs" ff="monospace" fw={600} className="tabular-nums shrink-0">
            {rule.cachedPairsCount.toLocaleString()} pairs
          </Text>
        </Group>
        <Group gap={4} wrap="nowrap" className="shrink-0">
          {c.moveButtons}
          <Popover width={260} position="bottom-end" withArrow shadow="md">
            <Popover.Target>
              <ActionIcon
                variant={rule.arraysToExplode?.length ? 'light' : 'subtle'}
                color={rule.arraysToExplode?.length ? 'blue' : 'gray'}
                size="sm"
                aria-label={`Configure explode arrays for ${rule.description || rule.id}`}
                title="Configure arrays_to_explode"
              >
                <Layers size={14} aria-hidden="true" />
              </ActionIcon>
            </Popover.Target>
            <Popover.Dropdown>
              <MultiSelect
                size="xs"
                label="Explode array columns"
                description="Unnest array columns for O(N) blocking"
                placeholder="None"
                data={allCols}
                value={rule.arraysToExplode ?? []}
                onChange={(vals) => onExplodeChange(rule.id, vals)}
                clearable
                searchable
              />
            </Popover.Dropdown>
          </Popover>
          <Switch
            size="xs"
            checked={rule.enabled}
            aria-label={`Toggle rule ${rule.description || rule.id}`}
            onChange={() => onToggleEnabled(rule.id)}
          />
          <ActionIcon
            variant="subtle"
            color="red"
            size="sm"
            aria-label={`Delete ${rule.description || rule.id}`}
            onClick={() => onDelete(rule.id)}
          >
            <Trash2 size={14} aria-hidden="true" />
          </ActionIcon>
        </Group>
      </Group>
    </Card>
  );
}
