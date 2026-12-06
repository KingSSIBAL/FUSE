import React from 'react';
import { Button, Card, Group, Select, TextInput } from '@mantine/core';
import { Code2 } from 'lucide-react';
import type { ComparisonTemplate } from '@/api/generated/model';

interface ComparisonToolbarProps {
  hasClient: boolean;
  selectedCol: string;
  paletteOptions: Array<{ value: string; label: string }>;
  selectedComparator: string;
  onComparatorChange: (val: string) => void;
  paramsJson: string;
  onParamsJsonChange: (val: string) => void;
  compiling: boolean;
  onCompileComparator: () => void;
  templates: ComparisonTemplate[];
  selectedTemplateId: string | null;
  onTemplateChange: (val: string | null) => void;
  applyingTemplate: boolean;
  onApplyTemplate: () => void;
  onViewSplinkJson: () => void;
}

export function ComparisonToolbar({
  hasClient,
  selectedCol,
  paletteOptions,
  selectedComparator,
  onComparatorChange,
  paramsJson,
  onParamsJsonChange,
  compiling,
  onCompileComparator,
  templates,
  selectedTemplateId,
  onTemplateChange,
  applyingTemplate,
  onApplyTemplate,
  onViewSplinkJson,
}: ComparisonToolbarProps): React.JSX.Element {
  return (
    <Card withBorder radius="md" padding="sm">
      <Group gap="md" align="flex-end" wrap="wrap">
        <Group gap="xs" align="flex-end" style={{ flex: 1, minWidth: 260 }}>
          <Select
            size="xs"
            label="Splink 5 Comparator"
            aria-label="Splink comparator"
            searchable
            data={paletteOptions}
            value={selectedComparator}
            onChange={(v) => {
              if (v) onComparatorChange(v);
            }}
            style={{ flex: 1, minWidth: 180 }}
          />
          <TextInput
            size="xs"
            label="Params (JSON)"
            aria-label="Comparator params"
            placeholder='e.g. {"thresholds": [1, 2]}'
            value={paramsJson}
            onChange={(e) => onParamsJsonChange(e.currentTarget.value)}
            style={{ minWidth: 190 }}
          />
          <Button
            size="xs"
            variant="light"
            loading={compiling}
            disabled={!hasClient || !selectedCol || !selectedComparator}
            onClick={onCompileComparator}
          >
            Compile Comparator
          </Button>
        </Group>
        <Group gap="xs" align="flex-end" style={{ flex: 1, minWidth: 260 }}>
          <Select
            size="xs"
            label="Load Template"
            aria-label="Comparison template"
            placeholder="No templates"
            data={templates.map((t) => ({ value: t.id, label: t.name }))}
            value={selectedTemplateId}
            disabled={templates.length === 0}
            onChange={onTemplateChange}
            style={{ flex: 1, minWidth: 170 }}
          />
          <Button
            size="xs"
            variant="default"
            loading={applyingTemplate}
            disabled={!hasClient || !selectedTemplateId}
            onClick={onApplyTemplate}
          >
            Apply Template
          </Button>
          <Button
            size="xs"
            variant="default"
            data-testid="view-splink-json-btn"
            disabled={!hasClient}
            leftSection={<Code2 size={14} />}
            onClick={onViewSplinkJson}
          >
            View Splink JSON
          </Button>
        </Group>
      </Group>
    </Card>
  );
}
