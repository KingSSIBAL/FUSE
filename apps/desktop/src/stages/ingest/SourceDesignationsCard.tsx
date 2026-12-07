import React from 'react';
import { Badge, Button, Card, Group, NativeSelect, Text, TextInput } from '@mantine/core';
import { FileText, Save } from 'lucide-react';
import type { LinkMode } from '@/state/useUIStore';
import type { SourceFileItem } from './ingestSourceHelpers';

export interface SourceDesignationsCardProps {
  sources: SourceFileItem[];
  selectedSource: string | null;
  linkMode: LinkMode;
  uniqueIdCol: string;
  truthCol: string;
  onSelectSource: (srcName: string | null) => void;
  onLinkModeChange: (nextMode: LinkMode) => void;
  onUniqueIdChange: (val: string) => void;
  onTruthColChange: (val: string) => void;
  onSaveDesignations: () => void;
}

export function SourceDesignationsCard({
  sources,
  selectedSource,
  linkMode,
  uniqueIdCol,
  truthCol,
  onSelectSource,
  onLinkModeChange,
  onUniqueIdChange,
  onTruthColChange,
  onSaveDesignations,
}: SourceDesignationsCardProps): React.JSX.Element {
  return (
    <>
      {sources.length > 1 && (
        <Group gap="xs">
          <Text size="xs" fw={600} c="dimmed">
            Target source:
          </Text>
          <Button
            size="compact-xs"
            variant={!selectedSource ? 'light' : 'default'}
            aria-pressed={!selectedSource}
            onClick={() => onSelectSource(null)}
          >
            All Sources
          </Button>
          {sources.map((s) => (
            <Button
              key={s.id}
              size="compact-xs"
              variant={selectedSource === s.name ? 'light' : 'default'}
              aria-pressed={selectedSource === s.name}
              onClick={() => onSelectSource(s.name)}
            >
              {s.name}
            </Button>
          ))}
        </Group>
      )}
      <Card withBorder padding="sm" radius="md">
        <Group justify="space-between" align="flex-end" wrap="wrap" gap="sm">
          <Group gap="sm" wrap="wrap" align="flex-end">
            <NativeSelect
              size="xs"
              label="Link Mode"
              data-testid="ingest-link-mode-select"
              value={linkMode}
              data={[
                { value: 'dedupe_only', label: 'Dedupe Only' },
                { value: 'link_only', label: 'Link Only' },
                { value: 'link_and_dedupe', label: 'Link & Dedupe' },
              ]}
              onChange={(e) => onLinkModeChange(e.currentTarget.value as LinkMode)}
            />
            <TextInput
              size="xs"
              label="Unique ID Column"
              data-testid="unique-id-input"
              value={uniqueIdCol}
              onChange={(e) => onUniqueIdChange(e.currentTarget.value)}
              placeholder="id"
              className="w-36 font-mono"
            />
            <TextInput
              size="xs"
              label="Ground-Truth Cluster Column (Optional)"
              data-testid="truth-column-input"
              value={truthCol}
              onChange={(e) => onTruthColChange(e.currentTarget.value)}
              placeholder="e.g. cluster or entity_id"
              className="w-56 font-mono"
            />
          </Group>
          <Button
            size="xs"
            variant="default"
            data-testid="save-column-designations-btn"
            leftSection={<Save className="w-3.5 h-3.5" />}
            onClick={onSaveDesignations}
          >
            Save Designations
          </Button>
        </Group>
      </Card>
    </>
  );
}

export function ConfiguredSourcesCard({ sources }: { sources: SourceFileItem[] }): React.JSX.Element | null {
  if (sources.length === 0) return null;
  return (
    <Card withBorder padding="sm" radius="md">
      <Text size="xs" fw={600} mb="xs">
        Configured Data Sources ({sources.length})
      </Text>
      <div className="divide-y divide-border">
        {sources.map((s) => (
          <Group key={s.id} justify="space-between" py="xs" wrap="nowrap">
            <Group gap="xs" wrap="nowrap" className="min-w-0">
              <FileText className="w-4 h-4 text-primary shrink-0" />
              <div className="min-w-0">
                <Group gap={6}>
                  <Text size="xs" fw={500}>
                    {s.name}
                  </Text>
                  <Badge size="xs" variant="outline">
                    {s.format.toUpperCase()}
                  </Badge>
                </Group>
                <Text size="xs" c="dimmed" truncate className="font-mono">
                  {s.path}
                </Text>
              </div>
            </Group>
            <div className="text-right text-xs font-mono tabular-nums text-muted-foreground shrink-0">
              <div>{s.rowCount !== undefined ? s.rowCount.toLocaleString() : 'Unknown'} rows</div>
              <div>{(s.sizeBytes / 1024).toFixed(0)} KB</div>
            </div>
          </Group>
        ))}
      </div>
    </Card>
  );
}
