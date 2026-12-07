import React from 'react';
import { Autocomplete, Button, Group, NativeSelect, Paper, SimpleGrid, Text, TextInput } from '@mantine/core';
import { FolderOpen, GitMerge, Play, RotateCcw } from 'lucide-react';
import type { IncrementalStats } from './incrementalUtils';

interface IncrementalRunCardProps {
  sourceNames: string[];
  sourceName: string;
  isSourceValid: boolean;
  onSourceNameChange: (val: string) => void;
  modelOptions: Array<{ value: string; label: string }>;
  modelVersion: string;
  onModelVersionChange: (val: string) => void;
  filePath: string;
  onFilePathChange: (val: string) => void;
  isRunning: boolean;
  canRun: boolean;
  onBrowseFile: () => void;
  onRun: () => void;
  stats: IncrementalStats;
  pendingCount: number;
}

export function IncrementalRunCard({
  sourceNames,
  sourceName,
  isSourceValid,
  onSourceNameChange,
  modelOptions,
  modelVersion,
  onModelVersionChange,
  filePath,
  onFilePathChange,
  isRunning,
  canRun,
  onBrowseFile,
  onRun,
  stats,
  pendingCount,
}: IncrementalRunCardProps): React.JSX.Element {
  return (
    <>
      <Paper withBorder p="sm" radius="md">
        <Group justify="space-between" wrap="wrap" gap="sm">
          <Group gap="xs">
            <GitMerge size={16} />
            <Text size="xs" fw={600}>
              Incremental Matching
            </Text>
          </Group>
          <Group gap="xs" wrap="wrap">
            <Autocomplete
              size="xs"
              w={170}
              aria-label="Delta source name"
              placeholder="Source name..."
              data={sourceNames}
              value={sourceName}
              error={!isSourceValid ? 'Use letters, digits, _' : undefined}
              onChange={onSourceNameChange}
            />
            <NativeSelect
              size="xs"
              w={150}
              aria-label="Incremental model version"
              data={[{ value: '', label: 'Active model' }, ...modelOptions]}
              value={modelVersion}
              onChange={(e) => onModelVersionChange(e.currentTarget.value)}
            />
            <TextInput
              size="xs"
              w={220}
              aria-label="Delta file path"
              placeholder="Select or paste delta file..."
              value={filePath}
              onChange={(e) => onFilePathChange(e.currentTarget.value)}
            />
            <Button
              size="xs"
              variant="default"
              disabled={isRunning}
              leftSection={<FolderOpen size={14} />}
              onClick={onBrowseFile}
            >
              Browse File...
            </Button>
            <Button
              size="xs"
              disabled={isRunning || !canRun}
              leftSection={isRunning ? <RotateCcw size={14} /> : <Play size={14} />}
              onClick={onRun}
            >
              {isRunning ? 'Matching Batch...' : 'Run Incremental Match'}
            </Button>
          </Group>
        </Group>
        <Text size="xs" c="dimmed" mt="xs">
          Incremental 1:1 (Single Best Links) is a touched-neighborhood greedy approximation; run full Re-cluster for
          global 1:1 exactness.
        </Text>
      </Paper>
      <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="sm">
        {[
          ['New Records Ingested', stats.newRecordsIngested.toLocaleString()],
          ['Directly Attached', stats.directlyAttached.toLocaleString()],
          ['New Singletons', stats.newSingletons.toLocaleString()],
          ['Ambiguous Bridges', String(pendingCount)],
        ].map(([l, v]) => (
          <Paper key={l} withBorder p="sm">
            <Text size="xs" c="dimmed" fw={600} tt="uppercase">
              {l}
            </Text>
            <Text size="xl" fw={700} ff="monospace">
              {v}
            </Text>
          </Paper>
        ))}
      </SimpleGrid>
    </>
  );
}
