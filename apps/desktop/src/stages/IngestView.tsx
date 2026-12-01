/* eslint-disable react-refresh/only-export-components */
import React from 'react';
import { Group, Tabs, Text, Title } from '@mantine/core';
import { Activity, BookOpen, Database, Link2, Wand2 } from 'lucide-react';
import { useUIStore } from '@/state/useUIStore';
import { LibrariesEditor } from '@/features/ingest/LibrariesEditor';
import { MacroStepChain } from '@/features/normalize/MacroStepChain';
import { FilePickerIngest } from './ingest/FilePickerIngest';
import { ColumnMappingEditor } from './ingest/ColumnMappingEditor';
import { ProfileView } from './ingest/ProfileView';
import {
  buildLoadedPairs,
  findDuplicateRightColumns,
  pairsToMappingRecords,
  useColumnMappings,
} from './ingest/useColumnMappings';
import type { ColumnMappingPair, ColumnProfileData, SourceFileItem } from './ingest/ingestTypes';

export {
  buildLoadedPairs,
  ColumnMappingEditor,
  FilePickerIngest,
  findDuplicateRightColumns,
  pairsToMappingRecords,
  ProfileView,
  useColumnMappings,
};
export type { ColumnMappingPair, ColumnProfileData, SourceFileItem };

export function IngestView(): React.JSX.Element {
  const ingestSubStep = useUIStore((s) => s.activeSubStep.ingest);
  const setActiveSubStep = useUIStore((s) => s.setActiveSubStep);
  const showMapping = useUIStore((s) => s.projectMetadata?.linkMode) !== 'dedupe_only';
  const selectedProject = useUIStore((s) => s.selectedProject);
  const rawTab = ingestSubStep || 'sources';
  const currentTab = rawTab === 'diff' ? 'macros' : rawTab === 'mapping' && !showMapping ? 'sources' : rawTab;

  return (
    <div className="space-y-4">
      <div className="pb-2 border-b border-border">
        <Group gap="xs">
          <Database className="w-5 h-5 text-primary shrink-0" aria-hidden="true" />
          <Title order={1} fz={24} lh="32px" fw={600} className="text-foreground">Data Ingestion &amp; Normalization</Title>
        </Group>
        <Text size="xs" c="dimmed" mt={2}>Configure data sources, column profiling, cross-table column mapping, and cleaning pipelines</Text>
      </div>
      <Tabs value={currentTab} onChange={(val) => val && setActiveSubStep('ingest', val)} keepMounted={false}>
        <Tabs.List>
          <Tabs.Tab value="sources" leftSection={<Database className="w-3.5 h-3.5" />}>Sources</Tabs.Tab>
          {showMapping && <Tabs.Tab value="mapping" leftSection={<Link2 className="w-3.5 h-3.5" />}>Mapping</Tabs.Tab>}
          <Tabs.Tab value="profile" leftSection={<Activity className="w-3.5 h-3.5" />}>Profile</Tabs.Tab>
          <Tabs.Tab value="macros" leftSection={<Wand2 className="w-3.5 h-3.5" />}>Macro Chain</Tabs.Tab>
          <Tabs.Tab value="libraries" leftSection={<BookOpen className="w-3.5 h-3.5" />}>Libraries</Tabs.Tab>
        </Tabs.List>
        <Tabs.Panel value="sources" pt="sm"><FilePickerIngest /></Tabs.Panel>
        <Tabs.Panel value="mapping" pt="sm"><ColumnMappingEditor /></Tabs.Panel>
        <Tabs.Panel value="profile" pt="sm"><ProfileView key={selectedProject ?? 'none'} /></Tabs.Panel>
        <Tabs.Panel value="macros" pt="sm"><MacroStepChain /></Tabs.Panel>
        <Tabs.Panel value="libraries" pt="sm"><LibrariesEditor /></Tabs.Panel>
      </Tabs>
    </div>
  );
}
