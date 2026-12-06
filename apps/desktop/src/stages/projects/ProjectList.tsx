import React, { useState } from 'react';
import { Badge, Button, Card, Group, SimpleGrid, Stack, Text, TextInput } from '@mantine/core';
import { AlertCircle, ArrowUpRight, CheckCircle, Clock, Folder, FolderOpen, FolderPlus, Hash, Search } from 'lucide-react';
import { useUIStore } from '@/state/useUIStore';
import { MODE_LABELS, type ProjectCardItem } from './projectHelpers';

export interface ProjectListProps {
  projects: ProjectCardItem[];
  onNewProject: () => void;
  onOpenDirectory?: ((directPath?: string) => void) | undefined;
  onOpenBenchmark?: (() => void) | undefined;
  isOpeningProject?: boolean | undefined;
}

export function ProjectList({
  projects,
  onNewProject,
  onOpenDirectory,
  onOpenBenchmark,
  isOpeningProject = false,
}: ProjectListProps): React.JSX.Element {
  const [searchTerm, setSearchTerm] = useState('');
  const selectedProject = useUIStore((s) => s.selectedProject);
  const setActiveStage = useUIStore((s) => s.setActiveStage);
  const q = searchTerm.toLowerCase();
  const filtered = projects.filter(
    (p) => p.name.toLowerCase().includes(q) || (p.path || '').toLowerCase().includes(q),
  );
  const handleOpen = (project: ProjectCardItem) => {
    if (isOpeningProject) return;
    if (selectedProject === project.id) {
      setActiveStage('ingest', 'sources');
      return;
    }
    if (project.path) onOpenDirectory?.(project.path);
  };

  return (
    <Stack gap="md">
      <Group justify="space-between" wrap="wrap" gap="sm">
        <TextInput
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.currentTarget.value)}
          placeholder="Filter projects by name or path..."
          aria-label="Filter projects"
          leftSection={<Search className="w-4 h-4" />}
          size="xs"
          className="flex-1 max-w-sm"
        />
        <Group gap="xs">
          {onOpenBenchmark && (
            <Button
              size="xs"
              variant="light"
              data-testid="open-preset-modal-btn"
              disabled={isOpeningProject}
              onClick={onOpenBenchmark}
              aria-haspopup="dialog"
            >
              Try a Splink 5 Preset
            </Button>
          )}
          {onOpenDirectory && (
            <Button
              size="xs"
              variant="default"
              disabled={isOpeningProject}
              leftSection={<FolderOpen className="w-3.5 h-3.5" />}
              onClick={() => onOpenDirectory()}
            >
              Open Folder
            </Button>
          )}
          <Button
            size="xs"
            data-testid="new-project-btn"
            leftSection={<FolderPlus className="w-3.5 h-3.5" />}
            onClick={onNewProject}
            aria-haspopup="dialog"
            aria-label="Create new project"
          >
            New Project
          </Button>
        </Group>
      </Group>
      {filtered.length > 0 ? (
        <SimpleGrid cols={{ base: 1, md: 2, lg: 3 }} spacing="md">
          {filtered.map((p) => {
            const statusText = p.hasClusters
              ? 'Export Ready'
              : p.hasModel
                ? `Model v${String(p.activeModelVersion ?? 1)}`
                : p.isProfiled
                  ? 'Profiled'
                  : 'Draft Workspace';
            const countText =
              p.totalRows !== undefined
                ? p.totalRows.toLocaleString()
                : p.labelCount > 0
                  ? `${String(p.labelCount)} labels`
                  : 'Empty';
            return (
              <Card
                key={p.id}
                withBorder
                padding="sm"
                radius="md"
                className={selectedProject === p.id ? 'border-primary ring-1 ring-primary/40' : ''}
              >
                <Group justify="space-between" wrap="nowrap" mb={4}>
                  <Group gap={6} wrap="nowrap" className="min-w-0">
                    <Folder className="w-4 h-4 text-primary shrink-0" />
                    <Text size="sm" fw={600} truncate>
                      {p.name}
                    </Text>
                  </Group>
                  <Badge variant="outline" size="xs">
                    {MODE_LABELS[p.linkMode]}
                  </Badge>
                </Group>
                <Text size="xs" c="dimmed" truncate className="font-mono" mb="xs">
                  {p.path || 'In-Memory Project'}
                </Text>
                <Group
                  justify="space-between"
                  pt="xs"
                  className="border-t border-border text-xs text-muted-foreground"
                >
                  <span className="inline-flex items-center gap-1 font-mono tabular-nums">
                    <Hash className="w-3.5 h-3.5" />
                    {countText}
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <Clock className="w-3.5 h-3.5" />
                    {p.lastOpened || 'Recent'}
                  </span>
                </Group>
                <Group justify="space-between" mt="xs">
                  <span className="inline-flex items-center gap-1 text-xs font-medium">
                    {p.hasClusters || p.hasModel || p.isProfiled ? (
                      <CheckCircle className="w-3.5 h-3.5 text-primary" />
                    ) : (
                      <AlertCircle className="w-3.5 h-3.5 text-muted-foreground" />
                    )}
                    {statusText}
                  </span>
                  <Button
                    size="compact-xs"
                    variant="default"
                    disabled={isOpeningProject}
                    rightSection={<ArrowUpRight className="w-3 h-3" />}
                    onClick={() => {
                      handleOpen(p);
                    }}
                  >
                    Open
                  </Button>
                </Group>
              </Card>
            );
          })}
        </SimpleGrid>
      ) : (
        <Card withBorder padding="xl" radius="md" className="text-center">
          <FolderOpen className="w-8 h-8 mx-auto text-muted-foreground mb-2" />
          <Text size="sm" fw={600}>
            No projects found
          </Text>
          <Text size="xs" c="dimmed" mt={4}>
            {searchTerm
              ? 'No projects matched your search criteria.'
              : 'Start with New Project above, or try a Splink 5 preset to explore with sample data.'}
          </Text>
        </Card>
      )}
    </Stack>
  );
}
