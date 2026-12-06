/* eslint-disable react-refresh/only-export-components */
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Button, Card, Group, NativeSelect, NumberInput, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import { AlertTriangle, FolderOpen, HelpCircle, LogOut, RefreshCw } from 'lucide-react';
import { unwrap } from '@/api/client';
import { listProjectDatasetsApiV1ProjectsDatasetsGet } from '@/api/generated/endpoints';
import type { BenchmarkDatasetInfo } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { IntroDialog } from '@/components/onboarding/IntroDialog';
import { PipelineVisualizer } from '@/components/pipeline/PipelineVisualizer';
import { useEngine } from '@/context/EngineContext';
import {
  clampSeed,
  closeActiveWorkspace,
  persistLinkModeChange,
  persistSeedChange,
  useUIStore,
  type LinkMode,
} from '@/state/useUIStore';
import { NewProjectWizard, type NewProjectWizardProps } from './projects/NewProjectWizard';
import { PresetModal } from './projects/PresetModal';
import { ProjectList, type ProjectListProps } from './projects/ProjectList';
import {
  normalizePath,
  parseMode,
  SPLINK_PRESETS,
  syncReviewer,
  type ProjectCardItem,
  type SplinkPreset,
} from './projects/projectHelpers';
import { SystemGovernorCards } from './projects/SystemGovernorCards';
import { useProjectsLoader } from './projects/useProjectsLoader';

export {
  NewProjectWizard,
  ProjectList,
  SPLINK_PRESETS,
  SystemGovernorCards,
  normalizePath,
  useProjectsLoader,
  type NewProjectWizardProps,
  type ProjectCardItem,
  type ProjectListProps,
  type SplinkPreset,
};

export function ProjectsView(): React.JSX.Element {
  const { status, retryConnect, error, client } = useEngine();
  const queryClient = useQueryClient();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const projectMetadata = useUIStore((s) => s.projectMetadata);
  const projectsSubStep = useUIStore((s) => s.activeSubStep.projects);
  const activeModal = useUIStore((s) => s.activeModal);
  const [showIntro, setShowIntro] = useState(false);
  const [showNewWizard, setShowNewWizard] = useState(false);
  const [showPresetModal, setShowPresetModal] = useState(false);
  const [isClosing, setIsClosing] = useState(false);
  const {
    projectsList,
    loadingPresetId,
    isOpeningProject,
    handleLoadPreset,
    handleOpenDirectory,
    isLoading,
    isError,
    error: projectsError,
    refetch,
    isRefetching,
  } = useProjectsLoader(client);

  const activeSeed = projectMetadata?.seed ?? 42;
  const [draftSeed, setDraftSeed] = useState<number | string>(activeSeed);
  useEffect(() => {
    setDraftSeed(activeSeed);
  }, [selectedProject, activeSeed]);
  const commitDraftSeed = () => {
    const num = typeof draftSeed === 'number' ? draftSeed : draftSeed.trim() === '' ? Number.NaN : Number(draftSeed);
    const next = Number.isFinite(num) ? clampSeed(num) : activeSeed;
    setDraftSeed(next);
    void persistSeedChange(client, next, queryClient);
  };
  const commitDraftSeedRef = useRef(commitDraftSeed);
  commitDraftSeedRef.current = commitDraftSeed;
  useEffect(() => {
    const onSave = (e: Event) => {
      if (
        useUIStore.getState().activeModal !== null ||
        showNewWizard ||
        showPresetModal ||
        showIntro ||
        !selectedProject ||
        !projectMetadata
      ) {
        return;
      }
      e.preventDefault();
      commitDraftSeedRef.current();
    };
    window.addEventListener('fuse:save-active', onSave);
    return () => {
      window.removeEventListener('fuse:save-active', onSave);
    };
  }, [showNewWizard, showPresetModal, showIntro, selectedProject, projectMetadata]);

  useEffect(() => {
    try {
      if (!localStorage.getItem('fuse_intro_completed')) setShowIntro(true);
    } catch {
      setShowIntro(true);
    }
  }, []);

  const handleCloseWorkspace = async () => {
    setIsClosing(true);
    try {
      await closeActiveWorkspace(client, queryClient);
    } finally {
      setIsClosing(false);
    }
  };

  const projects: ProjectCardItem[] =
    selectedProject && projectMetadata
      ? [
          { ...projectMetadata, lastOpened: 'Active session' },
          ...projectsList.filter(
            (p) =>
              p.id !== selectedProject &&
              (!projectMetadata.path || normalizePath(p.path) !== normalizePath(projectMetadata.path)),
          ),
        ]
      : projectsList;
  const closePreset = () => {
    setShowPresetModal(false);
    useUIStore.getState().closeModal();
  };
  const presetModalOpen = showPresetModal || activeModal === 'splink_preset';
  const { data: serverDatasets } = useQuery<BenchmarkDatasetInfo[]>({
    queryKey: [...queryKeys.projects.list(), 'datasets'],
    enabled: Boolean(client) && presetModalOpen,
    retry: false,
    queryFn: async () => (client ? unwrap(await listProjectDatasetsApiV1ProjectsDatasetsGet({ client })) : []),
  });
  const presets = useMemo<readonly SplinkPreset[]>(() => {
    if (!Array.isArray(serverDatasets) || serverDatasets.length === 0) return SPLINK_PRESETS;
    const byId = new Map(SPLINK_PRESETS.map((p) => [p.id, p]));
    return serverDatasets.map((d) => {
      const fb = byId.get(d.name);
      return {
        id: d.name,
        title: fb?.title ?? d.name,
        desc: d.description || fb?.desc || '',
        linkMode: d.mode ? parseMode(d.mode) : (fb?.linkMode ?? 'dedupe_only'),
        rows: typeof d.row_count === 'number' && d.row_count > 0 ? d.row_count : (fb?.rows ?? 0),
        clusters: typeof d.cluster_count === 'number' && d.cluster_count >= 0 ? d.cluster_count : (fb?.clusters ?? 0),
      };
    });
  }, [serverDatasets]);

  return (
    <Stack gap="lg">
      <IntroDialog isOpen={showIntro} onClose={() => setShowIntro(false)} onComplete={syncReviewer} />
      <NewProjectWizard
        isOpen={showNewWizard || activeModal === 'new_project'}
        onClose={() => {
          setShowNewWizard(false);
          useUIStore.getState().closeModal();
        }}
      />
      <PresetModal
        opened={presetModalOpen}
        onClose={closePreset}
        presets={presets}
        isOpeningProject={isOpeningProject}
        loadingPresetId={loadingPresetId}
        onLoadPreset={(p) => void handleLoadPreset(p, () => setShowPresetModal(false))}
      />
      {status === 'error' && (
        <Card withBorder padding="sm" role="alert" className="border-destructive/40 bg-destructive-tint">
          <Group justify="space-between">
            <Group gap="sm">
              <AlertTriangle className="w-5 h-5 text-destructive shrink-0" />
              <div>
                <Text size="sm" fw={600} c="red">
                  Failed to establish connection with FUSE Engine
                </Text>
                <Text size="xs" c="dimmed">
                  {error?.message}
                </Text>
              </div>
            </Group>
            <Button
              color="red"
              size="xs"
              leftSection={<RefreshCw className="w-3.5 h-3.5" />}
              onClick={() => void retryConnect()}
            >
              Retry Connection
            </Button>
          </Group>
        </Card>
      )}
      <Group justify="space-between" pb="xs" className="border-b border-border">
        <div>
          <Group gap="xs">
            <FolderOpen className="w-5 h-5 text-primary shrink-0" aria-hidden="true" />
            <Title order={1} fz={24} lh="32px" fw={600} className="text-foreground">
              Workspaces &amp; Projects
            </Title>
          </Group>
          <Text size="xs" c="dimmed">
            Offline entity resolution workbench:{' '}
            <GlossaryTerm term="dedupe_only">deduplication</GlossaryTerm>,{' '}
            <GlossaryTerm term="link_only">probabilistic linkage</GlossaryTerm>, and active learning
          </Text>
        </div>
        <Group gap="xs">
          <Button
            variant="default"
            size="xs"
            onClick={() => void refetch()}
            disabled={isLoading || isRefetching}
            aria-label="Refresh projects list"
            leftSection={<RefreshCw className={`w-3.5 h-3.5 ${isLoading || isRefetching ? 'animate-spin' : ''}`} />}
          >
            Refresh
          </Button>
          <Button
            variant="default"
            size="xs"
            onClick={() => setShowIntro(true)}
            aria-haspopup="dialog"
            aria-expanded={showIntro}
            aria-label="Open FUSE Tour dialog"
            leftSection={<HelpCircle className="w-3.5 h-3.5 text-primary" />}
          >
            FUSE Tour
          </Button>
        </Group>
      </Group>
      {selectedProject && projectMetadata && (
        <Card withBorder padding="sm" radius="md">
          <Group justify="space-between" mb={4} wrap="wrap" gap="xs">
            <Title order={2} fz={18} lh="28px" fw={600}>
              Active Workspace: {projectMetadata.name}
            </Title>
            <Group gap="xs">
              <Text size="xs" c="dimmed" className="font-mono">
                Mode: <GlossaryTerm term={projectMetadata.linkMode} displayText={projectMetadata.linkMode} />
              </Text>
              <NativeSelect
                size="xs"
                aria-label="Active workspace link mode"
                data-testid="active-project-link-mode-select"
                value={projectMetadata.linkMode}
                data={['dedupe_only', 'link_only', 'link_and_dedupe']}
                onChange={(e) => void persistLinkModeChange(client, e.currentTarget.value as LinkMode)}
              />
              <Text size="xs" c="dimmed" className="font-mono">
                Seed:
              </Text>
              <NumberInput
                size="xs"
                w={110}
                min={0}
                max={2147483647}
                allowDecimal={false}
                hideControls
                aria-label="Active workspace random seed"
                data-testid="active-project-seed-input"
                value={draftSeed}
                onChange={setDraftSeed}
                onBlur={commitDraftSeed}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    commitDraftSeed();
                  }
                }}
              />
              <Button
                size="xs"
                variant="default"
                data-testid="close-workspace-btn"
                loading={isClosing}
                leftSection={<LogOut className="w-3.5 h-3.5" />}
                onClick={() => void handleCloseWorkspace()}
              >
                Close Workspace
              </Button>
            </Group>
          </Group>
          <Text size="xs" c="dimmed" className="font-mono" mb="xs">
            Path: {projectMetadata.path || 'In-Memory'}
          </Text>
          <div className="min-h-[14rem] w-full rounded-lg bg-muted/80 border border-border">
            <PipelineVisualizer
              activeStage="projects"
              onStageSelect={(st) => useUIStore.getState().setActiveStage(st)}
            />
          </div>
        </Card>
      )}
      {isLoading && projects.length === 0 ? (
        <div role="status" aria-live="polite" aria-label="Loading projects...">
          <span className="sr-only">Loading projects...</span>
          <SimpleGrid cols={{ base: 1, md: 2, lg: 3 }} spacing="md">
            {[0, 1, 2].map((idx) => (
              <Card key={idx} withBorder padding="sm" radius="md" aria-hidden="true">
                <div className="h-4 w-2/3 rounded bg-muted mb-2" />
                <div className="h-3 w-4/5 rounded bg-muted/70 mb-3" />
                <div className="h-3 w-1/2 rounded bg-muted/70 pt-2" />
              </Card>
            ))}
          </SimpleGrid>
        </div>
      ) : isError ? (
        <Card withBorder padding="sm" role="alert" className="border-destructive/40">
          <Group justify="space-between">
            <Text size="xs" c="red">
              {projectsError instanceof Error ? projectsError.message : 'Failed to load projects.'}
            </Text>
            <Button color="red" size="xs" onClick={() => void refetch()}>
              Retry
            </Button>
          </Group>
        </Card>
      ) : (
        <ProjectList
          projects={projects}
          isOpeningProject={isOpeningProject}
          onNewProject={() => setShowNewWizard(true)}
          onOpenBenchmark={() => setShowPresetModal(true)}
          onOpenDirectory={(p) => void handleOpenDirectory(p)}
        />
      )}
      <details open={projectsSubStep === 'settings'} className="pt-2">
        <summary className="min-h-[28px] inline-flex items-center rounded px-1 text-xs font-semibold text-muted-foreground cursor-pointer select-none mb-3 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary">
          Diagnostics: engine &amp; memory governor
        </summary>
        <SystemGovernorCards />
      </details>
    </Stack>
  );
}
