import { beforeEach, describe, expect, it, vi } from 'vitest';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderWithMantine } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { ProjectList } from './ProjectList';
import type { ProjectCardItem } from './projectHelpers';

const PROJECTS: ProjectCardItem[] = [
  {
    id: 'p_export',
    name: 'Export Proj',
    path: 'C:/p/export',
    linkMode: 'dedupe_only',
    activeModelVersion: 3,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 10,
    totalRows: 1200,
    lastOpened: '2026-12-01',
  },
  {
    id: 'p_model',
    name: 'Model Proj',
    path: 'C:/p/model',
    linkMode: 'link_only',
    activeModelVersion: null,
    isModelApplied: false,
    hasSources: true,
    isProfiled: true,
    isNormalized: false,
    hasModel: true,
    hasPredictions: false,
    hasClusters: false,
    labelCount: 5,
    lastOpened: '',
  },
  {
    id: 'p_prof',
    name: 'Profiled Proj',
    path: '',
    linkMode: 'link_and_dedupe',
    activeModelVersion: null,
    isModelApplied: false,
    hasSources: true,
    isProfiled: true,
    isNormalized: false,
    hasModel: false,
    hasPredictions: false,
    hasClusters: false,
    labelCount: 0,
    lastOpened: '',
  },
  {
    id: 'p_draft',
    name: 'Draft Proj',
    path: 'C:/p/draft',
    linkMode: 'dedupe_only',
    activeModelVersion: null,
    isModelApplied: false,
    hasSources: false,
    isProfiled: false,
    isNormalized: false,
    hasModel: false,
    hasPredictions: false,
    hasClusters: false,
    labelCount: 0,
    lastOpened: '',
  },
];

describe('ProjectList: card badges, search filtering, and open handlers', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_export', PROJECTS[0]!);
  });

  it('renders all status/count variants, filters projects, and handles selected vs directory opens', async () => {
    const user = userEvent.setup();
    const onNew = vi.fn();
    const onOpenDir = vi.fn();
    const onBench = vi.fn();

    renderWithMantine(
      <ProjectList
        projects={PROJECTS}
        onNewProject={onNew}
        onOpenDirectory={onOpenDir}
        onOpenBenchmark={onBench}
      />,
    );

    expect(screen.getByText('Export Ready')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Model v1')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Profiled')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Draft Workspace')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('5 labels')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('In-Memory Project')).toBeInstanceOf(HTMLElement);

    // Opening already-selected project navigates to ingest stage without calling onOpenDirectory
    const openBtns = screen.getAllByRole('button', { name: 'Open' });
    await user.click(openBtns[0]!);
    expect(useUIStore.getState().activeStage).toBe('ingest');
    expect(onOpenDir).not.toHaveBeenCalled();

    // Opening another project with a path calls onOpenDirectory(path)
    await user.click(openBtns[1]!);
    expect(onOpenDir).toHaveBeenCalledWith('C:/p/model');

    // Opening in-memory project (empty path) is a no-op
    await user.click(openBtns[2]!);
    expect(onOpenDir).toHaveBeenCalledTimes(1);

    // Search with no match shows search empty state
    await user.type(screen.getByLabelText('Filter projects'), 'zzz_nonexistent');
    expect(screen.getByText('No projects matched your search criteria.')).toBeInstanceOf(HTMLElement);
  });
});
