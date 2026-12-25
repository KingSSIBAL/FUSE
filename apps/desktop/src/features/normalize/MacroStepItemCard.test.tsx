import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import type { SynonymCreateRequest } from '@/api/generated/model';
import {
  buildSynonymEntry,
  buildSynonymListResponse,
  getCreateSynonymApiV1LibrariesSynonymsPostMockHandler,
  getDeleteSynonymApiV1LibrariesSynonymsSynonymIdDeleteMockHandler,
  getListSynonymsApiV1LibrariesSynonymsGetMockHandler,
} from '@/test/mswTyped';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import type { SortableItemControls } from '@/components/common/SortableList';
import { useUIStore } from '@/state/useUIStore';
import { MacroStepItemCard } from './MacroStepItemCard';
import type { MacroStepConfig } from './useMacroPipeline';

const CTRL: SortableItemControls = {
  index: 0,
  total: 1,
  isPinned: false,
  moveUp: vi.fn(),
  moveDown: vi.fn(),
  moveButtons: null,
  dragHandleProps: {},
};

describe('MacroStepItemCard parameter editors and fallback display branches', () => {
  it('renders custom description, disabled style, null_if, regex_replace, and unknown stepType fallback', () => {
    const onUpdate = vi.fn();
    const onCommit = vi.fn();
    const onToggle = vi.fn();
    const onDelete = vi.fn();

    const customStep: MacroStepConfig = {
      id: 's1',
      stepType: 'custom_unknown_step' as unknown as MacroStepConfig['stepType'],
      label: '',
      enabled: false,
      params: { description: 'Custom inline description' },
    };
    const { rerender } = renderWithProviders(
      <MacroStepItemCard
        step={customStep}
        controls={CTRL}
        onUpdateParams={onUpdate}
        onCommitParams={onCommit}
        onCommitOnEnter={vi.fn()}
        onToggleEnabled={onToggle}
        onDelete={onDelete}
      />,
    );
    expect(screen.getByText('Custom inline description')).toBeInstanceOf(HTMLElement);

    rerender(
      <MacroStepItemCard
        step={{ id: 's2', stepType: 'null_if', label: 'Nullify', enabled: true, params: { values: 'N/A' } }}
        controls={CTRL}
        onUpdateParams={onUpdate}
        onCommitParams={onCommit}
        onCommitOnEnter={vi.fn()}
        onToggleEnabled={onToggle}
        onDelete={onDelete}
      />,
    );
    const nullInput = screen.getByLabelText('Values to nullify');
    fireEvent.change(nullInput, { target: { value: 'UNKNOWN' } });
    fireEvent.blur(nullInput);
    expect(onUpdate).toHaveBeenCalledWith('s2', { values: 'UNKNOWN' });
    expect(onCommit).toHaveBeenCalledTimes(1);

    rerender(
      <MacroStepItemCard
        step={{
          id: 's3',
          stepType: 'regex_replace',
          label: 'Regex',
          enabled: true,
          params: { pattern: '\\s+', replacement: ' ' },
        }}
        controls={CTRL}
        onUpdateParams={onUpdate}
        onCommitParams={onCommit}
        onCommitOnEnter={vi.fn()}
        onToggleEnabled={onToggle}
        onDelete={onDelete}
      />,
    );
    fireEvent.change(screen.getByLabelText('Regex pattern'), { target: { value: '[0-9]+' } });
    fireEvent.change(screen.getByLabelText('Regex replacement'), { target: { value: '#' } });
    expect(onUpdate).toHaveBeenCalledWith('s3', { pattern: '[0-9]+', replacement: ' ' });
    expect(onUpdate).toHaveBeenCalledWith('s3', { pattern: '\\s+', replacement: '#' });

    rerender(
      <MacroStepItemCard
        step={{ id: 's4', stepType: 'custom_sql', label: '', enabled: true, params: { sql: 'upper({col})' } }}
        controls={CTRL}
        onUpdateParams={onUpdate}
        onCommitParams={onCommit}
        onCommitOnEnter={vi.fn()}
        onToggleEnabled={onToggle}
        onDelete={onDelete}
      />,
    );
    const sqlInput = screen.getByLabelText('Custom SQL expression');
    expect((sqlInput as HTMLInputElement).value).toBe('upper({col})');
    fireEvent.change(sqlInput, { target: { value: 'lower({col})' } });
    expect(onUpdate).toHaveBeenCalledWith('s4', {
      sql: 'lower({col})',
      sql_expression: 'lower({col})',
      expression: 'lower({col})',
    });
    fireEvent.click(screen.getByRole('switch'));
    fireEvent.click(screen.getByRole('button', { name: /Delete/i }));
    expect(onToggle).toHaveBeenCalledWith('s4');
    expect(onDelete).toHaveBeenCalledWith('s4');
  });
});

function resetInlineLibEnv(): void {
  useUIStore.getState().resetUIStore();
  useUIStore.getState().setSelectedProject('proj_inline_lib');
  vi.clearAllMocks();
}

describe('MacroStepItemCard inline library lazy load & search', () => {
  beforeEach(resetInlineLibEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('expands lazily on Edit Library click, supports search & category reload, and passes axe', async () => {
    const user = userEvent.setup();
    const listQueries: Array<{ category: string | null; query: string | null; limit: string | null }> = [];
    server.use(
      getListSynonymsApiV1LibrariesSynonymsGetMockHandler(({ request }) => {
        const u = new URL(request.url);
        listQueries.push({
          category: u.searchParams.get('category'),
          query: u.searchParams.get('query'),
          limit: u.searchParams.get('limit'),
        });
        return buildSynonymListResponse([
          buildSynonymEntry({ id: 'g1', category: 'company_suffixes', term: 'inc', canonical: 'Incorporated', scope: 'global' }),
          buildSynonymEntry({ id: 'p1', category: 'company_suffixes', term: 'corp', canonical: 'Corporation', scope: 'project' }),
          buildSynonymEntry({ id: 's1', category: 'company_suffixes', term: 'llc', canonical: 'llc', scope: 'project' }),
        ]);
      }),
    );

    const step: MacroStepConfig = {
      id: 'syn_1',
      stepType: 'synonym_lookup',
      label: 'Synonym Lookup',
      enabled: true,
      params: { category: 'company_suffixes' },
    };
    const onUpdate = vi.fn();
    const { container, rerender } = renderWithProviders(
      <MacroStepItemCard
        step={step}
        controls={CTRL}
        onUpdateParams={onUpdate}
        onCommitParams={vi.fn()}
        onCommitOnEnter={vi.fn()}
        onToggleEnabled={vi.fn()}
        onDelete={vi.fn()}
      />,
    );

    const toggleBtn = screen.getByRole('button', { name: 'Edit Library' });
    expect(toggleBtn.getAttribute('aria-expanded')).toBe('false');
    expect(listQueries).toHaveLength(0);

    await user.click(toggleBtn);
    expect(toggleBtn.getAttribute('aria-expanded')).toBe('true');
    expect(await screen.findByText('Seed')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Project')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Removed')).toBeInstanceOf(HTMLElement);
    expect(listQueries[0]).toEqual({ category: 'company_suffixes', query: null, limit: '100' });
    expect(await axe(container)).toHaveNoViolations();

    fireEvent.change(screen.getByLabelText('Search synonym entries'), { target: { value: 'inc' } });
    await waitFor(() =>
      expect(listQueries.some((q) => q.category === 'company_suffixes' && q.query === 'inc')).toBe(true),
    );

    rerender(
      <MacroStepItemCard
        step={{ ...step, params: { category: 'person_names' } }}
        controls={CTRL}
        onUpdateParams={onUpdate}
        onCommitParams={vi.fn()}
        onCommitOnEnter={vi.fn()}
        onToggleEnabled={vi.fn()}
        onDelete={vi.fn()}
      />,
    );
    await waitFor(() => expect(listQueries.some((q) => q.category === 'person_names')).toBe(true));

    await user.click(toggleBtn);
    expect(toggleBtn.getAttribute('aria-expanded')).toBe('false');
    expect(screen.queryByLabelText('Search synonym entries')).toBeNull();
  });
});

describe('MacroStepItemCard inline library mutations', () => {
  beforeEach(resetInlineLibEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('adds project overrides on Enter (with stopPropagation), removes global seeds, restores, and deletes', async () => {
    const user = userEvent.setup();
    const onLibraryChange = vi.fn();
    const parentKeyDown = vi.fn();
    const createdBodies: SynonymCreateRequest[] = [];
    const deletedIds: string[] = [];

    let items = [
      buildSynonymEntry({ id: 'g1', category: 'company_suffixes', term: 'inc', canonical: 'Incorporated', scope: 'global' }),
      buildSynonymEntry({ id: 'p1', category: 'company_suffixes', term: 'corp', canonical: 'Corporation', scope: 'project' }),
      buildSynonymEntry({ id: 's1', category: 'company_suffixes', term: 'llc', canonical: 'llc', scope: 'project' }),
    ];

    server.use(
      getListSynonymsApiV1LibrariesSynonymsGetMockHandler(() => buildSynonymListResponse(items)),
      getCreateSynonymApiV1LibrariesSynonymsPostMockHandler(async ({ request }) => {
        const body = (await request.json()) as SynonymCreateRequest;
        createdBodies.push(body);
        const created = buildSynonymEntry({
          id: `new_${String(createdBodies.length)}`,
          category: body.category,
          term: body.term,
          canonical: body.canonical,
          variants: body.variants ?? [],
          scope: 'project',
        });
        items = [...items.filter((x) => !(x.term === created.term && x.scope === 'global')), created];
        return created;
      }),
      getDeleteSynonymApiV1LibrariesSynonymsSynonymIdDeleteMockHandler(({ params }) => {
        deletedIds.push(params.synonymId);
        items = items.filter((x) => x.id !== params.synonymId);
      }),
    );

    renderWithProviders(
      // eslint-disable-next-line jsx-a11y/no-static-element-interactions
      <div onKeyDown={parentKeyDown}>
        <MacroStepItemCard
          step={{
            id: 'syn_2',
            stepType: 'synonym_lookup',
            label: 'Synonym Lookup',
            enabled: true,
            params: { category: 'company_suffixes' },
          }}
          controls={CTRL}
          onUpdateParams={vi.fn()}
          onCommitParams={vi.fn()}
          onCommitOnEnter={vi.fn()}
          onToggleEnabled={vi.fn()}
          onDelete={vi.fn()}
          onLibraryChange={onLibraryChange}
        />
      </div>,
    );

    await user.click(screen.getByRole('button', { name: 'Edit Library' }));
    expect(await screen.findByText('inc')).toBeInstanceOf(HTMLElement);

    fireEvent.change(screen.getByLabelText('Raw synonym term'), { target: { value: '  LTD ' } });
    const canonInput = screen.getByLabelText('Canonical synonym term');
    fireEvent.change(canonInput, { target: { value: ' Limited ' } });
    fireEvent.keyDown(canonInput, { key: 'Enter', code: 'Enter' });

    await waitFor(() => expect(onLibraryChange).toHaveBeenCalledTimes(1));
    expect(parentKeyDown).not.toHaveBeenCalled();
    expect(createdBodies[0]).toEqual({
      category: 'company_suffixes',
      term: 'ltd',
      canonical: 'Limited',
      variants: ['ltd'],
      scope: 'project',
    });

    await user.click(screen.getByRole('button', { name: 'Remove inc' }));
    await waitFor(() => expect(onLibraryChange).toHaveBeenCalledTimes(2));
    expect(createdBodies[1]).toEqual({
      category: 'company_suffixes',
      term: 'inc',
      canonical: 'inc',
      variants: ['inc'],
      scope: 'project',
    });

    await user.click(screen.getByRole('button', { name: 'Restore llc' }));
    await waitFor(() => expect(onLibraryChange).toHaveBeenCalledTimes(3));
    expect(deletedIds[0]).toBe('s1');

    await user.click(screen.getByRole('button', { name: 'Delete corp' }));
    await waitFor(() => expect(onLibraryChange).toHaveBeenCalledTimes(4));
    expect(deletedIds[1]).toBe('p1');
  });
});
