import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildProjectConfig } from '@/test/mswTyped';
import { useUIStore, type ProjectMetadata } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { showToast } from '@/lib/toast';
import { IngestView } from '../IngestView';
import { ColumnMappingEditor, buildLoadedPairs } from './ColumnMappingEditor';

const seedProj = (id: string, overrides: Partial<ProjectMetadata> = {}) => {
  useUIStore.getState().setSelectedProject(id, {
    id,
    name: id,
    path: `C:/${id}`,
    linkMode: 'dedupe_only',
    activeModelVersion: null,
    isModelApplied: false,
    hasSources: true,
    isProfiled: false,
    isNormalized: false,
    hasModel: false,
    hasPredictions: false,
    hasClusters: false,
    labelCount: 0,
    ...overrides,
  });
};

const resetStoreEnv = () => {
  useUIStore.getState().resetUIStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
  vi.clearAllMocks();
};

describe('ColumnMappingEditor cross-source column alignment', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('aligns cross-source columns & displays column profiles in IngestView', async () => {
    const user = userEvent.setup();
    const savedMappings: Array<Record<string, unknown>> = [];
    seedProj('proj_link', { name: 'Linkage Demo', linkMode: 'link_only', isProfiled: true });
    useUIStore.getState().setActiveSubStep('ingest', 'mapping');

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              {
                name: 'src_a',
                columns: ['first_name', 'surname'],
                mapping: { first_name: 'first_name', surname: 'surname' },
              },
              {
                name: 'src_b',
                columns: ['given_name', 'family_name'],
                mapping: { given_name: 'first_name', family_name: 'surname' },
              },
            ],
          }),
        ),
      ),
      http.get('*/api/v1/tables/:table/schema', ({ params }) =>
        HttpResponse.json({
          columns: String(params.table).includes('a')
            ? [{ name: 'first_name' }, { name: 'surname' }]
            : [{ name: 'given_name' }, { name: 'family_name' }],
        }),
      ),
      http.put('*/api/v1/sources/mapping', async ({ request }) => {
        savedMappings.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
      http.get('*/api/v1/profile', () =>
        HttpResponse.json({
          source: 'src_a',
          columns: [
            {
              column: 'first_name',
              dtype: 'VARCHAR',
              total_count: 100,
              null_count: 2,
              distinct_count: 85,
            },
          ],
        }),
      ),
      http.post('*/api/v1/grid/query', () =>
        HttpResponse.json({
          table_name: 'src_src_a',
          columns: ['first_name'],
          rows: [{ first_name: 'Alice' }],
          total_rows: 1,
        }),
      ),
    );

    renderWithProviders(<IngestView />);
    expect(await screen.findByText('Cross-Source Column Alignment')).toBeInstanceOf(HTMLElement);
    const saveBtn = await screen.findByTestId('save-column-mappings-btn');
    await waitFor(() => {
      expect((saveBtn as HTMLButtonElement).disabled).toBe(false);
    });
    const canonInput = screen.getByLabelText('Canonical column name for first_name');
    fireEvent.change(canonInput, { target: { value: 'person_given_name' } });
    const saveEv = new CustomEvent('fuse:save-active', { cancelable: true });
    act(() => {
      window.dispatchEvent(saveEv);
    });
    expect(saveEv.defaultPrevented).toBe(true);
    await waitFor(() => {
      expect(savedMappings).toEqual([
        { source_name: 'src_a', mapping: { first_name: 'person_given_name', surname: 'surname' } },
        { source_name: 'src_b', mapping: { given_name: 'person_given_name', family_name: 'surname' } },
      ]);
      expect(saveBtn.hasAttribute('data-loading')).toBe(false);
    });

    await user.click(screen.getByRole('tab', { name: 'Profile' }));
    expect(await screen.findByText('Column Quality Profile')).toBeInstanceOf(HTMLElement);
    expect((await screen.findAllByText('98.0%')).length).toBeGreaterThanOrEqual(1);
    expect(await screen.findByText('Alice')).toBeInstanceOf(HTMLElement);
  });
});

describe('ColumnMappingEditor raw config column preference', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('prefers raw config columns on post-mapping ColumnMappingEditor reload without extra schema calls and renders (unlisted) option', async () => {
    let schemaCalls = 0;
    let unlisted = false;
    seedProj('proj_map', { linkMode: 'link_only' });

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              {
                name: 'src_a',
                columns: ['__row', 'first_name', 'cluster'],
                unique_id_col: 'id',
                truth_col: 'cluster',
                mapping: { first_name: 'first_name' },
              },
              {
                name: 'src_b',
                columns: [unlisted ? 'current_name' : 'given_name', 'cluster'],
                unique_id_col: 'id',
                truth_col: 'cluster',
                mapping: { given_name: 'first_name' },
              },
            ],
          }),
        ),
      ),
      http.get('*/api/v1/tables/:table/schema', () => {
        schemaCalls += 1;
        return HttpResponse.json({ columns: [{ name: 'first_name' }] });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    expect(await screen.findByDisplayValue('given_name')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText(/\(unlisted\)/)).toBeNull();
    expect(schemaCalls).toBe(0);

    unlisted = true;
    act(() => {
      seedProj('proj_map_unlisted', { linkMode: 'link_only' });
    });
    expect(await screen.findByRole('option', { name: 'given_name (unlisted)' })).toBeInstanceOf(
      HTMLElement,
    );
    expect(
      (screen.getByLabelText('Target column for first_name') as HTMLSelectElement).value,
    ).toBe('given_name');
    expect(schemaCalls).toBe(0);
  });
});

describe('buildLoadedPairs pure logic and anchor column matching', () => {
  it('skips orphan existingR canonical keys in buildLoadedPairs and anchors matching left columns', () => {
    const pairs = buildLoadedPairs(
      ['', 'first_name', 'surname'],
      { '': 'bad_canon', first_name: 'canon_first' },
      {
        given_name: 'canon_first',
        fam_name: 'surname',
        ghost_col: 'orphan_canon',
        bad_r: 'bad_canon',
      },
    );
    expect(pairs.every((p) => p.sourceLCol !== '')).toBe(true);
    expect(pairs).toEqual([
      {
        id: 'm_0',
        sourceLCol: 'first_name',
        sourceRCol: 'given_name',
        canonicalName: 'canon_first',
        semanticType: 'text',
        isMapped: true,
      },
      {
        id: 'm_1',
        sourceLCol: 'surname',
        sourceRCol: 'fam_name',
        canonicalName: 'surname',
        semanticType: 'text',
        isMapped: true,
      },
    ]);

    const autoPairs = buildLoadedPairs(
      ['given_name', 'surname', 'cluster'],
      {},
      {},
      ['given_name', 'SURNAME', 'cluster'],
    );
    expect(autoPairs).toEqual([
      {
        id: 'm_0',
        sourceLCol: 'given_name',
        sourceRCol: 'given_name',
        canonicalName: 'given_name',
        semanticType: 'text',
        isMapped: true,
      },
      {
        id: 'm_1',
        sourceLCol: 'surname',
        sourceRCol: 'SURNAME',
        canonicalName: 'surname',
        semanticType: 'text',
        isMapped: true,
      },
    ]);

    const thirdSrcPairs = buildLoadedPairs(
      ['given_name', 'surname'],
      { given_name: 'given_name', surname: 'surname' },
      {},
      ['given_name', 'SURNAME'],
    );
    expect(thirdSrcPairs.map((p) => [p.sourceLCol, p.sourceRCol, p.isMapped])).toEqual([
      ['given_name', 'given_name', true],
      ['surname', 'SURNAME', true],
    ]);
  });
});

describe('ColumnMappingEditor spoke mapping unmap and toggleMapped', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('retains shared canonical left mappings across spokes and unmaps orphaned ones via toggleMapped', async () => {
    const user = userEvent.setup();
    const okSpy = vi.spyOn(showToast, 'success');
    const putCalls: Array<{ source_name: string; mapping: Record<string, string> }> = [];

    seedProj('proj_spoke_unlink', { linkMode: 'link_only' });
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              {
                name: 'src_a',
                columns: ['first_name', 'last_name'],
                mapping: { first_name: 'first_name', last_name: 'last_name' },
              },
              {
                name: 'src_b',
                columns: ['b_first', 'b_last'],
                mapping: { b_first: 'first_name', b_last: 'last_name' },
              },
              { name: 'src_c', columns: ['c_first'], mapping: { c_first: 'first_name' } },
            ],
          }),
        ),
      ),
      http.put('*/api/v1/sources/mapping', async ({ request }) => {
        putCalls.push(
          (await request.json()) as { source_name: string; mapping: Record<string, string> },
        );
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    const toggles = await screen.findAllByTestId('toggle-mapped-btn');
    await user.click(toggles[0]!);
    await user.click(toggles[1]!);
    expect(toggles[0]!.textContent).toBe('Ignored');

    await user.click(screen.getByTestId('save-column-mappings-btn'));
    await waitFor(() => {
      expect(okSpy).toHaveBeenCalledTimes(1);
    });
    expect(putCalls).toEqual([
      { source_name: 'src_a', mapping: { first_name: 'first_name' } },
      { source_name: 'src_b', mapping: {} },
    ]);
  });
});

describe('ColumnMappingEditor modal shortcut guard', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('ignores fuse:save-active in ColumnMappingEditor while a modal is open (F-007)', async () => {
    let mappingSaves = 0;
    seedProj('proj_map_modal', { linkMode: 'link_only' });
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_a', columns: ['first_name'], mapping: { first_name: 'first_name' } },
              { name: 'src_b', columns: ['given_name'], mapping: { given_name: 'first_name' } },
            ],
          }),
        ),
      ),
      http.get('*/api/v1/tables/:table/schema', () => HttpResponse.json({ columns: [{ name: 'first_name' }] })),
      http.put('*/api/v1/sources/mapping', () => {
        mappingSaves += 1;
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    const saveBtn = (await screen.findByTestId('save-column-mappings-btn')) as HTMLButtonElement;
    await waitFor(() => expect(saveBtn.disabled).toBe(false));

    useUIStore.getState().openModal('about');
    act(() => {
      window.dispatchEvent(new CustomEvent('fuse:save-active'));
    });
    await act(async () => {
      await Promise.resolve();
    });
    expect(mappingSaves).toBe(0);

    useUIStore.getState().closeModal();
    act(() => {
      window.dispatchEvent(new CustomEvent('fuse:save-active'));
    });
    await waitFor(() => expect(mappingSaves).toBe(2));
  });
});
