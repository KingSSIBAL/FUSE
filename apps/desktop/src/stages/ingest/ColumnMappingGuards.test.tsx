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
import { ColumnMappingEditor } from './ColumnMappingEditor';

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

describe('ColumnMappingEditor reload on doneAt and dirty state skipping', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('reloads clean ColumnMappingEditor on doneAt, skips config reload while dirty, and renders 0.0% distinct on empty profile', async () => {
    const user = userEvent.setup();
    let stage = 0;
    let configStarted = 0;
    let configSettled = 0;
    let previewSettled = 0;

    seedProj('proj_map_done', { linkMode: 'link_only', isProfiled: true });
    useUIStore.getState().setActiveSubStep('ingest', 'mapping');

    server.use(
      http.get('*/api/v1/projects/config', () => {
        configStarted += 1;
        configSettled += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources:
              stage === 0
                ? [{ name: 's_a', columns: ['col_l'] }]
                : [
                    { name: 's_a', columns: ['col_l'] },
                    {
                      name: 's_b',
                      columns: stage === 1 ? ['col_r', 'col_r2'] : ['col_r2'],
                    },
                  ],
          }),
        );
      }),
      http.get('*/api/v1/profile', () =>
        HttpResponse.json({
          source: 's_a',
          columns: [{ column: 'empty_col', dtype: 'VARCHAR' }],
          sample_rows: [],
        }),
      ),
      http.get('*/api/v1/sources/:src/preview', () => {
        previewSettled += 1;
        return HttpResponse.json({ rows: [] });
      }),
    );

    renderWithProviders(<IngestView />);
    expect(await screen.findByText(/No column mappings configured/)).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(configSettled).toBeGreaterThanOrEqual(1);
    });

    const prevSettled = configSettled;
    stage = 1;
    act(() => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'job_ing_done', progress: 1, status: 'done' });
    });
    await waitFor(() => {
      expect(configSettled).toBeGreaterThan(prevSettled);
    });

    fireEvent.change(await screen.findByLabelText('Target column for col_l'), {
      target: { value: 'col_r' },
    });

    const startedBeforeDirtyDone = configStarted;
    const settledBeforeDirtyDone = configSettled;
    stage = 2;
    act(() => {
      useJobProgressStore
        .getState()
        .updateProgress({ jobId: 'job_ing_done_2', progress: 1, status: 'done' });
    });
    await act(async () => {
      await Promise.resolve();
    });

    expect(configStarted).toBe(startedBeforeDirtyDone);
    expect(configSettled).toBe(settledBeforeDirtyDone);
    expect((screen.getByLabelText('Target column for col_l') as HTMLSelectElement).value).toBe(
      'col_r',
    );

    await user.click(screen.getByRole('tab', { name: 'Profile' }));
    expect(await screen.findByText('0 (0.0%)')).toBeInstanceOf(HTMLElement);
    expect(previewSettled).toBe(0);
  });
});

describe('ColumnMappingEditor duplicate right mapping guards', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('prevents duplicate right mappings, guards secondary source switching, avoids mount double-load on doneAt, disables toggle without right col, and omits reorder buttons', async () => {
    let configCalls = 0;
    let resolveSrcB: (() => void) | undefined;
    let srcBStarted = false;
    let srcBSettled = 0;

    const srcBGate = new Promise<void>((r) => {
      resolveSrcB = r;
    });
    useJobProgressStore
      .getState()
      .updateProgress({ jobId: 'prev_job', progress: 1, status: 'done' });
    seedProj('proj_map_guards', { linkMode: 'link_only' });

    server.use(
      http.get('*/api/v1/projects/config', () => {
        configCalls += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_a', columns: ['first_name', 'last_name'], mapping: {} },
              { name: 'src_b', mapping: {} },
              { name: 'src_c', mapping: {} },
            ],
          }),
        );
      }),
      http.get('*/api/v1/tables/:table/schema', async ({ params }) => {
        const t = String(params.table);
        if (t.includes('src_b') && configCalls >= 3) {
          srcBStarted = true;
          await srcBGate;
        }
        srcBSettled += 1;
        return HttpResponse.json({
          columns: t.includes('src_b')
            ? [{ name: 'b_first' }, { name: 'b_last' }]
            : [{ name: 'c_first' }, { name: 'c_last' }],
        });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    const firstSelect = (await screen.findByLabelText(
      'Target column for first_name',
    )) as HTMLSelectElement;
    expect(configCalls).toBe(1);
    expect(screen.queryByRole('button', { name: /Move column/i })).toBeNull();
    expect((screen.getAllByTestId('toggle-mapped-btn')[0] as HTMLButtonElement).disabled).toBe(
      true,
    );

    fireEvent.change(firstSelect, { target: { value: 'b_first' } });
    expect((screen.getAllByTestId('toggle-mapped-btn')[0] as HTMLButtonElement).disabled).toBe(
      false,
    );
    fireEvent.change(screen.getByLabelText('Target column for last_name'), {
      target: { value: 'b_first' },
    });
    expect(
      await screen.findByText(/Duplicate target column selection \(b_first\)/),
    ).toBeInstanceOf(HTMLElement);
    expect(
      (screen.getByTestId('save-column-mappings-btn') as HTMLButtonElement).disabled,
    ).toBe(true);

    const srcSelect = screen.getByLabelText('Select secondary source to align');
    fireEvent.change(srcSelect, { target: { value: 'src_c' } });
    await waitFor(() => {
      expect(screen.getAllByRole('option', { name: 'c_first' }).length).toBeGreaterThan(0);
    });

    fireEvent.change(srcSelect, { target: { value: 'src_b' } });
    await waitFor(() => {
      expect(srcBStarted).toBe(true);
    });

    fireEvent.change(srcSelect, { target: { value: 'src_c' } });
    await waitFor(() => {
      expect(screen.getAllByRole('option', { name: 'c_first' }).length).toBeGreaterThan(0);
    });

    resolveSrcB?.();
    await waitFor(() => {
      expect(srcBSettled).toBeGreaterThanOrEqual(2);
    });
    expect(screen.getAllByRole('option', { name: 'c_first' }).length).toBeGreaterThan(0);
    expect(screen.queryAllByRole('option', { name: 'b_first' })).toHaveLength(0);
  });
});

describe('ColumnMappingEditor canonical collision and reserved column guards', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('guards handleSaveMappings against canonical collisions and reserved columns', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const putCalls: Array<{ source_name: string; mapping: Record<string, string> }> = [];

    seedProj('proj_map_val', { linkMode: 'link_only', isNormalized: true });

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_a', columns: ['first-name', 'first.name', '--row'], mapping: {} },
              { name: 'src_b', columns: ['r1', 'r2'], mapping: {} },
            ],
          }),
        ),
      ),
      http.put('*/api/v1/sources/mapping', async ({ request }) => {
        const b = (await request.json()) as {
          source_name: string;
          mapping: Record<string, string>;
        };
        putCalls.push(b);
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    fireEvent.change(await screen.findByLabelText('Target column for --row'), {
      target: { value: 'r1' },
    });
    const saveBtn = screen.getByTestId('save-column-mappings-btn');
    await user.click(saveBtn);
    expect(errSpy).toHaveBeenCalledWith('Canonical column name "__row" is reserved.');
    expect(putCalls).toHaveLength(0);

    fireEvent.change(screen.getByLabelText('Target column for --row'), { target: { value: '' } });
    fireEvent.change(screen.getByLabelText('Target column for first-name'), {
      target: { value: 'r1' },
    });
    fireEvent.change(screen.getByLabelText('Target column for first.name'), {
      target: { value: 'r2' },
    });
    await user.click(saveBtn);
    expect(errSpy).toHaveBeenCalledWith('Duplicate canonical column name (first_name).');
    expect(putCalls).toHaveLength(0);
  });
});

describe('ColumnMappingEditor secondary PUT failure and mid-save project switch', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('guards handleSaveMappings against secondary PUT failure and mid-save project switch', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const putCalls: Array<{ source_name: string; mapping: Record<string, string> }> = [];
    const pendingPuts: Array<(v: Response) => void> = [];
    let mode: 'fail_second' | 'slow_first' = 'fail_second';
    let putSettledCount = 0;
    let configSettled = 0;

    seedProj('proj_map_put', { linkMode: 'link_only', isNormalized: true });

    server.use(
      http.get('*/api/v1/projects/config', () => {
        configSettled += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_a', columns: ['first-name', 'first.name'], mapping: {} },
              { name: 'src_b', columns: ['r1', 'r2'], mapping: {} },
            ],
          }),
        );
      }),
      http.put('*/api/v1/sources/mapping', async ({ request }) => {
        const b = (await request.json()) as {
          source_name: string;
          mapping: Record<string, string>;
        };
        putCalls.push(b);
        if (mode === 'slow_first' && b.source_name === 'src_a') {
          return new Promise<Response>((r) => {
            pendingPuts.push((res) => {
              putSettledCount += 1;
              r(res);
            });
          });
        }
        putSettledCount += 1;
        if (mode === 'fail_second' && b.source_name === 'src_b') {
          return HttpResponse.json({ detail: 'Spoke write failed' }, { status: 500 });
        }
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    const { unmount } = renderWithProviders(<ColumnMappingEditor />);
    const saveBtn = screen.getByTestId('save-column-mappings-btn');

    fireEvent.change(await screen.findByLabelText('Target column for first-name'), {
      target: { value: 'r1' },
    });
    await user.click(saveBtn);
    await waitFor(() => {
      expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Failed to save mappings'));
    });
    expect(useUIStore.getState().stageStatuses.matching.status).not.toBe('stale');

    mode = 'slow_first';
    fireEvent.change(screen.getByLabelText('Target column for first-name'), {
      target: { value: '' },
    });
    fireEvent.change(screen.getByLabelText('Target column for first.name'), {
      target: { value: 'r2' },
    });
    await user.click(saveBtn);
    await waitFor(() => {
      expect(pendingPuts).toHaveLength(1);
    });
    expect(putCalls.at(-1)?.mapping).toEqual({ 'first.name': 'first_name' });

    const prevCfg = configSettled;
    act(() => {
      seedProj('proj_map_put_2', { linkMode: 'link_only', isNormalized: true });
    });
    pendingPuts[0]?.(HttpResponse.json({ status: 'ok' }));
    await waitFor(() => {
      expect(putSettledCount).toBe(3);
      expect(configSettled).toBeGreaterThan(prevCfg);
    });
    expect(putCalls.filter((p) => p.source_name === 'src_b')).toHaveLength(1);
    expect(useUIStore.getState().stageStatuses.matching.status).not.toBe('stale');

    errSpy.mockClear();
    fireEvent.change(await screen.findByLabelText('Target column for first.name'), {
      target: { value: 'r2' },
    });
    await user.click(screen.getByTestId('save-column-mappings-btn'));
    await waitFor(() => {
      expect(pendingPuts).toHaveLength(2);
    });

    const prevCfg2 = configSettled;
    act(() => {
      seedProj('proj_map_put_3', { linkMode: 'link_only', isNormalized: true });
    });
    pendingPuts[1]?.(HttpResponse.json({ detail: 'Late mapping 500' }, { status: 500 }));
    await waitFor(() => {
      expect(putSettledCount).toBe(4);
      expect(configSettled).toBeGreaterThan(prevCfg2);
    });
    await act(async () => {
      await Promise.resolve();
    });
    expect(errSpy).not.toHaveBeenCalled();
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');
    unmount();
  });
});

describe('ColumnMappingEditor table schema fallback and primary failure aborts', () => {
  beforeEach(resetStoreEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('falls back to src_<name> table schemas and aborts before spoke PUT on primary mapping PUT failure', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const okSpy = vi.spyOn(showToast, 'success');
    const schemaTables: string[] = [];
    const putCalls: Array<{ source_name: string; mapping: Record<string, string> }> = [];
    let putSettled = 0;

    seedProj('proj_map_src_fb_fail', { linkMode: 'link_only', isNormalized: true });

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [{ name: 'alpha', mapping: {} }, { name: 'beta', mapping: {} }],
          }),
        ),
      ),
      http.get('*/api/v1/tables/:table/schema', ({ params }) => {
        const t = String(params.table);
        schemaTables.push(t);
        if (t === 'src_alpha') {
          return HttpResponse.json({ columns: [{ name: 'a_first' }, { name: '__row' }] });
        }
        return t === 'src_beta'
          ? HttpResponse.json({ columns: [{ name: 'b_first' }, { name: 'cluster' }] })
          : HttpResponse.json({ detail: 'Table missing' }, { status: 404 });
      }),
      http.put('*/api/v1/sources/mapping', async ({ request }) => {
        putSettled += 1;
        const b = (await request.json()) as {
          source_name: string;
          mapping: Record<string, string>;
        };
        putCalls.push(b);
        return b.source_name === 'alpha'
          ? HttpResponse.json({ detail: 'Anchor write failed' }, { status: 500 })
          : HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<ColumnMappingEditor />);
    const rSelect = (await screen.findByLabelText(
      'Target column for a_first',
    )) as HTMLSelectElement;
    expect(schemaTables).toEqual(
      expect.arrayContaining(['alpha', 'src_alpha', 'beta', 'src_beta']),
    );
    expect(screen.getAllByRole('option', { name: 'b_first' })).toHaveLength(1);

    fireEvent.change(rSelect, { target: { value: 'b_first' } });
    const saveBtn = screen.getByTestId('save-column-mappings-btn');
    await user.click(saveBtn);

    await waitFor(() => {
      expect(putSettled).toBe(1);
    });
    expect(saveBtn.hasAttribute('data-loading')).toBe(false);
    expect(putCalls).toEqual([{ source_name: 'alpha', mapping: { a_first: 'a_first' } }]);
    expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Failed to save mappings'));
    expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Anchor write failed'));
    expect(okSpy).not.toHaveBeenCalled();
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('ready');
  });
});
