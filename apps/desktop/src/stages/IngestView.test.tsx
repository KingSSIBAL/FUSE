import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { open } from '@tauri-apps/plugin-dialog';
import { isTauri } from '@tauri-apps/api/core';
import { getCurrentWebview } from '@tauri-apps/api/webview';
import { commands } from '@/bindings';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore, type ProjectMetadata } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { notifications } from '@mantine/notifications';
import { showToast } from '@/lib/toast';
import {
  buildJobSubmitResponse,
  buildProjectConfig,
  typedProblemResponse,
} from '@/test/mswTyped';
import { IngestView } from './IngestView';
import { FilePickerIngest } from './ingest/FilePickerIngest';

vi.mock('@tauri-apps/plugin-dialog', () => ({ open: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ isTauri: vi.fn(() => false) }));
vi.mock('@tauri-apps/api/webview', () => ({ getCurrentWebview: vi.fn() }));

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

function resetIngestEnv() {
  useUIStore.getState().resetUIStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
  vi.clearAllMocks();
  vi.mocked(isTauri).mockReturnValue(false);
}

const mockDefaultPreview = (columns = ['id', 'name']) =>
  http.post('*/api/v1/sources/preview', async ({ request }) => {
    const body = (await request.json()) as { file_path?: string };
    const stem = (body.file_path ?? 'source').split(/[\\/]/).pop()?.replace(/\.[^.]+$/, '') ?? 'source';
    const row: Record<string, unknown> = {};
    const types: Record<string, string> = {};
    for (const col of columns) {
      row[col] = col === 'id' ? 1 : 'Sample';
      types[col] = col === 'id' ? 'BIGINT' : 'VARCHAR';
    }
    return HttpResponse.json({ name: stem, columns, types, rows: [row], total_rows: 1 });
  });

async function confirmPreviewModal(user: ReturnType<typeof userEvent.setup>) {
  const btn = (await screen.findByTestId('confirm-ingest-btn')) as HTMLButtonElement;
  await waitFor(() => {
    expect(btn.disabled).toBe(false);
  });
  await user.click(btn);
}

describe('IngestView file upload failure handling', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('does not set hasSources: true when file ingestion fails', async () => {
    const user = userEvent.setup();
    let postSettled = false;
    vi.mocked(open).mockResolvedValueOnce(['C:/data/failed_file.csv']);
    seedProj('proj_empty', { name: 'Empty Project', hasSources: false });
    useUIStore.getState().setActiveSubStep('ingest', 'sources');

    server.use(
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      mockDefaultPreview(),
      http.post('*/api/v1/sources', () => {
        postSettled = true;
        return typedProblemResponse({ status: 500, detail: 'Disk I/O error' });
      }),
    );

    const { container } = renderWithProviders(<IngestView />);
    await user.click(await screen.findByRole('button', { name: /Upload data files dropzone/i }));
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect(postSettled).toBe(true);
    });
    expect(useUIStore.getState().projectMetadata?.hasSources).toBe(false);
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('IngestView async 202 ingest and optimistic updates', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('handles async 202 ingest without clobbering optimistic sources, refreshes on doneAt, and syncs designations', async () => {
    const user = userEvent.setup();
    let configSettled = 0;
    seedProj('proj_async', { hasSources: false });
    let postedSource: Record<string, unknown> | null = null;
    let savedUniqueId: Record<string, unknown> | null = null;
    let jobDone = false;

    server.use(
      http.get('*/api/v1/projects/config', () => {
        configSettled += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources: jobDone
              ? [
                  {
                    name: 'raw_customers_2026',
                    path: 'C:/data/raw-customers.2026.csv',
                    unique_id_col: 'customer_id',
                    truth_col: 'truth_cluster',
                  },
                ]
              : [],
          }),
        );
      }),
      mockDefaultPreview(),
      http.post('*/api/v1/sources', async ({ request }) => {
        postedSource = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json(buildJobSubmitResponse({ job_id: 'job_ingest_1' }), { status: 202 });
      }),
      http.put('*/api/v1/sources/unique-id', async ({ request }) => {
        savedUniqueId = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ status: 'ok' });
      }),
      http.put('*/api/v1/sources/truth-column', () => HttpResponse.json({ status: 'ok' })),
    );

    vi.mocked(open).mockResolvedValueOnce(['C:/data/99_unclean-file.csv']);
    renderWithProviders(<IngestView />);
    await user.click(await screen.findByRole('button', { name: /Upload data files dropzone/i }));
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect((postedSource as { name?: string } | null)?.name).toBe('src_99_unclean_file');
      expect(useJobProgressStore.getState().activeJobId).toBe('job_ingest_1');
      expect(useUIStore.getState().projectMetadata?.hasSources).toBe(true);
    });
    expect(screen.getByText('src_99_unclean_file')).toBeInstanceOf(HTMLElement);

    await waitFor(() => {
      expect(configSettled).toBeGreaterThanOrEqual(1);
    });
    const preUnrelatedSettled = configSettled;
    act(() => {
      useJobProgressStore.getState().updateProgress({ jobId: 'job_unrelated', progress: 1, status: 'done' });
    });
    await waitFor(() => {
      expect(configSettled).toBeGreaterThan(preUnrelatedSettled);
    });
    expect(screen.getByText('src_99_unclean_file')).toBeInstanceOf(HTMLElement);
    expect(useUIStore.getState().projectMetadata?.hasSources).toBe(true);

    jobDone = true;
    const preJobDoneSettled = configSettled;
    act(() => {
      useJobStore.getState().handleJobEvent({ event_type: 'job.done', job_id: 'job_ingest_1' });
      useJobProgressStore.getState().updateProgress({ jobId: 'job_ingest_1', progress: 1, status: 'done' });
    });
    await waitFor(() => {
      expect(configSettled).toBeGreaterThan(preJobDoneSettled);
    });
    expect(await screen.findByDisplayValue('customer_id')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('src_99_unclean_file')).toBeNull();

    const initialConfigSettled = configSettled;
    const uidInput = screen.getByTestId('unique-id-input');
    await user.clear(uidInput);
    await user.type(uidInput, 'custom_pk');
    await user.click(screen.getByTestId('save-column-designations-btn'));
    await waitFor(() => {
      expect(savedUniqueId).toEqual({ source_name: 'raw_customers_2026', unique_id_col: 'custom_pk' });
      expect(configSettled).toBeGreaterThanOrEqual(initialConfigSettled + 2);
    });
  });
});

describe('FilePickerIngest failed optimistic sources and designations rollback', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('retires failed async 202 optimistic source and guards designations across project switches', async () => {
    const user = userEvent.setup();
    let uidPutSettled = false;
    let resolveUidPut: ((v: Response) => void) | undefined;
    let truthPutCalled = false;

    seedProj('proj_opt_fail', { hasSources: false });
    vi.mocked(open).mockResolvedValueOnce(['C:/data/bad_import.csv']);
    server.use(
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      mockDefaultPreview(),
      http.post('*/api/v1/sources', () => HttpResponse.json(buildJobSubmitResponse({ job_id: 'job_bad_1' }), { status: 202 })),
    );
    const { unmount } = renderWithProviders(<FilePickerIngest />);
    await user.click(await screen.findByRole('button', { name: /Upload data files dropzone/i }));
    await confirmPreviewModal(user);
    expect(await screen.findByText('bad_import')).toBeInstanceOf(HTMLElement);
    expect(useUIStore.getState().projectMetadata?.hasSources).toBe(true);
    act(() => {
      useJobStore.getState().handleJobEvent({ event_type: 'job.failed', job_id: 'job_bad_1', error: 'Corrupt CSV' });
    });
    await waitFor(() => {
      expect(useUIStore.getState().projectMetadata?.hasSources).toBe(false);
    });
    expect(screen.queryByText('bad_import')).toBeNull();
    unmount();

    seedProj('proj_sem_1', { isProfiled: true, isNormalized: true });
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_a', unique_id_col: 'id', path: 'C:/a.csv' },
              { name: 'src_b', unique_id_col: 'id', path: 'C:/b.csv' },
            ],
          }),
        ),
      ),
      http.put('*/api/v1/sources/unique-id', () => {
        uidPutSettled = true;
        return new Promise<Response>((r) => {
          resolveUidPut = r;
        });
      }),
      http.put('*/api/v1/sources/truth-column', () => {
        truthPutCalled = true;
        return HttpResponse.json({ status: 'ok' });
      }),
    );
    renderWithProviders(<FilePickerIngest />);
    expect(await screen.findByRole('button', { name: 'src_a' })).toBeInstanceOf(HTMLElement);
    const uidInput = screen.getByTestId('unique-id-input');
    await user.clear(uidInput);
    await user.type(uidInput, 'pk_1');
    const truthInput = screen.getByTestId('truth-column-input');
    await user.clear(truthInput);
    await user.type(truthInput, 'tr_1');
    await user.click(screen.getByTestId('save-column-designations-btn'));
    await waitFor(() => {
      expect(resolveUidPut).toBeDefined();
    });
    act(() => {
      seedProj('proj_sem_2', { isNormalized: true });
    });
    resolveUidPut?.(HttpResponse.json({ status: 'ok' }));
    await waitFor(() => {
      expect(uidPutSettled).toBe(true);
    });
    expect(truthPutCalled).toBe(false);
    expect(useUIStore.getState().stageStatuses.matching.status).not.toBe('stale');
  });

  it('cleans up onDragDropEvent unlisten callback when promise resolves after unmount (INGEST-03)', async () => {
    let unlistenCalled = false;
    const unlistenFn = vi.fn(() => {
      unlistenCalled = true;
    });
    let resolveListener: (fn: () => void) => void = () => {};
    const listenerPromise = new Promise<() => void>((resolve) => {
      resolveListener = resolve;
    });
    vi.mocked(isTauri).mockReturnValue(true);
    vi.mocked(getCurrentWebview).mockReturnValue({
      onDragDropEvent: vi.fn().mockReturnValue(listenerPromise),
    } as unknown as ReturnType<typeof getCurrentWebview>);
    const { unmount } = renderWithProviders(<IngestView />);
    unmount();
    resolveListener(unlistenFn);
    await waitFor(() => {
      expect(unlistenCalled).toBe(true);
    });
  });
});

describe('IngestView row count sync and multi-source designations sequential saves', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('updates projectMetadata.totalRows to sum of source row counts upon loadSources (INGEST-ROW-COUNT-SYNC)', async () => {
    seedProj('proj_rows', { name: 'Row Count Demo', linkMode: 'link_only', hasSources: false, totalRows: 0 });
    useUIStore.getState().setActiveSubStep('ingest', 'sources');
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'patients_a', file_path: 'C:/data/patients_a.csv', row_count: 3500 },
              { name: 'patients_b', file_path: 'C:/data/patients_b.csv', row_count: 1500 },
            ],
          }),
        ),
      ),
    );
    renderWithProviders(<IngestView />);
    await waitFor(() => {
      expect(useUIStore.getState().projectMetadata?.hasSources).toBe(true);
      expect(useUIStore.getState().projectMetadata?.totalRows).toBe(5000);
    });
  });

  it('saves multi-source designations sequentially after trailing loadSources settles', async () => {
    const user = userEvent.setup();
    let configSettled = 0;
    const uidCalls: unknown[] = [];
    const truthCalls: unknown[] = [];
    seedProj('proj_multi_desig', { linkMode: 'link_only' });
    server.use(
      http.get('*/api/v1/projects/config', () => {
        configSettled += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_a', unique_id_col: 'id', truth_col: 'cluster', path: 'C:/a.csv' },
              { name: 'src_b', unique_id_col: 'id', truth_col: 'cluster', path: 'C:/b.csv' },
            ],
          }),
        );
      }),
      http.put('*/api/v1/sources/unique-id', async ({ request }) => {
        uidCalls.push(await request.json());
        return HttpResponse.json({ status: 'ok' });
      }),
      http.put('*/api/v1/sources/truth-column', async ({ request }) => {
        truthCalls.push(await request.json());
        return HttpResponse.json({ status: 'ok' });
      }),
    );
    renderWithProviders(<FilePickerIngest />);
    expect(await screen.findByDisplayValue('cluster')).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(configSettled).toBeGreaterThanOrEqual(1);
    });

    const beforeTruthSave = configSettled;
    act(() => {
      useUIStore.getState().updateProjectMetadata({ isNormalized: true, hasModel: true, hasPredictions: true, hasClusters: true });
      useUIStore.getState().setStageStatus('matching', 'done');
      useUIStore.getState().setStageStatus('review', 'ready');
    });
    window.dispatchEvent(new CustomEvent('fuse:save-active', { cancelable: true }));
    expect(uidCalls).toHaveLength(0);
    expect(truthCalls).toHaveLength(0);

    await user.clear(screen.getByTestId('truth-column-input'));
    await user.click(screen.getByTestId('save-column-designations-btn'));
    await waitFor(() => {
      expect(truthCalls).toEqual([
        { source_name: 'src_a', truth_col: null },
        { source_name: 'src_b', truth_col: null },
      ]);
      expect(configSettled).toBeGreaterThanOrEqual(beforeTruthSave + 2);
    });
    expect(uidCalls).toHaveLength(0);
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('done');
    expect(useUIStore.getState().stageStatuses.review.status).toBe('stale');

    const beforeUidSave = configSettled;
    const uidInput = screen.getByTestId('unique-id-input');
    await user.clear(uidInput);
    await user.type(uidInput, 'pk_id');
    await user.click(screen.getByTestId('save-column-designations-btn'));
    await waitFor(() => {
      expect(uidCalls).toEqual([
        { source_name: 'src_a', unique_id_col: 'pk_id' },
        { source_name: 'src_b', unique_id_col: 'pk_id' },
      ]);
      expect(configSettled).toBeGreaterThanOrEqual(beforeUidSave + 2);
    });
  });
});

describe('FilePickerIngest extensions and concurrent acceptPaths', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('ingests .tsv/.pq, shows Save As .xlsx guidance for .xls, and disambiguates colliding stems while reusing matching paths', async () => {
    const user = userEvent.setup();
    const posted: Array<{ name: string; file_path: string }> = [];
    seedProj('proj_stems', { linkMode: 'link_only' });
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [{ name: 'patients', path: 'C:/2025/patients.csv', row_count: 10 }],
          }),
        ),
      ),
      mockDefaultPreview(),
      http.post('*/api/v1/sources', async ({ request }) => {
        const b = (await request.json()) as { name: string; file_path: string };
        posted.push({ name: b.name, file_path: b.file_path });
        return HttpResponse.json(buildJobSubmitResponse({ job_id: `job_${b.name}` }), { status: 202 });
      }),
    );
    renderWithProviders(<IngestView />);
    expect(await screen.findByText('patients')).toBeInstanceOf(HTMLElement);
    vi.mocked(open).mockResolvedValueOnce(['c:\\2025\\patients.csv', 'C:/2026/patients.tsv', 'C:/2027/patients.pq', 'C:/legacy/old.xls']);
    await user.click(screen.getByRole('button', { name: /Upload data files dropzone/i }));
    expect((await screen.findByTestId('file-format-error')).textContent).toMatch(/Save As \.xlsx/);
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect(posted).toEqual([
        { name: 'patients', file_path: 'c:\\2025\\patients.csv' },
        { name: 'patients_2', file_path: 'C:/2026/patients.tsv' },
        { name: 'patients_3', file_path: 'C:/2027/patients.pq' },
      ]);
    });
    expect(screen.getByText('Configured Data Sources (3)')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('TSV')).toBeInstanceOf(HTMLElement);
  });

  it('guards FilePickerIngest.acceptPaths against project switch while POST /api/v1/sources is in-flight', async () => {
    const user = userEvent.setup();
    let resolvePost: ((v: Response) => void) | undefined;
    let postSettled = false;
    seedProj('proj_epoch_1', { hasSources: false });
    vi.mocked(open).mockResolvedValueOnce(['C:/data/slow.csv']);
    server.use(
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      mockDefaultPreview(),
      http.post('*/api/v1/sources', () => {
        postSettled = true;
        return new Promise<Response>((r) => {
          resolvePost = r;
        });
      }),
    );
    renderWithProviders(<FilePickerIngest />);
    await user.click(await screen.findByRole('button', { name: /Upload data files dropzone/i }));
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect(resolvePost).toBeDefined();
    });
    act(() => {
      seedProj('proj_epoch_2', { hasSources: false });
    });
    resolvePost?.(HttpResponse.json({ status: 'ok' }));
    await waitFor(() => {
      expect(postSettled).toBe(true);
    });
    expect(useUIStore.getState().projectMetadata?.hasSources).toBe(false);
    expect(screen.queryByText('slow')).toBeNull();
  });

  it('keeps both concurrent acceptPaths batches in FilePickerIngest without epoch self-cancellation', async () => {
    const user = userEvent.setup();
    const okSpy = vi.spyOn(showToast, 'success');
    const resolvers: Array<(r: Response) => void> = [];
    seedProj('proj_concurrent_ingest', { hasSources: false });
    server.use(
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      mockDefaultPreview(),
      http.post('*/api/v1/sources', () => new Promise<Response>((r) => {
        resolvers.push(r);
      })),
    );
    renderWithProviders(<FilePickerIngest />);
    const dropzone = await screen.findByRole('button', { name: /Upload data files dropzone/i });
    vi.mocked(open).mockResolvedValueOnce(['C:/data/batch_one.csv']);
    await user.click(dropzone);
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect(resolvers).toHaveLength(1);
    });
    vi.mocked(open).mockResolvedValueOnce(['C:/data/batch_two.csv']);
    await user.click(dropzone);
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect(resolvers).toHaveLength(2);
    });
    resolvers[0]!(HttpResponse.json(buildJobSubmitResponse({ job_id: 'job_b1' }), { status: 202 }));
    expect(await screen.findByText('batch_one')).toBeInstanceOf(HTMLElement);
    resolvers[1]!(HttpResponse.json(buildJobSubmitResponse({ job_id: 'job_b2' }), { status: 202 }));
    expect(await screen.findByText('Configured Data Sources (2)')).toBeInstanceOf(HTMLElement);
    expect(screen.getAllByText('batch_one').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('batch_two').length).toBeGreaterThanOrEqual(1);
    expect(useUIStore.getState().projectMetadata?.hasSources).toBe(true);
    expect(okSpy).toHaveBeenCalledTimes(2);
  });
});

describe('FilePickerIngest selection, designation error, and tab routing', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('avoids double-load on mount when doneAt > 0, selects target source, and surfaces designation PUT errors', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const uidCalls: Array<Record<string, unknown>> = [];
    let configCalls = 0;
    let configSettled = 0;
    let failPut = false;

    useJobProgressStore.getState().updateProgress({ jobId: 'prior_done', progress: 1, status: 'done' });
    seedProj('proj_multi_src', { linkMode: 'link_only' });
    server.use(
      http.get('*/api/v1/projects/config', () => {
        configCalls += 1;
        configSettled += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_left', path: 'C:/a.csv', unique_id_col: 'id_a', truth_col: 'tr_a' },
              { name: 'src_right', path: 'C:/b.csv', unique_id_col: 'id_b', truth_col: 'tr_b' },
            ],
          }),
        );
      }),
      http.put('*/api/v1/sources/unique-id', async ({ request }) => {
        if (failPut) {
          return typedProblemResponse({ status: 400, detail: 'Column missing' });
        }
        uidCalls.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ status: 'ok' });
      }),
      http.put('*/api/v1/sources/truth-column', () => HttpResponse.json({ status: 'ok' })),
    );

    renderWithProviders(<FilePickerIngest />);
    const srcRightBtn = await screen.findByRole('button', { name: 'src_right' });
    await waitFor(() => {
      expect(configSettled).toBe(1);
    });
    expect(configCalls).toBe(1);
    await user.click(srcRightBtn);
    expect((screen.getByTestId('unique-id-input') as HTMLInputElement).value).toBe('id_b');
    const uidInput = screen.getByTestId('unique-id-input');
    await user.clear(uidInput);
    await user.type(uidInput, 'id_b2');
    await user.click(screen.getByTestId('save-column-designations-btn'));
    await waitFor(() => {
      expect(uidCalls).toEqual([{ source_name: 'src_right', unique_id_col: 'id_b2' }]);
      expect(configSettled).toBe(3);
    });
    failPut = true;
    await user.clear(uidInput);
    await user.type(uidInput, 'id_b3');
    await user.click(screen.getByTestId('save-column-designations-btn'));
    await waitFor(() => {
      expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Failed to update designations'), expect.stringContaining('Remediation:'));
    });
  });

  it('routes activeSubStep.ingest === "diff" to macros and hides/redirects mapping tab in dedupe_only mode', async () => {
    seedProj('proj_diff_tab', { linkMode: 'dedupe_only' });
    useUIStore.getState().setActiveSubStep('ingest', 'mapping');
    server.use(
      http.get('*/api/v1/normalize/macros', () => HttpResponse.json([])),
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ sources: [{ name: 's1', columns: ['name'], path: 'C:/s1.csv' }] })),
      ),
      http.get('*/api/v1/tables/:table/schema', () => HttpResponse.json({ columns: [{ name: 'name' }] })),
      http.get('*/api/v1/profile', () => HttpResponse.json({ columns: [] })),
      http.get('*/api/v1/sources/:src/preview', () => HttpResponse.json({ rows: [{ name: 'Alice' }] })),
      http.post('*/api/v1/normalize/macros/preview', () =>
        HttpResponse.json({ rows: [{ input_value: 'Alice', output_value: 'Alice' }] }),
      ),
    );
    const { container } = renderWithProviders(<IngestView />);
    expect(screen.queryByRole('tab', { name: 'Mapping' })).toBeNull();
    expect((await screen.findByRole('tab', { name: 'Sources' })).getAttribute('aria-selected')).toBe('true');
    expect(screen.getByRole('button', { name: /Upload data files dropzone/i })).toBeInstanceOf(HTMLElement);
    const axeSources = await axe(container, { rules: { 'label-content-name-mismatch': { enabled: true } } });
    expect(axeSources.violations).toEqual([]);

    act(() => {
      useUIStore.getState().setActiveSubStep('ingest', 'diff');
    });
    expect(await screen.findByText('Live Before / After Normalization Diff Preview')).toBeInstanceOf(HTMLElement);
    expect(await screen.findByRole('button', { name: /^name/ })).toBeInstanceOf(HTMLElement);
    expect(await screen.findByText('0%')).toBeInstanceOf(HTMLElement);
    expect((await screen.findAllByText('Alice')).length).toBeGreaterThanOrEqual(2);
  });
});

describe('FilePickerIngest dialog errors and Tauri drag-and-drop', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('toasts open() dialog rejection and handles mixed synchronous 200 / 500 multi-file ingest', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const okSpy = vi.spyOn(showToast, 'success');
    let configSettled = 0;
    let goodIngested = false;

    seedProj('proj_mixed_ingest', { hasSources: false });
    server.use(
      http.get('*/api/v1/projects/config', () => {
        configSettled += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources: goodIngested ? [{ name: 'good', path: 'C:/data/good.csv', row_count: 42 }] : [],
          }),
        );
      }),
      mockDefaultPreview(),
      http.post('*/api/v1/sources', async ({ request }) => {
        const b = (await request.json()) as { name: string };
        if (b.name === 'bad') {
          return typedProblemResponse({ status: 500, detail: 'Malformed header' });
        }
        goodIngested = true;
        return HttpResponse.json({ status: 'ok' });
      }),
    );
    renderWithProviders(<FilePickerIngest />);
    const dropzone = await screen.findByRole('button', { name: /Upload data files dropzone/i });
    await waitFor(() => {
      expect(configSettled).toBe(1);
    });

    vi.mocked(open).mockRejectedValueOnce(new Error('Dialog unavailable'));
    await user.click(dropzone);
    await waitFor(() => {
      expect(errSpy).toHaveBeenCalledWith('Failed to open file dialog: Dialog unavailable');
    });

    vi.mocked(open).mockResolvedValueOnce(['C:/data/good.csv', 'C:/data/bad.csv']);
    await user.click(dropzone);
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Failed to ingest bad'), expect.stringContaining('Remediation:'));
      expect(okSpy).toHaveBeenCalledWith('Added 1 source file(s) for ingestion.');
      expect(configSettled).toBe(2);
    });
    expect(screen.getByText('Configured Data Sources (1)')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('42 rows')).toBeInstanceOf(HTMLElement);
    expect(useUIStore.getState().projectMetadata?.hasSources).toBe(true);
  });

  it('ingests Tauri drag-and-drop files and rejects unsupported non-.xls extensions', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error');
    const posted: Array<{ name: string; file_path: string }> = [];
    type DropEv = { payload: { type: 'enter' | 'over' | 'leave' | 'drop'; paths: string[] } };
    let dropCb: ((ev: DropEv) => void) | undefined;
    let configSettled = 0;

    vi.mocked(isTauri).mockReturnValue(true);
    vi.spyOn(commands, 'getEngineEndpoint').mockResolvedValue({
      status: 'ok',
      data: { port: 8001, token: 'dev-token', pid: 123, base_url: 'http://127.0.0.1:8001/api/v1', version: '0.1.0-dev' },
    });
    vi.mocked(getCurrentWebview).mockReturnValue({
      onDragDropEvent: vi.fn((cb: (ev: DropEv) => void) => {
        dropCb = cb;
        return Promise.resolve(() => {});
      }),
    } as unknown as ReturnType<typeof getCurrentWebview>);

    seedProj('proj_dnd', { hasSources: false });
    server.use(
      http.get('*/api/v1/projects/config', () => {
        configSettled += 1;
        return HttpResponse.json(buildProjectConfig({ sources: [] }));
      }),
      mockDefaultPreview(),
      http.post('*/api/v1/sources', async ({ request }) => {
        const b = (await request.json()) as { name: string; file_path: string };
        posted.push({ name: b.name, file_path: b.file_path });
        return HttpResponse.json(buildJobSubmitResponse({ job_id: 'job_dnd_1' }), { status: 202 });
      }),
    );

    renderWithProviders(<FilePickerIngest />);
    await waitFor(() => {
      expect(configSettled >= 1 && Boolean(dropCb)).toBe(true);
    });
    act(() => {
      dropCb?.({ payload: { type: 'enter', paths: [] } });
      dropCb?.({ payload: { type: 'leave', paths: [] } });
      dropCb?.({ payload: { type: 'drop', paths: ['C:/data/bad.json', 'C:/data/dropped.csv'] } });
    });
    expect((await screen.findByTestId('file-format-error')).textContent).toMatch(/Unsupported file format: bad\.json/);
    expect(errSpy).toHaveBeenCalledWith(expect.stringContaining('Unsupported file format: bad.json'));
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect(posted).toEqual([{ name: 'dropped', file_path: 'C:/data/dropped.csv' }]);
    });
    expect(await screen.findByText('dropped')).toBeInstanceOf(HTMLElement);
  });
});

describe('IngestView link mode changes and custom event hotkey save', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('persists ingest-link-mode-select changes and saves designations on fuse:save-active', async () => {
    const user = userEvent.setup();
    const okSpy = vi.spyOn(showToast, 'success');
    let configSettled = 0;
    let settingsSettled = 0;
    let settingsBody: unknown = null;
    let savedUid: unknown = null;
    let savedTruth: unknown = null;

    seedProj('proj_hotkey_mode', { linkMode: 'dedupe_only', isProfiled: true, isNormalized: true, totalRows: 0 });
    server.use(
      http.get('*/api/v1/projects/config', () => {
        configSettled += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources: [
              {
                name: 'src_1',
                path: 'C:/data/src_1.csv',
                unique_id_col: savedUid ? 'hotkey_pk' : 'id',
                truth_col: savedTruth ? 'hotkey_cluster' : '',
                row_count: savedTruth ? 88 : 10,
              },
            ],
          }),
        );
      }),
      http.put('*/api/v1/projects/settings', async ({ request }) => {
        settingsSettled += 1;
        settingsBody = await request.json();
        return HttpResponse.json({ status: 'ok' });
      }),
      http.put('*/api/v1/sources/unique-id', async ({ request }) => {
        savedUid = await request.json();
        return HttpResponse.json({ status: 'ok' });
      }),
      http.put('*/api/v1/sources/truth-column', async ({ request }) => {
        savedTruth = await request.json();
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<IngestView />);
    expect(await screen.findByText('src_1')).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(configSettled).toBe(1);
      expect(useUIStore.getState().projectMetadata?.totalRows).toBe(10);
    });
    expect(screen.queryByRole('tab', { name: 'Mapping' })).toBeNull();

    await user.selectOptions(screen.getByTestId('ingest-link-mode-select'), 'link_and_dedupe');
    expect(useUIStore.getState().projectMetadata?.linkMode).toBe('link_and_dedupe');
    expect(screen.getByRole('tab', { name: 'Mapping' })).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(settingsBody).toEqual({ link_mode: 'link_and_dedupe' });
      expect(settingsSettled).toBe(1);
      expect(okSpy).toHaveBeenCalledWith('Link mode updated to link_and_dedupe.');
    });

    act(() => {
      useUIStore.getState().setStageStatus('matching', 'done');
    });
    const uidInput = screen.getByTestId('unique-id-input');
    await user.clear(uidInput);
    await user.type(uidInput, 'hotkey_pk');
    const truthInput = screen.getByTestId('truth-column-input');
    await user.clear(truthInput);
    await user.type(truthInput, 'hotkey_cluster');

    const beforeSave = configSettled;
    const saveEv = new CustomEvent('fuse:save-active', { cancelable: true });
    act(() => {
      window.dispatchEvent(saveEv);
    });
    expect(saveEv.defaultPrevented).toBe(true);
    await waitFor(() => {
      expect(savedUid).toEqual({ source_name: 'src_1', unique_id_col: 'hotkey_pk' });
      expect(savedTruth).toEqual({ source_name: 'src_1', truth_col: 'hotkey_cluster' });
      expect(okSpy).toHaveBeenCalledWith("Updated column designations for 'src_1'.");
      expect(configSettled).toBe(beforeSave + 2);
      expect(useUIStore.getState().projectMetadata?.totalRows).toBe(88);
    });
    expect(useUIStore.getState().stageStatuses.matching.status).toBe('stale');
  });
});

describe('FilePickerIngest keyboard triggers and stale failure guards', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('activates dropzone via Enter/Space and guards failing POST /api/v1/sources across project switches', async () => {
    const user = userEvent.setup();
    const okSpy = vi.spyOn(showToast, 'success');
    const errSpy = vi.spyOn(showToast, 'error');
    let configSettled = 0;
    let postSettled = 0;
    let resolveStaleFail: ((v: Response) => void) | undefined;
    const postedNames: string[] = [];

    seedProj('proj_kb_1', { hasSources: false });
    server.use(
      http.get('*/api/v1/projects/config', () => {
        configSettled += 1;
        return HttpResponse.json(buildProjectConfig({ sources: [] }));
      }),
      mockDefaultPreview(),
      http.post('*/api/v1/sources', async ({ request }) => {
        const b = (await request.json()) as { name: string };
        postedNames.push(b.name);
        if (b.name === 'stale_fail' && !resolveStaleFail) {
          return new Promise<Response>((r) => {
            resolveStaleFail = (res: Response) => {
              postSettled += 1;
              r(res);
            };
          });
        }
        postSettled += 1;
        return HttpResponse.json(buildJobSubmitResponse({ job_id: `job_${b.name}` }), { status: 202 });
      }),
    );

    renderWithProviders(<FilePickerIngest />);
    const dropzone = await screen.findByRole('button', { name: /Upload data files dropzone/i });
    await waitFor(() => {
      expect(configSettled).toBe(1);
    });

    fireEvent.keyDown(dropzone, { key: 'Escape' });
    expect(open).not.toHaveBeenCalled();

    vi.mocked(open).mockResolvedValueOnce('C:/data/enter_src.csv');
    expect(fireEvent.keyDown(dropzone, { key: 'Enter' })).toBe(false);
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect(postedNames).toEqual(['enter_src']);
      expect(postSettled).toBe(1);
      expect(okSpy).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByText('enter_src')).toBeInstanceOf(HTMLElement);

    vi.mocked(open).mockResolvedValueOnce(['C:/data/space_src.tsv']);
    expect(fireEvent.keyDown(dropzone, { key: ' ' })).toBe(false);
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect(postedNames).toEqual(['enter_src', 'space_src']);
      expect(postSettled).toBe(2);
      expect(okSpy).toHaveBeenCalledTimes(2);
    });
    expect(screen.getByText('Configured Data Sources (2)')).toBeInstanceOf(HTMLElement);
    expect(screen.getAllByText('space_src').length).toBeGreaterThanOrEqual(1);

    vi.mocked(open).mockResolvedValueOnce(['C:/data/stale_fail.csv']);
    fireEvent.click(dropzone);
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect(resolveStaleFail).toBeDefined();
    });

    act(() => {
      seedProj('proj_kb_2', { hasSources: false });
    });
    await waitFor(() => {
      expect(configSettled).toBe(2);
    });

    vi.mocked(open).mockResolvedValueOnce(['C:/data/stale_fail.csv']);
    fireEvent.click(dropzone);
    await confirmPreviewModal(user);
    await waitFor(() => {
      expect(postSettled).toBe(3);
      expect(okSpy).toHaveBeenCalledTimes(3);
    });
    expect(screen.getByText('stale_fail')).toBeInstanceOf(HTMLElement);

    resolveStaleFail?.(typedProblemResponse({ status: 500, detail: 'Disk I/O error' }));
    await waitFor(() => {
      expect(postSettled).toBe(4);
    });
    act(() => {
      useJobProgressStore.getState().updateProgress({ jobId: 'unrelated_done', progress: 1, status: 'done' });
    });
    await waitFor(() => {
      expect(configSettled).toBe(3);
    });
    expect(errSpy).not.toHaveBeenCalled();
    expect(screen.getByText('stale_fail')).toBeInstanceOf(HTMLElement);
    expect(useUIStore.getState().projectMetadata?.hasSources).toBe(true);
  });
});

describe('IngestView heading icon and button variants', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders h1 screen title with text-primary icon and demotes All Sources and Select Files buttons from filled', async () => {
    seedProj('proj_cta_tokens', { linkMode: 'link_only' });
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [
              { name: 'src_one', path: 'C:/one.csv' },
              { name: 'src_two', path: 'C:/two.csv' },
            ],
          }),
        ),
      ),
    );
    const { container } = renderWithProviders(<IngestView />);
    const heading = await screen.findByRole('heading', { level: 1, name: 'Data Ingestion & Normalization' });
    expect(heading).toBeInstanceOf(HTMLElement);
    const iconSvg = heading.parentElement?.querySelector('svg') ?? heading.querySelector('svg');
    expect(iconSvg?.getAttribute('class') ?? '').toContain('text-primary');
    expect(iconSvg?.getAttribute('class') ?? '').not.toContain('text-match');

    const allSourcesBtn = await screen.findByRole('button', { name: 'All Sources' });
    expect(['light', 'default']).toContain(allSourcesBtn.getAttribute('data-variant'));
    const selectFilesSpan = Array.from(container.querySelectorAll('.mantine-Button-root')).find((el) =>
      el.textContent?.includes('Select Files'),
    );
    expect(['light', 'default']).toContain(selectFilesSpan?.getAttribute('data-variant'));
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('PreIngestPreviewModal preview, column selection, cancel, and error recovery', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('previews multi-file columns/rows, resolves uid/truth defaults, supports Cancel, and submits edited choices', async () => {
    const user = userEvent.setup();
    const posted: Array<Record<string, unknown>> = [];
    seedProj('proj_preview_ok', { hasSources: false });

    server.use(
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      http.post('*/api/v1/sources/preview', async ({ request }) => {
        const body = (await request.json()) as { file_path?: string };
        if (body.file_path?.includes('patients_a')) {
          return HttpResponse.json({
            name: 'patients_a',
            columns: ['unique_id', 'full_name', 'cluster_gt'],
            types: { unique_id: 'BIGINT', full_name: 'VARCHAR', cluster_gt: 'VARCHAR' },
            rows: [{ unique_id: 1, full_name: 'Alice Martin', cluster_gt: 'c_1' }],
            total_rows: 120,
          });
        }
        return HttpResponse.json({
          name: 'patients_b',
          columns: ['given_name', 'family_name'],
          types: { given_name: 'VARCHAR', family_name: 'VARCHAR' },
          rows: [{ given_name: 'Bob', family_name: 'Lee' }],
          total_rows: 45,
        });
      }),
      http.post('*/api/v1/sources', async ({ request }) => {
        posted.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json(buildJobSubmitResponse({ job_id: `job_${String(posted.length)}` }), { status: 202 });
      }),
    );

    vi.mocked(open).mockResolvedValueOnce(['C:/data/patients_a.csv', 'C:/data/patients_b.csv']);
    const { container } = renderWithProviders(<FilePickerIngest />);
    const dropzone = await screen.findByRole('button', { name: /Upload data files dropzone/i });
    await user.click(dropzone);

    expect(await screen.findByTestId('pre-ingest-preview-modal')).toBeInstanceOf(HTMLElement);
    expect(await screen.findByText(/120 rows · 3 columns · showing 1 sample rows/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Alice Martin')).toBeInstanceOf(HTMLElement);
    expect((screen.getByTestId('preview-unique-id-select') as HTMLSelectElement).value).toBe('unique_id');
    expect((screen.getByTestId('preview-truth-col-select') as HTMLSelectElement).value).toBe('');
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByTestId('preview-file-tab-1'));
    expect(await screen.findByText(/45 rows · 2 columns · showing 1 sample rows/)).toBeInstanceOf(HTMLElement);
    expect((screen.getByTestId('preview-unique-id-select') as HTMLSelectElement).value).toBe('__row');
    await user.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByTestId('pre-ingest-preview-modal')).toBeNull();
    expect(posted).toHaveLength(0);

    vi.mocked(open).mockResolvedValueOnce(['C:/data/patients_b.csv']);
    await user.click(dropzone);
    expect(await screen.findByText('Bob')).toBeInstanceOf(HTMLElement);
    const nameInput = screen.getByTestId('preview-source-name-input');
    await user.clear(nameInput);
    expect((screen.getByTestId('confirm-ingest-btn') as HTMLButtonElement).disabled).toBe(true);
    await user.type(nameInput, 'custom_b');
    await user.selectOptions(screen.getByTestId('preview-unique-id-select'), 'given_name');
    await user.selectOptions(screen.getByTestId('preview-truth-col-select'), 'family_name');
    await confirmPreviewModal(user);

    await waitFor(() => {
      expect(posted).toEqual([
        {
          name: 'custom_b',
          file_path: 'C:/data/patients_b.csv',
          unique_id_col: 'given_name',
          truth_col: 'family_name',
        },
      ]);
    });
  });
});

describe('PreIngestPreviewModal error alert and retry handling', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('displays RFC 9457 detail and remediation alert with Retry and showToast.problem on preview error', async () => {
    const user = userEvent.setup();
    const notifSpy = vi.spyOn(notifications, 'show').mockReturnValue('toast-preview-err');
    let shouldFail = true;
    seedProj('proj_preview_err', { hasSources: false });

    server.use(
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      http.post('*/api/v1/sources/preview', () => {
        if (shouldFail) {
          return typedProblemResponse({
            status: 400,
            title: 'PREVIEW_FAILED',
            detail: 'Malformed UTF-8 header',
            remediation: 'Re-save the file as UTF-8 CSV.',
          });
        }
        return HttpResponse.json({
          name: 'recovered',
          columns: ['record_id', 'cluster_gt'],
          types: { record_id: 'BIGINT', cluster_gt: 'VARCHAR' },
          rows: [{ record_id: 7, cluster_gt: 'c_7' }],
          total_rows: 1,
        });
      }),
      http.post('*/api/v1/sources', () => HttpResponse.json(buildJobSubmitResponse({ job_id: 'job_rec' }), { status: 202 })),
    );

    vi.mocked(open).mockResolvedValueOnce(['C:/data/recovered.csv']);
    const { container } = renderWithProviders(<FilePickerIngest />);
    const uidInput = await screen.findByTestId('unique-id-input');
    await user.clear(uidInput);
    await user.type(uidInput, 'record_id');
    const truthInput = screen.getByTestId('truth-column-input');
    await user.type(truthInput, 'cluster_gt');

    await user.click(screen.getByRole('button', { name: /Upload data files dropzone/i }));
    const alertEl = await screen.findByTestId('preview-error-alert');
    expect(alertEl.textContent).toContain('Malformed UTF-8 header');
    expect(alertEl.textContent).toContain('Remediation: Re-save the file as UTF-8 CSV.');
    expect(notifSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        color: 'red',
        title: 'Failed to preview recovered: Malformed UTF-8 header',
        message: 'Remediation: Re-save the file as UTF-8 CSV.',
        autoClose: 8000,
      }),
    );
    expect(await axe(container)).toHaveNoViolations();

    shouldFail = false;
    await user.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByText(/1 rows · 2 columns/)).toBeInstanceOf(HTMLElement);
    expect((screen.getByTestId('preview-unique-id-select') as HTMLSelectElement).value).toBe('record_id');
    expect((screen.getByTestId('preview-truth-col-select') as HTMLSelectElement).value).toBe('cluster_gt');
  });
});

describe('PreIngestPreviewModal stability across background loadSources updates', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('preserves user edits, active tab, and preview cache when background job triggers loadSources() prop updates', async () => {
    const user = userEvent.setup();
    let previewCalls = 0;
    let configPhase = 0;
    seedProj('proj_modal_stable', { hasSources: true });

    server.use(
      http.get('*/api/v1/projects/config', () => {
        configPhase += 1;
        return HttpResponse.json(
          buildProjectConfig({
            sources: [
              {
                name: 'existing_src',
                path: 'C:/data/existing.csv',
                unique_id_col: configPhase <= 1 ? 'id' : 'bg_uid',
                truth_col: configPhase <= 1 ? '' : 'bg_truth',
              },
            ],
          }),
        );
      }),
      http.post('*/api/v1/sources/preview', async ({ request }) => {
        previewCalls += 1;
        const body = (await request.json()) as { file_path?: string };
        const isSecond = body.file_path?.includes('second');
        return HttpResponse.json({
          name: isSecond ? 'second' : 'first',
          columns: ['id', 'custom_pk', 'truth_col'],
          types: { id: 'BIGINT', custom_pk: 'VARCHAR', truth_col: 'VARCHAR' },
          rows: [{ id: 1, custom_pk: 'PK_1', truth_col: 'c1' }],
          total_rows: 1,
        });
      }),
    );

    vi.mocked(open).mockResolvedValueOnce(['C:/data/first.csv', 'C:/data/second.csv']);
    renderWithProviders(<FilePickerIngest />);
    await user.click(await screen.findByRole('button', { name: /Upload data files dropzone/i }));
    expect(await screen.findByTestId('pre-ingest-preview-modal')).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(previewCalls).toBe(2);
    });

    await user.click(screen.getByTestId('preview-file-tab-1'));
    const nameInput = screen.getByTestId('preview-source-name-input');
    await user.clear(nameInput);
    await user.type(nameInput, 'edited_second');
    await user.selectOptions(screen.getByTestId('preview-unique-id-select'), 'custom_pk');
    await user.selectOptions(screen.getByTestId('preview-truth-col-select'), 'truth_col');

    act(() => {
      useJobProgressStore.getState().updateProgress({ jobId: 'bg_job_done', progress: 1, status: 'done' });
    });
    await waitFor(() => {
      expect(configPhase).toBeGreaterThanOrEqual(2);
    });

    expect(previewCalls).toBe(2);
    expect(screen.getByTestId('preview-file-tab-1').getAttribute('aria-pressed')).toBe('true');
    expect((screen.getByTestId('preview-source-name-input') as HTMLInputElement).value).toBe('edited_second');
    expect((screen.getByTestId('preview-unique-id-select') as HTMLSelectElement).value).toBe('custom_pk');
    expect((screen.getByTestId('preview-truth-col-select') as HTMLSelectElement).value).toBe('truth_col');
  });

  it('ignores fuse:save-active in FilePickerIngest while activeModal is set (F-007)', async () => {
    let truthPuts = 0;
    seedProj('proj_picker_modal', { hasSources: true });
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [{ name: 's1', path: 'C:/s1.csv', unique_id_col: 'id', truth_col: 'cluster', columns: ['id', 'cluster'] }],
          }),
        ),
      ),
      http.put('*/api/v1/sources/truth-column', () => {
        truthPuts += 1;
        return HttpResponse.json({ status: 'ok' });
      }),
    );

    renderWithProviders(<FilePickerIngest />);
    const truthInput = await screen.findByTestId('truth-column-input');
    fireEvent.change(truthInput, { target: { value: 'truth_col_new' } });

    useUIStore.getState().openModal('sql_console');
    act(() => {
      window.dispatchEvent(new CustomEvent('fuse:save-active'));
    });
    await act(async () => {
      await Promise.resolve();
    });
    expect(truthPuts).toBe(0);

    useUIStore.getState().closeModal();
    act(() => {
      window.dispatchEvent(new CustomEvent('fuse:save-active'));
    });
    await waitFor(() => expect(truthPuts).toBe(1));
  });
});
