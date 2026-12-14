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
import { showToast } from '@/lib/toast';
import {
  buildJobSubmitResponse,
  buildProjectConfig,
  typedProblemResponse
} from '@/test/mswTyped';
import { IngestView } from '../IngestView';
import { FilePickerIngest } from './FilePickerIngest';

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

  it('renders dropzone as semantic button, activates via user keyboard Tab/Enter/Space, and passes vitest-axe', async () => {
    const user = userEvent.setup();
    seedProj('proj_a11y', { hasSources: false });
    server.use(
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      mockDefaultPreview(),
    );

    const { container } = renderWithProviders(<FilePickerIngest />);
    const dropzone = await screen.findByRole('button', { name: /Upload data files dropzone/i });
    expect(dropzone.tagName).toBe('BUTTON');
    expect(dropzone.getAttribute('type')).toBe('button');
    expect(await axe(container)).toHaveNoViolations();

    vi.mocked(open).mockResolvedValue(null);
    dropzone.focus();
    expect(document.activeElement).toBe(dropzone);
    await user.keyboard('{Enter}');
    await user.keyboard(' ');
    expect(open).toHaveBeenCalledTimes(2);
  });
});

describe('FilePickerIngest modal shortcut guard', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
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
