import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { open } from '@tauri-apps/plugin-dialog';
import { isTauri } from '@tauri-apps/api/core';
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
import { IngestView } from './IngestView';
import { FilePickerIngest } from './ingest/FilePickerIngest';

vi.mock('@tauri-apps/plugin-dialog', () => ({ open: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ isTauri: vi.fn(() => false) }));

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
      useUIStore.getState().updateProjectMetadata({
        isNormalized: true,
        hasModel: true,
        hasPredictions: true,
        hasClusters: true,
      });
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
