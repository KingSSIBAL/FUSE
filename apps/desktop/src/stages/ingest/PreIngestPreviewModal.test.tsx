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
import { notifications } from '@mantine/notifications';
import {
  buildJobSubmitResponse,
  buildProjectConfig,
  typedProblemResponse
} from '@/test/mswTyped';
import * as EngineContextMod from '@/context/EngineContext';
import { FilePickerIngest } from './FilePickerIngest';
import { PreIngestPreviewModal } from './PreIngestPreviewModal';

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

async function confirmPreviewModal(user: ReturnType<typeof userEvent.setup>) {
  const btn = (await screen.findByTestId('confirm-ingest-btn')) as HTMLButtonElement;
  await waitFor(() => {
    expect(btn.disabled).toBe(false);
  });
  await user.click(btn);
}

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
});

describe('PreIngestPreviewModal validation, cell formatting, and fallback branches', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('validates invalid identifier and duplicate source names, formats null/boolean/object cells, and handles empty rows', async () => {
    const user = userEvent.setup();
    seedProj('proj_preview_val', { hasSources: false });

    server.use(
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      http.post('*/api/v1/sources/preview', async ({ request }) => {
        const body = (await request.json()) as { file_path?: string };
        if (body.file_path?.includes('empty')) {
          return HttpResponse.json({
            name: 'empty',
            columns: ['id', 'flag', 'meta', 'missing'],
            types: { id: 'BIGINT' },
            rows: [],
            total_rows: 0,
          });
        }
        return HttpResponse.json({
          name: 'rich',
          columns: ['id', 'flag', 'meta', 'missing'],
          types: { id: 'BIGINT', flag: 'BOOLEAN', meta: 'JSON' },
          rows: [{ id: 1, flag: true, meta: { a: 1 }, missing: null }],
          total_rows: 1,
        });
      }),
    );

    vi.mocked(open).mockResolvedValueOnce(['C:/data/rich.csv', 'C:/data/empty.csv']);
    renderWithProviders(<FilePickerIngest />);
    await user.click(await screen.findByRole('button', { name: /Upload data files dropzone/i }));
    expect(await screen.findByTestId('pre-ingest-preview-modal')).toBeInstanceOf(HTMLElement);

    // Rich cell formatting: boolean, JSON object, null, and default 'id' resolution
    expect(await screen.findByText('true')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('{"a":1}')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('null')).toBeInstanceOf(HTMLElement);
    expect((screen.getByTestId('preview-unique-id-select') as HTMLSelectElement).value).toBe('id');

    // Invalid identifier error
    const nameInput = screen.getByTestId('preview-source-name-input');
    await user.clear(nameInput);
    await user.type(nameInput, '123-bad');
    expect(screen.getByText(/Use letters, numbers, and underscores/i)).toBeInstanceOf(HTMLElement);
    expect((screen.getByTestId('confirm-ingest-btn') as HTMLButtonElement).disabled).toBe(true);

    // Duplicate source name error across tabs
    await user.clear(nameInput);
    await user.type(nameInput, 'empty');
    expect(screen.getByText('Source names must be unique.')).toBeInstanceOf(HTMLElement);
    expect((screen.getByTestId('confirm-ingest-btn') as HTMLButtonElement).disabled).toBe(true);

    // Switch to second tab to exercise empty rows message & fallback VARCHAR type badge
    await user.click(screen.getByTestId('preview-file-tab-1'));
    expect(await screen.findByText('No sample rows available.')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('missing: VARCHAR')).toBeInstanceOf(HTMLElement);
  });

  it('keeps __row default when preferred uniqueIdCol is __row and shows error icon on failed multi-file tab', async () => {
    const user = userEvent.setup();
    seedProj('proj_preview_row', { hasSources: false });

    server.use(
      http.get('*/api/v1/projects/config', () => HttpResponse.json(buildProjectConfig({ sources: [] }))),
      http.post('*/api/v1/sources/preview', async ({ request }) => {
        const body = (await request.json()) as { file_path?: string };
        if (body.file_path?.includes('broken')) {
          return typedProblemResponse({ status: 400, title: 'BAD_FILE', detail: 'Corrupt parquet' });
        }
        return HttpResponse.json({
          name: 'good',
          columns: ['id', 'label'],
          types: { id: 'BIGINT', label: 'VARCHAR' },
          rows: [{ id: 1, label: 'ok' }],
          total_rows: 1,
        });
      }),
    );

    vi.mocked(open).mockResolvedValueOnce(['C:/data/good.csv', 'C:/data/broken.parquet']);
    renderWithProviders(<FilePickerIngest />);
    const uidInput = await screen.findByTestId('unique-id-input');
    await user.clear(uidInput);
    await user.type(uidInput, '__row');

    await user.click(screen.getByRole('button', { name: /Upload data files dropzone/i }));
    expect(await screen.findByText('ok')).toBeInstanceOf(HTMLElement);
    expect((screen.getByTestId('preview-unique-id-select') as HTMLSelectElement).value).toBe('__row');
    expect((screen.getByTestId('confirm-ingest-btn') as HTMLButtonElement).disabled).toBe(true);
  });
});

describe('PreIngestPreviewModal direct disconnected and closed states', () => {
  beforeEach(resetIngestEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('handles closed modal and disconnected engine error', async () => {
    vi.spyOn(EngineContextMod, 'useEngine').mockReturnValue({
      status: 'error',
      endpoint: null,
      client: null,
      error: null,
      retryConnect: vi.fn(async () => {}),
      isTauriMode: false,
    });
    const item = { id: 'i1', name: 'offline_src', path: 'C:/offline.csv', format: 'csv' as const, sizeBytes: 10 };
    const { rerender } = renderWithProviders(
      <PreIngestPreviewModal
        opened={false}
        items={[]}
        defaultUniqueIdCol=""
        defaultTruthCol=""
        onConfirm={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    expect(screen.queryByTestId('pre-ingest-preview-modal')).toBeNull();

    rerender(
      <PreIngestPreviewModal
        opened
        items={[item]}
        defaultUniqueIdCol=""
        defaultTruthCol=""
        onConfirm={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    const alert = await screen.findByTestId('preview-error-alert');
    expect(alert.textContent).toContain('Engine client is not connected.');
  });
});
