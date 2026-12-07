import { beforeEach, describe, expect, it, vi } from 'vitest';
import { act, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClientProvider } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { open as openDialog } from '@tauri-apps/plugin-dialog';
import { server } from '@/test/setup';
import { createTestQueryClient, renderWithMantine } from '@/test/utils';
import { ApiClient } from '@/api/client';
import { useUIStore } from '@/state/useUIStore';
import { PairwiseLabelImportModal } from './PairwiseLabelImportModal';

vi.mock('@tauri-apps/plugin-dialog', () => ({
  open: vi.fn(),
}));

const CLIENT = new ApiClient({
  port: 8001,
  token: 'tok',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
});

describe('PairwiseLabelImportModal: browse, detect columns, and project reset', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useUIStore.setState({ selectedProject: 'p_imp' });
  });

  it('browses files, detects columns with fallback and exact matching, handles errors, and resets on project switch', async () => {
    const user = userEvent.setup();
    vi.mocked(openDialog).mockResolvedValueOnce('C:\\data\\labels.csv').mockRejectedValueOnce(new Error('cancelled'));

    let previewMode: 'fallback' | 'exact' | 'error' = 'fallback';
    server.use(
      http.post('http://127.0.0.1:8001/api/v1/sources/preview', () => {
        if (previewMode === 'error') return new HttpResponse(null, { status: 400 });
        if (previewMode === 'exact') {
          return HttpResponse.json({
            columns: ['unique_id_l', 'unique_id_r', 'clerical_match_score'],
            rows: [],
          });
        }
        return HttpResponse.json({ columns: ['id_left', 'id_right', 'label_score'], rows: [] });
      }),
    );

    const qc = createTestQueryClient();
    renderWithMantine(
      <QueryClientProvider client={qc}>
        <PairwiseLabelImportModal open={true} onClose={vi.fn()} client={CLIENT} />
      </QueryClientProvider>,
    );

    await user.click(screen.getByRole('button', { name: /Detect Columns/i }));

    await user.click(screen.getByRole('button', { name: /Browse/i }));
    await waitFor(() =>
      expect((screen.getByTestId('import-file-path-input') as HTMLInputElement).value).toBe('C:\\data\\labels.csv'),
    );
    await user.click(screen.getByRole('button', { name: /Browse/i }));

    await user.click(screen.getByRole('button', { name: /Detect Columns/i }));
    await waitFor(() => expect(screen.getByLabelText('Left ID Column').tagName).toBe('SELECT'));
    expect((screen.getByLabelText('Left ID Column') as HTMLSelectElement).value).toBe('id_left');
    expect((screen.getByLabelText('Right ID Column') as HTMLSelectElement).value).toBe('id_right');
    expect((screen.getByLabelText('Match Score Column') as HTMLSelectElement).value).toBe('label_score');

    previewMode = 'exact';
    await user.click(screen.getByRole('button', { name: /Detect Columns/i }));
    await waitFor(() =>
      expect((screen.getByLabelText('Match Score Column') as HTMLSelectElement).value).toBe('clerical_match_score'),
    );

    previewMode = 'error';
    await user.click(screen.getByRole('button', { name: /Detect Columns/i }));

    act(() => {
      useUIStore.setState({ selectedProject: 'p_imp_2' });
    });
    await waitFor(() => expect((screen.getByTestId('import-file-path-input') as HTMLInputElement).value).toBe(''));
    expect(screen.getByLabelText('Left ID Column').tagName).toBe('INPUT');
  });
});

describe('PairwiseLabelImportModal: import submission flows', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useUIStore.setState({ selectedProject: 'p_imp_sub' });
  });

  it('imports holdout and positive-only imported labels, handles count-only response and API errors', async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const onSuccess = vi.fn();
    const bodies: Array<Record<string, unknown>> = [];
    let importResp: 'counts' | 'simple' | 'error' = 'counts';

    server.use(
      http.post('http://127.0.0.1:8001/api/v1/review/labels/import', async ({ request }) => {
        bodies.push((await request.json()) as Record<string, unknown>);
        if (importResp === 'error') return new HttpResponse(null, { status: 400 });
        if (importResp === 'simple') return HttpResponse.json({ imported_count: 5 });
        return HttpResponse.json({ imported_count: 10, positive_count: 6, negative_count: 4 });
      }),
    );

    const qc = createTestQueryClient();
    renderWithMantine(
      <QueryClientProvider client={qc}>
        <PairwiseLabelImportModal
          open={true}
          onClose={onClose}
          onSuccess={onSuccess}
          client={CLIENT}
          defaultKind="holdout"
          roundId="rnd_h1"
        />
      </QueryClientProvider>,
    );

    expect(screen.getByText('Import Holdout Worksheet Annotations')).toBeInstanceOf(HTMLElement);
    await user.type(screen.getByTestId('import-file-path-input'), 'C:\\holdout.csv');
    await user.click(screen.getByTestId('submit-import-labels-btn'));

    await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1));
    expect(bodies[0]).toMatchObject({
      file_path: 'C:\\holdout.csv',
      kind: 'holdout',
      round_id: 'rnd_h1',
      label_set_name: 'Holdout Measuring Set',
      positive_only: false,
    });

    importResp = 'simple';
    await user.selectOptions(screen.getByTestId('import-target-kind-select'), 'imported');
    const nameInput = screen.getByTestId('import-label-set-name-input');
    await user.clear(nameInput);
    await user.type(nameInput, 'custom_set');
    await user.click(screen.getByLabelText('Positive-only pairs'));
    await user.click(screen.getByTestId('submit-import-labels-btn'));

    await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(2));
    expect(bodies[1]).toMatchObject({
      label_set_name: 'custom_set',
      positive_only: true,
      score_col: null,
    });

    importResp = 'error';
    await user.click(screen.getByTestId('submit-import-labels-btn'));
    await waitFor(() => expect(bodies).toHaveLength(3));
    expect(onClose).toHaveBeenCalledTimes(2);
  });
});
