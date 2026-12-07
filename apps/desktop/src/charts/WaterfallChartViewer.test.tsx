import { beforeEach, describe, expect, it, vi } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';
import { WaterfallChartViewer } from './WaterfallChartViewer';

vi.mock('vega-embed', () => ({
  default: vi.fn().mockResolvedValue({
    view: { finalize: vi.fn(), addEventListener: vi.fn(), signal: vi.fn() },
  }),
}));

describe('WaterfallChartViewer: quarantine and direct props', () => {
  beforeEach(() => {
    useUIStore.setState({ selectedProject: 'p_wf', projectMetadata: null });
    useReviewStore.getState().resetReviewStore();
  });

  it('quarantines waterfall view during an active blind holdout round', () => {
    useReviewStore.setState({
      queueSource: 'holdout',
      candidatePairs: [{ uid_l: '1', uid_r: '2', src_l: 'a', src_r: 'a' }],
      labelledCount: 0,
    });
    renderWithProviders(<WaterfallChartViewer uid_l="1" uid_r="2" />);
    expect(screen.getByText(/Blind holdout active/i)).toBeInstanceOf(HTMLElement);
  });

  it('quarantines waterfall view when score-pair responds with HOLDOUT_BLIND_LOCKED', async () => {
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => HttpResponse.json({ sources: [] })),
      http.post('http://127.0.0.1:8001/api/v1/charts/score-pair', () =>
        HttpResponse.json(
          { type: 'about:blank', title: 'Locked', status: 423, code: 'HOLDOUT_BLIND_LOCKED' },
          { status: 423 },
        ),
      ),
    );
    renderWithProviders(<WaterfallChartViewer uid_l="10" uid_r="20" modelVersion="v2" finalWeight={4.25} />);
    await waitFor(() => expect(screen.getByText(/Blind holdout active/i)).toBeInstanceOf(HTMLElement));
  });
});

describe('WaterfallChartViewer: preview pairs, multi-source custom lookup, and errors', () => {
  beforeEach(() => {
    useUIStore.setState({ selectedProject: 'p_wf2', projectMetadata: null });
    useReviewStore.getState().resetReviewStore();
  });

  it('switches preview pairs, runs multi-source custom pair lookup with error & clear, and handles empty state', async () => {
    const user = userEvent.setup();
    const scoreCalls: Array<Record<string, unknown>> = [];
    let failCustom = false;

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () =>
        HttpResponse.json({ sources: [{ name: 'crm' }, { name: 'erp' }] }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/predict/pairs', () =>
        HttpResponse.json({
          rows: [
            {
              join_key_l: '1',
              join_key_r: '2',
              match_weight: 5.5,
              match_probability: 0.98,
              source_dataset_l: 'crm',
              source_dataset_r: 'erp',
            },
            {
              join_key_l: '3',
              join_key_r: '4',
              match_weight: -1.2,
              match_probability: 0.3,
              source_dataset_l: null,
              source_dataset_r: null,
            },
          ],
        }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/charts/score-pair', async ({ request }) => {
        const body = (await request.json()) as Record<string, unknown>;
        scoreCalls.push(body);
        if (failCustom) {
          return HttpResponse.json({ detail: 'pair not found' }, { status: 400 });
        }
        return HttpResponse.json({ spec: { mark: 'bar', data: { values: [] } } });
      }),
    );

    renderWithProviders(<WaterfallChartViewer />);
    const pairSelect = await screen.findByLabelText('Select candidate pair for waterfall breakdown');
    expect(screen.getByText(/Net Match Weight:/i)).toBeInstanceOf(HTMLElement);

    await user.selectOptions(pairSelect, '1');
    await waitFor(() => expect(scoreCalls.some((c) => c['uid_l'] === '3' && c['uid_r'] === '4')).toBe(true));

    await user.selectOptions(screen.getByLabelText('Left source dataset'), 'erp');
    await user.selectOptions(screen.getByLabelText('Right source dataset'), 'crm');
    await user.type(screen.getByLabelText('Lookup left record ID'), ' 99 ');
    await user.type(screen.getByLabelText('Lookup right record ID'), ' 100 ');

    failCustom = true;
    await user.click(screen.getByRole('button', { name: /Inspect Pair/i }));
    await waitFor(() => expect(screen.getByRole('alert').textContent).toMatch(/pair not found/i));
    expect(scoreCalls.some((c) => c['uid_l'] === '99' && c['src_l'] === 'erp' && c['src_r'] === 'crm')).toBe(true);

    failCustom = false;
    await user.click(screen.getByRole('button', { name: /Clear/i }));
    await waitFor(() => expect(screen.queryByRole('button', { name: /Clear/i })).toBeNull());
  });

  it('renders empty state when preview and config endpoints fail', async () => {
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => new HttpResponse(null, { status: 400 })),
      http.get('http://127.0.0.1:8001/api/v1/predict/pairs', () => new HttpResponse(null, { status: 400 })),
    );
    renderWithProviders(<WaterfallChartViewer />);
    await waitFor(() =>
      expect(screen.getByText(/No pair selected for waterfall breakdown/i)).toBeInstanceOf(HTMLElement),
    );
  });
});
