import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { CompletenessChartCard, LazyColumnProfileChart, SampleRecordsCard } from './ExploratoryCharts';

vi.mock('@/charts/VegaChart', () => ({
  VegaChart: ({ title }: { title?: string }) => <div data-testid="mock-exp-vega">{title}</div>,
}));

describe('ExploratoryCharts: CompletenessChartCard, LazyColumnProfileChart & SampleRecordsCard', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_exp');
  });
  afterEach(() => vi.restoreAllMocks());

  it('toggles completeness chart across single/all sources, errors, and renders column profile expressions', async () => {
    const user = userEvent.setup();
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/charts/completeness', ({ request }) => {
        const src = new URL(request.url).searchParams.get('source_name');
        if (src === '__all__') {
          return HttpResponse.json({ detail: 'Completeness failed' }, { status: 400 });
        }
        return HttpResponse.json({ kind: 'completeness', spec: { data: { values: [{ col: 'a', pct: 1 }] } } });
      }),
      http.get('http://127.0.0.1:8001/api/v1/charts/profile_column', ({ request }) => {
        const col = new URL(request.url).searchParams.get('column');
        if (col === 'LOWER(name)') {
          return HttpResponse.json({ kind: 'profile_column', spec: { data: { values: [] } } });
        }
        return HttpResponse.json({ kind: 'profile_column', spec: { data: { values: [{ v: 'a', c: 1 }] } } });
      }),
    );

    renderWithProviders(
      <>
        <CompletenessChartCard activeSource="crm" availableSources={['crm', 'erp']} />
        <LazyColumnProfileChart sourceName="crm" columnName="name" />
      </>,
    );

    await user.click(screen.getByRole('button', { name: /Show Completeness Chart/i }));
    await waitFor(() => expect(screen.getAllByTestId('mock-exp-vega').length).toBeGreaterThanOrEqual(2));

    await user.click(screen.getByRole('radio', { name: 'All Sources' }));
    await waitFor(() => expect(screen.getByText(/Completeness failed/i)).toBeInstanceOf(HTMLElement));

    const exprInput = screen.getByLabelText('Profile expression for name');
    fireEvent.change(exprInput, { target: { value: 'LOWER(name)' } });
    fireEvent.submit(exprInput.closest('form')!);
    await waitFor(() => expect(screen.getByText(/No profile chart data available for "LOWER\(name\)"/)).toBeInstanceOf(HTMLElement));
  });

  it('renders SampleRecordsCard with server grid, sorting, complex cell values, error fallback & toggle', async () => {
    const user = userEvent.setup();
    const onPageChange = vi.fn();
    server.use(
      http.post('http://127.0.0.1:8001/api/v1/grid/query', () =>
        HttpResponse.json({
          table_name: 'src_crm',
          columns: ['name', 'meta'],
          rows: [{ name: null, meta: { tag: 1 } }],
          total_rows: 20,
          offset: 0,
          limit: 10,
        }),
      ),
    );

    const { rerender } = renderWithProviders(
      <SampleRecordsCard
        activeSource="crm"
        projectMatched
        displayedColumns={['name', 'meta']}
        sampleRecords={[{ name: 'fallback', meta: 'm' }]}
        samplePageIndex={0}
        onPageChange={onPageChange}
        doneAt={1}
      />,
    );
    await waitFor(() => expect(screen.getByText('{"tag":1}')).toBeInstanceOf(HTMLElement));
    expect(screen.getByText('null')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('columnheader', { name: 'name' }));
    await user.click(screen.getByRole('button', { name: /Hide Sample/i }));
    expect(screen.queryByRole('region', { name: 'Data Grid' })).toBeNull();

    // Unmatched project uses empty fallback
    rerender(
      <SampleRecordsCard
        activeSource=""
        projectMatched={false}
        displayedColumns={[]}
        samplePageIndex={0}
        onPageChange={onPageChange}
        doneAt={2}
      />,
    );
    expect(screen.getByText('Sample Records Preview')).toBeInstanceOf(HTMLElement);
  });
});
