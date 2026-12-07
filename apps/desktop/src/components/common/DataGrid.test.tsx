import { describe, it, expect, vi, afterEach } from 'vitest';
import fc from 'fast-check';
import { fireEvent, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import type { ColumnDef, SortingState } from '@tanstack/react-table';
import { ApiError } from '@/api/client';
import { renderWithMantine } from '@/test/utils';
import { DataGrid } from './DataGrid';

interface DemoRow extends Record<string, unknown> {
  id: string;
  name: string;
  score: number;
}

const DEMO_COLUMNS: Array<ColumnDef<DemoRow>> = [
  { accessorKey: 'id', header: 'Record ID' },
  { accessorKey: 'name', header: 'Full Name' },
  { accessorKey: 'score', header: 'Match Weight', meta: { isNumeric: true } },
];

function installVirtualizerGeometry(viewportHeight = 256, viewportWidth = 960): () => void {
  const origResizeObserver = globalThis.ResizeObserver;
  const origGetBcr = HTMLElement.prototype.getBoundingClientRect;
  const origClientHeight = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'clientHeight');
  const origOffsetHeight = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'offsetHeight');
  const origOffsetWidth = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'offsetWidth');

  Object.defineProperty(HTMLElement.prototype, 'clientHeight', {
    configurable: true,
    get() {
      return (this as HTMLElement).getAttribute('role') === 'region' ? viewportHeight : 32;
    },
  });
  Object.defineProperty(HTMLElement.prototype, 'offsetHeight', {
    configurable: true,
    get() {
      return (this as HTMLElement).getAttribute('role') === 'region' ? viewportHeight : 32;
    },
  });
  Object.defineProperty(HTMLElement.prototype, 'offsetWidth', {
    configurable: true,
    get() {
      return viewportWidth;
    },
  });

  HTMLElement.prototype.getBoundingClientRect = function (): DOMRect {
    const isRegion = this.getAttribute('role') === 'region';
    const height = isRegion ? viewportHeight : 32;
    return {
      x: 0,
      y: 0,
      top: 0,
      left: 0,
      width: viewportWidth,
      height,
      right: viewportWidth,
      bottom: height,
      toJSON: () => ({}),
    } as DOMRect;
  };

  globalThis.ResizeObserver = class MockResizeObserver {
    private readonly cb: ResizeObserverCallback;
    constructor(cb: ResizeObserverCallback) {
      this.cb = cb;
    }
    observe(target: Element): void {
      const height = target.getAttribute('role') === 'region' ? viewportHeight : 32;
      this.cb(
        [
          {
            target,
            contentRect: {
              x: 0,
              y: 0,
              top: 0,
              left: 0,
              width: viewportWidth,
              height,
              right: viewportWidth,
              bottom: height,
              toJSON: () => ({}),
            } as DOMRectReadOnly,
            borderBoxSize: [],
            contentBoxSize: [],
            devicePixelContentBoxSize: [],
          },
        ],
        this as unknown as ResizeObserver,
      );
    }
    unobserve(): void {}
    disconnect(): void {}
  };

  return () => {
    globalThis.ResizeObserver = origResizeObserver;
    HTMLElement.prototype.getBoundingClientRect = origGetBcr;
    if (origClientHeight) {
      Object.defineProperty(HTMLElement.prototype, 'clientHeight', origClientHeight);
    } else {
      delete (HTMLElement.prototype as { clientHeight?: number }).clientHeight;
    }
    if (origOffsetHeight) {
      Object.defineProperty(HTMLElement.prototype, 'offsetHeight', origOffsetHeight);
    } else {
      delete (HTMLElement.prototype as { offsetHeight?: number }).offsetHeight;
    }
    if (origOffsetWidth) {
      Object.defineProperty(HTMLElement.prototype, 'offsetWidth', origOffsetWidth);
    } else {
      delete (HTMLElement.prototype as { offsetWidth?: number }).offsetWidth;
    }
  };
}

describe('DataGrid virtualization & skeleton states', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('mounts <= 35 DOM <tr> rows on a 10,000-row dataset and updates visible slice on scroll', () => {
    const restoreGeometry = installVirtualizerGeometry(256, 960);
    try {
      const dataset: DemoRow[] = Array.from({ length: 10_000 }, (_, i) => ({
        id: `rec_${i + 1}`,
        name: `Entity ${i + 1}`,
        score: Number(((i % 100) * 0.1).toFixed(1)),
      }));

      const { container } = renderWithMantine(
        <DataGrid data={dataset} columns={DEMO_COLUMNS} totalRows={10_000} pageSize={10_000} />,
      );

      const allTrsAtTop = container.querySelectorAll('tr');
      expect(allTrsAtTop.length).toBeGreaterThan(5);
      expect(allTrsAtTop.length).toBeLessThanOrEqual(35);
      expect(screen.getByText('rec_1')).toBeInstanceOf(HTMLElement);
      expect(screen.queryByText('rec_500')).toBeNull();

      const scrollRegion = screen.getByRole('region', { name: 'Data Grid' });
      Object.defineProperty(scrollRegion, 'scrollTop', { value: 3200, writable: true, configurable: true });
      fireEvent.scroll(scrollRegion);

      const allTrsMidScroll = container.querySelectorAll('tr');
      expect(allTrsMidScroll.length).toBeLessThanOrEqual(35);
      expect(screen.getByText('rec_101')).toBeInstanceOf(HTMLElement);
      expect(screen.queryByText('rec_1')).toBeNull();
    } finally {
      restoreGeometry();
    }
  });

  it('caps pre-measurement fallback at 50 rows when ResizeObserver reports zero height', () => {
    const dataset: DemoRow[] = Array.from({ length: 120 }, (_, i) => ({
      id: `pre_${i + 1}`,
      name: `Row ${i + 1}`,
      score: i,
    }));

    renderWithMantine(
      <DataGrid data={dataset} columns={DEMO_COLUMNS} totalRows={120} pageSize={120} />,
    );

    expect(screen.getByText('pre_50')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('pre_51')).toBeNull();
  });

  it('renders 6 skeleton rows with zero spinners while loading (DESIGN_BRIEF §7)', () => {
    const { container } = renderWithMantine(
      <DataGrid data={[]} columns={DEMO_COLUMNS} totalRows={200} pageSize={50} isLoading />,
    );

    const bodyRows = container.querySelectorAll('tbody tr');
    expect(bodyRows).toHaveLength(6);
    for (const row of Array.from(bodyRows)) {
      expect(row.className).toContain('animate-pulse');
    }
    expect(container.querySelector('[role="progressbar"]')).toBeNull();
    expect(container.querySelector('.animate-spin')).toBeNull();
    expect(container.querySelector('.mantine-Loader-root')).toBeNull();
    expect((screen.getByRole('button', { name: 'Previous page' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: 'Next page' }) as HTMLButtonElement).disabled).toBe(true);
  });
});

describe('DataGrid typography, 10,000-row OFFSET cap & RFC 9457 error handling', () => {
  it('applies right-aligned tabular-nums to numeric columns and pagination counters', () => {
    const rows: DemoRow[] = [
      { id: 'rec_1', name: 'Ada Lovelace', score: 12.45 },
      { id: 'rec_2', name: 'Grace Hopper', score: -3.1 },
    ];
    const { container } = renderWithMantine(
      <DataGrid data={rows} columns={DEMO_COLUMNS} totalRows={120} pageSize={50} />,
    );

    const numericHeader = screen.getByRole('columnheader', { name: 'Match Weight' });
    expect(numericHeader.className).toContain('text-right');
    const textHeader = screen.getByRole('columnheader', { name: 'Full Name' });
    expect(textHeader.className).not.toContain('text-right');

    const scoreCell = screen.getByText('12.45').closest('td');
    expect(scoreCell).not.toBeNull();
    expect(scoreCell?.className).toContain('text-right');
    expect(scoreCell?.className).toContain('tabular-nums');

    const nameCell = screen.getByText('Ada Lovelace').closest('td');
    expect(nameCell?.className).not.toContain('tabular-nums');

    const counterEl = screen.getByText('Showing 1–2 of 120 rows');
    expect(counterEl.className).toContain('tabular-nums');
    expect(container.querySelectorAll('.tabular-nums').length).toBeGreaterThanOrEqual(3);
  });

  it('displays the 10,000-row sorted OFFSET cap warning when sorted and pages freely past 10,000 when unsorted', async () => {
    const user = userEvent.setup();
    const onPageChange = vi.fn();
    const rows: DemoRow[] = [{ id: 'cap_1', name: 'Boundary Record', score: 4.2 }];
    const activeSort: SortingState = [{ id: 'score', desc: true }];

    const { rerender } = renderWithMantine(
      <DataGrid
        data={rows}
        columns={DEMO_COLUMNS}
        totalRows={50_578}
        pageSize={50}
        pageIndex={250}
        onPageChange={onPageChange}
      />,
    );

    expect(screen.queryByText(/Reached 10,000-row sorted inspection cap/i)).toBeNull();
    const unsortedNextBtn = screen.getByRole('button', { name: 'Next page' }) as HTMLButtonElement;
    expect(unsortedNextBtn.disabled).toBe(false);
    await user.click(unsortedNextBtn);
    expect(onPageChange).toHaveBeenCalledWith(251);

    onPageChange.mockClear();
    rerender(
      <DataGrid
        data={rows}
        columns={DEMO_COLUMNS}
        totalRows={25_000}
        pageSize={50}
        pageIndex={198}
        sorting={activeSort}
        onSortingChange={() => {}}
        onPageChange={onPageChange}
      />,
    );

    expect(screen.queryByText(/Reached 10,000-row sorted inspection cap/i)).toBeNull();
    const nextBtnBeforeCap = screen.getByRole('button', { name: 'Next page' }) as HTMLButtonElement;
    expect(nextBtnBeforeCap.disabled).toBe(false);
    await user.click(nextBtnBeforeCap);
    expect(onPageChange).toHaveBeenCalledWith(199);

    rerender(
      <DataGrid
        data={rows}
        columns={DEMO_COLUMNS}
        totalRows={25_000}
        pageSize={50}
        pageIndex={199}
        sorting={activeSort}
        onSortingChange={() => {}}
        onPageChange={onPageChange}
      />,
    );

    const warning = screen.getByText(
      'Reached 10,000-row sorted inspection cap. Use filter expressions or export for full analysis.',
    );
    expect(warning).toBeInstanceOf(HTMLElement);
    expect((screen.getByRole('button', { name: 'Next page' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: 'Previous page' }) as HTMLButtonElement).disabled).toBe(false);
  });

  it('surfaces RFC 9457 ApiError remediation message, hides stale rows, and recovers cleanly', () => {
    const apiErr = new ApiError(503, {
      type: 'https://fuse.local/problems/duckdb-busy',
      title: 'DuckDB cursor busy',
      status: 503,
      detail: 'Temporary memory spill lock',
      remediation: 'Wait for the active scoring slice to complete and retry.',
      request_id: 'req_grid_99',
    });

    const staleRows: DemoRow[] = [{ id: 'stale_1', name: 'Stale Entity', score: 1.0 }];
    const { rerender } = renderWithMantine(
      <DataGrid
        data={staleRows}
        columns={DEMO_COLUMNS}
        totalRows={120}
        pageSize={50}
        isError
        errorMessage={apiErr.message}
      />,
    );

    expect(screen.getByText(/DuckDB cursor busy/)).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/Remediation: Wait for the active scoring slice to complete and retry\./)).toBeInstanceOf(
      HTMLElement,
    );
    expect(screen.getByText('Showing 0 of 120 rows')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('Stale Entity')).toBeNull();

    rerender(<DataGrid data={[]} columns={DEMO_COLUMNS} totalRows={120} pageSize={50} emptyMessage="Zero matches" />);
    expect(screen.getByText('Zero matches')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Showing 0 of 120 rows')).toBeInstanceOf(HTMLElement);

    rerender(<DataGrid data={staleRows} columns={DEMO_COLUMNS} totalRows={120} pageSize={50} />);
    expect(screen.getByText('Stale Entity')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Showing 1–1 of 120 rows')).toBeInstanceOf(HTMLElement);
  });
});

describe('DataGrid keyboard navigation, clipboard sanitization & WCAG 2.2 AA axe checks', () => {
  it('supports keyboard sorting, Enter/Space row activation, local pagination, and OWASP clipboard copy', async () => {
    const user = userEvent.setup();
    const onRowClick = vi.fn<(row: DemoRow) => void>();
    const onSortingChange = vi.fn<(updater: SortingState | ((old: SortingState) => SortingState)) => void>();
    const rows: DemoRow[] = [
      { id: 'r_2', name: '=CMD()', score: 5.5 },
      { id: 'r_1', name: 'Alpha', score: 9.1 },
      { id: 'r_3', name: 'Gamma', score: 1.2 },
    ];

    renderWithMantine(
      <DataGrid
        data={rows}
        columns={DEMO_COLUMNS}
        pageSize={2}
        onRowClick={onRowClick}
        onSortingChange={onSortingChange}
      />,
    );

    const idHeader = screen.getByRole('columnheader', { name: 'Record ID' });
    idHeader.focus();
    await user.keyboard('{Enter}');
    expect(onSortingChange).toHaveBeenCalledTimes(1);

    const dataRows = screen.getAllByRole('row');
    const firstBodyRow = dataRows[1]!;
    firstBodyRow.focus();
    await user.keyboard('{Enter}');
    expect(onRowClick).toHaveBeenCalledWith(rows[0]);

    await user.keyboard(' ');
    expect(onRowClick).toHaveBeenCalledTimes(2);

    const setData = vi.fn();
    vi.spyOn(window, 'getSelection').mockReturnValue({
      toString: () => '=CMD()\t5.5',
    } as unknown as Selection);
    const gridRegion = screen.getByRole('region', { name: 'Data Grid' });
    expect(gridRegion.className).not.toContain('focus:ring-ring/40');
    expect(gridRegion.className).not.toContain('focus:outline-none');
    expect(gridRegion.className).toContain('focus-visible:ring-2');
    expect(gridRegion.className).toContain('focus-visible:ring-ring');
    fireEvent.copy(gridRegion, { clipboardData: { setData } });
    expect(setData).toHaveBeenCalledWith('text/plain', "'=CMD()\t5.5");
  });

  it('passes vitest-axe WCAG 2.2 AA accessibility checks across populated, loading, and warning states', async () => {
    const rows: DemoRow[] = [
      { id: 'a1', name: 'Alice', score: 4.5 },
      { id: 'a2', name: 'Bob', score: -1.2 },
    ];

    const { container, rerender } = renderWithMantine(
      <DataGrid
        data={rows}
        columns={DEMO_COLUMNS}
        totalRows={20_000}
        pageSize={50}
        pageIndex={199}
        sorting={[{ id: 'score', desc: true }]}
        onSortingChange={() => {}}
        onPageChange={() => {}}
      />,
    );
    expect(await axe(container)).toHaveNoViolations();

    rerender(<DataGrid data={[]} columns={DEMO_COLUMNS} totalRows={200} pageSize={50} isLoading />);
    expect(await axe(container)).toHaveNoViolations();

    rerender(<DataGrid data={[]} columns={DEMO_COLUMNS} totalRows={0} emptyMessage="Nothing ingested yet" />);
    expect(await axe(container)).toHaveNoViolations();
  });

  it('disables sorting and avoids TanStack resetPageIndex render loop on server-paged grids (F-009)', async () => {
    const user = userEvent.setup();
    const onRowClick = vi.fn<(row: DemoRow) => void>();
    const rows: DemoRow[] = [
      { id: 'r1', name: 'Zed', score: 1.0 },
      { id: 'r2', name: 'Amy', score: 9.0 },
    ];
    let renders = 0;
    function Harness({ tick }: { tick: number }) {
      renders += 1;
      return (
        <div data-tick={tick}>
          <DataGrid
            data={rows}
            columns={DEMO_COLUMNS}
            totalRows={20_000}
            pageIndex={0}
            pageSize={10}
            onPageChange={() => {}}
            onRowClick={onRowClick}
          />
        </div>
      );
    }
    const { rerender } = renderWithMantine(<Harness tick={0} />);
    await Promise.resolve();
    rerender(<Harness tick={1} />);
    await new Promise((r) => setTimeout(r, 20));
    expect(renders).toBeLessThan(10);

    expect(screen.queryByRole('alert')).toBeNull();
    expect(screen.queryByRole('button', { name: /Sort by/i })).toBeNull();
    await user.click(screen.getByText('Full Name'));
    const bodyText = screen.getByRole('region', { name: 'Data Grid' }).textContent ?? '';
    expect(bodyText.indexOf('Zed')).toBeLessThan(bodyText.indexOf('Amy'));
  });
});

describe('DataGrid fast-check pagination & sorted cap invariants', () => {
  it('satisfies fast-check pagination bounds and sorted OFFSET cap invariants', () => {
    const sampleRows: DemoRow[] = [{ id: 'p1', name: 'Row 1', score: 1.5 }];
    const activeSort: SortingState = [{ id: 'score', desc: false }];

    fc.assert(
      fc.property(
        fc.integer({ min: 0, max: 25_000 }),
        fc.constantFrom(10, 25, 50, 100),
        fc.integer({ min: -3, max: 300 }),
        fc.boolean(),
        fc.constantFrom(100, 1000, 10_000),
        (totalRows, pageSize, pageIndex, isSorted, maxOffsetCap) => {
          const { unmount } = renderWithMantine(
            <DataGrid
              data={totalRows > 0 ? sampleRows : []}
              columns={DEMO_COLUMNS}
              totalRows={totalRows}
              pageSize={pageSize}
              pageIndex={pageIndex}
              maxOffsetCap={maxOffsetCap}
              sorting={isSorted ? activeSort : []}
              onSortingChange={() => {}}
              onPageChange={() => {}}
            />,
          );
          try {
            const totalPages = Math.max(1, Math.ceil(totalRows / pageSize));
            const clampedPage = Math.min(Math.max(0, pageIndex), totalPages - 1);
            const offset = clampedPage * pageSize;
            const isCapped = isSorted && totalRows > maxOffsetCap;

            const hasBanner = Boolean(screen.queryByText(/Reached 10,000-row sorted inspection cap/i));
            expect(hasBanner).toBe(isCapped && offset + pageSize >= maxOffsetCap);

            if (totalPages > 1 && totalRows > 0) {
              expect(screen.getByText(`Page ${clampedPage + 1} of ${totalPages}`)).toBeInstanceOf(HTMLElement);
              const prevBtn = screen.getByRole('button', { name: 'Previous page' }) as HTMLButtonElement;
              const nextBtn = screen.getByRole('button', { name: 'Next page' }) as HTMLButtonElement;
              expect(prevBtn.disabled).toBe(clampedPage === 0);
              const expectedNextDisabled =
                clampedPage >= totalPages - 1 || (isCapped && (clampedPage + 1) * pageSize >= maxOffsetCap);
              expect(nextBtn.disabled).toBe(expectedNextDisabled);
            } else {
              expect(screen.queryByRole('button', { name: 'Next page' })).toBeNull();
            }
          } finally {
            unmount();
          }
        },
      ),
      { numRuns: 35 },
    );
  });
});
