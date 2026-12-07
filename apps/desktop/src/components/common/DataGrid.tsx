import React, { useRef, useState, useMemo } from 'react';
import { ActionIcon, Table } from '@mantine/core';
import {
  useReactTable,
  getCoreRowModel,
  getSortedRowModel,
  flexRender,
  type ColumnDef,
  type SortingState,
  type OnChangeFn,
  type Row
} from '@tanstack/react-table';
import { useVirtualizer } from '@tanstack/react-virtual';
import { AlertCircle, ChevronLeft, ChevronRight } from 'lucide-react';
import { handleGridCopy } from '@/lib/clipboard';

export interface DataGridProps<TData> {
  data?: TData[] | undefined; columns?: ColumnDef<TData>[] | undefined; totalRows?: number | undefined;
  pageIndex?: number | undefined; pageSize?: number | undefined; isLoading?: boolean | undefined;
  isError?: boolean | undefined; errorMessage?: string | undefined; emptyMessage?: string | undefined;
  onPageChange?: ((page: number) => void) | undefined; onRowClick?: ((row: TData) => void) | undefined;
  className?: string | undefined; maxOffsetCap?: number | undefined;
  sorting?: SortingState | undefined; onSortingChange?: OnChangeFn<SortingState> | undefined;
}

const SKELETONS = [0, 1, 2, 3, 4, 5];
const EMPTY_SORTING: SortingState = [];
const EMPTY_ARRAY: never[] = [];

export function DataGrid<TData extends Record<string, unknown>>(props: DataGridProps<TData>): React.JSX.Element {
  const {
    data = EMPTY_ARRAY,
    columns = EMPTY_ARRAY,
    totalRows = (data ?? EMPTY_ARRAY).length,
    pageIndex = 0,
    pageSize = 50,
    isLoading = false,
    isError = false,
    errorMessage,
    emptyMessage,
    onPageChange,
    onRowClick,
    className = '',
    maxOffsetCap = 10000,
    sorting: sortingProp,
    onSortingChange
  } = props;
  const containerRef = useRef<HTMLDivElement>(null);
  const [localPage, setLocalPage] = useState(0), [localSorting, setLocalSorting] = useState<SortingState>([]);
  const safeData = useMemo(
    () => (Array.isArray(data)
      ? data
      : []),
    [data]
  ),
    safeCols = useMemo(
      () => (Array.isArray(columns)
        ? columns
        : []),
      [columns]
    );
  const safePageSize = Math.max(1, pageSize || 50);
  const totalPages = Math.max(
    1,
    Math.ceil(totalRows / safePageSize)
  ),
    activePage = Math.min(
      Math.max(
        0,
        onPageChange !== undefined
          ? pageIndex
          : localPage
      ),
      totalPages - 1
    );
  const changePage = (p: number) => {
    const c = Math.min(
      Math.max(
        0,
        p
      ),
      totalPages - 1
    );
    if (containerRef.current)
      containerRef.current.scrollTop = 0;
    if (onPageChange === undefined)
      setLocalPage(c);
    onPageChange?.(c);
  };
  const handleSortingChange: OnChangeFn<SortingState> = (updater) => {
    (onSortingChange ??
      setLocalSorting)(updater);
    changePage(0);
  };
  const isServerPaged = (onPageChange !== undefined &&
    props.totalRows !== undefined &&
    props.totalRows > safeData.length) ||
    Boolean(onSortingChange);
  const canSortGrid = !isServerPaged || Boolean(onSortingChange);

  const activeSorting = sortingProp ?? (canSortGrid ? localSorting : EMPTY_SORTING);
  const isSorted = activeSorting.length > 0;
  const isCappedBySort = isSorted && totalRows > maxOffsetCap;

  const table = useReactTable({
    data: safeData,
    columns: safeCols,
    enableSorting: canSortGrid,
    manualSorting: Boolean(onSortingChange),
    manualPagination: true,
    autoResetPageIndex: false,
    state: { sorting: activeSorting },
    onSortingChange: handleSortingChange,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel()
  });
  const allRows = table.getRowModel().rows, offset = activePage * safePageSize;
  const rows = !isServerPaged && allRows.length > safePageSize ? allRows.slice(offset, offset + safePageSize) : allRows;
  const isVirt = rows.length > 100, colSpan = Math.max(safeCols.length, 1);
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => containerRef.current,
    estimateSize: () => 32,
    overscan: 10,
    enabled: isVirt
  });

  const renderRow = (row: Row<TData>) => (
    <Table.Tr
      key={row.id}
      role="row"
      tabIndex={onRowClick
        ? 0
        : undefined}
      onClick={onRowClick
        ? () => onRowClick(row.original)
        : undefined}
      onKeyDown={onRowClick
        ? (e) => {
          if (e.key === 'Enter' ||
            e.key === ' ') {
            e.preventDefault();
            onRowClick(row.original);
          }
        }
        : undefined}
      className={`h-8 hover:bg-muted ${onRowClick
        ? 'cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring'
        : ''}`}
    >
      {row.getVisibleCells().map((cell) => {
        const isNum = (cell.column.columnDef.meta as { isNumeric?: boolean } | undefined)?.isNumeric;
        let content: React.ReactNode = null;
        try { content = flexRender(cell.column.columnDef.cell, cell.getContext()); } catch { content = null; }
        return <Table.Td
          key={cell.id}
          className={`px-3 py-1 truncate max-w-xs ${isNum
            ? 'text-right tabular-nums'
            : ''}`}
        >
          {content}
        </Table.Td>;
      })}
    </Table.Tr>
  );

  return (
    <div className={`flex flex-col rounded-lg border border-border bg-card/95 text-foreground ${className}`}>
      {isCappedBySort && offset + safePageSize >= maxOffsetCap && (
        <div className="flex items-center space-x-2 px-3.5 py-2 bg-stale-tint border-b border-stale/30 text-stale text-xs">
          <AlertCircle className="w-3.5 h-3.5 shrink-0" />
          <span>Reached 10,000-row sorted inspection cap. Use filter expressions or export for full analysis.</span>
        </div>
      )}
      <div
        ref={containerRef}
        // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
        tabIndex={0}
        role="region"
        aria-label="Data Grid"
        onCopy={(e) => handleGridCopy(
          e,
          typeof window !== 'undefined'
            ? window.getSelection()?.toString()
            : undefined
        )}
        className="flex-1 max-h-[500px] overflow-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset"
      >
        <Table className="w-full text-left text-xs font-sans">
          <Table.Thead className="sticky top-0 z-10 bg-background/95 text-muted-foreground border-b border-border">
            {table.getHeaderGroups().map((hg) => (
              <Table.Tr key={hg.id} className="h-8">
                {hg.headers.map((h) => {
                  const isNum = (h.column.columnDef.meta as { isNumeric?: boolean } |
                    undefined)?.isNumeric,
                    canSort = h.column.getCanSort(),
                    dir = h.column.getIsSorted();
                  return (
                    <Table.Th
                      key={h.id}
                      scope="col"
                      aria-sort={dir === 'asc'
                        ? 'ascending'
                        : dir === 'desc'
                          ? 'descending'
                          : canSort
                            ? 'none'
                            : undefined}
                      tabIndex={canSort
                        ? 0
                        : undefined}
                      onClick={canSort
                        ? h.column.getToggleSortingHandler()
                        : undefined}
                      onKeyDown={canSort
                        ? (e) => {
                          if (e.key === 'Enter' ||
                            e.key === ' ') {
                            e.preventDefault();
                            h.column.toggleSorting(
                              undefined,
                              e.shiftKey
                            );
                          }
                        }
                        : undefined}
                      className={`px-3 py-1 font-medium select-none ${isNum
                        ? 'text-right'
                        : ''} ${canSort
                          ? 'cursor-pointer hover:text-foreground focus-visible:outline focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring'
                          : ''}`}
                    >
                      <div className={`inline-flex items-center space-x-1 ${isNum
                        ? 'justify-end w-full'
                        : ''}`}>
                        <span>
                          {h.isPlaceholder
                            ? null
                            : flexRender(
                              h.column.columnDef.header,
                              h.getContext()
                            )}
                        </span>
                        {dir &&
                          <span
                            aria-hidden="true"
                            className="text-primary text-[10px]"
                          >
                            {dir === 'asc'
                              ? '▲'
                              : '▼'}
                          </span>}
                      </div>
                    </Table.Th>
                  );
                })}
              </Table.Tr>
            ))}
          </Table.Thead>
          <Table.Tbody className="divide-y divide-border font-mono text-xs">
            {isLoading ? SKELETONS.map((i) => <Table.Tr
              key={i}
              className="h-8 animate-pulse bg-muted/40"
            >
              <Table.Td
                colSpan={colSpan}
                className="px-3 py-2"
              >
                <div className="h-3.5 bg-muted rounded-sm w-3/4" />
              </Table.Td>
            </Table.Tr>)
              : isError ? <Table.Tr>
                <Table.Td
                  colSpan={colSpan}
                  className="px-4 py-8 text-center text-destructive font-sans"
                >
                  <div className="flex items-center justify-center space-x-2">
                    <AlertCircle className="w-4 h-4 shrink-0" />
                    <span>
                      {errorMessage ??
                        'Failed to load records'}
                    </span>
                  </div>
                </Table.Td>
              </Table.Tr>
                : rows.length === 0 ? <Table.Tr>
                  <Table.Td
                    colSpan={colSpan}
                    className="px-4 py-8 text-center text-muted-foreground font-sans"
                  >
                    {emptyMessage ??
                      'No records to display'}
                  </Table.Td>
                </Table.Tr>
                  : isVirt ? (() => {
                    const items = virtualizer.getVirtualItems(), total = virtualizer.getTotalSize();
                    // ponytail: 50-row pre-measure cap (~1600px vs 500px max-h). ceiling: 1600px grid height. upgrade: derive cap from container height when taller grids are added.
                    if (items.length === 0) return rows.slice(0, Math.min(rows.length, 50)).map(renderRow);
                    const top = items[0]?.start ?? 0, bot = Math.max(0, total - (items[items.length - 1]?.end ?? 0));
                    return (<>{top > 0 &&
                      <tr
                        style={{ height: `${top}px` }}
                        aria-hidden="true"
                      >
                        <td colSpan={colSpan} />
                      </tr>}{items.map((v) => {
                        const r = rows[v.index];
                        return r
                          ? renderRow(r)
                          : null;
                      })}{bot > 0 &&
                        <tr
                          style={{ height: `${bot}px` }}
                          aria-hidden="true"
                        >
                          <td colSpan={colSpan} />
                        </tr>}</>);
                  })() : rows.map(renderRow)}
          </Table.Tbody>
        </Table>
      </div>
      {totalPages > 1 && totalRows > 0 && (
        <div className="flex items-center justify-between px-3.5 py-2 border-t border-border text-xs text-muted-foreground bg-muted/40">
          <div className="tabular-nums">
            {(rows.length === 0 ||
              isError) &&
              !isLoading
              ? `Showing 0 of ${totalRows.toLocaleString()} rows`
              : `Showing ${offset + 1}–${Math.min(
                offset + (rows.length ||
                  safePageSize),
                totalRows
              )} of ${totalRows.toLocaleString()} rows`}
          </div>
          <div className="flex items-center space-x-1.5">
            <ActionIcon
              variant="default"
              size="sm"
              aria-label="Previous page"
              onClick={() => changePage(activePage - 1)}
              disabled={activePage === 0 ||
                isLoading}
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </ActionIcon>
            <span className="px-2 tabular-nums">Page {activePage + 1} of {totalPages}</span>
            <ActionIcon
              variant="default"
              size="sm"
              aria-label="Next page"
              onClick={() => changePage(activePage + 1)}
              disabled={activePage >= totalPages - 1 ||
                isLoading ||
                (isCappedBySort &&
                  (activePage + 1) * safePageSize >= maxOffsetCap)}
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </ActionIcon>
          </div>
        </div>
      )}
    </div>
  );
}
