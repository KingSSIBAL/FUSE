import React, { useEffect, useMemo, useState } from 'react';
import type { ColumnDef, SortingState } from '@tanstack/react-table';
import { Button, Card, Group, SegmentedControl, Stack, Text, TextInput } from '@mantine/core';
import { useQuery } from '@tanstack/react-query';
import { BarChart3, ChevronDown, ChevronUp, Table2 } from 'lucide-react';
import { ApiError, unwrap } from '@/api/client';
import { getChartSpecApiV1ChartsKindGet, queryGridApiV1GridQueryPost } from '@/api/generated/endpoints';
import type { GridQueryRequest, TablePreviewResponse } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { VegaChart } from '@/charts/VegaChart';
import { hasVegaSpecData } from '@/charts/fuseVegaTheme';
import { DataGrid } from '@/components/common/DataGrid';
import { useEngine } from '@/context/EngineContext';
import { useUIStore } from '@/state/useUIStore';

function ChartBody({
  spec, isLoading, isError, error, height, title, emptyText,
}: {
  spec: Record<string, unknown> | null | undefined;
  isLoading: boolean;
  isError: boolean;
  error: unknown;
  height: number;
  title: string;
  emptyText: string;
}): React.JSX.Element {
  if (isLoading) return <Text size="xs" c="dimmed" ta="center" py="md">Loading chart...</Text>;
  if (isError) {
    const msg = error instanceof ApiError
      ? (error.problem?.detail ||
        error.message)
      : error instanceof Error
        ? error.message
        : 'Failed to load chart';
    return <Text size="xs" c="red" ta="center" py="md">{msg}</Text>;
  }
  if (spec && hasVegaSpecData(spec)) return <VegaChart spec={spec} height={height} title={title} />;
  return <Text size="xs" c="dimmed" ta="center" py="md">{emptyText}</Text>;
}

export function CompletenessChartCard({
  activeSource,
  availableSources
}: {
  activeSource: string;
  availableSources: string[]
}): React.JSX.Element {
  const { client } = useEngine();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const [open, setOpen] = useState(false);
  const [scope, setScope] = useState<'source' | 'all'>('source');
  const isMulti = availableSources.length > 1;
  const targetSource = isMulti && scope === 'all' ? '__all__' : activeSource;
  const { data, isLoading, isError, error } = useQuery({
    queryKey: [...queryKeys.charts.spec('completeness', { source_name: targetSource }), selectedProject],
    queryFn: async ({ signal }) => unwrap(await getChartSpecApiV1ChartsKindGet(
      'completeness',
      { source_name: targetSource },
      {
        client: client ??
          undefined,
        signal
      }
    )),
    enabled: Boolean(client) && open && Boolean(activeSource),
    retry: false,
  });

  return (
    <Card withBorder padding="sm" radius="md">
      <Stack gap="xs">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <BarChart3 className="w-4 h-4 text-primary" aria-hidden="true" />
            <Text size="xs" fw={600}>Column completeness chart</Text>
          </Group>
          <Group gap="xs">
            {open && isMulti && (
              <SegmentedControl
                size="xs"
                aria-label="Completeness chart scope"
                value={scope}
                onChange={(v) => setScope(v === 'all' ? 'all' : 'source')}
                data={[{ value: 'source', label: activeSource }, { value: 'all', label: 'All Sources' }]}
              />
            )}
            <Button
              size="compact-xs"
              variant="subtle"
              rightSection={open
                ? <ChevronUp className="w-3.5 h-3.5" />
                : <ChevronDown className="w-3.5 h-3.5" />}
              onClick={() => setOpen((v) => !v)}
            >
              {open ? 'Hide Completeness Chart' : 'Show Completeness Chart'}
            </Button>
          </Group>
        </Group>
        {open &&
          <ChartBody
            spec={data?.spec}
            isLoading={isLoading}
            isError={isError}
            error={error}
            height={220}
            title="Splink 5 column completeness chart"
            emptyText="No completeness chart data available."
          />}
      </Stack>
    </Card>
  );
}

export function LazyColumnProfileChart({
  sourceName,
  columnName
}: {
  sourceName: string;
  columnName: string
}): React.JSX.Element {
  const { client } = useEngine();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const [draftExpr, setDraftExpr] = useState(columnName);
  const [appliedExpr, setAppliedExpr] = useState(columnName);
  useEffect(() => { setDraftExpr(columnName); setAppliedExpr(columnName); }, [columnName]);
  const { data, isLoading, isError, error } = useQuery({
    queryKey: [
      ...queryKeys.charts.spec(
        'profile_column',
        {
          source_name: sourceName,
          column: appliedExpr
        }
      ),
      selectedProject
    ],
    queryFn: async ({ signal }) => unwrap(await getChartSpecApiV1ChartsKindGet(
      'profile_column',
      {
        source_name: sourceName,
        column: appliedExpr
      },
      {
        client: client ??
          undefined,
        signal
      }
    )),
    enabled: Boolean(client) && Boolean(sourceName) && Boolean(appliedExpr),
    retry: false,
  });

  return (
    <Stack gap="xs" pt="xs">
      <form onSubmit={(e) => { e.preventDefault(); const next = draftExpr.trim(); if (next) setAppliedExpr(next); }}>
        <Group gap="xs" align="center">
          <TextInput
            size="xs"
            value={draftExpr}
            onChange={(e) => setDraftExpr(e.currentTarget.value)}
            placeholder={columnName}
            aria-label={`Profile expression for ${columnName}`}
            className="flex-1 max-w-sm font-mono"
          />
          <Button type="submit" size="xs" variant="light" disabled={!draftExpr.trim()}>Apply</Button>
        </Group>
      </form>
      <ChartBody
        spec={data?.spec}
        isLoading={isLoading}
        isError={isError}
        error={error}
        height={240}
        title={`Splink 5 profile chart for ${appliedExpr}`}
        emptyText={`No profile chart data available for "${appliedExpr}".`}
      />
    </Stack>
  );
}

export interface SampleRecordsCardProps {
  activeSource: string;
  projectMatched: boolean;
  displayedColumns: string[];
  sampleRecords?: Array<Record<string, unknown>> | undefined;
  samplePageIndex: number;
  onPageChange: (page: number) => void;
  doneAt: number;
}

const EMPTY_SAMPLE_ROWS: Array<Record<string, unknown>> = [];

export function SampleRecordsCard({
  activeSource,
  projectMatched,
  displayedColumns,
  sampleRecords = EMPTY_SAMPLE_ROWS,
  samplePageIndex,
  onPageChange,
  doneAt,
}: SampleRecordsCardProps): React.JSX.Element {
  const { client } = useEngine();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const [showSample, setShowSample] = useState(true);
  const [sortState, setSortState] = useState<{
    src: string;
    sorting: SortingState
  }>({
    src: activeSource,
    sorting: []
  });
  const sorting = sortState.src === activeSource ? sortState.sorting : [];
  const activeSort = sorting[0];

  const { data: gridData, isError } = useQuery<TablePreviewResponse>({
    queryKey: [
      ...queryKeys.tables.all,
      'grid-sample',
      selectedProject,
      activeSource,
      samplePageIndex,
      activeSort?.id ??
      null,
      activeSort?.desc ??
      false,
      doneAt
    ],
    enabled: Boolean(client && activeSource && showSample && projectMatched),
    retry: false,
    placeholderData: (prev, prevQuery) =>
      prevQuery?.queryKey[2] === selectedProject && prevQuery?.queryKey[3] === activeSource ? prev : undefined,
    queryFn: ({ signal }) => {
      if (!client || !activeSource) return Promise.reject(new Error('No source selected'));
      const body: GridQueryRequest = {
        table_name: `src_${activeSource}`,
        offset: samplePageIndex * 10,
        limit: 10,
        ...(activeSort ? { sort_col: activeSort.id, sort_dir: activeSort.desc ? 'desc' : 'asc' } : {}),
      };
      return queryGridApiV1GridQueryPost(body, { client, signal }).then(unwrap);
    },
  });

  const fallbackRows = useMemo(() => (projectMatched ? sampleRecords : []), [projectMatched, sampleRecords]);
  const useServerGrid = Boolean(projectMatched && !isError && gridData && Array.isArray(gridData.rows));
  const activeRows = useMemo(
    () => (useServerGrid
      ? (gridData?.rows ??
        [])
      : fallbackRows),
    [
      useServerGrid,
      gridData,
      fallbackRows
    ]
  );
  const totalRows = useServerGrid
    ? (typeof gridData?.total_rows === 'number'
      ? gridData.total_rows
      : activeRows.length)
    : fallbackRows.length;

  const sampleColumns = useMemo<Array<ColumnDef<Record<string, unknown>>>>(() => {
    const colNames = useServerGrid && gridData?.columns?.length
      ? gridData.columns
      : activeRows[0]
        ? Object.keys(activeRows[0])
        : displayedColumns.length > 0
          ? displayedColumns
          : ['value'];
    return colNames.map((k) => ({
      accessorKey: k,
      header: () => <span className="font-mono">{k}</span>,
      cell: (info) => {
        const v = info.getValue();
        return v === null ||
          v === undefined
          ? <span className="text-muted-foreground italic">null</span>
          : typeof v === 'string' ||
            typeof v === 'number' ||
            typeof v === 'boolean' ||
            typeof v === 'bigint'
            ? String(v)
            : JSON.stringify(v);
      },
    }));
  }, [useServerGrid, gridData, activeRows, displayedColumns]);

  return (
    <Card withBorder padding="sm" radius="md">
      <Group justify="space-between" mb={showSample ? 'sm' : 0}>
        <Group gap="xs">
          <Table2
            className="w-4 h-4 text-primary"
            aria-hidden="true"
          />
          <Text
            size="xs"
            fw={600}
          >Sample Records Preview {activeSource
            ? `(${activeSource})`
            : ''}</Text>
        </Group>
        <Button
          size="compact-xs"
          variant="subtle"
          className="focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
          rightSection={showSample
            ? <ChevronUp className="w-3.5 h-3.5" />
            : <ChevronDown className="w-3.5 h-3.5" />}
          onClick={() => setShowSample((v) => !v)}
        >
          {showSample
            ? 'Hide Sample'
            : 'Show Sample'}
        </Button>
      </Group>
      {showSample && (
        <DataGrid
          className="[&_[tabindex='0']:focus-visible]:outline [&_[tabindex='0']:focus-visible]:outline-2 [&_[tabindex='0']:focus-visible]:-outline-offset-2 [&_[tabindex='0']:focus-visible]:outline-primary [&_[tabindex='0']:focus-visible]:ring-2 [&_[tabindex='0']:focus-visible]:ring-primary"
          data={activeRows}
          totalRows={totalRows}
          columns={sampleColumns}
          pageSize={10}
          pageIndex={projectMatched ? samplePageIndex : 0}
          onPageChange={onPageChange}
          sorting={useServerGrid ? sorting : undefined}
          onSortingChange={
            useServerGrid
              ? (updater) => {
                const next = typeof updater === 'function' ? updater(sorting) : updater;
                setSortState({ src: activeSource, sorting: next });
              }
              : undefined
          }
        />
      )}
    </Card>
  );
}
