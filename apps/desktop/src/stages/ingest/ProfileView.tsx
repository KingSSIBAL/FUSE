import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ActionIcon,
  Badge,
  Button,
  Card,
  Group,
  NativeSelect,
  Progress,
  Stack,
  Table,
  Text,
  TextInput,
  Title
} from '@mantine/core';
import {
  Activity,
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  ChevronDown,
  ChevronRight,
  Search
} from 'lucide-react';
import { useEngine } from '@/context/EngineContext';
import { ApiError, unwrap } from '@/api/client';
import {
  getProfileApiV1ProfileGet,
  getProjectConfigApiV1ProjectsConfigGet,
  triggerProfileApiV1ProfilePost,
  updateSemanticTypesApiV1ProfileSemanticTypesPut,
} from '@/api/generated/endpoints';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { CompletenessChartCard, LazyColumnProfileChart, SampleRecordsCard } from '@/features/ingest/ExploratoryCharts';
import { markDownstreamStale } from '@/lib/columnUtils';
import { asStr } from '@/lib/format';
import { showToast } from '@/lib/toast';

interface ColumnProfileData {
  columnName: string; sourceDataset: string; semanticType?: string | undefined;
  totalCount: number; nullCount: number; nullPercentage: number; inferredType: string;
  avgLength?: number | undefined; minValue?: string | undefined; maxValue?: string | undefined;
  formatMaskPattern?: string | undefined; patterns?: string[] | undefined;
  distinctCount: number; distinctRatio: number; placeholderCount?: number | undefined;
  mixedScriptCount?: number | undefined; topValues: Array<{ value: string; count: number; percentage: number }>;
}

const SEMANTIC_TYPES = [
  'person_name', 'email', 'phone', 'date', 'datetime', 'postal_code', 'address',
  'company_name', 'numeric_id', 'uuid', 'id', 'numeric', 'categorical', 'boolean',
  'url', 'ip_address', 'free_text', 'unknown',
] as const;

type SortField = 'columnName' | 'inferredType' | 'semanticType' | 'completeness' | 'distinctRatio';
const PROFILE_HEADERS: ReadonlyArray<{ field: SortField; label: string; right?: boolean }> = [
  { field: 'columnName', label: 'Column' }, { field: 'inferredType', label: 'DuckDB Type' },
  { field: 'semanticType', label: 'Semantic Type' }, { field: 'completeness', label: 'Completeness' },
  { field: 'distinctRatio', label: 'Distinct', right: true },
];

function mapRawColumn(c: Record<string, unknown>, idx: number, src: string): ColumnProfileData {
  const totalCount = typeof c.total_count === 'number' ? c.total_count : 0;
  const nullCount = typeof c.null_count === 'number' ? c.null_count : 0;
  const distinctCount = typeof c.distinct_count === 'number' ? c.distinct_count : 0;
  const junk = c.junk_stats as {
    placeholder_count?: number;
    mixed_script_count?: number;
    detected_patterns?: unknown
  } |
    undefined;
  const sem = typeof c.suggested_semantic_type === 'string'
    ? c.suggested_semantic_type
    : typeof c.semantic_type === 'string'
      ? c.semantic_type
      : undefined;
  const topRaw = (c.top_frequencies as ColumnProfileData['topValues'] | undefined) ?? c.top_values;
  const phRaw = junk?.placeholder_count ??
    c.placeholder_count,
    mixedRaw = junk?.mixed_script_count ??
      c.mixed_script_count;
  const avgLen = typeof c.avg_string_length === 'number'
    ? c.avg_string_length
    : typeof c.avg_length === 'number'
      ? c.avg_length
      : undefined;
  const minVal = typeof c.min_value === 'string' &&
    c.min_value
    ? c.min_value
    : typeof c.min_value === 'number'
      ? String(c.min_value)
      : undefined;
  const maxVal = typeof c.max_value === 'string' &&
    c.max_value
    ? c.max_value
    : typeof c.max_value === 'number'
      ? String(c.max_value)
      : undefined;
  const rawPats: unknown[] = [
    ...(Array.isArray(c.patterns)
      ? (c.patterns as unknown[])
      : []),
    ...(Array.isArray(junk?.detected_patterns)
      ? (junk.detected_patterns as unknown[])
      : [])
  ];
  const pats = Array.from(new Set(rawPats.filter((x): x is string => typeof x === 'string' && Boolean(x))));
  const mask = typeof c.format_mask_pattern === 'string' && c.format_mask_pattern ? c.format_mask_pattern : pats[0];
  return {
    columnName: asStr(c.column) || asStr(c.column_name) || asStr(c.columnName) || `col_${String(idx)}`,
    sourceDataset: typeof c.source_dataset === 'string' ? c.source_dataset : src,
    ...(sem ? { semanticType: sem } : {}),
    totalCount, nullCount,
    nullPercentage: typeof c.null_percentage === 'number'
      ? c.null_percentage
      : totalCount > 0
        ? (nullCount / totalCount) * 100
        : 0,
    inferredType: asStr(c.dtype) || asStr(c.inferred_type) || 'VARCHAR',
    ...(avgLen !== undefined ? { avgLength: avgLen } : {}),
    ...(minVal !== undefined ? { minValue: minVal } : {}),
    ...(maxVal !== undefined ? { maxValue: maxVal } : {}),
    ...(mask ? { formatMaskPattern: mask } : {}),
    ...(pats.length > 0 ? { patterns: pats } : {}),
    distinctCount,
    distinctRatio: typeof c.distinct_ratio === 'number'
      ? c.distinct_ratio
      : totalCount > 0
        ? distinctCount / totalCount
        : 0,
    placeholderCount: typeof phRaw === 'number' ? phRaw : 0,
    ...(typeof mixedRaw === 'number' ? { mixedScriptCount: mixedRaw } : {}),
    topValues: Array.isArray(topRaw) ? (topRaw as ColumnProfileData['topValues']) : [],
  };
}

export function ProfileView(): React.JSX.Element {
  const { client } = useEngine();
  const doneAt = useJobProgressStore((s) => (s.status === 'done' ? s.lastUpdated : 0));
  const [liveProfiles, setLiveProfiles] = useState<ColumnProfileData[]>([]);
  const [profileInProgressMsg, setProfileInProgressMsg] = useState<string | null>(null);
  const [isProfiling, setIsProfiling] = useState(false);
  const [search, setSearch] = useState('');
  const [samplePageIndex, setSamplePageIndex] = useState(0);
  const [sortField, setSortField] = useState<SortField>('columnName');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc');
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const [sourcesState, setSourcesState] = useState<{
    project: string |
    null;
    names: string[];
    loaded: boolean
  }>(() => ({
    project: useUIStore.getState().selectedProject,
    names: [],
    loaded: false
  }));
  const [selectedSource, setSelectedSource] = useState('');
  const semanticSeqByColRef = useRef(new Map<string, number>());
  const profilingRef = useRef(false);

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    semanticSeqByColRef.current.clear();
    profilingRef.current = false;
    setIsProfiling(false);
    setSourcesState({ project: useUIStore.getState().selectedProject, names: [], loaded: false });
    setSelectedSource('');
    setLiveProfiles([]);
    setProfileInProgressMsg(null);
    setSamplePageIndex(0);
  });

  const projectMatched = sourcesState.project === selectedProject;
  const availableSources = projectMatched ? sourcesState.names : [];
  const sourcesLoaded = projectMatched && sourcesState.loaded;
  const activeSource = selectedSource &&
    availableSources.includes(selectedSource)
    ? selectedSource
    : (availableSources[0] ??
      '');
  const activeSourceRef = useRef(activeSource);
  activeSourceRef.current = activeSource;

  useEffect(() => {
    if (!client) return;
    let a = true;
    void getProjectConfigApiV1ProjectsConfigGet({ client }).then((resp) => {
      const cfg = unwrap(resp);
      const names = (cfg?.sources ??
        []).map((s) => s.name).filter((n): n is string => typeof n === 'string' &&
          n.length > 0);
      if (a) setSourcesState({ project: selectedProject, names, loaded: true });
    }).catch(() => {
      if (a)
        setSourcesState((p) => ({
          project: selectedProject,
          names: p.project === selectedProject
            ? p.names
            : [],
          loaded: true
        }));
    });
    return () => { a = false; };
  }, [client, doneAt, selectedProject]);

  useEffect(() => {
    if (!client || !activeSource) return;
    let a = true;
    void (async () => {
      try {
        const res = unwrap(await getProfileApiV1ProfileGet({ source_name: activeSource }, { client }));
        if (!a || !res) return;
        const resolved = asStr(res.source, activeSource);
        const mapped = Array.isArray(res.columns)
          ? res.columns.map((
            c,
            i
          ) => mapRawColumn(
            c as unknown as Record<string, unknown>,
            i,
            resolved
          ))
          : [];
        setProfileInProgressMsg(null);
        setLiveProfiles(mapped);
        if (mapped.length > 0) useUIStore.getState().updateProjectMetadata({ isProfiled: true });
      } catch (err: unknown) {
        if (!a) return;
        if (err instanceof ApiError && err.status === 404 && err.problem?.code === 'PROFILE_IN_PROGRESS') {
          setLiveProfiles([]);
          setProfileInProgressMsg(err.problem.detail || `Profiling for '${activeSource}' is currently in progress.`);
        } else if ((err instanceof ApiError &&
          err.status === 404) ||
          (err instanceof Error &&
            /404|not found|not profiled/i.test(err.message))) {
          setProfileInProgressMsg(null);
          setLiveProfiles([]);
        } else {
          setProfileInProgressMsg(null);
          showToast.problem('Failed to load profile summary', err);
        }
      }
    })();
    return () => { a = false; };
  }, [client, activeSource, doneAt, selectedProject]);

  const handleSemanticChange = async (col: string, next: string) => {
    if (!activeSource) return;
    const reqSource = activeSource;
    const isProjStale = captureGuard();
    const colKey = `${reqSource}::${col}`;
    const colSeq = (semanticSeqByColRef.current.get(colKey) ?? 0) + 1;
    semanticSeqByColRef.current.set(colKey, colSeq);
    const isLatestForCol = () => !isProjStale() && semanticSeqByColRef.current.get(colKey) === colSeq;
    const sameSourceLatest = () => isLatestForCol() && activeSourceRef.current === reqSource;
    const prevType = liveProfiles.find((p) => p.columnName === col)?.semanticType;
    setLiveProfiles((prev) => prev.map((p) => (p.columnName === col ? { ...p, semanticType: next } : p)));
    if (!client) return;
    try {
      await updateSemanticTypesApiV1ProfileSemanticTypesPut(
        {
          source_name: reqSource,
          semantic_types: { [col]: next }
        },
        { client }
      );
      if (!isLatestForCol()) return;
      markDownstreamStale('ingest', `Semantic type updated for ${col}`);
      showToast.success(`Updated semantic type for "${col}" to ${next}.`);
    } catch (err: unknown) {
      if (sameSourceLatest())
        setLiveProfiles((prev) => prev.map((p) => (p.columnName === col
          ? {
            ...p,
            semanticType: prevType
          }
          : p)));
      if (isLatestForCol()) showToast.problem('Failed to update semantic type', err);
    }
  };

  const handleRunProfile = () => {
    if (!client || !activeSource || profilingRef.current) return;
    const isStale = captureGuard();
    profilingRef.current = true;
    setIsProfiling(true);
    void triggerProfileApiV1ProfilePost({ source_name: activeSource }, undefined, { client })
      .then((resp) => {
        const res = unwrap(resp);
        if (isStale()) return;
        showToast.info('Column profiling started.');
        if (res?.job_id) {
          useJobProgressStore.getState().updateProgress({ jobId: res.job_id, progress: 0, status: 'queued' });
        }
      })
      .catch((err: unknown) => {
        if (!isStale()) showToast.problem('', err);
      })
      .finally(() => {
        if (!isStale()) {
          profilingRef.current = false;
          setIsProfiling(false);
        }
      });
  };

  const displayed = useMemo(() => (projectMatched ? liveProfiles : []), [projectMatched, liveProfiles]);
  const sorted = useMemo(() => {
    const q = search.toLowerCase(), dir = sortDir === 'asc' ? 1 : -1;
    return displayed.filter((p) => p.columnName.toLowerCase().includes(q) ||
      Boolean(p.semanticType?.toLowerCase().includes(q))).sort((
        a,
        b
      ) => {
        if (sortField === 'columnName') return a.columnName.localeCompare(b.columnName) * dir;
        if (sortField === 'inferredType') return a.inferredType.localeCompare(b.inferredType) * dir;
        if (sortField === 'semanticType')
          return (a.semanticType ??
            'unknown').localeCompare(b.semanticType ??
              'unknown') * dir;
        return (sortField === 'completeness'
          ? (100 - a.nullPercentage) - (100 - b.nullPercentage)
          : a.distinctRatio - b.distinctRatio) * dir;
      });
  }, [displayed, search, sortField, sortDir]);

  const displayedColumns = useMemo(() => displayed.map((p) => p.columnName), [displayed]);
  const avgComp = displayed.reduce(
    (
      acc,
      p
    ) => acc + (100 - (Number.isFinite(p.nullPercentage)
      ? p.nullPercentage
      : 0)),
    0
  ) / (displayed.length ||
    1);
  const sourceTabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const handleSourceTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    const len = availableSources.length;
    if (len === 0) return;
    const nextIdx = e.key === 'ArrowRight'
      ? (idx + 1) % len
      : e.key === 'ArrowLeft'
        ? (idx - 1 + len) % len
        : e.key === 'Home'
          ? 0
          : e.key === 'End'
            ? len - 1
            : -1;
    const nextSrc = nextIdx >= 0 ? availableSources[nextIdx] : undefined;
    if (!nextSrc) return;
    e.preventDefault();
    setSelectedSource(nextSrc);
    setSamplePageIndex(0);
    sourceTabRefs.current[nextIdx]?.focus();
  };

  return (
    <Stack gap="sm">
      <Card withBorder padding="sm" radius="md">
        <Group justify="space-between">
          <Group gap="sm">
            <Activity
              className="w-5 h-5 text-primary"
              aria-hidden="true"
            />
            <div>
              <Title
                order={2}
                fz={18}
                lh="28px"
                fw={600}
              >Column Quality Profile</Title>
              <Text
                size="xs"
                c="dimmed"
              >Completeness, format patterns, and value distributions across source columns</Text>
            </div>
          </Group>
          <Group
            gap="md"
            className="text-right"
          >
            <div>
              <Text
                size="xs"
                c="dimmed"
                fw={600}
              >Columns profiled</Text>
              <Text
                size="sm"
                fw={700}
                className="font-mono tabular-nums"
              >
                {displayed.length}
              </Text>
            </div>
            <div>
              <Text
                size="xs"
                c="dimmed"
                fw={600}
              >Avg completeness</Text>
              <Text
                size="sm"
                fw={700}
                c="teal"
                className="font-mono tabular-nums"
              >{avgComp.toFixed(1)}%</Text>
            </div>
          </Group>
        </Group>
      </Card>
      {availableSources.length > 1 &&
        <div className="flex flex-wrap items-center gap-2 p-2 rounded-lg bg-card border border-border">
          <span className="text-xs font-semibold text-muted-foreground px-1">Source:</span>
          <div
            role="tablist"
            aria-label="Source dataset selector"
            className="flex flex-wrap items-center gap-1.5"
          >
            {availableSources.map((
              src,
              idx
            ) => <button
              key={src}
              ref={(el) => {
                sourceTabRefs.current[idx] = el;
              }}
              type="button"
              role="tab"
              aria-selected={activeSource === src}
              aria-controls="source-profile-tabpanel"
              id={`source-tab-${src}`}
              tabIndex={activeSource === src
                ? 0
                : -1}
              onClick={() => {
                setSelectedSource(src);
                setSamplePageIndex(0);
              }}
              onKeyDown={(e) => handleSourceTabKeyDown(
                e,
                idx
              )}
              className={`px-3 py-1 min-h-[28px] min-w-[28px] rounded text-xs font-mono focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${activeSource === src
                ? 'bg-primary-tint border border-primary text-primary font-semibold'
                : 'bg-card border border-border text-muted-foreground'}`}
            >
                {src}
              </button>)}
          </div>
        </div>}
      <div
        id={availableSources.length > 1
          ? 'source-profile-tabpanel'
          : undefined}
        role={availableSources.length > 1
          ? 'tabpanel'
          : undefined}
        aria-labelledby={availableSources.length > 1
          ? `source-tab-${activeSource}`
          : undefined}
        className="space-y-3"
      >
        <TextInput
          value={search}
          onChange={(e) => setSearch(e.currentTarget.value)}
          placeholder="Search column names or types..."
          aria-label="Search columns"
          leftSection={<Search className="w-4 h-4" />}
          size="xs"
          className="max-w-sm"
        />
        {displayed.length > 0 &&
          <CompletenessChartCard
            activeSource={activeSource}
            availableSources={availableSources}
          />}
        {displayed.length > 0 ? (
          <Card
            withBorder
            padding={0}
            radius="md"
            className="overflow-x-auto"
          ><Table
            highlightOnHover
            verticalSpacing="xs"
          >
              <Table.Thead><Table.Tr><Table.Th className="w-8">
                <span className="sr-only">Expand row</span>
              </Table.Th>{PROFILE_HEADERS.map((h) => (
                <Table.Th
                  key={h.field}
                  aria-sort={sortField !== h.field
                    ? 'none'
                    : sortDir === 'asc'
                      ? 'ascending'
                      : 'descending'}
                  className={h.right
                    ? 'text-right'
                    : ''}
                >
                  <button
                    type="button"
                    onClick={() => {
                      if (sortField === h.field)
                        setSortDir((d) => (d === 'asc'
                          ? 'desc'
                          : 'asc')); else {
                        setSortField(h.field);
                        setSortDir(h.field === 'completeness' ||
                          h.field === 'distinctRatio'
                          ? 'desc'
                          : 'asc');
                      }
                    }}
                    className="inline-flex items-center gap-1 min-h-[28px] min-w-[28px] px-1 rounded text-xs font-semibold focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
                  >
                    <span>
                      {h.label}
                    </span>
                    {sortField !== h.field
                      ? <ArrowUpDown className="w-3 h-3" />
                      : sortDir === 'asc'
                        ? <ArrowUp className="w-3 h-3 text-primary" />
                        : <ArrowDown className="w-3 h-3 text-primary" />}
                  </button>
                </Table.Th>
              ))}<Table.Th className="text-xs font-semibold">Top Value</Table.Th></Table.Tr></Table.Thead>
              <Table.Tbody>{sorted.length > 0 ? sorted.map((p) => {
                const key = `${p.sourceDataset}_${p.columnName}`,
                  isExp = expanded.has(key),
                  comp = Math.max(
                    0,
                    100 - p.nullPercentage
                  ),
                  top = p.topValues[0],
                  sem = p.semanticType ||
                    'unknown';
                const opts = SEMANTIC_TYPES.includes(sem as (typeof SEMANTIC_TYPES)[number])
                  ? [...SEMANTIC_TYPES]
                  : [
                    sem,
                    ...SEMANTIC_TYPES
                  ];
                return (
                  <React.Fragment key={key}>
                    <Table.Tr>
                      <Table.Td>
                        <ActionIcon
                          variant="subtle"
                          size="sm"
                          aria-expanded={isExp}
                          aria-label={`Toggle details for ${p.columnName}`}
                          onClick={() => setExpanded((prev) => {
                            const n = new Set(prev);
                            if (n.has(key))
                              n.delete(key); else
                              n.add(key);
                            return n;
                          })}
                        >
                          {isExp
                            ? <ChevronDown className="w-3.5 h-3.5" />
                            : <ChevronRight className="w-3.5 h-3.5" />}
                        </ActionIcon>
                      </Table.Td>
                      <Table.Td className="font-mono text-xs font-semibold">
                        {p.columnName}
                      </Table.Td><Table.Td>
                        <Badge
                          variant="outline"
                          size="xs"
                        >
                          {p.inferredType}
                        </Badge>
                      </Table.Td>
                      <Table.Td>
                        <NativeSelect
                          size="xs"
                          aria-label={`Semantic type for ${p.columnName}`}
                          value={sem}
                          data={opts}
                          onChange={(e) => void handleSemanticChange(
                            p.columnName,
                            e.currentTarget.value
                          )}
                        />
                      </Table.Td>
                      <Table.Td>
                        <Group
                          gap="xs"
                          wrap="nowrap"
                        >
                          <Progress
                            aria-label={`Completeness for ${p.columnName}: ${comp.toFixed(1)}%`}
                            value={comp}
                            size="sm"
                            color={comp > 90
                              ? 'teal'
                              : comp > 70
                                ? 'orange'
                                : 'red'}
                            className="flex-1 min-w-[70px]"
                          />
                          <span className="font-mono text-xs tabular-nums">{comp.toFixed(1)}%</span>
                        </Group>
                      </Table.Td>
                      <Table.Td className="text-right font-mono text-xs tabular-nums">{p.distinctCount.toLocaleString()} ({(p.distinctRatio * 100).toFixed(1)}%)</Table.Td>
                      <Table.Td className="font-mono text-xs truncate max-w-[180px]">
                        {top
                          ? `${top.value ||
                          '<empty>'} (${(p.totalCount > 0
                            ? (top.count / p.totalCount) * 100
                            : 0).toFixed(1)}%)`
                          : '—'}
                      </Table.Td>
                    </Table.Tr>
                    {isExp &&
                      <Table.Tr>
                        <Table.Td
                          colSpan={7}
                          className="bg-muted/30 text-xs font-mono"
                        >
                          <Stack gap="xs">
                            <Group
                              gap="md"
                              wrap="wrap"
                            >
                              <span>Total: <strong>
                                {p.totalCount.toLocaleString()}
                              </strong></span>
                              <span>Nulls: <strong>
                                {p.nullCount.toLocaleString()}
                              </strong></span>
                              {p.avgLength !== undefined &&
                                <span>Avg Len: <strong>
                                  {p.avgLength.toFixed(1)}
                                </strong></span>}
                              {(p.minValue !== undefined ||
                                p.maxValue !== undefined) &&
                                <span>Bounds: <strong>[{p.minValue ??
                                  '—'}..{p.maxValue ??
                                    '—'}]</strong></span>}
                              {((p.patterns?.length ??
                                0) > 0 ||
                                p.formatMaskPattern) &&
                                <span>Patterns: <strong>
                                  {p.patterns?.length
                                    ? p.patterns.join(', ')
                                    : p.formatMaskPattern}
                                </strong></span>}
                              {(p.placeholderCount ??
                                0) > 0 &&
                                <span className="inline-flex items-center gap-1 text-stale"><AlertTriangle className="w-3.5 h-3.5" />Junk: {p.placeholderCount}</span>}
                              {(p.mixedScriptCount ??
                                0) > 0 &&
                                <span className="inline-flex items-center gap-1 text-stale"><AlertTriangle className="w-3.5 h-3.5" />Confusables: {p.mixedScriptCount}</span>}
                            </Group>
                            <LazyColumnProfileChart
                              sourceName={activeSource}
                              columnName={p.columnName}
                            />
                          </Stack>
                        </Table.Td>
                      </Table.Tr>}
                  </React.Fragment>
                );
              }) : <Table.Tr>
                <Table.Td
                  colSpan={7}
                  className="text-center text-xs text-muted-foreground py-6"
                >No columns match filter</Table.Td>
              </Table.Tr>}</Table.Tbody>
            </Table></Card>
        ) : sourcesLoaded && profileInProgressMsg ? (
          <Card
            withBorder
            padding="xl"
            role="status"
            data-testid="profile-in-progress-state"
            className="text-center"
          >
            <Activity className="w-5 h-5 mx-auto text-primary mb-2" />
            <Text
              size="sm"
              fw={600}
              mb={4}
            >Profiling in Progress</Text>
            <Text
              size="xs"
              c="dimmed"
            >
              {profileInProgressMsg}
            </Text>
          </Card>
        ) : sourcesLoaded ? (
          <Card
            withBorder
            padding="xl"
            className="text-center"
          >
            <Text
              size="xs"
              c="dimmed"
              mb="sm"
            >No column profiles available. Ingest source tables to view column quality metrics.</Text>
            <Button
              size="xs"
              data-testid="run-profile-btn"
              loading={isProfiling}
              disabled={!client ||
                !activeSource ||
                availableSources.length === 0}
              onClick={handleRunProfile}
            >Run Profile</Button>
          </Card>
        ) : null}
        <SampleRecordsCard
          activeSource={activeSource}
          projectMatched={projectMatched}
          displayedColumns={displayedColumns}
          samplePageIndex={samplePageIndex}
          onPageChange={setSamplePageIndex}
          doneAt={doneAt}
        />
      </div>
    </Stack>
  );
}
