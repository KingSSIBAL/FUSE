import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Button, Card, Group, Stack, Text, TextInput, Title } from '@mantine/core';
import { Activity, Search } from 'lucide-react';
import { ApiError, unwrap } from '@/api/client';
import {
  getProfileApiV1ProfileGet,
  getProjectConfigApiV1ProjectsConfigGet,
  triggerProfileApiV1ProfilePost,
  updateSemanticTypesApiV1ProfileSemanticTypesPut,
} from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { CompletenessChartCard, SampleRecordsCard } from '@/features/ingest/ExploratoryCharts';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { markDownstreamStale } from '@/lib/columnUtils';
import { asStr } from '@/lib/format';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useUIStore } from '@/state/useUIStore';
import { mapProfileColumn, type ColumnProfileData, type SortField } from './profileMappers';
import { ProfileTable } from './ProfileTable';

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
    project: string | null;
    names: string[];
    loaded: boolean;
  }>(() => ({
    project: useUIStore.getState().selectedProject,
    names: [],
    loaded: false,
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
  const activeSource = selectedSource && availableSources.includes(selectedSource)
    ? selectedSource
    : (availableSources[0] ?? '');
  const activeSourceRef = useRef(activeSource);
  activeSourceRef.current = activeSource;

  useEffect(() => {
    if (!client) return;
    let active = true;
    void getProjectConfigApiV1ProjectsConfigGet({ client })
      .then((resp) => {
        const cfg = unwrap(resp);
        const names = (cfg?.sources ?? [])
          .map((s) => s.name)
          .filter((n): n is string => typeof n === 'string' && n.length > 0);
        if (active) setSourcesState({ project: selectedProject, names, loaded: true });
      })
      .catch(() => {
        if (active) {
          setSourcesState((p) => ({
            project: selectedProject,
            names: p.project === selectedProject ? p.names : [],
            loaded: true,
          }));
        }
      });
    return () => {
      active = false;
    };
  }, [client, doneAt, selectedProject]);

  useEffect(() => {
    if (!client || !activeSource) return;
    let active = true;
    void (async () => {
      try {
        const res = unwrap(await getProfileApiV1ProfileGet({ source_name: activeSource }, { client }));
        if (!active || !res) return;
        const resolved = asStr(res.source, activeSource);
        const mapped = Array.isArray(res.columns)
          ? res.columns.map((c, i) => mapProfileColumn(c, i, resolved))
          : [];
        setProfileInProgressMsg(null);
        setLiveProfiles(mapped);
        if (mapped.length > 0) useUIStore.getState().updateProjectMetadata({ isProfiled: true });
      } catch (err: unknown) {
        if (!active) return;
        if (err instanceof ApiError && err.status === 404 && err.problem?.code === 'PROFILE_IN_PROGRESS') {
          setLiveProfiles([]);
          setProfileInProgressMsg(err.problem.detail || `Profiling for '${activeSource}' is currently in progress.`);
        } else if (
          (err instanceof ApiError && err.status === 404) ||
          (err instanceof Error && /404|not found|not profiled/i.test(err.message))
        ) {
          setProfileInProgressMsg(null);
          setLiveProfiles([]);
        } else {
          setProfileInProgressMsg(null);
          showToast.problem('Failed to load profile summary', err);
        }
      }
    })();
    return () => {
      active = false;
    };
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
        { source_name: reqSource, semantic_types: { [col]: next } },
        { client },
      );
      if (!isLatestForCol()) return;
      markDownstreamStale('ingest', `Semantic type updated for ${col}`);
      showToast.success(`Updated semantic type for "${col}" to ${next}.`);
    } catch (err: unknown) {
      if (sameSourceLatest()) {
        setLiveProfiles((prev) => prev.map((p) => (p.columnName === col ? { ...p, semanticType: prevType } : p)));
      }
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
    const q = search.toLowerCase();
    const dir = sortDir === 'asc' ? 1 : -1;
    return displayed
      .filter((p) => p.columnName.toLowerCase().includes(q) || Boolean(p.semanticType?.toLowerCase().includes(q)))
      .sort((a, b) => {
        if (sortField === 'columnName') return a.columnName.localeCompare(b.columnName) * dir;
        if (sortField === 'inferredType') return a.inferredType.localeCompare(b.inferredType) * dir;
        if (sortField === 'semanticType') {
          return (a.semanticType ?? 'unknown').localeCompare(b.semanticType ?? 'unknown') * dir;
        }
        return (
          (sortField === 'completeness'
            ? 100 - a.nullPercentage - (100 - b.nullPercentage)
            : a.distinctRatio - b.distinctRatio) * dir
        );
      });
  }, [displayed, search, sortField, sortDir]);

  const displayedColumns = useMemo(() => displayed.map((p) => p.columnName), [displayed]);
  const avgComp =
    displayed.reduce(
      (acc, p) => acc + (100 - (Number.isFinite(p.nullPercentage) ? p.nullPercentage : 0)),
      0,
    ) / (displayed.length || 1);

  const sourceTabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const handleSourceTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    const len = availableSources.length;
    if (len === 0) return;
    const nextIdx =
      e.key === 'ArrowRight'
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

  const handleToggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortField(field);
      setSortDir(field === 'completeness' || field === 'distinctRatio' ? 'desc' : 'asc');
    }
  };

  const handleToggleExpand = (key: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  return (
    <Stack gap="sm">
      <Card withBorder padding="sm" radius="md">
        <Group justify="space-between">
          <Group gap="sm">
            <Activity className="w-5 h-5 text-primary" aria-hidden="true" />
            <div>
              <Title order={2} fz={18} lh="28px" fw={600}>
                Column Quality Profile
              </Title>
              <Text size="xs" c="dimmed">
                Completeness, format patterns, and value distributions across source columns
              </Text>
            </div>
          </Group>
          <Group gap="md" className="text-right">
            <div>
              <Text size="xs" c="dimmed" fw={600}>
                Columns profiled
              </Text>
              <Text size="sm" fw={700} className="font-mono tabular-nums">
                {displayed.length}
              </Text>
            </div>
            <div>
              <Text size="xs" c="dimmed" fw={600}>
                Avg completeness
              </Text>
              <Text size="sm" fw={700} c="teal" className="font-mono tabular-nums">
                {avgComp.toFixed(1)}%
              </Text>
            </div>
          </Group>
        </Group>
      </Card>
      {availableSources.length > 1 && (
        <div className="flex flex-wrap items-center gap-2 p-2 rounded-lg bg-card border border-border">
          <span className="text-xs font-semibold text-muted-foreground px-1">Source:</span>
          <div role="tablist" aria-label="Source dataset selector" className="flex flex-wrap items-center gap-1.5">
            {availableSources.map((src, idx) => (
              <button
                key={src}
                ref={(el) => {
                  sourceTabRefs.current[idx] = el;
                }}
                type="button"
                role="tab"
                aria-selected={activeSource === src}
                aria-controls="source-profile-tabpanel"
                id={`source-tab-${src}`}
                tabIndex={activeSource === src ? 0 : -1}
                onClick={() => {
                  setSelectedSource(src);
                  setSamplePageIndex(0);
                }}
                onKeyDown={(e) => handleSourceTabKeyDown(e, idx)}
                className={
                  'px-3 py-1 min-h-[28px] min-w-[28px] rounded text-xs font-mono ' +
                  'focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 ' +
                  'focus-visible:outline-primary ' +
                  (activeSource === src
                    ? 'bg-primary-tint border border-primary text-primary font-semibold'
                    : 'bg-card border border-border text-muted-foreground')
                }
              >
                {src}
              </button>
            ))}
          </div>
        </div>
      )}
      <div
        id={availableSources.length > 1 ? 'source-profile-tabpanel' : undefined}
        role={availableSources.length > 1 ? 'tabpanel' : undefined}
        aria-labelledby={availableSources.length > 1 ? `source-tab-${activeSource}` : undefined}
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
        {displayed.length > 0 && (
          <CompletenessChartCard activeSource={activeSource} availableSources={availableSources} />
        )}
        {displayed.length > 0 ? (
          <ProfileTable
            sorted={sorted}
            activeSource={activeSource}
            sortField={sortField}
            sortDir={sortDir}
            expanded={expanded}
            onToggleSort={handleToggleSort}
            onToggleExpand={handleToggleExpand}
            onSemanticChange={(col, next) => void handleSemanticChange(col, next)}
          />
        ) : sourcesLoaded && profileInProgressMsg ? (
          <Card withBorder padding="xl" role="status" data-testid="profile-in-progress-state" className="text-center">
            <Activity className="w-5 h-5 mx-auto text-primary mb-2" />
            <Text size="sm" fw={600} mb={4}>
              Profiling in Progress
            </Text>
            <Text size="xs" c="dimmed">
              {profileInProgressMsg}
            </Text>
          </Card>
        ) : sourcesLoaded ? (
          <Card withBorder padding="xl" className="text-center">
            <Text size="xs" c="dimmed" mb="sm">
              No column profiles available. Ingest source tables to view column quality metrics.
            </Text>
            <Button
              size="xs"
              data-testid="run-profile-btn"
              loading={isProfiling}
              disabled={!client || !activeSource || availableSources.length === 0}
              onClick={handleRunProfile}
            >
              Run Profile
            </Button>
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
