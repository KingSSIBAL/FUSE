import React, { useMemo, useState } from 'react';
import {
  Alert,
  Badge,
  Button,
  Card,
  Checkbox,
  Group,
  NativeSelect,
  Paper,
  SegmentedControl,
  Stack,
  Table,
  Text
} from '@mantine/core';
import { useQuery } from '@tanstack/react-query';
import { AlertCircle, GitCompare, Search } from 'lucide-react';
import { ApiError, unwrap } from '@/api/client';
import {
  compareModelsApiV1DashboardCompareModelsGet,
  getDashboardErrorsApiV1DashboardErrorsGet,
  listModelsApiV1TrainingModelsGet,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { WaterfallChartViewer } from '@/charts/WaterfallChartViewer';
import { useEngine } from '@/context/EngineContext';
import { formatInt, formatProb, formatWeight, normalizeModelVer } from '@/lib/format';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';

interface ModelListRow { version?: string | number; kind?: string; applied?: boolean; }
interface PriorDiff { left?: number | null; right?: number | null; delta?: number | null; }
interface LevelDiff {
  label: string;
  sql_condition?: string;
  m_left: number | null;
  m_right: number | null;
  m_delta: number | null;
  u_left: number | null;
  u_right: number | null;
  u_delta: number | null;
  weight_left?: number | null;
  weight_right?: number | null;
  weight_delta?: number | null;
  changed?: boolean;
}
interface ComparisonDiff { column: string; levels: LevelDiff[]; }
interface CompareModelsPayload {
  left_version: string;
  right_version: string;
  metric_deltas?: Record<string, number>;
  parameter_diffs?: {
    probability_two_random_records_match?: PriorDiff;
    comparisons?: ComparisonDiff[];
  };
}
interface ErrorPair {
  left_id: string;
  right_id: string;
  src_l?: string;
  src_r?: string;
  error_type: string;
  match_weight: number;
  ground_truth: boolean;
}
interface ErrorsPayload { run_id: string; total_errors: number; errors: ErrorPair[]; }

const fmtPairSide = (id: string, src?: string): string => (src && src !== 'default' ? `${src}:${id}` : id);

const fmtPrior = (v: number | null | undefined): string => {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
  const clean = Object.is(v, -0) || Math.abs(v) < 1e-12 ? 0 : v;
  if (clean !== 0 && Math.abs(clean) < 1e-4) return clean.toExponential(2);
  return (Number(clean.toFixed(6)) || 0).toFixed(6);
};

const fmtSignedPrior = (v: number | null | undefined): string => {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
  const clean = Object.is(v, -0) || Math.abs(v) < 1e-12 ? 0 : v;
  if (clean !== 0 && Math.abs(clean) < 1e-4) return `${clean > 0 ? '+' : ''}${clean.toExponential(2)}`;
  const rounded = Number(clean.toFixed(6)) || 0;
  return `${rounded > 0 ? '+' : ''}${rounded.toFixed(6)}`;
};

const fmtParamProb = (v: number | null | undefined): string => {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
  const clean = Object.is(v, -0) || Math.abs(v) < 1e-12 ? 0 : v;
  if (clean === 0) return '0.000';
  if (Math.abs(clean) < 1e-4) return clean.toExponential(2);
  if (Math.abs(clean) < 1e-3) return clean.toFixed(6);
  return formatProb(clean);
};

const fmtParamDelta = (v: number | null | undefined): string => {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
  const clean = Object.is(v, -0) || Math.abs(v) < 1e-12 ? 0 : v;
  if (clean === 0) return '0.000';
  const abs = Math.abs(clean);
  if (abs < 1e-4) return `${clean > 0 ? '+' : '-'}${abs.toExponential(2)}`;
  if (abs < 1e-3) return `${clean > 0 ? '+' : '-'}${abs.toFixed(6)}`;
  return formatProb(clean, true);
};

const deltaBadgeColor = (delta: number | null | undefined, minAbs = 5e-4): string => {
  if (typeof delta !== 'number' || !Number.isFinite(delta) || Math.abs(delta) < minAbs) return 'gray';
  return delta > 0 ? 'blue' : 'orange';
};

function ParamDiffTable({
  comparisons,
  changedOnly
}: {
  comparisons: ComparisonDiff[];
  changedOnly: boolean
}): React.JSX.Element {
  const rows = useMemo(
    () => comparisons.flatMap((c) => c.levels.filter((lv) => !changedOnly ||
      lv.changed).map((lv) => ({
        column: c.column,
        ...lv
      }))),
    [comparisons, changedOnly],
  );
  if (rows.length === 0) {
    return <Text
      size="xs"
      c="dimmed"
      py="sm"
    >
      {changedOnly
        ? 'No m/u probability changes detected between these versions.'
        : 'No comparison parameter metadata available for these model versions.'}
    </Text>;
  }
  return (
    <Table striped withTableBorder fz="xs" aria-label="Model parameter differences">
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Column</Table.Th>
          <Table.Th>Level</Table.Th>
          <Table.Th ta="right">m (L → R)</Table.Th>
          <Table.Th ta="right">Δm</Table.Th>
          <Table.Th ta="right">u (L → R)</Table.Th>
          <Table.Th ta="right">Δu</Table.Th>
          <Table.Th ta="right">Δ weight</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {rows.map((r, i) => (
          <Table.Tr key={`${r.column}-${r.label}-${String(i)}`}>
            <Table.Td ff="monospace" fw={600}>{r.column}</Table.Td>
            <Table.Td>{r.label}</Table.Td>
            <Table.Td
              ta="right"
              ff="monospace"
              className="tabular-nums"
            >{fmtParamProb(r.m_left)} → {fmtParamProb(r.m_right)}</Table.Td>
            <Table.Td
              ta="right"
              ff="monospace"
              className="tabular-nums"
            >
              <Badge
                size="xs"
                variant="light"
                color={deltaBadgeColor(
                  r.m_delta,
                  1e-12
                )}
                className="tabular-nums"
              >
                {fmtParamDelta(r.m_delta)}
              </Badge>
            </Table.Td>
            <Table.Td
              ta="right"
              ff="monospace"
              className="tabular-nums"
            >{fmtParamProb(r.u_left)} → {fmtParamProb(r.u_right)}</Table.Td>
            <Table.Td
              ta="right"
              ff="monospace"
              className="tabular-nums"
            >
              <Badge
                size="xs"
                variant="light"
                color={deltaBadgeColor(
                  r.u_delta,
                  1e-12
                )}
                className="tabular-nums"
              >
                {fmtParamDelta(r.u_delta)}
              </Badge>
            </Table.Td>
            <Table.Td ta="right" ff="monospace" className="tabular-nums">{formatWeight(r.weight_delta, true)}</Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

export function ModelDiffAndErrorsPanel({ defaultEvalMode = 'auto' }: {
  defaultEvalMode?: 'auto' |
  'holdout' |
  'training' |
  undefined
} = {}): React.JSX.Element {
  const { client } = useEngine();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const activeVer = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const holdoutInProgress = useReviewStore((s) => s.queueSource === 'holdout' &&
    s.candidatePairs.length > 0 &&
    s.labelledCount < s.candidatePairs.length);

  const [verSel, setVerSel] = useState<{
    proj: string |
    null;
    left: string;
    right: string
  }>({
    proj: selectedProject,
    left: '',
    right: ''
  });
  const [changedOnly, setChangedOnly] = useState(false);
  const [evalSel, setEvalSel] = useState<{
    proj: string |
    null;
    base: 'auto' |
    'holdout' |
    'training';
    mode: 'auto' |
    'holdout' |
    'training'
  }>({
    proj: selectedProject,
    base: defaultEvalMode,
    mode: defaultEvalMode
  });
  const [errFilter, setErrFilter] = useState<'all' | 'false_positive' | 'false_negative'>('all');
  const [inspected, setInspected] = useState<{ proj: string | null; pair: ErrorPair } | null>(null);
  const evalMode = evalSel.proj === selectedProject &&
    evalSel.base === defaultEvalMode
    ? evalSel.mode
    : defaultEvalMode;

  const { data: modelList = [] } = useQuery({
    queryKey: [...queryKeys.training.models(), 'diff-panel', selectedProject],
    queryFn: async (): Promise<string[]> => {
      if (!client) return [];
      try {
        const res = unwrap(await listModelsApiV1TrainingModelsGet(
          undefined,
          { client }
        )) as { rows?: ModelListRow[] } |
          ModelListRow[];
        const rows = Array.isArray(res) ? res : (res?.rows ?? []);
        return rows.map((r) => (r.version != null ? String(r.version) : '')).filter(Boolean);
      } catch {
        return [];
      }
    },
    enabled: Boolean(client),
    retry: false,
  });

  const matchedActive = activeVer != null
    ? modelList.find((v) => normalizeModelVer(v) === normalizeModelVer(activeVer))
    : undefined;
  const defRight = matchedActive ?? (modelList[0] ?? '');
  const defLeft = modelList.find((v) => normalizeModelVer(v) !== normalizeModelVer(defRight)) ?? defRight;
  const resolveSel = (sel: string, fb: string): string =>
    (verSel.proj === selectedProject &&
      sel
      ? modelList.find((v) => v === sel ||
        normalizeModelVer(v) === normalizeModelVer(sel))
      : undefined) ??
    fb;
  const leftVer = resolveSel(verSel.left, defLeft);
  const rightVer = resolveSel(verSel.right, defRight);

  const { data: cmpData, error: cmpError } = useQuery({
    queryKey: [...queryKeys.dashboard.all, 'compare-models', selectedProject, leftVer, rightVer],
    queryFn: async () => {
      if (!client || !leftVer || !rightVer) return null;
      const raw: unknown = unwrap(await compareModelsApiV1DashboardCompareModelsGet(
        {
          left_version: leftVer,
          right_version: rightVer
        },
        { client }
      ));
      return raw as CompareModelsPayload;
    },
    enabled: Boolean(client) && Boolean(leftVer) && Boolean(rightVer),
    retry: false,
  });

  const { data: errData, error: errError } = useQuery({
    queryKey: [...queryKeys.dashboard.all, 'errors', selectedProject, rightVer || 'active', evalMode],
    queryFn: async () => {
      if (!client) return null;
      const raw: unknown = unwrap(await getDashboardErrorsApiV1DashboardErrorsGet(
        {
          ...(rightVer
            ? { model_version: rightVer }
            : {}),
          evaluation_mode: evalMode
        },
        { client }
      ));
      return raw as ErrorsPayload;
    },
    enabled: Boolean(client) && !holdoutInProgress,
    retry: false,
  });

  const metricDeltas = useMemo(() => Object.entries(cmpData?.metric_deltas ?? {}), [cmpData]);
  const priorDiff = cmpData?.parameter_diffs?.probability_two_random_records_match;
  const comparisons = useMemo(
    () => (Array.isArray(cmpData?.parameter_diffs?.comparisons)
      ? cmpData.parameter_diffs.comparisons
      : []),
    [cmpData]
  );

  const filteredErrors = useMemo(() => {
    const list = errData?.errors ?? [];
    return errFilter === 'all' ? list : list.filter((e) => e.error_type === errFilter);
  }, [errData, errFilter]);

  const blindLocked = holdoutInProgress ||
    (errError instanceof ApiError &&
      errError.problem?.code === 'HOLDOUT_BLIND_LOCKED');
  const activeInspected = !blindLocked && inspected?.proj === selectedProject ? inspected.pair : null;

  return (
    <Stack gap="md">
      <Card withBorder radius="md" padding="md">
        <Stack gap="sm">
          <Group justify="space-between" wrap="wrap" gap="xs">
            <Group gap="xs">
              <GitCompare
                size={16}
                aria-hidden="true"
              />
              <Text
                fw={600}
                size="sm"
              >Model Version Parameter Diffs</Text>
            </Group>
            {modelList.length > 0 && (
              <Group gap="xs" wrap="wrap">
                <NativeSelect
                  size="xs"
                  aria-label="Left model version"
                  data={modelList}
                  value={leftVer}
                  onChange={(e) => setVerSel({
                    proj: selectedProject,
                    left: e.currentTarget.value,
                    right: rightVer
                  })}
                />
                <Text size="xs" c="dimmed">vs</Text>
                <NativeSelect
                  size="xs"
                  aria-label="Right model version"
                  data={modelList}
                  value={rightVer}
                  onChange={(e) => setVerSel({
                    proj: selectedProject,
                    left: leftVer,
                    right: e.currentTarget.value
                  })}
                />
                <Checkbox
                  size="xs"
                  label="Changed only"
                  checked={changedOnly}
                  onChange={(e) => setChangedOnly(e.currentTarget.checked)}
                />
              </Group>
            )}
          </Group>
          {cmpError &&
            <Alert
              color="orange"
              icon={<AlertCircle size={14} />}
              role="alert"
            >Failed to compare models: {cmpError instanceof Error
              ? cmpError.message
              : String(cmpError)}</Alert>}
          {metricDeltas.length > 0 && (
            <Group gap="xs" wrap="wrap">
              {metricDeltas.map(([k, v]) => (
                <Badge
                  key={k}
                  size="sm"
                  variant="light"
                  color={deltaBadgeColor(v)}
                  ff="monospace"
                  className="tabular-nums"
                >
                  {k.toUpperCase()}: {formatProb(v, true)}
                </Badge>
              ))}
              {priorDiff && (
                <Badge
                  size="sm"
                  variant="outline"
                  color={deltaBadgeColor(
                    priorDiff.delta,
                    1e-12
                  )}
                  ff="monospace"
                  className="tabular-nums"
                >
                  Prior λ: {fmtPrior(priorDiff.left)} → {fmtPrior(priorDiff.right)} ({fmtSignedPrior(priorDiff.delta)})
                </Badge>
              )}
            </Group>
          )}
          {modelList.length === 0 ? (
            <Text size="xs" c="dimmed">Train at least one model version to inspect m/u parameter diffs.</Text>
          ) : (
            <ParamDiffTable comparisons={comparisons} changedOnly={changedOnly} />
          )}
        </Stack>
      </Card>

      <Card withBorder radius="md" padding="md">
        <Stack gap="sm">
          <Group justify="space-between" wrap="wrap" gap="xs">
            <Group gap="xs">
              <AlertCircle size={16} aria-hidden="true" />
              <Text fw={600} size="sm">Error Drill-Down (FP / FN)</Text>
              {!blindLocked && (
                <Badge
                  size="xs"
                  variant="light"
                  color={errData &&
                    errData.total_errors > 0
                    ? 'orange'
                    : 'gray'}
                  ff="monospace"
                  className="tabular-nums"
                >
                  {errData ? `${formatInt(errData.total_errors)} total` : '0 total'}
                </Badge>
              )}
            </Group>
            {!blindLocked && (
              <Group gap="xs" wrap="wrap">
                <SegmentedControl
                  size="xs"
                  aria-label="Error evaluation mode"
                  value={evalMode}
                  onChange={(v) => setEvalSel({
                    proj: selectedProject,
                    base: defaultEvalMode,
                    mode: v as 'auto' |
                      'holdout' |
                      'training'
                  })}
                  data={[
                    { value: 'auto', label: 'Auto' },
                    { value: 'holdout', label: 'Holdout' },
                    { value: 'training', label: 'Training' },
                  ]}
                />
                <SegmentedControl
                  size="xs"
                  aria-label="Filter error pairs by type"
                  value={errFilter}
                  onChange={(v) => setErrFilter(v as 'all' | 'false_positive' | 'false_negative')}
                  data={[
                    { value: 'all', label: 'All' },
                    { value: 'false_positive', label: 'False Positives' },
                    { value: 'false_negative', label: 'False Negatives' },
                  ]}
                />
              </Group>
            )}
          </Group>
          {blindLocked ? (
            <div
              role="status"
              aria-label="Error drill-down quarantined during blind holdout"
              className="rounded border border-border bg-muted/60 p-4 text-xs text-muted-foreground"
            >
              Blind holdout active: FP/FN error drill-down and pair inspection are quarantined until holdout labeling completes.
            </div>
          ) : (
            <>
              {errError &&
                <Alert
                  color="orange"
                  icon={<AlertCircle size={14} />}
                  role="alert"
                >Failed to load error drill-down: {errError instanceof Error
                  ? errError.message
                  : String(errError)}</Alert>}
              {filteredErrors.length === 0 ? (
                <Text
                  size="xs"
                  c="dimmed"
                >No error pairs found for the selected filter and ground truth / holdout labels.</Text>
              ) : (
                <Table striped withTableBorder fz="xs" aria-label="False positive and false negative error pairs">
                  <Table.Thead>
                    <Table.Tr>
                      <Table.Th>Left ID</Table.Th>
                      <Table.Th>Right ID</Table.Th>
                      <Table.Th>Error type</Table.Th>
                      <Table.Th ta="right">Match weight</Table.Th>
                      <Table.Th>Waterfall</Table.Th>
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {filteredErrors.slice(0, 50).map((err, idx) => (
                      <Table.Tr key={`${err.src_l ??
                        'default'}-${err.left_id}-${err.src_r ??
                        'default'}-${err.right_id}-${String(idx)}`}>
                        <Table.Td ff="monospace">{fmtPairSide(err.left_id, err.src_l)}</Table.Td>
                        <Table.Td ff="monospace">{fmtPairSide(err.right_id, err.src_r)}</Table.Td>
                        <Table.Td>
                          <Badge
                            size="xs"
                            variant="light"
                            color={err.error_type === 'false_positive'
                              ? 'orange'
                              : 'blue'}
                          >
                            {err.error_type === 'false_positive' ? 'False Positive' : 'False Negative'}
                          </Badge>
                        </Table.Td>
                        <Table.Td
                          ta="right"
                          ff="monospace"
                          className="tabular-nums"
                        >
                          {formatWeight(
                            err.match_weight,
                            true
                          )}
                        </Table.Td>
                        <Table.Td>
                          <Button
                            size="compact-xs"
                            variant="subtle"
                            leftSection={<Search size={12} />}
                            onClick={() => setInspected({
                              proj: selectedProject,
                              pair: err
                            })}
                          >
                            Inspect
                          </Button>
                        </Table.Td>
                      </Table.Tr>
                    ))}
                  </Table.Tbody>
                </Table>
              )}
              {activeInspected && (
                <Paper withBorder p="sm" radius="sm">
                  <WaterfallChartViewer
                    uid_l={activeInspected.left_id}
                    uid_r={activeInspected.right_id}
                    src_l={activeInspected.src_l}
                    src_r={activeInspected.src_r}
                    finalWeight={activeInspected.match_weight}
                    modelVersion={rightVer ||
                      null}
                    height={220}
                  />
                </Paper>
              )}
            </>
          )}
        </Stack>
      </Card>
    </Stack>
  );
}
