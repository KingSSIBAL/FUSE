/* eslint-disable react-refresh/only-export-components */
import React, { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, ChevronDown, ChevronUp, RotateCcw, SlidersHorizontal } from 'lucide-react';
import {
  Alert,
  Badge,
  Button,
  Card,
  Collapse,
  Group,
  NumberInput,
  SegmentedControl,
  Select,
  SimpleGrid,
  Stack,
  Switch,
  Text,
  TextInput,
  Textarea
} from '@mantine/core';
import { useQuery } from '@tanstack/react-query';
import { ApiError, unwrap } from '@/api/client';
import { getChartSpecApiV1ChartsKindGet, listComparisonsApiV1ComparisonsGet } from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { VegaChart } from '@/charts/VegaChart';
import { hasVegaSpecData } from '@/charts/fuseVegaTheme';
import { useEngine } from '@/context/EngineContext';
import { useUIStore } from '@/state/useUIStore';
import { useProjectColumns } from '@/lib/columnUtils';
import { formatBytes } from '@/lib/format';

export interface TrainingOptions {
  kind: 'em' | 'u' | 'prior';
  maxIterations: number;
  recordSampleProportion: number | null;
  maxPairs: number | null;
  emConvergence: number | null;
  fixUProbabilities: boolean;
  estimateWithoutTermFrequencies: boolean;
  materializeTfTables: boolean;
  trainingRule: string;
  deterministicMatchingRules: string;
}

export const DEFAULT_TRAINING_OPTIONS: TrainingOptions = {
  kind: 'em',
  maxIterations: 25,
  recordSampleProportion: null,
  maxPairs: null,
  emConvergence: null,
  fixUProbabilities: true,
  estimateWithoutTermFrequencies: true,
  materializeTfTables: true,
  trainingRule: '',
  deterministicMatchingRules: '',
};

function parseOptionalNumber(val: number | string, min: number, max?: number): number | null {
  if (typeof val !== 'number' || !Number.isFinite(val)) return null;
  const clamped = max !== undefined ? Math.min(max, Math.max(min, val)) : Math.max(min, val);
  return clamped;
}

export interface TrainingOptionsPanelProps {
  value: TrainingOptions;
  onChange: (next: TrainingOptions) => void;
  disabled?: boolean | undefined;
  defaultExpanded?: boolean | undefined;
}

export function TrainingOptionsPanel({
  value,
  onChange,
  disabled = false,
  defaultExpanded = false,
}: TrainingOptionsPanelProps): React.JSX.Element {
  const [opened, setOpened] = useState(defaultExpanded);

  const summary =
    value.kind === 'em'
      ? `EM ${value.maxIterations} iter · ${value.fixUProbabilities
        ? 'u fixed'
        : 'u free'} · ${value.estimateWithoutTermFrequencies
          ? 'Fast EM'
          : 'TF-aware EM'}`
      : `${value.kind === 'u'
        ? 'U Only'
        : 'Prior Only'}${value.deterministicMatchingRules.trim()
          ? ' · Custom prior'
          : ''}`;

  return (
    <Card withBorder radius="sm" padding="xs">
      <Stack gap="xs">
        <Group justify="space-between">
          <Button
            type="button"
            variant="subtle"
            size="compact-xs"
            data-testid="training-options-toggle"
            aria-expanded={opened}
            aria-controls="training-options-collapse"
            leftSection={<SlidersHorizontal size={13} aria-hidden="true" />}
            rightSection={opened
              ? <ChevronUp
                size={13}
                aria-hidden="true"
              />
              : <ChevronDown
                size={13}
                aria-hidden="true"
              />}
            onClick={() => setOpened((prev) => !prev)}
          >
            Advanced Training Options
          </Button>
          <Badge size="xs" variant="light" ff="monospace">
            {summary}
          </Badge>
        </Group>

        <Collapse in={opened} id="training-options-collapse">
          <Stack gap="xs" pt="xs">
            <Group justify="space-between" align="center">
              <Text size="xs" fw={600}>Training Mode</Text>
              <SegmentedControl
                size="xs"
                aria-label="Training kind"
                disabled={disabled}
                value={value.kind}
                onChange={(v) => onChange({ ...value, kind: v as TrainingOptions['kind'] })}
                data={[
                  { value: 'em', label: 'EM' },
                  { value: 'u', label: 'U Only' },
                  { value: 'prior', label: 'Prior Only' },
                ]}
              />
            </Group>

            <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="xs">
              <NumberInput
                size="xs"
                label="Max EM Iterations"
                aria-label="Max EM iterations"
                min={1}
                max={500}
                step={5}
                allowDecimal={false}
                disabled={disabled}
                value={value.maxIterations}
                onChange={(v) => {
                  const next = typeof v === 'number' &&
                    Number.isFinite(v)
                    ? Math.min(
                      500,
                      Math.max(
                        1,
                        Math.floor(v)
                      )
                    )
                    : 25;
                  onChange({ ...value, maxIterations: next });
                }}
              />
              <NumberInput
                size="xs"
                label="Record Sample Proportion"
                aria-label="Record sample proportion"
                placeholder="Auto (500k cap)"
                min={0.0001}
                max={1}
                step={0.05}
                decimalScale={4}
                disabled={disabled}
                value={value.recordSampleProportion ?? ''}
                onChange={(v) => onChange({ ...value, recordSampleProportion: parseOptionalNumber(v, 0.0001, 1) })}
              />
              <NumberInput
                size="xs"
                label={value.kind === 'u'
                  ? 'Max Random Pairs (U)'
                  : value.kind === 'prior'
                    ? 'Max Pairs (Unused in Prior)'
                    : 'Max Pairs per EM Session'}
                aria-label="Max pairs per EM session"
                placeholder={value.kind === 'u'
                  ? 'Auto (5M cap)'
                  : value.kind === 'prior'
                    ? 'Unused in Prior mode'
                    : 'Auto (1M if >500k)'}
                min={1000}
                step={50000}
                allowDecimal={false}
                disabled={disabled || value.kind === 'prior'}
                value={value.maxPairs ?? ''}
                onChange={(v) => {
                  const parsed = parseOptionalNumber(v, 1000);
                  onChange({ ...value, maxPairs: parsed !== null ? Math.floor(parsed) : null });
                }}
              />
              <NumberInput
                size="xs"
                label="EM Convergence Tolerance"
                aria-label="EM convergence tolerance"
                placeholder="Auto (1e-4)"
                min={1e-8}
                max={0.1}
                step={0.0001}
                decimalScale={8}
                disabled={disabled}
                value={value.emConvergence ?? ''}
                onChange={(v) => onChange({ ...value, emConvergence: parseOptionalNumber(v, 1e-8, 0.1) })}
              />
            </SimpleGrid>

            <Stack gap={6}>
              <Switch
                size="xs"
                label="Fix u probabilities during EM"
                aria-label="Fix u probabilities during EM"
                disabled={disabled}
                checked={value.fixUProbabilities}
                onChange={(e) => onChange({ ...value, fixUProbabilities: e.currentTarget.checked })}
              />
              <Switch
                size="xs"
                label="Estimate EM without term frequencies (faster)"
                aria-label="Estimate EM without term frequencies"
                disabled={disabled}
                checked={value.estimateWithoutTermFrequencies}
                onChange={(e) => onChange({ ...value, estimateWithoutTermFrequencies: e.currentTarget.checked })}
              />
              <Switch
                size="xs"
                label="Materialize TF tables (cache/tf_<col>.parquet)"
                aria-label="Materialize TF tables"
                disabled={disabled}
                checked={value.materializeTfTables}
                onChange={(e) => onChange({ ...value, materializeTfTables: e.currentTarget.checked })}
              />
            </Stack>

            <TextInput
              size="xs"
              label="Training Blocking Rule Override"
              aria-label="Training rule override"
              placeholder='Optional SQL rule, e.g. l."first_name" = r."first_name"'
              disabled={disabled}
              value={value.trainingRule}
              onChange={(e) => onChange({ ...value, trainingRule: e.currentTarget.value })}
            />
            <Textarea
              size="xs"
              label="Deterministic Matching Rules (one SQL rule per line)"
              aria-label="Deterministic matching rules"
              placeholder={'Optional prior rules, one per line\ne.g. l."email" = r."email"'}
              autosize
              minRows={2}
              maxRows={4}
              disabled={disabled}
              value={value.deterministicMatchingRules}
              onChange={(e) => onChange({ ...value, deterministicMatchingRules: e.currentTarget.value })}
            />

            <Group justify="space-between" align="center">
              <Text size="xs" c="dimmed">
                Defaults follow Splink 5 fast EM best practices.
              </Text>
              <Button
                type="button"
                size="compact-xs"
                variant="subtle"
                disabled={disabled}
                leftSection={<RotateCcw size={12} aria-hidden="true" />}
                onClick={() => onChange({ ...DEFAULT_TRAINING_OPTIONS })}
              >
                Reset Defaults
              </Button>
            </Group>
          </Stack>
        </Collapse>
      </Stack>
    </Card>
  );
}

export interface PreflightFeasibilityInfo {
  isFeasible: boolean;
  warning: string | null;
  estimatedDiskBytes: number;
  diskAvailableBytes: number;
}

export function PreflightFeasibilityAlert({ info }: { info: PreflightFeasibilityInfo }): React.JSX.Element | null {
  if (info.isFeasible && !info.warning) return null;
  const hasDiskInfo = info.estimatedDiskBytes > 0 || (!info.isFeasible && info.diskAvailableBytes > 0);
  return (
    <Alert color="orange" role="alert" variant="light" py="xs" icon={<AlertTriangle size={16} aria-hidden="true" />}>
      <Text size="xs" fw={600}>
        {info.warning || 'Estimated scoring output may exceed available disk space.'}
      </Text>
      {hasDiskInfo ? (
        <Text size="xs" c="dimmed" ff="monospace">
          Est. Disk: {formatBytes(info.estimatedDiskBytes)} · Available: {formatBytes(info.diskAvailableBytes)}
        </Text>
      ) : null}
    </Alert>
  );
}

export function DiagnosticsChartError({ error }: { error: unknown }): React.JSX.Element {
  const problem = error instanceof ApiError ? error.problem : null;
  const headline = problem?.detail || (error instanceof Error ? error.message : 'Failed to load diagnostics chart.');
  const code = typeof problem?.code === 'string' &&
    problem.code
    ? problem.code
    : typeof problem?.title === 'string' &&
      problem.title !== headline
      ? problem.title
      : null;
  const remediation = problem?.remediation;
  return (
    <Alert color="orange" role="alert" variant="light" icon={<AlertTriangle size={16} aria-hidden="true" />}>
      <Text size="xs" fw={600}>{code ? `${code}: ${headline}` : headline}</Text>
      {remediation ? <Text size="xs" c="dimmed">{remediation}</Text> : null}
    </Alert>
  );
}

function extractTfComparisonColumns(comparisons: unknown): string[] {
  if (!Array.isArray(comparisons)) return [];
  const cols = new Set<string>();
  for (const item of comparisons) {
    if (!item || typeof item !== 'object') continue;
    const comp = item as Record<string, unknown>;
    const compCol = typeof comp.output_column_name === 'string' && comp.output_column_name.trim()
      ? comp.output_column_name.trim()
      : typeof comp.column_name === 'string' && comp.column_name.trim()
        ? comp.column_name.trim()
        : '';
    const levels = Array.isArray(comp.comparison_levels) ? comp.comparison_levels : [];
    for (const rawLv of levels) {
      if (!rawLv || typeof rawLv !== 'object') continue;
      const lv = rawLv as Record<string, unknown>;
      const lvTfCol = typeof lv.tf_adjustment_column === 'string' &&
        lv.tf_adjustment_column.trim()
        ? lv.tf_adjustment_column.trim()
        : '';
      if (lvTfCol) cols.add(compCol || lvTfCol);
      else if (lv.tf_adjustment === true && compCol) cols.add(compCol);
    }
    const compTfCol = typeof comp.tf_adjustment_column === 'string' &&
      comp.tf_adjustment_column.trim()
      ? comp.tf_adjustment_column.trim()
      : '';
    if (compTfCol) cols.add(compCol || compTfCol);
    else if (comp.term_frequency_adjustments === true && compCol) cols.add(compCol);
  }
  return Array.from(cols);
}

type DiagChartKind = 'match_weights' |
  'm_u_parameters' |
  'parameter_estimate_comparisons' |
  'em_history' |
  'tf_adjustment' |
  'unlinkables';

export function DiagnosticsChartsCard(): React.JSX.Element {
  const { client } = useEngine();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const activeVer = useUIStore((s) => s.projectMetadata?.activeModelVersion);
  const projectColumns = useProjectColumns(client);
  const [diagKind, setDiagKind] = useState<DiagChartKind>('match_weights');
  const [tfColumn, setTfColumn] = useState<string | null>(null);

  useEffect(() => { setTfColumn(null); }, [selectedProject]);

  const { data: comparisonsList } = useQuery<unknown[]>({
    queryKey: queryKeys.comparisons.list(selectedProject),
    enabled: Boolean(client),
    retry: false,
    queryFn: async () => (client ? unwrap(await listComparisonsApiV1ComparisonsGet({ client })) : []),
  });
  const tfColumnOptions = useMemo(() => {
    const explicit = extractTfComparisonColumns(comparisonsList);
    return explicit.length > 0 ? explicit : projectColumns;
  }, [comparisonsList, projectColumns]);

  useEffect(() => {
    if (tfColumn && tfColumnOptions.length > 0 && !tfColumnOptions.includes(tfColumn)) {
      setTfColumn(null);
    }
  }, [tfColumn, tfColumnOptions]);

  const activeModelVersion = activeVer != null ? String(activeVer) : undefined;
  const chartQueryParams = {
    ...(activeModelVersion ? { model_version: activeModelVersion } : {}),
    ...(diagKind === 'tf_adjustment' && tfColumn ? { column: tfColumn } : {}),
  };
  const hasChartQuery = Object.keys(chartQueryParams).length > 0;

  const { data: diagChart, isError: diagIsError, error: diagError } = useQuery({
    queryKey: [
      ...queryKeys.charts.spec(
        diagKind,
        hasChartQuery
          ? chartQueryParams
          : undefined
      ),
      selectedProject,
      activeModelVersion
    ],
    queryFn: async ({ signal }) => unwrap(await getChartSpecApiV1ChartsKindGet(
      diagKind,
      hasChartQuery
        ? chartQueryParams
        : undefined,
      {
        client: client ??
          undefined,
        signal
      }
    )),
    enabled: Boolean(client),
    retry: false,
  });
  const spec = diagChart?.spec;

  return (
    <Card withBorder radius="md" padding="md">
      <Stack gap="sm">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <SegmentedControl
            size="xs"
            aria-label="Diagnostics views"
            value={diagKind}
            onChange={(v) => { setDiagKind(v as DiagChartKind); }}
            data={[
              { value: 'match_weights', label: 'Match Weights' },
              { value: 'm_u_parameters', label: 'm & u Probabilities' },
              { value: 'parameter_estimate_comparisons', label: 'Parameter Estimates' },
              { value: 'em_history', label: 'EM History' },
              { value: 'tf_adjustment', label: 'TF Adjustment' },
              { value: 'unlinkables', label: 'Unlinkables' },
            ]}
          />
          <Group gap="xs">
            {diagKind === 'tf_adjustment' ? (
              <Select
                size="xs"
                w={180}
                clearable
                searchable
                aria-label="TF adjustment column"
                placeholder="Auto TF column"
                data={tfColumnOptions}
                value={tfColumn}
                onChange={setTfColumn}
              />
            ) : null}
            <Text size="xs" ff="monospace" c="dimmed">Splink 5 Diagnostics</Text>
          </Group>
        </Group>
        {spec &&
          hasVegaSpecData(spec)
          ? <VegaChart
            spec={spec}
            height={260}
            title={`Splink 5 ${diagKind} chart`}
          />
          : diagIsError
            ? <DiagnosticsChartError error={diagError} />
            : <Text
              size="xs"
              c="dimmed"
              ta="center"
              py="xl"
            >No {diagKind} chart data available yet. Train a model or run Predict &amp; Cluster first.</Text>}
      </Stack>
    </Card>
  );
}
