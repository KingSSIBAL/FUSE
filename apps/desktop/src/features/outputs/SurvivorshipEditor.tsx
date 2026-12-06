import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Badge,
  Button,
  Group,
  Paper,
  Select,
  SimpleGrid,
  Stack,
  Switch,
  Table,
  Text,
  Textarea,
  TextInput,
  Title,
} from '@mantine/core';
import { AlertTriangle, CheckCircle2, RefreshCw, Save, ShieldCheck } from 'lucide-react';
import { unwrap } from '@/api/client';
import {
  getSurvivorshipConfigApiV1OutputsSurvivorshipGet,
  updateSurvivorshipConfigApiV1OutputsSurvivorshipPut,
} from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { showToast } from '@/lib/toast';

export type SurvivorshipStrategy =
  | 'medoid'
  | 'fd_mpd'
  | 'source_priority'
  | 'most_frequent'
  | 'most_complete'
  | 'most_recent';

export interface SurvivorshipConfigPayload {
  enabled: boolean;
  default_strategy: SurvivorshipStrategy;
  source_priority: string[];
  column_strategies: Record<string, SurvivorshipStrategy>;
  fd_groups: string[][];
  conflict_audit: boolean;
}

export interface SurvivorshipConflictEntry {
  column: string;
  strategy: string;
  chosen: unknown;
  candidates: unknown[];
}

export interface SurvivorshipPreviewItem {
  cluster_id: string;
  cluster_size: number;
  golden_record: Record<string, unknown>;
  conflict_count: number;
  conflicts: SurvivorshipConflictEntry[];
}

export interface SurvivorshipConfigResponse {
  config: SurvivorshipConfigPayload;
  available_columns: string[];
  available_sources: string[];
  preview: SurvivorshipPreviewItem[];
}

const STRATEGY_OPTIONS: { value: SurvivorshipStrategy; label: string }[] = [
  { value: 'medoid', label: 'Medoid Anchor (Default)' },
  { value: 'fd_mpd', label: 'Unary-FD MPD Repair' },
  { value: 'source_priority', label: 'Source Priority' },
  { value: 'most_frequent', label: 'Most Frequent' },
  { value: 'most_complete', label: 'Most Complete' },
  { value: 'most_recent', label: 'Most Recent' },
];

const DEFAULT_CONFIG: SurvivorshipConfigPayload = {
  enabled: false,
  default_strategy: 'medoid',
  source_priority: [],
  column_strategies: {},
  fd_groups: [],
  conflict_audit: true,
};

function parseCsvList(raw: string): string[] {
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}

function parseFdGroups(raw: string): string[][] {
  return raw
    .split('\n')
    .map(parseCsvList)
    .filter((g) => g.length >= 2);
}

function formatCell(val: unknown): string {
  if (val === null || val === undefined) return '—';
  if (typeof val === 'string' || typeof val === 'number' || typeof val === 'boolean') return String(val);
  return JSON.stringify(val);
}

export function SurvivorshipEditor(): React.JSX.Element {
  const { client } = useEngine();
  const [config, setConfig] = useState<SurvivorshipConfigPayload>(DEFAULT_CONFIG);
  const [sourcePriorityText, setSourcePriorityText] = useState('');
  const [fdGroupsText, setFdGroupsText] = useState('');
  const [availableColumns, setAvailableColumns] = useState<string[]>([]);
  const [availableSources, setAvailableSources] = useState<string[]>([]);
  const [preview, setPreview] = useState<SurvivorshipPreviewItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);

  const loadSeqRef = useRef(0);
  const saveSeqRef = useRef(0);

  const applyResponse = useCallback((data: SurvivorshipConfigResponse) => {
    setConfig(data.config);
    setSourcePriorityText(data.config.source_priority.join(', '));
    setFdGroupsText(data.config.fd_groups.map((g) => g.join(', ')).join('\n'));
    setAvailableColumns(data.available_columns);
    setAvailableSources(data.available_sources);
    setPreview(data.preview);
  }, []);

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    loadSeqRef.current += 1;
    saveSeqRef.current += 1;
    setConfig(DEFAULT_CONFIG);
    setSourcePriorityText('');
    setFdGroupsText('');
    setAvailableColumns([]);
    setAvailableSources([]);
    setPreview([]);
    setLoading(false);
    setSaving(false);
  });

  const loadConfig = useCallback(async () => {
    if (!client) return;
    const isProjectStale = captureGuard();
    const seq = ++loadSeqRef.current;
    const isStale = () => isProjectStale() || seq !== loadSeqRef.current;
    setLoading(true);
    try {
      const data = unwrap(await getSurvivorshipConfigApiV1OutputsSurvivorshipGet(
        undefined,
        { client }
      )) as unknown as SurvivorshipConfigResponse;
      if (isStale()) return;
      applyResponse(data);
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Failed to load survivorship rules', e);
    } finally {
      if (!isStale()) setLoading(false);
    }
  }, [applyResponse, captureGuard, client]);

  useEffect(() => {
    void loadConfig();
  }, [loadConfig, selectedProject]);

  const handleSave = useCallback(async () => {
    if (!client) return;
    const isProjectStale = captureGuard();
    const seq = ++saveSeqRef.current;
    const isStale = () => isProjectStale() || seq !== saveSeqRef.current;
    setSaving(true);
    const payload: SurvivorshipConfigPayload = {
      ...config,
      source_priority: parseCsvList(sourcePriorityText),
      fd_groups: parseFdGroups(fdGroupsText),
    };
    try {
      const data = unwrap(await updateSurvivorshipConfigApiV1OutputsSurvivorshipPut(
        payload,
        undefined,
        { client }
      )) as unknown as SurvivorshipConfigResponse;
      if (isStale()) return;
      applyResponse(data);
      showToast.success('Golden-record survivorship rules saved.');
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Failed to save survivorship rules', e);
    } finally {
      if (!isStale()) setSaving(false);
    }
  }, [applyResponse, captureGuard, client, config, fdGroupsText, sourcePriorityText]);

  const handleColumnStrategyChange = (col: string, nextVal: string | null) => {
    setConfig((prev) => {
      const nextMap = { ...prev.column_strategies };
      if (!nextVal || nextVal === '__default__') {
        delete nextMap[col];
      } else {
        nextMap[col] = nextVal as SurvivorshipStrategy;
      }
      return { ...prev, column_strategies: nextMap };
    });
  };

  const totalConflicts = preview.reduce((acc, item) => acc + item.conflict_count, 0);

  return (
    <Paper withBorder p="md" radius="md" data-testid="survivorship-editor">
      <Stack gap="md">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <ShieldCheck size={16} color="var(--mantine-color-blue-text)" aria-hidden="true" />
            <Title order={4} size="h5">Golden-Record Survivorship &amp; Conflict Audit</Title>
            <Badge
              size="xs"
              color={totalConflicts > 0 ? 'yellow' : 'teal'}
              leftSection={totalConflicts > 0
                ? <AlertTriangle
                  size={11}
                  aria-hidden="true"
                />
                : <CheckCircle2
                  size={11}
                  aria-hidden="true"
                />}
              data-testid="survivorship-conflict-badge"
            >
              {totalConflicts} conflict{totalConflicts === 1 ? '' : 's'} in preview
            </Badge>
          </Group>
          <Group gap="xs">
            <Button
              size="xs"
              variant="default"
              leftSection={<RefreshCw size={13} />}
              loading={loading}
              disabled={!client || loading}
              onClick={() => { void loadConfig(); }}
              data-testid="survivorship-refresh-btn"
            >
              Refresh Preview
            </Button>
            <Button
              size="xs"
              leftSection={<Save size={13} />}
              loading={saving}
              disabled={!client || saving}
              onClick={() => { void handleSave(); }}
              data-testid="survivorship-save-btn"
            >
              Save Rules
            </Button>
          </Group>
        </Group>

        <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="sm">
          <Select
            size="xs"
            label="Default Survivorship Strategy"
            data={STRATEGY_OPTIONS}
            value={config.default_strategy}
            onChange={(v) => {
              if (v) setConfig((prev) => ({ ...prev, default_strategy: v as SurvivorshipStrategy }));
            }}
            data-testid="survivorship-default-strategy"
          />
          <TextInput
            size="xs"
            label="Source Priority (highest first)"
            placeholder={availableSources.length > 0 ? availableSources.join(', ') : 'src_a, src_b'}
            value={sourcePriorityText}
            onChange={(e) => setSourcePriorityText(e.currentTarget.value)}
            data-testid="survivorship-source-priority"
          />
          <Stack gap={6} justify="flex-end">
            <Switch
              size="xs"
              label="Enable survivorship rules on export"
              checked={config.enabled}
              onChange={(e) => setConfig((prev) => ({ ...prev, enabled: e.currentTarget.checked }))}
              data-testid="survivorship-enabled-switch"
            />
            <Switch
              size="xs"
              label="Include conflict audit columns"
              checked={config.conflict_audit}
              onChange={(e) => setConfig((prev) => ({ ...prev, conflict_audit: e.currentTarget.checked }))}
              data-testid="survivorship-conflict-audit-switch"
            />
          </Stack>
        </SimpleGrid>

        <Textarea
          size="xs"
          autosize
          minRows={1}
          maxRows={3}
          label="Unary-FD Column Groups (one comma-separated group per line, e.g. postcode, city, region)"
          placeholder="postcode, city, region"
          value={fdGroupsText}
          onChange={(e) => setFdGroupsText(e.currentTarget.value)}
          data-testid="survivorship-fd-groups"
        />

        {availableColumns.length > 0 && (
          <Stack gap="xs">
            <Text size="xs" fw={600}>Per-Column Survivorship Overrides</Text>
            <Table striped withTableBorder fz="xs" data-testid="survivorship-column-table">
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Column</Table.Th>
                  <Table.Th>Strategy</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {availableColumns.map((col) => (
                  <Table.Tr key={col}>
                    <Table.Td ff="monospace">{col}</Table.Td>
                    <Table.Td>
                      <Select
                        size="xs"
                        aria-label={`Strategy for ${col}`}
                        data={[
                          {
                            value: '__default__',
                            label: `Inherit (${config.default_strategy})`
                          },
                          ...STRATEGY_OPTIONS
                        ]}
                        value={config.column_strategies[col] ?? '__default__'}
                        onChange={(v) => handleColumnStrategyChange(col, v)}
                        data-testid={`survivorship-col-select-${col}`}
                      />
                    </Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Stack>
        )}

        <Stack gap="xs">
          <Text size="xs" fw={600}>Conflict-Resolution Preview</Text>
          {preview.length === 0 ? (
            <Text
              size="xs"
              c="dimmed"
            >No resolved clusters available yet. Run clustering to preview golden records and conflicts.</Text>
          ) : (
            <Table striped highlightOnHover withTableBorder fz="xs" data-testid="survivorship-preview-table">
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Cluster</Table.Th>
                  <Table.Th ta="right">Size</Table.Th>
                  <Table.Th>Golden Record</Table.Th>
                  <Table.Th>Conflicts</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {preview.map((item) => (
                  <Table.Tr key={item.cluster_id}>
                    <Table.Td ff="monospace">{item.cluster_id}</Table.Td>
                    <Table.Td ta="right" ff="monospace" className="tabular-nums">{item.cluster_size}</Table.Td>
                    <Table.Td ff="monospace">
                      {Object.entries(item.golden_record)
                        .map(([k, v]) => `${k}=${formatCell(v)}`)
                        .join(' · ') || '—'}
                    </Table.Td>
                    <Table.Td>
                      {item.conflict_count === 0 ? (
                        <Group gap={4}>
                          <CheckCircle2 size={13} color="var(--mantine-color-teal-text)" aria-hidden="true" />
                          <Text size="xs" c="dimmed">Clean</Text>
                        </Group>
                      ) : (
                        <Stack gap={2}>
                          <Group gap={4}>
                            <AlertTriangle size={13} color="var(--mantine-color-orange-text)" aria-hidden="true" />
                            <Badge size="xs" color="orange">
                              {item.conflict_count} resolved
                            </Badge>
                          </Group>
                          {item.conflicts.map((cf) => (
                            <Text key={cf.column} size="xs" ff="monospace" c="dimmed">
                              {cf.column}: {formatCell(cf.chosen)} ← [{cf.candidates.map(formatCell).join(', ')}] ({cf.strategy})
                            </Text>
                          ))}
                        </Stack>
                      )}
                    </Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          )}
        </Stack>
      </Stack>
    </Paper>
  );
}
