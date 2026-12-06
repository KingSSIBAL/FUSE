import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, Badge, Button, Group, Paper, SegmentedControl, Stack, Table, Text } from '@mantine/core';
import { Activity, AlertTriangle, CheckCircle2, History, RefreshCw } from 'lucide-react';
import { unwrap } from '@/api/client';
import { listTombstonesApiV1OutputsTombstonesGet } from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';

export interface ClusterTombstoneItem {
  id: number;
  old_cluster_id: string;
  new_cluster_id: string | null;
  event_type: 'merge' | 'split' | 'retire';
  batch_id: string;
  created_at: string;
}

export interface DriftFeatureScore {
  feature: string;
  weight: number;
}

export interface DriftTelemetrySummary {
  steps: number;
  e_value: number;
  wealth: number;
  log_wealth: number;
  alarm_threshold: number;
  accuracy: number;
  alarmed: boolean;
  online_em_m_hat: number | null;
  online_em_accepted: boolean | null;
  prior_shift_bits: number;
  top_drift_features: DriftFeatureScore[];
  updated_at: string | null;
}

export interface TombstonesResponse {
  items: ClusterTombstoneItem[];
  total: number;
  drift_telemetry: DriftTelemetrySummary | null;
}

type EventFilter = 'all' | 'merge' | 'split' | 'retire';

const EVENT_COLORS: Record<'merge' | 'split' | 'retire', 'blue' | 'orange' | 'grape'> = {
  merge: 'blue',
  split: 'orange',
  retire: 'grape',
};

export function DriftTombstonePanel({ refreshNonce = 0 }: { refreshNonce?: number | undefined }): React.JSX.Element {
  const { client } = useEngine();
  const [items, setItems] = useState<ClusterTombstoneItem[]>([]);
  const [total, setTotal] = useState(0);
  const [drift, setDrift] = useState<DriftTelemetrySummary | null>(null);
  const [eventFilter, setEventFilter] = useState<EventFilter>('all');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const seqRef = useRef(0);

  const { selectedProject, mountedRef, captureGuard } = useProjectGuard(() => {
    seqRef.current += 1;
    setItems([]);
    setTotal(0);
    setDrift(null);
    setEventFilter('all');
    setError(null);
    setLoading(false);
  });

  const loadLedger = useCallback(
    async (filter: EventFilter, signal?: AbortSignal) => {
      if (!client || !mountedRef.current) return;
      const isProjectStale = captureGuard();
      const seq = ++seqRef.current;
      const isStale = () => Boolean(signal?.aborted) || isProjectStale() || seqRef.current !== seq;
      setLoading(true);
      setError(null);
      try {
        const payload = unwrap(
          await listTombstonesApiV1OutputsTombstonesGet(
            filter === 'all' ? { limit: 100 } : { limit: 100, event_type: filter },
            { client, ...(signal ? { signal } : {}) },
          ),
        ) as unknown as TombstonesResponse;
        if (isStale()) return;
        setItems(Array.isArray(payload.items) ? payload.items : []);
        setTotal(typeof payload.total === 'number' ? payload.total : 0);
        setDrift(payload.drift_telemetry ?? null);
      } catch (e: unknown) {
        if (!isStale()) setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (!isStale()) setLoading(false);
      }
    },
    [captureGuard, client, mountedRef],
  );

  useEffect(() => {
    const ctrl = new AbortController();
    void loadLedger(eventFilter, ctrl.signal);
    return () => ctrl.abort();
  }, [eventFilter, loadLedger, refreshNonce, selectedProject]);

  return (
    <Stack gap="sm" data-testid="drift-tombstone-panel">
      {error && (
        <Alert color="orange" icon={<AlertTriangle size={16} aria-hidden="true" />} role="alert">
          Drift &amp; Tombstone Ledger Error: {error}
        </Alert>
      )}
      {drift && (
        <Alert
          variant="light"
          color={drift.alarmed ? 'orange' : 'blue'}
          icon={drift.alarmed
            ? <AlertTriangle
              size={16}
              aria-hidden="true"
              style={{ color: 'var(--mantine-color-orange-text)' }}
            />
            : <CheckCircle2
              size={16}
              aria-hidden="true"
              style={{ color: 'var(--mantine-color-teal-text)' }}
            />}
          title={drift.alarmed
            ? 'Sequential E-C2ST Drift Alarm Triggered'
            : 'Sequential E-C2ST Drift Monitor: Stationary'}
          data-testid="ec2st-drift-banner"
        >
          <Group gap="xs" wrap="wrap" mt={4}>
            <Badge variant="outline" size="xs" ff="monospace" color={drift.alarmed ? 'orange' : 'blue'}>
              log-wealth: {drift.log_wealth.toFixed(3)} (W={drift.wealth.toFixed(2)} / {drift.alarm_threshold.toFixed(1)})
            </Badge>
            <Badge variant="light" size="xs" ff="monospace" color="blue">
              E-C2ST acc: {(drift.accuracy * 100).toFixed(1)}% ({drift.steps} step{drift.steps === 1 ? '' : 's'})
            </Badge>
            {drift.online_em_accepted !== null && (
              <Badge
                variant="light"
                size="xs"
                ff="monospace"
                color={drift.online_em_accepted ? 'teal' : 'yellow'}
                leftSection={drift.online_em_accepted
                  ? <CheckCircle2
                    size={11}
                    aria-hidden="true"
                  />
                  : <AlertTriangle
                    size={11}
                    aria-hidden="true"
                  />}
                data-testid="online-em-gate-badge"
              >
                Online EM: {drift.online_em_accepted ? 'Accepted' : 'Shock-Gated'}
                {drift.online_em_m_hat !== null ? ` (m=${drift.online_em_m_hat.toFixed(3)})` : ''}
              </Badge>
            )}
            <Badge variant="outline" size="xs" ff="monospace" color="grape">
              Prior shift: {drift.prior_shift_bits >= 0 ? '+' : ''}{drift.prior_shift_bits.toFixed(2)} bits
            </Badge>
            {drift.top_drift_features.map((f) => (
              <Badge key={f.feature} variant="dot" size="xs" ff="monospace">
                {f.feature} ({f.weight.toFixed(2)})
              </Badge>
            ))}
          </Group>
        </Alert>
      )}
      <Paper withBorder p="sm" radius="md">
        <Group justify="space-between" wrap="wrap" gap="xs" mb="xs">
          <Group gap="xs">
            <History size={15} aria-hidden="true" style={{ color: 'var(--mantine-color-blue-text)' }} />
            <Text size="xs" fw={600}>Cluster Lineage Tombstones ({total.toLocaleString()})</Text>
            {!drift && (
              <Badge size="xs" variant="light" color="blue" leftSection={<Activity size={11} aria-hidden="true" />}>
                No drift telemetry yet
              </Badge>
            )}
          </Group>
          <Group gap="xs">
            <SegmentedControl
              size="xs"
              aria-label="Filter tombstone event type"
              value={eventFilter}
              onChange={(v) => setEventFilter(v as EventFilter)}
              data={[
                { value: 'all', label: 'All' },
                { value: 'merge', label: 'Merge' },
                { value: 'split', label: 'Split' },
                { value: 'retire', label: 'Retire' },
              ]}
            />
            <Button
              size="compact-xs"
              variant="default"
              loading={loading}
              leftSection={<RefreshCw
                size={12}
                aria-hidden="true"
              />}
              onClick={() => {
                void loadLedger(eventFilter);
              }}
            >
              Refresh
            </Button>
          </Group>
        </Group>
        {items.length === 0 ? (
          <Text size="xs" c="dimmed" data-testid="tombstones-empty">
            No cluster merge, split, or retirement tombstones recorded yet.
          </Text>
        ) : (
          <Table striped highlightOnHover withTableBorder fz="xs" data-testid="tombstones-ledger-table">
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Old Cluster ID</Table.Th>
                <Table.Th>New Cluster ID</Table.Th>
                <Table.Th>Event</Table.Th>
                <Table.Th>Batch</Table.Th>
                <Table.Th>Recorded</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {items.map((row) => (
                <Table.Tr key={row.id}>
                  <Table.Td ff="monospace">{row.old_cluster_id}</Table.Td>
                  <Table.Td ff="monospace">{row.new_cluster_id ?? '—'}</Table.Td>
                  <Table.Td>
                    <Badge size="xs" variant="light" color={EVENT_COLORS[row.event_type]}>
                      {row.event_type}
                    </Badge>
                  </Table.Td>
                  <Table.Td ff="monospace">{row.batch_id}</Table.Td>
                  <Table.Td ff="monospace">{row.created_at}</Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        )}
      </Paper>
    </Stack>
  );
}
