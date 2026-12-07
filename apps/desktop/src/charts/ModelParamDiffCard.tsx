import React, { useMemo, useRef } from 'react';
import { Alert, Badge, Card, Checkbox, Group, NativeSelect, Stack, Table, Text } from '@mantine/core';
import { useVirtualizer } from '@tanstack/react-virtual';
import { AlertCircle, GitCompare } from 'lucide-react';
import { formatProb, formatWeight } from '@/lib/format';

export interface PriorDiff {
  left?: number | null;
  right?: number | null;
  delta?: number | null;
}

export interface LevelDiff {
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

export interface ComparisonDiff {
  column: string;
  levels: LevelDiff[];
}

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
  changedOnly,
}: {
  comparisons: ComparisonDiff[];
  changedOnly: boolean;
}): React.JSX.Element {
  const scrollRef = useRef<HTMLDivElement>(null);
  const rows = useMemo(
    () =>
      comparisons.flatMap((c) =>
        c.levels.filter((lv) => !changedOnly || lv.changed).map((lv) => ({ column: c.column, ...lv })),
      ),
    [comparisons, changedOnly],
  );
  const isVirt = rows.length > 25;
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 34,
    overscan: 6,
    enabled: isVirt,
    initialRect: { width: 800, height: 320 },
  });

  if (rows.length === 0) {
    return (
      <Text size="xs" c="dimmed" py="sm">
        {changedOnly
          ? 'No m/u probability changes detected between these versions.'
          : 'No comparison parameter metadata available for these model versions.'}
      </Text>
    );
  }

  const renderDiffRow = (r: LevelDiff & { column: string }, idx: number) => (
    <Table.Tr key={`${r.column}-${r.label}-${String(idx)}`}>
      <Table.Td ff="monospace" fw={600}>
        {r.column}
      </Table.Td>
      <Table.Td>{r.label}</Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        {fmtParamProb(r.m_left)} → {fmtParamProb(r.m_right)}
      </Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        <Badge size="xs" variant="light" color={deltaBadgeColor(r.m_delta, 1e-12)} className="tabular-nums">
          {fmtParamDelta(r.m_delta)}
        </Badge>
      </Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        {fmtParamProb(r.u_left)} → {fmtParamProb(r.u_right)}
      </Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        <Badge size="xs" variant="light" color={deltaBadgeColor(r.u_delta, 1e-12)} className="tabular-nums">
          {fmtParamDelta(r.u_delta)}
        </Badge>
      </Table.Td>
      <Table.Td ta="right" ff="monospace" className="tabular-nums">
        {formatWeight(r.weight_delta, true)}
      </Table.Td>
    </Table.Tr>
  );

  const virtualItems = isVirt ? virtualizer.getVirtualItems() : [];
  const totalSize = isVirt ? virtualizer.getTotalSize() : 0;
  const topPad = virtualItems[0]?.start ?? 0;
  const bottomPad = Math.max(0, totalSize - (virtualItems[virtualItems.length - 1]?.end ?? 0));

  return (
    <div
      ref={scrollRef}
      // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
      tabIndex={0}
      role="region"
      aria-label="Model parameter differences"
      className="max-h-[360px] overflow-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset"
    >
      <Table striped withTableBorder fz="xs" aria-label="Model parameter differences">
        <Table.Thead className="sticky top-0 z-10 bg-background/95">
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
          {isVirt && virtualItems.length > 0 ? (
            <>
              {topPad > 0 && (
                <tr style={{ height: `${topPad}px` }} aria-hidden="true">
                  <td colSpan={7} />
                </tr>
              )}
              {virtualItems.map((v) => {
                const r = rows[v.index];
                return r ? renderDiffRow(r, v.index) : null;
              })}
              {bottomPad > 0 && (
                <tr style={{ height: `${bottomPad}px` }} aria-hidden="true">
                  <td colSpan={7} />
                </tr>
              )}
            </>
          ) : (
            (isVirt ? rows.slice(0, 30) : rows).map(renderDiffRow)
          )}
        </Table.Tbody>
      </Table>
    </div>
  );
}

export function ModelParamDiffCard({
  modelList,
  leftVer,
  rightVer,
  changedOnly,
  cmpError,
  metricDeltas,
  priorDiff,
  comparisons,
  onSelectLeft,
  onSelectRight,
  onChangedOnly,
}: {
  modelList: string[];
  leftVer: string;
  rightVer: string;
  changedOnly: boolean;
  cmpError: Error | null;
  metricDeltas: Array<[string, number]>;
  priorDiff: PriorDiff | undefined;
  comparisons: ComparisonDiff[];
  onSelectLeft: (v: string) => void;
  onSelectRight: (v: string) => void;
  onChangedOnly: (checked: boolean) => void;
}): React.JSX.Element {
  return (
    <Card withBorder radius="md" padding="md">
      <Stack gap="sm">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <GitCompare size={16} aria-hidden="true" />
            <Text fw={600} size="sm">
              Model Version Parameter Diffs
            </Text>
          </Group>
          {modelList.length > 0 && (
            <Group gap="xs" wrap="wrap">
              <NativeSelect
                size="xs"
                aria-label="Left model version"
                data={modelList}
                value={leftVer}
                onChange={(e) => onSelectLeft(e.currentTarget.value)}
              />
              <Text size="xs" c="dimmed">
                vs
              </Text>
              <NativeSelect
                size="xs"
                aria-label="Right model version"
                data={modelList}
                value={rightVer}
                onChange={(e) => onSelectRight(e.currentTarget.value)}
              />
              <Checkbox
                size="xs"
                label="Changed only"
                checked={changedOnly}
                onChange={(e) => onChangedOnly(e.currentTarget.checked)}
              />
            </Group>
          )}
        </Group>
        {cmpError ? (
          <Alert color="orange" icon={<AlertCircle size={14} />} role="alert">
            Failed to compare models: {cmpError.message}
          </Alert>
        ) : null}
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
                color={deltaBadgeColor(priorDiff.delta, 1e-12)}
                ff="monospace"
                className="tabular-nums"
              >
                Prior λ: {fmtPrior(priorDiff.left)} → {fmtPrior(priorDiff.right)} ({fmtSignedPrior(priorDiff.delta)})
              </Badge>
            )}
          </Group>
        )}
        {modelList.length === 0 ? (
          <Text size="xs" c="dimmed">
            Train at least one model version to inspect m/u parameter diffs.
          </Text>
        ) : (
          <ParamDiffTable comparisons={comparisons} changedOnly={changedOnly} />
        )}
      </Stack>
    </Card>
  );
}
