import React from 'react';
import { ActionIcon, Badge, Card, Group, NativeSelect, Progress, Stack, Table } from '@mantine/core';
import { AlertTriangle, ArrowDown, ArrowUp, ArrowUpDown, ChevronDown, ChevronRight } from 'lucide-react';
import { LazyColumnProfileChart } from '@/features/ingest/ExploratoryCharts';
import {
  PROFILE_HEADERS,
  SEMANTIC_TYPES,
  type ColumnProfileData,
  type SortField,
} from './profileMappers';

export interface ProfileTableProps {
  sorted: ColumnProfileData[];
  activeSource: string;
  sortField: SortField;
  sortDir: 'asc' | 'desc';
  expanded: ReadonlySet<string>;
  onToggleSort: (field: SortField) => void;
  onToggleExpand: (key: string) => void;
  onSemanticChange: (col: string, next: string) => void;
}

export function ProfileTable({
  sorted,
  activeSource,
  sortField,
  sortDir,
  expanded,
  onToggleSort,
  onToggleExpand,
  onSemanticChange,
}: ProfileTableProps): React.JSX.Element {
  return (
    <Card withBorder padding={0} radius="md" className="overflow-x-auto">
      <Table highlightOnHover verticalSpacing="xs">
        <Table.Thead>
          <Table.Tr>
            <Table.Th className="w-8">
              <span className="sr-only">Expand row</span>
            </Table.Th>
            {PROFILE_HEADERS.map((h) => (
              <Table.Th
                key={h.field}
                aria-sort={sortField !== h.field ? 'none' : sortDir === 'asc' ? 'ascending' : 'descending'}
                className={h.right ? 'text-right' : ''}
              >
                <button
                  type="button"
                  onClick={() => onToggleSort(h.field)}
                  className={
                    'inline-flex items-center gap-1 min-h-[28px] min-w-[28px] px-1 rounded text-xs font-semibold ' +
                    'focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 ' +
                    'focus-visible:outline-primary'
                  }
                >
                  <span>{h.label}</span>
                  {sortField !== h.field ? (
                    <ArrowUpDown className="w-3 h-3" />
                  ) : sortDir === 'asc' ? (
                    <ArrowUp className="w-3 h-3 text-primary" />
                  ) : (
                    <ArrowDown className="w-3 h-3 text-primary" />
                  )}
                </button>
              </Table.Th>
            ))}
            <Table.Th className="text-xs font-semibold">Top Value</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {sorted.length > 0 ? (
            sorted.map((p) => {
              const key = `${p.sourceDataset}_${p.columnName}`;
              const isExp = expanded.has(key);
              const comp = Math.max(0, 100 - p.nullPercentage);
              const top = p.topValues[0];
              const sem = p.semanticType || 'unknown';
              const opts = SEMANTIC_TYPES.includes(sem as (typeof SEMANTIC_TYPES)[number])
                ? [...SEMANTIC_TYPES]
                : [sem, ...SEMANTIC_TYPES];
              return (
                <React.Fragment key={key}>
                  <Table.Tr>
                    <Table.Td>
                      <ActionIcon
                        variant="subtle"
                        size="sm"
                        aria-expanded={isExp}
                        aria-label={`Toggle details for ${p.columnName}`}
                        onClick={() => onToggleExpand(key)}
                      >
                        {isExp ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                      </ActionIcon>
                    </Table.Td>
                    <Table.Td className="font-mono text-xs font-semibold">{p.columnName}</Table.Td>
                    <Table.Td>
                      <Badge variant="outline" size="xs">
                        {p.inferredType}
                      </Badge>
                    </Table.Td>
                    <Table.Td>
                      <NativeSelect
                        size="xs"
                        aria-label={`Semantic type for ${p.columnName}`}
                        value={sem}
                        data={opts}
                        onChange={(e) => onSemanticChange(p.columnName, e.currentTarget.value)}
                      />
                    </Table.Td>
                    <Table.Td>
                      <Group gap="xs" wrap="nowrap">
                        <Progress
                          aria-label={`Completeness for ${p.columnName}: ${comp.toFixed(1)}%`}
                          value={comp}
                          size="sm"
                          color={comp > 90 ? 'teal' : comp > 70 ? 'orange' : 'red'}
                          className="flex-1 min-w-[70px]"
                        />
                        <span className="font-mono text-xs tabular-nums">{comp.toFixed(1)}%</span>
                      </Group>
                    </Table.Td>
                    <Table.Td className="text-right font-mono text-xs tabular-nums">
                      {p.distinctCount.toLocaleString()} ({(p.distinctRatio * 100).toFixed(1)}%)
                    </Table.Td>
                    <Table.Td className="font-mono text-xs truncate max-w-[180px]">
                      {top
                        ? `${top.value || '<empty>'} (${(p.totalCount > 0 ? (top.count / p.totalCount) * 100 : 0).toFixed(1)}%)`
                        : '—'}
                    </Table.Td>
                  </Table.Tr>
                  {isExp && (
                    <Table.Tr>
                      <Table.Td colSpan={7} className="bg-muted/30 text-xs font-mono">
                        <Stack gap="xs">
                          <Group gap="md" wrap="wrap">
                            <span>
                              Total: <strong>{p.totalCount.toLocaleString()}</strong>
                            </span>
                            <span>
                              Nulls: <strong>{p.nullCount.toLocaleString()}</strong>
                            </span>
                            {p.avgLength !== undefined && (
                              <span>
                                Avg Len: <strong>{p.avgLength.toFixed(1)}</strong>
                              </span>
                            )}
                            {(p.minValue !== undefined || p.maxValue !== undefined) && (
                              <span>
                                Bounds:{' '}
                                <strong>
                                  [{p.minValue ?? '—'}..{p.maxValue ?? '—'}]
                                </strong>
                              </span>
                            )}
                            {((p.patterns?.length ?? 0) > 0 || p.formatMaskPattern) && (
                              <span>
                                Patterns:{' '}
                                <strong>{p.patterns?.length ? p.patterns.join(', ') : p.formatMaskPattern}</strong>
                              </span>
                            )}
                            {(p.placeholderCount ?? 0) > 0 && (
                              <span className="inline-flex items-center gap-1 text-stale">
                                <AlertTriangle className="w-3.5 h-3.5" />
                                Junk: {p.placeholderCount}
                              </span>
                            )}
                            {(p.mixedScriptCount ?? 0) > 0 && (
                              <span className="inline-flex items-center gap-1 text-stale">
                                <AlertTriangle className="w-3.5 h-3.5" />
                                Confusables: {p.mixedScriptCount}
                              </span>
                            )}
                          </Group>
                          <LazyColumnProfileChart sourceName={activeSource} columnName={p.columnName} />
                        </Stack>
                      </Table.Td>
                    </Table.Tr>
                  )}
                </React.Fragment>
              );
            })
          ) : (
            <Table.Tr>
              <Table.Td colSpan={7} className="text-center text-xs text-muted-foreground py-6">
                No columns match filter
              </Table.Td>
            </Table.Tr>
          )}
        </Table.Tbody>
      </Table>
    </Card>
  );
}
