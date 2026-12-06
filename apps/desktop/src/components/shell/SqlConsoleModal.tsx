import React, { useMemo, useRef, useState } from 'react';
import type { ColumnDef } from '@tanstack/react-table';
import { ActionIcon, Alert, Badge, Button, Group, Modal, NativeSelect, Stack, Text } from '@mantine/core';
import { AlertTriangle, Play, Terminal, X } from 'lucide-react';
import { isApiError, type ApiError } from '@/api/client';
import { useExecuteQueryApiV1QueriesExecutePost } from '@/api/generated/endpoints';
import type { QueryExecuteResponse } from '@/api/generated/model';
import { DataGrid } from '@/components/common/DataGrid';
import { LazySqlCodeEditor } from '@/components/common/LazySqlCodeEditor';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useUIStore } from '@/state/useUIStore';

const DEFAULT_DUCKDB_SQL = "SELECT table_name, column_name, data_type FROM information_schema.columns WHERE table_schema = 'main' LIMIT 50";
const ROW_LIMITS = ['50', '100', '250', '500', '1000'];

export default function SqlConsoleModal(): React.JSX.Element | null {
  const isOpen = useUIStore((s) => s.activeModal === 'sql_console');
  const closeModal = useUIStore((s) => s.closeModal);
  const [sql, setSql] = useState(DEFAULT_DUCKDB_SQL);
  const [limit, setLimit] = useState(100);
  const [result, setResult] = useState<QueryExecuteResponse | null>(null);
  const [execError, setExecError] = useState<ApiError | Error | null>(null);

  const mutation = useExecuteQueryApiV1QueriesExecutePost<ApiError | Error>();
  const resetMutationRef = useRef(mutation.reset);
  resetMutationRef.current = mutation.reset;
  const reqSeqRef = useRef(0);
  const inFlightRef = useRef(false);

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    inFlightRef.current = false;
    reqSeqRef.current += 1;
    setResult(null);
    setExecError(null);
    resetMutationRef.current();
  });

  const handleRunQuery = (): void => {
    const trimmed = sql.trim();
    if (!trimmed || inFlightRef.current || mutation.isPending) return;
    inFlightRef.current = true;
    const seq = ++reqSeqRef.current;
    const isProjStale = captureGuard();
    const isStale = () => isProjStale() || reqSeqRef.current !== seq;
    setExecError(null);
    void mutation
      .mutateAsync({ data: { sql: trimmed, limit, offset: 0, timeout_s: 5 } })
      .then((res) => {
        if (isStale()) return;
        if (res.status === 200) {
          setResult(res.data);
        }
      })
      .catch((err: unknown) => {
        if (isStale()) return;
        setResult(null);
        setExecError(err instanceof Error ? err : new Error(String(err)));
      })
      .finally(() => {
        if (!isStale()) {
          inFlightRef.current = false;
        }
      });
  };

  const gridColumns = useMemo<Array<ColumnDef<Record<string, unknown>>>>(() => {
    const cols = result?.columns ?? [];
    return cols.map((colName) => ({
      id: colName,
      header: colName,
      accessorFn: (row) => row[colName],
      cell: (info) => {
        const val = info.getValue();
        if (val === null || val === undefined) return <span className="text-subtle italic">null</span>;
        if (typeof val === 'string' || typeof val === 'number' || typeof val === 'boolean' || typeof val === 'bigint') {
          return String(val);
        }
        return JSON.stringify(val);
      },
    }));
  }, [result?.columns]);

  if (!isOpen) return null;

  const apiErr = isApiError(execError) ? execError : null;
  const isReadOnlyViolation = apiErr?.status === 403 || apiErr?.problem?.code === 'SQL_READ_ONLY_VIOLATION';
  const errTitle = isReadOnlyViolation
    ? 'Read-Only SQL Guardrail (SQL_READ_ONLY_VIOLATION)'
    : (apiErr?.problem?.title || 'SQL Execution Error');
  const errDetail = apiErr?.problem?.detail || (execError ? execError.message.split('\nRemediation:')[0] : '');
  const remediation = apiErr?.remediation ?? apiErr?.problem?.remediation;

  return (
    <Modal
      opened={isOpen}
      onClose={closeModal}
      withCloseButton={false}
      title="Read-Only DuckDB SQL Console"
      styles={{ header: { display: 'none' } }}
      size="xl"
      centered
    >
      <Stack gap="sm">
        <Group justify="space-between" pb="xs" className="border-b border-border">
          <Group gap="xs">
            <Terminal className="w-4 h-4 text-primary" />
            <Text fw={700} size="sm">Read-Only DuckDB SQL Console</Text>
            <Badge size="xs" variant="outline">SELECT / EXPLAIN only</Badge>
          </Group>
          <ActionIcon variant="subtle" size="sm" onClick={closeModal} aria-label="Close SQL Console">
            <X className="w-4 h-4" />
          </ActionIcon>
        </Group>
        <Text size="xs" c="dimmed">
          Query in-memory workspace views (<code>src_*</code>, <code>norm_*</code>, <code>profile_*</code>,{' '}
          <code>tf_*</code>, <code>scored_pairs</code>, <code>clusters</code>, <code>clusters_v*</code>). Mutating
          statements and external file readers are blocked.
        </Text>
        <div className="flex flex-col gap-2">
          <LazySqlCodeEditor
            value={sql}
            onChange={setSql}
            onSubmit={handleRunQuery}
            ariaLabel="Read-only DuckDB SQL query"
            placeholder="SELECT * FROM src_default LIMIT 50"
          />
          <Group justify="space-between" wrap="wrap" gap="xs">
            <Group gap="xs">
              <NativeSelect
                size="xs"
                aria-label="SQL result row limit"
                value={String(limit)}
                data={ROW_LIMITS.map((v) => ({ value: v, label: `Limit ${v} rows` }))}
                onChange={(e) => setLimit(Number(e.currentTarget.value) || 100)}
              />
              <Text size="xs" c="dimmed" className="font-mono">Ctrl + Enter to run</Text>
            </Group>
            <Button
              size="xs"
              data-testid="run-sql-query-btn"
              leftSection={<Play className="w-3.5 h-3.5" />}
              loading={mutation.isPending}
              disabled={!sql.trim() || !selectedProject}
              onClick={handleRunQuery}
            >
              Execute Query
            </Button>
          </Group>
        </div>

        {execError && (
          <Alert
            color="red"
            role="alert"
            data-testid="sql-console-error-alert"
            icon={<AlertTriangle className="w-4 h-4" />}
            title={errTitle}
          >
            <Stack gap={4}>
              <Text size="xs">{errDetail}</Text>
              {remediation && (
                <Text size="xs" fw={600}>
                  Remediation: {remediation}
                </Text>
              )}
            </Stack>
          </Alert>
        )}

        {result && (
          <Stack gap="xs">
            <Group justify="space-between" data-testid="sql-console-meta">
              <Group gap="xs">
                <Badge size="xs" color="teal" variant="light">
                  {result.row_count.toLocaleString()} {result.row_count === 1 ? 'row' : 'rows'}
                </Badge>
                <Badge size="xs" variant="outline">
                  {result.columns.length} {result.columns.length === 1 ? 'column' : 'columns'}
                </Badge>
              </Group>
              <Text size="xs" c="dimmed" className="font-mono">
                {result.duration_ms.toFixed(1)} ms
              </Text>
            </Group>
            <DataGrid
              data={result.rows}
              columns={gridColumns}
              totalRows={result.rows.length}
              pageSize={50}
              emptyMessage="Query executed successfully and returned 0 rows."
            />
          </Stack>
        )}
      </Stack>
    </Modal>
  );
}
