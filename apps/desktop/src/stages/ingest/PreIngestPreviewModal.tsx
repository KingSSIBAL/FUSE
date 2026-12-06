import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Alert, Badge, Button, Group, Loader, Modal, NativeSelect, Stack, Table, Text, TextInput } from '@mantine/core';
import { AlertTriangle, FileText, RefreshCw } from 'lucide-react';
import { useEngine } from '@/context/EngineContext';
import { unwrap } from '@/api/client';
import { previewSourcePostApiV1SourcesPreviewPost } from '@/api/generated/endpoints';
import type { SourcePreviewResponse } from '@/api/generated/model';
import { parseProblemError, showToast } from '@/lib/toast';

export interface StagedIngestItem {
  id: string;
  name: string;
  path: string;
  format: 'csv' | 'tsv' | 'parquet' | 'xlsx';
  sizeBytes: number;
  rowCount?: number | undefined;
}

export interface ConfirmedIngestItem {
  item: StagedIngestItem;
  uniqueIdCol: string;
  truthCol: string | null;
}

interface PreIngestPreviewModalProps {
  opened: boolean;
  items: StagedIngestItem[];
  defaultUniqueIdCol: string;
  defaultTruthCol: string;
  onConfirm: (confirmed: ConfirmedIngestItem[]) => void;
  onCancel: () => void;
}

interface DraftFileState {
  name: string;
  uniqueIdCol: string;
  truthCol: string;
  uidTouched: boolean;
  truthTouched: boolean;
  status: 'loading' | 'ready' | 'error';
  preview?: SourcePreviewResponse | undefined;
  error?: unknown;
}

const IDENTIFIER_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

function resolveDefaultUniqueId(columns: string[], preferred: string): string {
  const trimmed = preferred.trim();
  if (trimmed === '__row') return '__row';
  if (trimmed && columns.includes(trimmed)) return trimmed;
  if (columns.includes('id')) return 'id';
  if (columns.includes('unique_id')) return 'unique_id';
  return '__row';
}

function resolveDefaultTruthCol(columns: string[], preferred: string): string {
  const trimmed = preferred.trim();
  return trimmed && columns.includes(trimmed) ? trimmed : '';
}

const formatCell = (val: unknown): React.ReactNode => {
  if (val === null || val === undefined) return <Text span size="xs" c="dimmed" fs="italic">null</Text>;
  if (typeof val === 'string' || typeof val === 'number' || typeof val === 'boolean') return String(val);
  return JSON.stringify(val);
};

export function PreIngestPreviewModal({
  opened,
  items,
  defaultUniqueIdCol,
  defaultTruthCol,
  onConfirm,
  onCancel,
}: PreIngestPreviewModalProps): React.JSX.Element {
  const { client } = useEngine();
  const [activeIndex, setActiveIndex] = useState(0);
  const [drafts, setDrafts] = useState<Record<string, DraftFileState>>({});
  const fetchGenRef = useRef(0);
  const mountedRef = useRef(true);
  const defaultsRef = useRef({ uniqueIdCol: defaultUniqueIdCol, truthCol: defaultTruthCol });
  defaultsRef.current = { uniqueIdCol: defaultUniqueIdCol, truthCol: defaultTruthCol };

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const fetchPreview = useCallback(async (item: StagedIngestItem, gen: number) => {
    if (!client) {
      if (mountedRef.current && gen === fetchGenRef.current) {
        setDrafts((prev) => {
          const cur = prev[item.id];
          return cur
            ? {
              ...prev,
              [item.id]: {
                ...cur,
                status: 'error',
                error: new Error('Engine client is not connected.')
              }
            }
            : prev;
        });
      }
      return;
    }
    try {
      const res = unwrap(await previewSourcePostApiV1SourcesPreviewPost(
        {
          file_path: item.path,
          limit: 50
        },
        { client }
      ));
      if (!mountedRef.current || gen !== fetchGenRef.current) return;
      const cols = Array.isArray(res?.columns) ? res.columns : [];
      setDrafts((prev) => {
        const cur = prev[item.id];
        if (!cur) return prev;
        return {
          ...prev,
          [item.id]: {
            ...cur,
            status: 'ready',
            preview: res,
            error: undefined,
            uniqueIdCol: cur.uidTouched
              ? cur.uniqueIdCol
              : resolveDefaultUniqueId(
                cols,
                defaultsRef.current.uniqueIdCol
              ),
            truthCol: cur.truthTouched ? cur.truthCol : resolveDefaultTruthCol(cols, defaultsRef.current.truthCol),
          },
        };
      });
    } catch (err: unknown) {
      if (!mountedRef.current || gen !== fetchGenRef.current) return;
      setDrafts((prev) => {
        const cur = prev[item.id];
        return cur ? { ...prev, [item.id]: { ...cur, status: 'error', error: err } } : prev;
      });
      showToast.problem(`Failed to preview ${item.name}`, err);
    }
  }, [client]);

  useEffect(() => {
    const gen = ++fetchGenRef.current;
    if (!opened || items.length === 0) {
      setDrafts({});
      setActiveIndex(0);
      return;
    }
    const init: Record<string, DraftFileState> = {};
    for (const item of items) {
      init[item.id] = {
        name: item.name,
        uniqueIdCol: defaultsRef.current.uniqueIdCol.trim() || '__row',
        truthCol: defaultsRef.current.truthCol.trim(),
        uidTouched: false,
        truthTouched: false,
        status: 'loading',
      };
    }
    setDrafts(init);
    setActiveIndex(0);
    for (const item of items) {
      void fetchPreview(item, gen);
    }
  }, [opened, items, fetchPreview]);

  const safeIndex = activeIndex < items.length ? activeIndex : 0;
  const activeItem = items[safeIndex];
  const activeDraft = activeItem ? drafts[activeItem.id] : undefined;

  const nameErrors = useMemo(() => {
    const counts = new Map<string, number>();
    for (const item of items) {
      const trimmed = (drafts[item.id]?.name ?? item.name).trim().toLowerCase();
      if (trimmed) counts.set(trimmed, (counts.get(trimmed) ?? 0) + 1);
    }
    const errors: Record<string, string | undefined> = {};
    for (const item of items) {
      const raw = (drafts[item.id]?.name ?? item.name).trim();
      if (!raw) errors[item.id] = 'Source name is required.';
      else if (!IDENTIFIER_RE.test(raw))
        errors[item.id] = 'Use letters, numbers, and underscores starting with a letter or _.';
      else if ((counts.get(raw.toLowerCase()) ?? 0) > 1) errors[item.id] = 'Source names must be unique.';
    }
    return errors;
  }, [items, drafts]);

  const isAnyLoading = items.some((it) => !drafts[it.id] || drafts[it.id]?.status === 'loading');
  const hasPreviewErrors = items.some((it) => drafts[it.id]?.status === 'error');
  const hasInvalidNames = items.some((it) => Boolean(nameErrors[it.id]));

  const updateActiveDraft = (patch: Partial<DraftFileState>) => {
    if (!activeItem) return;
    setDrafts((prev) => {
      const cur = prev[activeItem.id];
      return cur ? { ...prev, [activeItem.id]: { ...cur, ...patch } } : prev;
    });
  };

  const handleRetry = () => {
    if (!activeItem) return;
    const gen = fetchGenRef.current;
    updateActiveDraft({ status: 'loading', error: undefined });
    void fetchPreview(activeItem, gen);
  };

  const handleConfirm = () => {
    if (isAnyLoading || hasPreviewErrors || hasInvalidNames) return;
    onConfirm(items.map((item) => {
      const d = drafts[item.id];
      const name = (d?.name ?? item.name).trim();
      const uniqueIdCol = (d?.uniqueIdCol ?? (defaultsRef.current.uniqueIdCol.trim() || '__row')).trim() || '__row';
      const rawTruth = (d?.truthCol ?? '').trim();
      return {
        item: { ...item, name },
        uniqueIdCol,
        truthCol: rawTruth || null,
      };
    }));
  };

  const previewCols = useMemo(() => activeDraft?.preview?.columns ?? [], [activeDraft?.preview?.columns]);
  const uidOptions = useMemo(() => {
    const seen = new Set<string>();
    const opts: Array<{ value: string; label: string }> = [];
    for (const col of previewCols) {
      if (col && col !== '__row' && !seen.has(col)) {
        seen.add(col);
        opts.push({ value: col, label: col });
      }
    }
    if (activeDraft?.uniqueIdCol && activeDraft.uniqueIdCol !== '__row' && !seen.has(activeDraft.uniqueIdCol)) {
      opts.unshift({ value: activeDraft.uniqueIdCol, label: activeDraft.uniqueIdCol });
    }
    opts.push({ value: '__row', label: 'Generate sequential IDs (__row)' });
    return opts;
  }, [previewCols, activeDraft?.uniqueIdCol]);

  const truthOptions = useMemo(() => {
    const seen = new Set<string>();
    const opts: Array<{ value: string; label: string }> = [{ value: '', label: 'None' }];
    for (const col of previewCols) {
      if (col && !seen.has(col)) {
        seen.add(col);
        opts.push({ value: col, label: col });
      }
    }
    if (activeDraft?.truthCol && !seen.has(activeDraft.truthCol)) {
      opts.push({ value: activeDraft.truthCol, label: activeDraft.truthCol });
    }
    return opts;
  }, [previewCols, activeDraft?.truthCol]);

  const parsedError = activeDraft?.status === 'error' ? parseProblemError(activeDraft.error) : null;

  return (
    <Modal
      opened={opened}
      onClose={onCancel}
      title="Preview & Confirm Source Import"
      size="xl"
      withinPortal={false}
      transitionProps={{ duration: 0 }}
      closeButtonProps={{ 'aria-label': 'Close source import preview modal' }}
    >
      <Stack gap="sm" data-testid="pre-ingest-preview-modal">
        {items.length > 1 && (
          <Group gap="xs" role="group" aria-label="Selected files to preview">
            {items.map((item, idx) => {
              const st = drafts[item.id]?.status;
              const isSelected = idx === safeIndex;
              return (
                <Button
                  key={item.id}
                  size="compact-xs"
                  variant={isSelected ? 'light' : 'default'}
                  aria-pressed={isSelected}
                  data-testid={`preview-file-tab-${String(idx)}`}
                  leftSection={<FileText className="w-3.5 h-3.5" />}
                  rightSection={st === 'error' ? <AlertTriangle className="w-3 h-3 text-destructive" /> : undefined}
                  onClick={() => setActiveIndex(idx)}
                >
                  {drafts[item.id]?.name || item.name}
                </Button>
              );
            })}
          </Group>
        )}

        {activeItem && activeDraft && (
          <Stack gap="sm">
            <Text size="xs" c="dimmed" truncate className="font-mono">
              {activeItem.path}
            </Text>

            <Group grow align="flex-start" gap="sm">
              <TextInput
                size="xs"
                label="Source Name"
                data-testid="preview-source-name-input"
                value={activeDraft.name}
                error={nameErrors[activeItem.id]}
                onChange={(e) => updateActiveDraft({ name: e.currentTarget.value })}
                className="font-mono"
              />
              <NativeSelect
                size="xs"
                label="Unique ID Column"
                data-testid="preview-unique-id-select"
                value={activeDraft.uniqueIdCol}
                data={uidOptions}
                onChange={(e) => updateActiveDraft({ uniqueIdCol: e.currentTarget.value, uidTouched: true })}
              />
              <NativeSelect
                size="xs"
                label="Ground-Truth Cluster Column (Optional)"
                data-testid="preview-truth-col-select"
                value={activeDraft.truthCol}
                data={truthOptions}
                onChange={(e) => updateActiveDraft({ truthCol: e.currentTarget.value, truthTouched: true })}
              />
            </Group>

            {activeDraft.status === 'loading' && (
              <Group gap="xs" py="md" justify="center" role="status">
                <Loader size="xs" />
                <Text size="xs" c="dimmed">Loading file preview...</Text>
              </Group>
            )}

            {activeDraft.status === 'error' && parsedError && (
              <Alert
                color="red"
                role="alert"
                data-testid="preview-error-alert"
                icon={<AlertTriangle className="w-4 h-4" />}
                title="Preview failed"
              >
                <Stack gap="xs">
                  <Text size="xs">{parsedError.summary}</Text>
                  {parsedError.remediation && (
                    <Text size="xs" c="dimmed">Remediation: {parsedError.remediation}</Text>
                  )}
                  <Group>
                    <Button
                      size="compact-xs"
                      variant="default"
                      leftSection={<RefreshCw className="w-3 h-3" />}
                      onClick={handleRetry}
                    >
                      Retry
                    </Button>
                  </Group>
                </Stack>
              </Alert>
            )}

            {activeDraft.status === 'ready' && activeDraft.preview && (
              <Stack gap="xs">
                <Group justify="space-between" align="center">
                  <Text size="xs" fw={600} data-testid="preview-summary">
                    {activeDraft.preview.total_rows.toLocaleString()} rows · {previewCols.length} columns · showing{' '}
                    {activeDraft.preview.rows.length} sample rows
                  </Text>
                  <Badge size="xs" variant="outline">{activeItem.format.toUpperCase()}</Badge>
                </Group>

                {previewCols.length > 0 && (
                  <Group gap={6} wrap="wrap" className="max-h-24 overflow-y-auto">
                    {previewCols.map((col) => (
                      <Badge key={col} size="xs" variant="light" className="font-mono normal-case">
                        {col}: {activeDraft.preview?.types?.[col] ?? 'VARCHAR'}
                      </Badge>
                    ))}
                  </Group>
                )}

                <div
                  // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
                  tabIndex={0}
                  role="region"
                  aria-label="Sample rows preview"
                  className="max-h-64 overflow-auto border border-border rounded-md focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary"
                >
                  <Table striped highlightOnHover withColumnBorders className="text-xs font-mono">
                    <Table.Thead>
                      <Table.Tr>
                        {previewCols.map((col) => (
                          <Table.Th key={col} className="whitespace-nowrap">{col}</Table.Th>
                        ))}
                      </Table.Tr>
                    </Table.Thead>
                    <Table.Tbody>
                      {activeDraft.preview.rows.length === 0 ? (
                        <Table.Tr>
                          <Table.Td colSpan={Math.max(1, previewCols.length)}>
                            <Text size="xs" c="dimmed" ta="center">No sample rows available.</Text>
                          </Table.Td>
                        </Table.Tr>
                      ) : (
                        activeDraft.preview.rows.slice(0, 50).map((row, rIdx) => (
                          <Table.Tr key={rIdx}>
                            {previewCols.map((col) => (
                              <Table.Td key={col} className="whitespace-nowrap max-w-48 truncate">
                                {formatCell(row[col])}
                              </Table.Td>
                            ))}
                          </Table.Tr>
                        ))
                      )}
                    </Table.Tbody>
                  </Table>
                </div>
              </Stack>
            )}
          </Stack>
        )}

        <Group justify="flex-end" gap="xs" mt="xs">
          <Button size="xs" variant="default" onClick={onCancel}>Cancel</Button>
          <Button
            size="xs"
            data-testid="confirm-ingest-btn"
            disabled={isAnyLoading ||
              hasPreviewErrors ||
              hasInvalidNames}
            onClick={handleConfirm}
          >
            Confirm &amp; Import
          </Button>
        </Group>
      </Stack>
    </Modal>
  );
}
