import React, { useState, useEffect, useContext, useRef } from 'react';
import { Button, Checkbox, Group, Modal, NativeSelect, SimpleGrid, Stack, TextInput } from '@mantine/core';
import { QueryClientContext } from '@tanstack/react-query';
import { open as openDialog } from '@tauri-apps/plugin-dialog';
import { FolderOpen } from 'lucide-react';
import { unwrap, type ApiClient } from '@/api/client';
import {
  importLabelsApiV1ReviewLabelsImportPost,
  previewSourcePostApiV1SourcesPreviewPost,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { showToast } from '@/lib/toast';

export function PairwiseLabelImportModal({
  open, onClose, client, onSuccess, defaultKind = 'imported', roundId,
}: {
  open: boolean; onClose: () => void; client: ApiClient | null; onSuccess?: (() => void) | undefined;
  defaultKind?: 'imported' | 'holdout' | undefined; roundId?: string | null | undefined;
}): React.JSX.Element {
  const qc = useContext(QueryClientContext);
  const [filePath, setFilePath] = useState(''), [fileCols, setFileCols] = useState<string[]>([]);
  const [uidL, setUidL] = useState('unique_id_l'),
    [uidR, setUidR] = useState('unique_id_r'),
    [scoreCol, setScoreCol] = useState('clerical_match_score');
  const [targetKind, setTargetKind] = useState<'imported' | 'holdout'>(defaultKind);
  const [labelSetName, setLabelSetName] = useState('imported_labels');
  const [posOnly, setPosOnly] = useState(false), [busy, setBusy] = useState(false);
  const filePathRef = useRef('');
  const inspectSeqRef = useRef(0);
  const importSeqRef = useRef(0);
  const importingRef = useRef(false);

  const { captureGuard } = useProjectGuard(() => {
    filePathRef.current = '';
    inspectSeqRef.current += 1;
    importSeqRef.current += 1;
    importingRef.current = false;
    setFilePath('');
    setFileCols([]);
    setUidL('unique_id_l');
    setUidR('unique_id_r');
    setScoreCol('clerical_match_score');
    setTargetKind('imported');
    setLabelSetName('imported_labels');
    setPosOnly(false);
    setBusy(false);
  });

  useEffect(() => () => {
    inspectSeqRef.current += 1;
    importSeqRef.current += 1;
    importingRef.current = false;
  }, []);

  useEffect(() => { if (open) setTargetKind(defaultKind); }, [open, defaultKind]);

  const updatePath = (next: string) => {
    filePathRef.current = next;
    inspectSeqRef.current += 1;
    setFilePath(next);
    setFileCols([]);
  };

  const inspectFile = async () => {
    const trimmed = filePath.trim();
    if (!client || !trimmed) return;
    const isProjectStale = captureGuard();
    const seq = ++inspectSeqRef.current;
    const isStale = () => isProjectStale() || inspectSeqRef.current !== seq || filePathRef.current.trim() !== trimmed;
    try {
      const r = unwrap(await previewSourcePostApiV1SourcesPreviewPost({ file_path: trimmed, limit: 5 }, { client }));
      if (isStale()) return;
      const cols = Array.isArray(r.columns) ? r.columns : []; setFileCols(cols);
      if (cols.length >= 2) {
        const pick = (cand: string, fb: string) => cols.find((c) => c.toLowerCase() === cand) ?? fb;
        setUidL(pick('unique_id_l', cols[0] ?? 'unique_id_l'));
        setUidR(pick('unique_id_r', cols[1] ?? 'unique_id_r'));
        const sc = cols.find((c) => c.toLowerCase() === 'clerical_match_score');
        if (sc) setScoreCol(sc); else if (cols[2]) setScoreCol(cols[2]);
      }
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Could not read file columns', e);
    }
  };

  const importLabels = async () => {
    const trimmed = filePath.trim();
    if (!client || !trimmed || importingRef.current) return;
    const isProjectStale = captureGuard();
    const seq = ++importSeqRef.current;
    const isStale = () => isProjectStale() || importSeqRef.current !== seq;
    importingRef.current = true;
    setBusy(true);
    try {
      const r = unwrap(
        await importLabelsApiV1ReviewLabelsImportPost(
          {
            file_path: trimmed,
            uid_l_col: uidL.trim() || 'unique_id_l',
            uid_r_col: uidR.trim() || 'unique_id_r',
            score_col: posOnly ? null : scoreCol.trim() || 'clerical_match_score',
            positive_only: posOnly,
            label_set_name: targetKind === 'holdout' &&
              labelSetName.trim() === 'imported_labels'
              ? 'Holdout Measuring Set'
              : (labelSetName.trim() ||
                'imported_labels'),
            ...(targetKind === 'holdout'
              ? {
                kind: 'holdout' as const,
                ...(roundId
                  ? { round_id: roundId }
                  : {})
              }
              : {}),
          },
          { client },
        ),
      );
      if (isStale()) return;
      for (const k of [
        queryKeys.review.all,
        queryKeys.dashboard.all,
        queryKeys.charts.all,
        queryKeys.training.all
      ])
        void qc?.invalidateQueries({ queryKey: k });
      const impCnt = typeof r.imported_count === 'number' ? r.imported_count : 0;
      const msg = typeof r.positive_count === 'number' && typeof r.negative_count === 'number'
        ? `Imported ${String(impCnt)} labels (${String(r.positive_count)} positive, ${String(r.negative_count)} negative).`
        : `Imported ${String(impCnt)} clerical label(s).`;
      showToast.success(msg);
      onClose();
      onSuccess?.();
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Labels import failed', e);
    } finally {
      if (!isStale()) {
        importingRef.current = false;
        setBusy(false);
      }
    }
  };

  const colField = (lbl: string, v: string, fn: (x: string) => void, dis = false) => {
    if (fileCols.length === 0)
      return <TextInput
        size="xs"
        label={lbl}
        aria-label={lbl}
        value={v}
        disabled={dis}
        onChange={(e) => fn(e.currentTarget.value)}
      />;
    const opts = v && !fileCols.includes(v) ? [v, ...fileCols] : fileCols;
    return <NativeSelect
      size="xs"
      label={lbl}
      aria-label={lbl}
      data={opts}
      value={v}
      disabled={dis}
      onChange={(e) => fn(e.currentTarget.value)}
    />;
  };

  return (
    <Modal
      opened={open}
      onClose={onClose}
      title={targetKind === 'holdout'
        ? 'Import Holdout Worksheet Annotations'
        : 'Import External Pairwise Labels'}
      size="lg"
      withinPortal={false}
      transitionProps={{ duration: 0 }}
    >
      <Stack gap="sm">
        <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="xs">
          <NativeSelect
            size="xs"
            label="Target Label Dataset"
            aria-label="Target label dataset"
            data-testid="import-target-kind-select"
            data={[
              {
                value: 'imported',
                label: 'Training / External Pairwise Labels'
              },
              {
                value: 'holdout',
                label: 'Holdout Dataset (Quarantined from Training)'
              }
            ]}
            value={targetKind}
            onChange={(e) => setTargetKind(e.currentTarget.value === 'holdout'
              ? 'holdout'
              : 'imported')}
          />
          <TextInput
            size="xs"
            label="Label Set Name"
            aria-label="Import label set name"
            data-testid="import-label-set-name-input"
            value={labelSetName}
            onChange={(e) => setLabelSetName(e.currentTarget.value)}
          />
        </SimpleGrid>
        <Group align="flex-end" gap="xs">
          <TextInput
            style={{ flex: 1 }}
            size="xs"
            label="Pairwise labels file path"
            aria-label="Pairwise labels file path"
            data-testid="import-file-path-input"
            value={filePath}
            onChange={(e) => updatePath(e.currentTarget.value)}
          />
          <Button
            size="xs"
            variant="default"
            leftSection={<FolderOpen size={13} />}
            onClick={() => {
              const isProjectStale = captureGuard();
              void openDialog({
                multiple: false,
                filters: [{
                  name: 'Datasets',
                  extensions: [
                    'csv',
                    'parquet',
                    'xlsx',
                    'tsv'
                  ]
                }]
              })
                .then((p) => {
                  if (isProjectStale()) return;
                  if (typeof p === 'string' && p.trim()) updatePath(p.trim());
                })
                .catch(() => { });
            }}
          >
            Browse
          </Button>
          <Button size="xs" variant="default" onClick={() => { void inspectFile(); }}>Detect Columns</Button>
        </Group>
        <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="xs">
          {colField('Left ID Column', uidL, setUidL)}
          {colField('Right ID Column', uidR, setUidR)}
          {colField('Match Score Column', scoreCol, setScoreCol, posOnly)}
        </SimpleGrid>
        <Checkbox
          size="xs"
          aria-label="Positive-only pairs"
          checked={posOnly}
          onChange={(e) => setPosOnly(e.currentTarget.checked)}
          label="Positive-only pairs"
        />
        <Group justify="flex-end" gap="xs">
          <Button size="xs" variant="subtle" onClick={onClose}>Cancel</Button>
          <Button
            size="xs"
            data-testid="submit-import-labels-btn"
            loading={busy}
            disabled={!filePath.trim() ||
              busy}
            onClick={() => {
              void importLabels();
            }}
          >Import Labels</Button>
        </Group>
      </Stack>
    </Modal>
  );
}
