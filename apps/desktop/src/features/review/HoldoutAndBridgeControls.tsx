import React, { useContext, useEffect, useRef, useState } from 'react';
import { Badge, Button, Group, NativeSelect, Paper, Text, Tooltip } from '@mantine/core';
import { QueryClientContext } from '@tanstack/react-query';
import { isTauri } from '@tauri-apps/api/core';
import { save } from '@tauri-apps/plugin-dialog';
import {
  ArrowLeft,
  CheckCircle2,
  Download,
  FileUp,
  FlaskConical,
  GitMerge,
  PlusCircle,
  ShieldAlert,
  X
} from 'lucide-react';
import { unwrap, waitForJob } from '@/api/client';
import {
  exportRoundWorksheetApiV1ReviewRoundsRoundIdExportWorksheetPost,
  holdoutSampleApiV1ReviewHoldoutSamplePost,
  listBridgeItemsApiV1OutputsBridgesGet,
  resolveBridgeApiV1OutputsBridgesBridgeIdResolvePost,
  updateRoundCursorApiV1ReviewRoundsRoundIdCursorPut,
} from '@/api/generated/endpoints';
import type {
  BridgeItemResponse,
  BridgeResolveRequest,
  HoldoutSampleRequest,
  WorksheetExportRequest,
} from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { syncActiveModelMetadata } from '@/hooks/useJobEventSync';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';

type RawBridgeItem = Omit<BridgeItemResponse, 'candidate_cluster_ids' | 'match_weights' | 'created_at'> & {
  candidate_cluster_ids?: string[];
  match_weights?: Record<string, number>;
  created_at?: string;
};
interface BridgeCandidateOption {
  id: string;
  matchWeight?: number | undefined;
}

export function HoldoutSampleButton({
  onHoldoutReady,
  onError,
  disabled = false,
  forceResample = false,
}: {
  onHoldoutReady: (roundId?: string | null) => void;
  onError?: ((msg: string) => void) | undefined;
  disabled?: boolean | undefined;
  forceResample?: boolean | undefined;
}): React.JSX.Element {
  const { client } = useEngine(), qc = useContext(QueryClientContext);
  const [busy, setBusy] = useState(false);
  const [bandSize, setBandSize] = useState<'50' | '100' | '250'>('250');
  const busyRef = useRef(false);
  const { mountedRef, seqRef } = useProjectGuard(() => { busyRef.current = false; setBusy(false); });

  const nPerBand = Number(bandSize) || 250;
  const handleGenerate = async () => {
    if (!client || !mountedRef.current || busyRef.current) return;
    const seq = ++seqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current ||
      seq !== seqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject;
    busyRef.current = true;
    setBusy(true);
    let jobId: string | null = null;
    try {
      const body: HoldoutSampleRequest = {
        n_per_band: nPerBand,
        cutpoints: [
          -4.0,
          0.0,
          4.0
        ],
        ...(forceResample
          ? { force_resample: true }
          : {})
      };
      const res = unwrap(await holdoutSampleApiV1ReviewHoldoutSamplePost(body, { client }));
      if (isStale()) return;
      if (res.status === 'queued' && res.job_id) {
        jobId = res.job_id;
        useJobStore.getState().selectJob(jobId);
        useJobProgressStore.getState().updateProgress({ jobId, progress: 0, status: 'queued' });
        await waitForJob(client, jobId, isStale);
        if (isStale()) return;
        useJobProgressStore.getState().updateProgress({ jobId, progress: 1, status: 'done' });
        await syncActiveModelMetadata(client, isStale);
        if (isStale()) return;
      }
      for (const k of [
        queryKeys.review.all,
        queryKeys.dashboard.all,
        queryKeys.charts.all,
        queryKeys.training.all,
        queryKeys.predict.all
      ])
        void qc?.invalidateQueries({ queryKey: k });
      showToast.success(res.message || 'Holdout 4-band measuring dataset ready.');
      onHoldoutReady(res.round_id ?? res.round?.id ?? null);
    } catch (e: unknown) {
      if (isStale()) return;
      const msg = e instanceof Error ? e.message : String(e);
      if (jobId) {
        const st = (e as { status?: string } | null)?.status;
        useJobProgressStore.getState().updateProgress({
          jobId,
          progress: 0,
          status: st === 'cancelled' ||
            st === 'interrupted'
            ? st
            : 'failed'
        });
      }
      showToast.problem('Failed to generate holdout dataset', e);
      onError?.(msg);
    } finally {
      if (seq === seqRef.current &&
        useUIStore.getState().currentProjectId === reqProject) {
        busyRef.current = false;
        if (mountedRef.current)
          setBusy(false);
      }
    }
  };

  return (
    <Group gap={4} wrap="nowrap">
      <NativeSelect
        size="xs"
        aria-label="Holdout sample size per band"
        data-testid="holdout-size-select"
        disabled={busy ||
          disabled}
        data={[
          {
            value: '50',
            label: 'Quick (4×50 = 200)'
          },
          {
            value: '100',
            label: 'Standard (4×100 = 400)'
          },
          {
            value: '250',
            label: 'Full (4×250 = 1,000)'
          }
        ]}
        value={bandSize}
        onChange={(e) => {
          const v = e.currentTarget.value;
          setBandSize(v === '50' ||
            v === '100'
            ? v
            : '250');
        }}
      />
      <Tooltip label={`Sample up to ${(nPerBand * 4).toLocaleString('en-US')} stratified pairs across 4 EM match-weight bands (${nPerBand.toLocaleString('en-US')}/band), quarantined from model training`}>
        <Button
          size="xs"
          variant="light"
          color="grape"
          data-testid="generate-holdout-btn"
          loading={busy}
          disabled={busy ||
            disabled}
          leftSection={<FlaskConical size={14} />}
          onClick={() => {
            void handleGenerate();
          }}
        >
          {forceResample ? 'Resample Holdout Dataset (4-band)' : 'Generate Holdout Dataset (4-band)'}
        </Button>
      </Tooltip>
    </Group>
  );
}

export function HoldoutWorksheetControls({
  roundId,
  currentIndex,
  onImportAnnotations,
  onAborted,
}: {
  roundId: string;
  currentIndex?: number | undefined;
  onImportAnnotations: () => void;
  onAborted?: (() => void) | undefined;
}): React.JSX.Element {
  const { client } = useEngine(), qc = useContext(QueryClientContext);
  const [format, setFormat] = useState<'xlsx' |
    'csv'>('xlsx'),
    [exporting, setExporting] = useState(false),
    [aborting, setAborting] = useState(false);
  const busyRef = useRef(false);
  const {
    mountedRef,
    seqRef
  } = useProjectGuard(() => {
    busyRef.current = false;
    setExporting(false);
    setAborting(false);
  });

  const handleAbortHoldout = async () => {
    if (!client || !roundId || !onAborted || !mountedRef.current || busyRef.current) return;
    const seq = ++seqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current ||
      seq !== seqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject;
    const st = useReviewStore.getState();
    const curIdx = typeof currentIndex === 'number' &&
      currentIndex >= 0
      ? currentIndex
      : (st.activeRoundId === roundId
        ? st.activePairIndex
        : 0);
    busyRef.current = true;
    setAborting(true);
    try {
      await updateRoundCursorApiV1ReviewRoundsRoundIdCursorPut(
        roundId,
        {
          current_index: curIdx,
          status: 'aborted'
        },
        { client }
      );
      if (isStale()) return;
      for (const k of [
        queryKeys.review.all,
        queryKeys.dashboard.all,
        queryKeys.charts.all
      ])
        void qc?.invalidateQueries({ queryKey: k });
      showToast.info('Holdout round aborted — blind score lock lifted.');
      onAborted();
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Failed to abort holdout round', e);
    } finally {
      if (seq === seqRef.current &&
        useUIStore.getState().currentProjectId === reqProject) {
        busyRef.current = false;
        if (mountedRef.current)
          setAborting(false);
      }
    }
  };

  const handleExportWorksheet = async () => {
    if (!client || !roundId || !mountedRef.current || busyRef.current) return;
    const seq = ++seqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current ||
      seq !== seqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject;
    busyRef.current = true;
    setExporting(true);
    try {
      const safeId = roundId.replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 24) || 'round';
      let destPath: string | null = null;
      if (isTauri()) {
        const picked = await save({
          defaultPath: `holdout_worksheet_${safeId}.${format}`,
          filters: [{
            name: format.toUpperCase(),
            extensions: [format]
          }]
        });
        if (isStale() || !picked) return;
        destPath = picked;
      }
      const req: WorksheetExportRequest = { format, ...(destPath ? { destination_path: destPath } : {}) };
      const res = unwrap(await exportRoundWorksheetApiV1ReviewRoundsRoundIdExportWorksheetPost(
        roundId,
        req,
        { client }
      ));
      if (isStale()) return;
      showToast.success(`Exported blind worksheet (${res.row_count.toLocaleString('en-US')} pairs) to ${res.path}.`);
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Worksheet export failed', e);
    } finally {
      if (seq === seqRef.current &&
        useUIStore.getState().currentProjectId === reqProject) {
        busyRef.current = false;
        if (mountedRef.current)
          setExporting(false);
      }
    }
  };

  return (
    <Group gap="xs" wrap="wrap">
      <NativeSelect
        size="xs"
        aria-label="Worksheet export format"
        data-testid="worksheet-format-select"
        data={[
          {
            value: 'xlsx',
            label: 'Excel (.xlsx)'
          },
          {
            value: 'csv',
            label: 'CSV (.csv)'
          }
        ]}
        value={format}
        onChange={(e) => setFormat(e.currentTarget.value === 'csv'
          ? 'csv'
          : 'xlsx')}
      />
      <Button
        size="xs"
        variant="default"
        data-testid="export-worksheet-btn"
        loading={exporting}
        disabled={exporting ||
          aborting}
        leftSection={<Download size={14} />}
        onClick={() => {
          void handleExportWorksheet();
        }}
      >Export Worksheet</Button>
      <Button
        size="xs"
        variant="default"
        data-testid="import-annotations-btn"
        disabled={aborting}
        leftSection={<FileUp size={14} />}
        onClick={onImportAnnotations}
      >Import Annotations</Button>
      {onAborted && (
        <Tooltip label="Abort this holdout round and lift the project-wide blind score lock">
          <Button
            size="xs"
            color="orange"
            variant="subtle"
            data-testid="abort-holdout-btn"
            loading={aborting}
            disabled={exporting ||
              aborting}
            leftSection={<X size={14} />}
            onClick={() => {
              void handleAbortHoldout();
            }}
          >Abort Holdout</Button>
        </Tooltip>
      )}
    </Group>
  );
}

export function BridgeInspectionBanner({
  bridgeId,
  modelVersion,
  scoresVisible = false,
  onReturn,
  onResolved,
}: {
  bridgeId?: string | null | undefined;
  modelVersion?: string | null | undefined;
  scoresVisible?: boolean | undefined;
  onReturn: () => void;
  onResolved?: ((bridgeId: string, action: BridgeResolveRequest['action']) => void) | undefined;
}): React.JSX.Element {
  const { client, status: engineStatus } = useEngine(), qc = useContext(QueryClientContext);
  const [candidates, setCandidates] = useState<BridgeCandidateOption[]>([]),
    [selectedClusterId, setSelectedClusterId] = useState('');
  const [resolvingAction, setResolvingAction] = useState<BridgeResolveRequest['action'] |
    null>(null),
    [resolvedAction, setResolvedAction] = useState<BridgeResolveRequest['action'] |
      null>(null);
  const resolvingRef = useRef(false);
  const { currentProjectId, mountedRef, seqRef } = useProjectGuard(() => {
    resolvingRef.current = false;
    setResolvingAction(null);
    setResolvedAction(null);
    setCandidates([]);
    setSelectedClusterId('');
  });

  useEffect(() => {
    resolvingRef.current = false;
    setResolvingAction(null);
    setResolvedAction(null);
    setCandidates([]);
    setSelectedClusterId('');
    if (!client || engineStatus !== 'online' || !bridgeId) return;
    const ctrl = new AbortController();
    const seq = ++seqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => ctrl.signal.aborted ||
      !mountedRef.current ||
      seq !== seqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject;
    void listBridgeItemsApiV1OutputsBridgesGet(
      modelVersion
        ? { model_version: modelVersion }
        : undefined,
      {
        client,
        signal: ctrl.signal
      }
    )
      .then((resp) => {
        const res = unwrap(resp) as unknown as RawBridgeItem[] | { bridges?: RawBridgeItem[]; items?: RawBridgeItem[] };
        if (isStale() || !res) return;
        const list = Array.isArray(res) ? res : (res.bridges ?? res.items ?? []);
        const found = list.find((it) => it.id === bridgeId);
        if (!found) return;
        const ids = Array.from(new Set((found.candidate_cluster_ids ?? []).map((c) => c.trim()).filter(Boolean)));
        setCandidates(ids.map((id) => {
          const w = found.match_weights?.[id];
          return typeof w === 'number' && Number.isFinite(w) ? { id, matchWeight: w } : { id };
        }));
        setSelectedClusterId((prev) => (prev && ids.includes(prev) ? prev : (ids[0] ?? '')));
      })
      .catch(() => { });
    return () => ctrl.abort();
  }, [client, engineStatus, bridgeId, modelVersion, currentProjectId, mountedRef, seqRef]);

  const effectiveClusterId = candidates.some((c) => c.id === selectedClusterId)
    ? selectedClusterId
    : (candidates[0]?.id ??
      '');
  const selectData = candidates.length > 0
    ? candidates.map((c) => ({
      value: c.id,
      label: scoresVisible &&
        c.matchWeight !== undefined
        ? `Cluster ${c.id} (${c.matchWeight >= 0
          ? `+${c.matchWeight.toFixed(1)}`
          : c.matchWeight.toFixed(1)})`
        : `Cluster ${c.id}`
    }))
    : [{ value: '', label: 'No candidate clusters' }];

  const handleResolve = async (action: BridgeResolveRequest['action']) => {
    if (!client || !bridgeId || !mountedRef.current || resolvingRef.current || resolvedAction !== null) return;
    if ((action === 'merge' && candidates.length < 2) || (action === 'attach' && !effectiveClusterId)) return;
    const seq = ++seqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current ||
      seq !== seqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject;
    resolvingRef.current = true;
    setResolvingAction(action);
    try {
      const payload: BridgeResolveRequest = {
        action,
        ...(action === 'attach'
          ? { target_cluster_id: effectiveClusterId }
          : {})
      };
      await resolveBridgeApiV1OutputsBridgesBridgeIdResolvePost(bridgeId, payload, { client });
      if (isStale()) return;
      setResolvedAction(action);
      for (const queryKey of [
        queryKeys.outputs.all,
        queryKeys.dashboard.all,
        queryKeys.charts.all,
        queryKeys.predict.all,
        queryKeys.tables.all
      ])
        void qc?.invalidateQueries({ queryKey });
      showToast.success(`Resolved bridge record ${bridgeId}.`);
      onResolved?.(bridgeId, action);
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Failed to resolve bridge record', e);
    } finally {
      if (seq === seqRef.current &&
        useUIStore.getState().currentProjectId === reqProject) {
        resolvingRef.current = false;
        if (mountedRef.current)
          setResolvingAction(null);
      }
    }
  };

  const busy = resolvingAction !== null, done = resolvedAction !== null;
  return (
    <Paper withBorder p="xs" radius="md" data-testid="bridge-inspection-banner">
      <Group justify="space-between" wrap="wrap" gap="xs">
        <Group gap="xs" wrap="wrap">
          <Badge
            color="blue"
            variant="light"
            size="xs"
            data-testid="bridge-inspection-badge"
          >Bridge Candidate Inspection</Badge>
          {bridgeId ? <Text size="xs" ff="monospace">Bridge ID: {bridgeId}</Text> : null}
          {done ? (
            <Badge
              color="teal"
              variant="light"
              size="xs"
              leftSection={<CheckCircle2 size={12} />}
              data-testid="bridge-resolved-badge"
            >Resolved ({resolvedAction.replace(
              '_',
              ' '
            )})</Badge>
          ) : (
            <Text size="xs" c="dimmed">Inspect candidate pairs and resolve clusters directly in Focus Mode.</Text>
          )}
        </Group>
        <Group gap="xs" wrap="wrap">
          {bridgeId ? (
            <>
              <NativeSelect
                size="xs"
                aria-label="Target cluster for bridge attachment"
                data-testid="bridge-attach-cluster-select"
                disabled={busy ||
                  done ||
                  candidates.length === 0}
                data={selectData}
                value={effectiveClusterId}
                onChange={(e) => setSelectedClusterId(e.currentTarget.value)}
              />
              <Button
                size="xs"
                variant="default"
                data-testid="bridge-resolve-attach-btn"
                loading={resolvingAction === 'attach'}
                disabled={busy ||
                  done ||
                  !effectiveClusterId}
                onClick={() => {
                  void handleResolve('attach');
                }}
              >Attach to cluster</Button>
              <Button
                size="xs"
                variant="light"
                color="teal"
                data-testid="bridge-resolve-merge-btn"
                loading={resolvingAction === 'merge'}
                disabled={busy ||
                  done ||
                  candidates.length < 2}
                leftSection={<GitMerge size={14} />}
                onClick={() => {
                  void handleResolve('merge');
                }}
              >Merge clusters</Button>
              <Button
                size="xs"
                variant="default"
                data-testid="bridge-resolve-new-cluster-btn"
                loading={resolvingAction === 'new_cluster'}
                disabled={busy ||
                  done}
                leftSection={<PlusCircle size={14} />}
                onClick={() => {
                  void handleResolve('new_cluster');
                }}
              >Create new cluster</Button>
            </>
          ) : null}
          <Button
            size="xs"
            variant="default"
            data-testid="return-to-bridge-queue-btn"
            leftSection={<ArrowLeft size={14} />}
            onClick={onReturn}
          >Return to Bridge Queue</Button>
        </Group>
      </Group>
    </Paper>
  );
}

export function HoldoutRoundBanner({
  roundId,
  currentIndex,
  onImportAnnotations,
  onAborted,
}: {
  roundId: string;
  currentIndex?: number | undefined;
  onImportAnnotations: () => void;
  onAborted?: (() => void) | undefined;
}): React.JSX.Element {
  return (
    <Paper withBorder p="xs" radius="md" data-testid="holdout-blind-banner">
      <Group justify="space-between" wrap="wrap" gap="xs">
        <Group gap="xs" wrap="wrap">
          <ShieldAlert size={15} className="text-primary shrink-0" />
          <Badge
            color="grape"
            variant="light"
            size="xs"
            data-testid="holdout-quarantine-badge"
          >Holdout Dataset (Quarantined from Training)</Badge>
          <Text
            size="xs"
            c="dimmed"
          >Blind review enforced: match weights &amp; confidence scores are hidden to prevent annotator bias.</Text>
        </Group>
        <HoldoutWorksheetControls
          roundId={roundId}
          currentIndex={currentIndex}
          onImportAnnotations={onImportAnnotations}
          onAborted={onAborted}
        />
      </Group>
    </Paper>
  );
}
