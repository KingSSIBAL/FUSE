import React, { useCallback, useContext, useEffect, useRef, useState } from 'react';
import { Alert, Badge, Button, Group, Menu, NativeSelect, Paper, SimpleGrid, Stack, Table, Text, TextInput, Title, Tooltip } from '@mantine/core';
import { QueryClientContext, useMutation } from '@tanstack/react-query';
import { isTauri } from '@tauri-apps/api/core';
import { save } from '@tauri-apps/plugin-dialog';
import { Check, X, HelpCircle, ArrowLeft, ArrowRight, CheckCircle2, AlertTriangle, RefreshCw, RotateCcw, Sparkles, FlaskConical, Download, FileUp, ShieldAlert, GitMerge, PlusCircle, Eye, EyeOff, Columns, CheckSquare, Maximize2, Minimize2 } from 'lucide-react';
import { waitForJob, type HoldoutSampleRequestSchema, type HoldoutSampleResponseSchema, type ReviewRoundSchema, type WorksheetExportRequestSchema, type WorksheetExportResponseSchema } from '@/api/client';
import type { BridgeItemResponse, BridgeResolveRequest } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { syncActiveModelMetadata } from '@/hooks/useJobEventSync';
import { markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { isHoldoutRound, isLowFlipRate, useReviewStore } from '@/state/useReviewStore';
import { useUIStore } from '@/state/useUIStore';

type RawBridgeItem = Omit<BridgeItemResponse, 'candidate_cluster_ids' | 'match_weights' | 'created_at'> & { candidate_cluster_ids?: string[]; match_weights?: Record<string, number>; created_at?: string };
interface BridgeCandidateOption { id: string; matchWeight?: number | undefined }
const FOCUS_SHORTCUTS: ReadonlyArray<readonly [string, string]> = [['M', 'Match'], ['N', 'Non-match'], ['U', 'Unsure'], ['←/→', 'Prev/Next'], ['B', 'Toggle scores'], ['?', 'Shortcuts'], ['Esc', 'Exit focus']];

function useProjectGuard(onProjectChange: () => void) {
  const currentProjectId = useUIStore((s) => s.currentProjectId), mountedRef = useRef(true), seqRef = useRef(0), cbRef = useRef(onProjectChange);
  cbRef.current = onProjectChange;
  useEffect(() => {
    mountedRef.current = true;
    const unsub = useUIStore.subscribe((s, p) => { if (s.currentProjectId !== p.currentProjectId) { seqRef.current += 1; cbRef.current(); } });
    return () => { mountedRef.current = false; seqRef.current += 1; unsub(); };
  }, []);
  useEffect(() => { cbRef.current(); }, [currentProjectId]);
  return { currentProjectId, mountedRef, seqRef };
}

// eslint-disable-next-line react-refresh/only-export-components
export function useReviewTicket({ recordId, modelVersion, roundId, queueSource, bridgeId, scoresVisible = false, currentProjectId, enabled = true }: { recordId: string | null; modelVersion?: string | null | undefined; roundId?: string | null | undefined; queueSource?: string | undefined; bridgeId?: string | null | undefined; scoresVisible?: boolean | undefined; currentProjectId?: string | null | undefined; enabled?: boolean | undefined }) {
  const { client, status: engineStatus } = useEngine();
  const [st, setSt] = useState<{ iframeUrl: string | null; nonce: string | null; error: string | null }>({ iframeUrl: null, nonce: null, error: null });
  const seqRef = useRef(0), mountedRef = useRef(true), prevProjectRef = useRef(currentProjectId), scoresVisRef = useRef(scoresVisible);
  scoresVisRef.current = scoresVisible;
  useEffect(() => { mountedRef.current = true; return () => { mountedRef.current = false; }; }, []);
  const refreshTicket = useCallback(async () => {
    const seq = ++seqRef.current, reqProject = currentProjectId ?? useUIStore.getState().currentProjectId;
    const projChanged = prevProjectRef.current !== currentProjectId;
    prevProjectRef.current = currentProjectId;
    if (!enabled || !recordId || engineStatus === 'connecting') { if (mountedRef.current) setSt({ iframeUrl: null, nonce: null, error: null }); return; }
    if (!client || engineStatus !== 'online') { if (mountedRef.current) setSt({ iframeUrl: null, nonce: null, error: 'Review engine is offline. Cannot acquire review ticket.' }); return; }
    setSt((s) => (projChanged ? { iframeUrl: null, nonce: null, error: null } : { ...s, error: null }));
    try {
      const res = await client.get<{ ticket_id: string; nonce?: string; url: string }>('/api/v1/review/tool-ticket', { record_id: recordId, model_version: modelVersion || undefined, round_id: roundId || undefined, scores_visible: scoresVisRef.current, ...(queueSource ? { queue_source: queueSource } : {}), ...(bridgeId ? { bridge_id: bridgeId } : {}) });
      if (mountedRef.current && seq === seqRef.current && useUIStore.getState().currentProjectId === reqProject) setSt({ iframeUrl: client.buildUrl(res.url), nonce: res.nonce ?? null, error: null });
    } catch (err: unknown) {
      if (mountedRef.current && seq === seqRef.current && useUIStore.getState().currentProjectId === reqProject) setSt({ iframeUrl: null, nonce: null, error: err instanceof Error && err.message ? err.message : 'Failed to acquire sandboxed review ticket.' });
    }
  }, [client, enabled, recordId, modelVersion, roundId, queueSource, bridgeId, currentProjectId, engineStatus]);
  useEffect(() => { void refreshTicket(); return () => { seqRef.current += 1; }; }, [refreshTicket]);
  return { ...st, refreshTicket };
}

// eslint-disable-next-line react-refresh/only-export-components
export function useRetrainRound(onComplete?: () => void) {
  const { client } = useEngine(), qc = useContext(QueryClientContext);
  const setDrawerOpen = useJobStore((s) => s.setDrawerOpen), selectJob = useJobStore((s) => s.selectJob);
  const [isPolling, setIsPolling] = useState(false), cancelledRef = useRef(false), seqRef = useRef(0), cbRef = useRef(onComplete), resetRef = useRef<() => void>(() => {});
  cbRef.current = onComplete;
  useEffect(() => {
    cancelledRef.current = false;
    const unsub = useUIStore.subscribe((s, p) => {
      if (s.selectedProject !== p.selectedProject || s.currentProjectId !== p.currentProjectId) { seqRef.current += 1; setIsPolling(false); resetRef.current(); }
    });
    return () => { cancelledRef.current = true; seqRef.current += 1; unsub(); };
  }, []);
  const m = useMutation({
    mutationFn: async (roundId: string) => {
      if (!client) throw new Error('FUSE Engine is not connected');
      const seq = ++seqRef.current, reqProject = useUIStore.getState().selectedProject;
      const isStaleOrCancelled = (): boolean => cancelledRef.current || seq !== seqRef.current || useUIStore.getState().selectedProject !== reqProject;
      let job_id: string;
      try { ({ job_id } = await client.post<{ job_id: string }>(`/api/v1/review/rounds/${encodeURIComponent(roundId)}/retrain`)); }
      catch (err: unknown) { if (isStaleOrCancelled()) return; throw err; }
      if (isStaleOrCancelled()) return;
      setDrawerOpen(true); selectJob(job_id);
      if (!job_id) return;
      setIsPolling(true);
      useJobProgressStore.getState().updateProgress({ jobId: job_id, progress: 0, status: 'queued' });
      try {
        await waitForJob(client, job_id, isStaleOrCancelled);
        if (isStaleOrCancelled()) return;
        useJobProgressStore.getState().updateProgress({ jobId: job_id, progress: 1, status: 'done' });
        setDrawerOpen(false);
        for (const queryKey of [queryKeys.training.all, queryKeys.dashboard.all, queryKeys.charts.all, queryKeys.predict.all, queryKeys.outputs.all]) void qc?.invalidateQueries({ queryKey });
        await syncActiveModelMetadata(client, isStaleOrCancelled);
        if (isStaleOrCancelled()) return;
        markDownstreamStale('review', 'Model retrained — re-run Predict & Cluster to update clusters.');
        showToast.success('Model retrained with clerical labels.'); cbRef.current?.();
      } catch (err: unknown) {
        if (isStaleOrCancelled()) return;
        const st = (err as { status?: string } | null)?.status;
        useJobProgressStore.getState().updateProgress({ jobId: job_id, progress: 0, status: st === 'cancelled' || st === 'interrupted' ? st : 'failed' });
      } finally { if (!cancelledRef.current && seq === seqRef.current) setIsPolling(false); }
    },
    onError: (e: unknown) => { setIsPolling(false); showToast.error('Retraining failed to start', e instanceof Error ? e.message : String(e)); },
  });
  resetRef.current = m.reset;
  return { ...m, isPolling };
}

export function ReviewHeaderBar(p: {
  isFocusMode: boolean; roundLabel: string | null; isHoldout: boolean; isBridgeMode: boolean; showQueueControls: boolean;
  totalPairs: number; activePairIndex: number; allCols: string[]; visCols: string[] | null;
  onToggleCol: (col: string) => void; isBlindLocked: boolean; hideScores: boolean;
  onToggleScores: () => void; onToggleFocus: () => void; onHoldoutReady: (rid?: string | null) => void; onError: (msg: string) => void;
}): React.JSX.Element {
  const { isFocusMode, roundLabel, isHoldout, isBridgeMode, showQueueControls, totalPairs, activePairIndex, allCols, visCols, onToggleCol, isBlindLocked, hideScores, onToggleScores, onToggleFocus, onHoldoutReady, onError } = p;
  return (
    <Group justify="space-between" wrap="wrap" gap="sm" className="w-full">
      <Group gap="sm">
        <CheckSquare className="w-5 h-5 text-done shrink-0" />
        <div>
          <Group gap="xs"><Title order={1} className={isFocusMode ? 'text-base font-semibold leading-6' : 'text-2xl font-semibold leading-8'}>Clerical Review Queue</Title>{roundLabel && <Badge variant="outline" size="xs">{roundLabel}</Badge>}{isHoldout && <Badge color="grape" variant="light" size="xs" data-testid="holdout-dataset-badge">Holdout Dataset (Quarantined from Training)</Badge>}{isBridgeMode && <Badge color="blue" variant="light" size="xs" data-testid="bridge-header-badge">Bridge Candidate Inspection</Badge>}</Group>
          <Text size="xs" c="dimmed" {...(showQueueControls ? { ff: 'monospace', className: 'tabular-nums' } : {})}>{showQueueControls ? (totalPairs > 0 ? `Pair ${String(Math.min(activePairIndex + 1, totalPairs))} of ${String(totalPairs)}` : 'No pairs queued') : 'Review round convergence & model accuracy evaluation'}</Text>
        </div>
      </Group>
      {showQueueControls && (
        <Group gap="xs">
          {!isFocusMode && totalPairs > 0 && !isHoldout && !isBridgeMode && <HoldoutSampleButton onHoldoutReady={onHoldoutReady} onError={onError} />}
          {allCols.length > 0 && (
            <Menu shadow="md" width={220} closeOnItemClick={false}>
              <Menu.Target><Button size="xs" variant="default" data-testid="review-columns-dropdown" leftSection={<Columns size={14} />}>Columns ({(visCols ?? allCols).length}/{allCols.length})</Button></Menu.Target>
              <Menu.Dropdown>
                {allCols.map((c) => {
                  const checked = (visCols ?? allCols).includes(c);
                  return (
                    <button key={c} type="button" role="menuitemcheckbox" aria-checked={checked} data-menu-item className="w-full min-h-[28px] flex items-center gap-2 px-2 py-1.5 text-xs text-foreground rounded hover:bg-muted text-left" onClick={() => onToggleCol(c)}>
                      <Check size={14} aria-hidden="true" className={checked ? 'opacity-100' : 'opacity-0'} /><span>{c}</span>
                    </button>
                  );
                })}
              </Menu.Dropdown>
            </Menu>
          )}
          {isBlindLocked ? (
            <Tooltip label="Blind review is enforced while a holdout dataset is active: confidence scores and match weights are hidden to prevent annotator bias.">
              <span className="inline-flex"><Button size="xs" variant="default" data-testid="toggle-blind-scores-btn" aria-pressed={false} disabled leftSection={<EyeOff size={14} />}>Blind Mode (Locked)</Button></span>
            </Tooltip>
          ) : (
            <Button size="xs" variant="default" data-testid="toggle-blind-scores-btn" aria-pressed={!hideScores} onClick={onToggleScores} leftSection={!hideScores ? <Eye size={14} /> : <EyeOff size={14} />}>{!hideScores ? 'Scores Visible' : 'Blind Mode (Hidden)'}</Button>
          )}
          <Button size="xs" variant="default" data-testid="toggle-focus-mode-btn" aria-pressed={isFocusMode} onClick={onToggleFocus} leftSection={isFocusMode ? <Minimize2 size={14} /> : <Maximize2 size={14} />}>{isFocusMode ? 'Exit Focus' : 'Focus Mode'}</Button>
        </Group>
      )}
    </Group>
  );
}

export function FocusShortcutStrip(): React.JSX.Element {
  return (
    <div data-testid="focus-shortcut-strip" aria-label="Focus mode keyboard shortcuts" className="h-8 shrink-0 border-t border-border bg-muted px-4 flex items-center justify-between gap-3 text-xs text-muted-foreground overflow-x-auto whitespace-nowrap">
      <div className="flex items-center gap-3">
        {FOCUS_SHORTCUTS.map(([keyLabel, actionLabel], idx) => (
          <React.Fragment key={keyLabel}>
            {idx > 0 && <span aria-hidden="true" className="text-subtle">·</span>}
            <span className="inline-flex items-center gap-1.5"><kbd className="px-1.5 py-0.5 rounded bg-card border border-border font-mono text-xs text-foreground">{keyLabel}</kbd><span>{actionLabel}</span></span>
          </React.Fragment>
        ))}
      </div>
    </div>
  );
}

export function FocusReviewSplit(p: {
  leftPane: React.ReactNode; waterfallSlot: React.ReactNode | null; blindTitle: string; blindHint: string;
  noteValue: string; noteDisabled: boolean; onNoteChange: (val: string) => void; actionsSlot: React.ReactNode;
}): React.JSX.Element {
  const { leftPane, waterfallSlot, blindTitle, blindHint, noteValue, noteDisabled, onNoteChange, actionsSlot } = p;
  return (
    <div data-testid="focus-mode-split" className="flex-1 min-h-0 grid grid-cols-[1fr_minmax(320px,30%)] gap-4">
      <div className="min-w-0 min-h-0 flex flex-col">{leftPane}</div>
      <div className="min-w-0 min-h-0 flex flex-col justify-between gap-3 overflow-y-auto">
        {waterfallSlot ? (
          <Paper withBorder p="sm" radius="md" className="flex-1 min-h-0 overflow-y-auto">{waterfallSlot}</Paper>
        ) : (
          <Paper withBorder p="sm" radius="md" className="flex-1 min-h-0 flex flex-col justify-center gap-1.5">
            <Group gap="xs"><EyeOff size={15} className="text-muted-foreground shrink-0" /><Text size="xs" fw={600}>{blindTitle}</Text></Group>
            <Text size="xs" c="dimmed">{blindHint}</Text>
          </Paper>
        )}
        <Paper withBorder p="xs" radius="md" className="shrink-0">
          <TextInput size="xs" label="Clerical review note" data-testid="review-note-input" placeholder="Add optional rationale for this pair..." value={noteValue} disabled={noteDisabled} onChange={(e) => onNoteChange(e.currentTarget.value)} />
        </Paper>
        <div className="shrink-0">{actionsSlot}</div>
      </div>
    </div>
  );
}

export function ReviewActionsBar(p: {
  onMatch: () => void; onNonMatch: () => void; onUnsure: () => void; onNext?: (() => void) | undefined; onPrev?: (() => void) | undefined;
  canPrev?: boolean | undefined; canNext?: boolean | undefined; currentDecision?: 'match' | 'non_match' | 'unsure' | null | undefined; disabled?: boolean | undefined;
}): React.JSX.Element {
  const { onMatch, onNonMatch, onUnsure, onNext, onPrev, canPrev = false, canNext = true, currentDecision = null, disabled = false } = p;
  const lbl = currentDecision === 'match' ? 'Match' : currentDecision === 'non_match' ? 'Non-Match' : currentDecision === 'unsure' ? 'Unsure' : null;
  const badgeTone = currentDecision === 'match' ? 'bg-match-tint text-match border-match/30' : currentDecision === 'non_match' ? 'bg-nonmatch-tint text-nonmatch border-nonmatch/30' : 'bg-unsure-tint text-unsure border-border';
  return (
    <Paper withBorder p="sm" radius="md">
      <Group justify="space-between" wrap="wrap" gap="sm">
        <Group gap="xs">
          <Button size="xs" variant="default" data-testid="decision-prev-btn" onClick={onPrev} disabled={!canPrev || disabled} leftSection={<ArrowLeft size={14} />}>Previous</Button>
          <Button size="xs" variant="default" data-testid="decision-next-btn" onClick={onNext} disabled={!canNext || disabled} rightSection={<ArrowRight size={14} />}>Next</Button>
          {lbl && (
            <span data-testid="current-decision-badge" className={`inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-semibold border ${badgeTone}`}>
              {currentDecision === 'match' ? <Check size={12} aria-hidden="true" /> : currentDecision === 'non_match' ? <X size={12} aria-hidden="true" /> : <HelpCircle size={12} aria-hidden="true" />}
              <span>Labeled: {lbl}</span>
            </span>
          )}
        </Group>
        <Group gap="xs">
          <Button size="xs" color="blue" data-testid="decision-match-btn" onClick={onMatch} disabled={disabled} leftSection={<Check size={15} />} className={`bg-match text-card hover:bg-match/90 font-semibold ${currentDecision === 'match' ? 'ring-2 ring-ring' : ''}`}>[M] Match</Button>
          <Button size="xs" color="orange" data-testid="decision-non-match-btn" onClick={onNonMatch} disabled={disabled} leftSection={<X size={15} />} className={`bg-nonmatch text-card hover:bg-nonmatch/90 font-semibold ${currentDecision === 'non_match' ? 'ring-2 ring-ring' : ''}`}>[N] Non-Match</Button>
          <Button size="xs" color="gray" variant="default" data-testid="decision-unsure-btn" onClick={onUnsure} disabled={disabled} leftSection={<HelpCircle size={15} />} className={`bg-unsure-tint text-unsure border-border hover:bg-muted font-semibold ${currentDecision === 'unsure' ? 'ring-2 ring-ring' : ''}`}>[U] Unsure</Button>
        </Group>
      </Group>
    </Paper>
  );
}

export function HoldoutSampleButton({
  onHoldoutReady, onError, disabled = false, forceResample = false,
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
    const isStale = () => !mountedRef.current || seq !== seqRef.current || useUIStore.getState().currentProjectId !== reqProject;
    busyRef.current = true; setBusy(true);
    let jobId: string | null = null;
    try {
      const body: HoldoutSampleRequestSchema = { n_per_band: nPerBand, cutpoints: [-4.0, 0.0, 4.0], ...(forceResample ? { force_resample: true } : {}) };
      const res = await client.post<HoldoutSampleResponseSchema>('/api/v1/review/holdout-sample', body);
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
      for (const k of [queryKeys.review.all, queryKeys.dashboard.all, queryKeys.charts.all, queryKeys.training.all, queryKeys.predict.all]) void qc?.invalidateQueries({ queryKey: k });
      showToast.success(res.message || 'Holdout 4-band measuring dataset ready.');
      onHoldoutReady(res.round_id ?? res.round?.id ?? null);
    } catch (e: unknown) {
      if (isStale()) return;
      const msg = e instanceof Error ? e.message : String(e);
      if (jobId) {
        const st = (e as { status?: string } | null)?.status;
        useJobProgressStore.getState().updateProgress({ jobId, progress: 0, status: st === 'cancelled' || st === 'interrupted' ? st : 'failed' });
      }
      showToast.error('Failed to generate holdout dataset', msg);
      onError?.(msg);
    } finally {
      if (seq === seqRef.current && useUIStore.getState().currentProjectId === reqProject) { busyRef.current = false; if (mountedRef.current) setBusy(false); }
    }
  };

  return (
    <Group gap={4} wrap="nowrap">
      <NativeSelect size="xs" aria-label="Holdout sample size per band" data-testid="holdout-size-select" disabled={busy || disabled} data={[{ value: '50', label: 'Quick (4×50 = 200)' }, { value: '100', label: 'Standard (4×100 = 400)' }, { value: '250', label: 'Full (4×250 = 1,000)' }]} value={bandSize} onChange={(e) => { const v = e.currentTarget.value; setBandSize(v === '50' || v === '100' ? v : '250'); }} />
      <Tooltip label={`Sample up to ${(nPerBand * 4).toLocaleString('en-US')} stratified pairs across 4 EM match-weight bands (${nPerBand.toLocaleString('en-US')}/band), quarantined from model training`}>
        <Button size="xs" variant="light" color="grape" data-testid="generate-holdout-btn" loading={busy} disabled={busy || disabled} leftSection={<FlaskConical size={14} />} onClick={() => { void handleGenerate(); }}>
          {forceResample ? 'Resample Holdout Dataset (4-band)' : 'Generate Holdout Dataset (4-band)'}
        </Button>
      </Tooltip>
    </Group>
  );
}

export function HoldoutWorksheetControls({
  roundId, currentIndex, onImportAnnotations, onAborted,
}: {
  roundId: string; currentIndex?: number | undefined; onImportAnnotations: () => void; onAborted?: (() => void) | undefined;
}): React.JSX.Element {
  const { client } = useEngine(), qc = useContext(QueryClientContext);
  const [format, setFormat] = useState<'xlsx' | 'csv'>('xlsx'), [exporting, setExporting] = useState(false), [aborting, setAborting] = useState(false);
  const busyRef = useRef(false);
  const { mountedRef, seqRef } = useProjectGuard(() => { busyRef.current = false; setExporting(false); setAborting(false); });

  const handleAbortHoldout = async () => {
    if (!client || !roundId || !onAborted || !mountedRef.current || busyRef.current) return;
    const seq = ++seqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current || seq !== seqRef.current || useUIStore.getState().currentProjectId !== reqProject;
    const st = useReviewStore.getState();
    const curIdx = typeof currentIndex === 'number' && currentIndex >= 0 ? currentIndex : (st.activeRoundId === roundId ? st.activePairIndex : 0);
    busyRef.current = true; setAborting(true);
    try {
      await client.put(`/api/v1/review/rounds/${encodeURIComponent(roundId)}/cursor`, { current_index: curIdx, status: 'aborted' });
      if (isStale()) return;
      for (const k of [queryKeys.review.all, queryKeys.dashboard.all, queryKeys.charts.all]) void qc?.invalidateQueries({ queryKey: k });
      showToast.info('Holdout round aborted — blind score lock lifted.');
      onAborted();
    } catch (e: unknown) {
      if (!isStale()) showToast.error('Failed to abort holdout round', e instanceof Error ? e.message : String(e));
    } finally {
      if (seq === seqRef.current && useUIStore.getState().currentProjectId === reqProject) { busyRef.current = false; if (mountedRef.current) setAborting(false); }
    }
  };

  const handleExportWorksheet = async () => {
    if (!client || !roundId || !mountedRef.current || busyRef.current) return;
    const seq = ++seqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current || seq !== seqRef.current || useUIStore.getState().currentProjectId !== reqProject;
    busyRef.current = true; setExporting(true);
    try {
      const safeId = roundId.replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 24) || 'round';
      let destPath: string | null = null;
      if (isTauri()) {
        const picked = await save({ defaultPath: `holdout_worksheet_${safeId}.${format}`, filters: [{ name: format.toUpperCase(), extensions: [format] }] });
        if (isStale() || !picked) return;
        destPath = picked;
      }
      const req: WorksheetExportRequestSchema = { format, ...(destPath ? { destination_path: destPath } : {}) };
      const res = await client.post<WorksheetExportResponseSchema>(`/api/v1/review/rounds/${encodeURIComponent(roundId)}/export-worksheet`, req);
      if (isStale()) return;
      showToast.success(`Exported blind worksheet (${res.row_count.toLocaleString('en-US')} pairs) to ${res.path}.`);
    } catch (e: unknown) {
      if (!isStale()) showToast.error('Worksheet export failed', e instanceof Error ? e.message : String(e));
    } finally {
      if (seq === seqRef.current && useUIStore.getState().currentProjectId === reqProject) { busyRef.current = false; if (mountedRef.current) setExporting(false); }
    }
  };

  return (
    <Group gap="xs" wrap="wrap">
      <NativeSelect size="xs" aria-label="Worksheet export format" data-testid="worksheet-format-select" data={[{ value: 'xlsx', label: 'Excel (.xlsx)' }, { value: 'csv', label: 'CSV (.csv)' }]} value={format} onChange={(e) => setFormat(e.currentTarget.value === 'csv' ? 'csv' : 'xlsx')} />
      <Button size="xs" variant="default" data-testid="export-worksheet-btn" loading={exporting} disabled={exporting || aborting} leftSection={<Download size={14} />} onClick={() => { void handleExportWorksheet(); }}>Export Worksheet</Button>
      <Button size="xs" variant="default" data-testid="import-annotations-btn" disabled={aborting} leftSection={<FileUp size={14} />} onClick={onImportAnnotations}>Import Annotations</Button>
      {onAborted && (
        <Tooltip label="Abort this holdout round and lift the project-wide blind score lock">
          <Button size="xs" color="orange" variant="subtle" data-testid="abort-holdout-btn" loading={aborting} disabled={exporting || aborting} leftSection={<X size={14} />} onClick={() => { void handleAbortHoldout(); }}>Abort Holdout</Button>
        </Tooltip>
      )}
    </Group>
  );
}

export function BridgeInspectionBanner({
  bridgeId, modelVersion, scoresVisible = false, onReturn, onResolved,
}: {
  bridgeId?: string | null | undefined;
  modelVersion?: string | null | undefined;
  scoresVisible?: boolean | undefined;
  onReturn: () => void;
  onResolved?: ((bridgeId: string, action: BridgeResolveRequest['action']) => void) | undefined;
}): React.JSX.Element {
  const { client, status: engineStatus } = useEngine(), qc = useContext(QueryClientContext);
  const [candidates, setCandidates] = useState<BridgeCandidateOption[]>([]), [selectedClusterId, setSelectedClusterId] = useState('');
  const [resolvingAction, setResolvingAction] = useState<BridgeResolveRequest['action'] | null>(null), [resolvedAction, setResolvedAction] = useState<BridgeResolveRequest['action'] | null>(null);
  const resolvingRef = useRef(false);
  const { currentProjectId, mountedRef, seqRef } = useProjectGuard(() => {
    resolvingRef.current = false; setResolvingAction(null); setResolvedAction(null); setCandidates([]); setSelectedClusterId('');
  });

  useEffect(() => {
    resolvingRef.current = false; setResolvingAction(null); setResolvedAction(null); setCandidates([]); setSelectedClusterId('');
    if (!client || engineStatus !== 'online' || !bridgeId) return;
    const ctrl = new AbortController();
    const seq = ++seqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => ctrl.signal.aborted || !mountedRef.current || seq !== seqRef.current || useUIStore.getState().currentProjectId !== reqProject;
    void client
      .get<RawBridgeItem[] | { bridges?: RawBridgeItem[]; items?: RawBridgeItem[] }>('/api/v1/outputs/bridges', modelVersion ? { model_version: modelVersion } : undefined, { signal: ctrl.signal })
      .then((res) => {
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
      .catch(() => {});
    return () => ctrl.abort();
  }, [client, engineStatus, bridgeId, modelVersion, currentProjectId, mountedRef, seqRef]);

  const effectiveClusterId = candidates.some((c) => c.id === selectedClusterId) ? selectedClusterId : (candidates[0]?.id ?? '');
  const selectData = candidates.length > 0
    ? candidates.map((c) => ({ value: c.id, label: scoresVisible && c.matchWeight !== undefined ? `Cluster ${c.id} (${c.matchWeight >= 0 ? `+${c.matchWeight.toFixed(1)}` : c.matchWeight.toFixed(1)})` : `Cluster ${c.id}` }))
    : [{ value: '', label: 'No candidate clusters' }];

  const handleResolve = async (action: BridgeResolveRequest['action']) => {
    if (!client || !bridgeId || !mountedRef.current || resolvingRef.current || resolvedAction !== null) return;
    if ((action === 'merge' && candidates.length < 2) || (action === 'attach' && !effectiveClusterId)) return;
    const seq = ++seqRef.current, reqProject = useUIStore.getState().currentProjectId;
    const isStale = () => !mountedRef.current || seq !== seqRef.current || useUIStore.getState().currentProjectId !== reqProject;
    resolvingRef.current = true; setResolvingAction(action);
    try {
      const payload: BridgeResolveRequest = { action, ...(action === 'attach' ? { target_cluster_id: effectiveClusterId } : {}) };
      await client.post(`/api/v1/outputs/bridges/${encodeURIComponent(bridgeId)}/resolve`, payload);
      if (isStale()) return;
      setResolvedAction(action);
      for (const queryKey of [queryKeys.outputs.all, queryKeys.dashboard.all, queryKeys.charts.all, queryKeys.predict.all, queryKeys.tables.all]) void qc?.invalidateQueries({ queryKey });
      showToast.success(`Resolved bridge record ${bridgeId}.`);
      onResolved?.(bridgeId, action);
    } catch (e: unknown) {
      if (!isStale()) showToast.error('Failed to resolve bridge record', e instanceof Error ? e.message : String(e));
    } finally {
      if (seq === seqRef.current && useUIStore.getState().currentProjectId === reqProject) { resolvingRef.current = false; if (mountedRef.current) setResolvingAction(null); }
    }
  };

  const busy = resolvingAction !== null, done = resolvedAction !== null;
  return (
    <Paper withBorder p="xs" radius="md" data-testid="bridge-inspection-banner">
      <Group justify="space-between" wrap="wrap" gap="xs">
        <Group gap="xs" wrap="wrap">
          <Badge color="blue" variant="light" size="xs" data-testid="bridge-inspection-badge">Bridge Candidate Inspection</Badge>
          {bridgeId ? <Text size="xs" ff="monospace">Bridge ID: {bridgeId}</Text> : null}
          {done ? (
            <Badge color="teal" variant="light" size="xs" leftSection={<CheckCircle2 size={12} />} data-testid="bridge-resolved-badge">Resolved ({resolvedAction.replace('_', ' ')})</Badge>
          ) : (
            <Text size="xs" c="dimmed">Inspect candidate pairs and resolve clusters directly in Focus Mode.</Text>
          )}
        </Group>
        <Group gap="xs" wrap="wrap">
          {bridgeId ? (
            <>
              <NativeSelect size="xs" aria-label="Target cluster for bridge attachment" data-testid="bridge-attach-cluster-select" disabled={busy || done || candidates.length === 0} data={selectData} value={effectiveClusterId} onChange={(e) => setSelectedClusterId(e.currentTarget.value)} />
              <Button size="xs" variant="default" data-testid="bridge-resolve-attach-btn" loading={resolvingAction === 'attach'} disabled={busy || done || !effectiveClusterId} onClick={() => { void handleResolve('attach'); }}>Attach to cluster</Button>
              <Button size="xs" variant="light" color="teal" data-testid="bridge-resolve-merge-btn" loading={resolvingAction === 'merge'} disabled={busy || done || candidates.length < 2} leftSection={<GitMerge size={14} />} onClick={() => { void handleResolve('merge'); }}>Merge clusters</Button>
              <Button size="xs" variant="default" data-testid="bridge-resolve-new-cluster-btn" loading={resolvingAction === 'new_cluster'} disabled={busy || done} leftSection={<PlusCircle size={14} />} onClick={() => { void handleResolve('new_cluster'); }}>Create new cluster</Button>
            </>
          ) : null}
          <Button size="xs" variant="default" data-testid="return-to-bridge-queue-btn" leftSection={<ArrowLeft size={14} />} onClick={onReturn}>Return to Bridge Queue</Button>
        </Group>
      </Group>
    </Paper>
  );
}

export function HoldoutRoundBanner({
  roundId, currentIndex, onImportAnnotations, onAborted,
}: {
  roundId: string; currentIndex?: number | undefined; onImportAnnotations: () => void; onAborted?: (() => void) | undefined;
}): React.JSX.Element {
  return (
    <Paper withBorder p="xs" radius="md" data-testid="holdout-blind-banner">
      <Group justify="space-between" wrap="wrap" gap="xs">
        <Group gap="xs" wrap="wrap">
          <ShieldAlert size={15} className="text-primary shrink-0" />
          <Badge color="grape" variant="light" size="xs" data-testid="holdout-quarantine-badge">Holdout Dataset (Quarantined from Training)</Badge>
          <Text size="xs" c="dimmed">Blind review enforced: match weights &amp; confidence scores are hidden to prevent annotator bias.</Text>
        </Group>
        <HoldoutWorksheetControls roundId={roundId} currentIndex={currentIndex} onImportAnnotations={onImportAnnotations} onAborted={onAborted} />
      </Group>
    </Paper>
  );
}

export function RoundSummaryCard({
  summary, onRetrain, isRetraining = false, isStartingNext = false, isApplying = false, isAlreadyApplied = false, hasFreshClusters = false,
  isHoldout = false, roundId, onImportAnnotations, onNextRound, onApplyModel, onViewClusters, onFinishReview,
}: {
  summary: { roundNumber: number; modelVersion: string; labelsAdded: number; totalLabels: number; poolPairFlips: number; poolFlipRate: number | null; prevPoolFlipRate?: number | null | undefined; thresholdWeightDrift: number; currentF1: number; f1Ci95?: number | null | undefined; ci95?: { lower: number; upper: number } | null | undefined; nPerBand?: number | undefined; deltaF1?: number | undefined; isRetrained?: boolean | undefined };
  onRetrain?: (() => void) | undefined; isRetraining?: boolean | undefined; isStartingNext?: boolean | undefined; isApplying?: boolean | undefined; isAlreadyApplied?: boolean | undefined; hasFreshClusters?: boolean | undefined;
  isHoldout?: boolean | undefined; roundId?: string | null | undefined; onImportAnnotations?: (() => void) | undefined;
  onNextRound: () => void; onApplyModel: () => void; onViewClusters?: (() => void) | undefined; onFinishReview: () => void;
}): React.JSX.Element {
  const r = summary.poolFlipRate, okR = !isHoldout && r != null && Number.isFinite(r), isStab = !isHoldout && summary.isRetrained !== false && isLowFlipRate(r) && isLowFlipRate(summary.prevPoolFlipRate);
  const d = summary.thresholdWeightDrift, okD = !isHoldout && Number.isFinite(d), highDrift = okD && Math.abs(d) > 3.0;
  const f1Txt = Number.isFinite(summary.currentF1) && summary.currentF1 >= 0 ? summary.currentF1.toFixed(3) : '—';
  const hw = summary.f1Ci95, hasCi = isHoldout && typeof hw === 'number' && Number.isFinite(hw) && f1Txt !== '—';
  const ciSub = !hasCi || hw == null ? undefined : (summary.currentF1 - hw < 0 || summary.currentF1 + hw > 1 ? `[${Math.max(0, summary.ci95 ? summary.ci95.lower : summary.currentF1 - hw).toFixed(3)}, ${Math.min(1, summary.ci95 ? summary.ci95.upper : summary.currentF1 + hw).toFixed(3)}] (approx. 95% CI, delta method)` : `±${hw.toFixed(3)} (approx. 95% CI, delta method)`);
  const bandN = typeof summary.nPerBand === 'number' && summary.nPerBand > 0 ? summary.nPerBand : 250;
  const df1 = !isHoldout && typeof summary.deltaF1 === 'number' && Number.isFinite(summary.deltaF1) ? summary.deltaF1 : undefined;
  const flipsTxt = isHoldout || summary.isRetrained === false || !Number.isFinite(summary.poolPairFlips) ? '—' : summary.poolPairFlips.toLocaleString('en-US');
  const rateTxt = okR && r != null ? `${(r * 100).toFixed(2)}%` : '—', driftTxt = okD ? `${d > 0 ? '+' : ''}${d.toFixed(1)}` : '—';
  const added = Number.isFinite(summary.labelsAdded) ? summary.labelsAdded : 0, addedFmt = added.toLocaleString('en-US');
  const cards = isHoldout
    ? ([
        ['Pairs annotated', addedFmt, `Pairs annotated: ${addedFmt}`, undefined],
        ['Sampling design', `4 × ${bandN.toLocaleString('en-US')}`, `Sampling design: 4 by ${bandN.toLocaleString('en-US')} stratified bands`, undefined],
        ['Review mode', 'Blind', 'Review mode: Blind', undefined],
        ['Estimated HT F1', f1Txt, `Estimated Horvitz-Thompson F1: ${f1Txt}`, ciSub],
      ] as const)
    : ([
        ['Pool pair flips', flipsTxt, `Pool pair flips: ${flipsTxt}`, undefined],
        ['Pool flip rate', rateTxt, `Pool flip rate: ${rateTxt}`, undefined],
        ['Weight drift', driftTxt, `Weight drift: ${driftTxt}`, undefined],
        ['Estimated F1', f1Txt, `Estimated F1: ${f1Txt}`, df1 !== undefined ? `${df1 >= 0 ? '+' : ''}${df1.toFixed(3)} this round` : undefined],
      ] as const);

  return (
    <Paper withBorder p="md" radius="md" role="region" aria-label={`Review Round ${String(summary.roundNumber)} Summary`}>
      <Stack gap="md">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <Sparkles className="w-5 h-5 text-primary" />
            <Title order={2} size="sm">Review Round {summary.roundNumber} Complete</Title>
            {isHoldout && <Badge color="grape" variant="light" data-testid="holdout-quarantine-badge">Holdout Dataset (Quarantined from Training)</Badge>}
          </Group>
          <Badge variant="light" className="tabular-nums" aria-label={`${addedFmt} labels incorporated`}>+{addedFmt} Labels Incorporated</Badge>
        </Group>
        <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="sm" role="group" aria-label="Review round metrics">
          {cards.map(([title, val, aria, sub]) => (
            <Paper key={title} withBorder p="xs" aria-label={aria}>
              <Text size="xs" c="dimmed" fw={600}>{title}</Text>
              <Text fw={700} ff="monospace" size="lg" className="tabular-nums">{val}</Text>
              {sub && <Text size="xs" ff="monospace" className="tabular-nums">{sub}</Text>}
            </Paper>
          ))}
        </SimpleGrid>
        {isStab && <Alert color="teal" icon={<CheckCircle2 size={16} />} title="Stop guidance: model has stabilized" role="status" aria-label="Model stabilization guidance">Pool flip rate is under 1% ({rateTxt}) across 2 consecutive rounds. You can safely apply the model and proceed to export.</Alert>}
        {highDrift && <Alert color="orange" icon={<AlertTriangle size={16} />} title="Notice: Threshold Drift > 3.0 Points" role="alert" aria-label="High threshold drift alert">The decision threshold shifted by {d.toFixed(1)} match weight points.</Alert>}
        <Group justify="space-between" wrap="wrap" gap="xs" pt="xs">
          <Button size="xs" variant="default" onClick={onFinishReview}>{isHoldout ? 'View Holdout Evaluation' : 'Stop Reviewing'}</Button>
          {isHoldout ? (
            <Group gap="xs" wrap="wrap">
              {roundId && onImportAnnotations && <HoldoutWorksheetControls roundId={roundId} onImportAnnotations={onImportAnnotations} />}
              <Tooltip label="Holdout evaluation datasets are quarantined from model training to prevent data leakage. For generated stratified rounds, HT-expanded confusion totals are design-unbiased under the sampling assumptions while F1 and other ratio metrics are estimates covering blocker-generated eligible candidate pairs only—not all possible pairs or blocker recall.">
                <span className="inline-flex" data-testid="retrain-quarantine-tooltip-wrap">
                  <Button size="xs" data-testid="retrain-round-btn" disabled leftSection={<RefreshCw size={14} />}>Retrain Model</Button>
                </span>
              </Tooltip>
            </Group>
          ) : Boolean(onRetrain) && !summary.isRetrained ? (
            <Button size="xs" data-testid="retrain-round-btn" loading={isRetraining} leftSection={<RefreshCw size={14} />} onClick={onRetrain}>{isRetraining ? 'Retraining...' : 'Retrain Model'}</Button>
          ) : (
            <Group gap="xs">
              <Button size="xs" variant="default" loading={isStartingNext} disabled={isStartingNext} rightSection={<ArrowRight size={14} />} onClick={onNextRound}>Next Review Batch</Button>
              <Button size="xs" data-testid="apply-model-btn" loading={isApplying} disabled={isApplying} leftSection={<RotateCcw size={14} />} onClick={onApplyModel}>{isApplying ? 'Scoring & Clustering...' : (isAlreadyApplied ? `Score & Cluster Model v${summary.modelVersion}` : `Apply & Cluster Model v${summary.modelVersion}`)}</Button>
              {hasFreshClusters && onViewClusters && !isApplying && <Button size="xs" variant="default" data-testid="view-clusters-review-btn" rightSection={<ArrowRight size={14} />} onClick={onViewClusters}>View Clusters</Button>}
            </Group>
          )}
        </Group>
      </Stack>
    </Paper>
  );
}

export function PriorRoundsTable({
  roundsList, activeRoundId, onSelectRound, onHoldoutReady, onError,
}: {
  roundsList: ReviewRoundSchema[]; activeRoundId?: string | null | undefined;
  onSelectRound: (roundId: string, isHoldout: boolean) => void; onHoldoutReady: (roundId?: string | null) => void; onError?: ((msg: string) => void) | undefined;
}): React.JSX.Element {
  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="xs">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <Title order={2} size="sm">Prior Review Rounds</Title>
            <Badge variant="light" size="xs" className="tabular-nums">{roundsList.length.toLocaleString('en-US')} Round{roundsList.length > 1 ? 's' : ''}</Badge>
          </Group>
          <HoldoutSampleButton onHoldoutReady={onHoldoutReady} onError={onError} forceResample={roundsList.some((x) => isHoldoutRound(x))} />
        </Group>
        <Table striped highlightOnHover withTableBorder withColumnBorders fz="xs" aria-label="Prior review rounds table" data-testid="review-rounds-table">
          <Table.Thead>
            <Table.Tr><Table.Th>Round</Table.Th><Table.Th>Status</Table.Th><Table.Th>Model in → out</Table.Th><Table.Th ta="right" style={{ textAlign: 'right' }}>Pairs / labels</Table.Th><Table.Th ta="right" style={{ textAlign: 'right' }}>Pool flips</Table.Th><Table.Th ta="right" style={{ textAlign: 'right' }}>Flip rate</Table.Th></Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {roundsList.map((r, idx) => {
              const rWithNum = r as ReviewRoundSchema & { round_number?: number | undefined };
              const rNum = typeof rWithNum.round_number === 'number' ? rWithNum.round_number : roundsList.filter((x) => (x.started_at ?? '') <= (r.started_at ?? '')).length;
              const holdout = isHoldoutRound(r);
              const mIn = typeof r.model_in_version === 'string' && r.model_in_version ? r.model_in_version : '—', mOut = typeof r.model_out_version === 'string' && r.model_out_version ? r.model_out_version : '—';
              const flips = !holdout && typeof r.pool_pair_flips === 'number' ? r.pool_pair_flips.toLocaleString('en-US') : '—', rate = !holdout && typeof r.pool_flip_rate === 'number' ? `${(r.pool_flip_rate * 100).toFixed(2)}%` : '—';
              const pairsCount = Array.isArray(r.record_ids) ? r.record_ids.length : 0, labeled = typeof r.labeled_count === 'number' ? r.labeled_count : (typeof r.current_index === 'number' ? r.current_index : pairsCount);
              const isCurrent = Boolean(activeRoundId && r.id === activeRoundId);
              return (
                <Table.Tr key={r.id || idx}>
                  <Table.Td ff="monospace" fw={600} className="tabular-nums">
                    <Group gap={6} wrap="nowrap">
                      <span>Round {rNum}</span>
                      {holdout && <Badge size="xs" color="grape" variant="light">Holdout</Badge>}
                      {!isCurrent && r.id && r.status !== 'aborted' && <Button size="compact-xs" variant="subtle" onClick={() => onSelectRound(r.id, holdout)}>Open</Button>}
                    </Group>
                  </Table.Td>
                  <Table.Td><Badge size="xs" color={r.status === 'completed' ? 'teal' : r.status === 'ready_to_retrain' ? 'indigo' : r.status === 'in_progress' ? 'blue' : 'gray'}>{r.status}</Badge></Table.Td>
                  <Table.Td ff="monospace" className="tabular-nums">{mIn} → {mOut}</Table.Td>
                  <Table.Td ta="right" style={{ textAlign: 'right' }} ff="monospace" className="tabular-nums">{labeled.toLocaleString('en-US')} / {pairsCount.toLocaleString('en-US')}</Table.Td>
                  <Table.Td ta="right" style={{ textAlign: 'right' }} ff="monospace" className="tabular-nums">{flips}</Table.Td>
                  <Table.Td ta="right" style={{ textAlign: 'right' }} ff="monospace" className="tabular-nums">{rate}</Table.Td>
                </Table.Tr>
              );
            })}
          </Table.Tbody>
        </Table>
      </Stack>
    </Paper>
  );
}
