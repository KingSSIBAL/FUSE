import React, { useContext, useEffect, useRef, useState } from 'react';
import { Badge, Button, Group, NativeSelect, Paper, Text } from '@mantine/core';
import { QueryClientContext } from '@tanstack/react-query';
import { CheckCircle2, GitMerge, ArrowLeft, PlusCircle } from 'lucide-react';
import { unwrap } from '@/api/client';
import {
  listBridgeItemsApiV1OutputsBridgesGet,
  resolveBridgeApiV1OutputsBridgesBridgeIdResolvePost,
} from '@/api/generated/endpoints';
import type { BridgeItemResponse, BridgeResolveRequest } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { showToast } from '@/lib/toast';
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

function extractBridgeList(raw: unknown): RawBridgeItem[] {
  if (Array.isArray(raw)) return raw as RawBridgeItem[];
  if (raw && typeof raw === 'object') {
    const rec = raw as { bridges?: unknown; items?: unknown };
    if (Array.isArray(rec.bridges)) return rec.bridges as RawBridgeItem[];
    if (Array.isArray(rec.items)) return rec.items as RawBridgeItem[];
  }
  return [];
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
  const { client, status: engineStatus } = useEngine();
  const qc = useContext(QueryClientContext);
  const [candidates, setCandidates] = useState<BridgeCandidateOption[]>([]);
  const [selectedClusterId, setSelectedClusterId] = useState('');
  const [resolvingAction, setResolvingAction] = useState<BridgeResolveRequest['action'] | null>(null);
  const [resolvedAction, setResolvedAction] = useState<BridgeResolveRequest['action'] | null>(null);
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
    const seq = ++seqRef.current;
    const reqProject = useUIStore.getState().currentProjectId;
    const isStale = () =>
      ctrl.signal.aborted ||
      !mountedRef.current ||
      seq !== seqRef.current ||
      useUIStore.getState().currentProjectId !== reqProject;
    void listBridgeItemsApiV1OutputsBridgesGet(
      modelVersion ? { model_version: modelVersion } : undefined,
      { client, signal: ctrl.signal },
    )
      .then((resp) => {
        const res = unwrap(resp);
        if (isStale() || !res) return;
        const list = extractBridgeList(res);
        const found = list.find((it) => it.id === bridgeId);
        if (!found) return;
        const ids = Array.from(new Set((found.candidate_cluster_ids ?? []).map((c) => c.trim()).filter(Boolean)));
        setCandidates(
          ids.map((id) => {
            const w = found.match_weights?.[id];
            return typeof w === 'number' && Number.isFinite(w) ? { id, matchWeight: w } : { id };
          }),
        );
        setSelectedClusterId((prev) => (prev && ids.includes(prev) ? prev : (ids[0] ?? '')));
      })
      .catch(() => {});
    return () => ctrl.abort();
  }, [client, engineStatus, bridgeId, modelVersion, currentProjectId, mountedRef, seqRef]);

  const effectiveClusterId = candidates.some((c) => c.id === selectedClusterId)
    ? selectedClusterId
    : (candidates[0]?.id ?? '');
  const selectData =
    candidates.length > 0
      ? candidates.map((c) => ({
        value: c.id,
        label:
          scoresVisible && c.matchWeight !== undefined
            ? `Cluster ${c.id} (${c.matchWeight >= 0 ? `+${c.matchWeight.toFixed(1)}` : c.matchWeight.toFixed(1)})`
            : `Cluster ${c.id}`,
      }))
      : [{ value: '', label: 'No candidate clusters' }];

  const handleResolve = async (action: BridgeResolveRequest['action']) => {
    if (!client || !bridgeId || !mountedRef.current || resolvingRef.current || resolvedAction !== null) return;
    if ((action === 'merge' && candidates.length < 2) || (action === 'attach' && !effectiveClusterId)) return;
    const seq = ++seqRef.current;
    const reqProject = useUIStore.getState().currentProjectId;
    const isStale = () =>
      !mountedRef.current || seq !== seqRef.current || useUIStore.getState().currentProjectId !== reqProject;
    resolvingRef.current = true;
    setResolvingAction(action);
    try {
      const payload: BridgeResolveRequest = {
        action,
        ...(action === 'attach' ? { target_cluster_id: effectiveClusterId } : {}),
      };
      await resolveBridgeApiV1OutputsBridgesBridgeIdResolvePost(bridgeId, payload, { client });
      if (isStale()) return;
      setResolvedAction(action);
      for (const queryKey of [
        queryKeys.outputs.all,
        queryKeys.dashboard.all,
        queryKeys.charts.all,
        queryKeys.predict.all,
        queryKeys.tables.all,
      ]) {
        void qc?.invalidateQueries({ queryKey });
      }
      showToast.success(`Resolved bridge record ${bridgeId}.`);
      onResolved?.(bridgeId, action);
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Failed to resolve bridge record', e);
    } finally {
      if (seq === seqRef.current && useUIStore.getState().currentProjectId === reqProject) {
        resolvingRef.current = false;
        if (mountedRef.current) setResolvingAction(null);
      }
    }
  };

  const busy = resolvingAction !== null;
  const done = resolvedAction !== null;
  return (
    <Paper withBorder p="xs" radius="md" data-testid="bridge-inspection-banner">
      <Group justify="space-between" wrap="wrap" gap="xs">
        <Group gap="xs" wrap="wrap">
          <Badge color="blue" variant="light" size="xs" data-testid="bridge-inspection-badge">
            Bridge Candidate Inspection
          </Badge>
          {bridgeId ? <Text size="xs" ff="monospace">Bridge ID: {bridgeId}</Text> : null}
          {done ? (
            <Badge
              color="teal"
              variant="light"
              size="xs"
              leftSection={<CheckCircle2 size={12} />}
              data-testid="bridge-resolved-badge"
            >
              Resolved ({resolvedAction.replace('_', ' ')})
            </Badge>
          ) : (
            <Text size="xs" c="dimmed">
              Inspect candidate pairs and resolve clusters directly in Focus Mode.
            </Text>
          )}
        </Group>
        <Group gap="xs" wrap="wrap">
          {bridgeId ? (
            <>
              <NativeSelect
                size="xs"
                aria-label="Target cluster for bridge attachment"
                data-testid="bridge-attach-cluster-select"
                disabled={busy || done || candidates.length === 0}
                data={selectData}
                value={effectiveClusterId}
                onChange={(e) => setSelectedClusterId(e.currentTarget.value)}
              />
              <Button
                size="xs"
                variant="default"
                data-testid="bridge-resolve-attach-btn"
                loading={resolvingAction === 'attach'}
                disabled={busy || done || !effectiveClusterId}
                onClick={() => void handleResolve('attach')}
              >
                Attach to cluster
              </Button>
              <Button
                size="xs"
                variant="light"
                color="teal"
                data-testid="bridge-resolve-merge-btn"
                loading={resolvingAction === 'merge'}
                disabled={busy || done || candidates.length < 2}
                leftSection={<GitMerge size={14} />}
                onClick={() => void handleResolve('merge')}
              >
                Merge clusters
              </Button>
              <Button
                size="xs"
                variant="default"
                data-testid="bridge-resolve-new-cluster-btn"
                loading={resolvingAction === 'new_cluster'}
                disabled={busy || done}
                leftSection={<PlusCircle size={14} />}
                onClick={() => void handleResolve('new_cluster')}
              >
                Create new cluster
              </Button>
            </>
          ) : null}
          <Button
            size="xs"
            variant="default"
            data-testid="return-to-bridge-queue-btn"
            leftSection={<ArrowLeft size={14} />}
            onClick={onReturn}
          >
            Return to Bridge Queue
          </Button>
        </Group>
      </Group>
    </Paper>
  );
}
