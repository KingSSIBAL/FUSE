import React, { useCallback, useEffect, useState } from 'react';
import { Badge, Button, Card, Group, NativeSelect, NumberInput, Stack, Switch, Text } from '@mantine/core';
import { GitBranch, Sparkles } from 'lucide-react';
import { unwrap } from '@/api/client';
import {
  getMetablockingConfigApiV1BlockingMetablockingGet,
  previewMetablockingApiV1BlockingMetablockingPreviewPost,
  saveMetablockingConfigApiV1BlockingMetablockingPut,
} from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';

export interface MetablockingPreviewResult {
  edge_reduction_pct: number;
  raw_pairs: number;
  kept_pairs: number;
  method: 'arcs_rcnp' | 'cbs_cnp';
  k: number;
  max_block_size: number;
}

interface MetablockingConfigDto {
  enabled: boolean;
  method: 'arcs_rcnp' | 'cbs_cnp';
  k: number;
  max_block_size: number;
}

export interface MetablockingRuleRef {
  id: string;
  sql: string;
  description: string;
  enabled: boolean;
  arraysToExplode?: string[] | undefined;
}

export function MetablockingPanel({
  rules,
  disabled = false,
}: {
  rules: readonly MetablockingRuleRef[];
  disabled?: boolean | undefined;
}): React.JSX.Element {
  const { client } = useEngine();
  const [enabled, setEnabled] = useState(false);
  const [method, setMethod] = useState<'arcs_rcnp' | 'cbs_cnp'>('arcs_rcnp');
  const [k, setK] = useState<number>(15);
  const [maxBlockSize, setMaxBlockSize] = useState<number>(400);
  const [loading, setLoading] = useState(false);
  const [preview, setPreview] = useState<MetablockingPreviewResult | null>(null);

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    setEnabled(false);
    setMethod('arcs_rcnp');
    setK(15);
    setMaxBlockSize(400);
    setLoading(false);
    setPreview(null);
  });

  useEffect(() => {
    if (!client) return;
    const isProjectStale = captureGuard();
    let cancelled = false;
    void getMetablockingConfigApiV1BlockingMetablockingGet({ client })
      .then((resp) => {
        const data = unwrap(resp);
        if (cancelled || isProjectStale() || !data) return;
        setEnabled(Boolean(data.enabled));
        setMethod(data.method === 'cbs_cnp' ? 'cbs_cnp' : 'arcs_rcnp');
        if (typeof data.k === 'number' && Number.isFinite(data.k)) setK(data.k);
        if (typeof data.max_block_size === 'number' &&
          Number.isFinite(data.max_block_size))
          setMaxBlockSize(data.max_block_size);
      })
      .catch(() => { /* keep defaults if config endpoint unavailable */ });
    return () => { cancelled = true; };
  }, [captureGuard, client, selectedProject]);

  const persistConfig = useCallback((next: MetablockingConfigDto) => {
    if (!client) return;
    const isProjectStale = captureGuard();
    markDownstreamStale('blocking', 'Meta-blocking config modified');
    void saveMetablockingConfigApiV1BlockingMetablockingPut(next, { client }).catch((err: unknown) => {
      if (!isProjectStale()) showToast.problem('Failed to save meta-blocking settings', err);
    });
  }, [captureGuard, client]);

  const runPreview = useCallback(async () => {
    if (!client) return;
    const isProjectStale = captureGuard();
    setLoading(true);
    try {
      const payload = {
        enabled,
        method,
        k: Math.max(1, Math.round(k)),
        max_block_size: Math.max(2, Math.round(maxBlockSize)),
        rules: rules.map((r) => ({
          id: r.id,
          rule_sql: r.sql,
          description: r.description,
          enabled: r.enabled,
          arrays_to_explode: r.arraysToExplode ?? null,
        })),
      };
      const data = unwrap(await previewMetablockingApiV1BlockingMetablockingPreviewPost(payload, { client }));
      if (!isProjectStale()) setPreview(data);
    } catch (err: unknown) {
      if (!isProjectStale()) showToast.problem('Meta-blocking preview failed', err);
    } finally {
      if (!isProjectStale()) setLoading(false);
    }
  }, [captureGuard, client, enabled, k, maxBlockSize, method, rules]);

  return (
    <Card withBorder radius="md" padding="xs" data-testid="metablocking-panel">
      <Stack gap="xs">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <GitBranch size={14} aria-hidden="true" style={{ color: 'var(--mantine-color-blue-text)' }} />
            <Text size="xs" fw={600}>Meta-Blocking Graph Pruning (ARCS RCNP)</Text>
            {preview ? (
              <Badge
                size="xs"
                variant="light"
                color={preview.edge_reduction_pct > 0 ? 'teal' : 'gray'}
                data-testid="metablocking-reduction-badge"
              >
                -{preview.edge_reduction_pct.toFixed(1)}% edges ({preview.kept_pairs.toLocaleString()} / {preview.raw_pairs.toLocaleString()} pairs)
              </Badge>
            ) : null}
          </Group>
          <Group gap="xs">
            <Switch
              size="xs"
              label="Enable ARCS RCNP"
              aria-label="Enable ARCS RCNP meta-blocking"
              checked={enabled}
              disabled={disabled}
              onChange={(e) => {
                const nextEnabled = e.currentTarget.checked;
                setEnabled(nextEnabled);
                persistConfig({
                  enabled: nextEnabled,
                  method,
                  k: Math.max(
                    1,
                    Math.round(k)
                  ),
                  max_block_size: Math.max(
                    2,
                    Math.round(maxBlockSize)
                  )
                });
              }}
            />
            <Button
              size="compact-xs"
              variant="light"
              leftSection={<Sparkles size={12} aria-hidden="true" />}
              loading={loading}
              disabled={disabled || !client}
              data-testid="metablocking-preview-btn"
              onClick={() => { void runPreview(); }}
            >
              Preview Pruning
            </Button>
          </Group>
        </Group>
        {enabled ? (
          <Group grow align="flex-end" gap="xs" wrap="wrap">
            <NativeSelect
              size="xs"
              label="Pruning method"
              aria-label="Meta-blocking pruning method"
              value={method}
              disabled={disabled}
              data={[
                { value: 'arcs_rcnp', label: 'ARCS RCNP (Reciprocal Top-K)' },
                { value: 'cbs_cnp', label: 'CBS CNP (Common Blocks Top-K)' },
              ]}
              onChange={(e) => {
                const nextMethod = e.currentTarget.value === 'cbs_cnp' ? 'cbs_cnp' : 'arcs_rcnp';
                setMethod(nextMethod);
                persistConfig({
                  enabled,
                  method: nextMethod,
                  k: Math.max(
                    1,
                    Math.round(k)
                  ),
                  max_block_size: Math.max(
                    2,
                    Math.round(maxBlockSize)
                  )
                });
              }}
            />
            <NumberInput
              size="xs"
              label="Top-K neighbors (k)"
              aria-label="Meta-blocking top-k"
              min={1}
              max={500}
              value={k}
              disabled={disabled}
              onChange={(val) => {
                if (typeof val === 'number' && Number.isFinite(val)) setK(Math.max(1, Math.round(val)));
              }}
              onBlur={() => {
                persistConfig({
                  enabled,
                  method,
                  k: Math.max(
                    1,
                    Math.round(k)
                  ),
                  max_block_size: Math.max(
                    2,
                    Math.round(maxBlockSize)
                  )
                });
              }}
            />
            <NumberInput
              size="xs"
              label="Max block size"
              aria-label="Meta-blocking max block size"
              min={2}
              max={50000}
              value={maxBlockSize}
              disabled={disabled}
              onChange={(val) => {
                if (typeof val === 'number' && Number.isFinite(val)) setMaxBlockSize(Math.max(2, Math.round(val)));
              }}
              onBlur={() => {
                persistConfig({
                  enabled,
                  method,
                  k: Math.max(
                    1,
                    Math.round(k)
                  ),
                  max_block_size: Math.max(
                    2,
                    Math.round(maxBlockSize)
                  )
                });
              }}
            />
          </Group>
        ) : null}
      </Stack>
    </Card>
  );
}
