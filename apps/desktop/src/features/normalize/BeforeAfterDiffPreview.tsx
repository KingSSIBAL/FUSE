import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Badge, Button, Card, Group, NativeSelect, Text } from '@mantine/core';
import { Eye, RefreshCw } from 'lucide-react';
import { unwrap } from '@/api/client';
import {
  previewMacroApiV1NormalizeMacrosPreviewPost,
  previewSourceApiV1SourcesSourceNamePreviewGet
} from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { serializeStepForBackend, type MacroStepType } from './useMacroPipeline';

export interface BeforeAfterDiffPreviewProps {
  column?: string | undefined;
  outputColumn?: string | undefined;
  steps?: Array<{ type: string; params?: Record<string, unknown> | undefined }> | undefined;
  sampleValues?: string[] | undefined;
  availableSources?: string[] | undefined;
  selectedSource?: string | undefined;
  onSelectSource?: ((source: string) => void) | undefined;
  refreshVersion?: number | undefined;
}

const DEFAULT_SAMPLES = [
  '  JOHN DOE  ',
  'jane.smith@example.com',
  'Acme Corp, Inc.',
  '123  Main   Street',
  "Dr. Robert O'Connor Jr."
];

export function BeforeAfterDiffPreview({
  column,
  outputColumn,
  steps,
  sampleValues,
  availableSources,
  selectedSource,
  onSelectSource,
  refreshVersion,
}: BeforeAfterDiffPreviewProps = {}): React.JSX.Element {
  const { client } = useEngine();
  const [diffs, setDiffs] = useState<Array<{
    id: string;
    raw: string |
    null;
    norm: string |
    null;
    changed: boolean
  }>>([]),
    [isLoading, setIsLoading] = useState(false),
    [previewError, setPreviewError] = useState<string |
      null>(null),
    [usingDefaultSamples, setUsingDefaultSamples] = useState(false);
  const cacheRef = useRef<Record<string, string[]>>({}),
    prevStepsRef = useRef<string |
      null>(null),
    prevRefreshRef = useRef(refreshVersion),
    reqSeqRef = useRef(0),
    abortRef = useRef<AbortController |
      null>(null);
  const activeSource = selectedSource ||
    availableSources?.[0] ||
    '',
    serSteps = JSON.stringify(steps ??
      []),
    serSamples = JSON.stringify(sampleValues ??
      []);

  const fetchPreview = useCallback(async (signal?: AbortSignal, force = false) => {
    if (!client) return;
    const seq = ++reqSeqRef.current;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const onAbort = () => controller.abort();
    if (signal) {
      if (signal.aborted)
        controller.abort(); else
        signal.addEventListener(
          'abort',
          onAbort,
          { once: true }
        );
    }
    const activeSignal = controller.signal;
    setIsLoading(true);
    setPreviewError(null);
    const targetCol = column || 'name', targetOut = outputColumn || `${targetCol}_norm`;
    const activeSteps = (JSON.parse(serSteps) as Array<{
      type: string;
      params?: Record<string, unknown> |
      undefined
    }>).map((s) => {
      const {
        type,
        params
      } = serializeStepForBackend({
        stepType: s.type as MacroStepType,
        enabled: true,
        ...(s.params
          ? { params: s.params }
          : {})
      });
      return { type, params };
    });
    let samples = JSON.parse(serSamples) as string[];
    if (samples.length === 0 && column && activeSource) {
      const key = `${activeSource}:${column}`;
      if (!force && cacheRef.current[key]) samples = cacheRef.current[key] ?? [];
      else {
        const res = await previewSourceApiV1SourcesSourceNamePreviewGet(
          activeSource,
          { limit: 50 },
          {
            client,
            signal: activeSignal
          }
        ).then(unwrap).catch(() => null);
        if (activeSignal.aborted ||
          seq !== reqSeqRef.current) {
          signal?.removeEventListener(
            'abort',
            onAbort
          );
          return;
        }
        const dist = Array.from(new Set((res?.rows ??
          []).map((r) => r[column]).filter((v): v is string |
            number |
            boolean => typeof v === 'string' ||
            typeof v === 'number' ||
            typeof v === 'boolean').map(String))).slice(
              0,
              8
            );
        if (dist.length > 0) { cacheRef.current[key] = dist; samples = dist; }
      }
    }
    const usingFallback = samples.length === 0;
    if (usingFallback) samples = DEFAULT_SAMPLES;
    try {
      const res = unwrap(
        await previewMacroApiV1NormalizeMacrosPreviewPost(
          {
            macro: {
              id: 'preview_macro',
              name: 'Preview',
              input_column: targetCol,
              output_column: targetOut,
              steps: activeSteps
            },
            sample_values: samples
          },
          { client, signal: activeSignal },
        ),
      );
      if (activeSignal.aborted || seq !== reqSeqRef.current || !res) return;
      const pairs = Array.isArray(res.rows) &&
        res.rows.length > 0
        ? res.rows.map((r) => [
          r.input_value ??
          null,
          r.output_value ??
          null
        ] as const)
        : (res.input_values ??
          []).map((
            raw,
            i
          ) => [
            raw ??
            null,
            res.output_values?.[i] ??
            null
          ] as const);
      setUsingDefaultSamples(usingFallback);
      setDiffs(pairs.map(([raw, norm], i) => ({ id: `p_${String(i)}`, raw, norm, changed: raw !== norm })));
    } catch (err: unknown) {
      if (!activeSignal.aborted &&
        seq === reqSeqRef.current &&
        !(err instanceof Error &&
          (err.name === 'AbortError' ||
            err.message.includes('aborted'))))
        setPreviewError(`Preview invalid: ${err instanceof Error
          ? err.message
          : String(err)}`);
    }
    finally {
      signal?.removeEventListener(
        'abort',
        onAbort
      );
      if (!activeSignal.aborted &&
        seq === reqSeqRef.current)
        setIsLoading(false);
    }
  }, [client, column, outputColumn, activeSource, serSteps, serSamples]);

  useEffect(() => {
    if (!client) return;
    const c = new AbortController();
    const stepsChanged = prevStepsRef.current !== null && prevStepsRef.current !== serSteps;
    const refreshChanged = prevRefreshRef.current !== refreshVersion;
    prevStepsRef.current = serSteps;
    prevRefreshRef.current = refreshVersion;
    const abortAll = () => { c.abort(); abortRef.current?.abort(); reqSeqRef.current += 1; };
    if (!stepsChanged || refreshChanged) { void fetchPreview(c.signal); return abortAll; }
    const t = setTimeout(() => { void fetchPreview(c.signal); }, 250);
    return () => { clearTimeout(t); abortAll(); };
  }, [client, serSteps, refreshVersion, fetchPreview]);

  const changed = diffs.filter((d) => d.changed).length, pct = diffs.length > 0 ? (changed / diffs.length) * 100 : 0;
  const renderVal = (
    v: string |
      null,
    hi: boolean
  ) => v === null
      ? <span className="italic text-muted-foreground">NULL</span>
      : v === ''
        ? <span className="italic text-muted-foreground">&quot;&quot; (empty)</span>
        : <span className={`px-2 py-0.5 rounded border font-mono ${hi
          ? 'bg-primary-tint border-primary/40 text-primary font-bold'
          : 'bg-card border-border'}`}>
          {v}
        </span>;

  return (
    <Card withBorder padding="sm" radius="md">
      <Group justify="space-between" pb="xs" mb="xs" className="border-b border-border">
        <Group gap="xs">
          <Eye className="w-4 h-4 text-primary" /><Text
            size="sm"
            fw={600}
          >Live Before / After Normalization Diff Preview</Text>
          {availableSources &&
            availableSources.length > 1 &&
            <NativeSelect
              size="xs"
              aria-label="Preview sample source"
              value={activeSource}
              data={availableSources.map((s) => ({
                value: s,
                label: `Source: ${s}`
              }))}
              onChange={(e) => onSelectSource?.(e.currentTarget.value)}
            />}
        </Group>
        <Group gap="sm">
          <Text
            size="xs"
            c="dimmed"
            className="font-mono"
          >Changed Ratio: <strong className="text-primary">{pct.toFixed(0)}%</strong> ({changed}/{diffs.length})</Text>
          <Button
            size="compact-xs"
            variant="default"
            leftSection={<RefreshCw className={`w-3 h-3 ${isLoading
              ? 'animate-spin'
              : ''}`} />}
            disabled={isLoading}
            onClick={() => void fetchPreview(
              undefined,
              true
            )}
          >Refresh Sample</Button>
        </Group>
      </Group>
      {previewError &&
        <div
          role="alert"
          data-testid="macro-preview-error"
          className="mb-2 px-2.5 py-1.5 rounded border border-destructive/40 bg-destructive-tint text-xs text-destructive"
        >
          {previewError}
        </div>}
      {diffs.length > 0 ? (
        <div
          role="table"
          aria-label="Normalization before and after diff preview"
          className="divide-y divide-border border border-border rounded-lg overflow-hidden text-xs"
        >
          <div
            role="row"
            className="bg-muted/40 p-2 px-3 grid grid-cols-12 gap-2 text-muted-foreground font-semibold"
          >
            <div
              role="columnheader"
              className="col-span-5 flex items-center gap-1.5"
            >
              <span>Raw Input Value</span>
              {usingDefaultSamples &&
                <Badge
                  size="xs"
                  variant="outline"
                >sample</Badge>}
            </div>
            <div
              role="columnheader"
              className="col-span-2 text-center"
            >Status</div>
            <div
              role="columnheader"
              className="col-span-5"
            >Normalized Canonical Output</div>
          </div>
          {diffs.map((r) => (
            <div
              key={r.id}
              role="row"
              className={`p-2 px-3 grid grid-cols-12 gap-2 items-center ${r.changed
                ? 'bg-primary-tint/20'
                : ''}`}
            >
              <div role="cell" className="col-span-5 truncate">{renderVal(r.raw, false)}</div>
              <div
                role="cell"
                className="col-span-2 text-center"
              >
                <Badge
                  size="xs"
                  variant="light"
                  color={r.changed
                    ? 'teal'
                    : 'gray'}
                >
                  {r.changed
                    ? 'MOD'
                    : 'EQ'}
                </Badge>
              </div>
              <div role="cell" className="col-span-5 truncate">{renderVal(r.norm, r.changed)}</div>
            </div>
          ))}
        </div>
      ) : <div className="p-6 text-center rounded-lg bg-muted/40 border border-border text-xs text-muted-foreground">
        {isLoading
          ? 'Loading live normalization preview...'
          : 'No preview transformations available.'}
      </div>}
    </Card>
  );
}
