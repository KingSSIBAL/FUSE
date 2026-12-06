import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { Alert, Badge, Button, Card, Group, NativeSelect, Stack, Text, TextInput, Title } from '@mantine/core';
import { Check, Link2, Save, Unlink } from 'lucide-react';
import { unwrap, type ApiClient } from '@/api/client';
import {
  getProjectConfigApiV1ProjectsConfigGet,
  getTableSchemaApiV1TablesTableNameSchemaGet,
  updateSourceMappingApiV1SourcesMappingPut,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { isGroundTruthOrInternalColumn, markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';

interface ColumnMappingPair {
  id: string;
  sourceLCol: string;
  sourceRCol: string;
  canonicalName: string;
  semanticType: string;
  isMapped: boolean;
}

const sanitizeCanon = (raw: string, fb: string): string =>
  (raw.trim() || fb).replace(/[^A-Za-z0-9_]/g, '_').replace(/^([0-9])/, 'col_$1');

async function resolveSchemaCols(
  client: ApiClient,
  src: string,
  rawCols?: string[],
  fb: string[] = []
): Promise<string[]> {
  const clean = (cols: string[]) => cols.filter((c) => c !== '__row' && !isGroundTruthOrInternalColumn(c));
  const cfgCols = clean(rawCols ?? []);
  if (cfgCols.length > 0) return cfgCols;
  const s = await getTableSchemaApiV1TablesTableNameSchemaGet(src, { client }).then(unwrap)
    .catch(() => getTableSchemaApiV1TablesTableNameSchemaGet(`src_${src}`, { client }).then(unwrap).catch(() => null));
  const raw = s?.columns?.map((c) => c.name);
  return clean(raw && raw.length > 0 ? raw : fb);
}

// eslint-disable-next-line react-refresh/only-export-components
export function buildLoadedPairs(
  colsL: string[],
  existingL: Record<string, string>,
  existingR: Record<string, string>,
  colsR: string[] = []
): ColumnMappingPair[] {
  const validColsL = colsL.filter((c) => Boolean(c) &&
    !isGroundTruthOrInternalColumn(c)),
    validSetL = new Set(validColsL);
  const validColsR = colsR.filter((c) => Boolean(c) && !isGroundTruthOrInternalColumn(c));
  const rByLow = new Map(validColsR.map((c) => [c.toLowerCase(), c]));
  const canonL: Record<string, string> = {}, canonR: Record<string, string> = {};
  for (const [c, k] of Object.entries(existingL))
    if (c &&
      k &&
      !isGroundTruthOrInternalColumn(c) &&
      !isGroundTruthOrInternalColumn(k))
      canonL[k] = c;
  for (const [c, k] of Object.entries(existingR))
    if (c &&
      k &&
      !isGroundTruthOrInternalColumn(c) &&
      !isGroundTruthOrInternalColumn(k))
      canonR[k] = c;
  const claimedL = new Set(Object.values(canonL)),
    claimedR = new Set(Object.values(canonR)),
    pairs: ColumnMappingPair[] = [];
  const hasSavedR = Object.keys(canonR).length > 0;
  for (const canon of new Set([...Object.keys(canonL), ...Object.keys(canonR)])) {
    if (isGroundTruthOrInternalColumn(canon)) continue;
    const leftCol = canonL[canon] ?? (validSetL.has(canon) && !claimedL.has(canon) ? canon : '');
    if (!leftCol) continue;
    claimedL.add(leftCol);
    const autoR = !hasSavedR ? (rByLow.get(canon.toLowerCase()) ?? rByLow.get(leftCol.toLowerCase())) : undefined;
    const matchedR = canonR[canon] ?? (autoR && !claimedR.has(autoR) ? autoR : '');
    if (matchedR) claimedR.add(matchedR);
    pairs.push({
      id: `m_${String(pairs.length)}`,
      sourceLCol: leftCol,
      sourceRCol: matchedR,
      canonicalName: canon,
      semanticType: 'text',
      isMapped: Boolean(matchedR)
    });
  }
  for (const col of validColsL) {
    if (claimedL.has(col)) continue;
    const autoR = !hasSavedR ? rByLow.get(col.toLowerCase()) : undefined;
    const matchedR = autoR && !claimedR.has(autoR) ? autoR : '';
    if (matchedR) claimedR.add(matchedR);
    pairs.push({
      id: `m_${String(pairs.length)}`,
      sourceLCol: col,
      sourceRCol: matchedR,
      canonicalName: col,
      semanticType: 'text',
      isMapped: Boolean(matchedR)
    });
  }
  return pairs;
}

function findDuplicateRightColumns(pairs: ColumnMappingPair[]): string[] {
  const seen = new Set<string>(), dupes = new Set<string>();
  for (const m of pairs)
    if (m.isMapped &&
      m.sourceLCol &&
      m.sourceRCol) {
      if (seen.has(m.sourceRCol))
        dupes.add(m.sourceRCol); else
        seen.add(m.sourceRCol);
    }
  return Array.from(dupes);
}

function pairsToMappingRecords(pairs: ColumnMappingPair[]): {
  mappingL: Record<string, string>;
  mappingR: Record<string, string>
} {
  const mappingL: Record<string, string> = {}, mappingR: Record<string, string> = {};
  for (const m of pairs)
    if (m.isMapped &&
      m.sourceLCol &&
      m.sourceRCol) {
      const canon = sanitizeCanon(
        m.canonicalName,
        m.sourceLCol
      );
      mappingL[m.sourceLCol] = canon;
      mappingR[m.sourceRCol] = canon;
    }
  return { mappingL, mappingR };
}

export function ColumnMappingEditor(): React.JSX.Element {
  const { client } = useEngine();
  const queryClient = useQueryClient();
  const doneAt = useJobProgressStore((s) => (s.status === 'done' ? s.lastUpdated : 0));
  const [mappings, setMappings] = useState<ColumnMappingPair[]>([]),
    [sourceNames, setSourceNames] = useState({
      left: '',
      right: ''
    });
  const [secondarySources, setSecondarySources] = useState<string[]>([]),
    [availableRCols, setAvailableRCols] = useState<string[]>([]);
  const [isSaving, setIsSaving] = useState(false), [isSingleSource, setIsSingleSource] = useState(false);
  const leftRef = useRef<Record<string, string>>({}),
    spokesRef = useRef<Record<string, Record<string, string>>>({}),
    dirtyRef = useRef(false),
    rightRef = useRef('');
  const loadSeqRef = useRef(0),
    saveSeqRef = useRef(0),
    editSeqRef = useRef(0),
    savingRef = useRef(false),
    prevDoneAtRef = useRef(doneAt);
  rightRef.current = sourceNames.right;

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    loadSeqRef.current += 1;
    saveSeqRef.current += 1;
    editSeqRef.current = 0;
    savingRef.current = false;
    setIsSaving(false);
    setMappings([]);
    setSecondarySources([]);
    setAvailableRCols([]);
    leftRef.current = {};
    spokesRef.current = {};
    dirtyRef.current = false;
  });

  const loadMappings = useCallback(async (targetR?: string) => {
    if (!client) return;
    const isProjStale = captureGuard(), seq = ++loadSeqRef.current;
    try {
      const sources = unwrap(await getProjectConfigApiV1ProjectsConfigGet({ client }))?.sources ?? [];
      if (isProjStale() || seq !== loadSeqRef.current) return;
      if (sources.length < 2) {
        setIsSingleSource(true);
        setSecondarySources([]);
        setSourceNames({
          left: sources[0]?.name ??
            'default',
          right: ''
        });
        setMappings([]);
        return;
      }
      setIsSingleSource(false);
      const srcLObj = sources[0],
        srcL = srcLObj?.name ??
          'source_1',
        spokes = sources.slice(1).map((s) => s.name).filter((n): n is string => typeof n === 'string' &&
          n.length > 0);
      leftRef.current = { ...(srcLObj?.mapping ?? {}) };
      setSecondarySources(spokes);
      spokesRef.current = Object.fromEntries(sources.slice(1).filter((s): s is typeof s &
      { name: string } => typeof s.name === 'string' &&
        s.name.length > 0).map((s) => [
          s.name,
          {
            ...(s.mapping ??
              {})
          }
        ] as const));
      const activeR = targetR &&
        spokes.includes(targetR)
        ? targetR
        : (spokes[0] ??
          'source_2'),
        srcRObj = sources.find((s) => s.name === activeR) ??
          sources[1];
      setSourceNames({ left: srcL, right: activeR });
      const [colsL, colsR] = await Promise.all([
        resolveSchemaCols(
          client,
          srcL,
          srcLObj?.columns ??
          undefined,
          Object.keys(srcLObj?.mapping ??
            {})
        ),
        resolveSchemaCols(
          client,
          activeR,
          srcRObj?.columns ??
          undefined,
          Object.keys(srcRObj?.mapping ??
            {})
        )
      ]);
      if (isProjStale() || seq !== loadSeqRef.current) return;
      setAvailableRCols(colsR);
      setMappings(buildLoadedPairs(
        colsL,
        srcLObj?.mapping ??
        {},
        srcRObj?.mapping ??
        {},
        colsR
      ));
    } catch { if (!isProjStale() && seq === loadSeqRef.current) setMappings([]); }
  }, [client, captureGuard]);

  useEffect(() => {
    loadSeqRef.current += 1;
    setMappings([]);
    setSecondarySources([]);
    setAvailableRCols([]);
    leftRef.current = {};
    spokesRef.current = {};
    dirtyRef.current = false;
    void loadMappings();
  }, [loadMappings, selectedProject]);
  useEffect(() => {
    const prev = prevDoneAtRef.current;
    prevDoneAtRef.current = doneAt;
    if (doneAt > 0 &&
      doneAt !== prev &&
      !dirtyRef.current &&
      !savingRef.current)
      void loadMappings(rightRef.current ||
        undefined);
  }, [doneAt, loadMappings]);
  const duplicateRCols = useMemo(() => findDuplicateRightColumns(mappings), [mappings]);

  const handleSaveMappings = async () => {
    if (savingRef.current) return;
    if (!client ||
      !sourceNames.left ||
      !sourceNames.right) {
      showToast.error('Two data sources must be present to save cross-source mappings.');
      return;
    }
    if (duplicateRCols.length > 0) {
      showToast.error(`Duplicate target column mapping (${duplicateRCols.join(', ')}).`);
      return;
    }
    const leftName = sourceNames.left, rightName = sourceNames.right;
    const { mappingL, mappingR } = pairsToMappingRecords(mappings);
    const nextSpokes = { ...spokesRef.current, [rightName]: mappingR }, mergedL = { ...leftRef.current, ...mappingL };
    for (const m of mappings) {
      const canon = sanitizeCanon(m.canonicalName, m.sourceLCol);
      if (!m.isMapped &&
        !Object.entries(nextSpokes).some(([sp, map]) => sp !== rightName &&
          (Object.values(map).includes(canon) ||
            Object.values(map).includes(m.canonicalName))))
        delete mergedL[m.sourceLCol];
    }
    const activeCanons = mappings.filter((m) => m.isMapped &&
      m.sourceLCol &&
      m.sourceRCol).map((m) => sanitizeCanon(
        m.canonicalName,
        m.sourceLCol
      ));
    if (activeCanons.some((c) => c.toLowerCase() === '__row') ||
      Object.values(mergedL).some((c) => c.toLowerCase() === '__row')) {
      showToast.error('Canonical column name "__row" is reserved.');
      return;
    }
    const seenCanon = new Set<string>(), dupCanons = new Set<string>();
    for (const c of activeCanons) {
      const k = c.toLowerCase();
      if (seenCanon.has(k))
        dupCanons.add(c); else
        seenCanon.add(k);
    }
    const seenMerged = new Set<string>();
    for (const c of Object.values(mergedL)) {
      const k = c.toLowerCase();
      if (seenMerged.has(k))
        dupCanons.add(c); else
        seenMerged.add(k);
    }
    if (dupCanons.size > 0) {
      showToast.error(`Duplicate canonical column name (${Array.from(dupCanons).join(', ')}).`);
      return;
    }
    const isProjStale = captureGuard(),
      loadSeq = loadSeqRef.current,
      saveSeq = ++saveSeqRef.current,
      startEditSeq = editSeqRef.current;
    const isStale = () => isProjStale() || loadSeq !== loadSeqRef.current || saveSeq !== saveSeqRef.current;
    savingRef.current = true;
    setIsSaving(true);
    try {
      await updateSourceMappingApiV1SourcesMappingPut({ source_name: leftName, mapping: mergedL }, { client });
      if (isStale()) return;
      await updateSourceMappingApiV1SourcesMappingPut({ source_name: rightName, mapping: mappingR }, { client });
      if (isStale()) return;
      spokesRef.current = nextSpokes;
      leftRef.current = mergedL;
      if (editSeqRef.current === startEditSeq) dirtyRef.current = false;
      for (const queryKey of [
        queryKeys.projects.config(),
        queryKeys.dashboard.all,
        queryKeys.charts.all,
        queryKeys.tables.all
      ]) {
        void queryClient.invalidateQueries({ queryKey });
      }
      markDownstreamStale('ingest', 'Column mappings modified');
      showToast.success(`Saved column mappings for '${leftName}' and '${rightName}'.`);
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to save mappings', err);
    } finally {
      if (!isStale()) {
        savingRef.current = false;
        setIsSaving(false);
      }
    }
  };

  const saveRef = useRef(handleSaveMappings);
  saveRef.current = handleSaveMappings;
  useEffect(() => {
    const fn = (e: Event) => {
      if (useUIStore.getState().activeModal !== null) return;
      e.preventDefault();
      void saveRef.current();
    };
    window.addEventListener('fuse:save-active', fn);
    return () => window.removeEventListener('fuse:save-active', fn);
  }, []);

  const toggleMapped = (id: string) => setMappings((p) => p.map((m) => {
    if (m.id !== id) return m;
    const next = Boolean(m.sourceLCol && m.sourceRCol) && !m.isMapped;
    if (next !== m.isMapped) { editSeqRef.current += 1; dirtyRef.current = true; }
    return { ...m, isMapped: next };
  }));
  const updateMappingRCol = (
    id: string,
    col: string
  ) => {
    editSeqRef.current += 1;
    dirtyRef.current = true;
    setMappings((p) => p.map((m) => (m.id === id
      ? {
        ...m,
        sourceRCol: col,
        isMapped: Boolean(m.sourceLCol &&
          col)
      }
      : m)));
  };
  const updateCanonicalName = (
    id: string,
    canonicalName: string
  ) => {
    editSeqRef.current += 1;
    dirtyRef.current = true;
    setMappings((p) => p.map((m) => (m.id === id
      ? {
        ...m,
        canonicalName
      }
      : m)));
  };

  return (
    <Card withBorder padding="sm" radius="md">
      <Group justify="space-between" pb="sm" mb="sm" className="border-b border-border">
        <div>
          <Group gap="xs">
            <Link2 className="w-4 h-4 text-primary" /><Title
              order={2}
              fz={18}
              lh="28px"
              fw={600}
            >Cross-Source Column Alignment</Title>
            {sourceNames.left && sourceNames.right && (secondarySources.length > 1
              ? <Group gap={6}>
                <Badge
                  variant="outline"
                  size="xs"
                >{sourceNames.left} (anchor)</Badge>
                <span className="text-xs text-muted-foreground">↔</span>
                <NativeSelect
                  size="xs"
                  aria-label="Select secondary source to align"
                  value={sourceNames.right}
                  data={secondarySources}
                  onChange={(e) => {
                    editSeqRef.current += 1;
                    saveSeqRef.current += 1;
                    savingRef.current = false;
                    setIsSaving(false);
                    dirtyRef.current = false;
                    void loadMappings(e.currentTarget.value);
                  }}
                />
              </Group>
              : <Badge variant="outline" size="xs">{sourceNames.left} ↔ {sourceNames.right}</Badge>)}
          </Group>
          <Text size="xs" c="dimmed" mt={2}>Align attributes across sources against your primary anchor table.</Text>
        </div>
        <Button
          size="xs"
          data-testid="save-column-mappings-btn"
          leftSection={<Save className="w-3.5 h-3.5" />}
          loading={isSaving}
          disabled={isSingleSource ||
            mappings.length === 0 ||
            duplicateRCols.length > 0}
          onClick={() => void handleSaveMappings()}
        >Save Mappings</Button>
      </Group>
      {duplicateRCols.length > 0 &&
        <Alert
          color="red"
          role="alert"
          mb="sm"
        >Duplicate target column selection ({duplicateRCols.join(', ')}). Map each secondary column at most once before saving.</Alert>}
      {mappings.length > 0 ? (
        <Stack gap="xs">{mappings.map((m, idx) => {
          const opts = [
            {
              value: '',
              label: '-- Unmapped --'
            },
            ...(m.sourceRCol &&
              !availableRCols.includes(m.sourceRCol)
              ? [{
                value: m.sourceRCol,
                label: `${m.sourceRCol} (unlisted)`
              }]
              : []),
            ...availableRCols.map((c) => ({
              value: c,
              label: c
            }))
          ];
          return (
            <div
              key={m.id}
              data-testid="column-mapping-row"
              className={`p-2 rounded-lg border border-border flex items-center justify-between gap-2 ${m.isMapped
                ? 'bg-card'
                : 'bg-muted/40 opacity-60'}`}
            >
              <Group gap="xs" wrap="wrap">
                <span className="text-xs font-mono text-muted-foreground w-5">{idx + 1}.</span><span className="text-xs font-mono bg-card px-2 py-0.5 rounded border border-border">
                  {m.sourceLCol}
                </span><Link2 className="w-3.5 h-3.5 text-muted-foreground" />
                {availableRCols.length > 0
                  ? <NativeSelect
                    size="xs"
                    aria-label={`Target column for ${m.sourceLCol}`}
                    value={m.sourceRCol}
                    data={opts}
                    onChange={(e) => updateMappingRCol(
                      m.id,
                      e.currentTarget.value
                    )}
                  />
                  : <span className="text-xs font-mono bg-card px-2 py-0.5 rounded border border-border">
                    {m.sourceRCol ||
                      '—'}
                  </span>}
                <span className="text-xs text-muted-foreground">as</span>
                <TextInput
                  size="xs"
                  aria-label={`Canonical column name for ${m.sourceLCol}`}
                  value={m.canonicalName}
                  onChange={(e) => updateCanonicalName(
                    m.id,
                    e.currentTarget.value
                  )}
                  placeholder={m.sourceLCol}
                  className="w-36 font-mono"
                />
                <Badge size="xs" variant="light">{m.semanticType}</Badge>
              </Group>
              <Group gap={4} wrap="nowrap">
                <Button
                  size="compact-xs"
                  data-testid="toggle-mapped-btn"
                  variant={m.isMapped
                    ? 'default'
                    : 'subtle'}
                  disabled={!m.sourceLCol ||
                    !m.sourceRCol}
                  leftSection={m.isMapped
                    ? <Check className="w-3 h-3 text-primary" />
                    : <Unlink className="w-3 h-3" />}
                  onClick={() => toggleMapped(m.id)}
                >
                  {m.isMapped
                    ? 'Linked'
                    : 'Ignored'}
                </Button>
              </Group>
            </div>
          );
        })}</Stack>
      ) : <div className="p-8 text-center rounded-lg bg-muted/40 border border-border text-xs text-muted-foreground">No column mappings configured. Ingest at least two sources to align columns.</div>}
    </Card>
  );
}
