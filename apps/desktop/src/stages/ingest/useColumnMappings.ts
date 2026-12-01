import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ApiClient } from '@/api/client';
import { useUIStore } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { isGroundTruthOrInternalColumn, markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import { sanitizeCanon, type ColumnMappingPair } from './ingestTypes';

async function resolveSchemaCols(client: ApiClient, src: string, rawCols?: string[], fb: string[] = []): Promise<string[]> {
  const clean = (cols: string[]) => cols.filter((c) => c !== '__row' && !isGroundTruthOrInternalColumn(c));
  const cfgCols = clean(rawCols ?? []);
  if (cfgCols.length > 0) return cfgCols;
  const s = await client.get<{ columns?: Array<{ name: string }> }>(`/api/v1/tables/${encodeURIComponent(src)}/schema`)
    .catch(() => client.get<{ columns?: Array<{ name: string }> }>(`/api/v1/tables/${encodeURIComponent(`src_${src}`)}/schema`).catch(() => null));
  const raw = s?.columns?.map((c) => c.name);
  return clean(raw && raw.length > 0 ? raw : fb);
}

export function buildLoadedPairs(colsL: string[], existingL: Record<string, string>, existingR: Record<string, string>, colsR: string[] = []): ColumnMappingPair[] {
  const validColsL = colsL.filter((c) => Boolean(c) && !isGroundTruthOrInternalColumn(c)), validSetL = new Set(validColsL);
  const validColsR = colsR.filter((c) => Boolean(c) && !isGroundTruthOrInternalColumn(c));
  const rByLow = new Map(validColsR.map((c) => [c.toLowerCase(), c]));
  const canonL: Record<string, string> = {}, canonR: Record<string, string> = {};
  for (const [c, k] of Object.entries(existingL)) if (c && k && !isGroundTruthOrInternalColumn(c) && !isGroundTruthOrInternalColumn(k)) canonL[k] = c;
  for (const [c, k] of Object.entries(existingR)) if (c && k && !isGroundTruthOrInternalColumn(c) && !isGroundTruthOrInternalColumn(k)) canonR[k] = c;
  const claimedL = new Set(Object.values(canonL)), claimedR = new Set(Object.values(canonR)), pairs: ColumnMappingPair[] = [];
  const hasSavedR = Object.keys(canonR).length > 0;
  for (const canon of new Set([...Object.keys(canonL), ...Object.keys(canonR)])) {
    if (isGroundTruthOrInternalColumn(canon)) continue;
    const leftCol = canonL[canon] ?? (validSetL.has(canon) && !claimedL.has(canon) ? canon : '');
    if (!leftCol) continue;
    claimedL.add(leftCol);
    const autoR = !hasSavedR ? (rByLow.get(canon.toLowerCase()) ?? rByLow.get(leftCol.toLowerCase())) : undefined;
    const matchedR = canonR[canon] ?? (autoR && !claimedR.has(autoR) ? autoR : '');
    if (matchedR) claimedR.add(matchedR);
    pairs.push({ id: `m_${String(pairs.length)}`, sourceLCol: leftCol, sourceRCol: matchedR, canonicalName: canon, semanticType: 'text', isMapped: Boolean(matchedR) });
  }
  for (const col of validColsL) {
    if (claimedL.has(col)) continue;
    const autoR = !hasSavedR ? rByLow.get(col.toLowerCase()) : undefined;
    const matchedR = autoR && !claimedR.has(autoR) ? autoR : '';
    if (matchedR) claimedR.add(matchedR);
    pairs.push({ id: `m_${String(pairs.length)}`, sourceLCol: col, sourceRCol: matchedR, canonicalName: col, semanticType: 'text', isMapped: Boolean(matchedR) });
  }
  return pairs;
}

export function findDuplicateRightColumns(pairs: ColumnMappingPair[]): string[] {
  const seen = new Set<string>(), dupes = new Set<string>();
  for (const m of pairs) if (m.isMapped && m.sourceLCol && m.sourceRCol) { if (seen.has(m.sourceRCol)) dupes.add(m.sourceRCol); else seen.add(m.sourceRCol); }
  return Array.from(dupes);
}

export function pairsToMappingRecords(pairs: ColumnMappingPair[]): { mappingL: Record<string, string>; mappingR: Record<string, string> } {
  const mappingL: Record<string, string> = {}, mappingR: Record<string, string> = {};
  for (const m of pairs) if (m.isMapped && m.sourceLCol && m.sourceRCol) { const canon = sanitizeCanon(m.canonicalName, m.sourceLCol); mappingL[m.sourceLCol] = canon; mappingR[m.sourceRCol] = canon; }
  return { mappingL, mappingR };
}

export function useColumnMappings(client: ApiClient | null) {
  const selectedProject = useUIStore((s) => s.selectedProject), doneAt = useJobProgressStore((s) => (s.status === 'done' ? s.lastUpdated : 0));
  const [mappings, setMappings] = useState<ColumnMappingPair[]>([]), [sourceNames, setSourceNames] = useState({ left: '', right: '' });
  const [secondarySources, setSecondarySources] = useState<string[]>([]), [availableRCols, setAvailableRCols] = useState<string[]>([]);
  const [isSaving, setIsSaving] = useState(false), [isSingleSource, setIsSingleSource] = useState(false);
  const leftRef = useRef<Record<string, string>>({}), spokesRef = useRef<Record<string, Record<string, string>>>({}), dirtyRef = useRef(false), rightRef = useRef('');
  const prevProjRef = useRef(selectedProject), projEpochRef = useRef(0), loadSeqRef = useRef(0), savingCountRef = useRef(0), prevDoneAtRef = useRef(doneAt);
  rightRef.current = sourceNames.right;

  const loadMappings = useCallback(async (targetR?: string) => {
    if (!client) return;
    const ep = projEpochRef.current, seq = ++loadSeqRef.current;
    try {
      const sources = (await client.get<{ sources?: Array<{ name: string; mapping?: Record<string, string>; columns?: string[] }> }>('/api/v1/projects/config'))?.sources ?? [];
      if (ep !== projEpochRef.current || seq !== loadSeqRef.current) return;
      if (sources.length < 2) { setIsSingleSource(true); setSecondarySources([]); setSourceNames({ left: sources[0]?.name ?? 'default', right: '' }); setMappings([]); return; }
      setIsSingleSource(false);
      const srcLObj = sources[0], srcL = srcLObj?.name ?? 'source_1', spokes = sources.slice(1).map((s) => s.name).filter(Boolean);
      leftRef.current = { ...(srcLObj?.mapping ?? {}) }; setSecondarySources(spokes);
      spokesRef.current = Object.fromEntries(sources.slice(1).filter((s) => s.name).map((s) => [s.name, { ...(s.mapping ?? {}) }]));
      const activeR = targetR && spokes.includes(targetR) ? targetR : (spokes[0] ?? 'source_2'), srcRObj = sources.find((s) => s.name === activeR) ?? sources[1];
      setSourceNames({ left: srcL, right: activeR });
      const [colsL, colsR] = await Promise.all([resolveSchemaCols(client, srcL, srcLObj?.columns, Object.keys(srcLObj?.mapping ?? {})), resolveSchemaCols(client, activeR, srcRObj?.columns, Object.keys(srcRObj?.mapping ?? {}))]);
      if (ep !== projEpochRef.current || seq !== loadSeqRef.current) return;
      setAvailableRCols(colsR); setMappings(buildLoadedPairs(colsL, srcLObj?.mapping ?? {}, srcRObj?.mapping ?? {}, colsR));
    } catch { if (ep === projEpochRef.current && seq === loadSeqRef.current) setMappings([]); }
  }, [client]);

  useEffect(() => {
    if (prevProjRef.current !== selectedProject) { prevProjRef.current = selectedProject; projEpochRef.current += 1; setIsSaving(false); }
    loadSeqRef.current += 1; setMappings([]); setSecondarySources([]); setAvailableRCols([]); leftRef.current = {}; spokesRef.current = {}; dirtyRef.current = false; void loadMappings();
  }, [loadMappings, selectedProject]);
  useEffect(() => {
    const prev = prevDoneAtRef.current;
    prevDoneAtRef.current = doneAt;
    if (doneAt > 0 && doneAt !== prev && !dirtyRef.current && savingCountRef.current === 0) void loadMappings(rightRef.current || undefined);
  }, [doneAt, loadMappings]);
  const duplicateRCols = useMemo(() => findDuplicateRightColumns(mappings), [mappings]);

  const handleSaveMappings = async () => {
    if (!client || !sourceNames.left || !sourceNames.right) { showToast.error('Two data sources must be present to save cross-source mappings.'); return; }
    if (duplicateRCols.length > 0) { showToast.error(`Duplicate target column mapping (${duplicateRCols.join(', ')}).`); return; }
    const leftName = sourceNames.left, rightName = sourceNames.right;
    const { mappingL, mappingR } = pairsToMappingRecords(mappings);
    const nextSpokes = { ...spokesRef.current, [rightName]: mappingR }, mergedL = { ...leftRef.current, ...mappingL };
    for (const m of mappings) {
      const canon = sanitizeCanon(m.canonicalName, m.sourceLCol);
      if (!m.isMapped && !Object.entries(nextSpokes).some(([sp, map]) => sp !== rightName && (Object.values(map).includes(canon) || Object.values(map).includes(m.canonicalName)))) delete mergedL[m.sourceLCol];
    }
    const activeCanons = mappings.filter((m) => m.isMapped && m.sourceLCol && m.sourceRCol).map((m) => sanitizeCanon(m.canonicalName, m.sourceLCol));
    if (activeCanons.some((c) => c.toLowerCase() === '__row') || Object.values(mergedL).some((c) => c.toLowerCase() === '__row')) { showToast.error('Canonical column name "__row" is reserved.'); return; }
    const seenCanon = new Set<string>(), dupCanons = new Set<string>();
    for (const c of activeCanons) { const k = c.toLowerCase(); if (seenCanon.has(k)) dupCanons.add(c); else seenCanon.add(k); }
    const seenMerged = new Set<string>();
    for (const c of Object.values(mergedL)) { const k = c.toLowerCase(); if (seenMerged.has(k)) dupCanons.add(c); else seenMerged.add(k); }
    if (dupCanons.size > 0) { showToast.error(`Duplicate canonical column name (${Array.from(dupCanons).join(', ')}).`); return; }
    const ep = projEpochRef.current, seq = loadSeqRef.current, reqProj = useUIStore.getState().selectedProject;
    const isStale = () => ep !== projEpochRef.current || seq !== loadSeqRef.current || useUIStore.getState().selectedProject !== reqProj;
    savingCountRef.current += 1; setIsSaving(true);
    try {
      await client.put('/api/v1/sources/mapping', { source_name: leftName, mapping: mergedL });
      if (isStale()) return;
      await client.put('/api/v1/sources/mapping', { source_name: rightName, mapping: mappingR });
      if (isStale()) return;
      spokesRef.current = nextSpokes; leftRef.current = mergedL; dirtyRef.current = false;
      markDownstreamStale('ingest', 'Column mappings modified');
      showToast.success(`Saved column mappings for '${leftName}' and '${rightName}'.`);
    } catch (err: unknown) { if (!isStale()) showToast.error(`Failed to save mappings: ${err instanceof Error ? err.message : String(err)}`); }
    finally { savingCountRef.current -= 1; if (savingCountRef.current === 0) setIsSaving(false); }
  };

  return {
    mappings, duplicateRCols, sourceNames, secondarySources, availableRCols, isSaving, isSingleSource,
    selectRightSource: (r: string) => { dirtyRef.current = false; void loadMappings(r); },
    toggleMapped: (id: string) => {
      setMappings((p) => p.map((m) => {
        if (m.id !== id) return m;
        const next = Boolean(m.sourceLCol && m.sourceRCol) && !m.isMapped;
        if (next !== m.isMapped) dirtyRef.current = true;
        return { ...m, isMapped: next };
      }));
    },
    updateMappingRCol: (id: string, col: string) => { dirtyRef.current = true; setMappings((p) => p.map((m) => (m.id === id ? { ...m, sourceRCol: col, isMapped: Boolean(m.sourceLCol && col) } : m))); },
    updateCanonicalName: (id: string, canonicalName: string) => { dirtyRef.current = true; setMappings((p) => p.map((m) => (m.id === id ? { ...m, canonicalName } : m))); },
    handleSaveMappings,
  };
}
