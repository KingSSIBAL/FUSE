/* eslint-disable react-refresh/only-export-components */
import React, { useState, useEffect, useRef, useCallback, useMemo, useContext } from 'react';
import { QueryClientContext } from '@tanstack/react-query';
import { ActionIcon, Badge, Button, Card, Group, NativeSelect, Stack, Switch, Text, TextInput, Title } from '@mantine/core';
import { Play, PlusCircle, Wand2, GripVertical, Trash2, Search, Eye, RefreshCw, GitBranch } from 'lucide-react';
import type { MacroDefinitionSchema, ProfileResponseSchema } from '@/api/client';
import { queryKeys } from '@/api/queryKeys';
import { SortableList } from '@/components/common/SortableList';
import { useEngine } from '@/context/EngineContext';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useUIStore } from '@/state/useUIStore';
import { isGroundTruthOrInternalColumn, markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';

export type MacroStepType = 'trim_whitespace' | 'uax15_nfkc' | 'case_transform' | 'strip_diacritics' | 'synonym_lookup' | 'null_if' | 'collapse_whitespace' | 'regex_replace' | 'date_iso' | 'phone_e164' | 'email_rfc5321' | 'token_sort' | 'double_metaphone' | 'soundex' | 'custom_sql';
export interface MacroStepConfig { id: string; stepType: MacroStepType; label: string; enabled: boolean; params?: Record<string, unknown> | undefined; }
export interface MacroPreset { stepType: MacroStepType; label: string; description: string; defaultParams?: Record<string, unknown> | undefined; quickChip?: boolean | undefined; }
export interface ColumnNormalizationMeta { sources: string[]; semanticType?: string | undefined; derivedFrom?: string | undefined; }
export interface BeforeAfterDiffPreviewProps { column?: string | undefined; outputColumn?: string | undefined; steps?: Array<{ type: string; params?: Record<string, unknown> | undefined }> | undefined; sampleValues?: string[] | undefined; availableSources?: string[] | undefined; selectedSource?: string | undefined; onSelectSource?: ((source: string) => void) | undefined; }

export const MACRO_STEP_CATALOG: readonly MacroPreset[] = [
  { stepType: 'trim_whitespace', label: 'Trim Whitespace', description: 'Strip leading and trailing spaces', quickChip: true },
  { stepType: 'uax15_nfkc', label: 'Clean Unicode', description: 'Normalize Unicode compatibility & zero-width chars', quickChip: true },
  { stepType: 'case_transform', label: 'Case Transform (Lower)', description: 'Convert text to lowercase, UPPERCASE, or Title Case', defaultParams: { case: 'lower' }, quickChip: true },
  { stepType: 'strip_diacritics', label: 'Strip Diacritics', description: 'Remove accents (e.g. é → e, ñ → n)', quickChip: true },
  { stepType: 'synonym_lookup', label: 'Synonym Lookup', description: 'Replace nicknames or suffixes with canonical form', defaultParams: { category: 'company_suffixes' }, quickChip: true },
  { stepType: 'null_if', label: 'Nullify Empty / Junk', description: 'Convert empty strings or placeholders to NULL', defaultParams: { values: '""' }, quickChip: true },
  { stepType: 'collapse_whitespace', label: 'Collapse Whitespace', description: 'Replace multiple internal spaces with a single space' },
  { stepType: 'regex_replace', label: 'Regex Replace', description: 'Replace pattern matches using regular expressions', defaultParams: { pattern: '[^a-zA-Z0-9\\s]', replacement: '' } },
  { stepType: 'date_iso', label: 'Standardize Date', description: 'Parse dates into standard YYYY-MM-DD format' },
  { stepType: 'phone_e164', label: 'Standardize Phone', description: 'Standardize phone numbers with country dial code', defaultParams: { country: 'US' } },
  { stepType: 'email_rfc5321', label: 'Standardize Email', description: 'Lowercase, trim, and optionally strip +tags', defaultParams: { strip_tag: 'false' } },
  { stepType: 'token_sort', label: 'Token Sort', description: 'Sort words alphabetically into a derived _sorted column' },
  { stepType: 'double_metaphone', label: 'Double Metaphone', description: 'Compute phonetic encoding into a derived _dmeta column' },
  { stepType: 'soundex', label: 'Soundex', description: 'Compute 4-character Soundex code into a derived _soundex column' },
];
export const STEP_DEFAULT_LABELS: Record<MacroStepType, string> = { ...(Object.fromEntries(MACRO_STEP_CATALOG.map((p) => [p.stepType, p.label])) as Record<MacroStepType, string>), custom_sql: 'Custom SQL Expression' };
export const STEP_DESCRIPTIONS: Record<MacroStepType, string> = { ...(Object.fromEntries(MACRO_STEP_CATALOG.map((p) => [p.stepType, p.description])) as Record<MacroStepType, string>), custom_sql: 'Evaluate custom DuckDB SQL on {col}' };

export const DERIVED_STEP_SUFFIX: Partial<Record<MacroStepType, string>> = {
  double_metaphone: '_dmeta',
  soundex: '_soundex',
  token_sort: '_sorted',
};

const FE_TO_BE: Partial<Record<MacroStepType, string>> = { trim_whitespace: 'trim', uax15_nfkc: 'nfkc', case_transform: 'lower', strip_diacritics: 'strip_accents', synonym_lookup: 'synonym_replace' };
const ALIAS_GROUPS: ReadonlyArray<[MacroStepType, string[]]> = [
  ['trim_whitespace', ['trim', 'strip', 'trim_whitespace']], ['uax15_nfkc', ['nfkc', 'clean_unicode', 'unicode_normalize', 'uax15_nfkc']],
  ['case_transform', ['lower', 'lowercase', 'upper', 'uppercase', 'title', 'titlecase', 'capitalize', 'case_transform']],
  ['synonym_lookup', ['synonym_replace', 'synonyms', 'replace_synonyms', 'synonym_lookup']], ['strip_diacritics', ['strip_accents', 'strip_diacritics', 'unaccent']],
  ['null_if', ['null_if', 'null_junk']], ['collapse_whitespace', ['collapse_whitespace', 'collapse_spaces', 'clean_spaces']],
  ['regex_replace', ['regex_replace', 'replace_regex', 'regex_sub']], ['date_iso', ['date_iso', 'date_parse', 'date_standardize']],
  ['phone_e164', ['phone_e164', 'phone', 'phone_standardize', 'e164']], ['email_rfc5321', ['email_rfc5321', 'email', 'email_standardize', 'rfc5321']],
  ['token_sort', ['token_sort', 'string_sort', 'sorted_tokens']], ['double_metaphone', ['double_metaphone', 'dmeta']], ['soundex', ['soundex']], ['custom_sql', ['custom_sql']],
];
const BE_TO_FE: Record<string, MacroStepType> = Object.fromEntries(ALIAS_GROUPS.flatMap(([fe, ks]) => ks.map((k) => [k, fe])));
const DEFAULT_SAMPLES = ['  JOHN DOE  ', 'jane.smith@example.com', 'Acme Corp, Inc.', '123  Main   Street', "Dr. Robert O'Connor Jr."];
const SELECT_PARAMS: Partial<Record<MacroStepType, { key: string; label: string; aria: string; def: string; data: string[] }>> = {
  case_transform: { key: 'case', label: 'Target case:', aria: 'Case transform mode', def: 'lower', data: ['lower', 'upper', 'title'] },
  synonym_lookup: { key: 'category', label: 'Domain:', aria: 'Synonym library domain', def: 'company_suffixes', data: ['company_suffixes', 'person_names', 'address_terms', 'project_custom'] },
  phone_e164: { key: 'country', label: 'Country:', aria: 'Phone default country', def: 'US', data: ['US', 'GB', 'AU', 'DE', 'FR', 'IN', 'SG', 'PH'] },
  email_rfc5321: { key: 'strip_tag', label: 'Plus tag:', aria: 'Strip email plus tag', def: 'false', data: ['false', 'true'] },
};

const cloneParamVal = (v: unknown): unknown => (Array.isArray(v) ? [...(v as unknown[])] : v !== null && typeof v === 'object' ? { ...(v as Record<string, unknown>) } : v);
const cloneParams = (p?: Record<string, unknown>): Record<string, unknown> => Object.fromEntries(Object.entries(p ?? {}).filter(([, v]) => v !== undefined).map(([k, v]) => [k, cloneParamVal(v)]));
const paramStr = (v: unknown, fb = ''): string => (typeof v === 'string' ? v : typeof v === 'number' || typeof v === 'boolean' ? String(v) : fb);

export function serializeStepForBackend(s: Pick<MacroStepConfig, 'stepType' | 'enabled' | 'params'>): { type: string; enabled: boolean; params: Record<string, unknown> } {
  const raw = cloneParams(s.params), type = s.stepType === 'case_transform' ? (raw.case === 'upper' ? 'upper' : raw.case === 'title' ? 'title' : 'lower') : (FE_TO_BE[s.stepType] ?? s.stepType);
  if (s.stepType !== 'null_if') return { type, enabled: s.enabled, params: raw };
  if (Array.isArray(raw.values)) return { type, enabled: s.enabled, params: { ...raw, values: (raw.values as unknown[]).map(String) } };
  const valStr = typeof raw.values === 'string' ? raw.values : '';
  return { type, enabled: s.enabled, params: { ...raw, values: !valStr.trim() ? [''] : valStr.split(',').map((p) => { const t = p.trim(); return t === '""' || t === "''" ? '' : t; }) } };
}

export function parseRawMacroStep(s: unknown, idx: number): MacroStepConfig {
  const step = s as Record<string, unknown>, rawParams = (step.params as Record<string, unknown> | undefined) ?? {};
  const rawType = typeof step.type === 'string' && step.type ? step.type : 'custom_sql', stepType = BE_TO_FE[rawType] ?? (rawType as MacroStepType);
  const params = cloneParams(rawParams);
  if (stepType === 'null_if' && Array.isArray(rawParams.values)) params.values = (rawParams.values as unknown[]).map((x) => (x === '' ? '""' : String(x))).join(', ');
  if (stepType === 'case_transform' && typeof params.case !== 'string') { const lw = rawType.toLowerCase(); params.case = lw.startsWith('upper') ? 'upper' : lw.startsWith('title') || lw === 'capitalize' ? 'title' : 'lower'; }
  if (stepType === 'synonym_lookup' && ((!params.category && !params.mapping) || params.category === 'given_names')) params.category = params.category === 'given_names' ? 'person_names' : 'company_suffixes';
  return { id: typeof step.id === 'string' && step.id ? step.id : `step_${String(idx)}`, stepType, label: typeof step.label === 'string' && step.label ? step.label : (STEP_DEFAULT_LABELS[stepType] ?? rawType), enabled: typeof step.enabled === 'boolean' ? step.enabled : true, params };
}

const hasInvalidPostDmeta = (list: MacroStepConfig[]): boolean => {
  let seenDmeta = false;
  for (const s of list) {
    if (!s.enabled) continue;
    if (seenDmeta) return true;
    if (s.stepType === 'double_metaphone') seenDmeta = true;
  }
  return false;
};

export function useMacroPipeline() {
  const { client } = useEngine(), queryClient = useContext(QueryClientContext);
  const selectedProject = useUIStore((s) => s.selectedProject), doneAt = useJobProgressStore((s) => (s.status === 'done' ? s.lastUpdated : 0));
  const [columns, setColumns] = useState<string[]>([]), [sources, setSources] = useState<string[]>([]);
  const [columnMeta, setColumnMeta] = useState<Record<string, ColumnNormalizationMeta>>({}), [targetColumn, setTargetColumn] = useState('');
  const [macrosByColumn, setMacrosByColumn] = useState<Record<string, MacroStepConfig[]>>({});
  const [inputColByOutCol, setInputColByOutCol] = useState<Record<string, string>>({});
  const byColRef = useRef<Record<string, MacroStepConfig[]>>({}), inColRef = useRef<Record<string, string>>({}), macroIdRef = useRef<Record<string, string>>({});
  const rawColsRef = useRef(new Set<string>()), unmatchedRef = useRef<MacroDefinitionSchema[]>([]);
  const prevProjRef = useRef(selectedProject), dirtyRef = useRef(false), editSeqRef = useRef(0), inFlightSeqRef = useRef(-1), pendingSaveRef = useRef<Promise<boolean> | null>(null);
  byColRef.current = macrosByColumn;

  useEffect(() => {
    if (prevProjRef.current !== selectedProject) {
      prevProjRef.current = selectedProject;
      byColRef.current = {}; inColRef.current = {}; macroIdRef.current = {}; rawColsRef.current.clear(); unmatchedRef.current = [];
      dirtyRef.current = false; editSeqRef.current += 1; inFlightSeqRef.current = -1; pendingSaveRef.current = null;
      setMacrosByColumn({}); setInputColByOutCol({}); setColumns([]); setSources([]); setColumnMeta({}); setTargetColumn('');
    }
    if (!client) return;
    let active = true;
    const startEditSeq = editSeqRef.current;
    const hadInFlight = Boolean(pendingSaveRef.current);
    const macroCols: string[] = [];
    const fetchFn = () => client.get<MacroDefinitionSchema[]>('/api/v1/normalize/macros');
    (queryClient ? queryClient.fetchQuery({ queryKey: [...queryKeys.normalize.macros(), selectedProject ?? 'none'], queryFn: fetchFn, staleTime: 0 }) : fetchFn()).then((res) => {
      if (!active || !Array.isArray(res)) return;
      const loaded: Record<string, MacroStepConfig[]> = {}, loadedIn: Record<string, string> = {}, loadedIds: Record<string, string> = {}, unmatched: MacroDefinitionSchema[] = [];
      for (const m of res) {
        const inCol = typeof m.input_column === 'string' ? m.input_column : '';
        const outCol = typeof m.output_column === 'string' && m.output_column ? m.output_column : inCol;
        if (!inCol || !outCol || loaded[outCol] !== undefined) { unmatched.push(m); continue; }
        loadedIn[outCol] = inCol;
        if (typeof m.id === 'string' && m.id) loadedIds[outCol] = m.id;
        if (!isGroundTruthOrInternalColumn(outCol) && !macroCols.includes(outCol)) macroCols.push(outCol);
        loaded[outCol] = Array.isArray(m.steps) ? m.steps.map(parseRawMacroStep) : [];
      }
      unmatchedRef.current = unmatched;
      const preserveLocal = dirtyRef.current || Boolean(pendingSaveRef.current) || hadInFlight || editSeqRef.current !== startEditSeq;
      inColRef.current = preserveLocal ? { ...loadedIn, ...inColRef.current } : loadedIn;
      macroIdRef.current = preserveLocal ? { ...loadedIds, ...macroIdRef.current } : loadedIds;
      setInputColByOutCol({ ...inColRef.current });
      byColRef.current = preserveLocal ? { ...loaded, ...byColRef.current } : loaded;
      setMacrosByColumn((prev) => { const next = preserveLocal ? { ...loaded, ...prev } : loaded; byColRef.current = next; return next; });
      setColumns((prev) => {
        const base = preserveLocal ? prev : prev.filter((c) => rawColsRef.current.has(c));
        return Array.from(new Set([...macroCols, ...base]));
      });
      if (macroCols[0]) setTargetColumn((prev) => prev || (macroCols[0] ?? ''));
    }).catch((err: unknown) => { if (active) showToast.error(`Failed to load macros: ${err instanceof Error ? err.message : String(err)}`); });

    void (async () => {
      const cfg = await client.get<{ sources?: Array<{ name: string; columns?: string[]; mapping?: Record<string, string> }>; semantic_types?: Record<string, string> }>('/api/v1/projects/config').catch(() => null);
      const srcObjs = (cfg?.sources ?? []).filter((s) => Boolean(s?.name));
      const validSrcs = srcObjs.map((s) => s.name);
      if (!active) return;
      setSources(validSrcs);
      const disc: string[] = [], meta: Record<string, ColumnNormalizationMeta> = {};
      const addCol = (col: string, src: string, sem?: string) => {
        if (isGroundTruthOrInternalColumn(col) || col === '__row') return;
        disc.push(col);
        const cur = meta[col] ?? { sources: [] };
        if (!cur.sources.includes(src)) cur.sources.push(src);
        const s = sem ?? cfg?.semantic_types?.[col];
        if (s && !cur.semanticType) cur.semanticType = s;
        meta[col] = cur;
      };
      for (const srcObj of srcObjs) {
        const src = srcObj.name, mapping = srcObj.mapping ?? {};
        const [sch, prof] = await Promise.all([
          client.get<{ columns?: Array<{ name: string }> }>(`/api/v1/tables/${encodeURIComponent(`src_${src}`)}/schema`)
            .catch(() => client.get<{ columns?: Array<{ name: string }> }>(`/api/v1/tables/${encodeURIComponent(src)}/schema`).catch(() => null)),
          client.get<ProfileResponseSchema>('/api/v1/profile', { source_name: src }).catch(() => null),
        ]);
        if (!active) return;
        const semByMapped: Record<string, string> = {};
        if (Array.isArray(prof?.columns)) {
          for (const c of prof.columns) {
            const r = c as unknown as Record<string, unknown>, rawName = r.column ?? r.column_name ?? r.columnName;
            if (typeof rawName === 'string') {
              const mapped = mapping[rawName] ?? rawName;
              const sem = typeof r.suggested_semantic_type === 'string' ? r.suggested_semantic_type : typeof r.semantic_type === 'string' ? r.semantic_type : undefined;
              if (sem) semByMapped[mapped] = sem;
            }
          }
        }
        const activeCols = sch?.columns?.length
          ? sch.columns.map((c) => c.name)
          : srcObj.columns?.length
            ? srcObj.columns.map((c) => mapping[c] ?? c)
            : Object.keys(semByMapped);
        for (const col of activeCols) addCol(col, src, semByMapped[col]);
      }
      if (!active) return;
      rawColsRef.current = new Set(disc);
      for (const [outCol, inCol] of Object.entries(inColRef.current)) {
        if (outCol !== inCol && meta[inCol] && !meta[outCol]) {
          meta[outCol] = { sources: [...meta[inCol].sources], derivedFrom: inCol };
        }
      }
      setColumnMeta(meta);
      const activeMacroKeys = Object.keys(byColRef.current).filter((c) => !isGroundTruthOrInternalColumn(c));
      const merged = Array.from(new Set([...macroCols, ...activeMacroKeys, ...disc]));
      setColumns(merged);
      setTargetColumn((prev) => (prev && merged.includes(prev) ? prev : (merged[0] ?? '')));
    })();
    return () => { active = false; };
  }, [client, queryClient, selectedProject, doneAt]);

  const buildPayload = useCallback((updated: Record<string, MacroStepConfig[]>): MacroDefinitionSchema[] => [
    ...unmatchedRef.current,
    ...Object.entries(updated).filter(([c, st]) => Boolean(c) && st.length > 0).map(([c, st]) => ({
      id: macroIdRef.current[c] ?? `macro_${c}`,
      name: c,
      input_column: inColRef.current[c] ?? c,
      output_column: c,
      steps: st.map(serializeStepForBackend),
    })),
  ], []);

  const persistAll = useCallback((updated: Record<string, MacroStepConfig[]>, msg = 'Saved macro steps.'): Promise<boolean> => {
    if (!client) return Promise.resolve(true);
    const seq = editSeqRef.current, reqProj = prevProjRef.current, payload = buildPayload(updated);
    inFlightSeqRef.current = seq;
    const p = client.put<MacroDefinitionSchema[]>('/api/v1/normalize/macros', payload)
      .then(() => {
        if (prevProjRef.current !== reqProj) return false;
        if (editSeqRef.current === seq) dirtyRef.current = false;
        markDownstreamStale('normalize', 'Normalization macros modified');
        void queryClient?.invalidateQueries({ queryKey: queryKeys.normalize.macros() });
        showToast.success(msg);
        return true;
      })
      .catch((err: unknown) => {
        if (prevProjRef.current !== reqProj) return false;
        if (editSeqRef.current === seq) dirtyRef.current = true;
        showToast.error(`Failed to save macros: ${err instanceof Error ? err.message : String(err)}`);
        return false;
      })
      .finally(() => { if (pendingSaveRef.current === p) { pendingSaveRef.current = null; inFlightSeqRef.current = -1; } });
    pendingSaveRef.current = p;
    return p;
  }, [client, queryClient, buildPayload]);

  const flushSave = useCallback(async (): Promise<boolean> => {
    if (pendingSaveRef.current && inFlightSeqRef.current === editSeqRef.current) return pendingSaveRef.current;
    if (dirtyRef.current) return persistAll(byColRef.current);
    return true;
  }, [persistAll]);

  const persistRef = useRef(persistAll); persistRef.current = persistAll;
  useEffect(() => () => { if (dirtyRef.current && useUIStore.getState().selectedProject === prevProjRef.current) void persistRef.current(byColRef.current); }, []);

  const setSteps = useCallback((action: MacroStepConfig[] | ((prev: MacroStepConfig[]) => MacroStepConfig[])) => {
    if (!targetColumn) return;
    editSeqRef.current += 1;
    dirtyRef.current = true;
    const next = { ...byColRef.current, [targetColumn]: typeof action === 'function' ? action(byColRef.current[targetColumn] ?? []) : action };
    byColRef.current = next; setMacrosByColumn(next);
  }, [targetColumn]);

  const syncMacros = useCallback((colOrSteps: string | MacroStepConfig[], maybeSteps?: MacroStepConfig[], inputColOverride?: string) => {
    const col = typeof colOrSteps === 'string' ? colOrSteps : targetColumn, nextSteps = typeof colOrSteps === 'string' ? (maybeSteps ?? byColRef.current[col] ?? []) : colOrSteps;
    if (!col) return;
    editSeqRef.current += 1;
    dirtyRef.current = true;
    if (inputColOverride && inputColOverride !== col) {
      inColRef.current[col] = inputColOverride;
      setInputColByOutCol({ ...inColRef.current });
      setColumnMeta((prev) => ({
        ...prev,
        [col]: { sources: prev[inputColOverride]?.sources ? [...prev[inputColOverride].sources] : [], derivedFrom: inputColOverride },
      }));
      setColumns((prev) => (prev.includes(col) ? prev : [...prev, col]));
    } else if (nextSteps.length === 0 && inColRef.current[col] && inColRef.current[col] !== col && !rawColsRef.current.has(col)) {
      const parentCol = inColRef.current[col];
      delete inColRef.current[col];
      delete macroIdRef.current[col];
      setInputColByOutCol({ ...inColRef.current });
      setColumns((prev) => prev.filter((c) => c !== col));
      if (targetColumn === col) setTargetColumn(parentCol);
    }
    const updated = byColRef.current[col] === nextSteps ? byColRef.current : { ...byColRef.current, [col]: nextSteps };
    byColRef.current = updated; setMacrosByColumn(updated); void persistAll(updated);
  }, [targetColumn, persistAll]);

  const copyStepsToColumns = useCallback((targetCols: string[]) => {
    if (!targetColumn || targetCols.length === 0) return;
    editSeqRef.current += 1;
    dirtyRef.current = true;
    const srcSteps = byColRef.current[targetColumn] ?? [], updated = { ...byColRef.current };
    const isDerivedSrc = Boolean(inColRef.current[targetColumn] && inColRef.current[targetColumn] !== targetColumn);
    const derivedSuffix = isDerivedSrc ? targetColumn.slice((inColRef.current[targetColumn] ?? '').length) : '';
    const newDerivedCols: string[] = [];
    for (const c of targetCols) {
      if (c === targetColumn || (inColRef.current[c] && inColRef.current[c] !== c)) continue;
      const destCol = derivedSuffix ? `${c}${derivedSuffix}` : c;
      if (derivedSuffix) {
        inColRef.current[destCol] = c;
        newDerivedCols.push(destCol);
      }
      updated[destCol] = srcSteps.map((s, i) => ({ ...s, id: `copy_${destCol}_${String(i)}_${String(Date.now())}`, params: cloneParams(s.params) }));
    }
    if (newDerivedCols.length > 0) {
      setInputColByOutCol({ ...inColRef.current });
      setColumns((prev) => Array.from(new Set([...prev, ...newDerivedCols])));
    }
    byColRef.current = updated; setMacrosByColumn(updated); void persistAll(updated, `Copied ${String(srcSteps.length)} step(s) to ${String(targetCols.length)} column(s).`);
  }, [targetColumn, persistAll]);

  return { steps: targetColumn ? (macrosByColumn[targetColumn] ?? []) : [], setSteps, columns, sources, columnMeta, targetColumn, setTargetColumn, macrosByColumn, inputColByOutCol, syncMacros, copyStepsToColumns, flushSave, getMacrosPayload: () => buildPayload(byColRef.current) };
}

export function BeforeAfterDiffPreview({ column, outputColumn, steps, sampleValues, availableSources, selectedSource, onSelectSource }: BeforeAfterDiffPreviewProps = {}): React.JSX.Element {
  const { client } = useEngine();
  const [diffs, setDiffs] = useState<Array<{ id: string; raw: string | null; norm: string | null; changed: boolean }>>([]), [isLoading, setIsLoading] = useState(false), [previewError, setPreviewError] = useState<string | null>(null), [usingDefaultSamples, setUsingDefaultSamples] = useState(false);
  const cacheRef = useRef<Record<string, string[]>>({}), prevStepsRef = useRef<string | null>(null), reqSeqRef = useRef(0), abortRef = useRef<AbortController | null>(null);
  const activeSource = selectedSource || availableSources?.[0] || '', serSteps = JSON.stringify(steps ?? []), serSamples = JSON.stringify(sampleValues ?? []);

  const fetchPreview = useCallback(async (signal?: AbortSignal, force = false) => {
    if (!client) return;
    const seq = ++reqSeqRef.current;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const onAbort = () => controller.abort();
    if (signal) { if (signal.aborted) controller.abort(); else signal.addEventListener('abort', onAbort, { once: true }); }
    const activeSignal = controller.signal;
    setIsLoading(true); setPreviewError(null);
    const targetCol = column || 'name', targetOut = outputColumn || `${targetCol}_norm`;
    const activeSteps = (JSON.parse(serSteps) as Array<{ type: string; params?: Record<string, unknown> | undefined }>).map((s) => {
      const { type, params } = serializeStepForBackend({ stepType: s.type as MacroStepType, enabled: true, ...(s.params ? { params: s.params } : {}) });
      return { type, params };
    });
    let samples = JSON.parse(serSamples) as string[];
    if (samples.length === 0 && column && activeSource) {
      const key = `${activeSource}:${column}`;
      if (!force && cacheRef.current[key]) samples = cacheRef.current[key] ?? [];
      else {
        const res = await client.get<{ rows?: Array<Record<string, unknown>> }>(`/api/v1/sources/${encodeURIComponent(activeSource)}/preview`, { limit: 50 }, { signal: activeSignal }).catch(() => null);
        if (activeSignal.aborted || seq !== reqSeqRef.current) { signal?.removeEventListener('abort', onAbort); return; }
        const dist = Array.from(new Set((res?.rows ?? []).map((r) => r[column]).filter((v): v is string | number | boolean => typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean').map(String))).slice(0, 8);
        if (dist.length > 0) { cacheRef.current[key] = dist; samples = dist; }
      }
    }
    const usingFallback = samples.length === 0;
    if (usingFallback) samples = DEFAULT_SAMPLES;
    try {
      const res = await client.request<{ rows?: Array<{ input_value?: string | null; output_value?: string | null }>; input_values?: Array<string | null>; output_values?: Array<string | null> }>(
        '/api/v1/normalize/macros/preview',
        {
          method: 'POST',
          body: JSON.stringify({ macro: { id: 'preview_macro', name: 'Preview', input_column: targetCol, output_column: targetOut, steps: activeSteps }, sample_values: samples }),
          signal: activeSignal,
        },
      );
      if (activeSignal.aborted || seq !== reqSeqRef.current || !res) return;
      const pairs = Array.isArray(res.rows) && res.rows.length > 0 ? res.rows.map((r) => [r.input_value ?? null, r.output_value ?? null] as const) : (res.input_values ?? []).map((raw, i) => [raw ?? null, res.output_values?.[i] ?? null] as const);
      setUsingDefaultSamples(usingFallback);
      setDiffs(pairs.map(([raw, norm], i) => ({ id: `p_${String(i)}`, raw, norm, changed: raw !== norm })));
    } catch (err: unknown) { if (!activeSignal.aborted && seq === reqSeqRef.current && !(err instanceof Error && (err.name === 'AbortError' || err.message.includes('aborted')))) setPreviewError(`Preview invalid: ${err instanceof Error ? err.message : String(err)}`); }
    finally { signal?.removeEventListener('abort', onAbort); if (!activeSignal.aborted && seq === reqSeqRef.current) setIsLoading(false); }
  }, [client, column, outputColumn, activeSource, serSteps, serSamples]);

  useEffect(() => {
    if (!client) return;
    const c = new AbortController();
    const stepsChanged = prevStepsRef.current !== null && prevStepsRef.current !== serSteps;
    prevStepsRef.current = serSteps;
    const abortAll = () => { c.abort(); abortRef.current?.abort(); reqSeqRef.current += 1; };
    if (!stepsChanged) { void fetchPreview(c.signal); return abortAll; }
    const t = setTimeout(() => { void fetchPreview(c.signal); }, 250);
    return () => { clearTimeout(t); abortAll(); };
  }, [client, serSteps, fetchPreview]);
  const changed = diffs.filter((d) => d.changed).length, pct = diffs.length > 0 ? (changed / diffs.length) * 100 : 0;
  const renderVal = (v: string | null, hi: boolean) => v === null ? <span className="italic text-muted-foreground">NULL</span> : v === '' ? <span className="italic text-muted-foreground">&quot;&quot; (empty)</span> : <span className={`px-2 py-0.5 rounded border font-mono ${hi ? 'bg-primary-tint border-primary/40 text-primary font-bold' : 'bg-card border-border'}`}>{v}</span>;

  return (
    <Card withBorder padding="sm" radius="md">
      <Group justify="space-between" pb="xs" mb="xs" className="border-b border-border">
        <Group gap="xs">
          <Eye className="w-4 h-4 text-primary" /><Text size="sm" fw={600}>Live Before / After Normalization Diff Preview</Text>
          {availableSources && availableSources.length > 1 && <NativeSelect size="xs" aria-label="Preview sample source" value={activeSource} data={availableSources.map((s) => ({ value: s, label: `Source: ${s}` }))} onChange={(e) => onSelectSource?.(e.currentTarget.value)} />}
        </Group>
        <Group gap="sm">
          <Text size="xs" c="dimmed" className="font-mono">Changed Ratio: <strong className="text-primary">{pct.toFixed(0)}%</strong> ({changed}/{diffs.length})</Text>
          <Button size="compact-xs" variant="default" leftSection={<RefreshCw className={`w-3 h-3 ${isLoading ? 'animate-spin' : ''}`} />} disabled={isLoading} onClick={() => void fetchPreview(undefined, true)}>Refresh Sample</Button>
        </Group>
      </Group>
      {previewError && <div role="alert" data-testid="macro-preview-error" className="mb-2 px-2.5 py-1.5 rounded border border-destructive/40 bg-destructive-tint text-xs text-destructive">{previewError}</div>}
      {diffs.length > 0 ? (
        <div role="table" aria-label="Normalization before and after diff preview" className="divide-y divide-border border border-border rounded-lg overflow-hidden text-xs">
          <div role="row" className="bg-muted/40 p-2 px-3 grid grid-cols-12 gap-2 text-muted-foreground font-semibold"><div role="columnheader" className="col-span-5 flex items-center gap-1.5"><span>Raw Input Value</span>{usingDefaultSamples && <Badge size="xs" variant="outline">sample</Badge>}</div><div role="columnheader" className="col-span-2 text-center">Status</div><div role="columnheader" className="col-span-5">Normalized Canonical Output</div></div>
          {diffs.map((r) => (
            <div key={r.id} role="row" className={`p-2 px-3 grid grid-cols-12 gap-2 items-center ${r.changed ? 'bg-primary-tint/20' : ''}`}>
              <div role="cell" className="col-span-5 truncate">{renderVal(r.raw, false)}</div>
              <div role="cell" className="col-span-2 text-center"><Badge size="xs" variant="light" color={r.changed ? 'teal' : 'gray'}>{r.changed ? 'MOD' : 'EQ'}</Badge></div>
              <div role="cell" className="col-span-5 truncate">{renderVal(r.norm, r.changed)}</div>
            </div>
          ))}
        </div>
      ) : <div className="p-6 text-center rounded-lg bg-muted/40 border border-border text-xs text-muted-foreground">{isLoading ? 'Loading live normalization preview...' : 'No preview transformations available.'}</div>}
    </Card>
  );
}

export function MacroStepChain(): React.JSX.Element {
  const { client } = useEngine();
  const selectedProject = useUIStore((s) => s.selectedProject);
  const [previewSource, setPreviewSource] = useState(''), [sourceFilter, setSourceFilter] = useState('all');
  const [searchQuery, setSearchQuery] = useState(''), [isRunning, setIsRunning] = useState(false);
  const { steps, setSteps, columns, sources, columnMeta, targetColumn, setTargetColumn, macrosByColumn, inputColByOutCol, syncMacros, copyStepsToColumns, flushSave, getMacrosPayload } = useMacroPipeline();
  const stepsRef = useRef(steps), prevProjRef = useRef(selectedProject), projEpochRef = useRef(0);
  stepsRef.current = steps;

  useEffect(() => {
    if (prevProjRef.current !== selectedProject) { prevProjRef.current = selectedProject; projEpochRef.current += 1; setIsRunning(false); }
    setPreviewSource(''); setSourceFilter('all');
  }, [selectedProject]);
  useEffect(() => { const fn = (e: Event) => { e.preventDefault(); if (targetColumn) syncMacros(targetColumn, stepsRef.current); }; window.addEventListener('fuse:save-active', fn); return () => window.removeEventListener('fuse:save-active', fn); }, [targetColumn, syncMacros]);

  const activeInputCol = (targetColumn ? inputColByOutCol[targetColumn] : undefined) || targetColumn;
  const isDerivedTarget = Boolean(targetColumn && activeInputCol && activeInputCol !== targetColumn);
  const derivedChildren = useMemo(
    () => (targetColumn ? Object.entries(inputColByOutCol).filter(([outCol, inCol]) => inCol === targetColumn && outCol !== targetColumn && (macrosByColumn[outCol]?.length ?? 0) > 0).map(([outCol]) => outCol) : []),
    [targetColumn, inputColByOutCol, macrosByColumn],
  );

  const updateParams = (id: string, p: Record<string, unknown>) => { if (!targetColumn) return; const next = stepsRef.current.map((x) => (x.id === id ? { ...x, params: p } : x)); stepsRef.current = next; setSteps(next); };
  const commitParams = () => { if (targetColumn) syncMacros(targetColumn, stepsRef.current); };
  const commitOnEnter = (e: React.KeyboardEvent) => { if (e.key === 'Enter') { e.preventDefault(); commitParams(); } };
  const handleRunNormalization = () => {
    if (!client) return;
    const ep = projEpochRef.current, reqProj = useUIStore.getState().selectedProject;
    const isStale = () => ep !== projEpochRef.current || useUIStore.getState().selectedProject !== reqProj;
    setIsRunning(true);
    void (async () => {
      try {
        if (!(await flushSave()) || isStale()) return;
        const r = await client.post<{ job_id?: string }>('/api/v1/normalize', { macros: getMacrosPayload() });
        if (isStale()) return;
        if (r?.job_id && !useJobStore.getState().jobs[r.job_id]) useJobProgressStore.getState().updateProgress({ jobId: r.job_id, progress: 0, status: 'queued' });
        showToast.success('Normalization run started.');
      } catch (err: unknown) { if (!isStale()) showToast.error(err instanceof Error ? err.message : String(err)); }
      finally { if (!isStale()) setIsRunning(false); }
    })();
  };

  const addPreset = (stepType: MacroStepType, label: string, defaultParams?: Record<string, unknown>) => {
    if (!targetColumn) return;
    const derivedSuffix = DERIVED_STEP_SUFFIX[stepType];
    const item: MacroStepConfig = { id: `step_${String(Date.now())}_${Math.random().toString(36).slice(2, 6)}`, stepType, label, enabled: true, params: cloneParams(defaultParams) };
    if (derivedSuffix) {
      const baseCol = activeInputCol || targetColumn;
      const derivedCol = targetColumn === `${baseCol}${derivedSuffix}` ? targetColumn : `${baseCol}${derivedSuffix}`;
      const curDerivedSteps = macrosByColumn[derivedCol] ?? [];
      if (stepType === 'double_metaphone' && curDerivedSteps.some((s) => s.enabled && s.stepType === 'double_metaphone')) {
        showToast.warning('Double Metaphone is already the terminal enabled step.');
        return;
      }
      if (curDerivedSteps.some((s) => s.enabled && s.stepType === stepType)) {
        showToast.warning(`${label} is already configured on derived column "${derivedCol}".`);
        return;
      }
      const dmIdx = curDerivedSteps.findIndex((s) => s.enabled && s.stepType === 'double_metaphone');
      const nextDerived = dmIdx >= 0 ? [...curDerivedSteps.slice(0, dmIdx), item, ...curDerivedSteps.slice(dmIdx)] : [...curDerivedSteps, item];
      syncMacros(derivedCol, nextDerived, baseCol);
      showToast.success(`Added "${label}" → derived column "${derivedCol}".`);
      return;
    }
    const dmIdx = steps.findIndex((s) => s.enabled && s.stepType === 'double_metaphone');
    const next = dmIdx >= 0 ? [...steps.slice(0, dmIdx), item, ...steps.slice(dmIdx)] : [...steps, item];
    setSteps(next); syncMacros(targetColumn, next); showToast.success(`Added "${label}" to normalization pipeline.`);
  };

  const filteredCols = useMemo(() => { const q = searchQuery.trim().toLowerCase(); return columns.filter((c) => (!q || c.toLowerCase().includes(q)) && !(sourceFilter !== 'all' && columnMeta[c]?.sources.length && !columnMeta[c].sources.includes(sourceFilter))); }, [columns, searchQuery, sourceFilter, columnMeta]);
  const otherCols = useMemo(() => columns.filter((c) => c !== targetColumn && (!inputColByOutCol[c] || inputColByOutCol[c] === c)), [columns, targetColumn, inputColByOutCol]);
  const activeColSources = activeInputCol && columnMeta[activeInputCol]?.sources.length ? columnMeta[activeInputCol].sources : sources.filter((s) => s !== 'default');
  const effectivePreviewSource = activeColSources.includes(previewSource) ? previewSource : (activeColSources[0] ?? '');

  return (
    <Card withBorder padding="sm" radius="md">
      <Group justify="space-between" pb="sm" mb="sm" className="border-b border-border" wrap="wrap">
        <div>
          <Group gap="xs">
            <Wand2 className="w-4 h-4 text-primary" aria-hidden="true" />
            <Title order={2} fz={18} lh="28px" fw={600}>
              Macro Step Chain:{' '}
              <span className="font-mono text-primary">
                {isDerivedTarget ? `${activeInputCol} → ${targetColumn}` : (targetColumn || 'None')}
              </span>
            </Title>
            {isDerivedTarget && <Badge size="xs" color="teal" variant="light">Derived Column</Badge>}
            {activeInputCol && columnMeta[activeInputCol]?.semanticType && <Badge size="xs" variant="outline">{columnMeta[activeInputCol].semanticType}</Badge>}
          </Group>
          <Text size="xs" c="dimmed">Build a step-by-step cleaning and standardization pipeline for each column.</Text>
        </div>
        <Group gap="xs" wrap="wrap">
          {otherCols.length > 0 && <NativeSelect size="xs" aria-label="Copy chain to column" disabled={!targetColumn || steps.length === 0} value="" data={[{ value: '', label: 'Copy Chain To...' }, { value: '__all__', label: `All Other (${String(otherCols.length)})` }, ...otherCols.map((c) => ({ value: c, label: c }))]} onChange={(e) => { const v = e.currentTarget.value; if (v) copyStepsToColumns(v === '__all__' ? otherCols : [v]); }} />}
          <Button size="xs" variant="default" disabled={!targetColumn} leftSection={<PlusCircle className="w-3.5 h-3.5" />} onClick={() => addPreset('custom_sql', 'Custom SQL Expression', { sql_expression: '{col}' })}>Add Custom Step</Button>
          <Button size="xs" color="red" variant="light" disabled={!targetColumn || steps.length === 0} onClick={() => { if (targetColumn) { setSteps([]); syncMacros(targetColumn, []); } }}>Clear Steps</Button>
          <Button size="xs" leftSection={<Play className="w-3.5 h-3.5" />} loading={isRunning} disabled={sources.length === 0 || columns.length === 0} onClick={handleRunNormalization}>Run Normalization</Button>
        </Group>
      </Group>
      <div className="flex flex-col lg:flex-row gap-4">
        <div className="w-full lg:w-60 shrink-0 flex flex-col gap-2 p-2.5 rounded-lg bg-muted/40 border border-border">
          <Group justify="space-between"><Text size="xs" fw={600} c="dimmed" className="tabular-nums">Columns ({filteredCols.length})</Text><Text size="xs" c="teal" className="font-mono tabular-nums">{filteredCols.filter((c) => (macrosByColumn[c]?.length ?? 0) > 0).length} active</Text></Group>
          <TextInput size="xs" value={searchQuery} onChange={(e) => setSearchQuery(e.currentTarget.value)} placeholder="Filter columns..." aria-label="Filter normalization columns" leftSection={<Search className="w-3.5 h-3.5" />} />
          {sources.length > 1 && <NativeSelect size="xs" aria-label="Filter columns by source" value={sourceFilter} data={[{ value: 'all', label: `All Sources (${String(sources.length)})` }, ...sources.map((s) => ({ value: s, label: s }))]} onChange={(e) => setSourceFilter(e.currentTarget.value)} />}
          <div className="flex lg:flex-col gap-1 overflow-x-auto lg:overflow-y-auto lg:max-h-[400px]">{filteredCols.map((col) => {
            const parent = inputColByOutCol[col];
            const isDerived = Boolean(parent && parent !== col);
            return (
              <button key={col} type="button" aria-pressed={targetColumn === col} onClick={() => setTargetColumn(col)} className={`px-2.5 py-1.5 min-h-[28px] min-w-[28px] rounded text-xs font-mono flex items-center justify-between gap-2 shrink-0 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${targetColumn === col ? 'bg-primary-tint border border-primary text-primary font-semibold' : 'bg-card border border-border text-muted-foreground'}`}>
                <span className="truncate flex items-center gap-1">{isDerived && <GitBranch className="w-3 h-3 shrink-0 text-primary" />}<span className="truncate">{col}</span></span>
                <Badge size="xs" variant="outline" className="tabular-nums">{macrosByColumn[col]?.length ?? 0}</Badge>
              </button>
            );
          })}</div>
        </div>
        <Stack gap="sm" className="flex-1 min-w-0">
          <Group gap={6} wrap="wrap" p="xs" className="rounded-lg bg-muted/40 border border-border">
            <Text size="xs" fw={500} c="dimmed">Quick add:</Text>
            {MACRO_STEP_CATALOG.filter((p) => p.quickChip).map((p) => <Button key={p.stepType} size="compact-xs" variant="default" disabled={!targetColumn} onClick={() => addPreset(p.stepType, p.label, p.defaultParams)}>+ {p.label}</Button>)}
            <NativeSelect size="xs" aria-label="Add built-in macro preset" disabled={!targetColumn} value="" data={[{ value: '', label: 'More Steps...' }, ...MACRO_STEP_CATALOG.filter((p) => !p.quickChip).map((p) => ({ value: p.stepType, label: p.label }))]} onChange={(e) => { const p = MACRO_STEP_CATALOG.find((x) => x.stepType === e.currentTarget.value); if (p) addPreset(p.stepType, p.label, p.defaultParams); }} className="ml-auto" />
          </Group>
          {derivedChildren.length > 0 && (
            <Group gap="xs" wrap="wrap" p="xs" data-testid="derived-columns-bar" className="rounded-lg bg-primary-tint/30 border border-primary/30">
              <Group gap={4}><GitBranch className="w-3.5 h-3.5 text-primary" aria-hidden="true" /><Text size="xs" fw={600}>Derived output columns:</Text></Group>
              {derivedChildren.map((dCol) => {
                const dSteps = macrosByColumn[dCol] ?? [];
                return (
                  <Group key={dCol} gap="xs" className="px-2 py-1 rounded bg-card border border-border">
                    <button type="button" onClick={() => setTargetColumn(dCol)} className="min-h-[28px] min-w-[28px] px-2 inline-flex items-center rounded text-xs font-mono font-semibold text-primary hover:underline focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary">{dCol}</button>
                    <Badge size="xs" variant="outline">{dSteps.map((s) => s.stepType).join(', ')}</Badge>
                    <ActionIcon variant="subtle" color="red" size="sm" aria-label={`Delete derived column ${dCol}`} onClick={() => { syncMacros(dCol, []); showToast.info(`Removed derived column "${dCol}".`); }}><Trash2 className="w-3.5 h-3.5" /></ActionIcon>
                  </Group>
                );
              })}
            </Group>
          )}
          {steps.length > 0 ? (
            <SortableList
              items={steps}
              getId={(s) => s.id}
              getLabel={(s) => s.label || STEP_DEFAULT_LABELS[s.stepType] || s.stepType}
              onReorder={(next) => { if (!targetColumn) return; if (hasInvalidPostDmeta(next)) { showToast.warning('Double Metaphone produces an array and must remain the last enabled step.'); return; } setSteps(next); syncMacros(targetColumn, next); }}
              renderItem={(step, ctrl) => {
                const displayLabel = step.label || STEP_DEFAULT_LABELS[step.stepType] || step.stepType;
                const desc = (typeof step.params?.description === 'string' ? step.params.description : undefined) ?? STEP_DESCRIPTIONS[step.stepType];
                const params = step.params ?? {}, selDef = SELECT_PARAMS[step.stepType];
                const sqlVal = paramStr(params.sql_expression ?? params.expression ?? params.sql);
                return (
                  <div className={`p-2.5 rounded-lg border border-border flex items-center justify-between gap-2 ${step.enabled ? 'bg-card' : 'bg-muted/40 opacity-60'}`}>
                    <Group gap="xs" wrap="nowrap" className="min-w-0 flex-1">
                      <button type="button" {...ctrl.dragHandleProps} className="cursor-grab text-muted-foreground hover:text-foreground p-1 min-w-[28px] min-h-[28px] inline-flex items-center justify-center rounded focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary" aria-label={`Drag step ${displayLabel}`}><GripVertical className="w-4 h-4" /></button>
                      <span className="text-xs font-mono text-muted-foreground w-4">{ctrl.index + 1}.</span>
                      <div className="min-w-0 flex-1">
                        <Group gap="xs"><Text size="xs" fw={600}>{displayLabel}</Text><Badge size="xs" variant="outline">{step.stepType}</Badge></Group>
                        {desc && <Text size="xs" c="dimmed">{desc}</Text>}
                        {selDef && <Group gap="xs" mt={4}><Text size="xs" c="dimmed">{selDef.label}</Text><NativeSelect size="xs" aria-label={selDef.aria} value={paramStr(params[selDef.key], selDef.def)} data={selDef.data} onChange={(e) => { updateParams(step.id, { ...params, [selDef.key]: e.currentTarget.value }); commitParams(); }} /></Group>}
                        {step.stepType === 'null_if' && <TextInput size="xs" mt={4} aria-label="Values to nullify" value={paramStr(params.values, '""')} onChange={(e) => updateParams(step.id, { ...params, values: e.currentTarget.value })} onBlur={commitParams} onKeyDown={commitOnEnter} className="max-w-xs font-mono" />}
                        {step.stepType === 'regex_replace' && <Group gap="xs" mt={4}><TextInput size="xs" aria-label="Regex pattern" placeholder="Pattern" value={paramStr(params.pattern)} onChange={(e) => updateParams(step.id, { ...params, pattern: e.currentTarget.value })} onBlur={commitParams} onKeyDown={commitOnEnter} className="w-36 font-mono" /><TextInput size="xs" aria-label="Regex replacement" placeholder="Replacement" value={paramStr(params.replacement)} onChange={(e) => updateParams(step.id, { ...params, replacement: e.currentTarget.value })} onBlur={commitParams} onKeyDown={commitOnEnter} className="w-28 font-mono" /></Group>}
                        {step.stepType === 'custom_sql' && <TextInput size="xs" mt={4} aria-label="Custom SQL expression" placeholder="e.g. lower({col})" value={sqlVal} onChange={(e) => { const v = e.currentTarget.value; updateParams(step.id, { ...params, sql_expression: v, expression: v, sql: v }); }} onBlur={commitParams} onKeyDown={commitOnEnter} className="max-w-sm font-mono" />}
                      </div>
                    </Group>
                    <Group gap={4} wrap="nowrap">
                      {ctrl.moveButtons}
                      <Switch size="xs" checked={step.enabled} onChange={() => { if (!targetColumn) return; const next = steps.map((x) => (x.id === step.id ? { ...x, enabled: !x.enabled } : x)); if (hasInvalidPostDmeta(next)) { showToast.warning('Double Metaphone produces an array and must remain the last enabled step.'); return; } setSteps(next); syncMacros(targetColumn, next); }} aria-label={`Toggle ${displayLabel}`} />
                      <ActionIcon variant="subtle" color="red" size="sm" onClick={() => { if (!targetColumn) return; const next = steps.filter((x) => x.id !== step.id); setSteps(next); syncMacros(targetColumn, next); showToast.info('Removed macro step.'); }} aria-label={`Delete ${displayLabel}`}><Trash2 className="w-3.5 h-3.5" /></ActionIcon>
                    </Group>
                  </div>
                );
              }}
            />
          ) : <div className="p-8 text-center rounded-lg bg-muted/40 border border-border text-xs text-muted-foreground">{targetColumn ? 'No macro steps configured for this column. Click a Quick Add button to build a normalization chain.' : 'Select a column above to configure its normalization pipeline.'}</div>}
          <BeforeAfterDiffPreview key={selectedProject ?? 'none'} column={activeInputCol} outputColumn={isDerivedTarget ? targetColumn : `${activeInputCol || 'name'}_norm`} steps={steps.filter((s) => s.enabled).map((s) => ({ type: s.stepType, params: s.params }))} {...(activeColSources.length > 0 ? { availableSources: activeColSources } : {})} {...(effectivePreviewSource ? { selectedSource: effectivePreviewSource } : {})} onSelectSource={setPreviewSource} />
        </Stack>
      </div>
    </Card>
  );
}
