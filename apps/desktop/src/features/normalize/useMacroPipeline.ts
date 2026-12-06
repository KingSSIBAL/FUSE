import { useState, useEffect, useRef, useCallback, useContext } from 'react';
import { QueryClientContext } from '@tanstack/react-query';
import { unwrap } from '@/api/client';
import {
  getProfileApiV1ProfileGet,
  getProjectConfigApiV1ProjectsConfigGet,
  getTableSchemaApiV1TablesTableNameSchemaGet,
  listMacrosApiV1NormalizeMacrosGet,
  putMacrosApiV1NormalizeMacrosPut,
} from '@/api/generated/endpoints';
import type { MacroDefinition } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useUIStore } from '@/state/useUIStore';
import { isGroundTruthOrInternalColumn, markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';

export type MacroStepType = 'trim_whitespace' |
  'uax15_nfkc' |
  'case_transform' |
  'strip_diacritics' |
  'synonym_lookup' |
  'null_if' |
  'collapse_whitespace' |
  'regex_replace' |
  'date_iso' |
  'phone_e164' |
  'email_rfc5321' |
  'token_sort' |
  'double_metaphone' |
  'soundex' |
  'custom_sql';
export interface MacroStepConfig {
  id: string;
  stepType: MacroStepType;
  label: string;
  enabled: boolean;
  params?: Record<string, unknown> |
  undefined;
}
export interface MacroPreset {
  stepType: MacroStepType;
  label: string;
  description: string;
  defaultParams?: Record<string, unknown> |
  undefined;
  quickChip?: boolean |
  undefined;
}
export interface ColumnNormalizationMeta {
  sources: string[];
  semanticType?: string |
  undefined;
  derivedFrom?: string |
  undefined;
}

export const MACRO_STEP_CATALOG: readonly MacroPreset[] = [
  {
    stepType: 'trim_whitespace',
    label: 'Trim Whitespace',
    description: 'Strip leading and trailing spaces',
    quickChip: true
  },
  {
    stepType: 'uax15_nfkc',
    label: 'Clean Unicode',
    description: 'Normalize Unicode compatibility & zero-width chars',
    quickChip: true
  },
  {
    stepType: 'case_transform',
    label: 'Case Transform (Lower)',
    description: 'Convert text to lowercase, UPPERCASE, or Title Case',
    defaultParams: { case: 'lower' },
    quickChip: true
  },
  {
    stepType: 'strip_diacritics',
    label: 'Strip Diacritics',
    description: 'Remove accents (e.g. é → e, ñ → n)',
    quickChip: true
  },
  {
    stepType: 'synonym_lookup',
    label: 'Synonym Lookup',
    description: 'Replace nicknames or suffixes with canonical form',
    defaultParams: { category: 'company_suffixes' },
    quickChip: true
  },
  {
    stepType: 'null_if',
    label: 'Nullify Empty / Junk',
    description: 'Convert empty strings or placeholders to NULL',
    defaultParams: { values: '""' },
    quickChip: true
  },
  {
    stepType: 'collapse_whitespace',
    label: 'Collapse Whitespace',
    description: 'Replace multiple internal spaces with a single space'
  },
  {
    stepType: 'regex_replace',
    label: 'Regex Replace',
    description: 'Replace pattern matches using regular expressions',
    defaultParams: {
      pattern: '[^a-zA-Z0-9\\s]',
      replacement: ''
    }
  },
  { stepType: 'date_iso', label: 'Standardize Date', description: 'Parse dates into standard YYYY-MM-DD format' },
  {
    stepType: 'phone_e164',
    label: 'Standardize Phone',
    description: 'Standardize phone numbers with country dial code',
    defaultParams: { country: 'US' }
  },
  {
    stepType: 'email_rfc5321',
    label: 'Standardize Email',
    description: 'Lowercase, trim, and optionally strip +tags',
    defaultParams: { strip_tag: 'false' }
  },
  {
    stepType: 'token_sort',
    label: 'Token Sort',
    description: 'Sort words alphabetically into a derived _sorted column'
  },
  {
    stepType: 'double_metaphone',
    label: 'Double Metaphone',
    description: 'Compute phonetic encoding into a derived _dmeta column'
  },
  {
    stepType: 'soundex',
    label: 'Soundex',
    description: 'Compute 4-character Soundex code into a derived _soundex column'
  },
];
export const STEP_DEFAULT_LABELS: Record<MacroStepType, string> = {
  ...(Object.fromEntries(MACRO_STEP_CATALOG.map((p) => [
    p.stepType,
    p.label
  ])) as Record<MacroStepType, string>),
  custom_sql: 'Custom SQL Expression'
};
export const STEP_DESCRIPTIONS: Record<MacroStepType, string> = {
  ...(Object.fromEntries(MACRO_STEP_CATALOG.map((p) => [
    p.stepType,
    p.description
  ])) as Record<MacroStepType, string>),
  custom_sql: 'Evaluate custom DuckDB SQL on {col}'
};

export const DERIVED_STEP_SUFFIX: Partial<Record<MacroStepType, string>> = {
  double_metaphone: '_dmeta',
  soundex: '_soundex',
  token_sort: '_sorted',
};

const FE_TO_BE: Partial<Record<MacroStepType, string>> = {
  trim_whitespace: 'trim',
  uax15_nfkc: 'nfkc',
  case_transform: 'lower',
  strip_diacritics: 'strip_accents',
  synonym_lookup: 'synonym_replace'
};
const ALIAS_GROUPS: ReadonlyArray<[MacroStepType, string[]]> = [
  [
    'trim_whitespace',
    [
      'trim',
      'strip',
      'trim_whitespace'
    ]
  ], [
    'uax15_nfkc',
    [
      'nfkc',
      'clean_unicode',
      'unicode_normalize',
      'uax15_nfkc'
    ]
  ],
  [
    'case_transform',
    [
      'lower',
      'lowercase',
      'upper',
      'uppercase',
      'title',
      'titlecase',
      'capitalize',
      'case_transform'
    ]
  ],
  [
    'synonym_lookup',
    [
      'synonym_replace',
      'synonyms',
      'replace_synonyms',
      'synonym_lookup'
    ]
  ], [
    'strip_diacritics',
    [
      'strip_accents',
      'strip_diacritics',
      'unaccent'
    ]
  ],
  [
    'null_if',
    [
      'null_if',
      'null_junk'
    ]
  ], [
    'collapse_whitespace',
    [
      'collapse_whitespace',
      'collapse_spaces',
      'clean_spaces'
    ]
  ],
  [
    'regex_replace',
    [
      'regex_replace',
      'replace_regex',
      'regex_sub'
    ]
  ], [
    'date_iso',
    [
      'date_iso',
      'date_parse',
      'date_standardize'
    ]
  ],
  [
    'phone_e164',
    [
      'phone_e164',
      'phone',
      'phone_standardize',
      'e164'
    ]
  ], [
    'email_rfc5321',
    [
      'email_rfc5321',
      'email',
      'email_standardize',
      'rfc5321'
    ]
  ],
  [
    'token_sort',
    [
      'token_sort',
      'string_sort',
      'sorted_tokens'
    ]
  ], [
    'double_metaphone',
    [
      'double_metaphone',
      'dmeta'
    ]
  ], [
    'soundex',
    ['soundex']
  ], [
    'custom_sql',
    ['custom_sql']
  ],
];
const BE_TO_FE: Record<string, MacroStepType> = Object.fromEntries(ALIAS_GROUPS.flatMap(([fe, ks]) => ks.map((k) => [
  k,
  fe
])));

export const SELECT_PARAMS: Partial<Record<MacroStepType, {
  key: string;
  label: string;
  aria: string;
  def: string;
  data: string[]
}>> = {
  case_transform: {
    key: 'case',
    label: 'Target case:',
    aria: 'Case transform mode',
    def: 'lower',
    data: [
      'lower',
      'upper',
      'title'
    ]
  },
  synonym_lookup: {
    key: 'category',
    label: 'Domain:',
    aria: 'Synonym library domain',
    def: 'company_suffixes',
    data: [
      'company_suffixes',
      'person_names',
      'address_terms',
      'project_custom'
    ]
  },
  phone_e164: {
    key: 'country',
    label: 'Country:',
    aria: 'Phone default country',
    def: 'US',
    data: [
      'US',
      'GB',
      'AU',
      'DE',
      'FR',
      'IN',
      'SG',
      'PH'
    ]
  },
  email_rfc5321: {
    key: 'strip_tag',
    label: 'Plus tag:',
    aria: 'Strip email plus tag',
    def: 'false',
    data: [
      'false',
      'true'
    ]
  },
};

const cloneParamVal = (v: unknown): unknown => (Array.isArray(v)
  ? [...(v as unknown[])]
  : v !== null &&
    typeof v === 'object'
    ? { ...(v as Record<string, unknown>) }
    : v);
export const cloneParams = (p?: Record<string, unknown>): Record<string, unknown> => Object.fromEntries(Object.entries(p ??
  {}).filter(([, v]) => v !== undefined).map(([k, v]) => [
    k,
    cloneParamVal(v)
  ]));
export const paramStr = (
  v: unknown,
  fb = ''
): string => (typeof v === 'string'
  ? v
  : typeof v === 'number' ||
    typeof v === 'boolean'
    ? String(v)
    : fb);

export function serializeStepForBackend(s: Pick<MacroStepConfig, 'stepType' |
  'enabled' |
  'params'>): {
    type: string;
    enabled: boolean;
    params: Record<string, unknown>
  } {
  const raw = cloneParams(s.params),
    type = s.stepType === 'case_transform'
      ? (raw.case === 'upper'
        ? 'upper'
        : raw.case === 'title'
          ? 'title'
          : 'lower')
      : (FE_TO_BE[s.stepType] ??
        s.stepType);
  if (s.stepType !== 'null_if') return { type, enabled: s.enabled, params: raw };
  if (Array.isArray(raw.values))
    return {
      type,
      enabled: s.enabled,
      params: {
        ...raw,
        values: (raw.values as unknown[]).map(String)
      }
    };
  const valStr = typeof raw.values === 'string' ? raw.values : '';
  return {
    type,
    enabled: s.enabled,
    params: {
      ...raw,
      values: !valStr.trim()
        ? ['']
        : valStr.split(',').map((p) => {
          const t = p.trim();
          return t === '""' ||
            t === "''"
            ? ''
            : t;
        })
    }
  };
}

export function parseRawMacroStep(s: unknown, idx: number): MacroStepConfig {
  const step = s as Record<string, unknown>, rawParams = (step.params as Record<string, unknown> | undefined) ?? {};
  const rawType = typeof step.type === 'string' &&
    step.type
    ? step.type
    : 'custom_sql',
    stepType = BE_TO_FE[rawType] ??
      (rawType as MacroStepType);
  const params = cloneParams(rawParams);
  if (stepType === 'null_if' &&
    Array.isArray(rawParams.values))
    params.values = (rawParams.values as unknown[]).map((x) => (x === ''
      ? '""'
      : String(x))).join(', ');
  if (stepType === 'case_transform' &&
    typeof params.case !== 'string') {
    const lw = rawType.toLowerCase();
    params.case = lw.startsWith('upper')
      ? 'upper'
      : lw.startsWith('title') ||
        lw === 'capitalize'
        ? 'title'
        : 'lower';
  }
  if (stepType === 'synonym_lookup' &&
    ((!params.category &&
      !params.mapping) ||
      params.category === 'given_names'))
    params.category = params.category === 'given_names'
      ? 'person_names'
      : 'company_suffixes';
  return {
    id: typeof step.id === 'string' &&
      step.id
      ? step.id
      : `step_${String(idx)}`,
    stepType,
    label: typeof step.label === 'string' &&
      step.label
      ? step.label
      : (STEP_DEFAULT_LABELS[stepType] ??
        rawType),
    enabled: typeof step.enabled === 'boolean'
      ? step.enabled
      : true,
    params
  };
}

export const hasInvalidPostDmeta = (list: MacroStepConfig[]): boolean => {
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
  const doneAt = useJobProgressStore((s) => (s.status === 'done' ? s.lastUpdated : 0));
  const [columns, setColumns] = useState<string[]>([]), [sources, setSources] = useState<string[]>([]);
  const [columnMeta, setColumnMeta] = useState<Record<string, ColumnNormalizationMeta>>({}),
    [targetColumn, setTargetColumn] = useState('');
  const [macrosByColumn, setMacrosByColumn] = useState<Record<string, MacroStepConfig[]>>({});
  const [inputColByOutCol, setInputColByOutCol] = useState<Record<string, string>>({});
  const byColRef = useRef<Record<string, MacroStepConfig[]>>({}),
    inColRef = useRef<Record<string, string>>({}),
    macroIdRef = useRef<Record<string, string>>({});
  const rawColsRef = useRef(new Set<string>()), unmatchedRef = useRef<MacroDefinition[]>([]);
  const projEpochRef = useRef(0),
    dirtyRef = useRef(false),
    editSeqRef = useRef(0),
    inFlightSeqRef = useRef(-1),
    pendingSaveRef = useRef<Promise<boolean> |
      null>(null);
  byColRef.current = macrosByColumn;

  const { selectedProject, projectRef } = useProjectGuard(() => {
    projEpochRef.current += 1;
    byColRef.current = {};
    inColRef.current = {};
    macroIdRef.current = {};
    rawColsRef.current.clear();
    unmatchedRef.current = [];
    dirtyRef.current = false;
    editSeqRef.current += 1;
    inFlightSeqRef.current = -1;
    pendingSaveRef.current = null;
    setMacrosByColumn({});
    setInputColByOutCol({});
    setColumns([]);
    setSources([]);
    setColumnMeta({});
    setTargetColumn('');
  });

  useEffect(() => {
    if (!client) return;
    let active = true;
    const startEditSeq = editSeqRef.current;
    const hadInFlight = Boolean(pendingSaveRef.current);
    const macroCols: string[] = [];
    const fetchFn = () => listMacrosApiV1NormalizeMacrosGet({ client }).then(unwrap);
    (queryClient
      ? queryClient.fetchQuery({
        queryKey: [
          ...queryKeys.normalize.macros(),
          selectedProject ??
          'none'
        ],
        queryFn: fetchFn,
        staleTime: 0
      })
      : fetchFn()).then((res) => {
        if (!active || !Array.isArray(res)) return;
        const loaded: Record<string, MacroStepConfig[]> = {},
          loadedIn: Record<string, string> = {},
          loadedIds: Record<string, string> = {},
          unmatched: MacroDefinition[] = [];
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
        const preserveLocal = dirtyRef.current ||
          Boolean(pendingSaveRef.current) ||
          hadInFlight ||
          editSeqRef.current !== startEditSeq;
        inColRef.current = preserveLocal ? { ...loadedIn, ...inColRef.current } : loadedIn;
        macroIdRef.current = preserveLocal ? { ...loadedIds, ...macroIdRef.current } : loadedIds;
        setInputColByOutCol({ ...inColRef.current });
        byColRef.current = preserveLocal ? { ...loaded, ...byColRef.current } : loaded;
        setMacrosByColumn((prev) => {
          const next = preserveLocal
            ? {
              ...loaded,
              ...prev
            }
            : loaded;
          byColRef.current = next;
          return next;
        });
        setColumns((prev) => {
          const base = preserveLocal ? prev : prev.filter((c) => rawColsRef.current.has(c));
          return Array.from(new Set([...macroCols, ...base]));
        });
        if (macroCols[0]) setTargetColumn((prev) => prev || (macroCols[0] ?? ''));
      }).catch((err: unknown) => { if (active) showToast.problem('Failed to load macros', err); });

    void (async () => {
      const cfg = await getProjectConfigApiV1ProjectsConfigGet({ client }).then(unwrap).catch(() => null);
      const srcObjs = (cfg?.sources ??
        []).filter((s): s is typeof s &
        { name: string } => typeof s?.name === 'string' &&
          s.name.length > 0);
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
          getTableSchemaApiV1TablesTableNameSchemaGet(`src_${src}`, { client }).then(unwrap)
            .catch(() => getTableSchemaApiV1TablesTableNameSchemaGet(src, { client }).then(unwrap).catch(() => null)),
          getProfileApiV1ProfileGet({ source_name: src }, { client }).then(unwrap).catch(() => null),
        ]);
        if (!active) return;
        const semByMapped: Record<string, string> = {};
        if (Array.isArray(prof?.columns)) {
          for (const c of prof.columns) {
            const r = c as unknown as Record<string, unknown>, rawName = r.column ?? r.column_name ?? r.columnName;
            if (typeof rawName === 'string') {
              const mapped = mapping[rawName] ?? rawName;
              const sem = typeof r.suggested_semantic_type === 'string'
                ? r.suggested_semantic_type
                : typeof r.semantic_type === 'string'
                  ? r.semantic_type
                  : undefined;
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

  const buildPayload = useCallback((updated: Record<string, MacroStepConfig[]>): MacroDefinition[] => [
    ...unmatchedRef.current,
    ...Object.entries(updated).filter(([c, st]) => Boolean(c) && st.length > 0).map(([c, st]) => ({
      id: macroIdRef.current[c] ?? `macro_${c}`,
      name: c,
      input_column: inColRef.current[c] ?? c,
      output_column: c,
      steps: st.map(serializeStepForBackend),
    })),
  ], []);

  const persistAll = useCallback(
    (
      updated: Record<string, MacroStepConfig[]>,
      msg = 'Saved macro steps.'
    ): Promise<boolean> => {
      if (!client) return Promise.resolve(true);
      const seq = editSeqRef.current,
        reqProj = projectRef.current,
        ep = projEpochRef.current,
        payload = buildPayload(updated);
      const isProjSwitched = () => projEpochRef.current !== ep || useUIStore.getState().selectedProject !== reqProj;
      inFlightSeqRef.current = seq;
      const p = putMacrosApiV1NormalizeMacrosPut(payload, { client })
        .then(() => {
          if (isProjSwitched()) return false;
          if (editSeqRef.current === seq) dirtyRef.current = false;
          markDownstreamStale('normalize', 'Normalization macros modified');
          void queryClient?.invalidateQueries({ queryKey: queryKeys.normalize.macros() });
          showToast.success(msg);
          return true;
        })
        .catch((err: unknown) => {
          if (isProjSwitched()) return false;
          if (editSeqRef.current === seq) dirtyRef.current = true;
          showToast.problem('Failed to save macros', err);
          return false;
        })
        .finally(() => {
          if (pendingSaveRef.current === p) {
            pendingSaveRef.current = null;
            inFlightSeqRef.current = -1;
          }
        });
      pendingSaveRef.current = p;
      return p;
    },
    [client, queryClient, buildPayload, projectRef]
  );

  const flushSave = useCallback(async (): Promise<boolean> => {
    if (pendingSaveRef.current && inFlightSeqRef.current === editSeqRef.current) return pendingSaveRef.current;
    if (dirtyRef.current) return persistAll(byColRef.current);
    return true;
  }, [persistAll]);

  const flushUnmountRef = useRef(() => { });
  flushUnmountRef.current = () => {
    if (dirtyRef.current && projectRef.current && useUIStore.getState().selectedProject === projectRef.current) {
      void persistAll(byColRef.current);
    }
  };
  useEffect(() => () => { flushUnmountRef.current(); }, []);

  const setSteps = useCallback((action: MacroStepConfig[] | ((prev: MacroStepConfig[]) => MacroStepConfig[])) => {
    if (!targetColumn) return;
    editSeqRef.current += 1;
    dirtyRef.current = true;
    const next = {
      ...byColRef.current,
      [targetColumn]: typeof action === 'function'
        ? action(byColRef.current[targetColumn] ??
          [])
        : action
    };
    byColRef.current = next;
    setMacrosByColumn(next);
  }, [targetColumn]);

  const syncMacros = useCallback(
    (
      colOrSteps: string |
        MacroStepConfig[],
      maybeSteps?: MacroStepConfig[],
      inputColOverride?: string
    ) => {
      const col = typeof colOrSteps === 'string'
        ? colOrSteps
        : targetColumn,
        nextSteps = typeof colOrSteps === 'string'
          ? (maybeSteps ??
            byColRef.current[col] ??
            [])
          : colOrSteps;
      if (!col) return;
      editSeqRef.current += 1;
      dirtyRef.current = true;
      if (inputColOverride && inputColOverride !== col) {
        inColRef.current[col] = inputColOverride;
        setInputColByOutCol({ ...inColRef.current });
        setColumnMeta((prev) => ({
          ...prev,
          [col]: {
            sources: prev[inputColOverride]?.sources
              ? [...prev[inputColOverride].sources]
              : [],
            derivedFrom: inputColOverride
          },
        }));
        setColumns((prev) => (prev.includes(col) ? prev : [...prev, col]));
      } else if (nextSteps.length === 0 &&
        inColRef.current[col] &&
        inColRef.current[col] !== col &&
        !rawColsRef.current.has(col)) {
        const parentCol = inColRef.current[col];
        delete inColRef.current[col];
        delete macroIdRef.current[col];
        setInputColByOutCol({ ...inColRef.current });
        setColumns((prev) => prev.filter((c) => c !== col));
        if (targetColumn === col) setTargetColumn(parentCol);
      }
      const updated = byColRef.current[col] === nextSteps
        ? byColRef.current
        : {
          ...byColRef.current,
          [col]: nextSteps
        };
      byColRef.current = updated;
      setMacrosByColumn(updated);
      void persistAll(updated);
    },
    [targetColumn, persistAll]
  );

  const copyStepsToColumns = useCallback((targetCols: string[]) => {
    if (!targetColumn || targetCols.length === 0) return;
    editSeqRef.current += 1;
    dirtyRef.current = true;
    const srcSteps = byColRef.current[targetColumn] ?? [], updated = { ...byColRef.current };
    const inCol = inColRef.current[targetColumn] ?? '';
    const isDerivedSrc = Boolean(inCol && inCol !== targetColumn);
    const derivedSuffix = isDerivedSrc
      ? (targetColumn.startsWith(inCol) ? targetColumn.slice(inCol.length) : `_${targetColumn}`)
      : '';
    const newDerivedCols: string[] = [];
    for (const c of targetCols) {
      if (c === targetColumn || (inColRef.current[c] && inColRef.current[c] !== c)) continue;
      const destCol = derivedSuffix ? `${c}${derivedSuffix}` : c;
      if (derivedSuffix) {
        inColRef.current[destCol] = c;
        newDerivedCols.push(destCol);
      }
      updated[destCol] = srcSteps.map((
        s,
        i
      ) => ({
        ...s,
        id: `copy_${destCol}_${String(i)}_${String(Date.now())}`,
        params: cloneParams(s.params)
      }));
    }
    if (newDerivedCols.length > 0) {
      setInputColByOutCol({ ...inColRef.current });
      setColumns((prev) => Array.from(new Set([...prev, ...newDerivedCols])));
    }
    byColRef.current = updated;
    setMacrosByColumn(updated);
    void persistAll(
      updated,
      `Copied ${String(srcSteps.length)} step(s) to ${String(targetCols.length)} column(s).`
    );
  }, [targetColumn, persistAll]);

  return {
    steps: targetColumn
      ? (macrosByColumn[targetColumn] ??
        [])
      : [],
    setSteps,
    columns,
    sources,
    columnMeta,
    targetColumn,
    setTargetColumn,
    macrosByColumn,
    inputColByOutCol,
    syncMacros,
    copyStepsToColumns,
    flushSave,
    getMacrosPayload: () => buildPayload(byColRef.current)
  };
}
