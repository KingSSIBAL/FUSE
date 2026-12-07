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
import type { MacroDefinition, ProfileColumnStats } from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useUIStore } from '@/state/useUIStore';
import { isGroundTruthOrInternalColumn, markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import {
  cloneParams,
  type ColumnNormalizationMeta,
  DERIVED_STEP_SUFFIX,
  hasInvalidPostDmeta,
  isTerminalMacroStep,
  MACRO_STEP_CATALOG,
  type MacroStepConfig,
  type MacroStepType,
  paramStr,
  parseRawMacroStep,
  SELECT_PARAMS,
  serializeStepForBackend,
  STEP_DEFAULT_LABELS,
  STEP_DESCRIPTIONS,
} from './macroCatalog';

export type { ColumnNormalizationMeta, MacroStepConfig, MacroStepType };
export {
  cloneParams,
  DERIVED_STEP_SUFFIX,
  hasInvalidPostDmeta,
  isTerminalMacroStep,
  MACRO_STEP_CATALOG,
  paramStr,
  parseRawMacroStep,
  SELECT_PARAMS,
  serializeStepForBackend,
  STEP_DEFAULT_LABELS,
  STEP_DESCRIPTIONS,
};

export function useMacroPipeline() {
  const { client } = useEngine();
  const queryClient = useContext(QueryClientContext);
  const doneAt = useJobProgressStore((s) => (s.status === 'done' ? s.lastUpdated : 0));
  const [columns, setColumns] = useState<string[]>([]);
  const [sources, setSources] = useState<string[]>([]);
  const [columnMeta, setColumnMeta] = useState<Record<string, ColumnNormalizationMeta>>({});
  const [targetColumn, setTargetColumn] = useState('');
  const [macrosByColumn, setMacrosByColumn] = useState<Record<string, MacroStepConfig[]>>({});
  const [inputColByOutCol, setInputColByOutCol] = useState<Record<string, string>>({});
  const byColRef = useRef<Record<string, MacroStepConfig[]>>({});
  const inColRef = useRef<Record<string, string>>({});
  const macroIdRef = useRef<Record<string, string>>({});
  const rawColsRef = useRef(new Set<string>());
  const unmatchedRef = useRef<MacroDefinition[]>([]);
  const projEpochRef = useRef(0);
  const dirtyRef = useRef(false);
  const editSeqRef = useRef(0);
  const inFlightSeqRef = useRef(-1);
  const pendingSaveRef = useRef<Promise<boolean> | null>(null);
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
          queryKey: [...queryKeys.normalize.macros(), selectedProject ?? 'none'],
          queryFn: fetchFn,
          staleTime: 0,
        })
      : fetchFn()
    )
      .then((res) => {
        if (!active || !Array.isArray(res)) return;
        const loaded: Record<string, MacroStepConfig[]> = {};
        const loadedIn: Record<string, string> = {};
        const loadedIds: Record<string, string> = {};
        const unmatched: MacroDefinition[] = [];
        for (const m of res) {
          const inCol = typeof m.input_column === 'string' ? m.input_column : '';
          const outCol = typeof m.output_column === 'string' && m.output_column ? m.output_column : inCol;
          if (!inCol || !outCol || loaded[outCol] !== undefined) {
            unmatched.push(m);
            continue;
          }
          loadedIn[outCol] = inCol;
          if (typeof m.id === 'string' && m.id) loadedIds[outCol] = m.id;
          if (!isGroundTruthOrInternalColumn(outCol) && !macroCols.includes(outCol)) macroCols.push(outCol);
          loaded[outCol] = Array.isArray(m.steps) ? m.steps.map(parseRawMacroStep) : [];
        }
        unmatchedRef.current = unmatched;
        const preserveLocal =
          dirtyRef.current ||
          Boolean(pendingSaveRef.current) ||
          hadInFlight ||
          editSeqRef.current !== startEditSeq;
        inColRef.current = preserveLocal ? { ...loadedIn, ...inColRef.current } : loadedIn;
        macroIdRef.current = preserveLocal ? { ...loadedIds, ...macroIdRef.current } : loadedIds;
        setInputColByOutCol({ ...inColRef.current });
        byColRef.current = preserveLocal ? { ...loaded, ...byColRef.current } : loaded;
        setMacrosByColumn((prev) => {
          const next = preserveLocal ? { ...loaded, ...prev } : loaded;
          byColRef.current = next;
          return next;
        });
        setColumns((prev) => {
          const base = preserveLocal ? prev : prev.filter((c) => rawColsRef.current.has(c));
          return Array.from(new Set([...macroCols, ...base]));
        });
        if (macroCols[0]) setTargetColumn((prev) => prev || (macroCols[0] ?? ''));
      })
      .catch((err: unknown) => {
        if (active) showToast.problem('Failed to load macros', err);
      });

    void (async () => {
      const cfg = await getProjectConfigApiV1ProjectsConfigGet({ client }).then(unwrap).catch(() => null);
      const srcObjs = (cfg?.sources ?? []).filter(
        (s): s is typeof s & { name: string } => typeof s?.name === 'string' && s.name.length > 0,
      );
      const validSrcs = srcObjs.map((s) => s.name);
      if (!active) return;
      setSources(validSrcs);
      const disc: string[] = [];
      const meta: Record<string, ColumnNormalizationMeta> = {};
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
        const src = srcObj.name;
        const mapping = srcObj.mapping ?? {};
        const [sch, prof] = await Promise.all([
          getTableSchemaApiV1TablesTableNameSchemaGet(`src_${src}`, { client })
            .then(unwrap)
            .catch(() =>
              getTableSchemaApiV1TablesTableNameSchemaGet(src, { client })
                .then(unwrap)
                .catch(() => null),
            ),
          getProfileApiV1ProfileGet({ source_name: src }, { client }).then(unwrap).catch(() => null),
        ]);
        if (!active) return;
        const semByMapped: Record<string, string> = {};
        if (Array.isArray(prof?.columns)) {
          for (const c of prof.columns) {
            const r: ProfileColumnStats & {
              column_name?: string;
              columnName?: string;
              semantic_type?: string;
            } = c;
            const rawName = r.column ?? r.column_name ?? r.columnName;
            if (typeof rawName === 'string') {
              const mapped = mapping[rawName] ?? rawName;
              const sem =
                typeof r.suggested_semantic_type === 'string'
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

  const buildPayload = useCallback(
    (updated: Record<string, MacroStepConfig[]>): MacroDefinition[] => [
      ...unmatchedRef.current,
      ...Object.entries(updated)
        .filter(([c, st]) => Boolean(c) && st.length > 0)
        .map(([c, st]) => ({
          id: macroIdRef.current[c] ?? `macro_${c}`,
          name: c,
          input_column: inColRef.current[c] ?? c,
          output_column: c,
          steps: st.map(serializeStepForBackend),
        })),
    ],
    [],
  );

  const persistAll = useCallback(
    (updated: Record<string, MacroStepConfig[]>, msg = 'Saved macro steps.'): Promise<boolean> => {
      if (!client) return Promise.resolve(true);
      const seq = editSeqRef.current;
      const reqProj = projectRef.current;
      const ep = projEpochRef.current;
      const payload = buildPayload(updated);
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
    [client, queryClient, buildPayload, projectRef],
  );

  const flushSave = useCallback(async (): Promise<boolean> => {
    if (pendingSaveRef.current && inFlightSeqRef.current === editSeqRef.current) return pendingSaveRef.current;
    if (dirtyRef.current) return persistAll(byColRef.current);
    return true;
  }, [persistAll]);

  const flushUnmountRef = useRef(() => {});
  flushUnmountRef.current = () => {
    if (dirtyRef.current && projectRef.current && useUIStore.getState().selectedProject === projectRef.current) {
      void persistAll(byColRef.current);
    }
  };
  useEffect(() => () => { flushUnmountRef.current(); }, []);

  const setSteps = useCallback(
    (action: MacroStepConfig[] | ((prev: MacroStepConfig[]) => MacroStepConfig[])) => {
      if (!targetColumn) return;
      editSeqRef.current += 1;
      dirtyRef.current = true;
      const next = {
        ...byColRef.current,
        [targetColumn]: typeof action === 'function' ? action(byColRef.current[targetColumn] ?? []) : action,
      };
      byColRef.current = next;
      setMacrosByColumn(next);
    },
    [targetColumn],
  );

  const syncMacros = useCallback(
    (colOrSteps: string | MacroStepConfig[], maybeSteps?: MacroStepConfig[], inputColOverride?: string) => {
      const col = typeof colOrSteps === 'string' ? colOrSteps : targetColumn;
      const nextSteps =
        typeof colOrSteps === 'string' ? (maybeSteps ?? byColRef.current[col] ?? []) : colOrSteps;
      if (!col) return;
      editSeqRef.current += 1;
      dirtyRef.current = true;
      if (inputColOverride && inputColOverride !== col) {
        inColRef.current[col] = inputColOverride;
        setInputColByOutCol({ ...inColRef.current });
        setColumnMeta((prev) => ({
          ...prev,
          [col]: {
            sources: prev[inputColOverride]?.sources ? [...prev[inputColOverride].sources] : [],
            derivedFrom: inputColOverride,
          },
        }));
        setColumns((prev) => (prev.includes(col) ? prev : [...prev, col]));
      } else if (
        nextSteps.length === 0 &&
        inColRef.current[col] &&
        inColRef.current[col] !== col &&
        !rawColsRef.current.has(col)
      ) {
        const parentCol = inColRef.current[col];
        delete inColRef.current[col];
        delete macroIdRef.current[col];
        setInputColByOutCol({ ...inColRef.current });
        setColumns((prev) => prev.filter((c) => c !== col));
        if (targetColumn === col) setTargetColumn(parentCol);
      }
      const updated =
        byColRef.current[col] === nextSteps ? byColRef.current : { ...byColRef.current, [col]: nextSteps };
      byColRef.current = updated;
      setMacrosByColumn(updated);
      void persistAll(updated);
    },
    [targetColumn, persistAll],
  );

  const copyStepsToColumns = useCallback(
    (targetCols: string[]) => {
      if (!targetColumn || targetCols.length === 0) return;
      editSeqRef.current += 1;
      dirtyRef.current = true;
      const srcSteps = byColRef.current[targetColumn] ?? [];
      const updated = { ...byColRef.current };
      const inCol = inColRef.current[targetColumn] ?? '';
      const isDerivedSrc = Boolean(inCol && inCol !== targetColumn);
      const derivedSuffix = isDerivedSrc
        ? targetColumn.startsWith(inCol)
          ? targetColumn.slice(inCol.length)
          : `_${targetColumn}`
        : '';
      const newDerivedCols: string[] = [];
      for (const c of targetCols) {
        if (c === targetColumn || (inColRef.current[c] && inColRef.current[c] !== c)) continue;
        const destCol = derivedSuffix ? `${c}${derivedSuffix}` : c;
        if (derivedSuffix) {
          inColRef.current[destCol] = c;
          newDerivedCols.push(destCol);
        }
        updated[destCol] = srcSteps.map((s, i) => ({
          ...s,
          id: `copy_${destCol}_${String(i)}_${String(Date.now())}`,
          params: cloneParams(s.params),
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
        `Copied ${String(srcSteps.length)} step(s) to ${String(targetCols.length)} column(s).`,
      );
    },
    [targetColumn, persistAll],
  );

  return {
    steps: targetColumn ? (macrosByColumn[targetColumn] ?? []) : [],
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
    getMacrosPayload: () => buildPayload(byColRef.current),
  };
}
