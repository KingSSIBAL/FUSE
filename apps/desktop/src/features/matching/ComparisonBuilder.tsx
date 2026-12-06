import React, { useState, useEffect, useCallback, useRef, useMemo, useContext } from 'react';
import { Alert, Badge, Button, Card, Code, Group, Modal, Select, Stack, Text, TextInput } from '@mantine/core';
import { QueryClientContext } from '@tanstack/react-query';
import { AlertCircle, Code2, Copy } from 'lucide-react';
import { unwrap } from '@/api/client';
import {
  compileComparisonApiV1ComparisonsCompilePost,
  getComparisonPaletteApiV1ComparisonsPaletteGet,
  getComparisonsSettingsJsonApiV1ComparisonsSettingsJsonGet,
  getProfileApiV1ProfileGet,
  listComparisonTemplatesApiV1ComparisonsTemplatesGet,
  listComparisonsApiV1ComparisonsGet,
  updateComparisonsApiV1ComparisonsPut,
} from '@/api/generated/endpoints';
import type {
  ComparisonCompileRequest,
  ComparisonConfig,
  ComparisonLevelMeta,
  SplinkSettingsJsonResponse,
} from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useUIStore } from '@/state/useUIStore';
import { copyToClipboard } from '@/lib/clipboard';
import { isGroundTruthOrInternalColumn, markDownstreamStale, useProjectColumns } from '@/lib/columnUtils';
import { asStr } from '@/lib/format';
import { showToast } from '@/lib/toast';
import {
  ComparisonLevelEditor,
  computeUpdatedComparisons,
  inferPresetForColumn,
  mapRawLevel,
  type ComparisonLevelItem,
  type ComparisonPresetType,
} from './ComparisonLevelEditor';

const FALLBACK_PALETTE_LEVELS: ComparisonLevelMeta[] = [
  {
    name: 'ExactMatchLevel',
    category: 'Basic',
    description: 'Exact column match',
    example: "exact_match_level('col')"
  },
  {
    name: 'JaroWinklerLevel',
    category: 'String',
    description: 'Jaro-Winkler similarity >= threshold',
    example: "jaro_winkler_level('col', 0.9)"
  },
  {
    name: 'JaroLevel',
    category: 'String',
    description: 'Jaro similarity >= threshold',
    example: "jaro_level('col', 0.9)"
  },
  {
    name: 'LevenshteinLevel',
    category: 'String',
    description: 'Levenshtein edit distance <= threshold',
    example: "levenshtein_level('col', 1)"
  },
  {
    name: 'DamerauLevenshteinLevel',
    category: 'String',
    description: 'Damerau-Levenshtein distance <= threshold',
    example: "damerau_levenshtein_level('col', 1)"
  },
  {
    name: 'JaccardLevel',
    category: 'String',
    description: 'Jaccard similarity >= threshold',
    example: "jaccard_level('col', 0.8)"
  },
  {
    name: 'ColumnsReversedLevel',
    category: 'Multi-column',
    description: 'Columns match in reverse order',
    example: "columns_reversed_level('c1', 'c2')"
  },
  {
    name: 'ArrayIntersectLevel',
    category: 'Array',
    description: 'Array intersection level',
    example: "array_intersect_level('col', 1)"
  },
  {
    name: 'ArraySubsetLevel',
    category: 'Array',
    description: 'Array subset match level',
    example: "array_subset_level('col')"
  },
  {
    name: 'AbsoluteDateDifferenceLevel',
    category: 'Date',
    description: 'Absolute date difference <= days',
    example: "abs_date_diff_level('col', 30)"
  },
  {
    name: 'AbsoluteDifferenceLevel',
    category: 'Numeric',
    description: 'Absolute difference <= threshold',
    example: "abs_diff_level('col', 5)"
  },
];

const FALLBACK_COMPARATORS = [
  'ExactMatch', 'LevenshteinAtThresholds', 'DamerauLevenshteinAtThresholds', 'JaroAtThresholds',
  'JaroWinklerAtThresholds', 'JaccardAtThresholds', 'PairwiseStringDistanceFunctionAtThresholds',
  'DistanceFunctionAtThresholds', 'ArrayIntersectAtSizes', 'AbsoluteDateDifferenceAtThresholds',
  'AbsoluteTimeDifferenceAtThresholds', 'DistanceInKMAtThresholds', 'CustomComparison',
  'NameComparison', 'ForenameSurnameComparison', 'DateOfBirthComparison', 'EmailComparison',
  'PostcodeComparison', 'CosineSimilarityAtThresholds',
];

interface ComparisonTemplateItem {
  id: string;
  name: string;
  description?: string;
  comparisons: Array<Record<string, unknown>>;
}

function isComparisonTemplateItem(raw: unknown): raw is ComparisonTemplateItem {
  if (!raw || typeof raw !== 'object') return false;
  const t = raw as Record<string, unknown>;
  return typeof t.id === 'string' &&
    Boolean(t.id) &&
    typeof t.name === 'string' &&
    Boolean(t.name) &&
    Array.isArray(t.comparisons);
}

function colKey(c: Record<string, unknown>): string {
  return asStr(c.output_column_name ?? c.column_name, '');
}

function levelsForCol(list: Array<Record<string, unknown>>, col: string): ComparisonLevelItem[] {
  const comp = list.find((c) => colKey(c) === col);
  return comp && Array.isArray(comp.comparison_levels)
    ? (comp.comparison_levels as Array<Record<string, unknown>>).map(mapRawLevel)
    : [];
}

export function ComparisonBuilder({ disabled = false }: { disabled?: boolean | undefined } = {}): React.JSX.Element {
  const { client } = useEngine();
  const qc = useContext(QueryClientContext);
  const projectCols = useProjectColumns(client);
  const [compList, setCompList] = useState<Array<Record<string, unknown>>>([]);
  const compListRef = useRef<Array<Record<string, unknown>>>(compList);
  compListRef.current = compList;
  const committedCompListRef = useRef<Array<Record<string, unknown>>>([]);
  const [levels, setLevels] = useState<ComparisonLevelItem[]>([]);
  const levelsRef = useRef<ComparisonLevelItem[]>(levels);
  levelsRef.current = levels;
  const saveSeqRef = useRef(0);
  const committedSeqRef = useRef(0);
  const rolledBackSeqRef = useRef(0);
  const compiledEnvelopeRef = useRef(false);
  const compilingRef = useRef(false);
  const compileSeqRef = useRef(0);
  const jsonSeqRef = useRef(0);
  const [compCols, setCompCols] = useState<string[]>([]);
  const [selectedCol, setSelectedCol] = useState('');
  const selectedColRef = useRef(selectedCol);
  selectedColRef.current = selectedCol;
  const [partnerCol, setPartnerCol] = useState('');
  const [preset, setPreset] = useState<ComparisonPresetType>('name_phonetic');
  const [paletteOptions, setPaletteOptions] = useState<Array<{ value: string; label: string }>>(
    () => FALLBACK_COMPARATORS.map((name) => ({ value: name, label: name })),
  );
  const [paletteLevels, setPaletteLevels] = useState<ComparisonLevelMeta[]>(FALLBACK_PALETTE_LEVELS);
  const [selectedComparator, setSelectedComparator] = useState('JaroWinklerAtThresholds');
  const [paramsJson, setParamsJson] = useState('');
  const [compiling, setCompiling] = useState(false);
  const [templates, setTemplates] = useState<ComparisonTemplateItem[]>([]);
  const [selectedTemplateId, setSelectedTemplateId] = useState<string | null>(null);
  const [applyingTemplate, setApplyingTemplate] = useState(false);
  const [colTypes, setColTypes] = useState<Record<string, string>>({});
  const colTypesRef = useRef<Record<string, string>>({});
  colTypesRef.current = colTypes;
  const [jsonModalOpen, setJsonModalOpen] = useState(false);
  const [splinkJson, setSplinkJson] = useState<SplinkSettingsJsonResponse | null>(null);
  const [jsonLoading, setJsonLoading] = useState(false);
  const [jsonError, setJsonError] = useState<string | null>(null);

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    saveSeqRef.current += 1;
    committedSeqRef.current = saveSeqRef.current;
    committedCompListRef.current = [];
    rolledBackSeqRef.current = 0;
    compiledEnvelopeRef.current = false;
    compilingRef.current = false;
    compileSeqRef.current += 1;
    jsonSeqRef.current += 1;
    compListRef.current = [];
    setCompList([]);
    setCompCols([]);
    setLevels([]);
    levelsRef.current = [];
    setSelectedCol('');
    selectedColRef.current = '';
    setPartnerCol('');
    setPreset('name_phonetic');
    setParamsJson('');
    setCompiling(false);
    setApplyingTemplate(false);
    setColTypes({});
    colTypesRef.current = {};
    setJsonModalOpen(false);
    setSplinkJson(null);
    setJsonLoading(false);
    setJsonError(null);
  });

  useEffect(() => () => {
    compilingRef.current = false;
    compileSeqRef.current += 1;
    jsonSeqRef.current += 1;
  }, []);

  useEffect(() => {
    if (!client) return;
    let active = true;
    void getComparisonPaletteApiV1ComparisonsPaletteGet({ client }).then((resp) => {
      const res = unwrap(resp);
      if (!active || !res || Array.isArray(res) || typeof res !== 'object') return;
      const raw = res.comparisons;
      if (Array.isArray(raw)) {
        const opts = raw
          .map((c) => (c && typeof c === 'object' ? asStr(c.name, '') : ''))
          .filter(Boolean)
          .map((name) => ({ value: name, label: name }));
        if (opts.length > 0) {
          setPaletteOptions(opts);
          setSelectedComparator((prev) => (opts.some((o) => o.value === prev) ? prev : (opts[0]?.value ?? prev)));
        }
      }
      if (Array.isArray(res.levels)) {
        const lvls = res.levels.filter((lv): lv is ComparisonLevelMeta => Boolean(lv &&
          typeof lv === 'object' &&
          typeof lv.name === 'string' &&
          lv.name));
        if (lvls.length > 0) setPaletteLevels(lvls);
      }
    }).catch(() => { });
    void listComparisonTemplatesApiV1ComparisonsTemplatesGet({ client }).then((resp) => {
      const res = unwrap(resp) as unknown[];
      if (!active || !Array.isArray(res)) return;
      const valid = res.filter(isComparisonTemplateItem);
      setTemplates(valid);
      setSelectedTemplateId((prev) => (prev && valid.some((t) => t.id === prev) ? prev : (valid[0]?.id ?? null)));
    }).catch(() => { });
    return () => { active = false; };
  }, [client]);

  useEffect(() => {
    const isStale = captureGuard();
    if (!client) return;
    let cancelled = false;
    void listComparisonsApiV1ComparisonsGet({ client }).then((resp) => {
      const res = unwrap(resp) as unknown as Array<Record<string, unknown>>;
      if (cancelled || isStale() || !Array.isArray(res)) return;
      saveSeqRef.current += 1;
      committedSeqRef.current = saveSeqRef.current;
      committedCompListRef.current = res;
      rolledBackSeqRef.current = 0;
      compiledEnvelopeRef.current = false;
      compListRef.current = res;
      setCompList(res);
      const cols = res.map(colKey).filter((c) => c && !isGroundTruthOrInternalColumn(c));
      const col = cols.includes('first_name') ? 'first_name' : (cols[0] ?? selectedColRef.current);
      setSelectedCol(col);
      selectedColRef.current = col;
      if (col) setPreset(inferPresetForColumn(col));
      const mapped = col ? levelsForCol(res, col) : [];
      setLevels(mapped); levelsRef.current = mapped;
      setCompCols(cols);
    }).catch((err: unknown) => { if (!cancelled && !isStale()) showToast.problem('Failed to load comparisons', err); });
    void getProfileApiV1ProfileGet(undefined, { client }).then(unwrap).catch(() => []).then((res) => {
      if (cancelled || isStale()) return;
      const rawCols = Array.isArray(res)
        ? res
        : (res &&
          typeof res === 'object' &&
          Array.isArray((res as { columns?: unknown }).columns)
          ? (res as { columns: unknown[] }).columns
          : []);
      const nextTypes: Record<string, string> = {};
      for (const item of rawCols) {
        if (!item || typeof item !== 'object') continue;
        const rec = item as Record<string, unknown>;
        const cname = asStr(rec.column ?? rec.name, '');
        const ctype = asStr(rec.inferred_type ?? rec.dtype, '');
        if (cname && ctype) nextTypes[cname] = ctype;
      }
      colTypesRef.current = nextTypes;
      setColTypes(nextTypes);
    });
    return () => { cancelled = true; };
  }, [captureGuard, client, selectedProject]);

  const allCols = useMemo(() => Array.from(new Set([...compCols, ...projectCols])), [compCols, projectCols]);
  const activeOptionCol = allCols.includes(selectedCol) ? selectedCol : (allCols[0] ?? '');
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const selectColumn = useCallback((col: string) => {
    compiledEnvelopeRef.current = false;
    compileSeqRef.current += 1;
    compilingRef.current = false;
    setCompiling(false);
    setSelectedCol(col);
    selectedColRef.current = col;
    setPreset(inferPresetForColumn(col));
    const mapped = levelsForCol(compListRef.current, col);
    setLevels(mapped);
    levelsRef.current = mapped;
  }, []);
  const handleOptionKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    if (allCols.length === 0) return;
    let nextIdx = -1;
    if (e.key === 'ArrowDown') nextIdx = (idx + 1) % allCols.length;
    else if (e.key === 'ArrowUp') nextIdx = (idx - 1 + allCols.length) % allCols.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = allCols.length - 1;
    if (nextIdx >= 0) {
      e.preventDefault();
      const nextCol = allCols[nextIdx];
      if (nextCol) {
        selectColumn(nextCol);
        optionRefs.current[nextIdx]?.focus();
      }
    }
  };
  const partnerOptions = useMemo(() => allCols.filter((c) => c !== selectedCol), [allCols, selectedCol]);
  const effectivePartnerCol = partnerOptions.includes(partnerCol) ? partnerCol : (partnerOptions[0] ?? selectedCol);

  useEffect(() => {
    if (allCols.length === 0) {
      if (selectedCol !== '' && selectedColRef.current === selectedCol) {
        selectedColRef.current = '';
        setSelectedCol('');
        setLevels([]);
        levelsRef.current = [];
      }
      return;
    }
    if (!allCols.includes(selectedCol) && selectedColRef.current === selectedCol) {
      const first = allCols[0];
      if (first) {
        selectedColRef.current = first;
        setSelectedCol(first);
        setPreset(inferPresetForColumn(first));
        const mapped = levelsForCol(compList, first);
        if (mapped.length > 0 || selectedCol !== '') {
          setLevels(mapped);
          levelsRef.current = mapped;
        }
      }
    }
  }, [allCols, compList, selectedCol]);

  const persistComparisons = useCallback((
    updatedComps: Array<Record<string, unknown>>,
    nextCol: string,
    nextLevels: ComparisonLevelItem[],
    reason: string,
    successMsg: string,
    errorPrefix: string,
    updateCols = false,
  ) => {
    const isStale = captureGuard();
    const seq = ++saveSeqRef.current;
    rolledBackSeqRef.current = 0;
    markDownstreamStale('comparisons', reason);
    if (nextCol !== selectedColRef.current) {
      setSelectedCol(nextCol);
      selectedColRef.current = nextCol;
      setPreset(inferPresetForColumn(nextCol));
    }
    setLevels(nextLevels);
    levelsRef.current = nextLevels;
    compListRef.current = updatedComps;
    setCompList(updatedComps);
    if (updateCols) {
      setCompCols(updatedComps.map(colKey).filter((c) => c && !isGroundTruthOrInternalColumn(c)));
    }
    if (!client) return;
    updateComparisonsApiV1ComparisonsPut(updatedComps as unknown as ComparisonConfig[], { client })
      .then(() => {
        if (!isStale() && seq > committedSeqRef.current) {
          committedSeqRef.current = seq;
          committedCompListRef.current = updatedComps;
          void qc?.invalidateQueries({ queryKey: queryKeys.comparisons.all });
          void qc?.invalidateQueries({ queryKey: queryKeys.charts.all });
          if (seq === saveSeqRef.current || rolledBackSeqRef.current === saveSeqRef.current) {
            if (rolledBackSeqRef.current === saveSeqRef.current) {
              compListRef.current = updatedComps;
              setCompList(updatedComps);
              const resynced = levelsForCol(updatedComps, selectedColRef.current);
              setLevels(resynced);
              levelsRef.current = resynced;
            }
            showToast.success(successMsg);
          }
        }
      })
      .catch((err: unknown) => {
        if (!isStale() && seq === saveSeqRef.current) {
          rolledBackSeqRef.current = seq;
          const committed = committedCompListRef.current;
          compListRef.current = committed;
          setCompList(committed);
          if (updateCols) {
            setCompCols(committed.map(colKey).filter((c) => c && !isGroundTruthOrInternalColumn(c)));
          }
          const rolledBack = levelsForCol(committed, selectedColRef.current);
          setLevels(rolledBack);
          levelsRef.current = rolledBack;
          showToast.problem(errorPrefix, err);
        }
      });
  }, [captureGuard, client, qc]);

  const syncLevels = useCallback(
    (
      nextLevels: ComparisonLevelItem[],
      preserveCompiled = false,
      comparisonDescription?: string
    ) => {
      const col = selectedColRef.current;
      const updatedComps = computeUpdatedComparisons(
        compListRef.current,
        col,
        nextLevels,
        preserveCompiled,
        comparisonDescription,
        colTypesRef.current[col]
      );
      persistComparisons(
        updatedComps,
        col,
        nextLevels,
        'Comparison levels modified',
        'Saved comparison levels.',
        'Failed to save comparison levels',
        preserveCompiled
      );
    },
    [persistComparisons]
  );

  const activeHasSavedLevels = useMemo(
    () => Boolean(selectedCol) &&
      compList.some((c) => colKey(c) === selectedCol &&
        Array.isArray(c.comparison_levels) &&
        c.comparison_levels.length > 0),
    [compList, selectedCol],
  );

  const handleRemoveComparison = () => {
    if (!selectedCol || !activeHasSavedLevels) return;
    compiledEnvelopeRef.current = false;
    const nextComps = compListRef.current.filter((c) => colKey(c) !== selectedCol);
    const nextCompCols = nextComps.map(colKey).filter((c) => c && !isGroundTruthOrInternalColumn(c));
    const mergedCols = Array.from(new Set([...nextCompCols, ...projectCols]));
    const nextCol = mergedCols.includes(selectedCol) ? selectedCol : (mergedCols[0] ?? '');
    const nextLevels = nextCol ? levelsForCol(nextComps, nextCol) : [];
    persistComparisons(
      nextComps,
      nextCol,
      nextLevels,
      `Removed comparison for ${selectedCol}`,
      `Removed comparison for "${selectedCol}".`,
      'Failed to remove comparison',
      true
    );
  };

  const handleCompileComparator = async () => {
    if (!client || !selectedCol || !selectedComparator || compilingRef.current) return;
    let parsedParams: Record<string, unknown> | undefined;
    if (paramsJson.trim()) {
      try {
        const raw: unknown = JSON.parse(paramsJson);
        if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
          showToast.error('Comparator params must be a JSON object.');
          return;
        }
        parsedParams = raw as Record<string, unknown>;
      } catch {
        showToast.error('Invalid JSON in comparator params.');
        return;
      }
    }
    const isProjectStale = captureGuard();
    const reqCol = selectedCol;
    const seq = ++compileSeqRef.current;
    const isStale = () => isProjectStale() || compileSeqRef.current !== seq || selectedColRef.current !== reqCol;
    compilingRef.current = true;
    setCompiling(true);
    try {
      const body: Record<string, unknown> = {
        comparison_type: selectedComparator,
        column: reqCol,
        ...(effectivePartnerCol && effectivePartnerCol !== reqCol ? { partner_column: effectivePartnerCol } : {}),
        ...(parsedParams ? { params: parsedParams } : {}),
      };
      const res = unwrap(await compileComparisonApiV1ComparisonsCompilePost(
        body as unknown as ComparisonCompileRequest,
        { client }
      ));
      if (isStale()) return;
      const rawLevels = Array.isArray(res?.comparison_levels)
        ? (res.comparison_levels as unknown as Array<Record<string, unknown>>)
        : [];
      const mapped = rawLevels.map((lv, idx) => mapRawLevel(lv, idx));
      if (mapped.length === 0) {
        showToast.error('Compiled comparator returned no comparison levels.');
        return;
      }
      const targetCol = typeof res?.output_column_name === 'string' &&
        res.output_column_name.trim()
        ? res.output_column_name.trim()
        : selectedColRef.current;
      const compiledDesc = typeof res?.comparison_description === 'string' ? res.comparison_description : undefined;
      compiledEnvelopeRef.current = true;
      const updatedComps = computeUpdatedComparisons(
        compListRef.current,
        targetCol,
        mapped,
        true,
        compiledDesc,
        colTypesRef.current[targetCol]
      );
      persistComparisons(
        updatedComps,
        targetCol,
        mapped,
        'Comparison levels modified',
        'Saved comparison levels.',
        'Failed to save comparison levels',
        true
      );
    } catch (err: unknown) {
      if (!isStale()) {
        showToast.problem('Failed to compile comparator', err);
      }
    } finally {
      if (!isStale()) {
        compilingRef.current = false;
        setCompiling(false);
      }
    }
  };

  const handleApplyTemplate = () => {
    const tmpl = templates.find((t) => t.id === selectedTemplateId);
    if (!tmpl || applyingTemplate) return;
    compiledEnvelopeRef.current = false;
    setApplyingTemplate(true);
    try {
      const tmplByCol = new Map<string, Record<string, unknown>>();
      for (const tc of tmpl.comparisons) {
        const key = colKey(tc);
        if (key) tmplByCol.set(key, tc);
      }
      const merged = compListRef.current.map((c) => tmplByCol.get(colKey(c)) ?? c);
      for (const [key, tc] of tmplByCol) {
        if (!merged.some((c) => colKey(c) === key)) merged.push(tc);
      }
      const curLevels = levelsForCol(merged, selectedColRef.current);
      const firstTmplCol = tmpl.comparisons[0] ? colKey(tmpl.comparisons[0]) : '';
      const nextCol = curLevels.length > 0 || !firstTmplCol ? selectedColRef.current : firstTmplCol;
      const nextLevels = nextCol === selectedColRef.current ? curLevels : levelsForCol(merged, nextCol);
      persistComparisons(
        merged,
        nextCol,
        nextLevels,
        `Applied comparison template ${tmpl.name}`,
        `Applied template "${tmpl.name}".`,
        'Failed to apply comparison template',
        true
      );
    } finally {
      setApplyingTemplate(false);
    }
  };

  useEffect(() => {
    const onSave = (e: Event) => {
      if (disabled || jsonModalOpen || useUIStore.getState().activeModal !== null) return;
      if (levelsRef.current.length > 0) {
        e.preventDefault();
        syncLevels(levelsRef.current, compiledEnvelopeRef.current);
      }
    };
    window.addEventListener('fuse:save-active', onSave);
    return () => { window.removeEventListener('fuse:save-active', onSave); };
  }, [disabled, jsonModalOpen, syncLevels]);

  const handleViewSplinkJson = async () => {
    if (!client) return;
    const isProjectStale = captureGuard();
    const seq = ++jsonSeqRef.current;
    const isStale = () => isProjectStale() || jsonSeqRef.current !== seq;
    setJsonModalOpen(true);
    setJsonLoading(true);
    setJsonError(null);
    try {
      const data: SplinkSettingsJsonResponse = unwrap(await getComparisonsSettingsJsonApiV1ComparisonsSettingsJsonGet({ client }));
      if (isStale()) return;
      setSplinkJson(data);
    } catch (err: unknown) {
      if (isStale()) return;
      setSplinkJson(null);
      setJsonError(err instanceof Error ? err.message : String(err));
    } finally {
      if (!isStale()) setJsonLoading(false);
    }
  };

  const handleCopySplinkJson = async () => {
    if (!splinkJson) return;
    const formatted = JSON.stringify(splinkJson, null, 2);
    const ok = await copyToClipboard(formatted);
    if (ok) showToast.success('Copied Splink settings JSON to clipboard.');
    else showToast.error('Clipboard is unavailable in this environment.');
  };

  return (
    <div className="grid grid-cols-1 md:grid-cols-[200px_1fr] gap-4 items-start">
      <Card withBorder radius="md" padding="sm">
        <Stack gap="xs">
          <Text size="xs" fw={600} c="dimmed">Comparison columns</Text>
          {allCols.length > 0 ? (
            <Stack role="listbox" aria-label="Select comparison column" gap={4}>
              {allCols.map((col, idx) => {
                const comp = compList.find((c) => colKey(c) === col);
                const cnt = Array.isArray(comp?.comparison_levels)
                  ? comp.comparison_levels.length
                  : col === selectedCol
                    ? levels.length
                    : 0;
                return (
                  <Button
                    key={col}
                    ref={(el) => { optionRefs.current[idx] = el; }}
                    size="xs"
                    fullWidth
                    justify="space-between"
                    variant={col === selectedCol ? 'light' : 'default'}
                    role="option"
                    aria-selected={col === selectedCol}
                    tabIndex={col === activeOptionCol ? 0 : -1}
                    onClick={() => selectColumn(col)}
                    onKeyDown={(e) => handleOptionKeyDown(e, idx)}
                  >
                    <span className="font-mono truncate">{col}</span>
                    <Badge size="xs" variant="transparent" className="tabular-nums">{cnt}</Badge>
                  </Button>
                );
              })}
            </Stack>
          ) : (
            <Text size="xs" c="dimmed">Ingest a source table to configure column comparisons.</Text>
          )}
          <Select
            size="xs"
            label="Partner Column"
            aria-label="Partner column"
            placeholder="No other column"
            data={partnerOptions}
            value={partnerOptions.includes(effectivePartnerCol) ? effectivePartnerCol : null}
            disabled={partnerOptions.length === 0}
            onChange={(v) => { if (v) setPartnerCol(v); }}
          />
          {activeHasSavedLevels ? (
            <Button
              size="xs"
              variant="subtle"
              color="red"
              aria-label="Remove column comparison"
              onClick={handleRemoveComparison}
            >Remove</Button>
          ) : null}
        </Stack>
      </Card>
      <Stack gap="sm">
        <Card withBorder radius="md" padding="sm">
          <Group gap="md" align="flex-end" wrap="wrap">
            <Group gap="xs" align="flex-end" style={{ flex: 1, minWidth: 260 }}>
              <Select
                size="xs"
                label="Splink 5 Comparator"
                aria-label="Splink comparator"
                searchable
                data={paletteOptions}
                value={selectedComparator}
                onChange={(v) => { if (v) setSelectedComparator(v); }}
                style={{ flex: 1, minWidth: 180 }}
              />
              <TextInput
                size="xs"
                label="Params (JSON)"
                aria-label="Comparator params"
                placeholder='e.g. {"thresholds": [1, 2]}'
                value={paramsJson}
                onChange={(e) => { setParamsJson(e.currentTarget.value); }}
                style={{ minWidth: 190 }}
              />
              <Button
                size="xs"
                variant="light"
                loading={compiling}
                disabled={!client ||
                  !selectedCol ||
                  !selectedComparator}
                onClick={() => {
                  void handleCompileComparator();
                }}
              >Compile Comparator</Button>
            </Group>
            <Group gap="xs" align="flex-end" style={{ flex: 1, minWidth: 260 }}>
              <Select
                size="xs"
                label="Load Template"
                aria-label="Comparison template"
                placeholder="No templates"
                data={templates.map((t) => ({ value: t.id, label: t.name }))}
                value={selectedTemplateId}
                disabled={templates.length === 0}
                onChange={setSelectedTemplateId}
                style={{ flex: 1, minWidth: 170 }}
              />
              <Button
                size="xs"
                variant="default"
                loading={applyingTemplate}
                disabled={!client ||
                  !selectedTemplateId}
                onClick={handleApplyTemplate}
              >Apply Template</Button>
              <Button
                size="xs"
                variant="default"
                data-testid="view-splink-json-btn"
                disabled={!client}
                leftSection={<Code2 size={14} />}
                onClick={() => {
                  void handleViewSplinkJson();
                }}
              >View Splink JSON</Button>
            </Group>
          </Group>
        </Card>
        {selectedCol ? (
          <ComparisonLevelEditor
            selectedCol={selectedCol}
            partnerCol={effectivePartnerCol}
            columnType={colTypes[selectedCol]}
            preset={preset}
            onPresetChange={setPreset}
            levels={levels}
            onLevelsChange={(next) => {
              compiledEnvelopeRef.current = false;
              syncLevels(
                next,
                false
              );
            }}
            paletteLevels={paletteLevels}
          />
        ) : (
          <Card withBorder radius="md" padding="md">
            <Text size="xs" c="dimmed" ta="center">No comparison column selected.</Text>
          </Card>
        )}
      </Stack>
      <Modal
        opened={jsonModalOpen}
        onClose={() => {
          jsonSeqRef.current += 1;
          setJsonLoading(false);
          setJsonModalOpen(false);
        }}
        title="Compiled Splink 5 Settings JSON"
        size="lg"
        withinPortal={false}
        transitionProps={{ duration: 0 }}
        closeButtonProps={{ 'aria-label': 'Close Splink settings JSON modal' }}
      >
        <Stack gap="sm">
          {jsonLoading ? (
            <Text size="xs" c="dimmed">Compiling Splink 5 settings dictionary...</Text>
          ) : jsonError ? (
            <Alert color="orange" role="alert" icon={<AlertCircle size={16} aria-hidden="true" />}>
              <Text size="xs" fw={600}>Failed to compile Splink JSON: {jsonError}</Text>
            </Alert>
          ) : splinkJson ? (
            <>
              <Group justify="space-between">
                <Text size="xs" c="dimmed">Read-only Splink 5 DuckDB settings dictionary</Text>
                <Button
                  size="compact-xs"
                  variant="default"
                  data-testid="copy-splink-json-btn"
                  leftSection={<Copy size={12} />}
                  onClick={() => {
                    void handleCopySplinkJson();
                  }}
                >Copy JSON</Button>
              </Group>
              <Code
                block
                tabIndex={0}
                role="region"
                aria-label="Compiled Splink 5 settings JSON"
                data-testid="splink-settings-json-code"
                style={{
                  maxHeight: 380,
                  overflowY: 'auto'
                }}
              >
                {JSON.stringify(splinkJson, null, 2)}
              </Code>
            </>
          ) : null}
        </Stack>
      </Modal>
    </div>
  );
}
