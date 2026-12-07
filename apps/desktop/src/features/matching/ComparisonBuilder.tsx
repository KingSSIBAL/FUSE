import React, { useState, useEffect, useCallback, useRef, useMemo, useContext } from 'react';
import { Card, Stack, Text } from '@mantine/core';
import { QueryClientContext } from '@tanstack/react-query';
import { unwrap } from '@/api/client';
import {
  compileComparisonApiV1ComparisonsCompilePost,
  getComparisonsSettingsJsonApiV1ComparisonsSettingsJsonGet,
  getProfileApiV1ProfileGet,
  listComparisonsApiV1ComparisonsGet,
  updateComparisonsApiV1ComparisonsPut,
} from '@/api/generated/endpoints';
import type {
  ComparisonCompileRequest,
  ComparisonCompileRequestParams,
  ComparisonConfig,
  SplinkSettingsJsonResponse,
} from '@/api/generated/model';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useUIStore } from '@/state/useUIStore';
import { copyToClipboard } from '@/lib/clipboard';
import { isGroundTruthOrInternalColumn, markDownstreamStale, useProjectColumns } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';
import {
  ComparisonLevelEditor,
  computeUpdatedComparisons,
  inferPresetForColumn,
  mapRawLevel,
  type ComparisonLevelItem,
  type ComparisonPresetType,
} from './ComparisonLevelEditor';
import { ComparisonBuilderSidebar } from './ComparisonBuilderSidebar';
import {
  colKey,
  extractProfileColTypes,
  getComparisonTemplateScopeNote,
  levelsForCol,
  mergeComparisonTemplate,
  parseComparatorParamsJson,
  useComparisonPaletteAndTemplates,
} from './comparisonConstants';
import { ComparisonSplinkJsonModal } from './ComparisonSplinkJsonModal';
import { ComparisonToolbar } from './ComparisonToolbar';

export function ComparisonBuilder({ disabled = false }: { disabled?: boolean | undefined } = {}): React.JSX.Element {
  const { client } = useEngine();
  const qc = useContext(QueryClientContext);
  const projectCols = useProjectColumns(client);
  const [compList, setCompList] = useState<ComparisonConfig[]>([]);
  const compListRef = useRef<ComparisonConfig[]>(compList);
  compListRef.current = compList;
  const committedCompListRef = useRef<ComparisonConfig[]>([]);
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
  const {
    paletteOptions,
    paletteLevels,
    selectedComparator,
    setSelectedComparator,
    templates,
    selectedTemplateId,
    setSelectedTemplateId,
  } = useComparisonPaletteAndTemplates(client);
  const [paramsJson, setParamsJson] = useState('');
  const [compiling, setCompiling] = useState(false);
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
    const isStale = captureGuard();
    if (!client) return;
    let cancelled = false;
    void listComparisonsApiV1ComparisonsGet({ client }).then((resp) => {
      const res = unwrap(resp);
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
      setLevels(mapped);
      levelsRef.current = mapped;
      setCompCols(cols);
    }).catch((err: unknown) => {
      if (!cancelled && !isStale()) showToast.problem('Failed to load comparisons', err);
    });
    void getProfileApiV1ProfileGet(undefined, { client }).then(unwrap).catch(() => null).then((res) => {
      if (cancelled || isStale()) return;
      const nextTypes = extractProfileColTypes(res);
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
    updatedComps: ComparisonConfig[],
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
    updateComparisonsApiV1ComparisonsPut(updatedComps, { client })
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
    (nextLevels: ComparisonLevelItem[], preserveCompiled = false, comparisonDescription?: string) => {
      const col = selectedColRef.current;
      const updatedComps = computeUpdatedComparisons(
        compListRef.current,
        col,
        nextLevels,
        preserveCompiled,
        comparisonDescription,
        colTypesRef.current[col],
      );
      persistComparisons(
        updatedComps,
        col,
        nextLevels,
        'Comparison levels modified',
        'Saved comparison levels.',
        'Failed to save comparison levels',
        preserveCompiled,
      );
    },
    [persistComparisons],
  );

  const activeHasSavedLevels = useMemo(
    () =>
      Boolean(selectedCol) &&
      compList.some(
        (c) => colKey(c) === selectedCol && Array.isArray(c.comparison_levels) && c.comparison_levels.length > 0,
      ),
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
      true,
    );
  };

  const handleCompileComparator = async () => {
    if (!client || !selectedCol || !selectedComparator || compilingRef.current) return;
    const parsed = parseComparatorParamsJson(paramsJson);
    if (!parsed.ok) {
      showToast.error(parsed.error);
      return;
    }
    const parsedParams = parsed.params as ComparisonCompileRequestParams | undefined;
    const isProjectStale = captureGuard();
    const reqCol = selectedCol;
    const seq = ++compileSeqRef.current;
    const isStale = () => isProjectStale() || compileSeqRef.current !== seq || selectedColRef.current !== reqCol;
    compilingRef.current = true;
    setCompiling(true);
    try {
      const body: ComparisonCompileRequest = {
        comparison_type: selectedComparator,
        column: reqCol,
        ...(effectivePartnerCol && effectivePartnerCol !== reqCol ? { partner_column: effectivePartnerCol } : {}),
        ...(parsedParams ? { params: parsedParams } : {}),
      };
      const res = unwrap(await compileComparisonApiV1ComparisonsCompilePost(body, { client }));
      if (isStale()) return;
      const rawLevels = Array.isArray(res?.comparison_levels) ? res.comparison_levels : [];
      const mapped = rawLevels.map((lv, idx) => mapRawLevel(lv, idx));
      if (mapped.length === 0) {
        showToast.error('Compiled comparator returned no comparison levels.');
        return;
      }
      const targetCol =
        typeof res?.output_column_name === 'string' && res.output_column_name.trim()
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
        colTypesRef.current[targetCol],
      );
      persistComparisons(
        updatedComps,
        targetCol,
        mapped,
        'Comparison levels modified',
        'Saved comparison levels.',
        'Failed to save comparison levels',
        true,
      );
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to compile comparator', err);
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
      const { merged, nextCol, nextLevels } = mergeComparisonTemplate(
        compListRef.current,
        tmpl,
        selectedColRef.current,
      );
      persistComparisons(
        merged,
        nextCol,
        nextLevels,
        `Applied comparison template ${tmpl.name}`,
        `Applied template "${tmpl.name}".`,
        'Failed to apply comparison template',
        true,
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
      const data = unwrap(await getComparisonsSettingsJsonApiV1ComparisonsSettingsJsonGet({ client }));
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
    const ok = await copyToClipboard(JSON.stringify(splinkJson, null, 2));
    if (ok) showToast.success('Copied Splink settings JSON to clipboard.');
    else showToast.error('Clipboard is unavailable in this environment.');
  };

  const templateScopeNote = useMemo(
    () => getComparisonTemplateScopeNote(selectedTemplateId, templates),
    [selectedTemplateId, templates],
  );

  return (
    <div className="grid grid-cols-1 md:grid-cols-[200px_1fr] gap-4 items-start">
      <ComparisonBuilderSidebar
        allCols={allCols}
        compList={compList}
        selectedCol={selectedCol}
        levelsCount={levels.length}
        activeOptionCol={activeOptionCol}
        optionRefs={optionRefs}
        partnerOptions={partnerOptions}
        effectivePartnerCol={effectivePartnerCol}
        activeHasSavedLevels={activeHasSavedLevels}
        onSelectColumn={selectColumn}
        onOptionKeyDown={handleOptionKeyDown}
        onPartnerChange={setPartnerCol}
        onRemoveComparison={handleRemoveComparison}
      />
      <Stack gap="sm">
        <ComparisonToolbar
          hasClient={Boolean(client)}
          selectedCol={selectedCol}
          paletteOptions={paletteOptions}
          selectedComparator={selectedComparator}
          onComparatorChange={setSelectedComparator}
          paramsJson={paramsJson}
          onParamsJsonChange={setParamsJson}
          compiling={compiling}
          onCompileComparator={() => { void handleCompileComparator(); }}
          templates={templates}
          selectedTemplateId={selectedTemplateId}
          onTemplateChange={setSelectedTemplateId}
          applyingTemplate={applyingTemplate}
          onApplyTemplate={handleApplyTemplate}
          onViewSplinkJson={() => { void handleViewSplinkJson(); }}
        />
        {templateScopeNote ? (
          <Text size="xs" c="dimmed" px="xs" data-testid="org-simhash-template-note">
            {templateScopeNote}
          </Text>
        ) : null}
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
              syncLevels(next, false);
            }}
            paletteLevels={paletteLevels}
          />
        ) : (
          <Card withBorder radius="md" padding="md">
            <Text size="xs" c="dimmed" ta="center">
              No comparison column selected.
            </Text>
          </Card>
        )}
      </Stack>
      <ComparisonSplinkJsonModal
        opened={jsonModalOpen}
        loading={jsonLoading}
        error={jsonError}
        splinkJson={splinkJson}
        onClose={() => {
          jsonSeqRef.current += 1;
          setJsonLoading(false);
          setJsonModalOpen(false);
        }}
        onCopy={() => { void handleCopySplinkJson(); }}
      />
    </div>
  );
}
