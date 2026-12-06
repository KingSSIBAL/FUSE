/* eslint-disable react-refresh/only-export-components */
import React, { useState, useEffect, useRef, useMemo } from 'react';
import {
  ActionIcon,
  Badge,
  Button,
  Card,
  Group,
  NativeSelect,
  Stack,
  Switch,
  Text,
  TextInput,
  Title
} from '@mantine/core';
import { Play, PlusCircle, Wand2, GripVertical, Trash2, Search, GitBranch } from 'lucide-react';
import { SortableList } from '@/components/common/SortableList';
import { unwrap } from '@/api/client';
import { triggerNormalizeApiV1NormalizePost } from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useUIStore } from '@/state/useUIStore';
import { showToast } from '@/lib/toast';
import { BeforeAfterDiffPreview } from './BeforeAfterDiffPreview';
import {
  cloneParams,
  DERIVED_STEP_SUFFIX,
  hasInvalidPostDmeta,
  MACRO_STEP_CATALOG,
  paramStr,
  parseRawMacroStep,
  SELECT_PARAMS,
  serializeStepForBackend,
  STEP_DEFAULT_LABELS,
  STEP_DESCRIPTIONS,
  useMacroPipeline,
  type MacroStepConfig,
  type MacroStepType,
} from './useMacroPipeline';

export { BeforeAfterDiffPreview, parseRawMacroStep, serializeStepForBackend };

export function MacroStepChain(): React.JSX.Element {
  const { client } = useEngine();
  const [previewSource, setPreviewSource] = useState(''), [sourceFilter, setSourceFilter] = useState('all');
  const [searchQuery, setSearchQuery] = useState(''), [isRunning, setIsRunning] = useState(false);
  const runningRef = useRef(false);
  const {
    steps,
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
    getMacrosPayload
  } = useMacroPipeline();
  const stepsRef = useRef(steps);
  stepsRef.current = steps;

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    runningRef.current = false;
    setIsRunning(false);
    setPreviewSource('');
    setSourceFilter('all');
  });

  useEffect(
    () => {
      const fn = (e: Event) => {
        if (useUIStore.getState().activeModal !== null)
          return;
        e.preventDefault();
        if (targetColumn)
          syncMacros(
            targetColumn,
            stepsRef.current
          );
      };
      window.addEventListener(
        'fuse:save-active',
        fn
      );
      return () => window.removeEventListener(
        'fuse:save-active',
        fn
      );
    },
    [
      targetColumn,
      syncMacros
    ]
  );

  const activeInputCol = (targetColumn ? inputColByOutCol[targetColumn] : undefined) || targetColumn;
  const isDerivedTarget = Boolean(targetColumn && activeInputCol && activeInputCol !== targetColumn);
  const derivedChildren = useMemo(
    () => (targetColumn
      ? Object.entries(inputColByOutCol).filter(([outCol, inCol]) => inCol === targetColumn &&
        outCol !== targetColumn &&
        (macrosByColumn[outCol]?.length ??
          0) > 0).map(([outCol]) => outCol)
      : []),
    [targetColumn, inputColByOutCol, macrosByColumn],
  );

  const updateParams = (
    id: string,
    p: Record<string, unknown>
  ) => {
    if (!targetColumn)
      return;
    const next = stepsRef.current.map((x) => (x.id === id
      ? {
        ...x,
        params: p
      }
      : x));
    stepsRef.current = next;
    setSteps(next);
  };
  const commitParams = () => { if (targetColumn) syncMacros(targetColumn, stepsRef.current); };
  const commitOnEnter = (e: React.KeyboardEvent) => { if (e.key === 'Enter') { e.preventDefault(); commitParams(); } };
  const handleRunNormalization = () => {
    if (!client || runningRef.current) return;
    const isStale = captureGuard();
    runningRef.current = true;
    setIsRunning(true);
    void (async () => {
      try {
        if (!(await flushSave()) || isStale()) return;
        const r = unwrap(await triggerNormalizeApiV1NormalizePost({ macros: getMacrosPayload() }, { client }));
        if (isStale()) return;
        if (r?.job_id &&
          !useJobStore.getState().jobs[r.job_id])
          useJobProgressStore.getState().updateProgress({
            jobId: r.job_id,
            progress: 0,
            status: 'queued'
          });
        showToast.success('Normalization run started.');
      } catch (err: unknown) { if (!isStale()) showToast.problem('', err); }
      finally { if (!isStale()) { runningRef.current = false; setIsRunning(false); } }
    })();
  };

  const addPreset = (stepType: MacroStepType, label: string, defaultParams?: Record<string, unknown>) => {
    if (!targetColumn) return;
    const derivedSuffix = DERIVED_STEP_SUFFIX[stepType];
    const item: MacroStepConfig = {
      id: `step_${String(Date.now())}_${Math.random().toString(36).slice(
        2,
        6
      )}`,
      stepType,
      label,
      enabled: true,
      params: cloneParams(defaultParams)
    };
    if (derivedSuffix) {
      const baseCol = activeInputCol || targetColumn;
      const derivedCol = targetColumn === `${baseCol}${derivedSuffix}` ? targetColumn : `${baseCol}${derivedSuffix}`;
      const curDerivedSteps = macrosByColumn[derivedCol] ?? [];
      if (stepType === 'double_metaphone' &&
        curDerivedSteps.some((s) => s.enabled &&
          s.stepType === 'double_metaphone')) {
        showToast.warning('Double Metaphone is already the terminal enabled step.');
        return;
      }
      if (curDerivedSteps.some((s) => s.enabled && s.stepType === stepType)) {
        showToast.warning(`${label} is already configured on derived column "${derivedCol}".`);
        return;
      }
      const dmIdx = curDerivedSteps.findIndex((s) => s.enabled && s.stepType === 'double_metaphone');
      const nextDerived = dmIdx >= 0
        ? [
          ...curDerivedSteps.slice(
            0,
            dmIdx
          ),
          item,
          ...curDerivedSteps.slice(dmIdx)
        ]
        : [
          ...curDerivedSteps,
          item
        ];
      syncMacros(derivedCol, nextDerived, baseCol);
      showToast.success(`Added "${label}" → derived column "${derivedCol}".`);
      return;
    }
    const dmIdx = steps.findIndex((s) => s.enabled && s.stepType === 'double_metaphone');
    const next = dmIdx >= 0 ? [...steps.slice(0, dmIdx), item, ...steps.slice(dmIdx)] : [...steps, item];
    setSteps(next);
    syncMacros(targetColumn, next);
    showToast.success(`Added "${label}" to normalization pipeline.`);
  };

  const filteredCols = useMemo(
    () => {
      const q = searchQuery.trim().toLowerCase();
      return columns.filter((c) => (!q ||
        c.toLowerCase().includes(q)) &&
        !(sourceFilter !== 'all' &&
          columnMeta[c]?.sources.length &&
          !columnMeta[c].sources.includes(sourceFilter)));
    },
    [
      columns,
      searchQuery,
      sourceFilter,
      columnMeta
    ]
  );
  const otherCols = useMemo(
    () => columns.filter((c) => c !== targetColumn &&
      (!inputColByOutCol[c] ||
        inputColByOutCol[c] === c)),
    [
      columns,
      targetColumn,
      inputColByOutCol
    ]
  );
  const activeColSources = activeInputCol &&
    columnMeta[activeInputCol]?.sources.length
    ? columnMeta[activeInputCol].sources
    : sources.filter((s) => s !== 'default');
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
            {activeInputCol &&
              columnMeta[activeInputCol]?.semanticType &&
              <Badge
                size="xs"
                variant="outline"
              >
                {columnMeta[activeInputCol].semanticType}
              </Badge>}
          </Group>
          <Text size="xs" c="dimmed">Build a step-by-step cleaning and standardization pipeline for each column.</Text>
        </div>
        <Group gap="xs" wrap="wrap">
          {otherCols.length > 0 &&
            <NativeSelect
              size="xs"
              aria-label="Copy chain to column"
              disabled={!targetColumn ||
                steps.length === 0}
              value=""
              data={[
                {
                  value: '',
                  label: 'Copy Chain To...'
                },
                {
                  value: '__all__',
                  label: `All Other (${String(otherCols.length)})`
                },
                ...otherCols.map((c) => ({
                  value: c,
                  label: c
                }))
              ]}
              onChange={(e) => {
                const v = e.currentTarget.value;
                if (v)
                  copyStepsToColumns(v === '__all__'
                    ? otherCols
                    : [v]);
              }}
            />}
          <Button
            size="xs"
            variant="default"
            disabled={!targetColumn}
            leftSection={<PlusCircle className="w-3.5 h-3.5" />}
            onClick={() => addPreset(
              'custom_sql',
              'Custom SQL Expression',
              { sql_expression: '{col}' }
            )}
          >Add Custom Step</Button>
          <Button
            size="xs"
            color="red"
            variant="light"
            disabled={!targetColumn ||
              steps.length === 0}
            onClick={() => {
              if (targetColumn) {
                setSteps([]);
                syncMacros(
                  targetColumn,
                  []
                );
              }
            }}
          >Clear Steps</Button>
          <Button
            size="xs"
            leftSection={<Play className="w-3.5 h-3.5" />}
            loading={isRunning}
            disabled={sources.length === 0 ||
              columns.length === 0}
            onClick={handleRunNormalization}
          >Run Normalization</Button>
        </Group>
      </Group>
      <div className="flex flex-col lg:flex-row gap-4">
        <div className="w-full lg:w-60 shrink-0 flex flex-col gap-2 p-2.5 rounded-lg bg-muted/40 border border-border">
          <Group justify="space-between">
            <Text
              size="xs"
              fw={600}
              c="dimmed"
              className="tabular-nums"
            >Columns ({filteredCols.length})</Text>
            <Text
              size="xs"
              c="teal"
              className="font-mono tabular-nums"
            >{filteredCols.filter((c) => (macrosByColumn[c]?.length ??
              0) > 0).length} active</Text>
          </Group>
          <TextInput
            size="xs"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.currentTarget.value)}
            placeholder="Filter columns..."
            aria-label="Filter normalization columns"
            leftSection={<Search className="w-3.5 h-3.5" />}
          />
          {sources.length > 1 &&
            <NativeSelect
              size="xs"
              aria-label="Filter columns by source"
              value={sourceFilter}
              data={[
                {
                  value: 'all',
                  label: `All Sources (${String(sources.length)})`
                },
                ...sources.map((s) => ({
                  value: s,
                  label: s
                }))
              ]}
              onChange={(e) => setSourceFilter(e.currentTarget.value)}
            />}
          <div className="flex lg:flex-col gap-1 overflow-x-auto lg:overflow-y-auto lg:max-h-[400px]">{filteredCols.map((col) => {
            const parent = inputColByOutCol[col];
            const isDerived = Boolean(parent && parent !== col);
            return (
              <button
                key={col}
                type="button"
                aria-pressed={targetColumn === col}
                onClick={() => setTargetColumn(col)}
                className={`px-2.5 py-1.5 min-h-[28px] min-w-[28px] rounded text-xs font-mono flex items-center justify-between gap-2 shrink-0 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${targetColumn === col
                  ? 'bg-primary-tint border border-primary text-primary font-semibold'
                  : 'bg-card border border-border text-muted-foreground'}`}
              >
                <span className="truncate flex items-center gap-1">
                  {isDerived &&
                    <GitBranch className="w-3 h-3 shrink-0 text-primary" />}
                  <span className="truncate">
                    {col}
                  </span>
                </span>
                <Badge size="xs" variant="outline" className="tabular-nums">{macrosByColumn[col]?.length ?? 0}</Badge>
              </button>
            );
          })}</div>
        </div>
        <Stack gap="sm" className="flex-1 min-w-0">
          <Group gap={6} wrap="wrap" p="xs" className="rounded-lg bg-muted/40 border border-border">
            <Text size="xs" fw={500} c="dimmed">Quick add:</Text>
            {MACRO_STEP_CATALOG.filter((p) => p.quickChip).map((p) => <Button
              key={p.stepType}
              size="compact-xs"
              variant="default"
              disabled={!targetColumn}
              onClick={() => addPreset(
                p.stepType,
                p.label,
                p.defaultParams
              )}
            >+ {p.label}</Button>)}
            <NativeSelect
              size="xs"
              aria-label="Add built-in macro preset"
              disabled={!targetColumn}
              value=""
              data={[
                {
                  value: '',
                  label: 'More Steps...'
                },
                ...MACRO_STEP_CATALOG.filter((p) => !p.quickChip).map((p) => ({
                  value: p.stepType,
                  label: p.label
                }))
              ]}
              onChange={(e) => {
                const p = MACRO_STEP_CATALOG.find((x) => x.stepType === e.currentTarget.value);
                if (p)
                  addPreset(
                    p.stepType,
                    p.label,
                    p.defaultParams
                  );
              }}
              className="ml-auto"
            />
          </Group>
          {derivedChildren.length > 0 && (
            <Group
              gap="xs"
              wrap="wrap"
              p="xs"
              data-testid="derived-columns-bar"
              className="rounded-lg bg-primary-tint/30 border border-primary/30"
            >
              <Group gap={4}>
                <GitBranch
                  className="w-3.5 h-3.5 text-primary"
                  aria-hidden="true"
                />
                <Text
                  size="xs"
                  fw={600}
                >Derived output columns:</Text>
              </Group>
              {derivedChildren.map((dCol) => {
                const dSteps = macrosByColumn[dCol] ?? [];
                return (
                  <Group key={dCol} gap="xs" className="px-2 py-1 rounded bg-card border border-border">
                    <button
                      type="button"
                      onClick={() => setTargetColumn(dCol)}
                      className="min-h-[28px] min-w-[28px] px-2 inline-flex items-center rounded text-xs font-mono font-semibold text-primary hover:underline focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
                    >
                      {dCol}
                    </button>
                    <Badge size="xs" variant="outline">{dSteps.map((s) => s.stepType).join(', ')}</Badge>
                    <ActionIcon
                      variant="subtle"
                      color="red"
                      size="sm"
                      aria-label={`Delete derived column ${dCol}`}
                      onClick={() => {
                        syncMacros(
                          dCol,
                          []
                        );
                        showToast.info(`Removed derived column "${dCol}".`);
                      }}
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </ActionIcon>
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
              onReorder={(next) => {
                if (!targetColumn)
                  return;
                if (hasInvalidPostDmeta(next)) {
                  showToast.warning('Double Metaphone produces an array and must remain the last enabled step.');
                  return;
                }
                setSteps(next);
                syncMacros(
                  targetColumn,
                  next
                );
              }}
              renderItem={(step, ctrl) => {
                const displayLabel = step.label || STEP_DEFAULT_LABELS[step.stepType] || step.stepType;
                const desc = (typeof step.params?.description === 'string'
                  ? step.params.description
                  : undefined) ??
                  STEP_DESCRIPTIONS[step.stepType];
                const params = step.params ?? {}, selDef = SELECT_PARAMS[step.stepType];
                const sqlVal = paramStr(params.sql_expression ?? params.expression ?? params.sql);
                return (
                  <div className={`p-2.5 rounded-lg border border-border flex items-center justify-between gap-2 ${step.enabled
                    ? 'bg-card'
                    : 'bg-muted/40 opacity-60'}`}>
                    <Group gap="xs" wrap="nowrap" className="min-w-0 flex-1">
                      <button
                        type="button"
                        {...ctrl.dragHandleProps}
                        className="cursor-grab text-muted-foreground hover:text-foreground p-1 min-w-[28px] min-h-[28px] inline-flex items-center justify-center rounded focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
                        aria-label={`Drag step ${displayLabel}`}
                      >
                        <GripVertical className="w-4 h-4" />
                      </button>
                      <span className="text-xs font-mono text-muted-foreground w-4">{ctrl.index + 1}.</span>
                      <div className="min-w-0 flex-1">
                        <Group gap="xs">
                          <Text
                            size="xs"
                            fw={600}
                          >
                            {displayLabel}
                          </Text>
                          <Badge
                            size="xs"
                            variant="outline"
                          >
                            {step.stepType}
                          </Badge>
                        </Group>
                        {desc && <Text size="xs" c="dimmed">{desc}</Text>}
                        {selDef &&
                          <Group
                            gap="xs"
                            mt={4}
                          >
                            <Text
                              size="xs"
                              c="dimmed"
                            >
                              {selDef.label}
                            </Text>
                            <NativeSelect
                              size="xs"
                              aria-label={selDef.aria}
                              value={paramStr(
                                params[selDef.key],
                                selDef.def
                              )}
                              data={selDef.data}
                              onChange={(e) => {
                                updateParams(
                                  step.id,
                                  {
                                    ...params,
                                    [selDef.key]: e.currentTarget.value
                                  }
                                );
                                commitParams();
                              }}
                            />
                          </Group>}
                        {step.stepType === 'null_if' &&
                          <TextInput
                            size="xs"
                            mt={4}
                            aria-label="Values to nullify"
                            value={paramStr(
                              params.values,
                              '""'
                            )}
                            onChange={(e) => updateParams(
                              step.id,
                              {
                                ...params,
                                values: e.currentTarget.value
                              }
                            )}
                            onBlur={commitParams}
                            onKeyDown={commitOnEnter}
                            className="max-w-xs font-mono"
                          />}
                        {step.stepType === 'regex_replace' &&
                          <Group
                            gap="xs"
                            mt={4}
                          >
                            <TextInput
                              size="xs"
                              aria-label="Regex pattern"
                              placeholder="Pattern"
                              value={paramStr(params.pattern)}
                              onChange={(e) => updateParams(
                                step.id,
                                {
                                  ...params,
                                  pattern: e.currentTarget.value
                                }
                              )}
                              onBlur={commitParams}
                              onKeyDown={commitOnEnter}
                              className="w-36 font-mono"
                            />
                            <TextInput
                              size="xs"
                              aria-label="Regex replacement"
                              placeholder="Replacement"
                              value={paramStr(params.replacement)}
                              onChange={(e) => updateParams(
                                step.id,
                                {
                                  ...params,
                                  replacement: e.currentTarget.value
                                }
                              )}
                              onBlur={commitParams}
                              onKeyDown={commitOnEnter}
                              className="w-28 font-mono"
                            />
                          </Group>}
                        {step.stepType === 'custom_sql' &&
                          <TextInput
                            size="xs"
                            mt={4}
                            aria-label="Custom SQL expression"
                            placeholder="e.g. lower({col})"
                            value={sqlVal}
                            onChange={(e) => {
                              const v = e.currentTarget.value;
                              updateParams(
                                step.id,
                                {
                                  ...params,
                                  sql_expression: v,
                                  expression: v,
                                  sql: v
                                }
                              );
                            }}
                            onBlur={commitParams}
                            onKeyDown={commitOnEnter}
                            className="max-w-sm font-mono"
                          />}
                      </div>
                    </Group>
                    <Group gap={4} wrap="nowrap">
                      {ctrl.moveButtons}
                      <Switch
                        size="xs"
                        checked={step.enabled}
                        onChange={() => {
                          if (!targetColumn)
                            return;
                          const next = steps.map((x) => (x.id === step.id
                            ? {
                              ...x,
                              enabled: !x.enabled
                            }
                            : x));
                          if (hasInvalidPostDmeta(next)) {
                            showToast.warning('Double Metaphone produces an array and must remain the last enabled step.');
                            return;
                          }
                          setSteps(next);
                          syncMacros(
                            targetColumn,
                            next
                          );
                        }}
                        aria-label={`Toggle ${displayLabel}`}
                      />
                      <ActionIcon
                        variant="subtle"
                        color="red"
                        size="sm"
                        onClick={() => {
                          if (!targetColumn)
                            return;
                          const next = steps.filter((x) => x.id !== step.id);
                          setSteps(next);
                          syncMacros(
                            targetColumn,
                            next
                          );
                          showToast.info('Removed macro step.');
                        }}
                        aria-label={`Delete ${displayLabel}`}
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </ActionIcon>
                    </Group>
                  </div>
                );
              }}
            />
          ) : <div className="p-8 text-center rounded-lg bg-muted/40 border border-border text-xs text-muted-foreground">
            {targetColumn
              ? 'No macro steps configured for this column. Click a Quick Add button to build a normalization chain.'
              : 'Select a column above to configure its normalization pipeline.'}
          </div>}
          <BeforeAfterDiffPreview
            key={selectedProject ??
              'none'}
            column={activeInputCol}
            outputColumn={isDerivedTarget
              ? targetColumn
              : `${activeInputCol ||
              'name'}_norm`}
            steps={steps.filter((s) => s.enabled).map((s) => ({
              type: s.stepType,
              params: s.params
            }))}
            {...(activeColSources.length > 0
              ? { availableSources: activeColSources }
              : {})}
            {...(effectivePreviewSource
              ? { selectedSource: effectivePreviewSource }
              : {})}
            onSelectSource={setPreviewSource}
          />
        </Stack>
      </div>
    </Card>
  );
}
