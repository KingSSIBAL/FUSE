/* eslint-disable react-refresh/only-export-components */
import React, { useEffect, useState } from 'react';
import { Button, Card, Group, Select, Stack, Text, TextInput, Title } from '@mantine/core';
import { Sliders, Sparkles } from 'lucide-react';
import type { ComparisonLevelMeta } from '@/api/generated/model';
import { GlossaryTerm } from '@/components/common/GlossaryTerm';
import { SortableList } from '@/components/common/SortableList';
import {
  buildLibraryComparisonLevel,
  buildPresetComparisonLevels,
  buildQuickComparisonLevel,
  calcBayesWeight,
  clampProb,
  COMPARISON_PRESET_OPTIONS,
  type ComparisonLevelItem,
  type ComparisonPresetType,
  inferPresetForColumn,
  mkLevel,
  ORG_SIMHASH_BRANCH_SCOPE_NOTE,
  QUICK_LEVEL_OPTIONS,
} from './comparisonLevelBuilders';
import {
  computeUpdatedComparisons,
  ensureValidLevelEnvelope,
  isExactComparisonLevel,
  mapRawLevel,
} from './comparisonLevelEnvelope';
import { ComparisonLevelRow } from './ComparisonLevelRow';

export type { ComparisonLevelItem, ComparisonPresetType };
export {
  buildLibraryComparisonLevel,
  buildPresetComparisonLevels,
  buildQuickComparisonLevel,
  computeUpdatedComparisons,
  ensureValidLevelEnvelope,
  inferPresetForColumn,
  isExactComparisonLevel,
  mapRawLevel,
};

export interface ComparisonLevelEditorProps {
  selectedCol: string;
  partnerCol: string;
  columnType?: string | undefined;
  preset: ComparisonPresetType;
  onPresetChange: (preset: ComparisonPresetType) => void;
  levels: ComparisonLevelItem[];
  onLevelsChange: (next: ComparisonLevelItem[]) => void;
  paletteLevels?: readonly ComparisonLevelMeta[] | undefined;
}

const EXCLUDED_LIBRARY_LEVELS = new Set(['NullLevel', 'ElseLevel', 'CustomLevel', 'And', 'Or', 'Not']);

export function ComparisonLevelEditor({
  selectedCol,
  partnerCol,
  columnType,
  preset,
  onPresetChange,
  levels,
  onLevelsChange,
  paletteLevels,
}: ComparisonLevelEditorProps): React.JSX.Element {
  const [customSql, setCustomSql] = useState('');
  const [probDrafts, setProbDrafts] = useState<Record<string, string | number>>({});
  const libraryOptions = (paletteLevels ?? [])
    .filter((lv) => Boolean(lv.name) && !EXCLUDED_LIBRARY_LEVELS.has(lv.name))
    .map((lv) => ({ value: lv.name, label: `${lv.name} (${lv.category})` }));
  const [selectedLibLevel, setSelectedLibLevel] = useState<string | null>(libraryOptions[0]?.value ?? null);
  const effectiveLibLevel =
    selectedLibLevel && libraryOptions.some((o) => o.value === selectedLibLevel)
      ? selectedLibLevel
      : (libraryOptions[0]?.value ?? null);

  useEffect(() => {
    setProbDrafts({});
  }, [selectedCol]);

  const insertBeforeElse = (newLvl: ComparisonLevelItem) => {
    const cur =
      levels.length > 0 ? [...levels] : buildPresetComparisonLevels('exact', selectedCol, partnerCol, columnType);
    const elseIdx = cur.findIndex((l) => l.isTerminalElse);
    if (elseIdx !== -1) cur.splice(elseIdx, 0, newLvl);
    else cur.push(newLvl);
    onLevelsChange(ensureValidLevelEnvelope(selectedCol, cur, columnType));
  };

  const updateLevel = (id: string, patch: Partial<ComparisonLevelItem>) => {
    onLevelsChange(
      ensureValidLevelEnvelope(
        selectedCol,
        levels.map((l) => (l.id === id ? { ...l, ...patch } : l)),
        columnType,
      ),
    );
  };

  const handleProbChange = (level: ComparisonLevelItem, kind: 'm' | 'u', val: string | number) => {
    const key = `${level.id}:${kind}`;
    setProbDrafts((prev) => ({ ...prev, [key]: val }));
    if (val === '') {
      updateLevel(
        level.id,
        kind === 'm'
          ? { mProbability: 0, matchWeight: 0, fixMProbability: false }
          : { uProbability: 0, matchWeight: 0, fixUProbability: false },
      );
    } else if (typeof val === 'number' && Number.isFinite(val) && val > 0 && val < 1) {
      const clamped = clampProb(val);
      const other = kind === 'm' ? level.uProbability : level.mProbability;
      const mw = calcBayesWeight(kind === 'm' ? clamped : other, kind === 'u' ? clamped : other);
      updateLevel(
        level.id,
        kind === 'm' ? { mProbability: clamped, matchWeight: mw } : { uProbability: clamped, matchWeight: mw },
      );
    }
  };

  const clearProbDraft = (key: string) => {
    setProbDrafts((prev) => (key in prev ? Object.fromEntries(Object.entries(prev).filter(([k]) => k !== key)) : prev));
  };

  const hasDistinctPartner = Boolean(partnerCol && partnerCol.trim() && partnerCol !== selectedCol);
  const libNeedsPartner = effectiveLibLevel
    ? effectiveLibLevel.trim().toLowerCase().replace(/[_\s-]+/g, '') === 'distanceinkmlevel'
    : false;

  return (
    <Card withBorder radius="md" padding="md">
      <Stack gap="sm">
        <Group justify="space-between" align="flex-start" wrap="wrap" gap="xs">
          <div>
            <Group gap="xs">
              <Sliders size={16} className="text-primary" aria-hidden="true" />
              <Title order={2} fz={18} lh="28px" fw={600}>
                Levels for <code className="font-mono">{selectedCol}</code>
              </Title>
            </Group>
            <Text size="xs" c="dimmed">
              Ordered similarity cascade (<GlossaryTerm term="bayes_factor">Bayes factor</GlossaryTerm> weights); Null
              pinned top, ELSE pinned bottom.
            </Text>
          </div>
          <Group gap="xs">
            <Select
              size="xs"
              aria-label="Select comparison preset"
              data={COMPARISON_PRESET_OPTIONS}
              value={preset}
              onChange={(v) => {
                if (v) onPresetChange(v as ComparisonPresetType);
              }}
            />
            <Button
              size="xs"
              variant="light"
              leftSection={<Sparkles size={14} />}
              onClick={() => {
                onLevelsChange(
                  buildPresetComparisonLevels(
                    preset,
                    selectedCol,
                    preset === 'org_simhash_branch' ? undefined : partnerCol,
                    columnType,
                  ),
                );
              }}
            >
              Apply Preset
            </Button>
          </Group>
        </Group>
        {preset === 'org_simhash_branch' ? (
          <Text size="xs" c="dimmed" data-testid="org-simhash-preset-note">
            {ORG_SIMHASH_BRANCH_SCOPE_NOTE} Requires derived{' '}
            <code className="font-mono">
              {selectedCol.toLowerCase().endsWith('_s2br') ? selectedCol : `${selectedCol}_s2br`}
            </code>{' '}
            column.
          </Text>
        ) : null}
        <Group gap="xs" wrap="wrap">
          {QUICK_LEVEL_OPTIONS.map((opt) => (
            <Button
              key={opt.kind}
              size="compact-xs"
              variant="default"
              onClick={() => {
                insertBeforeElse(buildQuickComparisonLevel(opt.kind, selectedCol, partnerCol, columnType));
              }}
            >
              + {opt.label}
            </Button>
          ))}
          {libraryOptions.length > 0 ? (
            <>
              <Select
                size="xs"
                w={220}
                searchable
                aria-label="Splink level library"
                data-testid="level-library-select"
                data={libraryOptions}
                value={effectiveLibLevel}
                onChange={setSelectedLibLevel}
              />
              <Button
                size="xs"
                variant="default"
                data-testid="add-library-level-btn"
                disabled={!effectiveLibLevel || (libNeedsPartner && !hasDistinctPartner)}
                onClick={() => {
                  if (effectiveLibLevel && (!libNeedsPartner || hasDistinctPartner)) {
                    insertBeforeElse(
                      buildLibraryComparisonLevel(effectiveLibLevel, selectedCol, partnerCol, columnType),
                    );
                  }
                }}
              >
                + Library Level
              </Button>
            </>
          ) : null}
          <TextInput
            size="xs"
            placeholder='Custom SQL, e.g. "first_name_l" = "first_name_r"'
            aria-label="Custom comparison SQL input"
            value={customSql}
            onChange={(e) => setCustomSql(e.currentTarget.value)}
            style={{ flex: 1, minWidth: 200 }}
          />
          <Button
            size="xs"
            variant="light"
            disabled={!customSql.trim()}
            onClick={() => {
              insertBeforeElse(mkLevel('Custom SQL level', customSql.trim()));
              setCustomSql('');
            }}
          >
            Add SQL
          </Button>
        </Group>
        {levels.length > 0 ? (
          <div role="group" aria-label={`Comparison levels for ${selectedCol}`}>
            <SortableList
              items={levels}
              getId={(l) => l.id}
              getLabel={(l) => l.label}
              isPinned={(l) => Boolean(l.isTerminalElse || l.isSentinelHoisted)}
              onReorder={(next) => {
                onLevelsChange(ensureValidLevelEnvelope(selectedCol, next, columnType));
              }}
              renderItem={(level, controls) => (
                <ComparisonLevelRow
                  level={level}
                  controls={controls}
                  selectedCol={selectedCol}
                  probDrafts={probDrafts}
                  onUpdateLevel={updateLevel}
                  onProbChange={handleProbChange}
                  onClearProbDraft={clearProbDraft}
                  onDeleteLevel={(id) => {
                    onLevelsChange(
                      ensureValidLevelEnvelope(
                        selectedCol,
                        levels.filter((l) => l.id !== id),
                        columnType,
                      ),
                    );
                  }}
                />
              )}
            />
          </div>
        ) : (
          <Text size="xs" c="dimmed" ta="center" py="md">
            No levels configured for this column.
          </Text>
        )}
      </Stack>
    </Card>
  );
}
