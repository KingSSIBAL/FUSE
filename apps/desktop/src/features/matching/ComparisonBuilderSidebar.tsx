import React from 'react';
import { Badge, Button, Card, Select, Stack, Text } from '@mantine/core';
import type { ComparisonConfig } from '@/api/generated/model';
import { colKey } from './comparisonConstants';

interface ComparisonBuilderSidebarProps {
  allCols: string[];
  compList: ComparisonConfig[];
  selectedCol: string;
  levelsCount: number;
  activeOptionCol: string;
  optionRefs: React.MutableRefObject<Array<HTMLButtonElement | null>>;
  partnerOptions: string[];
  effectivePartnerCol: string;
  activeHasSavedLevels: boolean;
  onSelectColumn: (col: string) => void;
  onOptionKeyDown: (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => void;
  onPartnerChange: (col: string) => void;
  onRemoveComparison: () => void;
}

export function ComparisonBuilderSidebar({
  allCols,
  compList,
  selectedCol,
  levelsCount,
  activeOptionCol,
  optionRefs,
  partnerOptions,
  effectivePartnerCol,
  activeHasSavedLevels,
  onSelectColumn,
  onOptionKeyDown,
  onPartnerChange,
  onRemoveComparison,
}: ComparisonBuilderSidebarProps): React.JSX.Element {
  return (
    <Card withBorder radius="md" padding="sm">
      <Stack gap="xs">
        <Text size="xs" fw={600} c="dimmed">
          Comparison columns
        </Text>
        {allCols.length > 0 ? (
          <Stack role="listbox" aria-label="Select comparison column" gap={4}>
            {allCols.map((col, idx) => {
              const comp = compList.find((c) => colKey(c) === col);
              const cnt = Array.isArray(comp?.comparison_levels)
                ? comp.comparison_levels.length
                : col === selectedCol
                  ? levelsCount
                  : 0;
              return (
                <Button
                  key={col}
                  ref={(el) => {
                    optionRefs.current[idx] = el;
                  }}
                  size="xs"
                  fullWidth
                  justify="space-between"
                  variant={col === selectedCol ? 'light' : 'default'}
                  role="option"
                  aria-selected={col === selectedCol}
                  tabIndex={col === activeOptionCol ? 0 : -1}
                  onClick={() => onSelectColumn(col)}
                  onKeyDown={(e) => onOptionKeyDown(e, idx)}
                >
                  <span className="font-mono truncate">{col}</span>
                  <Badge size="xs" variant="transparent" className="tabular-nums">
                    {cnt}
                  </Badge>
                </Button>
              );
            })}
          </Stack>
        ) : (
          <Text size="xs" c="dimmed">
            Ingest a source table to configure column comparisons.
          </Text>
        )}
        <Select
          size="xs"
          label="Partner Column"
          aria-label="Partner column"
          placeholder="No other column"
          data={partnerOptions}
          value={partnerOptions.includes(effectivePartnerCol) ? effectivePartnerCol : null}
          disabled={partnerOptions.length === 0}
          onChange={(v) => {
            if (v) onPartnerChange(v);
          }}
        />
        {activeHasSavedLevels ? (
          <Button
            size="xs"
            variant="subtle"
            color="red"
            aria-label="Remove column comparison"
            onClick={onRemoveComparison}
          >
            Remove
          </Button>
        ) : null}
      </Stack>
    </Card>
  );
}
