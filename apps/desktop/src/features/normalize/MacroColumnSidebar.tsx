import React from 'react';
import { Badge, Group, NativeSelect, Text, TextInput } from '@mantine/core';
import { GitBranch, Search } from 'lucide-react';
import type { MacroStepConfig } from './useMacroPipeline';

interface MacroColumnSidebarProps {
  filteredCols: string[];
  macrosByColumn: Record<string, MacroStepConfig[]>;
  searchQuery: string;
  onSearchChange: (val: string) => void;
  sources: string[];
  sourceFilter: string;
  onSourceFilterChange: (val: string) => void;
  targetColumn: string;
  onSelectColumn: (col: string) => void;
  inputColByOutCol: Record<string, string>;
}

export function MacroColumnSidebar({
  filteredCols,
  macrosByColumn,
  searchQuery,
  onSearchChange,
  sources,
  sourceFilter,
  onSourceFilterChange,
  targetColumn,
  onSelectColumn,
  inputColByOutCol,
}: MacroColumnSidebarProps): React.JSX.Element {
  return (
    <div className="w-full lg:w-60 shrink-0 flex flex-col gap-2 p-2.5 rounded-lg bg-muted/40 border border-border">
      <Group justify="space-between">
        <Text size="xs" fw={600} c="dimmed" className="tabular-nums">
          Columns ({filteredCols.length})
        </Text>
        <Text size="xs" c="teal" className="font-mono tabular-nums">
          {filteredCols.filter((c) => (macrosByColumn[c]?.length ?? 0) > 0).length} active
        </Text>
      </Group>
      <TextInput
        size="xs"
        value={searchQuery}
        onChange={(e) => onSearchChange(e.currentTarget.value)}
        placeholder="Filter columns..."
        aria-label="Filter normalization columns"
        leftSection={<Search className="w-3.5 h-3.5" />}
      />
      {sources.length > 1 && (
        <NativeSelect
          size="xs"
          aria-label="Filter columns by source"
          value={sourceFilter}
          data={[
            { value: 'all', label: `All Sources (${String(sources.length)})` },
            ...sources.map((s) => ({ value: s, label: s })),
          ]}
          onChange={(e) => onSourceFilterChange(e.currentTarget.value)}
        />
      )}
      <div className="flex lg:flex-col gap-1 overflow-x-auto lg:overflow-y-auto lg:max-h-[400px]">
        {filteredCols.map((col) => {
          const parent = inputColByOutCol[col];
          const isDerived = Boolean(parent && parent !== col);
          return (
            <button
              key={col}
              type="button"
              aria-pressed={targetColumn === col}
              onClick={() => onSelectColumn(col)}
              className={`px-2.5 py-1.5 min-h-[28px] min-w-[28px] rounded text-xs font-mono flex items-center justify-between gap-2 shrink-0 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
                targetColumn === col
                  ? 'bg-primary-tint border border-primary text-primary font-semibold'
                  : 'bg-card border border-border text-muted-foreground'
              }`}
            >
              <span className="truncate flex items-center gap-1">
                {isDerived && <GitBranch className="w-3 h-3 shrink-0 text-primary" />}
                <span className="truncate">{col}</span>
              </span>
              <Badge size="xs" variant="outline" className="tabular-nums">
                {macrosByColumn[col]?.length ?? 0}
              </Badge>
            </button>
          );
        })}
      </div>
    </div>
  );
}
