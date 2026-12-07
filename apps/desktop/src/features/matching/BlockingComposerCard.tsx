import React from 'react';
import {
  QueryBuilder,
  type Field,
  type RuleGroupType,
  type ValueEditorProps,
} from 'react-querybuilder';
import { QueryBuilderMantine } from '@react-querybuilder/mantine';
import { Button, Card, Group, MultiSelect, NativeSelect, Stack, Text } from '@mantine/core';
import { Code2, PlusCircle } from 'lucide-react';
import { LazySqlCodeEditor } from '@/components/common/LazySqlCodeEditor';
import { BLOCKING_OPERATORS, COMBINATORS } from './blockingRuleSql';

function SwappedValueEditor(props: ValueEditorProps): React.JSX.Element | null {
  if (props.operator !== 'swapped') return null;
  const cols = (props.schema.fields as Field[]).map((f) => f.name).filter((n) => n !== props.fieldData.name);
  const cur = typeof props.value === 'string' && cols.includes(props.value) ? props.value : (cols[0] ?? '');
  return (
    <NativeSelect
      size="xs"
      aria-label="Swapped partner column"
      data={cols}
      value={cur}
      onChange={(e) => props.handleOnChange(e.currentTarget.value)}
    />
  );
}

interface BlockingComposerCardProps {
  sqlMode: boolean;
  onToggleSqlMode: () => void;
  onAddRule: () => void;
  customSql: string;
  onCustomSqlChange: (val: string) => void;
  allCols: string[];
  customExplodeCols: string[];
  onCustomExplodeChange: (vals: string[]) => void;
  fields: Field[];
  query: RuleGroupType;
  onQueryChange: (q: RuleGroupType) => void;
}

export function BlockingComposerCard({
  sqlMode,
  onToggleSqlMode,
  onAddRule,
  customSql,
  onCustomSqlChange,
  allCols,
  customExplodeCols,
  onCustomExplodeChange,
  fields,
  query,
  onQueryChange,
}: BlockingComposerCardProps): React.JSX.Element {
  return (
    <Card withBorder radius="md" padding="sm" className="overflow-visible relative z-20">
      <Stack gap="xs">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Text size="xs" fw={600}>
            {sqlMode ? 'Custom DuckDB blocking SQL' : 'Visual blocking rule composer'}
          </Text>
          <Group gap="xs">
            <Button
              size="xs"
              variant={sqlMode ? 'light' : 'default'}
              leftSection={<Code2 size={14} />}
              aria-label="Toggle custom SQL blocking composer"
              onClick={onToggleSqlMode}
            >
              Custom SQL
            </Button>
            <Button
              size="xs"
              variant="light"
              leftSection={<PlusCircle size={14} />}
              aria-label="Add Anchored Rule"
              onClick={onAddRule}
            >
              Add Anchored Rule
            </Button>
          </Group>
        </Group>
        {sqlMode ? (
          <Stack gap="xs">
            <LazySqlCodeEditor
              ariaLabel="Custom blocking SQL input"
              value={customSql}
              onChange={onCustomSqlChange}
              onSubmit={onAddRule}
            />
            <MultiSelect
              size="xs"
              label="Explode array columns (optional)"
              placeholder="None (scalar join)"
              data={allCols}
              value={customExplodeCols}
              onChange={onCustomExplodeChange}
              clearable
              searchable
            />
          </Stack>
        ) : (
          <QueryBuilderMantine>
            <QueryBuilder
              fields={fields}
              operators={BLOCKING_OPERATORS}
              combinators={COMBINATORS}
              query={query}
              onQueryChange={onQueryChange}
              controlElements={{ valueEditor: SwappedValueEditor }}
            />
          </QueryBuilderMantine>
        )}
      </Stack>
    </Card>
  );
}
