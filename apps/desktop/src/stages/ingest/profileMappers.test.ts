// @vitest-environment node
import { describe, expect, it } from 'vitest';
import type { ProfileColumnStats } from '@/api/generated/model';
import { mapProfileColumn } from './profileMappers';

describe('profileMappers.mapProfileColumn', () => {
  it('maps full snake_case backend column stats with junk_stats, patterns, numeric min/max, and top_frequencies', () => {
    const raw: ProfileColumnStats = {
      column: 'phone',
      dtype: 'VARCHAR',
      total_count: 100,
      null_count: 10,
      null_percentage: 10,
      distinct_count: 80,
      suggested_semantic_type: 'phone',
      avg_string_length: 12.5,
      min_value: '+12025550100',
      max_value: '+19995550199',
      patterns: ['+1-NNN-NNN-NNNN'],
      junk_stats: {
        placeholder_count: 3,
        mixed_script_count: 1,
        detected_patterns: ['+1-NNN-NNN-NNNN', 'NNN-NNNN'],
      },
      top_frequencies: [
        { value: '+12025550100', count: 5, percentage: 5 },
        { value: null as unknown as string, count: 'bad' as unknown as number, percentage: 'bad' as unknown as number },
      ],
    };
    const mapped = mapProfileColumn(raw, 0, 'crm');
    expect(mapped).toMatchObject({
      columnName: 'phone',
      sourceDataset: 'crm',
      semanticType: 'phone',
      totalCount: 100,
      nullCount: 10,
      nullPercentage: 10,
      inferredType: 'VARCHAR',
      avgLength: 12.5,
      minValue: '+12025550100',
      maxValue: '+19995550199',
      formatMaskPattern: '+1-NNN-NNN-NNNN',
      patterns: ['+1-NNN-NNN-NNNN', 'NNN-NNNN'],
      distinctCount: 80,
      distinctRatio: 0.8,
      placeholderCount: 3,
      mixedScriptCount: 1,
    });
    expect(mapped.topValues).toEqual([
      { value: '+12025550100', count: 5, percentage: 5 },
      { value: '', count: 0, percentage: 0 },
    ]);
  });

  it('handles legacy/extra alias fields, zero totalCount, numeric bounds, and missing optional fields', () => {
    const legacy = {
      column_name: 'age',
      inferred_type: 'INTEGER',
      source_dataset: 'legacy_src',
      semantic_type: 'numeric',
      avg_length: 2,
      min_value: 18,
      max_value: 99,
      format_mask_pattern: 'NN',
      distinct_ratio: 0.5,
      placeholder_count: 2,
      mixed_script_count: 0,
      top_values: [{ value: '30', count: 4, percentage: 40 }],
      total_count: 10,
      null_count: 2,
      distinct_count: 5,
    } as unknown as ProfileColumnStats;
    const mappedLegacy = mapProfileColumn(legacy, 1, 'fallback');
    expect(mappedLegacy).toMatchObject({
      columnName: 'age',
      sourceDataset: 'legacy_src',
      semanticType: 'numeric',
      inferredType: 'INTEGER',
      avgLength: 2,
      minValue: '18',
      maxValue: '99',
      formatMaskPattern: 'NN',
      nullPercentage: 20,
      distinctRatio: 0.5,
      placeholderCount: 2,
      mixedScriptCount: 0,
    });

    const empty = {} as unknown as ProfileColumnStats;
    const mappedEmpty = mapProfileColumn(empty, 3, 'src_empty');
    expect(mappedEmpty).toMatchObject({
      columnName: 'col_3',
      sourceDataset: 'src_empty',
      inferredType: 'VARCHAR',
      totalCount: 0,
      nullCount: 0,
      nullPercentage: 0,
      distinctCount: 0,
      distinctRatio: 0,
      placeholderCount: 0,
      topValues: [],
    });
  });
});
