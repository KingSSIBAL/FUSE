import { describe, expect, it } from 'vitest';
import { renderHook, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { ApiClient } from '@/api/client';
import type { ComparisonConfig, ComparisonTemplate } from '@/api/generated/model';
import {
  colKey,
  extractProfileColTypes,
  isComparisonTemplate,
  levelsForCol,
  mergeComparisonTemplate,
  parseComparatorParamsJson,
  useComparisonPaletteAndTemplates,
} from './comparisonConstants';

const CLIENT = new ApiClient({
  port: 8001,
  token: 'tok',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
});

describe('comparisonConstants pure helpers', () => {
  it('extracts column keys, validates templates, merges templates, parses params, and extracts profile types', () => {
    expect(colKey({ output_column_name: 'dob', comparison_levels: [] })).toBe('dob');
    expect(colKey({ output_column_name: undefined as unknown as string, comparison_levels: [], ...{ column_name: 'city' } })).toBe('city');

    expect(isComparisonTemplate(null)).toBe(false);
    expect(isComparisonTemplate({ id: '', name: 'x', comparisons: [] })).toBe(false);
    expect(isComparisonTemplate({ id: 't1', name: 'T1', comparisons: [] })).toBe(true);

    const existing: ComparisonConfig[] = [
      {
        output_column_name: 'first_name',
        comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }],
      },
      { output_column_name: 'city', comparison_levels: [] },
    ];
    const tmpl: ComparisonTemplate = {
      id: 'person',
      name: 'Person',
      description: 'desc',
      columns: ['first_name', 'surname'],
      comparisons: [
        {
          output_column_name: 'first_name',
          comparison_levels: [{ sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Exact' }],
        },
        {
          output_column_name: 'surname',
          comparison_levels: [{ sql_condition: '"surname_l" = "surname_r"', label_for_charts: 'Exact' }],
        },
      ],
    };
    const mergedRes = mergeComparisonTemplate(existing, tmpl, 'unknown_col');
    expect(mergedRes.merged).toHaveLength(3);
    expect(mergedRes.nextCol).toBe('first_name');
    expect(mergedRes.nextLevels).toHaveLength(1);

    const keepCur = mergeComparisonTemplate(existing, tmpl, 'first_name');
    expect(keepCur.nextCol).toBe('first_name');
    expect(levelsForCol(existing, 'missing')).toEqual([]);

    expect(parseComparatorParamsJson('   ')).toEqual({ ok: true, params: undefined });
    expect(parseComparatorParamsJson('{"thresholds":[1,2]}')).toEqual({ ok: true, params: { thresholds: [1, 2] } });
    expect(parseComparatorParamsJson('[1,2]')).toEqual({ ok: false, error: 'Comparator params must be a JSON object.' });
    expect(parseComparatorParamsJson('{bad')).toEqual({ ok: false, error: 'Invalid JSON in comparator params.' });

    expect(extractProfileColTypes([{ column: 'age', inferred_type: 'INTEGER' }, null, { name: 'dob', dtype: 'DATE' }])).toEqual({
      age: 'INTEGER',
      dob: 'DATE',
    });
    expect(extractProfileColTypes({ columns: [{ name: 'zip', dtype: 'VARCHAR' }] })).toEqual({ zip: 'VARCHAR' });
    expect(extractProfileColTypes('invalid')).toEqual({});
  });
});

describe('useComparisonPaletteAndTemplates hook', () => {
  it('loads palette and templates from API and falls back cleanly on errors or null client', async () => {
    const { result: noClient } = renderHook(() => useComparisonPaletteAndTemplates(null));
    expect(noClient.current.paletteOptions.length).toBeGreaterThan(5);
    expect(noClient.current.templates).toEqual([]);

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/comparisons/palette', () =>
        HttpResponse.json({
          comparisons: [{ name: 'CustomComp' }, { name: '' }],
          levels: [{ name: 'CustomLevel', category: 'Custom', description: 'desc', example: 'ex' }, { name: '' }],
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/comparisons/templates', () =>
        HttpResponse.json([
          { id: 'tmpl_1', name: 'Tmpl 1', description: 'd', columns: [], comparisons: [] },
          { id: '', name: 'Invalid', comparisons: [] },
        ]),
      ),
    );
    const { result } = renderHook(() => useComparisonPaletteAndTemplates(CLIENT));
    await waitFor(() => expect(result.current.selectedComparator).toBe('CustomComp'));
    expect(result.current.paletteLevels).toHaveLength(1);
    await waitFor(() => expect(result.current.selectedTemplateId).toBe('tmpl_1'));

    server.use(
      http.get('http://127.0.0.1:8001/api/v1/comparisons/palette', () => new HttpResponse(null, { status: 500 })),
      http.get('http://127.0.0.1:8001/api/v1/comparisons/templates', () => new HttpResponse(null, { status: 500 })),
    );
    const { result: errRes } = renderHook(() => useComparisonPaletteAndTemplates(CLIENT));
    await waitFor(() => expect(errRes.current.paletteOptions.length).toBeGreaterThan(5));
    expect(errRes.current.selectedTemplateId).toBeNull();
  });
});
