import { useEffect, useState } from 'react';
import { unwrap, type ApiClient } from '@/api/client';
import {
  getComparisonPaletteApiV1ComparisonsPaletteGet,
  listComparisonTemplatesApiV1ComparisonsTemplatesGet,
} from '@/api/generated/endpoints';
import type { ComparisonConfig, ComparisonLevelMeta, ComparisonTemplate } from '@/api/generated/model';
import { asStr } from '@/lib/format';
import { mapRawLevel, type ComparisonLevelItem } from './ComparisonLevelEditor';
import { ORG_SIMHASH_BRANCH_SCOPE_NOTE } from './comparisonLevelBuilders';

export const ORG_SIMHASH_BRANCH_TEMPLATE_ID = 'org_simhash_branch_template';

export function getComparisonTemplateScopeNote(
  templateId: string | null,
  templates: readonly ComparisonTemplate[],
): string | null {
  if (templateId !== ORG_SIMHASH_BRANCH_TEMPLATE_ID) return null;
  const tmpl = templates.find((t) => t.id === templateId);
  const desc = tmpl?.description?.trim();
  return desc || ORG_SIMHASH_BRANCH_SCOPE_NOTE;
}

export const FALLBACK_PALETTE_LEVELS: ComparisonLevelMeta[] = [
  { name: 'ExactMatchLevel', category: 'Basic', description: 'Exact column match', example: "exact_match_level('col')" },
  {
    name: 'JaroWinklerLevel',
    category: 'String',
    description: 'Jaro-Winkler similarity >= threshold',
    example: "jaro_winkler_level('col', 0.9)",
  },
  { name: 'JaroLevel', category: 'String', description: 'Jaro similarity >= threshold', example: "jaro_level('col', 0.9)" },
  {
    name: 'LevenshteinLevel',
    category: 'String',
    description: 'Levenshtein edit distance <= threshold',
    example: "levenshtein_level('col', 1)",
  },
  {
    name: 'DamerauLevenshteinLevel',
    category: 'String',
    description: 'Damerau-Levenshtein distance <= threshold',
    example: "damerau_levenshtein_level('col', 1)",
  },
  {
    name: 'JaccardLevel',
    category: 'String',
    description: 'Jaccard similarity >= threshold',
    example: "jaccard_level('col', 0.8)",
  },
  {
    name: 'ColumnsReversedLevel',
    category: 'Multi-column',
    description: 'Columns match in reverse order',
    example: "columns_reversed_level('c1', 'c2')",
  },
  {
    name: 'ArrayIntersectLevel',
    category: 'Array',
    description: 'Array intersection level',
    example: "array_intersect_level('col', 1)",
  },
  {
    name: 'ArraySubsetLevel',
    category: 'Array',
    description: 'Array subset match level',
    example: "array_subset_level('col')",
  },
  {
    name: 'AbsoluteDateDifferenceLevel',
    category: 'Date',
    description: 'Absolute date difference <= days',
    example: "abs_date_diff_level('col', 30)",
  },
  {
    name: 'AbsoluteDifferenceLevel',
    category: 'Numeric',
    description: 'Absolute difference <= threshold',
    example: "abs_diff_level('col', 5)",
  },
];

export const FALLBACK_COMPARATORS = [
  'ExactMatch',
  'LevenshteinAtThresholds',
  'DamerauLevenshteinAtThresholds',
  'JaroAtThresholds',
  'JaroWinklerAtThresholds',
  'JaccardAtThresholds',
  'PairwiseStringDistanceFunctionAtThresholds',
  'DistanceFunctionAtThresholds',
  'ArrayIntersectAtSizes',
  'AbsoluteDateDifferenceAtThresholds',
  'AbsoluteTimeDifferenceAtThresholds',
  'DistanceInKMAtThresholds',
  'CustomComparison',
  'NameComparison',
  'ForenameSurnameComparison',
  'DateOfBirthComparison',
  'EmailComparison',
  'PostcodeComparison',
  'CosineSimilarityAtThresholds',
];

export function colKey(c: ComparisonConfig): string {
  return asStr(c.output_column_name ?? (c as { column_name?: string }).column_name, '');
}

export function isComparisonTemplate(raw: unknown): raw is ComparisonTemplate {
  if (!raw || typeof raw !== 'object') return false;
  const t = raw as Partial<ComparisonTemplate>;
  return (
    typeof t.id === 'string' &&
    Boolean(t.id) &&
    typeof t.name === 'string' &&
    Boolean(t.name) &&
    Array.isArray(t.comparisons)
  );
}

export function levelsForCol(list: ComparisonConfig[], col: string): ComparisonLevelItem[] {
  const comp = list.find((c) => colKey(c) === col);
  return comp && Array.isArray(comp.comparison_levels) ? comp.comparison_levels.map(mapRawLevel) : [];
}

export function mergeComparisonTemplate(
  currentList: ComparisonConfig[],
  tmpl: ComparisonTemplate,
  currentCol: string,
): { merged: ComparisonConfig[]; nextCol: string; nextLevels: ComparisonLevelItem[] } {
  const tmplByCol = new Map<string, ComparisonConfig>();
  for (const tc of tmpl.comparisons) {
    const key = colKey(tc);
    if (key) tmplByCol.set(key, tc);
  }
  const merged = currentList.map((c) => tmplByCol.get(colKey(c)) ?? c);
  for (const [key, tc] of tmplByCol) {
    if (!merged.some((c) => colKey(c) === key)) merged.push(tc);
  }
  const curLevels = levelsForCol(merged, currentCol);
  const firstTmplCol = tmpl.comparisons[0] ? colKey(tmpl.comparisons[0]) : '';
  const nextCol = curLevels.length > 0 || !firstTmplCol ? currentCol : firstTmplCol;
  const nextLevels = nextCol === currentCol ? curLevels : levelsForCol(merged, nextCol);
  return { merged, nextCol, nextLevels };
}

export function parseComparatorParamsJson(
  paramsJson: string,
): { ok: true; params: Record<string, unknown> | undefined } | { ok: false; error: string } {
  if (!paramsJson.trim()) return { ok: true, params: undefined };
  try {
    const raw: unknown = JSON.parse(paramsJson);
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      return { ok: false, error: 'Comparator params must be a JSON object.' };
    }
    return { ok: true, params: raw as Record<string, unknown> };
  } catch {
    return { ok: false, error: 'Invalid JSON in comparator params.' };
  }
}

export function extractProfileColTypes(res: unknown): Record<string, string> {
  const rawCols = Array.isArray(res)
    ? res
    : res && typeof res === 'object' && Array.isArray((res as { columns?: unknown }).columns)
      ? (res as { columns: unknown[] }).columns
      : [];
  const nextTypes: Record<string, string> = {};
  for (const item of rawCols) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as { column?: unknown; name?: unknown; inferred_type?: unknown; dtype?: unknown };
    const cname = asStr(rec.column ?? rec.name, '');
    const ctype = asStr(rec.inferred_type ?? rec.dtype, '');
    if (cname && ctype) nextTypes[cname] = ctype;
  }
  return nextTypes;
}

export function useComparisonPaletteAndTemplates(client: ApiClient | null) {
  const [paletteOptions, setPaletteOptions] = useState<Array<{ value: string; label: string }>>(() =>
    FALLBACK_COMPARATORS.map((name) => ({ value: name, label: name })),
  );
  const [paletteLevels, setPaletteLevels] = useState<ComparisonLevelMeta[]>(FALLBACK_PALETTE_LEVELS);
  const [selectedComparator, setSelectedComparator] = useState('JaroWinklerAtThresholds');
  const [templates, setTemplates] = useState<ComparisonTemplate[]>([]);
  const [selectedTemplateId, setSelectedTemplateId] = useState<string | null>(null);

  useEffect(() => {
    if (!client) return;
    let active = true;
    void getComparisonPaletteApiV1ComparisonsPaletteGet({ client })
      .then((resp) => {
        const res = unwrap(resp);
        if (!active || !res || Array.isArray(res) || typeof res !== 'object') return;
        if (Array.isArray(res.comparisons)) {
          const opts = res.comparisons
            .map((c) => (c && typeof c === 'object' ? asStr(c.name, '') : ''))
            .filter(Boolean)
            .map((name) => ({ value: name, label: name }));
          if (opts.length > 0) {
            setPaletteOptions(opts);
            setSelectedComparator((prev) => (opts.some((o) => o.value === prev) ? prev : (opts[0]?.value ?? prev)));
          }
        }
        if (Array.isArray(res.levels)) {
          const lvls = res.levels.filter((lv): lv is ComparisonLevelMeta =>
            Boolean(lv && typeof lv === 'object' && typeof lv.name === 'string' && lv.name),
          );
          if (lvls.length > 0) setPaletteLevels(lvls);
        }
      })
      .catch(() => {});
    void listComparisonTemplatesApiV1ComparisonsTemplatesGet({ client })
      .then((resp) => {
        const res = unwrap(resp);
        if (!active || !Array.isArray(res)) return;
        const valid = res.filter(isComparisonTemplate);
        setTemplates(valid);
        setSelectedTemplateId((prev) => (prev && valid.some((t) => t.id === prev) ? prev : (valid[0]?.id ?? null)));
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [client]);

  return {
    paletteOptions,
    paletteLevels,
    selectedComparator,
    setSelectedComparator,
    templates,
    selectedTemplateId,
    setSelectedTemplateId,
  };
}
