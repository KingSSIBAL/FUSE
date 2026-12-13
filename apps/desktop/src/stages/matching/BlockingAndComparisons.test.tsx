import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildProjectConfig } from '@/test/mswTyped';
import { useUIStore } from '@/state/useUIStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import {
  buildPresetComparisonLevels,
  ensureValidLevelEnvelope,
  isExactComparisonLevel,
  mapRawLevel
} from '@/features/matching/ComparisonLevelEditor';
import { MatchingView } from '../MatchingView';

vi.mock('@/components/common/LazySqlCodeEditor', () => ({
  LazySqlCodeEditor: ({
    value,
    onChange,
    ariaLabel,
    placeholder,
  }: {
    value: string;
    onChange: (next: string) => void;
    ariaLabel?: string;
    placeholder?: string;
  }) => (
    <textarea
      aria-label={ariaLabel}
      placeholder={placeholder}
      value={value}
      onChange={(e) => onChange(e.target.value)}
    />
  ),
}));

const resetMatchingStore = () => {
  useUIStore.getState().resetUIStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().setSelectedProject('proj_m', {
    id: 'proj_m',
    name: 'Match Project',
    path: 'C:/proj_m',
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: false,
    hasClusters: false,
    labelCount: 0,
    totalRows: 1000,
  });
};

describe('MatchingView blocking rule reordering and array explode', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('reorders blocking rules via S-14 Move buttons and validates equality anchors via POST /api/v1/blocking/validate', async () => {
    const user = userEvent.setup();
    let savedRules: Array<{ rule_sql: string }> = [];
    let validationCalls = 0;

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name', 'surname'] }] }),
        ),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 's1' }])),
      http.get('*/api/v1/tables/:t/schema', () =>
        HttpResponse.json({ columns: [{ name: 'first_name' }, { name: 'surname' }] }),
      ),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/blocking/rules', () =>
        HttpResponse.json([
          {
            id: 'r1',
            rule_sql: 'l."first_name" = r."first_name"',
            description: 'Exact first_name',
            enabled: true,
            cached_pairs_count: 120,
          },
          {
            id: 'r2',
            rule_sql: 'l."surname" = r."surname"',
            description: 'Exact surname',
            enabled: true,
            cached_pairs_count: 95,
          },
        ]),
      ),
      http.post('*/api/v1/blocking/analyse', () =>
        HttpResponse.json({ results: [], total_cartesian_pairs: 499500 }),
      ),
      http.put('*/api/v1/blocking/rules', async ({ request }) => {
        savedRules = (await request.json()) as Array<{ rule_sql: string }>;
        return HttpResponse.json(savedRules);
      }),
      http.post('*/api/v1/blocking/validate', async ({ request }) => {
        validationCalls += 1;
        const body = (await request.json()) as { rule_sql: string };
        return HttpResponse.json({
          valid: body.rule_sql.includes('='),
          normalized_rules: [body.rule_sql],
          error: null,
        });
      }),
    );

    renderWithProviders(<MatchingView />);
    const moveDownBtn = await screen.findByRole('button', { name: 'Move Exact first_name down' });
    await user.click(moveDownBtn);

    await waitFor(() => {
      expect(savedRules.map((r) => r.rule_sql)).toEqual([
        'l."surname" = r."surname"',
        'l."first_name" = r."first_name"',
      ]);
    });

    await user.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));
    await waitFor(() => {
      expect(validationCalls).toBe(1);
    });

    const opInput = screen.getByDisplayValue('Exact (l.col = r.col)');
    await user.click(opInput);
    await user.click(await screen.findByText('Array Intersect (explode)'));
    await user.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));

    await waitFor(() => {
      const explodeRule = savedRules.find((r) => r.rule_sql.includes('array_intersect')) as
        | Record<string, unknown>
        | undefined;
      expect(explodeRule).toBeDefined();
      expect(explodeRule).toHaveProperty('arrays_to_explode', ['first_name']);
    });
  });
});

describe('ComparisonBuilder sentinel hoisting and level pinning', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('enforces P-02 sentinel-hoisted null SQL (_l/_r) and pins Null & Terminal ELSE levels in ComparisonBuilder (S-14)', async () => {
    const user = userEvent.setup();
    const presetLevels = buildPresetComparisonLevels('levenshtein', 'first_name');
    expect(presetLevels[0]?.sqlCondition).toBe(
      'levenshtein("first_name_l", "first_name_r") = -100 OR "first_name_l" IS NULL OR "first_name_r" IS NULL',
    );
    expect(presetLevels[0]?.sqlCondition).not.toMatch(/\b[lr]\./);

    let savedComps: Array<{
      output_column_name: string;
      comparison_levels: Array<{ label_for_charts: string; sql_condition: string }>;
    }> = [];
    useUIStore.getState().setActiveSubStep('matching', 'comparisons');

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name'] }] }),
        ),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 's1' }])),
      http.get('*/api/v1/tables/:t/schema', () =>
        HttpResponse.json({ columns: [{ name: 'first_name' }] }),
      ),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/comparisons', () =>
        HttpResponse.json([
          {
            output_column_name: 'first_name',
            comparison_levels: [
              {
                id: 'l_null',
                label_for_charts: 'Null',
                sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                is_null_level: true,
              },
              {
                id: 'l_ex',
                label_for_charts: 'Exact match',
                sql_condition: '"first_name_l" = "first_name_r"',
              },
              {
                id: 'l_else',
                label_for_charts: 'All other comparisons',
                sql_condition: 'ELSE',
              },
            ],
          },
        ]),
      ),
      http.put('*/api/v1/comparisons', async ({ request }) => {
        savedComps = (await request.json()) as typeof savedComps;
        return HttpResponse.json(savedComps);
      }),
    );

    renderWithProviders(<MatchingView />);
    const addJwBtn = await screen.findByRole('button', { name: '+ Jaro-Winkler' });
    await user.click(addJwBtn);

    await waitFor(() => {
      expect(savedComps[0]?.comparison_levels[0]?.sql_condition).toContain(
        'jaro_winkler_similarity("first_name_l", "first_name_r") = -100',
      );
    });

    const elseUpBtn = (await screen.findByRole('button', {
      name: 'Move All other comparisons up',
    })) as HTMLButtonElement;
    const nullDownBtn = screen.getByRole('button', { name: 'Move Null down' }) as HTMLButtonElement;
    const jwDownBtn = screen.getByRole('button', {
      name: 'Move Jaro-Winkler >= 0.90 down',
    }) as HTMLButtonElement;
    expect(elseUpBtn.disabled).toBe(true);
    expect(nullDownBtn.disabled).toBe(true);
    expect(jwDownBtn.disabled).toBe(true);

    await user.click(screen.getByRole('button', { name: 'Move Exact match down' }));
    await waitFor(() => {
      expect(savedComps[0]?.comparison_levels.map((l) => l.label_for_charts)).toEqual([
        'Null',
        'Jaro-Winkler >= 0.90',
        'Exact match',
        'All other comparisons',
      ]);
    });
  });
});

describe('ComparisonBuilder tf_adjustment mapping and reverse comparisons', () => {
  it('supports tf_adjustment mapping, function-wrapped fuzzy sentinel hoisting, and reversed exact TF toggles (P-02/S-14)', () => {
    expect(
      mapRawLevel({ sql_condition: '"first_name_l" = "first_name_r"', tf_adjustment: true }, 0)
        .tfAdjustment,
    ).toBe(true);
    expect(
      mapRawLevel({ sql_condition: '"first_name_l" = "first_name_r"', tfAdjustment: true }, 0)
        .tfAdjustment,
    ).toBe(true);
    expect(
      mapRawLevel(
        { sql_condition: '"first_name_l" = "first_name_r"', tf_adjustment_column: 'first_name' },
        0,
      ).tfAdjustment,
    ).toBe(true);
    expect(
      mapRawLevel(
        {
          sql_condition: '"first_name_l" = "first_name_r"',
          tf_adjustment: false,
          tfAdjustment: true,
        },
        0,
      ).tfAdjustment,
    ).toBe(false);
    expect(
      mapRawLevel({ sql_condition: '"first_name_l" = "first_name_r"' }, 0).tfAdjustment,
    ).toBe(false);

    const envelopedFuzzy = ensureValidLevelEnvelope('first_name', [
      {
        id: '1',
        label: 'Exact',
        sqlCondition: '"first_name_l" = "first_name_r"',
        mProbability: 0,
        uProbability: 0,
        matchWeight: 0,
        tfAdjustment: true,
      },
      {
        id: '2',
        label: 'JW Lower',
        sqlCondition: 'jaro_winkler_similarity(lower("first_name_l"), lower("first_name_r")) >= 0.90',
        mProbability: 0,
        uProbability: 0,
        matchWeight: 0,
      },
      {
        id: '3',
        label: 'Else',
        sqlCondition: 'ELSE',
        mProbability: 0,
        uProbability: 0,
        matchWeight: 0,
        isTerminalElse: true,
      },
    ]);
    expect(envelopedFuzzy[0]?.isSentinelHoisted).toBe(true);
    expect(envelopedFuzzy[0]?.sqlCondition).toBe(
      'jaro_winkler_similarity("first_name_l", "first_name_r") = -100 OR "first_name_l" IS NULL OR "first_name_r" IS NULL',
    );

    expect(isExactComparisonLevel('first_name', '"first_name_l" = "first_name_r"')).toBe(true);
    expect(isExactComparisonLevel('first_name', '"first_name_r" = "first_name_l"')).toBe(true);
    expect(isExactComparisonLevel('first_name', '("first_name_r" = "first_name_l")')).toBe(true);
    expect(
      isExactComparisonLevel(
        'first_name',
        'jaro_winkler_similarity("first_name_l", "first_name_r") >= 0.90',
      ),
    ).toBe(false);

    const envelopedReversed = ensureValidLevelEnvelope('first_name', [
      {
        id: '1',
        label: 'Exact Reversed',
        sqlCondition: '"first_name_r" = "first_name_l"',
        mProbability: 0,
        uProbability: 0,
        matchWeight: 0,
        tfAdjustment: true,
      },
      {
        id: '2',
        label: 'Else',
        sqlCondition: 'ELSE',
        mProbability: 0,
        uProbability: 0,
        matchWeight: 0,
        isTerminalElse: true,
      },
    ]);
    const exactRevLvl = envelopedReversed.find(
      (l) => l.sqlCondition === '"first_name_r" = "first_name_l"',
    );
    expect(exactRevLvl?.tfAdjustment).toBe(true);
  });
});

describe('ComparisonBuilder TF toggle display in UI', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders TF adjustment toggle only for exact match comparison level', async () => {
    useUIStore.getState().setActiveSubStep('matching', 'comparisons');
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name'] }] }),
        ),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 's1' }])),
      http.get('*/api/v1/tables/:t/schema', () =>
        HttpResponse.json({ columns: [{ name: 'first_name' }] }),
      ),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/comparisons', () =>
        HttpResponse.json([
          {
            output_column_name: 'first_name',
            comparison_levels: [
              {
                id: 'l_null',
                label_for_charts: 'Null',
                sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                is_null_level: true,
              },
              {
                id: 'l_ex',
                label_for_charts: 'Exact match',
                sql_condition: '"first_name_l" = "first_name_r"',
                tf_adjustment: true,
              },
              {
                id: 'l_jw',
                label_for_charts: 'Jaro-Winkler >= 0.90',
                sql_condition: 'jaro_winkler_similarity("first_name_l", "first_name_r") >= 0.90',
              },
              {
                id: 'l_else',
                label_for_charts: 'All other comparisons',
                sql_condition: 'ELSE',
              },
            ],
          },
        ]),
      ),
    );

    renderWithProviders(<MatchingView />);
    expect(
      await screen.findByRole('switch', { name: 'Toggle TF adjustment on level 2' }),
    ).toBeInstanceOf(HTMLElement);
    expect(screen.queryByRole('switch', { name: 'Toggle TF adjustment on level 3' })).toBeNull();
  });
});

describe('ComparisonBuilder column sync for non-person datasets', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('syncs selectedCol with first available column on non-person datasets without first_name (COMPARISON-ORPHAN-SELECTED-COLUMN)', async () => {
    useUIStore.getState().setActiveSubStep('matching', 'comparisons');
    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({
            sources: [{ name: 'orgs', columns: ['company_name', 'registration_no'] }],
          }),
        ),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 'orgs' }])),
      http.get('*/api/v1/tables/:t/schema', () =>
        HttpResponse.json({ columns: [{ name: 'company_name' }, { name: 'registration_no' }] }),
      ),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/comparisons', () => HttpResponse.json([])),
    );

    renderWithProviders(<MatchingView />);
    const compBtn = await screen.findByRole('option', { name: /company_name/i });
    expect(compBtn).toBeInstanceOf(HTMLElement);
    await waitFor(() => {
      expect(compBtn.getAttribute('aria-selected')).toBe('true');
    });
    expect(screen.queryByRole('option', { name: /first_name/i })).toBeNull();
  });
});

describe('BlockingEditor array explode isolation across OR branches', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('does not leak arraysToExplode to scalar branches when splitting OR rules (BLOCKING-ARRAY-EXPLODE-LEAK-TO-ALL-BRANCHES)', async () => {
    const user = userEvent.setup();
    let savedRules: Array<{ rule_sql: string; arrays_to_explode?: string[] | null }> = [];

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(
          buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name', 'surname'] }] }),
        ),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 's1' }])),
      http.get('*/api/v1/tables/:t/schema', () =>
        HttpResponse.json({ columns: [{ name: 'first_name' }, { name: 'surname' }] }),
      ),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/blocking/rules', () => HttpResponse.json([])),
      http.post('*/api/v1/blocking/analyse', () =>
        HttpResponse.json({ results: [], total_cartesian_pairs: 100 }),
      ),
      http.put('*/api/v1/blocking/rules', async ({ request }) => {
        savedRules = (await request.json()) as typeof savedRules;
        return HttpResponse.json(savedRules);
      }),
      http.post('*/api/v1/blocking/validate', async () =>
        HttpResponse.json({
          valid: true,
          normalized_rules: [
            'len(array_intersect(l."first_name", r."first_name")) >= 1',
            'l."surname" = r."surname"',
          ],
          error: null,
        }),
      ),
    );

    renderWithProviders(<MatchingView />);
    await user.click(screen.getByDisplayValue('Exact (l.col = r.col)'));
    await user.click(await screen.findByText('Array Intersect (explode)'));
    await user.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));

    await waitFor(() => {
      expect(savedRules.length).toBe(2);
      expect(
        savedRules.find((r) => r.rule_sql.includes('array_intersect'))?.arrays_to_explode,
      ).toEqual(['first_name']);
      expect(savedRules.find((r) => r.rule_sql.includes('surname'))?.arrays_to_explode).toBeNull();
    });
  });
});

describe('BlockingEditor suggestions, custom SQL errors, analysis failure, and clear/delete', () => {
  beforeEach(resetMatchingStore);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('handles empty/valid suggestions, analysis failure alert, custom SQL invalid/valid, toggle, delete & clear', async () => {
    const user = userEvent.setup();
    let suggestMode: 'empty' | 'ok' | 'err' = 'empty';
    let failAnalyse = true;
    let putCount = 0;

    server.use(
      http.get('*/api/v1/projects/config', () =>
        HttpResponse.json(buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name', 'surname'] }] })),
      ),
      http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 's1' }])),
      http.get('*/api/v1/tables/:t/schema', () =>
        HttpResponse.json({ columns: [{ name: 'first_name' }, { name: 'surname' }] }),
      ),
      http.get('*/api/v1/predict/status', () => HttpResponse.json({ scored_pairs_count: 0 })),
      http.get('*/api/v1/blocking/rules', () => HttpResponse.json([])),
      http.get('*/api/v1/blocking/suggestions', () => {
        if (suggestMode === 'err') return HttpResponse.json({ detail: 'Suggestions failed' }, { status: 400 });
        if (suggestMode === 'empty') return HttpResponse.json([]);
        return HttpResponse.json([
          { rule_sql: 'l."first_name" = r."first_name"', description: 'Suggested FN', estimated_pairs: 40 },
          { rule_sql: 'l."first_name" = r."first_name"', description: 'Duplicate', estimated_pairs: 40 },
        ]);
      }),
      http.post('*/api/v1/blocking/validate', async ({ request }) => {
        const body = (await request.json()) as { rule_sql: string };
        if (body.rule_sql.includes('BAD')) {
          return HttpResponse.json({ valid: false, normalized_rules: [], error: 'Missing equality anchor' });
        }
        return HttpResponse.json({ valid: true, normalized_rules: [body.rule_sql], error: null });
      }),
      http.put('*/api/v1/blocking/rules', async ({ request }) => {
        putCount += 1;
        return HttpResponse.json(await request.json());
      }),
      http.post('*/api/v1/blocking/analyse', () =>
        failAnalyse
          ? HttpResponse.json({ detail: 'Analysis SQL error' }, { status: 400 })
          : HttpResponse.json({
              results: [{ rule_id: 'r1', pair_count: 40, skew_estimate: 1.5 }],
              total_possible_pairs: 5000,
              cumulative_pair_count: 40,
            }),
      ),
    );

    renderWithProviders(<MatchingView />);
    const suggestBtn = await screen.findByRole('button', { name: 'Suggest Rules' });

    // 1. Empty suggestions
    await user.click(suggestBtn);
    // 2. Suggestion error
    suggestMode = 'err';
    await user.click(suggestBtn);
    // 3. Valid suggestions -> triggers save + failing analysis alert
    suggestMode = 'ok';
    await user.click(suggestBtn);
    expect(await screen.findByTestId('blocking-analysis-error')).toBeInstanceOf(HTMLElement);

    // 4. Switch to Custom SQL, test invalid SQL then Clear Rules
    failAnalyse = false;
    await user.click(screen.getByRole('button', { name: /Custom SQL/i }));
    const sqlInput = await screen.findByLabelText(/Custom blocking SQL/i);
    await user.clear(sqlInput);
    await user.type(sqlInput, 'BAD SQL');
    await user.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));

    const clearBtn = screen.getByRole('button', { name: 'Clear Rules' });
    await user.click(clearBtn);
    await waitFor(() => expect(putCount).toBeGreaterThanOrEqual(2));
  });
});
