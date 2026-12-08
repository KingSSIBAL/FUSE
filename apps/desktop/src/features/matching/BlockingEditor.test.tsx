import { describe, it, expect, beforeEach } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { axe } from 'vitest-axe';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { buildProjectConfig } from '@/test/mswTyped';
import type { ComparisonConfig, MacroDefinition } from '@/api/generated/model';
import { useUIStore } from '@/state/useUIStore';
import { BlockingEditor } from './BlockingEditor';
import { detectRareTokenJwWarning, type BlockingRuleItem } from './blockingRuleSql';
import { buildPresetComparisonLevels } from './comparisonLevelBuilders';

const JW_ONLY_COMPARISONS: ComparisonConfig[] = [
  {
    output_column_name: 'org_name',
    comparison_levels: [
      {
        sql_condition:
          'jaro_winkler_similarity("org_name_l", "org_name_r") = -100 OR "org_name_l" IS NULL OR "org_name_r" IS NULL',
        label: 'Null',
        label_for_charts: 'Null',
        is_null_level: true,
      },
      {
        sql_condition: '"org_name_l" = "org_name_r"',
        label: 'Exact match',
        label_for_charts: 'Exact match',
      },
      {
        sql_condition: 'jaro_winkler_similarity("org_name_l", "org_name_r") >= 0.88',
        label: 'Jaro-Winkler >= 0.88',
        label_for_charts: 'Jaro-Winkler >= 0.88',
      },
      {
        sql_condition: 'ELSE',
        label: 'All other comparisons',
        label_for_charts: 'All other comparisons',
      },
    ],
  },
];

const B1_RULE: BlockingRuleItem = {
  id: 'blk_b1',
  sql: 'len(array_intersect(l."org_name_rare_tokens", r."org_name_rare_tokens")) >= 1',
  description: 'ArrayExplode(org_name_rare_tokens)',
  cachedPairsCount: 42,
  isEquiJoinAnchored: true,
  enabled: true,
  arraysToExplode: ['org_name_rare_tokens'],
};

function resetProject(): void {
  useUIStore.getState().resetUIStore();
  useUIStore.getState().setSelectedProject('proj_b1', {
    id: 'proj_b1',
    name: 'Org Project',
    path: 'C:/proj_b1',
    linkMode: 'dedupe_only',
    activeModelVersion: null,
    isModelApplied: false,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: false,
    hasPredictions: false,
    hasClusters: false,
    labelCount: 0,
    totalRows: 500,
  });
}

describe('detectRareTokenJwWarning', () => {
  it('warns when B1 _rare_tokens or rare_token_idf macro blocking pairs with plain Jaro-Winkler', () => {
    const wSuffix = detectRareTokenJwWarning([B1_RULE], JW_ONLY_COMPARISONS, []);
    expect(wSuffix).not.toBeNull();
    expect(wSuffix?.columns).toEqual(['org_name_rare_tokens']);
    expect(wSuffix?.message).toContain('PR-AUC');

    const macro: MacroDefinition = {
      id: 'm_b1',
      name: 'Org IDF',
      input_column: 'org_name',
      output_column: 'org_idf_keys',
      steps: [{ type: 'rare_token_idf', enabled: true }],
    };
    const customColRule: BlockingRuleItem = {
      ...B1_RULE,
      id: 'blk_macro',
      sql: 'l."org_idf_keys" = r."org_idf_keys"',
      arraysToExplode: ['org_idf_keys'],
    };
    const wMacro = detectRareTokenJwWarning([customColRule], JW_ONLY_COMPARISONS, [macro]);
    expect(wMacro?.columns).toEqual(['org_idf_keys']);

    // Custom SQL array_intersect referencing a rare-token column without explicit arraysToExplode
    const sqlOnlyRule: BlockingRuleItem = {
      id: 'blk_sql',
      sql: 'len(array_intersect(l."org_idf_keys", r."org_idf_keys")) >= 1',
      description: 'Custom array intersect',
      cachedPairsCount: 10,
      isEquiJoinAnchored: true,
      enabled: true,
    };
    expect(detectRareTokenJwWarning([sqlOnlyRule], JW_ONLY_COMPARISONS, [macro])?.columns).toEqual(['org_idf_keys']);
  });

  it('stays hidden for disabled rules, non-B1 rules, non-JW comparisons, or order-invariant comparators', () => {
    expect(detectRareTokenJwWarning([{ ...B1_RULE, enabled: false }], JW_ONLY_COMPARISONS, [])).toBeNull();
    expect(
      detectRareTokenJwWarning(
        [{ ...B1_RULE, sql: 'l."city" = r."city"', arraysToExplode: undefined }],
        JW_ONLY_COMPARISONS,
        [],
      ),
    ).toBeNull();
    expect(detectRareTokenJwWarning([B1_RULE], [], [])).toBeNull();

    // Sentinel-hoisted null level alone (no non-null JW level) must not warn
    const nullOnlyJw: ComparisonConfig[] = [
      {
        output_column_name: 'org_name',
        comparison_levels: [
          {
            sql_condition: 'jaro_winkler_similarity("org_name_l", "org_name_r") = -100 OR "org_name_l" IS NULL',
            is_null_level: true,
          },
          { sql_condition: '"org_name_l" = "org_name_r"', label: 'Exact' },
          { sql_condition: 'ELSE', label: 'Else' },
        ],
      },
    ];
    expect(detectRareTokenJwWarning([B1_RULE], nullOnlyJw, [])).toBeNull();

    const orderInvariantVariants: ComparisonConfig[] = [
      {
        output_column_name: 'org_name_s2br',
        comparison_levels: [
          {
            sql_condition: 'bit_count(xor("org_name_s2br_l".lo, "org_name_s2br_r".lo)) <= 20',
            label: 'S2_br close',
          },
        ],
      },
      {
        output_column_name: 'org_name',
        comparison_levels: [{ sql_condition: 'jaccard("org_name_l", "org_name_r") >= 0.7', label: 'Jaccard' }],
      },
      {
        output_column_name: 'org_name',
        comparison_levels: [
          { sql_condition: 'len(array_intersect("org_name_rare_tokens_l", "org_name_rare_tokens_r")) >= 1' },
        ],
      },
      {
        output_column_name: 'first_name',
        comparison_levels: [
          { sql_condition: '"first_name_l" = "surname_r" AND "surname_l" = "first_name_r"', label: 'Columns reversed' },
        ],
      },
      {
        output_column_name: 'org_name',
        comparison_description: 'Token sort comparison',
        comparison_levels: [{ sql_condition: '"org_name_l" = "org_name_r"' }],
      },
    ];
    for (const inv of orderInvariantVariants) {
      expect(detectRareTokenJwWarning([B1_RULE], [...JW_ONLY_COMPARISONS, inv], [])).toBeNull();
    }

    // Order-invariant macro output column referenced by a comparison suppresses warning
    const tokenSortMacro: MacroDefinition = {
      id: 'm_ts',
      name: 'Sorted Org',
      input_column: 'org_name',
      output_column: 'org_sorted',
      steps: [{ type: 'token_sort', enabled: true }],
    };
    const macroBackedComp: ComparisonConfig = {
      output_column_name: 'org_custom',
      comparison_levels: [{ sql_condition: '"org_sorted_l" = "org_sorted_r"', label: 'Exact sorted' }],
    };
    expect(
      detectRareTokenJwWarning([B1_RULE], [...JW_ONLY_COMPARISONS, macroBackedComp], [tokenSortMacro]),
    ).toBeNull();
  });
});

describe('detectRareTokenJwWarning double_metaphone guard', () => {
  it('still warns when name_phonetic preset or _dmeta array_intersect is paired with B1 rare-token blocking', () => {
    const phoneticLevels = buildPresetComparisonLevels('name_phonetic', 'company_name');
    const namePhoneticComp: ComparisonConfig = {
      output_column_name: 'company_name',
      comparison_levels: phoneticLevels.map((l) => ({
        sql_condition: l.sqlCondition,
        label: l.label,
        label_for_charts: l.label,
        is_null_level: Boolean(l.isSentinelHoisted),
      })),
    };
    expect(detectRareTokenJwWarning([B1_RULE], [namePhoneticComp], [])?.columns).toEqual(['org_name_rare_tokens']);

    const dmetaColComp: ComparisonConfig = {
      output_column_name: 'org_name_dmeta',
      comparison_levels: [
        { sql_condition: 'len(array_intersect("org_name_dmeta_l", "org_name_dmeta_r")) >= 1', label: 'DMeta' },
      ],
    };
    expect(detectRareTokenJwWarning([B1_RULE], [...JW_ONLY_COMPARISONS, dmetaColComp], [])).not.toBeNull();

    const dmetaMacro: MacroDefinition = {
      id: 'm_dm',
      name: 'Phonetic Key',
      input_column: 'org_name',
      output_column: 'org_phon',
      steps: [{ type: 'double_metaphone', enabled: true }],
    };
    const customDmetaComp: ComparisonConfig = {
      output_column_name: 'org_phon',
      comparison_levels: [
        { sql_condition: 'len(array_intersect("org_phon_l", "org_phon_r")) >= 1', label: 'Phonetic' },
      ],
    };
    expect(
      detectRareTokenJwWarning([B1_RULE], [...JW_ONLY_COMPARISONS, customDmetaComp], [dmetaMacro]),
    ).not.toBeNull();
  });
});

function mockBlockingProject(opts: {
  columns: string[];
  comparisons: ComparisonConfig[];
  macros?: MacroDefinition[];
  rules: Array<{
    id: string;
    rule_sql: string;
    description: string;
    enabled: boolean;
    is_equi_join_anchored: boolean;
    arrays_to_explode?: string[];
    cached_pairs_count: number;
  }>;
}): void {
  server.use(
    http.get('*/api/v1/tables', () => HttpResponse.json([{ name: 'norm_orgs' }])),
    http.get('*/api/v1/tables/:t/schema', () =>
      HttpResponse.json({ columns: opts.columns.map((name) => ({ name })) }),
    ),
    http.get('*/api/v1/projects/config', () =>
      HttpResponse.json(
        buildProjectConfig({
          sources: [{ name: 'orgs', columns: opts.columns }],
          comparisons: opts.comparisons,
          macros: opts.macros ?? [],
        }),
      ),
    ),
    http.get('*/api/v1/blocking/rules', () => HttpResponse.json(opts.rules)),
    http.get('*/api/v1/blocking/metablocking', () =>
      HttpResponse.json({
        enabled: false,
        method: 'wep',
        weighting_scheme: 'cbs',
        pruning_method: 'threshold',
        threshold: 0.5,
      }),
    ),
    http.post('*/api/v1/blocking/analyse', () =>
      HttpResponse.json({
        results: opts.rules.map((r) => ({ rule_id: r.id, pair_count: r.cached_pairs_count })),
        cumulative_pair_count: opts.rules.reduce((sum, r) => sum + r.cached_pairs_count, 0),
        total_possible_pairs: 124750,
      }),
    ),
    http.put('*/api/v1/blocking/rules', async ({ request }) => HttpResponse.json(await request.json())),
  );
}

describe('BlockingEditor B1 + plain Jaro-Winkler warning banner', () => {
  beforeEach(resetProject);

  it('renders an accessible alert when B1 blocking pairs with plain Jaro-Winkler and hides when disabled', async () => {
    const user = userEvent.setup();
    mockBlockingProject({
      columns: ['org_name', 'org_name_rare_tokens'],
      comparisons: JW_ONLY_COMPARISONS,
      rules: [
        {
          id: 'blk_b1',
          rule_sql: B1_RULE.sql,
          description: B1_RULE.description,
          enabled: true,
          is_equi_join_anchored: true,
          arrays_to_explode: ['org_name_rare_tokens'],
          cached_pairs_count: 42,
        },
      ],
    });

    renderWithProviders(<BlockingEditor />);
    const alert = await screen.findByTestId('blocking-rare-token-jw-warning');
    expect(alert.getAttribute('role')).toBe('alert');
    expect(alert.textContent).toContain('org_name_rare_tokens');
    expect(alert.textContent).toContain('PR-AUC');
    expect(alert.textContent).toContain('Jaro-Winkler');
    expect(await axe(alert)).toHaveNoViolations();

    await user.click(screen.getByRole('switch', { name: `Toggle rule ${B1_RULE.description}` }));
    await waitFor(() => {
      expect(screen.queryByTestId('blocking-rare-token-jw-warning')).toBeNull();
    });
  });

  it('does not render warning when an order-invariant comparator (org_simhash_128 / S2_br) is present', async () => {
    mockBlockingProject({
      columns: ['org_name', 'org_name_rare_tokens', 'org_name_s2br'],
      comparisons: [
        ...JW_ONLY_COMPARISONS,
        {
          output_column_name: 'org_name_s2br',
          comparison_levels: [
            { sql_condition: 'bit_count(xor("org_name_s2br_l".lo, "org_name_s2br_r".lo)) <= 16' },
          ],
        },
      ],
      macros: [
        {
          id: 'm_rt',
          name: 'Rare tokens',
          input_column: 'org_name',
          output_column: 'org_name_rare_tokens',
          steps: [{ type: 'rare_token_idf', enabled: true }],
        },
      ],
      rules: [
        {
          id: 'blk_b1',
          rule_sql: B1_RULE.sql,
          description: B1_RULE.description,
          enabled: true,
          is_equi_join_anchored: true,
          arrays_to_explode: ['org_name_rare_tokens'],
          cached_pairs_count: 42,
        },
      ],
    });

    renderWithProviders(<BlockingEditor />);
    await screen.findByText(B1_RULE.description);
    expect(screen.queryByTestId('blocking-rare-token-jw-warning')).toBeNull();
  });

  it('does not render warning for non-B1 blocking rules or when project config fails', async () => {
    mockBlockingProject({
      columns: ['org_name', 'city'],
      comparisons: JW_ONLY_COMPARISONS,
      rules: [
        {
          id: 'blk_city',
          rule_sql: 'l."city" = r."city"',
          description: 'Exact city',
          enabled: true,
          is_equi_join_anchored: true,
          cached_pairs_count: 25,
        },
      ],
    });

    const { unmount } = renderWithProviders(<BlockingEditor />);
    await screen.findByText('Exact city');
    expect(screen.queryByTestId('blocking-rare-token-jw-warning')).toBeNull();
    unmount();

    server.use(
      http.get('*/api/v1/projects/config', () => HttpResponse.json({ detail: 'Unavailable' }, { status: 500 })),
    );
    renderWithProviders(<BlockingEditor />);
    await screen.findByText('Exact city');
    expect(screen.queryByTestId('blocking-rare-token-jw-warning')).toBeNull();
  });
});

describe('BlockingEditor custom rare_token_idf macros & pure edge cases', () => {
  beforeEach(resetProject);

  it('detects custom-named rare_token_idf macro columns from project config', async () => {
    mockBlockingProject({
      columns: ['org_name', 'custom_rt_col'],
      comparisons: JW_ONLY_COMPARISONS,
      macros: [
        {
          id: 'm_custom_rt',
          name: 'Custom rare tokens',
          input_column: 'org_name',
          output_column: ' custom_rt_col ',
          steps: [
            { type: 'lower', enabled: true },
            { type: ' rare_token_idf ', enabled: true },
          ],
        },
        {
          id: 'm_disabled_rt',
          name: 'Disabled rare tokens',
          input_column: 'org_name',
          output_column: 'disabled_rt_col',
          steps: [{ type: 'rare_token_idf', enabled: false }],
        },
      ],
      rules: [
        {
          id: 'blk_custom_rt',
          rule_sql: 'l."custom_rt_col" = r."custom_rt_col"',
          description: 'Custom rare-token rule',
          enabled: true,
          is_equi_join_anchored: true,
          arrays_to_explode: ['custom_rt_col'],
          cached_pairs_count: 15,
        },
      ],
    });

    renderWithProviders(<BlockingEditor />);
    const alert = await screen.findByTestId('blocking-rare-token-jw-warning');
    expect(alert.textContent).toContain('custom_rt_col');
  });
});

describe('detectRareTokenJwWarning macro and order-invariant edge cases', () => {
  it('handles multi-step/disabled macros, order-invariant cols, and non-dmeta array_intersect', () => {
    const macros = [
      {
        id: 'm1',
        name: 'custom_rt',
        input_column: 'org_name',
        output_column: ' custom_rt ',
        steps: [
          { type: 'lower', enabled: true },
          { type: ' rare_token_idf ', enabled: true },
        ],
      },
      {
        id: 'm2',
        name: 'disabled_rt',
        input_column: 'org_name',
        output_column: 'disabled_rt',
        steps: [{ type: 'rare_token_idf', enabled: false }],
      },
      {
        id: 'm3',
        name: 'my_sig',
        input_column: 'org_name',
        output_column: ' my_sig ',
        steps: [{ type: ' org_simhash_128 ', enabled: true }],
      },
      {
        id: 'm4',
        name: 'phon_key',
        input_column: 'org_name',
        output_column: 'phon_key',
        steps: [{ type: 'double_metaphone', enabled: true }],
      },
    ];
    const mkRule = (
      id: string,
      sql: string,
      arraysToExplode?: string[],
    ): BlockingRuleItem => ({
      id,
      sql,
      description: id,
      enabled: true,
      isEquiJoinAnchored: true,
      cachedPairsCount: 0,
      ...(arraysToExplode ? { arraysToExplode } : {}),
    });
    expect(detectRareTokenJwWarning([mkRule('r1', 'l."city" = r."city"', ['city'])], JW_ONLY_COMPARISONS, macros)).toBeNull();
    expect(
      detectRareTokenJwWarning([mkRule('r2', 'l."disabled_rt" = r."disabled_rt"')], JW_ONLY_COMPARISONS, macros),
    ).toBeNull();
    expect(
      detectRareTokenJwWarning(
        [mkRule('r3', 'l."custom_rt" = r."custom_rt"', [' custom_rt ', 'CUSTOM_RT'])],
        JW_ONLY_COMPARISONS,
        macros,
      )?.columns,
    ).toEqual(['custom_rt']);
    expect(
      detectRareTokenJwWarning(
        [mkRule('r4', 'l."custom_rt" = r."custom_rt"', ['custom_rt'])],
        [
          ...JW_ONLY_COMPARISONS,
          { output_column_name: ' My_Sig ', comparison_levels: [{ sql_condition: '"x_l" = "x_r"' }] },
        ],
        macros,
      ),
    ).toBeNull();
    expect(
      detectRareTokenJwWarning(
        [mkRule('r5', 'len(array_intersect(l."org_name_rare_tokens", r."org_name_rare_tokens")) > 0')],
        [
          ...JW_ONLY_COMPARISONS,
          {
            output_column_name: 'plain_col',
            comparison_levels: [{ sql_condition: 'jaccard("a_l", "a_r") >= 0.6' }],
          },
        ],
        [],
      ),
    ).toBeNull();
    expect(
      detectRareTokenJwWarning(
        [mkRule('r6', 'len(array_intersect(l."org_name_rare_tokens", r."org_name_rare_tokens")) > 0')],
        [
          ...JW_ONLY_COMPARISONS,
          {
            output_column_name: 'plain_col',
            comparison_levels: [{ sql_condition: '"a_l" = "a_r"', label_for_charts: 'token_sort match' }],
          },
        ],
        [],
      ),
    ).toBeNull();
    // Non-dmeta array_intersect suppresses warning even when another column has a dmeta macro
    expect(
      detectRareTokenJwWarning(
        [mkRule('r7', 'len(array_intersect(l."org_name_rare_tokens", r."org_name_rare_tokens")) > 0')],
        [
          ...JW_ONLY_COMPARISONS,
          {
            output_column_name: 'other_tokens',
            comparison_levels: [{ sql_condition: 'len(array_intersect("other_tokens_l", "other_tokens_r")) > 0' }],
          },
        ],
        macros,
      ),
    ).toBeNull();
  });
});
