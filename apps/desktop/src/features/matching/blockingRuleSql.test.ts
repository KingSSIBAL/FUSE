// @vitest-environment node
import { describe, expect, it } from 'vitest';
import type { RuleGroupType } from 'react-querybuilder';
import {
  branchReferencesColumn,
  buildBlockingClause,
  detectRareTokenJwWarning,
  escapeSqlIdentifier,
  isChartSpecRecord,
  mapRawBlockingRules,
  queryToBlockingSql,
  sanitizeRuleFields,
  type BlockingPattern,
} from './blockingRuleSql';

describe('blockingRuleSql pure SQL builders & mappers', () => {
  it('checks chart spec records, escapes identifiers, matches columns, and builds all blocking patterns', () => {
    expect(isChartSpecRecord({ mark: 'bar' })).toBe(true);
    expect(isChartSpecRecord(null)).toBe(false);
    expect(isChartSpecRecord([])).toBe(false);

    expect(escapeSqlIdentifier('  "col"\0  ')).toBe('""col""');
    expect(escapeSqlIdentifier('   ', 'fallback_col')).toBe('fallback_col');

    expect(branchReferencesColumn('l."email" = r."email"', 'email')).toBe(true);
    expect(branchReferencesColumn('l.dob = r.dob', 'email')).toBe(false);

    const patterns: BlockingPattern[] = [
      'exact',
      'prefix3',
      'prefix1',
      'year',
      'dmetaphone',
      'soundex',
      'token_sort',
      'array_intersect',
      'swapped',
    ];
    for (const op of patterns) {
      const built = buildBlockingClause('first_name', op, 'surname');
      expect(built.sql.length).toBeGreaterThan(0);
      expect(built.label.length).toBeGreaterThan(0);
    }
    expect(buildBlockingClause('first_name', 'swapped', 'first_name').sql).toContain('r."first_name"');
    expect(buildBlockingClause('first_name', 'dmetaphone').sql).toBe(
      'fuse_double_metaphone(CAST(l."first_name" AS VARCHAR))[1] = ' +
        'fuse_double_metaphone(CAST(r."first_name" AS VARCHAR))[1]',
    );
  });

  it('compiles nested RuleGroupType queries, sanitizes fields, and maps raw blocking rules', () => {
    const emptyGroup: RuleGroupType = { combinator: 'and', rules: [] };
    const emptyCompiled = queryToBlockingSql(emptyGroup, []);
    expect(emptyCompiled.sql).toBe('l."first_name" = r."first_name"');
    expect(emptyCompiled.arraysToExplode).toEqual([]);

    const nestedGroup: RuleGroupType = {
      combinator: 'or',
      rules: [
        { field: 'tags', operator: 'array_intersect', value: '' },
        {
          combinator: 'and',
          rules: [
            { field: 'first_name', operator: 'swapped', value: 'surname' },
            { field: '', operator: '', value: '' },
          ],
        },
      ],
    };
    const compiled = queryToBlockingSql(nestedGroup, ['first_name', 'surname', 'tags']);
    expect(compiled.sql).toContain(' OR (');
    expect(compiled.description).toContain(' OR ');
    expect(compiled.arraysToExplode).toEqual(['tags']);

    const sanitized = sanitizeRuleFields(
      [
        { field: 'valid_col', operator: 'exact', value: '' },
        { field: 'stale_col', operator: 'exact', value: '' },
        {
          combinator: 'and',
          rules: [{ field: 'nested_stale', operator: 'exact', value: '' }],
        },
        {
          combinator: 'and',
          rules: [{ field: 'valid_col', operator: 'exact', value: '' }],
        },
      ],
      ['valid_col'],
      'valid_col',
    );
    expect(sanitized.changed).toBe(true);
    expect((sanitized.rules[1] as { field: string }).field).toBe('valid_col');

    const unchanged = sanitizeRuleFields([{ field: 'valid_col', operator: 'exact', value: '' }], ['valid_col'], 'valid_col');
    expect(unchanged.changed).toBe(false);

    const mapped = mapRawBlockingRules([
      {
        id: 'r1',
        rule_sql: '  l.a = r.a  ',
        cached_pairs_count: 42,
        description: 'Desc',
        is_equi_join_anchored: true,
        enabled: false,
        arrays_to_explode: ['tags', 123],
      },
      {
        sql: 'l.b = r.b',
        is_equi_join_anchored: false,
      },
      {
        rule_sql: 123,
      },
    ]);
    expect(mapped[0]).toMatchObject({
      id: 'r1',
      sql: 'l.a = r.a',
      cachedPairsCount: 42,
      description: 'Desc',
      isEquiJoinAnchored: true,
      enabled: false,
      arraysToExplode: ['tags'],
    });
    expect(mapped[1]).toMatchObject({ id: 'blk_1', isEquiJoinAnchored: false, enabled: true });
    expect(mapped[2]).toMatchObject({ id: 'blk_2', sql: '', isEquiJoinAnchored: false });
  });
});

describe('blockingRuleSql SQL-escaped double-quoted identifier matching (F-024)', () => {
  it('matches SQL-escaped double-quoted identifiers in branchReferencesColumn and sqlReferencesAnyColumn (F-024)', () => {
    const quotedCol = 'user"id';
    const clause = buildBlockingClause(quotedCol, 'array_intersect').sql;
    expect(clause).toBe('len(array_intersect(l."user""id", r."user""id")) >= 1');
    expect(branchReferencesColumn(clause, quotedCol)).toBe(true);
    expect(branchReferencesColumn('"user""id" = "other"', quotedCol)).toBe(true);
    expect(branchReferencesColumn('l."other""id" = r."other""id"', quotedCol)).toBe(false);

    const rules = [
      {
        id: 'r_rare',
        sql: 'len(array_intersect(l."org""x_rare_tokens", r."org""x_rare_tokens")) >= 1',
        description: 'Rare tokens',
        cachedPairsCount: 10,
        isEquiJoinAnchored: true,
        enabled: true,
      },
    ];
    const macros = [
      {
        id: 'm1',
        name: 'Org Sort',
        input_column: 'org_name',
        output_column: 'org"sig',
        steps: [{ type: 'token_sort', enabled: true }],
      },
      {
        id: 'm2',
        name: 'Org Dmeta',
        input_column: 'org_name',
        output_column: 'org"dmeta',
        steps: [{ type: 'double_metaphone', enabled: true }],
      },
    ];

    // Order-invariant macro output column with double quote in comparison level suppresses warning
    const resolvedComparisons = [
      {
        output_column_name: 'org_cmp',
        comparison_levels: [
          { sql_condition: 'jaro_winkler_similarity("org_name_l", "org_name_r") >= 0.9', label: 'JW' },
          { sql_condition: '"org""sig_l" = "org""sig_r"', label: 'Sorted exact' },
        ],
      },
    ];
    expect(detectRareTokenJwWarning(rules, resolvedComparisons, macros)).toBeNull();

    // Double-metaphone array_intersect column with double quote is NOT treated as order-invariant
    const dmetaComparisons = [
      {
        output_column_name: 'org_cmp',
        comparison_levels: [
          { sql_condition: 'jaro_winkler_similarity("org_name_l", "org_name_r") >= 0.9', label: 'JW' },
          { sql_condition: 'len(array_intersect("org""dmeta_l", "org""dmeta_r")) >= 1', label: 'Phonetic' },
        ],
      },
    ];
    const warn = detectRareTokenJwWarning(rules, dmetaComparisons, macros);
    expect(warn?.columns).toEqual(['org"x_rare_tokens']);

    const fuseDmetaComparisons = [
      {
        output_column_name: 'org_cmp',
        comparison_levels: [
          { sql_condition: 'jaro_winkler_similarity("org_name_l", "org_name_r") >= 0.9', label: 'JW' },
          {
            sql_condition:
              'len(array_intersect(fuse_double_metaphone(CAST("org_name_l" AS VARCHAR)), ' +
              'fuse_double_metaphone(CAST("org_name_r" AS VARCHAR)))) > 0',
            label: 'Double Metaphone',
          },
        ],
      },
    ];
    expect(detectRareTokenJwWarning(rules, fuseDmetaComparisons, macros)?.columns).toEqual(['org"x_rare_tokens']);
  });
});
