// @vitest-environment node
import { describe, expect, it } from 'vitest';
import {
  buildBranchConflictPredicateSql,
  buildBranchNumberExtractSql,
  buildPresetComparisonLevels,
  buildQuickComparisonLevel,
  buildSimhashHammingSql,
  COMPARISON_PRESET_OPTIONS,
  inferPresetForColumn,
  ORG_SIMHASH_BRANCH_SCOPE_NOTE,
} from './comparisonLevelBuilders';
import { getComparisonTemplateScopeNote, ORG_SIMHASH_BRANCH_TEMPLATE_ID } from './comparisonConstants';
import { ensureValidLevelEnvelope } from './comparisonLevelEnvelope';

describe('org_simhash_branch opt-in preset and SQL builders', () => {
  it('exposes org_simhash_branch option with explicit multi-token org-only scope wording', () => {
    const opt = COMPARISON_PRESET_OPTIONS.find((o) => o.value === 'org_simhash_branch');
    expect(opt).toBeDefined();
    expect(opt?.label.toLowerCase()).toContain('multi-token org/company names only');
    expect(ORG_SIMHASH_BRANCH_SCOPE_NOTE).toContain('Multi-token org/company names only');
    expect(ORG_SIMHASH_BRANCH_SCOPE_NOTE).toContain('do not use for person names or short prefix memos');
  });

  it('never selects org_simhash_branch by default in inferPresetForColumn', () => {
    for (const col of ['person_name', 'first_name', 'surname', 'free_text', 'memo', 'company_name', 'org_name']) {
      expect(inferPresetForColumn(col)).not.toBe('org_simhash_branch');
    }
    expect(inferPresetForColumn('person_name')).toBe('name_phonetic');
    expect(inferPresetForColumn('free_text')).toBe('jaro_winkler');
  });

  it('builds 7-level S2_br + branch-conflict cascade and preserves it through ensureValidLevelEnvelope', () => {
    const levels = buildPresetComparisonLevels('org_simhash_branch', 'company_name');
    expect(levels).toHaveLength(7);
    expect(levels[0]?.isSentinelHoisted).toBe(true);
    expect(levels[0]?.sqlCondition).toContain('"company_name_s2br_l" IS NULL');
    expect(levels[1]?.label).toBe('Branch number conflict');
    expect(levels[1]?.sqlCondition).toBe(buildBranchConflictPredicateSql('company_name'));
    expect(levels[1]?.matchWeight).toBeLessThan(0);
    expect(levels[2]?.sqlCondition).toBe('"company_name_l" = "company_name_r"');
    expect(levels[2]?.tfAdjustment).toBe(true);
    expect(levels[2]?.tfAdjustmentColumn).toBe('company_name');
    expect(levels[3]?.sqlCondition).toBe(`${buildSimhashHammingSql('company_name_s2br')} <= 16`);
    expect(levels[4]?.sqlCondition).toBe(`${buildSimhashHammingSql('company_name_s2br')} <= 28`);
    expect(levels[5]?.sqlCondition).toBe(`${buildSimhashHammingSql('company_name_s2br')} <= 38`);
    expect(levels[6]?.isTerminalElse).toBe(true);
    expect(levels[6]?.sqlCondition).toBe('ELSE');

    const normalized = ensureValidLevelEnvelope('company_name', levels);
    expect(normalized.map((l) => l.sqlCondition)).toEqual(levels.map((l) => l.sqlCondition));
    expect(normalized[2]?.tfAdjustment).toBe(true);
  });

  it('supports explicit _s2br partner column and already-suffixed signature columns', () => {
    const withPartner = buildPresetComparisonLevels('org_simhash_branch', 'org_name', 'custom_org_s2br');
    expect(withPartner[0]?.sqlCondition).toContain('"custom_org_s2br_l" IS NULL');
    expect(withPartner[3]?.sqlCondition).toContain('struct_extract("custom_org_s2br_l", \'lo\')');

    const alreadySuffixed = buildPresetComparisonLevels('org_simhash_branch', 'org_name_s2br');
    expect(alreadySuffixed[0]?.sqlCondition).toContain('"org_name_s2br_l" IS NULL');
    expect(alreadySuffixed[0]?.sqlCondition).not.toContain('_s2br_s2br');

    const nonS2brPartner = buildPresetComparisonLevels('org_simhash_branch', 'org_name', 'postcode');
    expect(nonS2brPartner[0]?.sqlCondition).toContain('"org_name_s2br_l" IS NULL');
    expect(nonS2brPartner[0]?.sqlCondition).not.toContain('postcode');

    expect(buildBranchNumberExtractSql('"company_name_l"')).toContain("regexp_replace(regexp_extract(");
  });

  it('returns template scope note only for org_simhash_branch_template', () => {
    const templates = [
      { id: 'person_template', name: 'Person', description: 'Person desc', columns: [], comparisons: [] },
      {
        id: ORG_SIMHASH_BRANCH_TEMPLATE_ID,
        name: 'Org S2_br',
        description: '  Custom org scope note  ',
        columns: [],
        comparisons: [],
      },
    ];
    expect(getComparisonTemplateScopeNote(null, templates)).toBeNull();
    expect(getComparisonTemplateScopeNote('person_template', templates)).toBeNull();
    expect(getComparisonTemplateScopeNote(ORG_SIMHASH_BRANCH_TEMPLATE_ID, templates)).toBe('Custom org scope note');
    expect(getComparisonTemplateScopeNote(ORG_SIMHASH_BRANCH_TEMPLATE_ID, [])).toBe(ORG_SIMHASH_BRANCH_SCOPE_NOTE);
    expect(
      getComparisonTemplateScopeNote(ORG_SIMHASH_BRANCH_TEMPLATE_ID, [
        { id: ORG_SIMHASH_BRANCH_TEMPLATE_ID, name: 'Blank', description: '   ', columns: [], comparisons: [] },
      ]),
    ).toBe(ORG_SIMHASH_BRANCH_SCOPE_NOTE);
    expect(
      getComparisonTemplateScopeNote(ORG_SIMHASH_BRANCH_TEMPLATE_ID, [
        {
          id: ORG_SIMHASH_BRANCH_TEMPLATE_ID,
          name: 'Undef',
          description: undefined as unknown as string,
          columns: [],
          comparisons: [],
        },
      ]),
    ).toBe(ORG_SIMHASH_BRANCH_SCOPE_NOTE);
  });

  it('escapes double-quote characters in column identifiers exactly once across all presets (F-002)', () => {
    const col = 'org"name';
    const other = 'alt"name';
    const presets = [
      'exact',
      'levenshtein',
      'damerau_levenshtein',
      'dob',
      'forename_surname',
      'name_phonetic',
      'name',
      'jaro_winkler',
      'email',
      'array_intersect',
      'org_simhash_branch',
    ] as const;

    for (const preset of presets) {
      const levels = buildPresetComparisonLevels(preset, col, other);
      const sqls = levels.map((l) => l.sqlCondition);
      for (const sql of sqls) {
        expect(sql).not.toContain('""""');
      }
      expect(sqls.some((sql) => sql.includes('"org""name_l"'))).toBe(true);
    }

    const dobPreset = buildPresetComparisonLevels('dob', col);
    expect(dobPreset[2]?.sqlCondition).toContain('TRY_CAST("org""name_l" AS DATE)');
  });
});

describe('fuse_double_metaphone quick level SQL', () => {
  it('emits fuse_double_metaphone for dmetaphone quick level and name_phonetic preset', () => {
    const col = 'org"name';
    const namePhonetic = buildPresetComparisonLevels('name_phonetic', col);
    expect(namePhonetic[0]?.sqlCondition).toContain('jaro_winkler_similarity("org""name_l", "org""name_r") = -100');
    expect(namePhonetic[4]?.sqlCondition).toBe(
      'len(array_intersect(fuse_double_metaphone(CAST("org""name_l" AS VARCHAR)), ' +
        'fuse_double_metaphone(CAST("org""name_r" AS VARCHAR)))) > 0',
    );
    expect(buildQuickComparisonLevel('dmetaphone', 'first_name').sqlCondition).toBe(
      'len(array_intersect(fuse_double_metaphone(CAST("first_name_l" AS VARCHAR)), ' +
        'fuse_double_metaphone(CAST("first_name_r" AS VARCHAR)))) > 0',
    );
  });
});
