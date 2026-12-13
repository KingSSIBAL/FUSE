// @vitest-environment node
import { describe, expect, it } from 'vitest';
import {
  buildLibraryComparisonLevel,
  buildPresetComparisonLevels,
  buildQuickComparisonLevel,
  buildSentinelNullSql,
  calcBayesWeight,
  clampProb,
  inferPresetForColumn,
  isNonStringColumnType,
  isValidProb,
  mkLevel,
  type ComparisonPresetType,
  type QuickLevelKind,
} from './comparisonLevelBuilders';
import {
  computeUpdatedComparisons,
  ensureValidLevelEnvelope,
  inferTfColumnFromSql,
  isExactComparisonLevel,
  mapRawLevel,
} from './comparisonLevelEnvelope';

describe('comparisonLevelBuilders: predicates, sentinels, presets & library levels', () => {
  it('validates column types, probabilities, Bayes weights, and sentinel SQL', () => {
    expect(isNonStringColumnType(undefined)).toBe(false);
    expect(isNonStringColumnType('')).toBe(false);
    expect(isNonStringColumnType('VARCHAR')).toBe(false);
    expect(isNonStringColumnType('INT[]')).toBe(false);
    expect(isNonStringColumnType('BIGINT')).toBe(true);
    expect(isNonStringColumnType('DATE')).toBe(true);
    expect(isNonStringColumnType('DECIMAL(10,2)')).toBe(true);

    expect(isValidProb(0.5)).toBe(true);
    expect(isValidProb(0)).toBe(false);
    expect(isValidProb(1)).toBe(false);
    expect(isValidProb(Number.NaN)).toBe(false);
    expect(isValidProb('0.5')).toBe(false);
    expect(clampProb(0)).toBeCloseTo(1e-6);
    expect(clampProb(1)).toBeCloseTo(1 - 1e-6);
    expect(calcBayesWeight(0.8, 0.2)).toBeCloseTo(2, 5);
    expect(calcBayesWeight(0, 0.5)).toBe(0);

    expect(buildSentinelNullSql('lat', undefined, false, 'lon')).toContain('"lon_l" IS NULL');
    expect(buildSentinelNullSql('col', undefined, false, 'col')).toBe('"col_l" IS NULL OR "col_r" IS NULL');
    expect(buildSentinelNullSql('col', 'jaccard', true)).toContain('length(CAST("col_l" AS VARCHAR)) = 0');
    expect(buildSentinelNullSql('col', 'jaro_winkler_similarity', true)).toContain('= -100');
  });

  it('builds quick levels, all presets, inferred presets, and all library comparison levels', () => {
    const kinds: QuickLevelKind[] = ['exact', 'jaro_winkler', 'levenshtein', 'dmetaphone', 'columns_reversed', 'date_diff'];
    for (const kind of kinds) {
      expect(buildQuickComparisonLevel(kind, 'a', 'b', 'INTEGER').sqlCondition.length).toBeGreaterThan(0);
      expect(buildQuickComparisonLevel(kind, 'a', 'a', 'VARCHAR').sqlCondition.length).toBeGreaterThan(0);
    }

    const presets: ComparisonPresetType[] = [
      'exact',
      'levenshtein',
      'damerau_levenshtein',
      'dob',
      'array_intersect',
      'forename_surname',
      'name_phonetic',
      'name',
      'jaro_winkler',
      'email',
    ];
    for (const p of presets) {
      const lvls = buildPresetComparisonLevels(p, 'col_a', 'col_b', 'DATE');
      expect(lvls.length).toBeGreaterThanOrEqual(3);
      expect(lvls[0]?.isSentinelHoisted).toBe(true);
      expect(lvls[lvls.length - 1]?.isTerminalElse).toBe(true);
    }
    expect(buildPresetComparisonLevels('dob', 'dob', undefined, 'VARCHAR')[0]?.sqlCondition).toContain('TRY_CAST');
    expect(inferPresetForColumn('birth_date')).toBe('dob');
    expect(inferPresetForColumn('email_addr')).toBe('email');
    expect(inferPresetForColumn('surname')).toBe('name_phonetic');
    expect(inferPresetForColumn('postcode')).toBe('jaro_winkler');

    for (const libName of [
      'ExactMatchLevel',
      'LiteralMatchLevel',
      'JaroWinklerLevel',
      'JaroLevel',
      'LevenshteinLevel',
      'PairwiseStringDistanceFunctionLevel',
      'DamerauLevenshteinLevel',
      'JaccardLevel',
      'ColumnsReversedLevel',
      'ArrayIntersectLevel',
      'ArraySubsetLevel',
      'AbsoluteDateDifferenceLevel',
      'AbsoluteTimeDifferenceLevel',
      'AbsoluteDifferenceLevel',
      'DistanceFunctionLevel',
      'PercentageDifferenceLevel',
      'DistanceInKMLevel',
      'UnknownCustomLevel',
    ]) {
      const item = buildLibraryComparisonLevel(libName, 'lat', 'lon', 'DOUBLE');
      expect(item.sqlCondition.length).toBeGreaterThan(0);
    }
    expect(() => buildLibraryComparisonLevel('DistanceInKMLevel', 'lat', 'lat')).toThrow(/distinct partner column/);
    expect(() => buildLibraryComparisonLevel('DistanceInKMLevel', 'lat', '  ')).toThrow(/distinct partner column/);
  });
});

describe('comparisonLevelEnvelope: mapping, TF inference, sentinel rewrite & updates', () => {
  it('maps raw levels with camelCase/snake_case fields and infers exact/TF columns', () => {
    const mapped = mapRawLevel(
      {
        sql_condition: 'l.first_name = r.first_name',
        label: 'Exact',
        m_probability: 0.9,
        u_probability: 0.05,
        match_weight: 4.17,
        tfAdjustmentColumn: 'first_name',
        disableTfExactMatchDetection: true,
        fix_m_probability: true,
        fix_u_probability: true,
        tf_adjustment_weight: 0.5,
        tf_minimum_u_value: 0.001,
      },
      0,
    );
    expect(mapped.matchWeight).toBeCloseTo(4.17);
    expect(mapped.tfAdjustment).toBe(true);
    expect(mapped.tfAdjustmentColumn).toBe('first_name');
    expect(mapped.fixMProbability).toBe(true);
    expect(mapped.fixUProbability).toBe(true);
    expect(mapped.tfAdjustmentWeight).toBe(0.5);
    expect(mapped.tfMinimumUValue).toBe(0.001);

    const elseMapped = mapRawLevel({ sql_condition: 'ELSE', m_probability: 0, u_probability: 2 }, 1);
    expect(elseMapped.isTerminalElse).toBe(true);
    expect(elseMapped.fixMProbability).toBe(false);

    expect(inferTfColumnFromSql('("first_name_l" = "first_name_r")')).toBe('first_name');
    expect(inferTfColumnFromSql('l."nick""name" = r."nick""name"')).toBe('nick"name');
    expect(inferTfColumnFromSql('"a_l" = "a_l"')).toBeUndefined();
    expect(inferTfColumnFromSql('"a_l" = "b_r"')).toBeUndefined();
    expect(inferTfColumnFromSql('ELSE')).toBeUndefined();
    expect(isExactComparisonLevel('email', 'r.email = l.email')).toBe(true);
    expect(isExactComparisonLevel('email', '"email_l" = \'foo\'')).toBe(false);
  });

  it('normalizes envelopes: hoists null, inserts exact, rewrites fuzzy/jaccard/haversine sentinels & prunes TF', () => {
    expect(ensureValidLevelEnvelope('col', [])).toEqual([]);

    const noNullNoExact = [mkLevel('Only Else', 'ELSE', { isTerminalElse: true })];
    const fixed1 = ensureValidLevelEnvelope('city', noNullNoExact);
    expect(fixed1[0]?.isSentinelHoisted).toBe(true);
    expect(fixed1[1]?.sqlCondition).toBe('"city_l" = "city_r"');
    expect(fixed1[2]?.isTerminalElse).toBe(true);

    // Null level moved from middle to index 0, string literal preserved, fuzzy sentinel rewritten with CAST.
    const fuzzyLevels = [
      mkLevel('JW', `jaro_winkler_similarity(CAST(l.zip AS VARCHAR), CAST(r.zip AS VARCHAR)) >= 0.9 AND l.tag = 'l.keep'`),
      mkLevel('Null', '"zip_l" IS NULL OR "zip_r" IS NULL', { isSentinelHoisted: true }),
      mkLevel('TF without exact', '"other_l" = "other_r"', { tfAdjustment: true }),
    ];
    const fixedFuzzy = ensureValidLevelEnvelope('zip', fuzzyLevels, 'INTEGER');
    expect(fixedFuzzy[0]?.sqlCondition).toContain('jaro_winkler_similarity(CAST("zip_l" AS VARCHAR)');
    expect(fixedFuzzy[1]?.sqlCondition).toContain("'l.keep'");
    expect(fixedFuzzy[2]?.tfAdjustment).toBe(true);
    expect(fixedFuzzy[2]?.tfAdjustmentColumn).toBe('other');

    // Jaccard sentinel + Haversine partner sentinel rewrite + TF dropped when no exact match exists.
    const jacc = ensureValidLevelEnvelope('tok', [
      mkLevel('Null', '"tok_l" IS NULL OR "tok_r" IS NULL', { isSentinelHoisted: true }),
      mkLevel('Jacc', 'jaccard("tok_l", "tok_r") >= 0.8', { tfAdjustment: true }),
      mkLevel('Else', 'ELSE', { isTerminalElse: true }),
    ]);
    expect(jacc[0]?.sqlCondition).toContain('length("tok_l") = 0');
    expect(jacc[1]?.tfAdjustment).toBe(false);

    const dist = ensureValidLevelEnvelope('lat', [
      mkLevel('Null', '"lat_l" IS NULL OR "lat_r" IS NULL', { isSentinelHoisted: true }),
      buildLibraryComparisonLevel('DistanceInKMLevel', 'lat', 'lon'),
      mkLevel('Else', 'ELSE', { isTerminalElse: true }),
    ]);
    expect(dist[0]?.sqlCondition).toContain('"lon_l" IS NULL');

    // Removing fuzzy level rewrites old -100 sentinel back to plain null check.
    const downgraded = ensureValidLevelEnvelope('name', [
      mkLevel('Null', 'levenshtein("name_l", "name_r") = -100 OR "name_l" IS NULL OR "name_r" IS NULL', {
        isSentinelHoisted: true,
      }),
      mkLevel('Exact', '"name_l" = "name_r"'),
      mkLevel('Else', 'ELSE', { isTerminalElse: true }),
    ]);
    expect(downgraded[0]?.sqlCondition).toBe('"name_l" IS NULL OR "name_r" IS NULL');
  });

  it('computes updated comparison arrays for empty, matching, and appended targets', () => {
    const lvls = buildPresetComparisonLevels('exact', 'email');
    const created = computeUpdatedComparisons([], 'email', lvls, false, 'Email desc');
    expect(created).toHaveLength(1);
    expect(created[0]?.comparison_description).toBe('Email desc');

    const updated = computeUpdatedComparisons(created, 'email', lvls, true);
    expect(updated).toHaveLength(1);
    expect(updated[0]?.comparison_description).toBe('Email desc');

    const appended = computeUpdatedComparisons(updated, 'city', buildPresetComparisonLevels('exact', 'city'));
    expect(appended).toHaveLength(2);
    expect(appended[1]?.output_column_name).toBe('city');
  });
});

describe('comparisonLevelEnvelope: unquoted TF, null-only, haversine & TF weights', () => {
  it('covers unquoted TF inference, null-only envelope, single-col haversine, and finite TF weights', () => {
    expect(inferTfColumnFromSql('first_name_l = first_name_r')).toBe('first_name');
    expect(inferTfColumnFromSql('first_name_r = first_name_l')).toBe('first_name');

    // Only a Null level (no ELSE -> eIdx === -1 pushes exact)
    const nullOnly = ensureValidLevelEnvelope('city', [
      mkLevel('Null', '"city_l" IS NULL OR "city_r" IS NULL', { isSentinelHoisted: true }),
    ]);
    expect(nullOnly).toHaveLength(3);
    expect(nullOnly[1]?.sqlCondition).toBe('"city_l" = "city_r"');
    expect(nullOnly[2]?.sqlCondition).toBe('ELSE');

    // Haversine referencing only parent col returns undefined partner -> plain null preserved
    const selfHav = ensureValidLevelEnvelope('lat', [
      mkLevel('Null', '"lat_l" IS NULL OR "lat_r" IS NULL', { isSentinelHoisted: true }),
      mkLevel('Hav', 'asin(sqrt(sin("lat_l" - "lat_r"))) < 1'),
      mkLevel('Else', 'ELSE', { isTerminalElse: true }),
    ]);
    expect(selfHav[0]?.sqlCondition).toBe('"lat_l" IS NULL OR "lat_r" IS NULL');

    // Downgrade jaccard null back to plain null when jaccard level removed
    const downJacc = ensureValidLevelEnvelope('tok', [
      mkLevel('Null', '"tok_l" IS NULL OR "tok_r" IS NULL OR length("tok_l") = 0 OR length("tok_r") = 0', {
        isSentinelHoisted: true,
      }),
      mkLevel('Exact', '"tok_l" = "tok_r"'),
      mkLevel('Else', 'ELSE', { isTerminalElse: true }),
    ]);
    expect(downJacc[0]?.sqlCondition).toBe('"tok_l" IS NULL OR "tok_r" IS NULL');

    // computeUpdatedComparisons preserves finite tf_adjustment_weight and tf_minimum_u_value
    const withTf = computeUpdatedComparisons([], 'email', [
      mkLevel('Null', '"email_l" IS NULL OR "email_r" IS NULL', { isSentinelHoisted: true }),
      {
        ...mkLevel('Exact', '"email_l" = "email_r"', { tfAdjustment: true }),
        tfAdjustmentColumn: 'email',
        tfAdjustmentWeight: 0.75,
        tfMinimumUValue: 0.002,
      },
      mkLevel('Else', 'ELSE', { isTerminalElse: true }),
    ]);
    expect(withTf[0]?.comparison_levels?.[1]?.tf_adjustment_weight).toBe(0.75);
    expect(withTf[0]?.comparison_levels?.[1]?.tf_minimum_u_value).toBe(0.002);
  });
});
