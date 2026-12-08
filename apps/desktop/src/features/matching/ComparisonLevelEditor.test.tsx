import { useState } from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { screen, waitFor, fireEvent, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { renderWithMantine as render } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';

const h = vi.hoisted(() => {
  const get = vi.fn();
  const post = vi.fn();
  const put = vi.fn().mockResolvedValue([]);
  return {
    cols: [] as string[],
    get,
    post,
    put,
    client: {
      get,
      post,
      put,
      requestRaw: async (url: string, opts?: RequestInit) => {
        const method = (opts?.method ?? 'GET').toUpperCase();
        const body: unknown = typeof opts?.body === 'string' ? JSON.parse(opts.body) : undefined;
        const data: unknown =
          method === 'POST' ? await post(url, body) : method === 'PUT' ? await put(url, body) : await get(url);
        return { data, status: 200, headers: new Headers() };
      },
    },
  };
});

vi.mock('@/context/EngineContext', () => ({ useEngine: () => ({ client: h.client }) }));
vi.mock('@/lib/columnUtils', async (orig) => ({
  ...(await orig<typeof import('@/lib/columnUtils')>()),
  useProjectColumns: () => h.cols,
}));
vi.mock('./ComparisonLevelEditor', async (orig) => {
  const actual = await orig<typeof import('./ComparisonLevelEditor')>();
  return {
    ...actual,
    ComparisonLevelEditor: ({
      columnType,
      levels,
    }: {
      columnType?: string;
      levels: ComparisonLevelItem[];
      onLevelsChange: (next: ComparisonLevelItem[]) => void;
    }) => (
      <div>
        <div data-testid="level-count">{levels.length}</div>
        <div data-testid="column-type">{columnType ?? ''}</div>
      </div>
    ),
  };
});

import { ComparisonBuilder } from './ComparisonBuilder';
import {
  buildPresetComparisonLevels,
  buildQuickComparisonLevel,
  ensureValidLevelEnvelope,
  mapRawLevel,
  type ComparisonLevelItem,
} from './ComparisonLevelEditor';

const lvl = (sql: string, extra: Record<string, unknown> = {}): ComparisonLevelItem =>
  mapRawLevel({ sql_condition: sql, label_for_charts: sql, ...extra }, 0);

function resetComparisonMocks(): void {
  useUIStore.getState().resetUIStore();
  h.get.mockReset();
  h.post.mockReset();
  h.put.mockReset().mockResolvedValue([]);
}

describe('ensureValidLevelEnvelope invariants', () => {
  it('collapses multiple ELSE levels into one trailing ELSE and adds trailing ELSE when missing', () => {
    const collapsed = ensureValidLevelEnvelope('first_name', [
      lvl('"first_name_l" IS NULL OR "first_name_r" IS NULL', { is_null_level: true }),
      lvl('ELSE'),
      lvl('"first_name_l" = "first_name_r"'),
      lvl('ELSE'),
    ]);
    expect(collapsed.filter((l) => l.sqlCondition === 'ELSE')).toHaveLength(1);
    expect(collapsed[collapsed.length - 1]?.sqlCondition).toBe('ELSE');

    const added = ensureValidLevelEnvelope('first_name', [
      lvl('"first_name_l" IS NULL OR "first_name_r" IS NULL', { is_null_level: true }),
      lvl('"first_name_l" = "first_name_r"'),
    ]);
    expect(added[added.length - 1]?.sqlCondition).toBe('ELSE');
    expect(added.filter((l) => l.sqlCondition === 'ELSE')).toHaveLength(1);
  });

  it('preserves CAST-wrapped, array, date, and 2-column sentinel null levels', () => {
    const castNull =
      'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) = -100 OR ' +
      '"dob_l" IS NULL OR "dob_r" IS NULL OR TRIM(CAST("dob_l" AS VARCHAR)) = \'\'';
    const dlLvl = 'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) <= 1';
    const kept = ensureValidLevelEnvelope('dob', [
      lvl(castNull, { is_null_level: true }),
      lvl('"dob_l" = "dob_r"'),
      lvl(dlLvl),
      lvl('ELSE'),
    ]);
    expect(kept[0]?.sqlCondition).toBe(castNull);

    const switched = ensureValidLevelEnvelope('dob', [
      lvl(castNull, { is_null_level: true }),
      lvl('jaro_winkler_similarity("dob_l", "dob_r") >= 0.90'),
      lvl('ELSE'),
    ]);
    expect(switched[0]?.sqlCondition).toBe(
      'jaro_winkler_similarity("dob_l", "dob_r") = -100 OR "dob_l" IS NULL OR "dob_r" IS NULL',
    );

    const cleared = ensureValidLevelEnvelope('dob', [
      lvl(castNull, { is_null_level: true }),
      lvl('"dob_l" = "dob_r"'),
      lvl('ELSE'),
    ]);
    expect(cleared[0]?.sqlCondition).toBe('"dob_l" IS NULL OR "dob_r" IS NULL');

    const arrayNull =
      'list_min(list_transform(list_zip("tokens_l", "tokens_r"), pair -> jaro_similarity(pair[1], pair[2]))) IS NULL';
    const dobNull = 'try_strptime("dob_l", \'%Y-%m-%d\') IS NULL OR try_strptime("dob_r", \'%Y-%m-%d\') IS NULL';
    const fnSnNull = '("first_name_l" IS NULL OR "first_name_r" IS NULL) AND ("surname_l" IS NULL OR "surname_r" IS NULL)';
    expect(
      ensureValidLevelEnvelope('tokens', [
        lvl(arrayNull, { is_null_level: true }),
        lvl('list_max(list_transform(list_zip("tokens_l", "tokens_r"), pair -> jaro_similarity(pair[1], pair[2]))) >= 0.9'),
        lvl('ELSE'),
      ])[0]?.sqlCondition,
    ).toBe(arrayNull);
    expect(
      ensureValidLevelEnvelope('dob', [
        lvl(dobNull, { is_null_level: true }),
        lvl('levenshtein("dob_l", "dob_r") <= 1'),
        lvl('ELSE'),
      ])[0]?.sqlCondition,
    ).toBe(dobNull);
    expect(
      ensureValidLevelEnvelope('first_name_surname', [
        lvl(fnSnNull, { is_null_level: true }),
        lvl('jaro_winkler_similarity("first_name_l", "first_name_r") >= 0.9'),
        lvl('ELSE'),
      ])[0]?.sqlCondition,
    ).toBe(fnSnNull);
  });
});

describe('ComparisonLevelEditor probability drafts & non-string CAST generation', () => {
  beforeEach(resetComparisonMocks);

  it('edits m/u probabilities and preserves tfAdjustmentColumn, disableTfExactMatchDetection, and description', async () => {
    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const RealEditor = actual.ComparisonLevelEditor;
    const initialLevels = [
      actual.mapRawLevel(
        { sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL', label_for_charts: 'Null', is_null_level: true },
        0,
      ),
      actual.mapRawLevel(
        {
          sql_condition: 'jaro_winkler_similarity("surname_l", "surname_r") >= 0.92',
          label_for_charts: 'Surname JW',
          tf_adjustment_column: 'surname',
          disable_tf_exact_match_detection: true,
          m_probability: 0.85,
          u_probability: 0.05,
        },
        1,
      ),
      actual.mapRawLevel({ sql_condition: 'ELSE', label_for_charts: 'Else', m_probability: 0.1, u_probability: 0.9 }, 2),
    ];
    const onLevelsChange = vi.fn();
    function Harness(): React.JSX.Element {
      const [lvls, setLvls] = useState(initialLevels);
      return (
        <RealEditor
          selectedCol="first_name_surname"
          partnerCol="surname"
          preset="forename_surname"
          onPresetChange={vi.fn()}
          levels={lvls}
          onLevelsChange={(next) => {
            setLvls(next);
            onLevelsChange(next);
          }}
        />
      );
    }

    const { container } = render(<Harness />);
    expect(await axe(container)).toHaveNoViolations();
    expect(screen.getByRole('group', { name: 'Comparison levels for first_name_surname' })).toBeInstanceOf(HTMLElement);

    const mInputs = screen.getAllByLabelText('m probability') as HTMLInputElement[];
    const uInputs = screen.getAllByLabelText('u probability') as HTMLInputElement[];
    for (const draft of ['0', '0.', '0.0']) {
      fireEvent.change(uInputs[0]!, { target: { value: draft } });
      expect(uInputs[0]?.value).toBe(draft);
    }
    expect(onLevelsChange).not.toHaveBeenCalled();

    fireEvent.change(uInputs[0]!, { target: { value: '0.05' } });
    fireEvent.change(uInputs[0]!, { target: { value: '' } });
    fireEvent.change(uInputs[0]!, { target: { value: '0.' } });
    fireEvent.blur(uInputs[0]!);
    expect(uInputs[0]?.value).toBe('');

    fireEvent.change(mInputs[0]!, { target: { value: '0.9' } });
    const updatedLevels = onLevelsChange.mock.calls[2]?.[0] as ComparisonLevelItem[];
    const serialized = actual.computeUpdatedComparisons(
      [{ output_column_name: 'first_name_surname', comparison_description: 'Preserved Desc', comparison_levels: [] }],
      'first_name_surname',
      updatedLevels,
    );
    expect(serialized[0]?.comparison_description).toBe('Preserved Desc');
    expect(serialized[0]?.comparison_levels?.[1]).toMatchObject({
      tf_adjustment: true,
      tf_adjustment_column: 'surname',
      disable_tf_exact_match_detection: true,
      m_probability: 0.9,
      u_probability: null,
    });
  });
});

describe('ComparisonLevelEditor CAST(... AS VARCHAR) non-string generation', () => {
  beforeEach(resetComparisonMocks);

  it('preserves and emits CAST(... AS VARCHAR) for non-string columnType across presets and /profile', async () => {
    const dlBigint = buildPresetComparisonLevels('damerau_levenshtein', 'postcode', undefined, 'BIGINT');
    expect(dlBigint[0]?.sqlCondition).toBe(
      'damerau_levenshtein(CAST("postcode_l" AS VARCHAR), CAST("postcode_r" AS VARCHAR)) = -100 OR ' +
        '"postcode_l" IS NULL OR "postcode_r" IS NULL',
    );
    expect(buildQuickComparisonLevel('jaro_winkler', 'dob', undefined, 'DATE').sqlCondition).toBe(
      'jaro_winkler_similarity(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) >= 0.90',
    );

    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const RealEditor = actual.ComparisonLevelEditor;
    const onLevelsChange = vi.fn();
    render(
      <RealEditor
        selectedCol="dob"
        partnerCol="surname"
        columnType="DATE"
        preset="damerau_levenshtein"
        onPresetChange={vi.fn()}
        levels={[
          actual.mapRawLevel(
            {
              sql_condition:
                'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) = -100 OR "dob_l" IS NULL OR "dob_r" IS NULL',
              is_null_level: true,
              label_for_charts: 'Null',
            },
            0,
          ),
          actual.mapRawLevel({ sql_condition: '"dob_l" = "dob_r"', label_for_charts: 'Exact' }, 1),
          actual.mapRawLevel(
            {
              sql_condition: 'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) <= 1',
              label_for_charts: 'DL <= 1',
            },
            2,
          ),
          actual.mapRawLevel({ sql_condition: 'ELSE', label_for_charts: 'Else' }, 3),
        ]}
        onLevelsChange={onLevelsChange}
      />,
    );
    fireEvent.click(screen.getByLabelText('Fix m probability on level 2'));
    fireEvent.click(screen.getByLabelText('Toggle TF adjustment on level 2'));
    expect((onLevelsChange.mock.calls[0]?.[0] as ComparisonLevelItem[])[0]?.sqlCondition).toContain(
      'CAST("dob_l" AS VARCHAR)',
    );

    h.cols = [];
    h.get.mockImplementation(async (url: string) => {
      if (url === '/api/v1/comparisons') {
        return [{ output_column_name: 'dob', comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }] }];
      }
      if (url === '/api/v1/profile') return { source: 's', columns: [{ column: 'dob', dtype: 'DATE' }] };
      return [];
    });
    act(() => {
      useUIStore.getState().setSelectedProject('proj_typed');
    });
    render(<ComparisonBuilder />);
    await waitFor(() => expect(screen.getByTestId('column-type').textContent).toBe('DATE'));
  });
});

describe('ComparisonLevelEditor TF inference, library quick-add & SQL parity', () => {
  beforeEach(resetComparisonMocks);

  it('infers surname tfAdjustmentColumn on composite levels when toggling TF and adds paletteLevels', async () => {
    const user = userEvent.setup();
    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const RealEditor = actual.ComparisonLevelEditor;
    const initial = [
      actual.mapRawLevel(
        {
          sql_condition: '("first_name_l" IS NULL OR "first_name_r" IS NULL) AND ("surname_l" IS NULL OR "surname_r" IS NULL)',
          label_for_charts: 'Null',
          is_null_level: true,
        },
        0,
      ),
      actual.mapRawLevel({ sql_condition: '"surname_l" = "surname_r"', label_for_charts: 'Exact surname' }, 1),
      actual.mapRawLevel({ sql_condition: 'ELSE', label_for_charts: 'Else' }, 2),
    ];
    let latestLevels = initial;

    function CompositeHarness(): React.JSX.Element {
      const [lvls, setLvls] = useState(initial);
      return (
        <RealEditor
          selectedCol="first_name_surname"
          partnerCol="surname"
          preset="forename_surname"
          onPresetChange={vi.fn()}
          levels={lvls}
          paletteLevels={[
            { name: 'JaroLevel', category: 'String', description: 'Jaro >= 0.9', example: "jaro_level('col', 0.9)" },
            { name: 'JaccardLevel', category: 'String', description: 'Jaccard >= 0.8', example: "jaccard_level('col', 0.8)" },
          ]}
          onLevelsChange={(next) => {
            latestLevels = next;
            setLvls(next);
          }}
        />
      );
    }

    const { container } = render(<CompositeHarness />);
    const tfSwitch = await screen.findByRole('switch', { name: 'Toggle TF adjustment on level 2' });
    await user.click(tfSwitch);

    expect(latestLevels[1]).toMatchObject({
      tfAdjustment: true,
      tfAdjustmentColumn: 'surname',
    });

    await user.click(screen.getByTestId('add-library-level-btn'));
    expect(latestLevels.some((l) => l.sqlCondition.includes('jaro_similarity'))).toBe(true);
    const applyPresetBtn = screen.getByRole('button', { name: 'Apply Preset' });
    expect(['light', 'default']).toContain(applyPresetBtn.getAttribute('data-variant'));
    const levelCode = container.querySelector('code.mantine-Code-root');
    expect(levelCode?.className ?? '').toContain('truncate');
    expect(levelCode?.className ?? '').toContain('max-w-[280px]');
    expect(levelCode?.getAttribute('title')).toContain('first_name_l');
    expect(await axe(container, { rules: { 'label-title-only': { enabled: false } } })).toHaveNoViolations();
  });
});

describe('ComparisonLevelEditor SQL parity & probability clamping', () => {
  beforeEach(resetComparisonMocks);

  it('emits length guards for Jaccard, TRY_CAST null for dob, (=) OR for pct diff, and Haversine', async () => {
    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const jaccardStr = actual.ensureValidLevelEnvelope('bio', [
      actual.buildLibraryComparisonLevel('JaccardLevel', 'bio'),
    ]);
    expect(jaccardStr[0]?.sqlCondition).toBe(
      '"bio_l" IS NULL OR "bio_r" IS NULL OR length("bio_l") = 0 OR length("bio_r") = 0',
    );
    expect(jaccardStr[0]?.sqlCondition).not.toContain('-100');

    const jaccardInt = actual.ensureValidLevelEnvelope(
      'zip',
      [actual.buildLibraryComparisonLevel('JaccardLevel', 'zip', undefined, 'INTEGER')],
      'INTEGER',
    );
    expect(jaccardInt[0]?.sqlCondition).toBe(
      '"zip_l" IS NULL OR "zip_r" IS NULL OR length(CAST("zip_l" AS VARCHAR)) = 0 OR length(CAST("zip_r" AS VARCHAR)) = 0',
    );

    const dobStr = actual.buildPresetComparisonLevels('dob', 'dob');
    expect(dobStr[0]?.sqlCondition).toBe('TRY_CAST("dob_l" AS DATE) IS NULL OR TRY_CAST("dob_r" AS DATE) IS NULL');

    const pctLvl = actual.buildLibraryComparisonLevel('PercentageDifferenceLevel', 'amount');
    expect(pctLvl.sqlCondition.startsWith('("amount_l" = "amount_r") OR ')).toBe(true);

    const distLvl = actual.buildLibraryComparisonLevel('DistanceInKMLevel', 'lat', 'lon');
    expect(distLvl.sqlCondition).toContain('asin(LEAST(1.0, sqrt(');
    expect(distLvl.sqlCondition).toContain('"lon_r"');
    const distEnv = actual.ensureValidLevelEnvelope('lat', [distLvl]);
    expect(distEnv[0]?.sqlCondition).toBe('("lat_l" IS NULL OR "lat_r" IS NULL) OR ("lon_l" IS NULL OR "lon_r" IS NULL)');

    expect(() => actual.buildLibraryComparisonLevel('DistanceInKMLevel', 'lat')).toThrow(/partner/i);
    expect(() => actual.buildLibraryComparisonLevel('DistanceInKMLevel', 'lat', 'lat')).toThrow(/partner/i);
  });

  it('clamps m/u to [1e-6, 1 - 1e-6], preserves 6-decimal u=1e-6, and clears fix flags', async () => {
    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const RealEditor = actual.ComparisonLevelEditor;
    const clampedRaw = actual.mapRawLevel(
      {
        sql_condition: '"ssn_l" = "ssn_r"',
        label_for_charts: 'Exact SSN',
        m_probability: 0.9999999,
        u_probability: 1e-9,
        fix_m_probability: true,
      },
      1,
    );
    expect(clampedRaw.mProbability).toBeCloseTo(0.999999, 6);
    expect(clampedRaw.uProbability).toBeCloseTo(1e-6, 9);
    expect(clampedRaw.matchWeight).toBeCloseTo(Math.log2(0.999999 / 1e-6), 4);

    const unsetFixed = actual.mapRawLevel(
      {
        sql_condition: '"ssn_l" = "ssn_r"',
        label_for_charts: 'Unset Fixed',
        m_probability: null,
        u_probability: 1,
        fix_m_probability: true,
        fix_u_probability: true,
      },
      1,
    );
    expect(unsetFixed.fixMProbability).toBe(false);
    expect(unsetFixed.fixUProbability).toBe(false);

    let latest: ComparisonLevelItem[] = [
      actual.mapRawLevel(
        { sql_condition: '"ssn_l" IS NULL OR "ssn_r" IS NULL', is_null_level: true, label_for_charts: 'Null' },
        0,
      ),
      actual.mapRawLevel(
        {
          sql_condition: '"ssn_l" = "ssn_r"',
          label_for_charts: 'Exact',
          m_probability: 0.95,
          u_probability: 0.000001,
          fix_m_probability: true,
        },
        1,
      ),
      actual.mapRawLevel({ sql_condition: 'ELSE', label_for_charts: 'Else' }, 2),
    ];
    function ClampHarness(): React.JSX.Element {
      const [lvls, setLvls] = useState(latest);
      return (
        <RealEditor
          selectedCol="ssn"
          partnerCol="ssn"
          preset="exact"
          onPresetChange={vi.fn()}
          paletteLevels={[{ name: 'DistanceInKMLevel', category: 'Geo', description: 'Geo km', example: '' }]}
          levels={lvls}
          onLevelsChange={(next) => {
            latest = next;
            setLvls(next);
          }}
        />
      );
    }
    render(<ClampHarness />);
    expect((screen.getByTestId('add-library-level-btn') as HTMLButtonElement).disabled).toBe(true);
    const uInputs = screen.getAllByLabelText('u probability') as HTMLInputElement[];
    const mInputs = screen.getAllByLabelText('m probability') as HTMLInputElement[];
    expect(uInputs[0]?.value).toBe('0.000001');
    expect((screen.getByLabelText('Fix m probability on level 3') as HTMLInputElement).disabled).toBe(true);

    fireEvent.change(mInputs[0]!, { target: { value: '' } });
    const saved = actual.computeUpdatedComparisons([], 'ssn', latest);
    expect(saved[0]?.comparison_levels?.[1]).toMatchObject({
      m_probability: null,
      fix_m_probability: false,
      u_probability: 0.000001,
    });
  });
});

describe('ComparisonLevelEditor org_simhash_branch opt-in scope note', () => {
  beforeEach(resetComparisonMocks);

  it('renders org-only scope note when org_simhash_branch preset is selected and applies 7 levels', async () => {
    const user = userEvent.setup();
    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const RealEditor = actual.ComparisonLevelEditor;
    const onLevelsChange = vi.fn();
    const { container } = render(
      <RealEditor
        selectedCol="company_name"
        partnerCol="postcode"
        preset="org_simhash_branch"
        onPresetChange={vi.fn()}
        levels={[]}
        onLevelsChange={onLevelsChange}
      />,
    );
    const note = screen.getByTestId('org-simhash-preset-note');
    expect(note.textContent).toContain('Multi-token org/company names only');
    expect(note.textContent).toContain('company_name_s2br');
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByRole('button', { name: 'Apply Preset' }));
    expect(onLevelsChange).toHaveBeenCalledTimes(1);
    const applied = onLevelsChange.mock.calls[0]?.[0] as ComparisonLevelItem[];
    expect(applied).toHaveLength(7);
    expect(applied[1]?.label).toBe('Branch number conflict');
  });

  it('ignores auto-populated unrelated _s2br partnerCol and binds selectedCol_s2br on Apply Preset', async () => {
    const user = userEvent.setup();
    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const RealEditor = actual.ComparisonLevelEditor;
    const onLevelsChange = vi.fn();
    render(
      <RealEditor
        selectedCol="seller_name"
        partnerCol="buyer_s2br"
        preset="org_simhash_branch"
        onPresetChange={vi.fn()}
        levels={[]}
        onLevelsChange={onLevelsChange}
      />,
    );
    expect(screen.getByTestId('org-simhash-preset-note').textContent).toContain('seller_name_s2br');

    await user.click(screen.getByRole('button', { name: 'Apply Preset' }));
    const applied = onLevelsChange.mock.calls[0]?.[0] as ComparisonLevelItem[];
    const combinedSql = applied.map((l) => l.sqlCondition).join('\n');
    expect(combinedSql).toContain('"seller_name_s2br_l"');
    expect(combinedSql).not.toContain('buyer_s2br');
  });

  it('hides org-only scope note for other presets, passes partnerCol, and preserves uppercase _S2BR suffix', async () => {
    const user = userEvent.setup();
    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const RealEditor = actual.ComparisonLevelEditor;
    const onLevelsChange = vi.fn();
    const { rerender } = render(
      <RealEditor
        selectedCol="first_name"
        partnerCol="surname"
        preset="forename_surname"
        onPresetChange={vi.fn()}
        levels={[]}
        onLevelsChange={onLevelsChange}
      />,
    );
    expect(screen.queryByTestId('org-simhash-preset-note')).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Apply Preset' }));
    const inversionApplied = onLevelsChange.mock.calls[0]?.[0] as ComparisonLevelItem[];
    expect(inversionApplied.map((l) => l.sqlCondition).join('\n')).toContain('surname');

    rerender(
      <RealEditor
        selectedCol="ORG_NAME_S2BR"
        partnerCol=""
        preset="org_simhash_branch"
        onPresetChange={vi.fn()}
        levels={[]}
        onLevelsChange={onLevelsChange}
      />,
    );
    const noteText = screen.getByTestId('org-simhash-preset-note').textContent ?? '';
    expect(noteText).toContain('ORG_NAME_S2BR');
    expect(noteText).not.toContain('ORG_NAME_S2BR_s2br');
  });
});
