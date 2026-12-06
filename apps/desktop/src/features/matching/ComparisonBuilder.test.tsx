import { useState } from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { screen, waitFor, fireEvent, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { QueryClientProvider } from '@tanstack/react-query';
import { createTestQueryClient, renderWithMantine as render } from '@/test/utils';
import { queryKeys } from '@/api/queryKeys';
import * as clipboard from '@/lib/clipboard';
import { showToast } from '@/lib/toast';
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
        const data: unknown = method === 'POST' ? await post(url, body) : method === 'PUT' ? await put(url, body) : await get(url);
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
    ComparisonLevelEditor: ({ columnType, levels, onLevelsChange }: { columnType?: string; levels: ComparisonLevelItem[]; onLevelsChange: (next: ComparisonLevelItem[]) => void }) => (
      <div>
        <div data-testid="level-count">{levels.length}</div>
        <div data-testid="column-type">{columnType ?? ''}</div>
        <button type="button" onClick={() => { onLevelsChange([...levels, actual.mapRawLevel({ sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Extra' }, levels.length)]); }}>add-level</button>
      </div>
    ),
  };
});

import { ComparisonBuilder } from './ComparisonBuilder';
import { buildPresetComparisonLevels, buildQuickComparisonLevel, ensureValidLevelEnvelope, mapRawLevel, type ComparisonLevelItem } from './ComparisonLevelEditor';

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
    const castNull = 'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) = -100 OR "dob_l" IS NULL OR "dob_r" IS NULL OR TRIM(CAST("dob_l" AS VARCHAR)) = \'\'';
    const dlLvl = 'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) <= 1';
    const kept = ensureValidLevelEnvelope('dob', [lvl(castNull, { is_null_level: true }), lvl('"dob_l" = "dob_r"'), lvl(dlLvl), lvl('ELSE')]);
    expect(kept[0]?.sqlCondition).toBe(castNull);

    const switched = ensureValidLevelEnvelope('dob', [lvl(castNull, { is_null_level: true }), lvl('jaro_winkler_similarity("dob_l", "dob_r") >= 0.90'), lvl('ELSE')]);
    expect(switched[0]?.sqlCondition).toBe('jaro_winkler_similarity("dob_l", "dob_r") = -100 OR "dob_l" IS NULL OR "dob_r" IS NULL');

    const cleared = ensureValidLevelEnvelope('dob', [lvl(castNull, { is_null_level: true }), lvl('"dob_l" = "dob_r"'), lvl('ELSE')]);
    expect(cleared[0]?.sqlCondition).toBe('"dob_l" IS NULL OR "dob_r" IS NULL');

    const arrayNull = 'list_min(list_transform(list_zip("tokens_l", "tokens_r"), pair -> jaro_similarity(pair[1], pair[2]))) IS NULL';
    const dobNull = 'try_strptime("dob_l", \'%Y-%m-%d\') IS NULL OR try_strptime("dob_r", \'%Y-%m-%d\') IS NULL';
    const fnSnNull = '("first_name_l" IS NULL OR "first_name_r" IS NULL) AND ("surname_l" IS NULL OR "surname_r" IS NULL)';
    expect(ensureValidLevelEnvelope('tokens', [lvl(arrayNull, { is_null_level: true }), lvl('list_max(list_transform(list_zip("tokens_l", "tokens_r"), pair -> jaro_similarity(pair[1], pair[2]))) >= 0.9'), lvl('ELSE')])[0]?.sqlCondition).toBe(arrayNull);
    expect(ensureValidLevelEnvelope('dob', [lvl(dobNull, { is_null_level: true }), lvl('levenshtein("dob_l", "dob_r") <= 1'), lvl('ELSE')])[0]?.sqlCondition).toBe(dobNull);
    expect(ensureValidLevelEnvelope('first_name_surname', [lvl(fnSnNull, { is_null_level: true }), lvl('jaro_winkler_similarity("first_name_l", "first_name_r") >= 0.9'), lvl('ELSE')])[0]?.sqlCondition).toBe(fnSnNull);
  });
});

describe('ComparisonBuilder project switching & optimistic PUT rollback', () => {
  beforeEach(resetComparisonMocks);

  it('yields empty levels when unconfigured, reloads on project switch, and preserves selected column on late empty GET', async () => {
    const user = userEvent.setup();
    h.cols = [];
    h.get.mockImplementation(async (url: string) => {
      if (url !== '/api/v1/comparisons') return [];
      return useUIStore.getState().selectedProject === 'proj_b'
        ? [{ output_column_name: 'city_b', comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }] }]
        : [{ output_column_name: 'first_name', comparison_levels: [{ sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Exact' }, { sql_condition: 'ELSE', label_for_charts: 'Else' }] }];
    });
    act(() => {
      useUIStore.getState().setSelectedProject('proj_a');
    });
    const { container, unmount } = render(<ComparisonBuilder />);
    await waitFor(() => expect(screen.getByTestId('level-count').textContent).toBe('2'));
    expect(await axe(container)).toHaveNoViolations();

    act(() => {
      useUIStore.getState().setSelectedProject('proj_b');
    });
    await waitFor(() => {
      expect(screen.getByRole('option', { name: /city_b/i })).toBeInstanceOf(HTMLElement);
      expect(screen.getByTestId('level-count').textContent).toBe('1');
    });
    unmount();

    h.cols = ['city', 'postcode'];
    let resolveComparisons!: (v: unknown[]) => void;
    h.get.mockImplementation((url: string) => {
      if (url === '/api/v1/comparisons') return new Promise((resolve) => { resolveComparisons = resolve; });
      return Promise.resolve([]);
    });
    act(() => {
      useUIStore.getState().setSelectedProject('proj_late_empty');
    });
    render(<ComparisonBuilder />);
    const postcodeOpt = await screen.findByRole('option', { name: /postcode/i });
    await user.click(postcodeOpt);
    expect(postcodeOpt.getAttribute('aria-selected')).toBe('true');
    await act(async () => {
      resolveComparisons([]);
      await Promise.resolve();
    });
    expect(screen.getByRole('option', { name: /postcode/i }).getAttribute('aria-selected')).toBe('true');
  });

  it('rolls back levels on 422 PUT failure and preserves new column levels across column switch', async () => {
    h.cols = [];
    h.get.mockResolvedValue([
      { output_column_name: 'first_name', comparison_levels: [{ sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL', label_for_charts: 'Null', is_null_level: true }, { sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Exact' }, { sql_condition: 'ELSE', label_for_charts: 'Else' }] },
      { output_column_name: 'city', comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }] },
    ]);
    let rejectPut!: (err: Error) => void;
    h.put
      .mockRejectedValueOnce(Object.assign(new Error('422 Unprocessable Entity'), { status: 422 }))
      .mockImplementationOnce(() => new Promise((_, reject) => { rejectPut = reject; }));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_a');
    });
    render(<ComparisonBuilder />);
    await waitFor(() => expect(screen.getByTestId('level-count').textContent).toBe('3'));

    fireEvent.click(screen.getByText('add-level'));
    await waitFor(() => expect(h.put).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByTestId('level-count').textContent).toBe('3'));

    fireEvent.click(screen.getByText('add-level'));
    expect(screen.getByRole('option', { name: /first_name/i }).textContent).toContain('4');
    fireEvent.click(screen.getByRole('option', { name: /city/i }));
    expect(screen.getByTestId('level-count').textContent).toBe('1');

    rejectPut(Object.assign(new Error('422 Unprocessable Entity'), { status: 422 }));
    await waitFor(() => expect(screen.getByRole('option', { name: /first_name/i }).textContent).toContain('3'));
    expect(screen.getByTestId('level-count').textContent).toBe('1');
  });

  it('rolls back overlapping 422 edits and resyncs when out-of-order PUTs succeed later', async () => {
    h.cols = [];
    h.get.mockResolvedValue([
      { output_column_name: 'first_name', comparison_levels: [{ sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL', label_for_charts: 'Null', is_null_level: true }, { sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Exact' }, { sql_condition: 'ELSE', label_for_charts: 'Else' }] },
      { output_column_name: 'city', comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }] },
    ]);
    const deferred: Array<{ resolve: (v: unknown[]) => void; reject: (err: Error) => void }> = [];
    h.put.mockImplementation(() => new Promise<unknown[]>((resolve, reject) => { deferred.push({ resolve, reject }); }));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_ooo_comp');
    });
    render(<ComparisonBuilder />);
    await waitFor(() => expect(screen.getByTestId('level-count').textContent).toBe('3'));

    fireEvent.click(screen.getByText('add-level'));
    fireEvent.click(screen.getByText('add-level'));
    fireEvent.click(screen.getByText('add-level'));
    expect(screen.getByTestId('level-count').textContent).toBe('6');

    deferred[2]?.reject(Object.assign(new Error('500 Server Error'), { status: 500 }));
    await waitFor(() => expect(screen.getByTestId('level-count').textContent).toBe('3'));

    deferred[0]?.resolve([]);
    await waitFor(() => expect(screen.getByTestId('level-count').textContent).toBe('4'));

    deferred[1]?.resolve([]);
    await waitFor(() => expect(screen.getByTestId('level-count').textContent).toBe('5'));

    fireEvent.click(screen.getByText('add-level'));
    expect(screen.getByTestId('level-count').textContent).toBe('6');
    deferred[3]?.reject(Object.assign(new Error('500 Server Error'), { status: 500 }));
    await waitFor(() => expect(screen.getByTestId('level-count').textContent).toBe('5'));
  });
});

describe('ComparisonBuilder palette, templates & params compilation', () => {
  beforeEach(resetComparisonMocks);

  it('loads /palette & /templates, compiles a Splink comparator with partner_column, and applies a template', async () => {
    h.cols = ['first_name', 'surname'];
    h.get.mockImplementation(async (url: string) => {
      if (url === '/api/v1/comparisons/palette') {
        return {
          comparisons: [
            { name: 'ExactMatch', category: 'Basic', description: 'Exact', example: '' },
            { name: 'ForenameSurnameComparison', category: 'Domain Specific', description: 'Reversed names', example: '' },
          ],
          levels: [],
        };
      }
      if (url === '/api/v1/comparisons/templates') {
        return [
          {
            id: 'person_template',
            name: 'Person Demographic Template',
            description: 'Standard person',
            columns: ['first_name', 'surname', 'dob'],
            comparisons: [
              { output_column_name: 'first_name', comparison_levels: [{ sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL', label_for_charts: 'Null', is_null_level: true }, { sql_condition: 'ELSE', label_for_charts: 'Else' }] },
              { output_column_name: 'dob', comparison_levels: [{ sql_condition: '"dob_l" IS NULL OR "dob_r" IS NULL', label_for_charts: 'Null', is_null_level: true }, { sql_condition: 'ELSE', label_for_charts: 'Else' }] },
            ],
          },
        ];
      }
      return [
        { output_column_name: 'first_name', comparison_levels: [{ sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL', label_for_charts: 'Null', is_null_level: true }, { sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Exact' }, { sql_condition: 'ELSE', label_for_charts: 'Else' }] },
        { output_column_name: 'city', comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }] },
      ];
    });
    h.post.mockResolvedValue({
      output_column_name: 'first_name_surname',
      comparison_description: 'Forename + Surname',
      comparison_levels: [
        { sql_condition: '("first_name_l" IS NULL OR "first_name_r" IS NULL) AND ("surname_l" IS NULL OR "surname_r" IS NULL)', label_for_charts: 'Null', is_null_level: true },
        { sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Exact first_name', tf_adjustment_column: 'first_name' },
        { sql_condition: 'ELSE', label_for_charts: 'Else' },
      ],
    });

    act(() => {
      useUIStore.getState().setSelectedProject('proj_pal');
    });
    render(<ComparisonBuilder />);
    await waitFor(() => expect(screen.getByTestId('level-count').textContent).toBe('3'));

    fireEvent.click(screen.getByLabelText('Splink comparator'));
    fireEvent.click(await screen.findByText('ForenameSurnameComparison'));
    fireEvent.click(screen.getByLabelText('Partner column'));
    const surnameOpts = await screen.findAllByText('surname');
    fireEvent.click(surnameOpts[surnameOpts.length - 1]!);
    fireEvent.click(screen.getByRole('button', { name: 'Compile Comparator' }));

    await waitFor(() => {
      expect(h.post).toHaveBeenCalledWith('/api/v1/comparisons/compile', {
        comparison_type: 'ForenameSurnameComparison',
        column: 'first_name',
        partner_column: 'surname',
      });
      expect(h.put).toHaveBeenCalledTimes(1);
    });

    await waitFor(() => expect((screen.getByLabelText('Comparison template') as HTMLInputElement).value).toBe('Person Demographic Template'));
    fireEvent.click(screen.getByRole('button', { name: 'Apply Template' }));

    await waitFor(() => {
      expect(h.put).toHaveBeenCalledTimes(2);
      expect(screen.getByRole('option', { name: /dob/i })).toBeInstanceOf(HTMLElement);
    });
  });

  it('handles empty-columns state, /palette failures, JSON params validation, and column removal', async () => {
    h.cols = [];
    h.get.mockResolvedValue([]);
    act(() => {
      useUIStore.getState().setSelectedProject('proj_empty');
    });
    const { unmount } = render(<ComparisonBuilder />);
    expect(await screen.findByText('Ingest a source table to configure column comparisons.')).toBeInstanceOf(HTMLElement);
    expect((screen.getByRole('button', { name: 'Compile Comparator' }) as HTMLButtonElement).disabled).toBe(true);
    unmount();

    h.cols = ['first_name', 'surname'];
    h.get.mockImplementation(async (url: string) => {
      if (url === '/api/v1/comparisons/palette' || url === '/api/v1/comparisons/templates') throw new Error('Offline');
      if (url === '/api/v1/comparisons') {
        return [{ output_column_name: 'first_name', comparison_description: 'Saved desc', comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }] }];
      }
      return [];
    });
    h.post.mockResolvedValue({
      output_column_name: 'first_name',
      comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }],
    });

    act(() => {
      useUIStore.getState().setSelectedProject('proj_params');
    });
    render(<ComparisonBuilder />);
    await waitFor(() => expect(screen.getByTestId('level-count').textContent).toBe('1'));

    const paramsInput = screen.getByLabelText('Comparator params');
    fireEvent.change(paramsInput, { target: { value: '{bad json' } });
    fireEvent.click(screen.getByRole('button', { name: 'Compile Comparator' }));
    expect(h.post).not.toHaveBeenCalled();

    fireEvent.change(paramsInput, { target: { value: '{"thresholds": [1, 2]}' } });
    fireEvent.click(screen.getByRole('button', { name: 'Compile Comparator' }));
    await waitFor(() => expect(h.post).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByRole('button', { name: 'Remove column comparison' }));
    await waitFor(() => {
      expect(h.put).toHaveBeenCalledWith('/api/v1/comparisons', []);
      expect(screen.getByTestId('level-count').textContent).toBe('0');
    });
  });
});

describe('ComparisonLevelEditor probability drafts & non-string CAST generation', () => {
  beforeEach(resetComparisonMocks);

  it('edits m/u probabilities and preserves tfAdjustmentColumn, disableTfExactMatchDetection, and comparison_description', async () => {
    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const RealEditor = actual.ComparisonLevelEditor;
    const initialLevels = [
      actual.mapRawLevel({ sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL', label_for_charts: 'Null', is_null_level: true }, 0),
      actual.mapRawLevel({ sql_condition: 'jaro_winkler_similarity("surname_l", "surname_r") >= 0.92', label_for_charts: 'Surname JW', tf_adjustment_column: 'surname', disable_tf_exact_match_detection: true, m_probability: 0.85, u_probability: 0.05 }, 1),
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
    expect((serialized[0]?.comparison_levels as Array<Record<string, unknown>>)[1]).toMatchObject({
      tf_adjustment: true,
      tf_adjustment_column: 'surname',
      disable_tf_exact_match_detection: true,
      m_probability: 0.9,
      u_probability: null,
    });
  });

  it('preserves and emits CAST(... AS VARCHAR) for non-string columnType across presets, quick levels, and /profile', async () => {
    const dlBigint = buildPresetComparisonLevels('damerau_levenshtein', 'postcode', undefined, 'BIGINT');
    expect(dlBigint[0]?.sqlCondition).toBe('damerau_levenshtein(CAST("postcode_l" AS VARCHAR), CAST("postcode_r" AS VARCHAR)) = -100 OR "postcode_l" IS NULL OR "postcode_r" IS NULL');
    expect(buildQuickComparisonLevel('jaro_winkler', 'dob', undefined, 'DATE').sqlCondition).toBe('jaro_winkler_similarity(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) >= 0.90');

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
          actual.mapRawLevel({ sql_condition: 'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) = -100 OR "dob_l" IS NULL OR "dob_r" IS NULL', is_null_level: true, label_for_charts: 'Null' }, 0),
          actual.mapRawLevel({ sql_condition: '"dob_l" = "dob_r"', label_for_charts: 'Exact' }, 1),
          actual.mapRawLevel({ sql_condition: 'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) <= 1', label_for_charts: 'DL <= 1' }, 2),
          actual.mapRawLevel({ sql_condition: 'ELSE', label_for_charts: 'Else' }, 3),
        ]}
        onLevelsChange={onLevelsChange}
      />,
    );
    fireEvent.click(screen.getByLabelText('Fix m probability on level 2'));
    fireEvent.click(screen.getByLabelText('Toggle TF adjustment on level 2'));
    expect((onLevelsChange.mock.calls[0]?.[0] as ComparisonLevelItem[])[0]?.sqlCondition).toContain('CAST("dob_l" AS VARCHAR)');

    h.cols = [];
    h.get.mockImplementation(async (url: string) => {
      if (url === '/api/v1/comparisons') return [{ output_column_name: 'dob', comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }] }];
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

describe('ComparisonBuilder output_column_name keying, Splink JSON modal, cache invalidation & library quick-add', () => {
  beforeEach(resetComparisonMocks);

  it('keys ForenameSurnameComparison under output_column_name without duplicating first_name, invalidates queries, and opens Splink JSON modal', async () => {
    const user = userEvent.setup();
    h.cols = ['first_name', 'surname'];
    h.get.mockImplementation(async (url: string) => {
      if (url === '/api/v1/comparisons/palette') {
        return {
          comparisons: [{ name: 'ForenameSurnameComparison', category: 'Domain Specific', description: '2-col', example: '' }],
          levels: [{ name: 'JaroLevel', category: 'String', description: 'Jaro >= 0.9', example: "jaro_level('col', 0.9)" }],
        };
      }
      if (url === '/api/v1/comparisons/settings-json') {
        return {
          link_type: 'dedupe_only',
          comparisons: [{ output_column_name: 'first_name_surname', comparison_levels: [{ sql_condition: 'ELSE' }] }],
        };
      }
      if (url === '/api/v1/comparisons') {
        return [
          {
            output_column_name: 'first_name_surname',
            comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }],
          },
        ];
      }
      return [];
    });
    h.post.mockResolvedValue({
      output_column_name: 'first_name_surname',
      comparison_description: 'Forename + Surname',
      comparison_levels: [
        { sql_condition: '("first_name_l" IS NULL OR "first_name_r" IS NULL) AND ("surname_l" IS NULL OR "surname_r" IS NULL)', label_for_charts: 'Null', is_null_level: true },
        { sql_condition: '"surname_l" = "surname_r"', label_for_charts: 'Exact surname', tf_adjustment_column: 'surname' },
        { sql_condition: 'ELSE', label_for_charts: 'Else' },
      ],
    });

    const qc = createTestQueryClient();
    const invSpy = vi.spyOn(qc, 'invalidateQueries');
    act(() => {
      useUIStore.getState().setSelectedProject('proj_fnsn');
    });
    const { container } = render(
      <QueryClientProvider client={qc}>
        <ComparisonBuilder />
      </QueryClientProvider>,
    );
    await waitFor(() => expect(screen.getByRole('option', { name: /first_name_surname/i })).toBeInstanceOf(HTMLElement));

    await user.click(screen.getByRole('option', { name: /^first_name\s*0$/i }));
    await user.click(screen.getByRole('button', { name: 'Compile Comparator' }));

    await waitFor(() => {
      expect(h.put).toHaveBeenCalledTimes(1);
      const putPayload = h.put.mock.calls[0]?.[1] as Array<{ output_column_name: string }>;
      expect(putPayload.map((c) => c.output_column_name)).toEqual(['first_name_surname']);
      expect(invSpy).toHaveBeenCalledWith({ queryKey: ['comparisons'] });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.charts.all });
    });

    await user.click(screen.getByTestId('view-splink-json-btn'));
    const codeEl = await screen.findByTestId('splink-settings-json-code');
    expect(codeEl.textContent).toContain('"first_name_surname"');
    expect(await axe(container)).toHaveNoViolations();
    await user.click(screen.getByTestId('copy-splink-json-btn'));
  });

  it('infers surname tfAdjustmentColumn on composite levels when toggling TF and adds paletteLevels templates', async () => {
    const user = userEvent.setup();
    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const RealEditor = actual.ComparisonLevelEditor;
    const initial = [
      actual.mapRawLevel({ sql_condition: '("first_name_l" IS NULL OR "first_name_r" IS NULL) AND ("surname_l" IS NULL OR "surname_r" IS NULL)', label_for_charts: 'Null', is_null_level: true }, 0),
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

describe('ComparisonBuilder roving listbox keyboard navigation', () => {
  beforeEach(resetComparisonMocks);

  it('implements roving tabIndex and ArrowUp/ArrowDown/Home/End keyboard navigation on comparison column listbox', async () => {
    const user = userEvent.setup();
    h.cols = ['first_name', 'surname', 'city'];
    h.get.mockResolvedValue([]);
    act(() => {
      useUIStore.getState().setSelectedProject('proj_roving_cols');
    });
    const { container } = render(<ComparisonBuilder />);
    const optFirst = await screen.findByRole('option', { name: /^first_name\b/i });
    const optSurname = screen.getByRole('option', { name: /^surname\b/i });
    const optCity = screen.getByRole('option', { name: /^city\b/i });

    await waitFor(() => expect(optFirst.getAttribute('aria-selected')).toBe('true'));
    expect(optFirst.tabIndex).toBe(0);
    expect(optSurname.tabIndex).toBe(-1);
    expect(optCity.tabIndex).toBe(-1);

    optFirst.focus();
    await user.keyboard('{ArrowDown}');
    expect(document.activeElement).toBe(optSurname);
    expect(optSurname.getAttribute('aria-selected')).toBe('true');
    expect(optSurname.tabIndex).toBe(0);
    expect(optFirst.tabIndex).toBe(-1);

    await user.keyboard('{End}');
    expect(document.activeElement).toBe(optCity);
    expect(optCity.getAttribute('aria-selected')).toBe('true');
    expect(optCity.tabIndex).toBe(0);

    await user.keyboard('{Home}');
    expect(document.activeElement).toBe(optFirst);
    expect(optFirst.getAttribute('aria-selected')).toBe('true');

    await user.keyboard('{ArrowUp}');
    expect(document.activeElement).toBe(optCity);
    expect(optCity.getAttribute('aria-selected')).toBe('true');
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('ComparisonLevelEditor SQL parity & probability clamping (#13-UI, #19-UI, #35)', () => {
  beforeEach(resetComparisonMocks);

  it('emits empty-string length guards without -100 for Jaccard, TRY_CAST null for string dob, (=) OR for pct diff, and partner-aware Haversine', async () => {
    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const jaccardStr = actual.ensureValidLevelEnvelope('bio', [
      actual.buildLibraryComparisonLevel('JaccardLevel', 'bio'),
    ]);
    expect(jaccardStr[0]?.sqlCondition).toBe('"bio_l" IS NULL OR "bio_r" IS NULL OR length("bio_l") = 0 OR length("bio_r") = 0');
    expect(jaccardStr[0]?.sqlCondition).not.toContain('-100');

    const jaccardInt = actual.ensureValidLevelEnvelope('zip', [
      actual.buildLibraryComparisonLevel('JaccardLevel', 'zip', undefined, 'INTEGER'),
    ], 'INTEGER');
    expect(jaccardInt[0]?.sqlCondition).toBe('"zip_l" IS NULL OR "zip_r" IS NULL OR length(CAST("zip_l" AS VARCHAR)) = 0 OR length(CAST("zip_r" AS VARCHAR)) = 0');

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

  it('clamps m/u to [1e-6, 1 - 1e-6], preserves 6-decimal u=1e-6, and clears/disables fix flags without valid probabilities', async () => {
    const actual = await vi.importActual<typeof import('./ComparisonLevelEditor')>('./ComparisonLevelEditor');
    const RealEditor = actual.ComparisonLevelEditor;
    const clampedRaw = actual.mapRawLevel({
      sql_condition: '"ssn_l" = "ssn_r"',
      label_for_charts: 'Exact SSN',
      m_probability: 0.9999999,
      u_probability: 1e-9,
      fix_m_probability: true,
    }, 1);
    expect(clampedRaw.mProbability).toBeCloseTo(0.999999, 6);
    expect(clampedRaw.uProbability).toBeCloseTo(1e-6, 9);
    expect(clampedRaw.matchWeight).toBeCloseTo(Math.log2(0.999999 / 1e-6), 4);

    const unsetFixed = actual.mapRawLevel({
      sql_condition: '"ssn_l" = "ssn_r"',
      label_for_charts: 'Unset Fixed',
      m_probability: null,
      u_probability: 1,
      fix_m_probability: true,
      fix_u_probability: true,
    }, 1);
    expect(unsetFixed.fixMProbability).toBe(false);
    expect(unsetFixed.fixUProbability).toBe(false);

    let latest: ComparisonLevelItem[] = [
      actual.mapRawLevel({ sql_condition: '"ssn_l" IS NULL OR "ssn_r" IS NULL', is_null_level: true, label_for_charts: 'Null' }, 0),
      actual.mapRawLevel({ sql_condition: '"ssn_l" = "ssn_r"', label_for_charts: 'Exact', m_probability: 0.95, u_probability: 0.000001, fix_m_probability: true }, 1),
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
          onLevelsChange={(next) => { latest = next; setLvls(next); }}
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
    expect((saved[0]?.comparison_levels as Array<Record<string, unknown>>)[1]).toMatchObject({
      m_probability: null,
      fix_m_probability: false,
      u_probability: 0.000001,
    });
  });

  it('shows error toast instead of false-positive success when clipboard copy fails in ComparisonBuilder (F-013)', async () => {
    resetComparisonMocks();
    h.cols = ['first_name'];
    h.get.mockImplementation(async (url: string) => {
      if (url.includes('/api/v1/comparisons')) return [];
      if (url.includes('/api/v1/training/splink-json')) return { link_type: 'dedupe_only', comparisons: [] };
      return [];
    });
    const copySpy = vi.spyOn(clipboard, 'copyToClipboard').mockResolvedValueOnce(false);
    const errSpy = vi.spyOn(showToast, 'error');
    const okSpy = vi.spyOn(showToast, 'success');

    const qc = createTestQueryClient();
    render(
      <QueryClientProvider client={qc}>
        <ComparisonBuilder />
      </QueryClientProvider>,
    );

    const previewBtn = await screen.findByRole('button', { name: /Splink JSON/i });
    fireEvent.click(previewBtn);
    const copyBtn = await screen.findByTestId('copy-splink-json-btn');
    fireEvent.click(copyBtn);

    await waitFor(() => expect(copySpy).toHaveBeenCalledTimes(1));
    expect(errSpy).toHaveBeenCalledWith('Clipboard is unavailable in this environment.');
    expect(okSpy).not.toHaveBeenCalled();
  });
});
