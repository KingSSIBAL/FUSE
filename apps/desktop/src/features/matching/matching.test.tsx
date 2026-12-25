import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { screen, waitFor, fireEvent, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import type { Result } from 'vega-embed';
import { renderWithMantine as render } from '@/test/utils';
import type { Field, RuleGroupType, ValueEditorProps } from 'react-querybuilder';
import { useUIStore } from '@/state/useUIStore';
import { showToast } from '@/lib/toast';

const h = vi.hoisted(() => {
  const get = vi.fn();
  const put = vi.fn().mockResolvedValue([]);
  const post = vi.fn().mockResolvedValue({ valid: true, normalized_rules: [] });
  const embed = vi.fn().mockImplementation(() =>
    Promise.resolve({
      finalize: vi.fn(),
      view: { resize: () => ({ runAsync: () => Promise.resolve() }) },
    } as unknown as Result),
  );
  return {
    cols: [] as string[],
    nextQuery: null as RuleGroupType | null,
    get,
    put,
    post,
    embed,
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

vi.mock('vega-embed', () => ({
  default: (el: HTMLElement, spec: unknown, opts: unknown) => h.embed(el, spec, opts) as Promise<Result>,
}));
vi.mock('vega', () => ({ loader: () => ({ sanitize: (uri: string) => Promise.resolve({ href: uri }) }) }));
vi.mock('@/context/EngineContext', () => ({ useEngine: () => ({ client: h.client }) }));
vi.mock('@/components/common/LazySqlCodeEditor', () => ({
  LazySqlCodeEditor: ({
    value,
    onChange,
    onSubmit,
    ariaLabel,
  }: {
    value: string;
    onChange: (v: string) => void;
    onSubmit?: () => void;
    ariaLabel: string;
  }) => (
    <textarea
      aria-label={ariaLabel}
      value={value}
      onChange={(e) => {
        onChange(e.target.value);
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) onSubmit?.();
      }}
    />
  ),
}));
vi.mock('@/lib/columnUtils', async (orig) => ({
  ...(await orig<typeof import('@/lib/columnUtils')>()),
  useProjectColumns: () => h.cols,
}));
vi.mock('@react-querybuilder/mantine', () => ({
  QueryBuilderMantine: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));
vi.mock('react-querybuilder', async (orig) => ({
  ...(await orig<typeof import('react-querybuilder')>()),
  QueryBuilder: ({
    query,
    fields,
    onQueryChange,
    controlElements,
  }: {
    query: RuleGroupType;
    fields: Array<{ name: string }>;
    onQueryChange: (q: RuleGroupType) => void;
    controlElements?: { valueEditor?: React.ComponentType<ValueEditorProps> };
  }) => {
    const r = query.rules[0];
    const VE = controlElements?.valueEditor;
    const ruleVal: unknown = r && 'value' in r ? r.value : '';
    return (
      <div>
        <div data-testid="fields">{fields.map((f) => f.name).join(',')}</div>
        <div data-testid="rule-fields">{query.rules.map((x) => ('field' in x ? x.field : '')).join(',')}</div>
        <button
          type="button"
          onClick={() => {
            onQueryChange(
              h.nextQuery ?? { combinator: 'and', rules: [{ field: 'email', operator: 'exact', value: '' }] },
            );
          }}
        >
          pick-email
        </button>
        {r && 'field' in r && VE ? (
          <VE
            {...({
              field: r.field,
              operator: r.operator,
              value: ruleVal,
              fieldData: { name: r.field, label: r.field },
              schema: { fields: fields as Field[] },
              handleOnChange: (v: unknown) => {
                onQueryChange({ ...query, rules: [{ ...r, value: v }, ...query.rules.slice(1)] });
              },
            } as unknown as ValueEditorProps)}
          />
        ) : null}
      </div>
    );
  },
}));

import { BlockingEditor } from './BlockingEditor';

function resetBlockingEnv(): void {
  useUIStore.getState().resetUIStore();
  h.cols = ['first_name', 'email'];
  h.nextQuery = null;
  h.get.mockReset().mockResolvedValue([]);
  h.put.mockReset().mockResolvedValue([]);
  h.post.mockReset().mockResolvedValue({ valid: true, normalized_rules: [] });
}

describe('BlockingEditor column filtering & project switching', () => {
  beforeEach(resetBlockingEnv);

  it('filters __fuse_* and cluster columns, derives fields strictly, and passes vitest-axe', async () => {
    h.cols = ['first_name', '__fuse_uid', '__fuse_truth_cluster', 'cluster', 'surname'];
    const { container, rerender } = render(<BlockingEditor />);
    const fields = screen.getByTestId('fields').textContent ?? '';
    expect(fields).toContain('first_name');
    expect(fields).toContain('surname');
    expect(fields).not.toMatch(/__fuse_|cluster/);
    expect(await axe(container)).toHaveNoViolations();

    h.cols = ['first_name', 'email'];
    rerender(<BlockingEditor />);
    fireEvent.click(screen.getByText('pick-email'));
    expect(screen.getByTestId('rule-fields').textContent).toBe('email');
    h.cols = ['first_name', 'city'];
    rerender(<BlockingEditor />);
    await waitFor(() => expect(screen.getByTestId('rule-fields').textContent).toBe('first_name'));

    h.cols = [];
    h.get.mockResolvedValue([{ id: 'blk_1', rule_sql: 'l."company_name" = r."org_name"', description: 'Company', enabled: true, is_equi_join_anchored: true }]);
    act(() => {
      useUIStore.getState().setSelectedProject('proj_no_cols');
    });
    await waitFor(() => expect(screen.getByTestId('fields').textContent).toBe('company_name,org_name'));
  });

  it('reloads blocking rules on project switch and ignores stale A->B->A responses', async () => {
    let resolveRulesA1!: (v: unknown[]) => void;
    let resolveSuggestA1!: (v: Array<{ rule_sql: string; description: string }>) => void;
    let resolveValidateA1!: (v: { valid: boolean; normalized_rules: string[] }) => void;
    let rulesACalls = 0;
    let validateCalls = 0;
    h.get.mockImplementation((url: string) => {
      if (url === '/api/v1/blocking/rules') {
        if (useUIStore.getState().selectedProject === 'proj_b') {
          return Promise.resolve([{ id: 'blk_b', rule_sql: 'l."email" = r."email"', description: 'Rule B', enabled: true, is_equi_join_anchored: true }]);
        }
        rulesACalls += 1;
        return rulesACalls === 1
          ? new Promise((r) => { resolveRulesA1 = r; })
          : Promise.resolve([{ id: 'blk_a2', rule_sql: 'l."city" = r."city"', description: 'Rule A2', enabled: true, is_equi_join_anchored: true }]);
      }
      if (url === '/api/v1/blocking/suggestions') return new Promise((r) => { resolveSuggestA1 = r; });
      return Promise.resolve([]);
    });
    h.post.mockImplementation((url: string) => {
      if (url === '/api/v1/blocking/validate') {
        validateCalls += 1;
        return validateCalls === 1
          ? new Promise((r) => { resolveValidateA1 = r; })
          : Promise.resolve({ valid: true, normalized_rules: ['l."dob" = r."dob"'] });
      }
      return Promise.resolve({ results: [], total_cartesian_pairs: 100 });
    });

    act(() => {
      useUIStore.getState().setSelectedProject('proj_a');
    });
    render(<BlockingEditor />);
    fireEvent.click(screen.getByRole('button', { name: 'Suggest Rules' }));
    fireEvent.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_b');
    });
    expect(await screen.findByText('Rule B')).toBeInstanceOf(HTMLElement);
    act(() => {
      useUIStore.getState().setSelectedProject('proj_a');
    });
    expect(await screen.findByText('Rule A2')).toBeInstanceOf(HTMLElement);

    await act(async () => {
      resolveRulesA1([{ id: 'blk_a1', rule_sql: 'l."email" = r."email"', description: 'Stale Rule A1', enabled: true, is_equi_join_anchored: true }]);
      resolveSuggestA1([{ rule_sql: 'l."dob" = r."dob"', description: 'Stale Suggest A1' }]);
      resolveValidateA1({ valid: true, normalized_rules: ['l."first_name" = r."first_name"'] });
      await Promise.resolve();
    });
    expect(h.put).not.toHaveBeenCalled();
    expect(screen.getByText('Rule A2')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByText('Stale Rule A1')).toBeNull();
    expect(screen.queryByText('Stale Suggest A1')).toBeNull();
  });
});

describe('BlockingEditor optimistic PUT rollback & concurrent validation', () => {
  beforeEach(resetBlockingEnv);

  it('rolls back failed blocking PUTs and syncs out-of-order PUT completions', async () => {
    h.get.mockImplementation(async (url: string) => {
      if (url !== '/api/v1/blocking/rules') return [];
      return [
        { id: 'blk_1', rule_sql: 'l."email" = r."email"', description: 'Rule A', enabled: true, is_equi_join_anchored: true },
        { id: 'blk_2', rule_sql: 'l."city" = r."city"', description: 'Rule B', enabled: true, is_equi_join_anchored: true },
      ];
    });
    h.post.mockReset().mockResolvedValue({ results: [], total_cartesian_pairs: 100 });
    const deferred: Array<{ resolve: (v: unknown[]) => void; reject: (err: Error) => void }> = [];
    h.put.mockImplementation(
      () =>
        new Promise<unknown[]>((resolve, reject) => {
          deferred.push({ resolve, reject });
        }),
    );

    act(() => {
      useUIStore.getState().setSelectedProject('proj_ooo');
    });
    render(<BlockingEditor />);
    const switchA = (await screen.findByRole('switch', { name: 'Toggle rule Rule A' })) as HTMLInputElement;
    const switchB = screen.getByRole('switch', { name: 'Toggle rule Rule B' }) as HTMLInputElement;
    await waitFor(() => expect(h.post).toHaveBeenCalledWith('/api/v1/blocking/analyse', expect.any(Object)));
    h.post.mockClear();

    fireEvent.click(switchA);
    fireEvent.click(switchB);
    deferred[1]?.reject(new Error('500 Server Error'));
    await waitFor(() => {
      expect(switchA.checked).toBe(true);
      expect(switchB.checked).toBe(true);
    });

    deferred[0]?.resolve([]);
    await waitFor(() => {
      expect(switchA.checked).toBe(false);
      expect(switchB.checked).toBe(true);
    });
    expect(h.post).toHaveBeenCalledWith('/api/v1/blocking/analyse', {
      rules: [
        expect.objectContaining({ id: 'blk_1', enabled: false }),
        expect.objectContaining({ id: 'blk_2', enabled: true }),
      ],
    });
  });

  it('deduplicates concurrent Add Rule / Suggest Rules and ignores stale disabled-rule analyse responses', async () => {
    let resolveValidate1!: (v: { valid: boolean; normalized_rules: string[] }) => void;
    let resolveValidate2!: (v: { valid: boolean; normalized_rules: string[] }) => void;
    let resolveSuggest!: (v: Array<{ rule_sql: string; description: string }>) => void;
    const analyseDeferred: Array<
      (v: { results: Array<{ rule_id: string; pair_count: number }>; total_cartesian_pairs: number }) => void
    > = [];
    let validateCall = 0;

    h.get.mockImplementation((url: string) => {
      if (url === '/api/v1/blocking/rules') {
        return Promise.resolve([
          {
            id: 'blk_1',
            rule_sql: 'l."email" = r."email"',
            description: 'Rule A',
            enabled: true,
            is_equi_join_anchored: true,
          },
        ]);
      }
      if (url === '/api/v1/blocking/suggestions') return new Promise((r) => { resolveSuggest = r; });
      return Promise.resolve([]);
    });
    h.post.mockImplementation((url: string) => {
      if (url === '/api/v1/blocking/validate') {
        validateCall += 1;
        if (validateCall === 1) return new Promise((r) => { resolveValidate1 = r; });
        if (validateCall === 2) return new Promise((r) => { resolveValidate2 = r; });
        return Promise.resolve({ valid: true, normalized_rules: ['l."dob" = r."dob"'] });
      }
      return new Promise((r) => { analyseDeferred.push(r); });
    });

    act(() => {
      useUIStore.getState().setSelectedProject('proj_async');
    });
    render(<BlockingEditor />);
    const switchA = (await screen.findByRole('switch', { name: 'Toggle rule Rule A' })) as HTMLInputElement;
    await waitFor(() => expect(analyseDeferred).toHaveLength(1));
    await act(async () => {
      analyseDeferred[0]?.({ results: [{ rule_id: 'blk_1', pair_count: 420 }], total_cartesian_pairs: 1000 });
    });

    fireEvent.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));
    fireEvent.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));
    fireEvent.click(switchA);
    await act(async () => {
      resolveValidate1({ valid: true, normalized_rules: ['l."first_name" = r."first_name"'] });
      await Promise.resolve();
      resolveValidate2({ valid: true, normalized_rules: ['l."first_name" = r."first_name"'] });
      await Promise.resolve();
    });
    await waitFor(() => expect(screen.getAllByText('Exact first_name')).toHaveLength(1));

    fireEvent.click(screen.getByRole('button', { name: 'Suggest Rules' }));
    fireEvent.click(screen.getByRole('button', { name: 'Delete Exact first_name' }));
    await act(async () => {
      resolveSuggest([{ rule_sql: 'l."dob" = r."dob"', description: 'Suggest DOB' }, { rule_sql: 'l."email" = r."email"', description: 'Duplicate Email' }]);
      await Promise.resolve();
    });
    await waitFor(() => expect(screen.getByText('Suggest DOB')).toBeInstanceOf(HTMLElement));
    expect(screen.queryByText('Duplicate Email')).toBeNull();
  });
});

describe('BlockingEditor SQL compilation, skew warnings, explode arrays & link_only reduction', () => {
  beforeEach(resetBlockingEnv);

  it('supports custom SQL composer, swapped partner column, and nested OR queryToBlockingSql', async () => {
    const user = userEvent.setup();
    const errSpy = vi.spyOn(showToast, 'error').mockImplementation(() => '');
    const infoSpy = vi.spyOn(showToast, 'info').mockImplementation(() => '');
    h.cols = ['first_name', 'email', 'city'];
    h.post
      .mockReset()
      .mockResolvedValueOnce({ valid: false, normalized_rules: [], error: 'Missing anchor' })
      .mockRejectedValueOnce(new Error('net'))
      .mockResolvedValueOnce({ valid: true, normalized_rules: ['l."email" = r."email"', 'l."first_name" = r."first_name"'] })
      .mockResolvedValue({ valid: true, normalized_rules: ['l."first_name" = r."city"'] });

    render(<BlockingEditor />);
    await user.click(screen.getByRole('button', { name: 'Toggle custom SQL blocking composer' }));
    const input = screen.getByRole('textbox', { name: 'Custom blocking SQL input' });
    for (const [sql, msg] of [
      ['   ', 'Blocking rule cannot be empty.'],
      ['l.a != r.a', 'Missing anchor'],
      ['l.a = r.a', 'Unable to validate blocking SQL.'],
    ] as const) {
      fireEvent.change(input, { target: { value: sql } });
      fireEvent.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));
      await waitFor(() => expect(errSpy).toHaveBeenCalledWith(msg));
    }

    fireEvent.change(input, { target: { value: 'l."email" = r."email" OR l."first_name" = r."first_name"' } });
    fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true });
    await waitFor(() => expect(infoSpy).toHaveBeenCalledWith('Split top-level OR into 2 blocking passes.'));

    h.nextQuery = { combinator: 'and', rules: [{ field: 'first_name', operator: 'swapped', value: '' }] };
    fireEvent.click(screen.getByText('pick-email'));
    fireEvent.change(screen.getByLabelText('Swapped partner column'), { target: { value: 'city' } });
    fireEvent.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));
    await waitFor(() => expect(h.post).toHaveBeenCalledWith('/api/v1/blocking/validate', { rule_sql: 'l."first_name" = r."city" AND l."city" = r."first_name"' }));

    h.nextQuery = {
      combinator: 'or',
      rules: [
        { field: 'first_name', operator: 'prefix3', value: '' },
        { combinator: 'and', rules: [{ field: 'email', operator: 'dmetaphone', value: '' }, { field: 'city', operator: 'token_sort', value: '' }] },
        { field: 'city', operator: 'soundex', value: '' },
        { field: 'city', operator: 'array_intersect', value: '' },
      ],
    };
    fireEvent.click(screen.getByText('pick-email'));
    fireEvent.click(screen.getByRole('button', { name: 'Add Anchored Rule' }));
    await waitFor(() => {
      const validateSqls = h.post.mock.calls
        .filter((call) => call[0] === '/api/v1/blocking/validate')
        .map((call) => (call[1] as { rule_sql?: string } | undefined)?.rule_sql ?? '');
      expect(validateSqls.some((sql) => sql.includes('fuse_double_metaphone'))).toBe(true);
    });
    errSpy.mockRestore();
    infoSpy.mockRestore();
  });

  it('displays skew badges, cumulative VegaChart, arrays_to_explode, and link_only reduction guard', async () => {
    h.cols = ['first_name', 'city', 'tags'];
    h.embed.mockClear();
    h.get.mockImplementation(async (url: string) =>
      url === '/api/v1/blocking/rules'
        ? [
            { id: 'blk_city', rule_sql: 'l."city" = r."city"', description: 'Exact city', enabled: true, is_equi_join_anchored: true },
            { id: 'blk_fn', rule_sql: 'l."first_name" = r."first_name"', description: 'Exact first_name', enabled: true, is_equi_join_anchored: true },
          ]
        : [],
    );
    h.post.mockReset().mockImplementation(async (url: string) => {
      if (url === '/api/v1/blocking/validate') return { valid: true, normalized_rules: ['l."tags" = r."tags"'] };
      return {
        results: [
          { rule_id: 'blk_city', pair_count: 300, skew_estimate: 0.25 },
          { rule_id: 'blk_fn', pair_count: 150, skew_estimate: 0.08 },
        ],
        cumulative_pair_count: 380,
        total_possible_pairs: 1000,
        chart_spec: { mark: 'bar', data: { values: [{ blocking_rule: 'l."city" = r."city"', cumulative_comparison_count: 300 }] } },
      };
    });

    act(() => {
      useUIStore.getState().setSelectedProject('proj_skew');
    });
    render(<BlockingEditor />);
    expect(await screen.findByText('High Skew (25.0%)')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Skew Warning (8.0%)')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('380 pairs')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('62.00%')).toBeInstanceOf(HTMLElement);
    await waitFor(() => expect(h.embed).toHaveBeenCalled());

    fireEvent.click(screen.getByRole('button', { name: 'Configure explode arrays for Exact city' }));
    fireEvent.click(await screen.findByPlaceholderText('None'));
    const tagOpts = await screen.findAllByRole('option', { name: 'tags' });
    fireEvent.click(tagOpts[tagOpts.length - 1]!);
    await waitFor(() =>
      expect(h.put).toHaveBeenCalledWith('/api/v1/blocking/rules', expect.arrayContaining([expect.objectContaining({ id: 'blk_city', arrays_to_explode: ['tags'] })])),
    );

    h.post.mockResolvedValue({ results: [{ rule_id: 'blk_city', pair_count: 200 }], cumulative_pair_count: 200 });
    act(() => {
      useUIStore.getState().setSelectedProject('proj_link_only_no_server', {
        id: 'proj_link_only_no_server',
        name: 'Link Only',
        path: 'C:/lo',
        linkMode: 'link_only',
        activeModelVersion: null,
        isModelApplied: false,
        hasSources: true,
        isProfiled: true,
        isNormalized: true,
        hasModel: false,
        hasPredictions: false,
        hasClusters: false,
        labelCount: 0,
        totalRows: 100,
      });
    });
    await waitFor(() => expect(screen.getByText('0.00%')).toBeInstanceOf(HTMLElement));
  });
});

describe('BlockingEditor analysis error surfacing & fuse:save-active (W3-S5-06)', () => {
  beforeEach(resetBlockingEnv);

  it('surfaces /api/v1/blocking/analyse errors in blocking-analysis-error alert without silently retaining stale counts', async () => {
    h.cols = ['first_name'];
    h.get.mockImplementation(async (url: string) =>
      url === '/api/v1/blocking/rules'
        ? [{ id: 'blk_bad', rule_sql: 'l."missing_col" = r."missing_col"', description: 'Broken Rule', enabled: true, is_equi_join_anchored: true }]
        : [],
    );
    h.post.mockRejectedValueOnce(new Error('Binder Error: Referenced column "missing_col" not found'));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_analyse_err');
    });
    const { container } = render(<BlockingEditor />);
    const addRuleBtn = screen.getByRole('button', { name: 'Add Anchored Rule' });
    expect(['light', 'default']).toContain(addRuleBtn.getAttribute('data-variant'));
    const alert = await screen.findByTestId('blocking-analysis-error');
    const ruleCode = container.querySelector('code');
    expect(ruleCode?.className ?? '').toContain('truncate');
    expect(ruleCode?.className ?? '').toContain('max-w-[280px]');
    expect(ruleCode?.getAttribute('title')).toBe('l."missing_col" = r."missing_col"');
    expect(alert.textContent).toContain('Binder Error: Referenced column "missing_col" not found');
    expect(await axe(container)).toHaveNoViolations();
  });

  it('handles fuse:save-active (Ctrl+S) in visual and custom SQL modes and suppresses when disabled or modal open (W3-S5-06)', async () => {
    const user = userEvent.setup();
    h.cols = ['first_name', 'email'];
    h.get.mockImplementation(async (url: string) =>
      url === '/api/v1/blocking/rules'
        ? [{ id: 'blk_1', rule_sql: 'l."first_name" = r."first_name"', description: 'Exact first_name', enabled: true, is_equi_join_anchored: true }]
        : [],
    );
    h.post.mockImplementation(async (url: string, body: unknown) => {
      if (url === '/api/v1/blocking/validate') {
        const sql = (body as { rule_sql?: string } | undefined)?.rule_sql ?? '';
        return { valid: true, normalized_rules: [sql] };
      }
      return { results: [], total_cartesian_pairs: 100 };
    });

    act(() => {
      useUIStore.getState().setSelectedProject('proj_save_blk');
    });
    const { rerender } = render(<BlockingEditor />);
    await screen.findByText('Exact first_name');

    // Visual mode Ctrl+S persists current rules
    const saveEv1 = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(saveEv1);
    expect(saveEv1.defaultPrevented).toBe(true);
    await waitFor(() =>
      expect(h.put).toHaveBeenCalledWith(
        '/api/v1/blocking/rules',
        [expect.objectContaining({ id: 'blk_1', rule_sql: 'l."first_name" = r."first_name"' })],
      ),
    );
    h.put.mockClear();

    // Modified custom SQL mode Ctrl+S validates and adds rule
    await user.click(screen.getByRole('button', { name: 'Toggle custom SQL blocking composer' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Custom blocking SQL input' }), {
      target: { value: 'l."email" = r."email"' },
    });
    const saveEv2 = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(saveEv2);
    expect(saveEv2.defaultPrevented).toBe(true);
    await waitFor(() =>
      expect(h.put).toHaveBeenCalledWith(
        '/api/v1/blocking/rules',
        expect.arrayContaining([
          expect.objectContaining({ id: 'blk_1' }),
          expect.objectContaining({ rule_sql: 'l."email" = r."email"', description: 'Custom SQL rule' }),
        ]),
      ),
    );
    h.put.mockClear();

    // Soft-locked (disabled) and open modal suppress fuse:save-active
    rerender(<BlockingEditor disabled />);
    const disabledEv = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(disabledEv);
    expect(disabledEv.defaultPrevented).toBe(false);
    expect(h.put).not.toHaveBeenCalled();

    rerender(<BlockingEditor disabled={false} />);
    useUIStore.getState().openModal('shortcuts');
    const modalEv = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(modalEv);
    expect(modalEv.defaultPrevented).toBe(false);
    expect(h.put).not.toHaveBeenCalled();
  });
});
