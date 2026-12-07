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
      onLevelsChange,
    }: {
      columnType?: string;
      levels: ComparisonLevelItem[];
      onLevelsChange: (next: ComparisonLevelItem[]) => void;
    }) => (
      <div>
        <div data-testid="level-count">{levels.length}</div>
        <div data-testid="column-type">{columnType ?? ''}</div>
        <button
          type="button"
          onClick={() => {
            onLevelsChange([
              ...levels,
              actual.mapRawLevel(
                { sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Extra' },
                levels.length,
              ),
            ]);
          }}
        >
          add-level
        </button>
      </div>
    ),
  };
});

import { ComparisonBuilder } from './ComparisonBuilder';
import type { ComparisonLevelItem } from './ComparisonLevelEditor';

function resetComparisonMocks(): void {
  useUIStore.getState().resetUIStore();
  h.get.mockReset();
  h.post.mockReset();
  h.put.mockReset().mockResolvedValue([]);
}

describe('ComparisonBuilder project switching & optimistic PUT rollback', () => {
  beforeEach(resetComparisonMocks);

  it('yields empty levels when unconfigured, reloads on project switch, and keeps selection on late GET', async () => {
    const user = userEvent.setup();
    h.cols = [];
    h.get.mockImplementation(async (url: string) => {
      if (url !== '/api/v1/comparisons') return [];
      return useUIStore.getState().selectedProject === 'proj_b'
        ? [{ output_column_name: 'city_b', comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }] }]
        : [
            {
              output_column_name: 'first_name',
              comparison_levels: [
                { sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Exact' },
                { sql_condition: 'ELSE', label_for_charts: 'Else' },
              ],
            },
          ];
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
      if (url === '/api/v1/comparisons') {
        return new Promise((resolve) => {
          resolveComparisons = resolve;
        });
      }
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
});

describe('ComparisonBuilder optimistic PUT rollback & out-of-order resync', () => {
  beforeEach(resetComparisonMocks);

  it('rolls back levels on 422 PUT failure and preserves new column levels across column switch', async () => {
    h.cols = [];
    h.get.mockResolvedValue([
      {
        output_column_name: 'first_name',
        comparison_levels: [
          { sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL', label_for_charts: 'Null', is_null_level: true },
          { sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Exact' },
          { sql_condition: 'ELSE', label_for_charts: 'Else' },
        ],
      },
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
      {
        output_column_name: 'first_name',
        comparison_levels: [
          { sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL', label_for_charts: 'Null', is_null_level: true },
          { sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Exact' },
          { sql_condition: 'ELSE', label_for_charts: 'Else' },
        ],
      },
      { output_column_name: 'city', comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }] },
    ]);
    const deferred: Array<{ resolve: (v: unknown[]) => void; reject: (err: Error) => void }> = [];
    h.put.mockImplementation(
      () =>
        new Promise<unknown[]>((resolve, reject) => {
          deferred.push({ resolve, reject });
        }),
    );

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

  it('loads /palette & /templates, compiles with partner_column, and applies a template', async () => {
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
              {
                output_column_name: 'first_name',
                comparison_levels: [
                  { sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL', label_for_charts: 'Null', is_null_level: true },
                  { sql_condition: 'ELSE', label_for_charts: 'Else' },
                ],
              },
              {
                output_column_name: 'dob',
                comparison_levels: [
                  { sql_condition: '"dob_l" IS NULL OR "dob_r" IS NULL', label_for_charts: 'Null', is_null_level: true },
                  { sql_condition: 'ELSE', label_for_charts: 'Else' },
                ],
              },
            ],
          },
        ];
      }
      return [
        {
          output_column_name: 'first_name',
          comparison_levels: [
            { sql_condition: '"first_name_l" IS NULL OR "first_name_r" IS NULL', label_for_charts: 'Null', is_null_level: true },
            { sql_condition: '"first_name_l" = "first_name_r"', label_for_charts: 'Exact' },
            { sql_condition: 'ELSE', label_for_charts: 'Else' },
          ],
        },
        { output_column_name: 'city', comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }] },
      ];
    });
    h.post.mockResolvedValue({
      output_column_name: 'first_name_surname',
      comparison_description: 'Forename + Surname',
      comparison_levels: [
        {
          sql_condition: '("first_name_l" IS NULL OR "first_name_r" IS NULL) AND ("surname_l" IS NULL OR "surname_r" IS NULL)',
          label_for_charts: 'Null',
          is_null_level: true,
        },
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

    await waitFor(() =>
      expect((screen.getByLabelText('Comparison template') as HTMLInputElement).value).toBe(
        'Person Demographic Template',
      ),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Apply Template' }));

    await waitFor(() => {
      expect(h.put).toHaveBeenCalledTimes(2);
      expect(screen.getByRole('option', { name: /dob/i })).toBeInstanceOf(HTMLElement);
    });
  });
});

describe('ComparisonBuilder empty state, offline /palette & params validation', () => {
  beforeEach(resetComparisonMocks);

  it('handles empty-columns state, /palette failures, JSON params validation, and column removal', async () => {
    h.cols = [];
    h.get.mockResolvedValue([]);
    act(() => {
      useUIStore.getState().setSelectedProject('proj_empty');
    });
    const { unmount } = render(<ComparisonBuilder />);
    expect(await screen.findByText('Ingest a source table to configure column comparisons.')).toBeInstanceOf(
      HTMLElement,
    );
    expect((screen.getByRole('button', { name: 'Compile Comparator' }) as HTMLButtonElement).disabled).toBe(true);
    unmount();

    h.cols = ['first_name', 'surname'];
    h.get.mockImplementation(async (url: string) => {
      if (url === '/api/v1/comparisons/palette' || url === '/api/v1/comparisons/templates') throw new Error('Offline');
      if (url === '/api/v1/comparisons') {
        return [
          {
            output_column_name: 'first_name',
            comparison_description: 'Saved desc',
            comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }],
          },
        ];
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

describe('ComparisonBuilder output_column_name keying, Splink JSON modal & clipboard', () => {
  beforeEach(resetComparisonMocks);

  it('keys ForenameSurnameComparison under output_column_name, invalidates queries, and opens JSON modal', async () => {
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
        {
          sql_condition: '("first_name_l" IS NULL OR "first_name_r" IS NULL) AND ("surname_l" IS NULL OR "surname_r" IS NULL)',
          label_for_charts: 'Null',
          is_null_level: true,
        },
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
    await waitFor(() =>
      expect(screen.getByRole('option', { name: /first_name_surname/i })).toBeInstanceOf(HTMLElement),
    );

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

  it('shows error toast instead of false-positive success when clipboard copy fails (F-013)', async () => {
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

describe('ComparisonBuilder roving listbox keyboard navigation', () => {
  beforeEach(resetComparisonMocks);

  it('implements roving tabIndex and ArrowUp/ArrowDown/Home/End keyboard navigation on listbox', async () => {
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

describe('ComparisonBuilder error paths, empty compile, and fuse:save-active shortcut', () => {
  beforeEach(resetComparisonMocks);

  it('handles GET error, empty/failed compile, settings-json error + close, and fuse:save-active shortcut', async () => {
    const user = userEvent.setup();
    const probSpy = vi.spyOn(showToast, 'problem');
    const errSpy = vi.spyOn(showToast, 'error');

    // Initial GET failure surfaces problem toast
    h.cols = ['first_name', 'city'];
    h.get.mockImplementation(async (url: string) => {
      if (url === '/api/v1/comparisons') throw new Error('load failed');
      if (url === '/api/v1/comparisons/settings-json') throw new Error('json failed');
      return [];
    });
    act(() => {
      useUIStore.getState().setSelectedProject('proj_err_cmp');
    });
    const { unmount } = render(<ComparisonBuilder />);
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('Failed to load comparisons', expect.any(Error)));

    // Open Splink JSON modal -> error path -> close modal
    await user.click(screen.getByTestId('view-splink-json-btn'));
    await waitFor(() => expect(screen.getByText(/json failed/i)).toBeInstanceOf(HTMLElement));
    await user.click(screen.getByRole('button', { name: /Close/i }));
    unmount();

    // Empty compile result, failed compile, and fuse:save-active event
    h.cols = ['first_name', 'surname'];
    h.get.mockImplementation(async (url: string) => {
      if (url === '/api/v1/comparisons') {
        return [
          {
            output_column_name: 'first_name',
            comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }],
          },
        ];
      }
      if (url === '/api/v1/profile') return { columns: [{ name: 'first_name', dtype: 'VARCHAR' }] };
      return [];
    });
    h.post.mockResolvedValueOnce({ comparison_levels: [] }).mockRejectedValueOnce(new Error('compile boom'));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_save_evt');
    });
    render(<ComparisonBuilder />);
    await waitFor(() => expect(screen.getByTestId('level-count').textContent).toBe('1'));

    await user.click(screen.getByRole('button', { name: 'Compile Comparator' }));
    await waitFor(() =>
      expect(errSpy).toHaveBeenCalledWith('Compiled comparator returned no comparison levels.'),
    );

    await user.click(screen.getByRole('button', { name: 'Compile Comparator' }));
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('Failed to compile comparator', expect.any(Error)));

    // Trigger fuse:save-active -> persists current levels via PUT
    const ev = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(ev);
    expect(ev.defaultPrevented).toBe(true);
    await waitFor(() => expect(h.put).toHaveBeenCalledTimes(1));
  });

  it('displays opt-in org scope note when org_simhash_branch_template is selected', async () => {
    h.cols = ['company_name', 'company_name_s2br'];
    h.get.mockImplementation(async (url: string) => {
      if (url === '/api/v1/comparisons/templates') {
        return [
          {
            id: 'org_simhash_branch_template',
            name: 'Org S2_br SimHash + Branch Gate (Opt-In)',
            description: 'Multi-token org/company names only — do not use for person names or short prefix memos.',
            columns: ['company_name', 'company_name_s2br'],
            comparisons: [
              {
                output_column_name: 'company_name',
                comparison_levels: [{ sql_condition: 'ELSE', label_for_charts: 'Else' }],
              },
            ],
          },
        ];
      }
      return [];
    });
    act(() => {
      useUIStore.getState().setSelectedProject('proj_s2br_tmpl');
    });
    render(<ComparisonBuilder />);
    const note = await screen.findByTestId('org-simhash-template-note');
    expect(note.textContent).toContain('Multi-token org/company names only');
  });
});
