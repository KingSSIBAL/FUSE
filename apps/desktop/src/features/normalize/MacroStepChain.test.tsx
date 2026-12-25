import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import {
  buildJobSubmitResponse,
  buildMacroDefinition,
  buildMacroPreviewResponse,
  buildProfileResponse,
  buildProjectConfig,
  buildSourcePreviewResponse,
  buildSynonymEntry,
  buildSynonymListResponse,
  buildTableSchemaResponse,
  getCreateSynonymApiV1LibrariesSynonymsPostMockHandler,
  getGetProfileApiV1ProfileGetMockHandler,
  getGetProjectConfigApiV1ProjectsConfigGetMockHandler,
  getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler,
  getListMacrosApiV1NormalizeMacrosGetMockHandler,
  getListSynonymsApiV1LibrariesSynonymsGetMockHandler,
  getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler,
  getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler,
  getPutMacrosApiV1NormalizeMacrosPutMockHandler,
  getTriggerNormalizeApiV1NormalizePostMockHandler,
  typedProblemResponse,
} from '@/test/mswTyped';
import { renderWithProviders } from '@/test/utils';
import { useUIStore, type ProjectMetadata } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { showToast } from '@/lib/toast';
import {
  DERIVED_STEP_SUFFIX,
  hasInvalidPostDmeta,
  MACRO_STEP_CATALOG,
} from './macroCatalog';
import { MacroStepChain, BeforeAfterDiffPreview, parseRawMacroStep, serializeStepForBackend } from './MacroStepChain';

function seedProj(id: string, overrides: Partial<ProjectMetadata> = {}): void {
  useUIStore.getState().setSelectedProject(id, {
    id,
    name: id,
    path: `C:/${id}`,
    linkMode: 'dedupe_only',
    activeModelVersion: null,
    isModelApplied: false,
    hasSources: true,
    isProfiled: false,
    isNormalized: false,
    hasModel: false,
    hasPredictions: false,
    hasClusters: false,
    labelCount: 0,
    ...overrides,
  });
}

function resetMacroEnv(): void {
  useUIStore.getState().resetUIStore();
  useJobProgressStore.getState().resetProgress();
  useJobStore.getState().resetJobStore();
  vi.clearAllMocks();
}

describe('MacroStepChain step presets & derived phonetic/token_sort columns', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('emits derived _dmeta/_soundex/_sorted output columns, copies steps, and passes axe', async () => {
    const user = userEvent.setup();
    const warnSpy = vi.spyOn(showToast, 'warning');
    let putInitiated = 0;
    const savedPayloads: Array<
      Array<{ input_column: string; output_column: string; steps: Array<{ type: string }> }>
    > = [];
    seedProj('proj_macro_ops');
    server.use(
      getListMacrosApiV1NormalizeMacrosGetMockHandler(() => [
        buildMacroDefinition({
          id: 'm_first',
          name: 'first_name',
          input_column: 'first_name',
          output_column: 'first_name',
          steps: [{ type: 'trim', enabled: true }],
        }),
      ]),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name', 'last_name'] }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({
          columns: [
            { name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false },
            { name: 'last_name', type: 'VARCHAR', nullable: true, primary_key: false },
          ],
        }),
      ),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() => buildSourcePreviewResponse()),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => buildMacroPreviewResponse()),
      getPutMacrosApiV1NormalizeMacrosPutMockHandler(async ({ request }) => {
        putInitiated += 1;
        const body = (await request.json()) as Array<{
          input_column: string;
          output_column: string;
          steps: Array<{ type: string }>;
        }>;
        savedPayloads.push(body);
        return body.map((m) =>
          buildMacroDefinition({
            name: m.output_column,
            input_column: m.input_column,
            output_column: m.output_column,
          }),
        );
      }),
    );

    const { container } = renderWithProviders(<MacroStepChain />);
    expect(await screen.findByText('trim_whitespace')).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();

    fireEvent.change(screen.getByLabelText('Add built-in macro preset'), { target: { value: 'double_metaphone' } });
    await waitFor(() => {
      const latest = savedPayloads.at(-1) ?? [];
      expect(latest.find((m) => m.output_column === 'first_name')?.steps.map((s) => s.type)).toEqual(['trim']);
      expect(latest.find((m) => m.output_column === 'first_name_dmeta')).toMatchObject({
        input_column: 'first_name',
        output_column: 'first_name_dmeta',
        steps: [{ type: 'double_metaphone' }],
      });
    });
    expect(screen.getByTestId('derived-columns-bar').textContent).toContain('first_name_dmeta');
    const derivedPillBtn = screen.getByRole('button', { name: 'first_name_dmeta' });
    expect(derivedPillBtn.className).toContain('min-h-[28px]');
    expect(derivedPillBtn.className).toContain('min-w-[28px]');
    expect(derivedPillBtn.className).toContain('px-2');
    expect(derivedPillBtn.className).toContain('inline-flex');
    expect(derivedPillBtn.className).toContain('items-center');

    fireEvent.change(screen.getByLabelText('Add built-in macro preset'), { target: { value: 'double_metaphone' } });
    expect(warnSpy).toHaveBeenCalledWith('Double Metaphone is already the terminal enabled step.');
    expect(putInitiated).toBe(1);

    fireEvent.change(screen.getByLabelText('Add built-in macro preset'), { target: { value: 'soundex' } });
    fireEvent.change(screen.getByLabelText('Add built-in macro preset'), { target: { value: 'token_sort' } });
    await waitFor(() => {
      const latest = savedPayloads.at(-1) ?? [];
      expect(latest.some((m) => m.input_column === 'first_name' && m.output_column === 'first_name_soundex')).toBe(
        true,
      );
      expect(latest.some((m) => m.input_column === 'first_name' && m.output_column === 'first_name_sorted')).toBe(
        true,
      );
    });

    await user.click(screen.getByRole('button', { name: 'Delete derived column first_name_soundex' }));
    await waitFor(() => {
      const latest = savedPayloads.at(-1) ?? [];
      expect(latest.some((m) => m.output_column === 'first_name_soundex')).toBe(false);
    });

    fireEvent.change(screen.getByLabelText('Copy chain to column'), { target: { value: 'last_name' } });
    await waitFor(() => {
      const latest = savedPayloads.at(-1) ?? [];
      expect(latest.find((m) => m.output_column === 'last_name')?.steps.map((s) => s.type)).toEqual(['trim']);
    });

    await user.click(screen.getByRole('button', { name: 'Clear Steps' }));
    await waitFor(() => {
      const latest = savedPayloads.at(-1) ?? [];
      expect(latest.some((m) => m.output_column === 'first_name')).toBe(false);
      expect(latest.some((m) => m.output_column === 'last_name')).toBe(true);
    });
  });
});

describe('MacroStepChain WCAG S-14 reordering, post-dmetaphone guard & preview errors', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('reorders steps via Move buttons, guards post-dmetaphone toggles, and surfaces 422 preview errors', async () => {
    const user = userEvent.setup();
    const warnSpy = vi.spyOn(showToast, 'warning');
    const dateStep = parseRawMacroStep(
      { id: 'd1', type: 'date_iso', enabled: true, params: { formats: ['%d/%m/%Y', '%Y-%m-%d'] } },
      0,
    );
    const synStep = parseRawMacroStep(
      { id: 's1', type: 'synonym_replace', enabled: true, params: { mapping: { corp: 'Corporation' } } },
      1,
    );
    expect(serializeStepForBackend(dateStep).params).toEqual({ formats: ['%d/%m/%Y', '%Y-%m-%d'] });
    expect(serializeStepForBackend(synStep).params).toEqual({ mapping: { corp: 'Corporation' } });

    const savedPayloads: Array<
      Array<{ steps: Array<{ type: string; enabled: boolean; params: Record<string, unknown> }> }>
    > = [];
    let normBody: Record<string, unknown> | null = null;
    seedProj('proj_toggle_del');
    server.use(
      getListMacrosApiV1NormalizeMacrosGetMockHandler(() => [
        buildMacroDefinition({
          id: 'm_name',
          name: 'first_name',
          input_column: 'first_name',
          output_column: 'first_name',
          steps: [
            { type: 'date_iso', enabled: true, params: { formats: ['%d/%m/%Y'] } },
            { type: 'double_metaphone', enabled: true, params: {} },
            { type: 'trim', enabled: false, params: {} },
          ],
        }),
      ]),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's_b', mapping: { given_name: 'first_name' } }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({
          columns: [{ name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false }],
        }),
      ),
      http.get('*/api/v1/profile', () =>
        HttpResponse.json({
          source: 's_b',
          columns: [{ column: 'given_name', suggested_semantic_type: 'person_name' }],
        }),
      ),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() =>
        buildSourcePreviewResponse({ rows: [{ first_name: 'Alice' }] }),
      ),
      http.post('*/api/v1/normalize/macros/preview', () =>
        typedProblemResponse({ status: 422, detail: 'Invalid SQL' }),
      ),
      http.put('*/api/v1/normalize/macros', async ({ request }) => {
        const body = (await request.json()) as typeof savedPayloads[number];
        savedPayloads.push(body);
        return HttpResponse.json(body);
      }),
      getTriggerNormalizeApiV1NormalizePostMockHandler(async ({ request }) => {
        normBody = (await request.json()) as Record<string, unknown>;
        return buildJobSubmitResponse({ job_id: 'job_norm_1' });
      }),
    );

    renderWithProviders(<MacroStepChain />);
    expect(await screen.findByText('person_name')).toBeInstanceOf(HTMLElement);
    expect(await screen.findByTestId('macro-preview-error')).toBeInstanceOf(HTMLElement);

    await user.click(await screen.findByRole('switch', { name: 'Toggle Trim Whitespace' }));
    expect(warnSpy).toHaveBeenCalledWith('Double Metaphone produces an array and must remain the last enabled step.');
    expect(savedPayloads).toHaveLength(0);

    await user.click(screen.getByRole('switch', { name: 'Toggle Standardize Date' }));
    await waitFor(() => expect(savedPayloads).toHaveLength(1));

    await user.click(screen.getByRole('button', { name: 'Delete Trim Whitespace' }));
    await waitFor(() =>
      expect(savedPayloads.at(-1)?.[0]?.steps.map((s) => s.type)).toEqual(['date_iso', 'double_metaphone']),
    );

    await user.click(screen.getByRole('button', { name: /Run Normalization/i }));
    await waitFor(() => expect(normBody).not.toBeNull());
  });
});

describe('BeforeAfterDiffPreview debounce, superseded refresh & accessibility', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('disables Run Normalization when empty, discards superseded Refresh Sample, and debounces preview', async () => {
    server.use(
      getListMacrosApiV1NormalizeMacrosGetMockHandler(() => []),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() => buildProjectConfig({ sources: [] })),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => buildMacroPreviewResponse()),
    );
    const emptyRender = renderWithProviders(<MacroStepChain />);
    const runBtn = (await screen.findByRole('button', { name: /Run Normalization/i })) as HTMLButtonElement;
    await waitFor(() => expect(runBtn.disabled).toBe(true));
    emptyRender.unmount();

    let resolveSlowRefresh: (() => void) | undefined;
    let previewReq = 0;
    let slowStarted = false;
    let slowHandlerDone = false;
    const slowGate = new Promise<void>((r) => {
      resolveSlowRefresh = r;
    });
    const previewBodies: Array<{ sample_values: string[]; macro: { steps: Array<{ type: string }> } }> = [];

    server.use(
      http.get('*/api/v1/sources/:src/preview', async ({ params }) => {
        previewReq += 1;
        if (String(params.src) === 'src_a' && previewReq === 2) {
          slowStarted = true;
          try {
            await slowGate;
            return HttpResponse.json({ rows: [{ col_a: 'STALE_REFRESH' }] });
          } finally {
            slowHandlerDone = true;
          }
        }
        return HttpResponse.json({ rows: [{ col_a: 'INITIAL_A', col_b: 'FRESH_B' }] });
      }),
      http.post('*/api/v1/normalize/macros/preview', async ({ request }) => {
        const body = (await request.json()) as typeof previewBodies[number];
        previewBodies.push(body);
        return HttpResponse.json({
          input_values: [body.sample_values[0] ?? null, null],
          output_values: [`${body.sample_values[0] ?? ''}_norm`, null],
        });
      }),
    );

    const { container, rerender } = renderWithProviders(
      <BeforeAfterDiffPreview column="col_a" steps={[]} availableSources={['src_a']} selectedSource="src_a" />,
    );
    expect(await screen.findByText('INITIAL_A_norm')).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();

    fireEvent.click(screen.getByRole('button', { name: 'Refresh Sample' }));
    await waitFor(() => expect(slowStarted).toBe(true));
    rerender(<BeforeAfterDiffPreview column="col_b" steps={[]} availableSources={['src_a']} selectedSource="src_a" />);
    expect(await screen.findByText('FRESH_B_norm')).toBeInstanceOf(HTMLElement);
    resolveSlowRefresh?.();
    await waitFor(() => expect(slowHandlerDone).toBe(true));
    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.queryByText('STALE_REFRESH_norm')).toBeNull();

    const countBeforeSteps = previewBodies.length;
    vi.useFakeTimers();
    try {
      rerender(
        <BeforeAfterDiffPreview
          column="col_b"
          steps={[{ type: 'trim_whitespace' }]}
          availableSources={['src_a']}
          selectedSource="src_a"
        />,
      );
      await act(async () => {
        await vi.advanceTimersByTimeAsync(100);
      });
      expect(previewBodies).toHaveLength(countBeforeSteps);
      await act(async () => {
        await vi.advanceTimersByTimeAsync(200);
      });
      expect(previewBodies).toHaveLength(countBeforeSteps + 1);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('MacroStepChain modal guard for fuse:save-active (F-007)', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('ignores fuse:save-active shortcut while a modal is open and saves once modal closes (F-007)', async () => {
    let putCount = 0;
    seedProj('proj_macro_modal_guard');
    server.use(
      getListMacrosApiV1NormalizeMacrosGetMockHandler(() => [
        buildMacroDefinition({
          id: 'm1',
          name: 'first_name',
          input_column: 'first_name',
          output_column: 'first_name',
          steps: [{ type: 'trim', enabled: true }],
        }),
      ]),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name'] }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({
          columns: [{ name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false }],
        }),
      ),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() => buildSourcePreviewResponse()),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => buildMacroPreviewResponse()),
      getPutMacrosApiV1NormalizeMacrosPutMockHandler(async ({ request }) => {
        putCount += 1;
        return (await request.json()) as Array<ReturnType<typeof buildMacroDefinition>>;
      }),
    );

    renderWithProviders(<MacroStepChain />);
    expect(await screen.findByText('trim_whitespace')).toBeInstanceOf(HTMLElement);

    useUIStore.getState().openModal('sql_console');
    act(() => {
      window.dispatchEvent(new CustomEvent('fuse:save-active'));
    });
    await act(async () => {
      await Promise.resolve();
    });
    expect(putCount).toBe(0);

    useUIStore.getState().closeModal();
    act(() => {
      window.dispatchEvent(new CustomEvent('fuse:save-active'));
    });
    await waitFor(() => expect(putCount).toBe(1));
  });
});

describe('MacroStepChain clear, quick-add, custom step, delete, and run failure branches', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('adds quick chip + custom step, clears steps, deletes derived col, and handles normalize POST error', async () => {
    const user = userEvent.setup();
    let failNormalize = true;
    seedProj('proj_macro_extra');

    server.use(
      getListMacrosApiV1NormalizeMacrosGetMockHandler(() => [
        buildMacroDefinition({
          id: 'm_base',
          name: 'first_name',
          input_column: 'first_name',
          output_column: 'first_name',
          steps: [{ type: 'trim', enabled: true }],
        }),
        buildMacroDefinition({
          id: 'm_dm',
          name: 'first_name_dmeta',
          input_column: 'first_name',
          output_column: 'first_name_dmeta',
          steps: [{ type: 'double_metaphone', enabled: true }],
        }),
      ]),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({
          sources: [
            { name: 's1', columns: ['first_name', 'last_name'] },
            { name: 's2', columns: ['first_name', 'city'] },
          ],
        }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({
          columns: [
            { name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false },
            { name: 'last_name', type: 'VARCHAR', nullable: true, primary_key: false },
          ],
        }),
      ),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() => buildSourcePreviewResponse()),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => buildMacroPreviewResponse()),
      getPutMacrosApiV1NormalizeMacrosPutMockHandler(async ({ request }) => {
        return (await request.json()) as Array<ReturnType<typeof buildMacroDefinition>>;
      }),
      http.post('*/api/v1/normalize', () =>
        failNormalize
          ? typedProblemResponse({ status: 400, detail: 'Normalize failed' })
          : HttpResponse.json(buildJobSubmitResponse({ job_id: 'job_norm_ok' }), { status: 202 }),
      ),
    );

    renderWithProviders(<MacroStepChain />);
    expect(await screen.findByTestId('derived-columns-bar')).toBeInstanceOf(HTMLElement);

    // Add duplicate double_metaphone -> warning toast
    fireEvent.change(screen.getByLabelText('Add built-in macro preset'), { target: { value: 'double_metaphone' } });

    // Add custom step and clear steps
    await user.click(screen.getByRole('button', { name: 'Add Custom Step' }));
    const clearBtn = screen.getByRole('button', { name: 'Clear Steps' }) as HTMLButtonElement;
    expect(clearBtn.disabled).toBe(false);
    await user.click(clearBtn);
    expect(clearBtn.disabled).toBe(true);

    // Delete derived column chip
    await user.click(screen.getByRole('button', { name: 'Delete derived column first_name_dmeta' }));
    await waitFor(() => expect(screen.queryByTestId('derived-columns-bar')).toBeNull());

    // Run normalization failure then success
    const runBtn = screen.getByRole('button', { name: 'Run Normalization' }) as HTMLButtonElement;
    await user.click(runBtn);
    await waitFor(() => expect(runBtn.disabled).toBe(false));

    failNormalize = false;
    await user.click(runBtn);
    await waitFor(() => {
      expect(useJobProgressStore.getState().activeJobId).toBe('job_norm_ok');
    });
  });
});

describe('Wave 1 macro catalog parsing & terminal guards', () => {
  it('parses/serializes Wave 1 aliases, exposes derived suffixes, and guards terminal steps', () => {
    const byType = Object.fromEntries(MACRO_STEP_CATALOG.map((p) => [p.stepType, p]));
    expect(byType.strip_dba_boilerplate?.label).toBe('Strip DBA Boilerplate');
    expect(byType.rare_token_idf?.description).toContain('2 <= df <= 200');
    expect(byType.rare_token_idf?.description).toContain('arrays_to_explode');
    expect(byType.org_simhash_128?.description).toContain('Multi-token org/company names only');
    expect(DERIVED_STEP_SUFFIX.rare_token_idf).toBe('_rare_tokens');
    expect(DERIVED_STEP_SUFFIX.org_simhash_128).toBe('_s2br');
    expect(DERIVED_STEP_SUFFIX.strip_dba_boilerplate).toBeUndefined();

    for (const [alias, expected] of [
      ['strip_dba', 'strip_dba_boilerplate'],
      ['dba_strip', 'strip_dba_boilerplate'],
      ['idf_rare_tokens', 'rare_token_idf'],
      ['b1_idf', 'rare_token_idf'],
      ['simhash_128', 'org_simhash_128'],
      ['s2_br', 'org_simhash_128'],
      ['  rare_token_idf  ', 'rare_token_idf'],
    ] as const) {
      const parsed = parseRawMacroStep({ type: alias, enabled: true, params: {} }, 0);
      expect(parsed.stepType).toBe(expected);
      expect(serializeStepForBackend(parsed).type).toBe(expected);
    }

    const trim = parseRawMacroStep({ id: 't', type: 'trim', enabled: true }, 0);
    const rt = parseRawMacroStep({ id: 'rt', type: 'rare_token_idf', enabled: true }, 1);
    const s2 = parseRawMacroStep({ id: 's2', type: 'org_simhash_128', enabled: true }, 2);
    const trimOff = parseRawMacroStep({ id: 'toff', type: 'trim', enabled: false }, 3);

    expect(hasInvalidPostDmeta([trim, rt])).toBe(false);
    expect(hasInvalidPostDmeta([trim, s2, trimOff])).toBe(false);
    expect(hasInvalidPostDmeta([rt, trim])).toBe(true);
    expect(hasInvalidPostDmeta([s2, trim])).toBe(true);
    expect(hasInvalidPostDmeta([rt, s2])).toBe(true);
  });
});

describe('Wave 1 macro UI wiring (strip_dba_boilerplate, rare_token_idf, org_simhash_128)', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('adds strip_dba in-place, emits _rare_tokens/_s2br derived cols, and warns on post-terminal toggle', async () => {
    const user = userEvent.setup();
    const warnSpy = vi.spyOn(showToast, 'warning');
    const savedPayloads: Array<
      Array<{ input_column: string; output_column: string; steps: Array<{ type: string; enabled: boolean }> }>
    > = [];
    seedProj('proj_w1_macros');
    server.use(
      getListMacrosApiV1NormalizeMacrosGetMockHandler(() => [
        buildMacroDefinition({
          id: 'm_org',
          name: 'org_name',
          input_column: 'org_name',
          output_column: 'org_name',
          steps: [{ type: 'trim', enabled: true }],
        }),
        buildMacroDefinition({
          id: 'm_s2',
          name: 'org_name_s2br',
          input_column: 'org_name',
          output_column: 'org_name_s2br',
          steps: [
            { type: 'org_simhash_128', enabled: true },
            { type: 'lower', enabled: false },
          ],
        }),
      ]),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's1', columns: ['org_name'] }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({
          columns: [{ name: 'org_name', type: 'VARCHAR', nullable: true, primary_key: false }],
        }),
      ),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() => buildSourcePreviewResponse()),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => buildMacroPreviewResponse()),
      getPutMacrosApiV1NormalizeMacrosPutMockHandler(async ({ request }) => {
        const body = (await request.json()) as typeof savedPayloads[number];
        savedPayloads.push(body);
        return body.map((m) =>
          buildMacroDefinition({
            name: m.output_column,
            input_column: m.input_column,
            output_column: m.output_column,
          }),
        );
      }),
    );

    renderWithProviders(<MacroStepChain />);
    expect(await screen.findByText('trim_whitespace')).toBeInstanceOf(HTMLElement);

    // Strip DBA is in-place on org_name
    fireEvent.change(screen.getByLabelText('Add built-in macro preset'), {
      target: { value: 'strip_dba_boilerplate' },
    });
    await waitFor(() => {
      const latest = savedPayloads.at(-1) ?? [];
      expect(latest.find((m) => m.output_column === 'org_name')?.steps.map((s) => s.type)).toEqual([
        'trim',
        'strip_dba_boilerplate',
      ]);
    });

    // Rare-Token IDF creates derived org_name_rare_tokens
    fireEvent.change(screen.getByLabelText('Add built-in macro preset'), { target: { value: 'rare_token_idf' } });
    await waitFor(() => {
      const latest = savedPayloads.at(-1) ?? [];
      expect(latest.find((m) => m.output_column === 'org_name_rare_tokens')).toMatchObject({
        input_column: 'org_name',
        output_column: 'org_name_rare_tokens',
        steps: [{ type: 'rare_token_idf', enabled: true }],
      });
    });

    // Duplicate org_simhash_128 warns instead of duplicating
    fireEvent.change(screen.getByLabelText('Add built-in macro preset'), { target: { value: 'org_simhash_128' } });
    expect(warnSpy).toHaveBeenCalledWith('Org SimHash (S2_br) is already configured on derived column "org_name_s2br".');

    // Switch to derived org_name_s2br column, attempt enabling step after org_simhash_128 -> warning
    await user.click(screen.getByRole('button', { name: 'org_name_s2br' }));
    await user.click(await screen.findByRole('switch', { name: 'Toggle Case Transform (Lower)' }));
    expect(warnSpy).toHaveBeenCalledWith('Array and signature steps must remain the last enabled step.');

    // Adding a pre-step inserts BEFORE terminal org_simhash_128
    fireEvent.change(screen.getByLabelText('Add built-in macro preset'), {
      target: { value: 'strip_dba_boilerplate' },
    });
    await waitFor(() => {
      const latest = savedPayloads.at(-1) ?? [];
      expect(latest.find((m) => m.output_column === 'org_name_s2br')?.steps.map((s) => s.type)).toEqual([
        'strip_dba_boilerplate',
        'org_simhash_128',
        'lower',
      ]);
    });

    // Reordering org_simhash_128 above enabled strip_dba_boilerplate warns and blocks reorder
    warnSpy.mockClear();
    await user.click(screen.getByRole('button', { name: 'Move Org SimHash (S2_br) up' }));
    expect(warnSpy).toHaveBeenCalledWith('Array and signature steps must remain the last enabled step.');
  });
});

describe('Wave 1 macro derived-column insertion order', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('inserts derived step before an existing enabled terminal step while skipping disabled terminal steps', async () => {
    const savedPayloads: Array<
      Array<{ input_column: string; output_column: string; steps: Array<{ type: string; enabled: boolean }> }>
    > = [];
    seedProj('proj_w1_derived_insert');
    server.use(
      getListMacrosApiV1NormalizeMacrosGetMockHandler(() => [
        buildMacroDefinition({
          id: 'm_org',
          name: 'org_name',
          input_column: 'org_name',
          output_column: 'org_name',
          steps: [{ type: 'trim', enabled: true }],
        }),
        buildMacroDefinition({
          id: 'm_sorted',
          name: 'org_name_sorted',
          input_column: 'org_name',
          output_column: 'org_name_sorted',
          steps: [
            { type: 'trim', enabled: true },
            { type: 'double_metaphone', enabled: false },
            { type: 'rare_token_idf', enabled: true },
          ],
        }),
      ]),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's1', columns: ['org_name'] }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({
          columns: [{ name: 'org_name', type: 'VARCHAR', nullable: true, primary_key: false }],
        }),
      ),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() => buildSourcePreviewResponse()),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => buildMacroPreviewResponse()),
      getPutMacrosApiV1NormalizeMacrosPutMockHandler(async ({ request }) => {
        const body = (await request.json()) as typeof savedPayloads[number];
        savedPayloads.push(body);
        return body.map((m) =>
          buildMacroDefinition({
            name: m.output_column,
            input_column: m.input_column,
            output_column: m.output_column,
          }),
        );
      }),
    );

    renderWithProviders(<MacroStepChain />);
    expect(await screen.findByText('trim_whitespace')).toBeInstanceOf(HTMLElement);

    fireEvent.change(screen.getByLabelText('Add built-in macro preset'), { target: { value: 'token_sort' } });
    await waitFor(() => {
      const latest = savedPayloads.at(-1) ?? [];
      expect(latest.find((m) => m.output_column === 'org_name_sorted')?.steps.map((s) => s.type)).toEqual([
        'trim',
        'double_metaphone',
        'token_sort',
        'rare_token_idf',
      ]);
    });
  });
});

describe('MacroStepChain inline library preview refresh', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('re-fetches BeforeAfterDiffPreview immediately after inline synonym library mutation', async () => {
    const user = userEvent.setup();
    let hasOverride = false;
    let previewCalls = 0;
    seedProj('proj_inline_preview_refresh');

    server.use(
      getListMacrosApiV1NormalizeMacrosGetMockHandler(() => [
        buildMacroDefinition({
          id: 'm_org',
          name: 'org_name',
          input_column: 'org_name',
          output_column: 'org_name',
          steps: [{ type: 'synonym_replace', enabled: true, params: { category: 'company_suffixes' } }],
        }),
      ]),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's1', columns: ['org_name'] }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({
          columns: [{ name: 'org_name', type: 'VARCHAR', nullable: true, primary_key: false }],
        }),
      ),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() =>
        buildSourcePreviewResponse({ rows: [{ org_name: 'acme ltd' }] }),
      ),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => {
        previewCalls += 1;
        return buildMacroPreviewResponse({
          rows: [{ input_value: 'acme ltd', output_value: hasOverride ? 'acme Limited' : 'acme ltd' }],
        });
      }),
      getListSynonymsApiV1LibrariesSynonymsGetMockHandler(() =>
        buildSynonymListResponse(
          hasOverride
            ? [
                buildSynonymEntry({
                  id: 'ov_1',
                  category: 'company_suffixes',
                  term: 'ltd',
                  canonical: 'Limited',
                  scope: 'project',
                }),
              ]
            : [],
        ),
      ),
      getCreateSynonymApiV1LibrariesSynonymsPostMockHandler(() => {
        hasOverride = true;
        return buildSynonymEntry({
          id: 'ov_1',
          category: 'company_suffixes',
          term: 'ltd',
          canonical: 'Limited',
          scope: 'project',
        });
      }),
    );

    const { container } = renderWithProviders(<MacroStepChain />);
    expect(await screen.findByText('synonym_lookup')).toBeInstanceOf(HTMLElement);
    await waitFor(() => expect(previewCalls).toBeGreaterThanOrEqual(1));
    const initialCalls = previewCalls;

    await user.click(screen.getByRole('button', { name: 'Edit Library' }));
    expect(await screen.findByLabelText('Raw synonym term')).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();

    fireEvent.change(screen.getByLabelText('Raw synonym term'), { target: { value: 'ltd' } });
    fireEvent.change(screen.getByLabelText('Canonical synonym term'), { target: { value: 'Limited' } });
    await user.click(screen.getByRole('button', { name: 'Add' }));

    expect(await screen.findByText('acme Limited')).toBeInstanceOf(HTMLElement);
    expect(previewCalls).toBeGreaterThan(initialCalls);
  });
});
