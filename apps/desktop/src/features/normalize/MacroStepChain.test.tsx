import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { QueryClient } from '@tanstack/react-query';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import {
  buildJobSubmitResponse,
  buildMacroDefinition,
  buildMacroPreviewResponse,
  buildProfileResponse,
  buildProjectConfig,
  buildSourcePreviewResponse,
  buildTableSchemaResponse,
  getGetProfileApiV1ProfileGetMockHandler,
  getGetProjectConfigApiV1ProjectsConfigGetMockHandler,
  getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler,
  getListMacrosApiV1NormalizeMacrosGetMockHandler,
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

  it('emits derived _dmeta/_soundex/_sorted output columns without overwriting scalar column, copies steps, and passes axe', async () => {
    const user = userEvent.setup();
    const warnSpy = vi.spyOn(showToast, 'warning');
    let putInitiated = 0;
    const savedPayloads: Array<Array<{ input_column: string; output_column: string; steps: Array<{ type: string }> }>> = [];
    seedProj('proj_macro_ops');
    server.use(
      getListMacrosApiV1NormalizeMacrosGetMockHandler(() => [
        buildMacroDefinition({ id: 'm_first', name: 'first_name', input_column: 'first_name', output_column: 'first_name', steps: [{ type: 'trim', enabled: true }] }),
      ]),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name', 'last_name'] }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({ columns: [{ name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false }, { name: 'last_name', type: 'VARCHAR', nullable: true, primary_key: false }] }),
      ),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() => buildSourcePreviewResponse()),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => buildMacroPreviewResponse()),
      getPutMacrosApiV1NormalizeMacrosPutMockHandler(async ({ request }) => {
        putInitiated += 1;
        const body = (await request.json()) as Array<{ input_column: string; output_column: string; steps: Array<{ type: string }> }>;
        savedPayloads.push(body);
        return body.map((m) => buildMacroDefinition({ name: m.output_column, input_column: m.input_column, output_column: m.output_column }));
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
      expect(latest.some((m) => m.input_column === 'first_name' && m.output_column === 'first_name_soundex')).toBe(true);
      expect(latest.some((m) => m.input_column === 'first_name' && m.output_column === 'first_name_sorted')).toBe(true);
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
    const dateStep = parseRawMacroStep({ id: 'd1', type: 'date_iso', enabled: true, params: { formats: ['%d/%m/%Y', '%Y-%m-%d'] } }, 0);
    const synStep = parseRawMacroStep({ id: 's1', type: 'synonym_replace', enabled: true, params: { mapping: { corp: 'Corporation' } } }, 1);
    expect(serializeStepForBackend(dateStep).params).toEqual({ formats: ['%d/%m/%Y', '%Y-%m-%d'] });
    expect(serializeStepForBackend(synStep).params).toEqual({ mapping: { corp: 'Corporation' } });

    const savedPayloads: Array<Array<{ steps: Array<{ type: string; enabled: boolean; params: Record<string, unknown> }> }>> = [];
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
        buildTableSchemaResponse({ columns: [{ name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false }] }),
      ),
      http.get('*/api/v1/profile', () =>
        HttpResponse.json({ source: 's_b', columns: [{ column: 'given_name', suggested_semantic_type: 'person_name' }] }),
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
    await waitFor(() => expect(savedPayloads.at(-1)?.[0]?.steps.map((s) => s.type)).toEqual(['date_iso', 'double_metaphone']));

    await user.click(screen.getByRole('button', { name: /Run Normalization/i }));
    await waitFor(() => expect(normBody).not.toBeNull());
  });
});

describe('MacroStepChain stale GET race protection', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('preserves reordered steps when an earlier in-flight GET /macros resolves after PUT completes', async () => {
    const user = userEvent.setup();
    let getCount = 0;
    let resolveStaleGet: ((res: Response) => void) | undefined;
    let putCount = 0;
    seedProj('proj_stale_get_race');
    const initialMacros = [
      buildMacroDefinition({
        id: 'm_race',
        name: 'first_name',
        input_column: 'first_name',
        output_column: 'first_name',
        steps: [
          { type: 'trim', enabled: true, params: {} },
          { type: 'nfkc', enabled: true, params: {} },
        ],
      }),
    ];
    server.use(
      http.get('*/api/v1/normalize/macros', () => {
        getCount += 1;
        if (getCount === 2) {
          return new Promise<Response>((resolve) => {
            resolveStaleGet = resolve;
          });
        }
        return HttpResponse.json(initialMacros);
      }),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name'] }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({ columns: [{ name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false }] }),
      ),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() => buildSourcePreviewResponse()),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => buildMacroPreviewResponse()),
      http.put('*/api/v1/normalize/macros', async ({ request }) => {
        putCount += 1;
        const body = await request.json();
        return HttpResponse.json(body);
      }),
    );

    renderWithProviders(<MacroStepChain />);
    expect(await screen.findByRole('button', { name: 'Move Trim Whitespace down' })).toHaveProperty('disabled', false);

    // Trigger a background `doneAt` reload (e.g. preset profile job finishing) whose GET stays in-flight
    act(() => {
      useJobProgressStore.getState().updateProgress({ jobId: 'job_bg_profile', progress: 1, status: 'done' });
    });
    await waitFor(() => expect(resolveStaleGet).toBeDefined());

    // Reorder `Trim Whitespace` down and let PUT finish completely (`dirtyRef === false`, `pendingSaveRef === null`)
    await user.click(screen.getByRole('button', { name: 'Move Trim Whitespace down' }));
    await waitFor(() => expect(putCount).toBe(1));
    expect(screen.getByRole('button', { name: 'Move Trim Whitespace up' })).toHaveProperty('disabled', false);

    // Now resolve the stale pre-edit GET response — it must NOT clobber `Trim Whitespace` back to position 1
    await act(async () => {
      resolveStaleGet?.(HttpResponse.json(initialMacros));
      await Promise.resolve();
    });
    expect(screen.getByRole('button', { name: 'Move Trim Whitespace up' })).toHaveProperty('disabled', false);
  });
});

describe('MacroStepChain dirty state persistence, flushSave & error recovery', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('keeps dirtyRef on PUT failure across doneAt reloads, aborts Run Normalization, and preserves derived macros', async () => {
    let failPut = true;
    let normCalled = false;
    let macrosGetCount = 0;
    const savedMacros: Array<Record<string, unknown>> = [];
    let macrosResponse = [
      { id: 'm1', name: 'first_name', input_column: 'first_name', output_column: 'first_name', steps: [{ id: 's1', type: 'null_if', enabled: true, params: { values: ['OLD'] } }] },
      { id: 'm1_derived', name: 'first_name_phon', input_column: 'first_name', output_column: 'first_name_phon', steps: [{ id: 'sd1', type: 'soundex', enabled: true }] },
      { id: 'm2', name: 'last_name', input_column: 'last_name', output_column: 'last_name', steps: [{ id: 's2', type: 'trim', enabled: true }] },
    ];
    seedProj('proj_macro_err');
    server.use(
      http.get('*/api/v1/normalize/macros', () => {
        macrosGetCount += 1;
        return HttpResponse.json(macrosResponse);
      }),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name', 'last_name'] }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({ columns: [{ name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false }, { name: 'last_name', type: 'VARCHAR', nullable: true, primary_key: false }] }),
      ),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() => buildSourcePreviewResponse()),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => buildMacroPreviewResponse()),
      http.put('*/api/v1/normalize/macros', async ({ request }) => {
        if (failPut) return typedProblemResponse({ status: 500, detail: 'Disk full' });
        const b = (await request.json()) as Array<Record<string, unknown>>;
        savedMacros.push(...b);
        return HttpResponse.json(b);
      }),
      getTriggerNormalizeApiV1NormalizePostMockHandler(() => {
        normCalled = true;
        return buildJobSubmitResponse({ job_id: 'job_norm_ok' });
      }),
    );

    const { rerender } = renderWithProviders(<MacroStepChain />);
    const input = (await screen.findByLabelText('Values to nullify')) as HTMLInputElement;
    await waitFor(() => expect(macrosGetCount).toBeGreaterThanOrEqual(1));
    fireEvent.change(input, { target: { value: 'UNSAVED' } });
    fireEvent.click(screen.getByRole('button', { name: /Run Normalization/i }));
    await waitFor(() => expect(screen.getByRole('button', { name: /Run Normalization/i }).hasAttribute('data-loading')).toBe(false));
    expect(normCalled).toBe(false);

    const getsBefore = macrosGetCount;
    act(() => {
      useJobProgressStore.getState().updateProgress({ jobId: 'job_other', progress: 1, status: 'done' });
    });
    await waitFor(() => expect(macrosGetCount).toBeGreaterThan(getsBefore));
    expect((screen.getByLabelText('Values to nullify') as HTMLInputElement).value).toBe('UNSAVED');

    failPut = false;
    fireEvent.click(screen.getByRole('button', { name: /Run Normalization/i }));
    await waitFor(() => expect(normCalled).toBe(true));
    expect(savedMacros.find((m) => m.id === 'm1_derived')?.output_column).toBe('first_name_phon');

    macrosResponse = [macrosResponse[0]!];
    act(() => {
      useJobProgressStore.getState().updateProgress({ jobId: 'job_clean', progress: 1, status: 'done' });
    });
    rerender(<MacroStepChain />);
    await waitFor(() => expect(screen.getByRole('button', { name: /^last_name/ }).textContent).toContain('0'));
  });
});

describe('MacroStepChain in-flight flushSave & project switch guard', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('reuses in-flight PUT in flushSave, ignores failed PUT from prior project on unmount, and guards project switch during POST /normalize', async () => {
    const errSpy = vi.spyOn(showToast, 'error');
    const okSpy = vi.spyOn(showToast, 'success');
    let putCalls = 0;
    let putResponses = 0;
    let normResponses = 0;
    let resolvePut: ((v: Response) => void) | undefined;
    let resolveNormPost: ((v: Response) => void) | undefined;

    const onMocked = ({ request }: { request: Request }): void => {
      if (request.url.endsWith('/api/v1/normalize/macros') && request.method === 'PUT') putResponses += 1;
      if (request.url.endsWith('/api/v1/normalize') && request.method === 'POST') normResponses += 1;
    };
    server.events.on('response:mocked', onMocked);

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 5000 } } });
    seedProj('proj_inflight_a');
    server.use(
      http.get('*/api/v1/normalize/macros', () =>
        HttpResponse.json([
          {
            id: 'm1',
            name: 'first_name',
            input_column: 'first_name',
            output_column: 'first_name',
            steps: [{ id: 's1', type: useUIStore.getState().selectedProject === 'proj_inflight_b' ? 'soundex' : 'null_if', enabled: true, params: { values: ['OLD'] } }],
          },
        ]),
      ),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name'] }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({ columns: [{ name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false }] }),
      ),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() => buildSourcePreviewResponse()),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => buildMacroPreviewResponse()),
      http.put('*/api/v1/normalize/macros', () => {
        putCalls += 1;
        return new Promise<Response>((r) => {
          resolvePut = r;
        });
      }),
      http.post('*/api/v1/normalize', () => new Promise<Response>((r) => { resolveNormPost = r; })),
    );

    try {
      const { unmount } = renderWithProviders(<MacroStepChain />, { queryClient: qc });
      const input = await screen.findByLabelText('Values to nullify');
      fireEvent.change(input, { target: { value: 'NEW_VAL' } });
      fireEvent.blur(input);
      await waitFor(() => expect(putCalls).toBe(1));

      fireEvent.click(screen.getByRole('button', { name: /Run Normalization/i }));
      expect(putCalls).toBe(1);
      resolvePut?.(HttpResponse.json([]));
      await waitFor(() => expect(resolveNormPost).toBeDefined());

      fireEvent.change(input, { target: { value: 'STALE_A' } });
      fireEvent.blur(input);
      await waitFor(() => expect(putCalls).toBe(2));

      act(() => {
        seedProj('proj_inflight_b');
      });
      expect(await screen.findByText('soundex')).toBeInstanceOf(HTMLElement);
      okSpy.mockClear();
      resolveNormPost?.(HttpResponse.json({ job_id: 'job_old_proj' }, { status: 202 }));
      resolvePut?.(typedProblemResponse({ status: 500, detail: 'Failed' }));
      await waitFor(() => expect(putResponses >= 2 && normResponses >= 1).toBe(true));
      unmount();
      expect(useJobProgressStore.getState().activeJobId).not.toBe('job_old_proj');
      expect(errSpy).not.toHaveBeenCalled();
      expect(okSpy).not.toHaveBeenCalledWith('Normalization run started.');
    } finally {
      server.events.removeListener('response:mocked', onMocked);
    }
  });
});

describe('MacroStepChain parameter serialization, custom steps & BeforeAfterDiffPreview', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('serializes null_if/case/synonym params, commits on Enter/fuse:save-active, flushes on unmount, and recovers on 500', async () => {
    expect(serializeStepForBackend({ stepType: 'null_if', enabled: true, params: { values: 'N/A, "", \'\', UNKNOWN' } }).params).toEqual({
      values: ['N/A', '', '', 'UNKNOWN'],
    });
    expect(serializeStepForBackend({ stepType: 'null_if', enabled: true, params: { values: '   ' } }).params).toEqual({ values: [''] });
    expect(serializeStepForBackend(parseRawMacroStep({ id: 'c1', type: 'upper', enabled: true }, 0))).toEqual({
      type: 'upper',
      enabled: true,
      params: { case: 'upper' },
    });
    expect(serializeStepForBackend(parseRawMacroStep({ id: 's1', type: 'synonym_replace', enabled: true, params: { category: 'given_names' } }, 1))).toEqual({
      type: 'synonym_replace',
      enabled: true,
      params: { category: 'person_names' },
    });

    const errSpy = vi.spyOn(showToast, 'error');
    const okSpy = vi.spyOn(showToast, 'success');
    const savedPayloads: Array<Array<{ input_column: string; steps: Array<{ type: string; params: Record<string, unknown> }> }>> = [];
    seedProj('proj_dirty_unmount');
    server.use(
      http.get('*/api/v1/normalize/macros', () =>
        HttpResponse.json([
          {
            id: 'm1',
            name: 'first_name',
            input_column: 'first_name',
            output_column: 'first_name',
            steps: [
              { id: 'r1', type: 'regex_replace', enabled: true, params: { pattern: 'a', replacement: 'b' } },
              { id: 'c1', type: 'lower', enabled: true },
              { id: 'n1', type: 'null_if', enabled: true, params: { values: 'OLD' } },
            ],
          },
        ]),
      ),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name', 'last_name'] }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({ columns: [{ name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false }, { name: 'last_name', type: 'VARCHAR', nullable: true, primary_key: false }] }),
      ),
      getGetProfileApiV1ProfileGetMockHandler(() => buildProfileResponse()),
      getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler(() => buildSourcePreviewResponse()),
      getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler(() => buildMacroPreviewResponse()),
      http.put('*/api/v1/normalize/macros', async ({ request }) => {
        const b = (await request.json()) as typeof savedPayloads[number];
        savedPayloads.push(b);
        return HttpResponse.json(b);
      }),
      http.post('*/api/v1/normalize', () =>
        typedProblemResponse({ status: 500, title: 'Normalize engine error', detail: 'Normalize engine error' }),
      ),
    );

    const { unmount } = renderWithProviders(<MacroStepChain />);
    const patInput = await screen.findByLabelText('Regex pattern');
    fireEvent.change(patInput, { target: { value: '[0-9]+' } });
    fireEvent.keyDown(patInput, { key: 'Enter' });
    await waitFor(() => expect(savedPayloads).toHaveLength(1));

    fireEvent.change(screen.getByLabelText('Case transform mode'), { target: { value: 'upper' } });
    await waitFor(() => expect(savedPayloads).toHaveLength(2));

    fireEvent.change(screen.getByLabelText('Copy chain to column'), { target: { value: '__all__' } });
    await waitFor(() => expect(savedPayloads).toHaveLength(3));

    const runBtn = screen.getByRole('button', { name: /Run Normalization/i });
    fireEvent.click(runBtn);
    await waitFor(() =>
      expect(errSpy).toHaveBeenCalledWith(
        expect.stringContaining('Normalize engine error'),
        'Remediation: Inspect request parameters and retry.',
      ),
    );
    expect(runBtn.hasAttribute('data-loading')).toBe(false);

    fireEvent.change(screen.getByLabelText('Values to nullify'), { target: { value: 'UNSAVED_EXIT, ""' } });
    const saveEv = new Event('fuse:save-active', { cancelable: true });
    window.dispatchEvent(saveEv);
    expect(saveEv.defaultPrevented).toBe(true);
    await waitFor(() => expect(savedPayloads).toHaveLength(4));

    fireEvent.change(screen.getByLabelText('Values to nullify'), { target: { value: 'FLUSH_ON_EXIT' } });
    unmount();
    await waitFor(() => expect(okSpy).toHaveBeenCalledTimes(5));

    const countBeforeClosedUnmount = savedPayloads.length;
    seedProj('proj_dirty_closed');
    const closedRender = renderWithProviders(<MacroStepChain />);
    const closedInput = await screen.findByLabelText('Values to nullify');
    fireEvent.change(closedInput, { target: { value: 'DO_NOT_SAVE_ON_CLOSE' } });
    useUIStore.setState({ selectedProject: null });
    closedRender.unmount();
    await act(async () => {
      await Promise.resolve();
    });
    expect(savedPayloads).toHaveLength(countBeforeClosedUnmount);
  });
});

describe('BeforeAfterDiffPreview debounce, superseded refresh & accessibility', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('disables Run Normalization when empty, discards superseded Refresh Sample, debounces preview by 250ms, and passes axe', async () => {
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
      rerender(<BeforeAfterDiffPreview column="col_b" steps={[{ type: 'trim_whitespace' }]} availableSources={['src_a']} selectedSource="src_a" />);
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

  it('ignores fuse:save-active shortcut while a modal is open and saves once modal closes (F-007)', async () => {
    let putCount = 0;
    seedProj('proj_macro_modal_guard');
    server.use(
      getListMacrosApiV1NormalizeMacrosGetMockHandler(() => [
        buildMacroDefinition({ id: 'm1', name: 'first_name', input_column: 'first_name', output_column: 'first_name', steps: [{ type: 'trim', enabled: true }] }),
      ]),
      getGetProjectConfigApiV1ProjectsConfigGetMockHandler(() =>
        buildProjectConfig({ sources: [{ name: 's1', columns: ['first_name'] }] }),
      ),
      getGetTableSchemaApiV1TablesTableNameSchemaGetMockHandler(() =>
        buildTableSchemaResponse({ columns: [{ name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false }] }),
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
