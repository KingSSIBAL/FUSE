import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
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
  getPreviewMacroApiV1NormalizeMacrosPreviewPostMockHandler,
  getPreviewSourceApiV1SourcesSourceNamePreviewGetMockHandler,
  getTriggerNormalizeApiV1NormalizePostMockHandler,
  typedProblemResponse,
} from '@/test/mswTyped';
import { renderWithProviders } from '@/test/utils';
import { useUIStore, type ProjectMetadata } from '@/state/useUIStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { showToast } from '@/lib/toast';
import { MacroStepChain, parseRawMacroStep, serializeStepForBackend } from './MacroStepChain';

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
        buildTableSchemaResponse({
          columns: [{ name: 'first_name', type: 'VARCHAR', nullable: true, primary_key: false }],
        }),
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

    act(() => {
      useJobProgressStore.getState().updateProgress({ jobId: 'job_bg_profile', progress: 1, status: 'done' });
    });
    await waitFor(() => expect(resolveStaleGet).toBeDefined());

    await user.click(screen.getByRole('button', { name: 'Move Trim Whitespace down' }));
    await waitFor(() => expect(putCount).toBe(1));
    expect(screen.getByRole('button', { name: 'Move Trim Whitespace up' })).toHaveProperty('disabled', false);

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

  it('keeps dirtyRef on PUT failure across reloads, aborts Run Normalization, and keeps derived macros', async () => {
    let failPut = true;
    let normCalled = false;
    let macrosGetCount = 0;
    const savedMacros: Array<Record<string, unknown>> = [];
    let macrosResponse = [
      {
        id: 'm1',
        name: 'first_name',
        input_column: 'first_name',
        output_column: 'first_name',
        steps: [{ id: 's1', type: 'null_if', enabled: true, params: { values: ['OLD'] } }],
      },
      {
        id: 'm1_derived',
        name: 'first_name_phon',
        input_column: 'first_name',
        output_column: 'first_name_phon',
        steps: [{ id: 'sd1', type: 'soundex', enabled: true }],
      },
      {
        id: 'm2',
        name: 'last_name',
        input_column: 'last_name',
        output_column: 'last_name',
        steps: [{ id: 's2', type: 'trim', enabled: true }],
      },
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
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /Run Normalization/i }).hasAttribute('data-loading')).toBe(false),
    );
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

  it('reuses in-flight PUT, ignores failed PUT from prior project on unmount, and guards switch', async () => {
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
            steps: [
              {
                id: 's1',
                type: useUIStore.getState().selectedProject === 'proj_inflight_b' ? 'soundex' : 'null_if',
                enabled: true,
                params: { values: ['OLD'] },
              },
            ],
          },
        ]),
      ),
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
      http.put('*/api/v1/normalize/macros', () => {
        putCalls += 1;
        return new Promise<Response>((r) => {
          resolvePut = r;
        });
      }),
      http.post('*/api/v1/normalize', () =>
        new Promise<Response>((r) => {
          resolveNormPost = r;
        }),
      ),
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

describe('MacroStepChain parameter serialization, custom steps & unmount flush', () => {
  beforeEach(resetMacroEnv);
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('serializes null_if/case/synonym params, commits on Enter/save, flushes on unmount, and recovers on 500', async () => {
    expect(
      serializeStepForBackend({ stepType: 'null_if', enabled: true, params: { values: 'N/A, "", \'\', UNKNOWN' } })
        .params,
    ).toEqual({
      values: ['N/A', '', '', 'UNKNOWN'],
    });
    expect(serializeStepForBackend({ stepType: 'null_if', enabled: true, params: { values: '   ' } }).params).toEqual({
      values: [''],
    });
    expect(serializeStepForBackend(parseRawMacroStep({ id: 'c1', type: 'upper', enabled: true }, 0))).toEqual({
      type: 'upper',
      enabled: true,
      params: { case: 'upper' },
    });
    expect(
      serializeStepForBackend(
        parseRawMacroStep({ id: 's1', type: 'synonym_replace', enabled: true, params: { category: 'given_names' } }, 1),
      ),
    ).toEqual({
      type: 'synonym_replace',
      enabled: true,
      params: { category: 'person_names' },
    });

    const errSpy = vi.spyOn(showToast, 'error');
    const okSpy = vi.spyOn(showToast, 'success');
    const savedPayloads: Array<
      Array<{ input_column: string; steps: Array<{ type: string; params: Record<string, unknown> }> }>
    > = [];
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
