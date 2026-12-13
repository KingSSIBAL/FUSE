import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { isTauri } from '@tauri-apps/api/core';
import { open, save } from '@tauri-apps/plugin-dialog';
import { server } from '@/test/setup';
import { ApiClient } from '@/api/client';
import * as downloadMod from '@/lib/download';
import { showToast } from '@/lib/toast';
import { useUIStore } from '@/state/useUIStore';
import { useLibraries } from './useLibraries';

vi.mock('@tauri-apps/api/core', () => ({ isTauri: vi.fn(() => false), invoke: vi.fn() }));
vi.mock('@tauri-apps/plugin-dialog', () => ({ open: vi.fn(), save: vi.fn() }));

const CLIENT = new ApiClient({
  port: 8001,
  token: 'tok',
  baseUrl: 'http://127.0.0.1:8001/api/v1',
  version: '0.1.0',
});

describe('useLibraries: loading, dedupe, search, add, import, export & delete', () => {
  beforeEach(() => {
    vi.mocked(isTauri).mockReturnValue(false);
    vi.mocked(open).mockReset();
    vi.mocked(save).mockReset();
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_lib');
  });
  afterEach(() => vi.restoreAllMocks());

  it('loads, deduplicates, maps scopes, paginates, searches, adds, and deletes synonyms', async () => {
    const errSpy = vi.spyOn(showToast, 'error').mockReturnValue('e1');
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('s1');
    const infoSpy = vi.spyOn(showToast, 'info').mockReturnValue('i1');
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('p1');

    let addCall = 0;
    let delCall = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/libraries/synonyms', () =>
        HttpResponse.json({
          total: 2,
          items: [
            { id: '1', category: 'company_suffixes', term: 'inc', canonical: 'Incorporated', scope: 'global' },
            { id: '1', category: 'company_suffixes', term: 'inc', canonical: 'Dup', scope: 'global' },
            { id: '', category: '', term: '', canonical: '', scope: 'other' },
          ],
        }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/libraries/synonyms', () => {
        addCall += 1;
        return addCall === 1
          ? HttpResponse.json({ id: 'new_1', canonical: 'Limited' })
          : new HttpResponse(null, { status: 500 });
      }),
      http.delete('http://127.0.0.1:8001/api/v1/libraries/synonyms/:id', () => {
        delCall += 1;
        return delCall === 1 ? HttpResponse.json({ ok: true }) : new HttpResponse(null, { status: 500 });
      }),
    );

    const { result } = renderHook(() => useLibraries(CLIENT));
    await waitFor(() => expect(result.current.entries).toHaveLength(2));
    expect(result.current.entries[0]?.isProjectOverride).toBe(false);
    expect(result.current.entries[1]?.isProjectOverride).toBe(true);

    // Validation failure on blank terms
    await act(async () => {
      await result.current.handleAddOverride();
    });
    expect(errSpy).toHaveBeenCalled();

    // Switch tier + search to exercise filtered refreshAfterMutation
    act(() => {
      result.current.setTier('project');
      result.current.setSearchTerm('ltd');
      result.current.setPage(2);
      result.current.setNewRaw('LTD');
      result.current.setNewCanonical('Limited');
    });
    await waitFor(() => expect(result.current.debouncedQuery).toBe('ltd'));
    await waitFor(() => expect(result.current.page).toBe(0));

    await act(async () => {
      await result.current.handleAddOverride();
    });
    expect(okSpy).toHaveBeenCalled();

    act(() => {
      result.current.setNewRaw('co');
      result.current.setNewCanonical('Company');
    });
    await act(async () => {
      await result.current.handleAddOverride();
    });
    expect(probSpy).toHaveBeenCalledWith('Failed to add synonym override', expect.anything());

    await act(async () => {
      await result.current.handleDelete('1');
      await result.current.handleDelete('1');
    });
    expect(infoSpy).toHaveBeenCalled();
    expect(probSpy).toHaveBeenCalledWith('Failed to delete library entry', expect.anything());
  });
});

describe('useLibraries: CSV import/export & project reset', () => {
  beforeEach(() => {
    vi.mocked(isTauri).mockReturnValue(false);
    vi.mocked(open).mockReset();
    vi.mocked(save).mockReset();
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_lib');
  });
  afterEach(() => vi.restoreAllMocks());

  it('handles CSV import/export in browser & Tauri modes, dialog cancel/error, and project reset', async () => {
    vi.spyOn(downloadMod, 'downloadBlob').mockImplementation(() => true);
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('s1');
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('p1');

    let impCall = 0;
    let expCall = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/libraries/synonyms', () => HttpResponse.json({ total: 0, items: [] })),
      http.post('http://127.0.0.1:8001/api/v1/libraries/import-csv', () => {
        impCall += 1;
        return impCall === 1 ? HttpResponse.json({ count: 5, category: 'project_custom' }) : new HttpResponse(null, { status: 500 });
      }),
      http.get('http://127.0.0.1:8001/api/v1/libraries/export-csv', ({ request }) => {
        expCall += 1;
        if (expCall === 1) return new HttpResponse('term,canonical\ninc,Inc\n', { status: 200 });
        if (expCall === 2) {
          const url = new URL(request.url);
          return HttpResponse.json({ count: 3, path: url.searchParams.get('destination_path') });
        }
        return new HttpResponse(null, { status: 500 });
      }),
    );

    const { result } = renderHook(() => useLibraries(CLIENT));
    await waitFor(() => expect(result.current.allTotal).toBe(0));

    // Import dialog cancel, error, select, then backend error
    vi.mocked(open)
      .mockResolvedValueOnce(null)
      .mockRejectedValueOnce(new Error('dialog crash'))
      .mockResolvedValueOnce('C:/tmp/syn.csv');
    await act(async () => {
      await result.current.handleImportCsv();
      await result.current.handleImportCsv();
      await result.current.handleImportCsv();
      await result.current.handleImportCsv('C:/tmp/fail.csv');
    });
    expect(okSpy).toHaveBeenCalledWith(expect.stringContaining('Imported 5'));
    expect(probSpy).toHaveBeenCalledWith('Failed to open file dialog', expect.anything());
    expect(probSpy).toHaveBeenCalledWith('Failed to import library CSV', expect.anything());

    // Export browser mode, Tauri cancel, Tauri ok, Tauri error
    await act(async () => {
      await result.current.handleExportCsv();
    });
    vi.mocked(isTauri).mockReturnValue(true);
    vi.mocked(save).mockResolvedValueOnce(null).mockResolvedValueOnce('C:/tmp/out.csv').mockResolvedValueOnce('C:/tmp/err.csv');
    await act(async () => {
      await result.current.handleExportCsv();
      await result.current.handleExportCsv();
      await result.current.handleExportCsv();
    });
    expect(okSpy).toHaveBeenCalledWith(expect.stringContaining('Exported 3'));
    expect(probSpy).toHaveBeenCalledWith('Failed to export library CSV', expect.anything());

    act(() => {
      useUIStore.getState().setSelectedProject('p_lib_2');
    });
    expect(result.current.entries).toEqual([]);
  });
});

describe('useLibraries: null client, load errors, fallback responses & filtered refresh failures', () => {
  beforeEach(() => {
    vi.mocked(isTauri).mockReturnValue(false);
    vi.mocked(open).mockReset();
    vi.mocked(save).mockReset();
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_lib_edge');
  });
  afterEach(() => vi.restoreAllMocks());

  it('guards null client across all handlers and handles load error, malformed payload, and fallback fields', async () => {
    vi.spyOn(downloadMod, 'downloadBlob').mockImplementation(() => true);
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('p1');
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('s1');

    const nullHook = renderHook(() => useLibraries(null));
    await act(async () => {
      nullHook.result.current.setNewRaw('a');
      nullHook.result.current.setNewCanonical('b');
    });
    await act(async () => {
      await nullHook.result.current.handleAddOverride();
      await nullHook.result.current.handleImportCsv('x.csv');
      await nullHook.result.current.handleExportCsv();
      await nullHook.result.current.handleDelete('1');
    });
    nullHook.unmount();

    // Load failure surfaces problem toast
    let getCalls = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/libraries/synonyms', ({ request }) => {
        const lim = new URL(request.url).searchParams.get('limit');
        if (lim === '1') return HttpResponse.json({ detail: 'Count err' }, { status: 400 });
        getCalls += 1;
        if (getCalls === 1) return HttpResponse.json({ detail: 'DB locked' }, { status: 400 });
        return HttpResponse.json({ items: 'bad', total: 'bad' });
      }),
      http.post('http://127.0.0.1:8001/api/v1/libraries/synonyms', () => HttpResponse.json({})),
      http.post('http://127.0.0.1:8001/api/v1/libraries/import-csv', () => HttpResponse.json({})),
      http.get('http://127.0.0.1:8001/api/v1/libraries/export-csv', () => HttpResponse.json({})),
    );

    const { result } = renderHook(() => useLibraries(CLIENT));
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('Failed to load libraries', expect.anything()));

    // Switch tier -> triggers second GET (malformed items/total) + empty category fallback
    act(() => {
      result.current.setTier('global');
      result.current.setSelectedCategory('');
      result.current.setNewRaw('st');
      result.current.setNewCanonical('Street');
    });
    await waitFor(() => expect(getCalls).toBeGreaterThanOrEqual(2));

    await act(async () => {
      await result.current.handleAddOverride();
      await result.current.handleImportCsv('C:/tmp/f.csv');
    });
    expect(okSpy).toHaveBeenCalled();

    // Non-string browser CSV export & Tauri export without count/path
    vi.mocked(isTauri).mockReturnValue(false);
    await act(async () => {
      await result.current.handleExportCsv();
    });
    vi.mocked(isTauri).mockReturnValue(true);
    vi.mocked(save).mockResolvedValueOnce('C:/tmp/fb.csv');
    await act(async () => {
      await result.current.handleExportCsv();
    });
    expect(okSpy).toHaveBeenCalledWith('Exported 0 library entries to C:/tmp/fb.csv.');
  });
});
