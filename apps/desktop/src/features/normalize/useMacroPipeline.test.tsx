import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { showToast } from '@/lib/toast';
import { useUIStore } from '@/state/useUIStore';
import { useMacroPipeline, type MacroStepConfig } from './useMacroPipeline';

function mountMacroPipeline() {
  let hookVal!: ReturnType<typeof useMacroPipeline>;
  function Harness() {
    hookVal = useMacroPipeline();
    return null;
  }
  const rendered = renderWithProviders(<Harness />);
  return { get: () => hookVal, unmount: rendered.unmount };
}

describe('useMacroPipeline: discovery, derived columns, sync, copy & flush', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_mac');
  });
  afterEach(() => vi.restoreAllMocks());

  it('loads macros/config/schema/profile, handles derived columns, copies steps, flushes, and handles PUT error', async () => {
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('s1');
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('p1');
    let putCount = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/normalize/macros', () =>
        HttpResponse.json([
          { id: 'm_fn', name: 'first_name', input_column: 'first_name', output_column: 'first_name', steps: [{ op: 'trim' }] },
          { id: 'm_dm', name: 'first_name_dmeta', input_column: 'first_name', output_column: 'first_name_dmeta', steps: [{ op: 'double_metaphone' }] },
          { id: 'm_bad', name: '', input_column: '', output_column: '', steps: [] },
        ]),
      ),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () =>
        HttpResponse.json({
          sources: [
            { name: 'crm', columns: ['raw_fn', 'surname'], mapping: { raw_fn: 'first_name' } },
            { name: 'erp', columns: ['city'] },
          ],
          semantic_types: { city: 'address' },
        }),
      ),
      http.get('http://127.0.0.1:8001/api/v1/tables/:tbl/schema', ({ params }) => {
        if (params.tbl === 'src_crm') return new HttpResponse(null, { status: 404 });
        if (params.tbl === 'crm') {
          return HttpResponse.json({
            table_name: 'crm',
            columns: [{ name: 'first_name' }, { name: 'surname' }, { name: '__fuse_uid' }],
          });
        }
        return new HttpResponse(null, { status: 404 });
      }),
      http.get('http://127.0.0.1:8001/api/v1/profile', ({ request }) => {
        const src = new URL(request.url).searchParams.get('source_name');
        if (src === 'crm') {
          return HttpResponse.json({
            source: 'crm',
            columns: [
              { column: 'raw_fn', suggested_semantic_type: 'person_name' },
              { column_name: 'surname', semantic_type: 'person_name' },
            ],
          });
        }
        return new HttpResponse(null, { status: 500 });
      }),
      http.put('http://127.0.0.1:8001/api/v1/normalize/macros', () => {
        putCount += 1;
        return putCount <= 3 ? HttpResponse.json({ ok: true }) : new HttpResponse(null, { status: 500 });
      }),
    );

    const { get, unmount } = mountMacroPipeline();
    await waitFor(() => expect(get().columns).toContain('city'));
    expect(get().columnMeta['first_name']?.semanticType).toBe('person_name');
    expect(get().columnMeta['first_name_dmeta']?.derivedFrom).toBe('first_name');

    const step: MacroStepConfig = { id: 's1', stepType: 'case_transform', label: 'Lower', enabled: true, params: {} };
    act(() => {
      get().setTargetColumn('first_name_dmeta');
    });
    act(() => {
      get().copyStepsToColumns(['surname', 'first_name_dmeta']);
    });
    await waitFor(() => expect(putCount).toBe(1));
    expect(get().columns).toContain('surname_dmeta');

    // Removing all steps from derived column drops it and switches target back to parent
    act(() => {
      get().syncMacros('first_name_dmeta', []);
    });
    await waitFor(() => expect(putCount).toBe(2));
    expect(get().targetColumn).toBe('first_name');

    // Adding derived column via syncMacros + dirty setSteps + flushSave + error path
    act(() => {
      get().syncMacros('city_phon', [step], 'city');
    });
    await waitFor(() => expect(putCount).toBe(3));
    act(() => {
      get().setSteps((prev) => [...prev, step]);
    });
    let ok = true;
    await act(async () => {
      ok = await get().flushSave();
    });
    expect(ok).toBe(false);
    expect(okSpy).toHaveBeenCalled();
    expect(probSpy).toHaveBeenCalledWith('Failed to save macros', expect.anything());
    expect(get().getMacrosPayload().length).toBeGreaterThan(0);

    // Project switch resets state
    act(() => {
      useUIStore.getState().setSelectedProject('p_mac_2');
    });
    expect(get().columns).toEqual([]);
    unmount();
  });

  it('handles macros GET error gracefully without throwing', async () => {
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('p_err');
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/normalize/macros', () => new HttpResponse(null, { status: 500 })),
      http.get('http://127.0.0.1:8001/api/v1/projects/config', () => new HttpResponse(null, { status: 500 })),
    );
    const { result } = renderHook(() => null);
    expect(result.current).toBeNull();
    const { unmount } = mountMacroPipeline();
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('Failed to load macros', expect.anything()));
    unmount();
  });
});
