import { describe, it, expect, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { SurvivorshipEditor } from './SurvivorshipEditor';

describe('SurvivorshipEditor Stack F workflow & conflict preview', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_surv', {
      id: 'proj_surv',
      name: 'Survivorship Project',
      path: 'C:/proj_surv',
      linkMode: 'link_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 10,
      totalRows: 50,
    });
  });

  it('loads survivorship config, renders conflict preview, and saves updated rules via PUT', async () => {
    const savedBodies: Record<string, unknown>[] = [];
    server.use(
      http.get('*/api/v1/outputs/survivorship', () =>
        HttpResponse.json({
          config: {
            enabled: true,
            default_strategy: 'medoid',
            source_priority: ['registry', 'crm'],
            column_strategies: { city: 'fd_mpd' },
            fd_groups: [['postcode', 'city', 'region']],
            conflict_audit: true,
          },
          available_columns: ['postcode', 'city', 'region'],
          available_sources: ['registry', 'crm'],
          preview: [
            {
              cluster_id: 'c_1',
              cluster_size: 3,
              golden_record: { postcode: '10001', city: 'New York', region: 'NY' },
              conflict_count: 1,
              conflicts: [
                {
                  column: 'region',
                  strategy: 'medoid',
                  chosen: 'NY',
                  candidates: ['CA', 'NY'],
                },
              ],
            },
          ],
        }),
      ),
      http.put('*/api/v1/outputs/survivorship', async ({ request }) => {
        const parsed = (await request.json()) as Record<string, unknown>;
        savedBodies.push(parsed);
        return HttpResponse.json({
          config: parsed,
          available_columns: ['postcode', 'city', 'region'],
          available_sources: ['registry', 'crm'],
          preview: [
            {
              cluster_id: 'c_1',
              cluster_size: 3,
              golden_record: { postcode: '10001', city: 'New York', region: 'NY' },
              conflict_count: 0,
              conflicts: [],
            },
          ],
        });
      }),
    );

    renderWithProviders(<SurvivorshipEditor />);
    await waitFor(() => expect(screen.getByTestId('survivorship-preview-table').textContent).toContain('New York'));
    expect(screen.getByTestId('survivorship-conflict-badge').textContent).toContain('1 conflict in preview');

    fireEvent.change(screen.getByTestId('survivorship-source-priority'), { target: { value: 'crm, registry' } });
    fireEvent.click(screen.getByTestId('survivorship-save-btn'));

    await waitFor(() => expect(savedBodies).toHaveLength(1));
    expect(savedBodies[0]?.source_priority).toEqual(['crm', 'registry']);
    expect(savedBodies[0]?.fd_groups).toEqual([['postcode', 'city', 'region']]);
  });
});

describe('SurvivorshipEditor concurrent seq refs (F-086)', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_surv', {
      id: 'proj_surv',
      name: 'Survivorship Project',
      path: 'C:/proj_surv',
      linkMode: 'link_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 10,
      totalRows: 50,
    });
  });

  it('uses separate seq refs for loadConfig vs handleSave so overlapping calls never wedge buttons disabled (F-086)', async () => {
    let getCount = 0;
    let resolveSlowRefresh!: (res: Response) => void;
    server.use(
      http.get('*/api/v1/outputs/survivorship', () => {
        getCount += 1;
        if (getCount === 1) {
          return HttpResponse.json({
            config: { enabled: false, default_strategy: 'most_frequent', source_priority: [], column_strategies: {}, fd_groups: [], conflict_audit: true },
            available_columns: ['city'],
            available_sources: ['crm'],
            preview: [],
          });
        }
        return new Promise<Response>((r) => { resolveSlowRefresh = r; });
      }),
      http.put('*/api/v1/outputs/survivorship', () =>
        HttpResponse.json({
          config: { enabled: true, default_strategy: 'most_frequent', source_priority: [], column_strategies: {}, fd_groups: [], conflict_audit: true },
          available_columns: ['city'],
          available_sources: ['crm'],
          preview: [],
        }),
      ),
    );

    renderWithProviders(<SurvivorshipEditor />);
    const saveBtn = (await screen.findByTestId('survivorship-save-btn')) as HTMLButtonElement;
    await waitFor(() => expect(saveBtn.disabled).toBe(false));

    fireEvent.click(screen.getByTestId('survivorship-refresh-btn'));
    await waitFor(() => expect(resolveSlowRefresh).toBeTypeOf('function'));

    // Overlapping save completes while slow refresh is still pending
    fireEvent.click(saveBtn);
    await waitFor(() => expect(saveBtn.disabled).toBe(false));

    // Resolve slow refresh; neither Save Rules nor Refresh Preview is wedged
    await act(async () => {
      resolveSlowRefresh(
        HttpResponse.json({
          config: { enabled: false, default_strategy: 'most_frequent', source_priority: [], column_strategies: {}, fd_groups: [], conflict_audit: true },
          available_columns: ['city'],
          available_sources: ['crm'],
          preview: [],
        }),
      );
      await Promise.resolve();
    });
    expect(saveBtn.disabled).toBe(false);
    expect((screen.getByTestId('survivorship-refresh-btn') as HTMLButtonElement).disabled).toBe(false);
  });

  it('covers formatCell variants, switches, FD textarea, per-column overrides, and load/save errors', async () => {
    let failNext = true;
    server.use(
      http.get('*/api/v1/outputs/survivorship', () => {
        if (failNext) {
          failNext = false;
          return new HttpResponse(null, { status: 500 });
        }
        return HttpResponse.json({
          config: {
            enabled: false,
            default_strategy: 'medoid',
            source_priority: [],
            column_strategies: { city: 'most_recent' },
            fd_groups: [],
            conflict_audit: false,
          },
          available_columns: ['city'],
          available_sources: [],
          preview: [
            {
              cluster_id: 'c_mix',
              cluster_size: 2,
              golden_record: { n: null, b: true, o: { a: 1 } },
              conflict_count: 2,
              conflicts: [
                { column: 'o', strategy: 'medoid', chosen: { a: 1 }, candidates: [null, { a: 1 }] },
              ],
            },
            { cluster_id: 'c_empty', cluster_size: 1, golden_record: {}, conflict_count: 0, conflicts: [] },
          ],
        });
      }),
      http.put('*/api/v1/outputs/survivorship', () => new HttpResponse(null, { status: 500 })),
    );

    renderWithProviders(<SurvivorshipEditor />);
    const refreshBtn = (await screen.findByTestId('survivorship-refresh-btn')) as HTMLButtonElement;
    await waitFor(() => expect(refreshBtn.disabled).toBe(false));
    fireEvent.click(refreshBtn);
    await waitFor(() => expect(screen.getByTestId('survivorship-preview-table').textContent).toContain('c_mix'));
    expect(screen.getByTestId('survivorship-conflict-badge').textContent).toContain('2 conflicts');

    fireEvent.click(screen.getByTestId('survivorship-enabled-switch'));
    fireEvent.click(screen.getByTestId('survivorship-conflict-audit-switch'));
    fireEvent.change(screen.getByTestId('survivorship-fd-groups'), { target: { value: 'a, b\nsingle\nc, d' } });
    fireEvent.click(screen.getByTestId('survivorship-save-btn'));
    await waitFor(() => expect((screen.getByTestId('survivorship-save-btn') as HTMLButtonElement).disabled).toBe(false));
    act(() => {
      useUIStore.getState().setSelectedProject('proj_surv_2');
    });
  });
});

describe('SurvivorshipEditor sparse payload and column strategy override clearing', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_surv_sparse');
  });

  it('handles sparse undefined fields in response and per-column override selection/reset', async () => {
    server.use(
      http.get('*/api/v1/outputs/survivorship', () =>
        HttpResponse.json({
          config: { enabled: false },
          available_columns: ['city'],
          preview: [{ cluster_id: 'c_s', cluster_size: 2, conflict_count: 1 }],
        }),
      ),
    );
    renderWithProviders(<SurvivorshipEditor />);
    await waitFor(() => expect(screen.getByTestId('survivorship-preview-table').textContent).toContain('c_s'));

    // Change default strategy & per-column override then reset to __default__
    const defSelect = screen.getByRole('textbox', { name: 'Default Survivorship Strategy' });
    fireEvent.click(defSelect);
    const mostRecentOpts = await screen.findAllByText('Most Recent');
    fireEvent.click(mostRecentOpts[0]!);

    const colSelect = screen.getByRole('textbox', { name: 'Strategy for city' });
    fireEvent.click(colSelect);
    const mostFreqOpts = await screen.findAllByText('Most Frequent');
    fireEvent.click(mostFreqOpts.at(-1)!);

    fireEvent.click(colSelect);
    const inheritOpts = await screen.findAllByText(/Inherit \(most_recent\)/);
    fireEvent.click(inheritOpts[0]!);
  });
});
