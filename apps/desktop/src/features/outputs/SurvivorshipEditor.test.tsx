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
});
