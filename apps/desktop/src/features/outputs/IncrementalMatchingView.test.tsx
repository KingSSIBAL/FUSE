import { describe, it, expect, vi, beforeEach } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { queryKeys } from '@/api/queryKeys';
import { closeActiveWorkspace, isProjectScopedQueryKey } from '@/state/workspacePersistence';
import { useUIStore } from '@/state/useUIStore';
import { IncrementalMatchingView } from './IncrementalMatchingView';

vi.mock('@tauri-apps/plugin-dialog', () => ({
  open: vi.fn<() => Promise<string | null>>(async () => null),
}));

describe('IncrementalMatchingView bridges query key scoping (F-001)', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_bridges', {
      id: 'proj_bridges',
      name: 'Bridges Project',
      path: 'C:/proj_bridges',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 0,
      totalRows: 100,
    });
  });

  it('uses project-scoped outputs root key so outputs invalidation refetches and closeActiveWorkspace evicts cache', async () => {
    let bridgesCalls = 0;
    server.use(
      http.get('*/api/v1/outputs/bridges', () => {
        bridgesCalls += 1;
        return HttpResponse.json({ directly_attached: bridgesCalls, bridges: [] });
      }),
      http.get('*/api/v1/outputs/tombstones', () => HttpResponse.json({ total: 0, items: [] })),
    );

    const { queryClient, unmount } = renderWithProviders(<IncrementalMatchingView />);
    await screen.findByText('Ambiguous Bridge Records (0 pending)');
    await waitFor(() => expect(bridgesCalls).toBe(1));

    const matchingKeys = queryClient
      .getQueryCache()
      .getAll()
      .map((q) => q.queryKey)
      .filter((k) => Array.isArray(k) && k[0] === 'outputs' && k[1] === 'bridges');
    expect(matchingKeys).toHaveLength(1);
    expect(isProjectScopedQueryKey(matchingKeys[0]!)).toBe(true);

    await queryClient.invalidateQueries({ queryKey: queryKeys.outputs.all });
    await waitFor(() => expect(bridgesCalls).toBe(2));

    unmount();
    const closed = await closeActiveWorkspace(null, queryClient);
    expect(closed).toBe(true);
    const remaining = queryClient
      .getQueryCache()
      .getAll()
      .filter((q) => Array.isArray(q.queryKey) && q.queryKey[0] === 'outputs' && q.queryKey[1] === 'bridges');
    expect(remaining).toHaveLength(0);
  });
});
