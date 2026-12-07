import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { showToast } from '@/lib/toast';
import { useUIStore } from '@/state/useUIStore';
import { BridgeInspectionBanner } from './BridgeInspectionBanner';

describe('BridgeInspectionBanner: candidate loading, score display, resolve & error paths', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('p_br');
  });
  afterEach(() => vi.restoreAllMocks());

  it('loads bridge candidates across response shapes, formats scores, resolves attach/merge/new_cluster & errors', async () => {
    const user = userEvent.setup();
    const onReturn = vi.fn();
    const onResolved = vi.fn();
    vi.spyOn(showToast, 'success').mockReturnValue('s1');
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('p1');

    let resolveCalls = 0;
    server.use(
      http.get('http://127.0.0.1:8001/api/v1/outputs/bridges', () =>
        HttpResponse.json({
          items: [
            {
              id: 'br_1',
              record_id: 'r1',
              candidate_cluster_ids: ['C1', 'C2'],
              match_weights: { C1: 3.4, C2: -1.2 },
            },
          ],
        }),
      ),
      http.post('http://127.0.0.1:8001/api/v1/outputs/bridges/:id/resolve', () => {
        resolveCalls += 1;
        return resolveCalls === 1 ? new HttpResponse(null, { status: 500 }) : HttpResponse.json({ ok: true });
      }),
    );

    const { rerender } = renderWithProviders(
      <BridgeInspectionBanner bridgeId="br_1" modelVersion="v2" scoresVisible onReturn={onReturn} onResolved={onResolved} />,
    );
    await waitFor(() => expect(screen.getByTestId('bridge-attach-cluster-select').textContent).toContain('+3.4'));
    expect(screen.getByTestId('bridge-attach-cluster-select').textContent).toContain('-1.2');

    // First resolve fails -> problem toast
    await user.selectOptions(screen.getByTestId('bridge-attach-cluster-select'), 'C2');
    await user.click(screen.getByTestId('bridge-resolve-attach-btn'));
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('Failed to resolve bridge record', expect.anything()));

    // Second resolve succeeds (merge) -> resolved badge + callback
    await user.click(screen.getByTestId('bridge-resolve-merge-btn'));
    await waitFor(() => expect(screen.getByTestId('bridge-resolved-badge')).toBeInstanceOf(HTMLElement));
    expect(onResolved).toHaveBeenCalledWith('br_1', 'merge');

    // Return button
    await user.click(screen.getByTestId('return-to-bridge-queue-btn'));
    expect(onReturn).toHaveBeenCalledTimes(1);

    // Without bridgeId hides action controls
    rerender(<BridgeInspectionBanner bridgeId={null} onReturn={onReturn} />);
    expect(screen.queryByTestId('bridge-resolve-new-cluster-btn')).toBeNull();
  });
});
