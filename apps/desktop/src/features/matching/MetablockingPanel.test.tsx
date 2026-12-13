import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { showToast } from '@/lib/toast';
import { useUIStore } from '@/state/useUIStore';
import { MetablockingPanel, type MetablockingRuleRef } from './MetablockingPanel';

const SAMPLE_RULES: MetablockingRuleRef[] = [
  { id: 'r1', sql: 'l.surname = r.surname', description: 'Exact surname', enabled: true },
];

function setProj(id: string): void {
  useUIStore.getState().setSelectedProject(id, {
    id,
    name: id,
    path: `C:/${id}`,
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: false,
    labelCount: 0,
  });
}

describe('MetablockingPanel API hydration, config save, preview & project-switch reset (F-087, F-093)', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    setProj('proj_mb_a');
  });

  it('hydrates config, saves toggle/method/k/max_block_size updates with downstream staleness, previews pruning, and passes axe', async () => {
    const user = userEvent.setup();
    const putBodies: Array<Record<string, unknown>> = [];
    const previewBodies: Array<Record<string, unknown>> = [];

    server.use(
      http.get('*/api/v1/blocking/metablocking', () =>
        HttpResponse.json({ enabled: false, method: 'arcs_rcnp', k: 15, max_block_size: 400 }),
      ),
      http.put('*/api/v1/blocking/metablocking', async ({ request }) => {
        const body = (await request.json()) as Record<string, unknown>;
        putBodies.push(body);
        return HttpResponse.json(body);
      }),
      http.post('*/api/v1/blocking/metablocking/preview', async ({ request }) => {
        const body = (await request.json()) as Record<string, unknown>;
        previewBodies.push(body);
        return HttpResponse.json({
          edge_reduction_pct: 62.5,
          raw_pairs: 1000,
          kept_pairs: 375,
          method: 'cbs_cnp',
          k: 20,
          max_block_size: 500,
        });
      }),
    );

    const { container } = renderWithProviders(<MetablockingPanel rules={SAMPLE_RULES} />);
    const toggle = await screen.findByLabelText('Enable ARCS RCNP meta-blocking');
    await waitFor(() => expect((screen.getByTestId('metablocking-preview-btn') as HTMLButtonElement).disabled).toBe(false));

    await user.click(toggle);
    await waitFor(() => expect(putBodies).toHaveLength(1));
    expect(putBodies[0]).toEqual({ enabled: true, method: 'arcs_rcnp', k: 15, max_block_size: 400 });
    expect(useUIStore.getState().stageStatuses.review.status).toBe('stale');

    const methodSelect = screen.getByLabelText('Meta-blocking pruning method');
    await user.selectOptions(methodSelect, 'cbs_cnp');
    await waitFor(() => expect(putBodies).toHaveLength(2));
    expect(putBodies[1]).toEqual({ enabled: true, method: 'cbs_cnp', k: 15, max_block_size: 400 });

    const topKInput = screen.getByLabelText('Meta-blocking top-k');
    await user.clear(topKInput);
    await user.type(topKInput, '20');
    await user.tab();
    await waitFor(() => expect(putBodies).toHaveLength(3));
    expect(putBodies[2]).toEqual({ enabled: true, method: 'cbs_cnp', k: 20, max_block_size: 400 });

    const maxBlockInput = screen.getByLabelText('Meta-blocking max block size');
    await user.clear(maxBlockInput);
    await user.type(maxBlockInput, '500');
    await user.tab();
    await waitFor(() => expect(putBodies).toHaveLength(4));
    expect(putBodies[3]).toEqual({ enabled: true, method: 'cbs_cnp', k: 20, max_block_size: 500 });

    await user.click(screen.getByTestId('metablocking-preview-btn'));
    const badge = await screen.findByTestId('metablocking-reduction-badge');
    expect(badge.textContent).toContain('-62.5% edges (375 / 1,000 pairs)');
    expect(previewBodies[0]).toMatchObject({
      enabled: true,
      method: 'cbs_cnp',
      k: 20,
      max_block_size: 500,
    });
    expect(await axe(container)).toHaveNoViolations();
  });

  it('resets loading=false on project switch while preview is in flight so Preview Pruning is never wedged (F-087)', async () => {
    let resolvePreview!: (r: Response) => void;

    server.use(
      http.get('*/api/v1/blocking/metablocking', () =>
        HttpResponse.json({ enabled: true, method: 'arcs_rcnp', k: 15, max_block_size: 400 }),
      ),
      http.post('*/api/v1/blocking/metablocking/preview', () =>
        new Promise<Response>((r) => {
          resolvePreview = r;
        }),
      ),
    );

    renderWithProviders(<MetablockingPanel rules={SAMPLE_RULES} />);
    const previewBtn = (await screen.findByTestId('metablocking-preview-btn')) as HTMLButtonElement;
    await waitFor(() => expect(previewBtn.disabled).toBe(false));

    fireEvent.click(previewBtn);
    await waitFor(() => expect(resolvePreview).toBeTypeOf('function'));
    expect(previewBtn.hasAttribute('data-loading')).toBe(true);

    act(() => {
      setProj('proj_mb_b');
    });

    await waitFor(() => {
      expect(screen.getByTestId('metablocking-preview-btn').hasAttribute('data-loading')).toBe(false);
    });
  });
});

describe('MetablockingPanel error toasts, cbs_cnp hydration, and 0% reduction badge', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    setProj('proj_mb_err');
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('hydrates cbs_cnp, surfaces PUT/preview errors, and renders gray 0% reduction badge', async () => {
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('p');
    let previewCalls = 0;

    server.use(
      http.get('*/api/v1/blocking/metablocking', () =>
        HttpResponse.json({ enabled: true, method: 'cbs_cnp', k: 12, max_block_size: 250 }),
      ),
      http.put('*/api/v1/blocking/metablocking', () => HttpResponse.json({ detail: 'save err' }, { status: 500 })),
      http.post('*/api/v1/blocking/metablocking/preview', () => {
        previewCalls += 1;
        if (previewCalls === 1) {
          return HttpResponse.json({
            enabled: true,
            method: 'arcs_rcnp',
            raw_pairs: 100,
            kept_pairs: 100,
            edge_reduction_pct: 0,
          });
        }
        return HttpResponse.json({ detail: 'preview err' }, { status: 500 });
      }),
    );

    renderWithProviders(<MetablockingPanel rules={SAMPLE_RULES} />);
    const select = (await screen.findByLabelText('Meta-blocking pruning method')) as HTMLSelectElement;
    await waitFor(() => expect(select.value).toBe('cbs_cnp'));

    fireEvent.change(select, { target: { value: 'arcs_rcnp' } });
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('Failed to save meta-blocking settings', expect.anything()));

    const previewBtn = screen.getByTestId('metablocking-preview-btn');
    await waitFor(() => expect((previewBtn as HTMLButtonElement).disabled).toBe(false));

    fireEvent.click(previewBtn);
    const badge = await screen.findByTestId('metablocking-reduction-badge');
    expect(badge.textContent).toContain('-0.0% edges');

    fireEvent.click(previewBtn);
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('Meta-blocking preview failed', expect.anything()));
  });
});
