import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { useJobStore } from '@/state/useJobStore';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { IncrementalMatchingView } from '@/features/outputs/IncrementalMatchingView';
import { ReviewView } from '../ReviewView';

function resetReviewFocusTestState() {
  useUIStore.getState().resetUIStore();
  useReviewStore.getState().resetReviewStore();
  useJobStore.getState().resetJobStore();
  useJobProgressStore.getState().resetProgress();
  useUIStore.getState().setSelectedProject('proj_rev_ex', {
    id: 'proj_rev_ex',
    name: 'Review Extra Project',
    path: 'C:/proj_rev_ex',
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: false,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: false,
    labelCount: 0,
  });
  useUIStore.getState().setActiveStage('review', 'queue');
}

describe('ReviewFocusAndHoldout Bridge Focus Mode (REV-10 / OUT-06)', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('launches Bridge Candidate Inspection in Focus Mode from IncrementalMatchingView, passes queue_source=bridge, and returns to bridge queue', async () => {
    const user = userEvent.setup();
    const ticketParams: Array<{ queue_source: string | null; bridge_id: string | null; record_id: string | null }> = [];
    const labelBodies: Array<Record<string, unknown>> = [];

    useUIStore.getState().updateProjectMetadata({ hasClusters: true });
    useUIStore.getState().setActiveStage('outputs', 'incremental');

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_focus_1',
            record_id: 'rec_77',
            source_dataset: 'orders',
            candidate_cluster_ids: ['C_10', 'C_20'],
            match_weights: { C_10: 6.4, C_20: 5.1 },
          },
        ]),
      ),
      http.get('*/api/v1/outputs/clusters/:clusterId', ({ params }) =>
        HttpResponse.json({
          cluster_id: String(params['clusterId']),
          records:
            params['clusterId'] === 'C_10'
              ? [{ unique_id: 'cust_10', source_dataset: 'crm' }]
              : [{ unique_id: 'cust_20', source_dataset: 'crm' }],
        }),
      ),
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_prev',
            label_set_id: 'ls_human_1',
            label_set_kind: 'human',
            model_in_version: 'v1',
            status: 'completed',
            record_ids: ['orders:1:orders:2'],
            started_at: '2026-01-01T00:00:00Z',
          },
        ]),
      ),
      http.get('*/api/v1/review/tool-ticket', ({ request }) => {
        const sp = new URL(request.url).searchParams;
        ticketParams.push({ queue_source: sp.get('queue_source'), bridge_id: sp.get('bridge_id'), record_id: sp.get('record_id') });
        return HttpResponse.json({ ticket_id: 't_br', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_br', expires_in_s: 60 });
      }),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: 'lbl_br_1' });
      }),
    );

    const incRender = renderWithProviders(<IncrementalMatchingView />);
    const inspectBtn = await screen.findByTestId('inspect-bridge-focus-btn');
    await user.click(inspectBtn);

    await waitFor(() => {
      expect(useUIStore.getState().activeStage).toBe('review');
    });
    expect(useUIStore.getState().activeSubStep.review).toBe('queue');
    expect(useUIStore.getState().isFocusMode).toBe(true);
    expect(useReviewStore.getState().queueSource).toBe('bridge');
    expect(useReviewStore.getState().candidatePairs).toEqual([
      { uid_l: 'rec_77', src_l: 'orders', uid_r: 'cust_10', src_r: 'crm', matchWeight: 6.4 },
      { uid_l: 'rec_77', src_l: 'orders', uid_r: 'cust_20', src_r: 'crm', matchWeight: 5.1 },
    ]);
    incRender.unmount();

    const { container } = renderWithProviders(<ReviewView />);
    expect(await screen.findByTestId('bridge-inspection-banner')).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('bridge-inspection-badge').textContent).toBe('Bridge Candidate Inspection');
    await waitFor(() => {
      expect(ticketParams).toContainEqual({
        queue_source: 'bridge',
        bridge_id: 'br_focus_1',
        record_id: 'orders:rec_77:crm:cust_10',
      });
    });
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => {
      expect(labelBodies[0]).toMatchObject({
        label_set_id: 'ls_human_1',
        queue_source: 'bridge',
        uid_l: 'rec_77',
        src_l: 'orders',
        uid_r: 'cust_10',
        src_r: 'crm',
        clerical_match_score: 1.0,
      });
    });

    await user.click(screen.getByTestId('return-to-bridge-queue-btn'));
    expect(useUIStore.getState().activeStage).toBe('outputs');
    expect(useUIStore.getState().activeSubStep.outputs).toBe('incremental');
    expect(useUIStore.getState().isFocusMode).toBe(false);
  });
});

describe('ReviewFocusAndHoldout prefixed bridge record_id stripping in Focus Mode', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('strips redundant case-insensitive <src>: prefixes in handleInspectInFocusMode before formatting ticket record_id', async () => {
    const user = userEvent.setup();
    const ticketIds: Array<string | null> = [];

    useUIStore.getState().updateProjectMetadata({ hasClusters: true });
    useUIStore.getState().setActiveStage('outputs', 'incremental');

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_prefixed',
            record_id: 'Sales_B:11',
            source_dataset: 'Sales_B',
            candidate_cluster_ids: ['C_99'],
            match_weights: { C_99: 6.1 },
          },
        ]),
      ),
      http.get('*/api/v1/outputs/clusters/:clusterId', () =>
        HttpResponse.json({
          cluster_id: 'C_99',
          records: [
            { unique_id: 'sales_b:11', source_dataset: 'Sales_B' },
            { unique_id: 'sales_a:1', source_dataset: 'Sales_A' },
          ],
        }),
      ),
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([])),
      http.get('*/api/v1/review/tool-ticket', ({ request }) => {
        ticketIds.push(new URL(request.url).searchParams.get('record_id'));
        return HttpResponse.json({ ticket_id: 't_pfx', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_pfx', expires_in_s: 60 });
      }),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
    );

    const incRender = renderWithProviders(<IncrementalMatchingView />);
    await user.click(await screen.findByTestId('inspect-bridge-focus-btn'));
    await waitFor(() => {
      expect(useUIStore.getState().activeStage).toBe('review');
    });
    expect(useReviewStore.getState().candidatePairs).toEqual([
      { uid_l: '11', src_l: 'Sales_B', uid_r: '1', src_r: 'Sales_A', matchWeight: 6.1 },
    ]);
    incRender.unmount();

    renderWithProviders(<ReviewView />);
    await waitFor(() => {
      expect(ticketIds).toContain('Sales_B:11:Sales_A:1');
    });
  });
});

describe('ReviewFocusAndHoldout synthetic bridge cluster fallback guard', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('guards synthetic bridge cluster fallback from persisting cluster IDs or calling score-pair', async () => {
    const user = userEvent.setup();
    let scorePairCalls = 0;
    const labelBodies: Array<Record<string, unknown>> = [];

    useUIStore.getState().updateProjectMetadata({ hasClusters: true });
    useUIStore.getState().setActiveStage('outputs', 'incremental');
    useReviewStore.setState({ hideScores: false });

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_syn_1',
            record_id: 'rec_88',
            source_dataset: 'orders',
            candidate_cluster_ids: ['C_EMPTY'],
            match_weights: { C_EMPTY: 4.2 },
          },
        ]),
      ),
      http.get('*/api/v1/outputs/clusters/:clusterId', () => HttpResponse.json({ cluster_id: 'C_EMPTY', records: [] })),
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([])),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 't_syn', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_syn', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/charts/score-pair', () => {
        scorePairCalls += 1;
        return HttpResponse.json({ spec: null });
      }),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: 'lbl_syn' });
      }),
    );

    const incRender = renderWithProviders(<IncrementalMatchingView />);
    await user.click(await screen.findByTestId('inspect-bridge-focus-btn'));
    await waitFor(() => {
      expect(useUIStore.getState().activeStage).toBe('review');
    });
    expect(useReviewStore.getState().candidatePairs[0]?.isClusterSynthetic).toBe(true);
    incRender.unmount();

    renderWithProviders(<ReviewView />);
    expect((await screen.findByTestId('decision-match-btn')).hasAttribute('disabled')).toBe(true);
    expect(screen.getByTestId('decision-non-match-btn').hasAttribute('disabled')).toBe(true);
    expect(screen.getByTestId('decision-unsure-btn').hasAttribute('disabled')).toBe(true);

    await user.keyboard('mnu');
    expect(labelBodies).toEqual([]);
    expect(scorePairCalls).toBe(0);
  });
});

describe('ReviewFocusAndHoldout 70/30 Focus Mode split, shortcut strip, clerical note & blind holdout quarantine', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('renders non-scrolling 70/30 Focus Mode split without Tabs.List, persists clerical note, shows 32px shortcut strip, and uses hover:bg-muted', async () => {
    const user = userEvent.setup();
    const nonce = '0123456789abcdef0123456789abcdef';
    const labelBodies: Array<Record<string, unknown>> = [];
    let scorePairCalls = 0;

    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_fm_split',
            round_number: 1,
            label_set_id: 'set_1',
            status: 'in_progress',
            current_index: 0,
            record_ids: ['default:1:default:2', 'default:3:default:4'],
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 't_fm', nonce, url: '/api/v1/review/tool/t_fm', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/charts/score-pair', () => {
        scorePairCalls += 1;
        return HttpResponse.json({ spec: null });
      }),
      http.put('*/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ status: 'ok' })),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: `lbl_fm_${String(labelBodies.length)}` });
      }),
    );

    const { container } = renderWithProviders(<ReviewView />);
    expect(await screen.findByRole('heading', { level: 1, name: 'Clerical Review Queue' })).toBeInstanceOf(HTMLElement);
    const iframe = await screen.findByTitle('Splink Review Framing');
    const childWin = { postMessage: vi.fn() } as unknown as Window;
    Object.defineProperty(iframe, 'contentWindow', { value: childWin, configurable: true });
    act(() => {
      window.dispatchEvent(
        new MessageEvent('message', {
          source: childWin,
          origin: 'null',
          data: { type: 'FUSE.columns', nonce, all_columns: ['first_name', 'surname'], visible_columns: ['first_name', 'surname'] },
        }),
      );
    });

    await user.click(await screen.findByTestId('review-columns-dropdown'));
    const colMenuItem = await screen.findByRole('menuitemcheckbox', { name: 'first_name' });
    expect(colMenuItem.className).toContain('hover:bg-muted');
    expect(colMenuItem.className).not.toContain('hover:bg-gray-100');
    expect(colMenuItem.className).not.toContain('dark:hover:bg-dark-6');

    await user.click(screen.getByTestId('toggle-focus-mode-btn'));
    expect(screen.queryByRole('tablist')).toBeNull();

    const splitGrid = screen.getByTestId('focus-mode-split');
    expect(splitGrid.className).toContain('grid-cols-[1fr_minmax(320px,30%)]');
    expect(splitGrid.className).toContain('min-h-0');

    const shortcutStrip = screen.getByTestId('focus-shortcut-strip');
    expect(shortcutStrip.className).toContain('h-8');
    expect(shortcutStrip.textContent).toContain('Match');
    expect(shortcutStrip.textContent).toContain('Non-match');
    expect(shortcutStrip.textContent).toContain('Unsure');
    expect(shortcutStrip.textContent).toContain('Retrain');
    expect(shortcutStrip.textContent).toContain('Exit focus');

    const progressGroup = screen.getByTestId('focus-progress-group');
    expect(progressGroup.textContent).toContain('Labeled 0 / 2');
    const progressBar = screen.getByRole('progressbar', { name: 'Review round labeling progress' });
    expect(progressBar.getAttribute('aria-valuenow')).toBe('0');
    expect(screen.getByTestId('focus-queue-source-badge').textContent).toBe('source: uncertain');

    expect(screen.queryByText('Bayesian Evidence Breakdown')).toBeNull();
    expect(scorePairCalls).toBe(0);

    await user.click(screen.getByTestId('toggle-blind-scores-btn'));
    expect(await screen.findByText('Bayesian Evidence Breakdown')).toBeInstanceOf(HTMLElement);
    expect(scorePairCalls).toBeGreaterThan(0);

    const noteInput = screen.getByTestId('review-note-input');
    await user.type(noteInput, 'Confirmed middle name');
    expect(labelBodies).toHaveLength(0);

    await user.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => {
      expect(labelBodies[0]).toMatchObject({
        uid_l: '1',
        uid_r: '2',
        clerical_match_score: 1.0,
        note: 'Confirmed middle name',
      });
    });
    expect(screen.getByTestId('focus-progress-group').textContent).toContain('Labeled 1 / 2');
    expect(screen.getByRole('progressbar', { name: 'Review round labeling progress' }).getAttribute('aria-valuenow')).toBe('50');

    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('ReviewFocusAndHoldout Focus Mode blind holdout quarantine & in-place bridge resolution', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('quarantines Waterfall and match weights inside Focus Mode when a 4-band holdout round is active', async () => {
    const user = userEvent.setup();
    let scorePairCalls = 0;

    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_fm_ho',
            round_number: 1,
            label_set_id: 'ls_ho',
            label_set_kind: 'holdout',
            is_holdout: true,
            status: 'in_progress',
            current_index: 0,
            record_ids: ['default:10:default:20'],
            metrics_delta: { kind: 'holdout_4band' },
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.89, labels_count: 0 })),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 't_fm_ho', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_fm_ho', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/charts/score-pair', () => {
        scorePairCalls += 1;
        return HttpResponse.json({ detail: 'Locked' }, { status: 409 });
      }),
    );

    useReviewStore.setState({ hideScores: false });
    const { container } = renderWithProviders(<ReviewView />);
    await screen.findByTestId('holdout-dataset-badge');

    await user.click(screen.getByTestId('toggle-focus-mode-btn'));
    expect(screen.queryByRole('tablist')).toBeNull();
    expect((screen.getByTestId('toggle-blind-scores-btn') as HTMLButtonElement).disabled).toBe(true);
    expect(screen.queryByText('Bayesian Evidence Breakdown')).toBeNull();
    expect(scorePairCalls).toBe(0);

    fireEvent.keyDown(document.body, { key: 'b', bubbles: true });
    expect(useReviewStore.getState().hideScores).toBe(true);
    expect(screen.queryByText('Bayesian Evidence Breakdown')).toBeNull();
    expect(scorePairCalls).toBe(0);
    expect(await axe(container)).toHaveNoViolations();
  });

  it('resolves incremental bridges directly inside ReviewView Focus Mode without exiting to Stage 4', async () => {
    const user = userEvent.setup();
    const resolvedPayloads: Array<Record<string, unknown>> = [];

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_in_focus',
            record_id: 'rec_90',
            source_dataset: 'delta',
            candidate_cluster_ids: ['C_1', 'C_2'],
            match_weights: { C_1: 7.2, C_2: 5.8 },
          },
        ]),
      ),
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([])),
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ ticket_id: 't_br_fm', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_br_fm', expires_in_s: 60 }),
      ),
      http.post('*/api/v1/outputs/bridges/br_in_focus/resolve', async ({ request }) => {
        resolvedPayloads.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ bridge_id: 'br_in_focus', status: 'resolved' });
      }),
    );

    useReviewStore.getState().startBridgeInspection({
      bridgeId: 'br_in_focus',
      pairs: [{ uid_l: 'rec_90', src_l: 'delta', uid_r: 'cust_1', src_r: 'crm', matchWeight: 7.2 }],
    });
    useUIStore.getState().setFocusMode(true);

    const { container } = renderWithProviders(<ReviewView />);
    const mergeBtn = await screen.findByTestId('bridge-resolve-merge-btn');
    await waitFor(() => expect((mergeBtn as HTMLButtonElement).disabled).toBe(false));
    await user.click(mergeBtn);

    await waitFor(() => expect(resolvedPayloads).toEqual([{ action: 'merge' }]));
    expect(await screen.findByTestId('bridge-resolved-badge')).toBeInstanceOf(HTMLElement);
    expect(useUIStore.getState().activeStage).toBe('review');
    expect(useUIStore.getState().isFocusMode).toBe(true);
    expect(await axe(container)).toHaveNoViolations();
  });
});
