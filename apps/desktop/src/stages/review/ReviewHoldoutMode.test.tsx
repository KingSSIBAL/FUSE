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

function setupHoldoutWorkbenchServer(
  nonce: string,
  captures: {
    holdoutBodies: Array<Record<string, unknown>>;
    labelBodies: Array<Record<string, unknown>>;
    exportBodies: Array<Record<string, unknown>>;
    importBodies: Array<Record<string, unknown>>;
    onRetrain: () => void;
    onHumanSet: () => void;
  },
) {
  let hasHoldoutRound = false;
  server.use(
    http.get('*/api/v1/review/rounds', () => HttpResponse.json(hasHoldoutRound ? [{
      id: 'r_ho_1', round_number: 1, label_set_id: 'ls_ho', label_set_kind: 'holdout',
      status: 'in_progress', current_index: 0, record_ids: ['ho:::acct:10:::ho:::acct:20'],
      metrics_delta: { kind: 'holdout_4band', cutpoints: [-4, 0, 4], N_h: [500, 100, 50, 25], n_sampled: [1, 0, 0, 0] },
    }] : [])),
    http.post('*/api/v1/review/holdout-sample', async ({ request }) => {
      captures.holdoutBodies.push((await request.json()) as Record<string, unknown>);
      hasHoldoutRound = true;
      return HttpResponse.json({ status: 'queued', job_id: 'job_ho_bench', label_set_id: 'ls_ho' });
    }),
    http.get('*/api/v1/jobs/job_ho_bench', () => HttpResponse.json({ status: 'done' })),
    http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 'v1', applied: true, threshold_weight: 2.0 }] })),
    http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ precision: 0.91, recall: 0.87, f1: 0.89, labels_count: 1, truth_col: null })),
    http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 't_ho', nonce, url: '/api/v1/review/tool/t_ho', expires_in_s: 60 })),
    http.post('*/api/v1/review/rounds/r_ho_1/export-worksheet', async ({ request }) => {
      const body = (await request.json()) as Record<string, unknown>;
      captures.exportBodies.push(body);
      return HttpResponse.json({ status: 'exported', round_id: 'r_ho_1', path: `C:/proj_rev_ex/ws.${String(body.format)}`, format: body.format, row_count: 1 });
    }),
    http.post('*/api/v1/review/labels/import', async ({ request }) => {
      captures.importBodies.push((await request.json()) as Record<string, unknown>);
      return HttpResponse.json({ imported_count: 1, positive_count: 1, negative_count: 0 });
    }),
    http.post('*/api/v1/review/labels', async ({ request }) => {
      captures.labelBodies.push((await request.json()) as Record<string, unknown>);
      return HttpResponse.json({ label_id: 'lbl_ho_1' });
    }),
    http.put('*/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ status: 'ok' })),
    http.post('*/api/v1/review/rounds/:id/retrain', () => { captures.onRetrain(); return HttpResponse.json({ detail: 'Forbidden' }, { status: 409 }); }),
    http.get('*/api/v1/review/label-sets', () => HttpResponse.json([{ id: 'ls_ho', kind: 'holdout', name: 'Holdout' }])),
    http.post('*/api/v1/review/label-sets', () => { captures.onHumanSet(); return HttpResponse.json({ id: 'ls_hum', kind: 'human' }); }),
    http.post('*/api/v1/review/rounds', () => HttpResponse.json({ id: 'r_hum_1', label_set_id: 'ls_hum', status: 'in_progress', record_ids: ['default:1:default:2'] })),
  );
  return { clearHoldout: () => { hasHoldoutRound = false; } };
}

describe('ReviewFocusAndHoldout 4-band holdout dataset and blind review', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('generates 4-band holdout dataset (queued & ready), enforces blind review, exports/imports worksheets, and blocks retrain', async () => {
    const nonce = '0123456789abcdef0123456789abcdef';
    const holdoutBodies: Array<Record<string, unknown>> = [];
    const labelBodies: Array<Record<string, unknown>> = [];
    const exportBodies: Array<Record<string, unknown>> = [];
    const importBodies: Array<Record<string, unknown>> = [];
    let retrainCalls = 0;
    let createdHumanSets = 0;

    const { clearHoldout } = setupHoldoutWorkbenchServer(nonce, {
      holdoutBodies, labelBodies, exportBodies, importBodies,
      onRetrain: () => { retrainCalls += 1; },
      onHumanSet: () => { createdHumanSets += 1; },
    });
    useReviewStore.setState({ hideScores: false });
    renderWithProviders(<ReviewView />);

    fireEvent.click(await screen.findByTestId('generate-holdout-btn'));
    const holdoutBadge = await screen.findByTestId('holdout-dataset-badge');
    expect(holdoutBadge).toBeInstanceOf(HTMLElement);
    expect(holdoutBodies).toEqual([{ n_per_band: 250, cutpoints: [-4, 0, 4] }]);
    expect(useReviewStore.getState().hideScores).toBe(true);

    const blindBtn = screen.getByTestId('toggle-blind-scores-btn') as HTMLButtonElement;
    expect(blindBtn.disabled).toBe(true);
    await waitFor(() => expect(screen.queryByTestId('auto-label-round-btn')).toBeNull());
    expect(blindBtn.getAttribute('aria-pressed')).toBe('false');
    fireEvent.keyDown(document.body, { key: 'b', bubbles: true });
    expect(useReviewStore.getState().hideScores).toBe(true);
    expect(screen.queryByText('Bayesian Evidence Breakdown')).toBeNull();

    const iframe = await screen.findByTitle('Splink Review Framing');
    await waitFor(() => expect(iframe.getAttribute('src')).toContain('/api/v1/review/tool/t_ho'), { timeout: 3000 });
    const postSpy = vi.fn();
    Object.defineProperty(iframe, 'contentWindow', { value: { postMessage: postSpy }, configurable: true });
    fireEvent.load(iframe);
    await waitFor(
      () => expect(postSpy).toHaveBeenCalledWith({ type: 'slt:set-scores-visible', scores_visible: false, nonce }, '*'),
      { timeout: 3000 },
    );

    fireEvent.click(screen.getByTestId('export-worksheet-btn'));
    await waitFor(() => expect(exportBodies).toEqual([{ format: 'xlsx' }]));
    fireEvent.change(screen.getByTestId('worksheet-format-select'), { target: { value: 'csv' } });
    fireEvent.click(screen.getByTestId('export-worksheet-btn'));
    await waitFor(() => expect(exportBodies).toEqual([{ format: 'xlsx' }, { format: 'csv' }]));

    fireEvent.click(screen.getByTestId('import-annotations-btn'));
    fireEvent.change(await screen.findByTestId('import-file-path-input'), { target: { value: 'C:/proj_rev_ex/ws.csv' } });
    fireEvent.click(screen.getByTestId('submit-import-labels-btn'));
    await waitFor(() => expect(importBodies[0]).toMatchObject({ file_path: 'C:/proj_rev_ex/ws.csv', kind: 'holdout', round_id: 'r_ho_1' }));

    fireEvent.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => expect(labelBodies[0]).toMatchObject({ uid_l: 'acct:10', uid_r: 'acct:20', src_l: 'ho', src_r: 'ho', queue_source: 'holdout', scores_visible: false, clerical_match_score: 1.0 }));

    const retrainBtn = (await screen.findByTestId('retrain-round-btn')) as HTMLButtonElement;
    expect(retrainBtn.disabled).toBe(true);
    expect(screen.getByText('+1 Labels Incorporated')).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('holdout-quarantine-badge').textContent).toContain('Holdout Dataset (Quarantined from Training)');
    fireEvent.click(retrainBtn);
    expect(retrainCalls).toBe(0);

    fireEvent.click(screen.getByRole('button', { name: 'View Holdout Evaluation' }));
    const htBadge = await screen.findByTestId('ht-unbiased-badge');
    expect(htBadge).toBeInstanceOf(HTMLElement);

    fireEvent.click(screen.getByRole('tab', { name: /Interactive Queue/i }));
    act(() => {
      clearHoldout();
      useReviewStore.getState().resetReviewStore();
    });
    fireEvent.click(await screen.findByTestId('start-review-round-btn'));
    await waitFor(() => expect(createdHumanSets).toBe(1));
  });
});

describe('ReviewFocusAndHoldout accuracy dashboard holdout vs training evaluation', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('toggles HT-weighted Holdout Evaluation vs Training Pairs in AccuracyDashboard without leaking holdout pair weights', async () => {
    const kpiModes: Array<string | null> = [];
    const curveModes: Array<string | null> = [];
    let prChartCalls = 0;
    let rocChartCalls = 0;
    let waterfallCalls = 0;
    let previewPairCalls = 0;
    server.use(
      http.get('*/api/v1/review/rounds', () => HttpResponse.json([{
        id: 'r_ho_dash',
        round_number: 1,
        label_set_id: 'ls_ho',
        label_set_kind: 'holdout',
        status: 'in_progress',
        current_index: 0,
        record_ids: ['default:::11:::default:::22'],
        metrics_delta: { kind: 'holdout_4band' },
      }])),
      http.get('*/api/v1/review/tool-ticket', () => HttpResponse.json({ ticket_id: 't_hd', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_hd', expires_in_s: 60 })),
      http.get('*/api/v1/dashboard/kpis', ({ request }) => {
        const mode = new URL(request.url).searchParams.get('evaluation_mode');
        kpiModes.push(mode);
        return HttpResponse.json(mode === 'holdout'
          ? { precision: 0.88, recall: 0.82, f1: 0.849, f1_ci95: 0.024, pr_auc: 0.912, mcc: 0.831, labels_count: 120 }
          : { precision: 0.96, recall: 0.94, f1: 0.95, pr_auc: 0.98, mcc: 0.93, labels_count: 30 });
      }),
      http.get('*/api/v1/charts/match_weights_histogram', () => HttpResponse.json({ spec: null })),
      http.get('*/api/v1/charts/precision_recall', () => {
        prChartCalls += 1;
        return HttpResponse.json({ spec: null });
      }),
      http.get('*/api/v1/charts/roc', () => {
        rocChartCalls += 1;
        return HttpResponse.json({ spec: null });
      }),
      http.get('*/api/v1/dashboard/curves', ({ request }) => {
        curveModes.push(new URL(request.url).searchParams.get('evaluation_mode'));
        return HttpResponse.json({
          precision_recall: [{ x: 0.82, y: 0.88, threshold: 0.0 }],
          roc: [{ x: 0.02, y: 0.82, threshold: 0.0 }],
        });
      }),
      http.get('*/api/v1/predict/pairs', () => {
        previewPairCalls += 1;
        return HttpResponse.json({ rows: [{ join_key_l: '11', join_key_r: '22', match_weight: 9.5 }] });
      }),
      http.post('*/api/v1/charts/score-pair', () => {
        waterfallCalls += 1;
        return HttpResponse.json({ spec: null });
      }),
    );

    renderWithProviders(<ReviewView />);
    await screen.findByTestId('holdout-dataset-badge');
    fireEvent.click(screen.getByRole('tab', { name: /Accuracy Dashboard/i }));

    const holdoutToggle = await screen.findByTestId('eval-mode-holdout-btn');
    fireEvent.click(holdoutToggle);
    const htBadge = await screen.findByTestId('ht-unbiased-badge');
    expect(htBadge).toBeInstanceOf(HTMLElement);
    expect(htBadge.textContent).toBe('HT Weighted');
    const scoreVal = await screen.findByText('0.849');
    expect(scoreVal).toBeInstanceOf(HTMLElement);
    const scopeTxt = screen.getByTestId('holdout-estimator-scope').textContent ?? '';
    expect(scopeTxt).toContain('design-unbiased');
    expect(scopeTxt).toContain('ratio estimates');
    expect(scopeTxt).toContain('blocker-generated eligible candidate pairs only');
    expect(screen.getByTestId('ht-f1-ci95').textContent).toBe('±0.024 (approx. 95% CI)');
    expect(screen.getByTestId('ht-f1-ci95').getAttribute('title')).toContain('coverage is not guaranteed to be exactly 95%');
    expect(screen.getByText('Pairwise sample (no cluster graph)')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('P: 0.880')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('R: 0.820')).toBeInstanceOf(HTMLElement);
    const curvesGrid = await screen.findByTestId('pr-roc-curves-grid');
    expect(curvesGrid).toBeInstanceOf(HTMLElement);
    expect(curveModes).toContain('holdout');

    fireEvent.click(screen.getByTestId('eval-mode-training-btn'));
    const trainingScore = await screen.findByText('0.950');
    expect(trainingScore).toBeInstanceOf(HTMLElement);
    expect(kpiModes).toContain('training');
    await waitFor(() => expect(curveModes).toContain('training'));
    expect(prChartCalls).toBe(0);
    expect(rocChartCalls).toBe(0);

    fireEvent.click(screen.getByRole('tab', { name: 'Bayesian Waterfall Breakdown' }));
    await screen.findByRole('status', { name: 'No pair selected for waterfall breakdown' });
    expect(previewPairCalls).toBe(0);
    expect(waterfallCalls).toBe(0);
  });
});

describe('ReviewFocusAndHoldout tool-ticket scores_visible and postMessage reveal', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('passes scores_visible and model_version to tool-ticket/labels and reveals via postMessage without ticket refetch', async () => {
    const nonce = '0123456789abcdef0123456789abcdef';
    const ticketQueries: Array<{ scores_visible: string | null; model_version: string | null }> = [];
    const labelBodies: Array<Record<string, unknown>> = [];
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([{ id: 'r_sv', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, model_in_version: 'v0002', record_ids: ['default:1:default:2', 'default:3:default:4'] }]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', ({ request }) => {
        const sp = new URL(request.url).searchParams;
        ticketQueries.push({ scores_visible: sp.get('scores_visible'), model_version: sp.get('model_version') });
        return HttpResponse.json({ ticket_id: `t_sv_${ticketQueries.length}`, nonce, url: `/api/v1/review/tool/t_sv_${ticketQueries.length}`, expires_in_s: 60 });
      }),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
      http.put('*/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ status: 'ok' })),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: `lbl_sv_${labelBodies.length}` });
      }),
    );

    renderWithProviders(<ReviewView />);
    const iframe = await screen.findByTitle('Splink Review Framing');
    await waitFor(() => {
      expect(ticketQueries).toEqual([{ scores_visible: 'false', model_version: 'v0002' }]);
      expect(iframe.getAttribute('src')).toContain('/api/v1/review/tool/t_sv_1');
    }, { timeout: 3000 });

    const postSpy = vi.fn();
    Object.defineProperty(iframe, 'contentWindow', { value: { postMessage: postSpy }, configurable: true });
    fireEvent.load(iframe);
    await waitFor(
      () => expect(postSpy).toHaveBeenCalledWith({ type: 'slt:set-scores-visible', scores_visible: false, nonce }, '*'),
      { timeout: 3000 },
    );
    postSpy.mockClear();

    fireEvent.click(screen.getByTestId('toggle-blind-scores-btn'));
    await waitFor(
      () => expect(postSpy).toHaveBeenCalledWith({ type: 'slt:set-scores-visible', scores_visible: true, nonce }, '*'),
      { timeout: 3000 },
    );
    expect(ticketQueries).toHaveLength(1);

    fireEvent.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => {
      expect(labelBodies[0]).toMatchObject({ scores_visible: true, model_version: 'v0002' });
      expect(ticketQueries).toEqual([{ scores_visible: 'false', model_version: 'v0002' }, { scores_visible: 'true', model_version: 'v0002' }]);
    });
  });
});

describe('ReviewFocusAndHoldout project-wide blind holdout lock and Bridge Focus Mode (REV-10 / OUT-06)', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('enforces project-wide blind lock on human rounds whenever any round in roundsList has is_holdout=true and status=in_progress', async () => {
    const user = userEvent.setup();
    const labelBodies: Array<Record<string, unknown>> = [];
    const ticketScoresVis: Array<string | null> = [];

    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_human_1',
            round_number: 1,
            label_set_id: 'set_human',
            label_set_kind: 'human',
            is_holdout: false,
            status: 'in_progress',
            current_index: 0,
            model_in_version: 'v1',
            record_ids: ['default:1:default:2'],
            started_at: '2026-01-01T00:00:00Z',
          },
          {
            id: 'r_holdout_bg',
            round_number: 2,
            label_set_id: 'set_ho',
            is_holdout: true,
            status: 'in_progress',
            current_index: 0,
            model_in_version: 'v1',
            record_ids: ['default:9:default:10'],
            started_at: '2026-01-02T00:00:00Z',
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.9, labels_count: 0, truth_col: 'cluster' })),
      http.get('*/api/v1/review/tool-ticket', ({ request }) => {
        ticketScoresVis.push(new URL(request.url).searchParams.get('scores_visible'));
        return HttpResponse.json({ ticket_id: 't_lock', nonce: '0123456789abcdef0123456789abcdef', url: '/api/v1/review/tool/t_lock', expires_in_s: 60 });
      }),
      http.put('*/api/v1/review/rounds/:id/cursor', () => HttpResponse.json({ status: 'ok' })),
      http.post('*/api/v1/review/labels', async ({ request }) => {
        labelBodies.push((await request.json()) as Record<string, unknown>);
        return HttpResponse.json({ label_id: 'lbl_locked_1' });
      }),
    );

    useReviewStore.setState({ hideScores: false });
    const { container } = renderWithProviders(<ReviewView />);

    await waitFor(() => {
      const blindBtn = screen.getByTestId('toggle-blind-scores-btn') as HTMLButtonElement;
      expect(blindBtn.disabled).toBe(true);
      expect(blindBtn.textContent).toContain('Blind Mode (Locked)');
      expect(useReviewStore.getState().hideScores).toBe(true);
      expect(ticketScoresVis).toContain('false');
    });
    expect(await axe(container)).toHaveNoViolations();

    fireEvent.keyDown(document.body, { key: 'b', bubbles: true });
    expect(useReviewStore.getState().hideScores).toBe(true);

    await user.click(screen.getByTestId('decision-match-btn'));
    await waitFor(() => {
      expect(labelBodies[0]).toMatchObject({
        round_id: 'r_human_1',
        queue_source: 'uncertain',
        scores_visible: false,
      });
    });
  });

});

describe('ReviewView completed holdout summary wires Manski Unsure bounds & P/R 95% CIs end-to-end', () => {
  beforeEach(() => {
    resetReviewFocusTestState();
  });

  it('forwards n_unsure, f1_manski_lower/upper, precision_ci_95, and recall_ci_95 from /dashboard/kpis to RoundSummaryCard', async () => {
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          {
            id: 'r_ho_manski',
            round_number: 2,
            label_set_id: 'ls_ho_m',
            label_set_kind: 'holdout',
            status: 'completed',
            current_index: 4,
            labeled_count: 4,
            record_ids: ['s:::1:::s:::2', 's:::3:::s:::4', 's:::5:::s:::6', 's:::7:::s:::8'],
            model_in_version: 'v1',
            metrics_delta: { kind: 'holdout_4band', n_per_band: 1 },
          },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () =>
        HttpResponse.json({
          f1: 0.84,
          precision: 0.8,
          recall: 0.884,
          labels_count: 3,
          f1_ci95: null,
          ci_95: { lower: 0.72, upper: 0.94, half_width: 0.11 },
          n_unsure: 1,
          f1_manski_lower: 0.65,
          f1_manski_upper: 0.92,
          precision_ci_95: { lower: 0.71, upper: 0.89, half_width: 0.09 },
          recall_ci_95: { lower: 0.42, upper: 1.0, half_width: 0.29 },
        }),
      ),
    );

    const { container } = renderWithProviders(<ReviewView />);
    expect((await screen.findByTestId('holdout-manski-bounds')).textContent).toBe('Manski Unsure bounds: [0.650, 0.920]');
    expect((await screen.findByTestId('round-precision-ci95')).textContent).toBe('P 95% CI: [0.710, 0.890]');
    expect((await screen.findByTestId('round-recall-ci95')).textContent).toBe('R 95% CI: [0.420, 1.000]');
    expect(await axe(container)).toHaveNoViolations();
  });

  it('clears consumed single-use ticket URL and issues a fresh ticket when toggling Focus Mode (F-103)', async () => {
    const user = userEvent.setup();
    let ticketSeq = 0;
    server.use(
      http.get('*/api/v1/review/rounds', () =>
        HttpResponse.json([
          { id: 'r_f103', round_number: 1, label_set_id: 'set_1', status: 'in_progress', current_index: 0, labeled_count: 0, record_ids: ['default:1:default:2'] },
        ]),
      ),
      http.get('*/api/v1/dashboard/kpis', () => HttpResponse.json({ f1: 0.85, labels_count: 0 })),
      http.get('*/api/v1/review/tool-ticket', () => {
        ticketSeq += 1;
        return HttpResponse.json({
          ticket_id: `tkt_f103_${ticketSeq}`,
          nonce: '0123456789abcdef0123456789abcdef',
          url: `/api/v1/review/tool/tkt_f103_${ticketSeq}`,
          expires_in_s: 60,
        });
      }),
      http.post('*/api/v1/charts/score-pair', () => HttpResponse.json({ spec: null })),
    );

    renderWithProviders(<ReviewView />);
    const inlineIframe = (await screen.findByTitle('Splink Review Framing')) as HTMLIFrameElement;
    expect(inlineIframe.src).toContain('/api/v1/review/tool/tkt_f103_1');

    await user.click(screen.getByTestId('toggle-focus-mode-btn'));
    await waitFor(() => {
      const focusIframe = screen.queryByTitle('Splink Review Framing') as HTMLIFrameElement | null;
      expect(focusIframe).not.toBeNull();
      expect(focusIframe?.src).toContain('/api/v1/review/tool/tkt_f103_2');
    });
    expect(ticketSeq).toBe(2);
  });
});
