import { describe, it, expect, vi, beforeEach } from 'vitest';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithMantine, renderWithProviders } from '@/test/utils';
import { queryKeys } from '@/api/queryKeys';
import { useUIStore } from '@/state/useUIStore';
import { useReviewStore } from '@/state/useReviewStore';
import { BridgeInspectionBanner } from './HoldoutAndBridgeControls';
import { FocusShortcutStrip, PriorRoundsTable, ReviewActionsBar, ReviewHeaderBar, RoundSummaryCard } from './ReviewRoundControls';

describe('ReviewActionsBar semantic tokens & PriorRoundsTable numeric formatting', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useReviewStore.getState().resetReviewStore();
  });

  it('uses semantic foreground & meaning tokens on Match, Non-Match, and Unsure buttons without hardcoded white/gray-950/red', async () => {
    const onMatch = vi.fn();
    const onNonMatch = vi.fn();
    const onUnsure = vi.fn();
    const { container } = renderWithMantine(
      <ReviewActionsBar
        onMatch={onMatch}
        onNonMatch={onNonMatch}
        onUnsure={onUnsure}
        canPrev={true}
        canNext={true}
        currentDecision="match"
      />,
    );

    const matchBtn = screen.getByTestId('decision-match-btn');
    const nonMatchBtn = screen.getByTestId('decision-non-match-btn');
    const unsureBtn = screen.getByTestId('decision-unsure-btn');

    expect(matchBtn.className).toContain('bg-match');
    expect(matchBtn.className).toContain('text-card');
    expect(matchBtn.className).not.toContain('text-white');
    expect(matchBtn.className).not.toContain('dark:text-gray-950');

    expect(nonMatchBtn.className).toContain('bg-nonmatch');
    expect(nonMatchBtn.className).toContain('text-card');
    expect(nonMatchBtn.className).not.toContain('text-white');
    expect(nonMatchBtn.className).not.toContain('dark:text-gray-950');
    expect(nonMatchBtn.className).not.toMatch(/\bbg-red|\btext-red/);

    expect(unsureBtn.className).toContain('bg-unsure-tint');
    expect(unsureBtn.className).toContain('text-unsure');

    expect(await axe(container)).toHaveNoViolations();
  });

  it('right-aligns numeric cells with tabular-nums and en-US thousands separators in PriorRoundsTable', async () => {
    const { container } = renderWithProviders(
      <PriorRoundsTable
        roundsList={[
          {
            id: 'r_big',
            label_set_id: 'set_1',
            status: 'completed',
            current_index: 1250,
            labeled_count: 1250,
            record_ids: Array.from({ length: 1500 }, (_, i) => `a:${String(i)}:a:${String(i + 1)}`),
            model_in_version: 'v1',
            model_out_version: 'v2',
            pool_pair_flips: 12345,
            pool_flip_rate: 0.0617,
            started_at: '2026-01-01T00:00:00Z',
          },
        ]}
        activeRoundId="r_big"
        onSelectRound={() => {}}
        onHoldoutReady={() => {}}
      />,
    );

    const table = screen.getByTestId('review-rounds-table');
    const pairsCell = within(table).getByText('1,250 / 1,500').closest('td');
    const flipsCell = within(table).getByText('12,345').closest('td');
    const rateCell = within(table).getByText('6.17%').closest('td');

    expect(pairsCell).not.toBeNull();
    expect(pairsCell?.className).toContain('tabular-nums');
    expect(pairsCell?.style.textAlign).toBe('right');

    expect(flipsCell).not.toBeNull();
    expect(flipsCell?.className).toContain('tabular-nums');
    expect(flipsCell?.style.textAlign).toBe('right');

    expect(rateCell).not.toBeNull();
    expect(rateCell?.className).toContain('tabular-nums');
    expect(rateCell?.style.textAlign).toBe('right');

    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('BridgeInspectionBanner Focus Mode resolution actions', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useReviewStore.getState().resetReviewStore();
    useUIStore.getState().setSelectedProject('proj_br_ctrl', {
      id: 'proj_br_ctrl',
      name: 'Bridge Control Project',
      path: 'C:/proj_br_ctrl',
      linkMode: 'link_and_dedupe',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: true,
      labelCount: 0,
    });
  });

  it('resolves Merge clusters, Attach to cluster, and Create new cluster directly via /api/v1/outputs/bridges/{id}/resolve while respecting blind quarantine', async () => {
    const user = userEvent.setup();
    const resolveCalls: Array<{ bridgeId: string; body: Record<string, unknown> }> = [];
    const onReturn = vi.fn();

    server.use(
      http.get('*/api/v1/outputs/bridges', () =>
        HttpResponse.json([
          {
            id: 'br_ctrl_1',
            record_id: 'rec_1',
            source_dataset: 'delta',
            candidate_cluster_ids: ['C_10', 'C_20'],
            match_weights: { C_10: 6.44, C_20: 5.12 },
          },
          {
            id: 'br_ctrl_2',
            record_id: 'rec_2',
            source_dataset: 'delta',
            candidate_cluster_ids: ['C_30', 'C_40'],
            match_weights: { C_30: 4.8, C_40: 3.9 },
          },
          {
            id: 'br_ctrl_3',
            record_id: 'rec_3',
            source_dataset: 'delta',
            candidate_cluster_ids: ['C_50'],
            match_weights: { C_50: 7.0 },
          },
        ]),
      ),
      http.post('*/api/v1/outputs/bridges/:bridgeId/resolve', async ({ params, request }) => {
        resolveCalls.push({
          bridgeId: String(params['bridgeId']),
          body: (await request.json()) as Record<string, unknown>,
        });
        return HttpResponse.json({ bridge_id: String(params['bridgeId']), status: 'resolved' });
      }),
    );

    const { container, queryClient, rerender } = renderWithProviders(
      <BridgeInspectionBanner bridgeId="br_ctrl_1" scoresVisible={false} onReturn={onReturn} />,
    );
    const invSpy = vi.spyOn(queryClient, 'invalidateQueries');

    const clusterSelect = (await screen.findByTestId('bridge-attach-cluster-select')) as HTMLSelectElement;
    await waitFor(() => expect(clusterSelect.options.length).toBe(2));
    // Blind quarantine: match weights must NOT appear in option text when scoresVisible=false
    expect(Array.from(clusterSelect.options).map((o) => o.textContent)).toEqual(['Cluster C_10', 'Cluster C_20']);

    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByTestId('bridge-resolve-merge-btn'));
    await waitFor(() => {
      expect(resolveCalls).toContainEqual({ bridgeId: 'br_ctrl_1', body: { action: 'merge' } });
      expect(invSpy).toHaveBeenCalledWith({ queryKey: queryKeys.outputs.all });
    });
    expect(onReturn).not.toHaveBeenCalled();

    rerender(<BridgeInspectionBanner bridgeId="br_ctrl_2" scoresVisible={true} onReturn={onReturn} />);
    const select2 = (await screen.findByTestId('bridge-attach-cluster-select')) as HTMLSelectElement;
    await waitFor(() => expect(Array.from(select2.options).map((o) => o.value)).toEqual(['C_30', 'C_40']));
    expect(Array.from(select2.options).map((o) => o.textContent)).toEqual(['Cluster C_30 (+4.8)', 'Cluster C_40 (+3.9)']);
    await user.selectOptions(select2, 'C_40');
    await user.click(screen.getByTestId('bridge-resolve-attach-btn'));
    await waitFor(() => {
      expect(resolveCalls).toContainEqual({
        bridgeId: 'br_ctrl_2',
        body: { action: 'attach', target_cluster_id: 'C_40' },
      });
    });

    rerender(<BridgeInspectionBanner bridgeId="br_ctrl_3" scoresVisible={true} onReturn={onReturn} />);
    await waitFor(() => expect((screen.getByTestId('bridge-resolve-merge-btn') as HTMLButtonElement).disabled).toBe(true));
    await user.click(screen.getByTestId('bridge-resolve-new-cluster-btn'));
    await waitFor(() => {
      expect(resolveCalls).toContainEqual({ bridgeId: 'br_ctrl_3', body: { action: 'new_cluster' } });
    });
  });
});

describe('RoundSummaryCard 2-consecutive-round stabilization gate', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useReviewStore.getState().resetReviewStore();
  });

  it('displays stabilization stop guidance only when 2 consecutive completed non-holdout rounds have pool_flip_rate < 0.01', async () => {
    const baseSummary = {
      roundNumber: 1,
      modelVersion: '2',
      labelsAdded: 10,
      totalLabels: 10,
      poolPairFlips: 8,
      poolFlipRate: 0.004,
      thresholdWeightDrift: 0.3,
      currentF1: 0.94,
      isRetrained: true,
    };

    const { container, rerender } = renderWithMantine(
      <RoundSummaryCard
        summary={baseSummary}
        onNextRound={() => {}}
        onApplyModel={() => {}}
        onFinishReview={() => {}}
      />,
    );

    expect(screen.queryByText('Stop guidance: model has stabilized')).toBeNull();

    rerender(
      <RoundSummaryCard
        summary={{ ...baseSummary, roundNumber: 2, prevPoolFlipRate: 0.025 }}
        onNextRound={() => {}}
        onApplyModel={() => {}}
        onFinishReview={() => {}}
      />,
    );
    expect(screen.queryByText('Stop guidance: model has stabilized')).toBeNull();

    rerender(
      <RoundSummaryCard
        summary={{ ...baseSummary, roundNumber: 2, prevPoolFlipRate: 0.007 }}
        onNextRound={() => {}}
        onApplyModel={() => {}}
        onFinishReview={() => {}}
      />,
    );
    expect(screen.getByText('Stop guidance: model has stabilized')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText(/Pool flip rate is under 1% \(0\.40%\) across 2 consecutive rounds\./i)).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();

    rerender(
      <RoundSummaryCard
        isHoldout={true}
        summary={{ ...baseSummary, roundNumber: 2, prevPoolFlipRate: 0.007 }}
        onNextRound={() => {}}
        onApplyModel={() => {}}
        onFinishReview={() => {}}
      />,
    );
    expect(screen.queryByText('Stop guidance: model has stabilized')).toBeNull();

    rerender(
      <RoundSummaryCard
        isHoldout={true}
        summary={{ ...baseSummary, roundNumber: 2, currentF1: 0.96, f1Ci95: 0.085 }}
        onNextRound={() => {}}
        onApplyModel={() => {}}
        onFinishReview={() => {}}
      />,
    );
    expect(screen.getByText('[0.875, 1.000] (approx. 95% CI, delta method)')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Estimated HT F1')).toBeInstanceOf(HTMLElement);

    rerender(
      <RoundSummaryCard
        isHoldout={true}
        summary={{
          ...baseSummary,
          roundNumber: 3,
          currentF1: 0.889,
          f1Ci95: null,
          ci95: { lower: 0.3826, upper: 0.9139 },
        }}
        onNextRound={() => {}}
        onApplyModel={() => {}}
        onFinishReview={() => {}}
      />,
    );
    expect(screen.getByText('[0.383, 0.914] (approx. 95% CI)')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByTestId('holdout-manski-bounds')).toBeNull();
    expect(await axe(container)).toHaveNoViolations();

    rerender(
      <RoundSummaryCard
        isHoldout={true}
        summary={{
          ...baseSummary,
          roundNumber: 4,
          currentF1: 0.84,
          f1Ci95: null,
          ci95: { lower: 0.72, upper: 0.94 },
          nUnsure: 3,
          f1ManskiLower: 0.65,
          f1ManskiUpper: 0.92,
          precisionCi95: { lower: 0.71, upper: 0.89 },
          recallCi95: { lower: 0.42, upper: 1.0 },
        }}
        onNextRound={() => {}}
        onApplyModel={() => {}}
        onFinishReview={() => {}}
      />,
    );
    expect(screen.getByTestId('holdout-manski-bounds').textContent).toBe('Manski Unsure bounds: [0.650, 0.920]');
    expect(screen.getByTestId('round-precision-ci95').textContent).toBe('P 95% CI: [0.710, 0.890]');
    expect(screen.getByTestId('round-recall-ci95').textContent).toBe('R 95% CI: [0.420, 1.000]');
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe('ReviewHeaderBar Focus Mode progress, queue_source & FocusShortcutStrip', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useReviewStore.getState().resetReviewStore();
  });

  it('renders Focus Mode progress, queue_source badge, and R Retrain shortcut cleanly with axe compliance', async () => {
    const { container, rerender } = renderWithProviders(
      <>
        <ReviewHeaderBar
          isFocusMode={true}
          roundLabel="Round 4"
          isHoldout={false}
          isBridgeMode={false}
          showQueueControls={true}
          totalPairs={10}
          activePairIndex={2}
          labelledCount={3}
          queueSource="suspicious"
          allCols={[]}
          visCols={null}
          onToggleCol={() => {}}
          isBlindLocked={false}
          hideScores={true}
          onToggleScores={() => {}}
          onToggleFocus={() => {}}
          onHoldoutReady={() => {}}
          onError={() => {}}
        />
        <FocusShortcutStrip />
      </>,
    );

    expect(screen.getByTestId('focus-progress-group').textContent).toContain('Labeled 3 / 10');
    expect(screen.getByRole('progressbar', { name: 'Review round labeling progress' }).getAttribute('aria-valuenow')).toBe('30');
    expect(screen.getByTestId('focus-queue-source-badge').textContent).toBe('source: suspicious');
    expect(screen.getByTestId('focus-shortcut-strip').textContent).toContain('Retrain');
    expect(await axe(container)).toHaveNoViolations();

    rerender(
      <ReviewHeaderBar
        isFocusMode={false}
        roundLabel="Round 4"
        isHoldout={false}
        isBridgeMode={false}
        showQueueControls={true}
        totalPairs={10}
        activePairIndex={2}
        labelledCount={3}
        queueSource="suspicious"
        allCols={[]}
        visCols={null}
        onToggleCol={() => {}}
        isBlindLocked={false}
        hideScores={true}
        onToggleScores={() => {}}
        onToggleFocus={() => {}}
        onHoldoutReady={() => {}}
        onError={() => {}}
      />,
    );
    expect(screen.queryByTestId('focus-progress-group')).toBeNull();
    expect(screen.queryByTestId('focus-queue-source-badge')).toBeNull();
  });
});
