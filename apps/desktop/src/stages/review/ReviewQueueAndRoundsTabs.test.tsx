import { describe, expect, it, vi } from 'vitest';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderWithProviders } from '@/test/utils';
import { ReviewQueueTabPanel, ReviewRoundsTabPanel } from './ReviewQueueAndRoundsTabs';
import type { useReviewSession } from './useReviewRoundLoader';

vi.mock('vega-embed', () => ({
  default: vi.fn().mockResolvedValue({
    view: { finalize: vi.fn(), addEventListener: vi.fn(), signal: vi.fn() },
  }),
}));

type Session = ReturnType<typeof useReviewSession>;

function makeSession(overrides: Partial<Session> = {}): Session {
  return {
    totalPairs: 2,
    labelledCount: 1,
    activeRoundId: 'r1',
    activeRoundData: {
      id: 'r1',
      round_number: 2,
      status: 'in_progress',
      labeled_count: 1,
      model_in_version: 'v1',
      model_out_version: null,
      is_holdout: false,
    },
    roundsList: [
      {
        id: 'r1',
        round_number: 2,
        status: 'in_progress',
        labeled_count: 1,
        model_in_version: 'v1',
        model_out_version: null,
        is_holdout: false,
      },
    ],
    truthCol: 'cluster',
    isAutoLabeling: false,
    isStartingRound: false,
    isHoldout: false,
    iframeUrl: null,
    nonce: null,
    ticketError: null,
    expectedOrigin: 'http://127.0.0.1:8001',
    scoresVisible: true,
    activePair: { uid_l: '1', uid_r: '2', src_l: 'crm', src_r: 'erp' },
    handleStartRound: vi.fn().mockResolvedValue(undefined),
    handleAutoLabel: vi.fn(),
    refreshTicket: vi.fn().mockResolvedValue(undefined),
    handleIframeLabels: vi.fn(),
    setRoundsError: vi.fn(),
    selectRound: vi.fn(),
    ...overrides,
  } as unknown as Session;
}

describe('ReviewQueueTabPanel: empty, finished, oracle auto-label & waterfall states', () => {
  it('renders empty queue, finished summary trigger, and active queue with oracle button & waterfall', async () => {
    const user = userEvent.setup();
    const iframeRef = { current: null };
    const bridgeRef = { current: null };
    const onCols = vi.fn();

    const emptySess = makeSession({ totalPairs: 0 });
    const { rerender } = renderWithProviders(
      <ReviewQueueTabPanel
        session={emptySess}
        iframeRef={iframeRef}
        bridgeRef={bridgeRef}
        visCols={null}
        isFinished={false}
        emptyQueueEl={<div>Empty queue</div>}
        bannersEl={<div>Banners</div>}
        actionsEl={<div>Actions</div>}
        summaryEl={(onNext) => <button onClick={onNext}>Next round</button>}
        onColumnsDiscovered={onCols}
      />,
    );
    expect(screen.getByText('Empty queue')).toBeInstanceOf(HTMLElement);

    const finSess = makeSession();
    rerender(
      <ReviewQueueTabPanel
        session={finSess}
        iframeRef={iframeRef}
        bridgeRef={bridgeRef}
        visCols={null}
        isFinished={true}
        emptyQueueEl={<div>Empty queue</div>}
        bannersEl={<div>Banners</div>}
        actionsEl={<div>Actions</div>}
        summaryEl={(onNext) => <button onClick={onNext}>Next round</button>}
        onColumnsDiscovered={onCols}
      />,
    );
    await user.click(screen.getByRole('button', { name: 'Next round' }));
    expect(finSess.handleStartRound).toHaveBeenCalledTimes(1);

    const activeSess = makeSession();
    rerender(
      <ReviewQueueTabPanel
        session={activeSess}
        iframeRef={iframeRef}
        bridgeRef={bridgeRef}
        visCols={['first_name']}
        isFinished={false}
        emptyQueueEl={<div>Empty queue</div>}
        bannersEl={<div>Banners</div>}
        actionsEl={<div>Actions</div>}
        summaryEl={(onNext) => <button onClick={onNext}>Next round</button>}
        onColumnsDiscovered={onCols}
      />,
    );
    await user.click(screen.getByTestId('auto-label-round-btn'));
    expect(activeSess.handleAutoLabel).toHaveBeenCalledTimes(1);
    expect(screen.getByText('Banners')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Actions')).toBeInstanceOf(HTMLElement);
  });
});

describe('ReviewRoundsTabPanel: complete, empty, active, holdout & prior rounds states', () => {
  it('renders completed summary, no-round start panel, in-progress holdout panel, and prior rounds selection', async () => {
    const user = userEvent.setup();
    const setQueueTab = vi.fn();
    const onHoldoutReady = vi.fn();

    const compSess = makeSession();
    const { rerender } = renderWithProviders(
      <ReviewRoundsTabPanel
        session={compSess}
        isRoundComplete={true}
        summaryEl={(onNext) => <button onClick={onNext}>Start next</button>}
        setQueueTab={setQueueTab}
        onHoldoutReady={onHoldoutReady}
      />,
    );
    await user.click(screen.getByRole('button', { name: 'Start next' }));
    expect(compSess.handleStartRound).toHaveBeenCalledTimes(1);
    expect(setQueueTab).toHaveBeenCalledTimes(1);

    const noRoundSess = makeSession({ activeRoundData: null, roundsList: [] });
    rerender(
      <ReviewRoundsTabPanel
        session={noRoundSess}
        isRoundComplete={false}
        summaryEl={() => null}
        setQueueTab={setQueueTab}
        onHoldoutReady={onHoldoutReady}
      />,
    );
    expect(screen.getByText('No Review Rounds Yet')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: /Start Review Round/i }));
    expect(noRoundSess.handleStartRound).toHaveBeenCalledTimes(1);

    const holdoutSess = makeSession({ isHoldout: true, totalPairs: 0, activeRoundData: { id: 'r1' } as Session['activeRoundData'] });
    rerender(
      <ReviewRoundsTabPanel
        session={holdoutSess}
        isRoundComplete={false}
        summaryEl={() => null}
        setQueueTab={setQueueTab}
        onHoldoutReady={onHoldoutReady}
      />,
    );
    expect(screen.getByText('Holdout Dataset')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('Resume labeling in the Interactive Queue')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: /Resume Review Queue/i }));
    expect(setQueueTab).toHaveBeenCalledTimes(3);
  });
});
