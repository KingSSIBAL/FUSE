import { describe, expect, it, vi } from 'vitest';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderWithProviders } from '@/test/utils';
import { ReviewFocusModeView } from './ReviewFocusModeView';
import type { useReviewSession } from './useReviewRoundLoader';

vi.mock('vega-embed', () => ({
  default: vi.fn().mockResolvedValue({
    view: { finalize: vi.fn(), addEventListener: vi.fn(), signal: vi.fn() },
  }),
}));

type Session = ReturnType<typeof useReviewSession>;

function makeFocusSession(overrides: Partial<Session> = {}): Session {
  return {
    totalPairs: 2,
    isBlindLocked: false,
    isHoldout: false,
    iframeUrl: null,
    nonce: null,
    ticketError: null,
    expectedOrigin: 'http://127.0.0.1:8001',
    scoresVisible: false,
    activePair: { uid_l: '1', uid_r: '2', src_l: 'crm', src_r: 'erp' },
    activeNote: '',
    refreshTicket: vi.fn().mockResolvedValue(undefined),
    handleIframeLabels: vi.fn(),
    handleStartRound: vi.fn().mockResolvedValue(undefined),
    handleNoteChange: vi.fn(),
    triggerRefresh: vi.fn(),
    ...overrides,
  } as unknown as Session;
}

describe('ReviewFocusModeView: blind, synthetic, waterfall, empty, and finished states', () => {
  it('renders blind holdout, bridge synthetic, visible waterfall, empty queue, and finished summary branches', async () => {
    const user = userEvent.setup();
    const iframeRef = { current: null };
    const bridgeRef = { current: null };
    const onCols = vi.fn();
    const onClose = vi.fn();

    const baseProps = {
      client: null,
      iframeRef,
      bridgeRef,
      visCols: null,
      isFinished: false,
      importOpen: false,
      importKind: 'imported' as const,
      targetRoundId: 'r_ho',
      headerInner: <div>Header</div>,
      alertsEl: <div>Alerts</div>,
      bannersEl: <div>Banners</div>,
      emptyQueueEl: <div>Empty Focus</div>,
      actionsEl: <div>Actions</div>,
      summaryEl: (onNext: () => void) => <button onClick={onNext}>Start Next Focus</button>,
      onColumnsDiscovered: onCols,
      onCloseImport: onClose,
    };

    // Hidden scores hint
    const { rerender } = renderWithProviders(<ReviewFocusModeView {...baseProps} session={makeFocusSession()} />);
    expect(screen.getByText('Match scores hidden')).toBeInstanceOf(HTMLElement);

    // Blind holdout quarantine hint
    rerender(
      <ReviewFocusModeView
        {...baseProps}
        session={makeFocusSession({ isBlindLocked: true, isHoldout: true })}
      />,
    );
    expect(screen.getByText('Blind holdout quarantine active')).toBeInstanceOf(HTMLElement);

    // Bridge cluster synthetic candidate hint
    rerender(
      <ReviewFocusModeView
        {...baseProps}
        session={makeFocusSession({
          activePair: { uid_l: '1', uid_r: 'CL_1', src_l: 'a', src_r: 'b', isClusterSynthetic: true },
        })}
      />,
    );
    expect(screen.getByText('Bridge cluster candidate')).toBeInstanceOf(HTMLElement);

    // Visible scores renders WaterfallChartViewer
    rerender(
      <ReviewFocusModeView
        {...baseProps}
        session={makeFocusSession({ scoresVisible: true })}
      />,
    );
    expect(screen.getByText(/Bayesian Evidence Breakdown/i)).toBeInstanceOf(HTMLElement);

    // Empty queue branch
    rerender(<ReviewFocusModeView {...baseProps} session={makeFocusSession({ totalPairs: 0 })} />);
    expect(screen.getByText('Empty Focus')).toBeInstanceOf(HTMLElement);

    // Finished branch invokes handleStartRound
    const finSess = makeFocusSession();
    rerender(<ReviewFocusModeView {...baseProps} isFinished={true} session={finSess} />);
    await user.click(screen.getByRole('button', { name: 'Start Next Focus' }));
    expect(finSess.handleStartRound).toHaveBeenCalledTimes(1);
  });
});
