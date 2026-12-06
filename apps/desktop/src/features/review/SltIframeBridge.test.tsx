import { createRef } from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { axe } from 'vitest-axe';
import { server } from '@/test/setup';
import type { HoldoutSampleRequest, ReviewCursorUpdateRequest } from '@/api/generated/model';
import {
  buildHoldoutSampleResponse,
  buildReviewRoundResponse,
  getHoldoutSampleApiV1ReviewHoldoutSamplePostMockHandler,
  getUpdateRoundCursorApiV1ReviewRoundsRoundIdCursorPutMockHandler,
} from '@/test/mswTyped';
import { renderWithMantine, renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { SltIframeBridge, SltPostMessageSchema } from './SltIframeBridge';
import { HoldoutRoundBanner, HoldoutSampleButton } from './HoldoutAndBridgeControls';
import { RoundSummaryCard } from './ReviewRoundControls';
import { validateLabelPayload, type ValidatedLabelEntry } from './labelValidator';

const VALID_NONCE = 'a1b2c3d4e5f60718293a4b5c6d7e8f90';

describe('SltIframeBridge sandbox, postMessage protocol & origin/nonce guards (G-02, S-03)', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
  });

  it('enforces sandbox="allow-scripts" without allow-same-origin and syncs theme, scoresVisible, activePair, and visibleColumns', () => {
    const iframeRef = createRef<HTMLIFrameElement>();
    useUIStore.getState().setTheme('dark');
    const { rerender } = renderWithMantine(
      <SltIframeBridge
        ticketUrl="http://127.0.0.1:8001/api/v1/review/tool/tkt_1"
        ticketNonce={VALID_NONCE}
        expectedOrigin="http://127.0.0.1:8001"
        iframeRef={iframeRef}
        scoresVisible={false}
        activePair={{ uid_l: '1', uid_r: '2' }}
        visibleColumns={['first_name', 'surname']}
      />,
    );

    const iframe = screen.getByTitle('Splink Review Framing');
    expect(iframe.getAttribute('sandbox')).toBe('allow-scripts');
    expect(iframe.getAttribute('sandbox')).not.toContain('allow-same-origin');

    const postSpy = vi.fn();
    Object.defineProperty(iframe, 'contentWindow', { value: { postMessage: postSpy }, configurable: true });
    fireEvent.load(iframe);

    expect(postSpy).toHaveBeenCalledWith({ type: 'FUSE.set_theme', theme: 'dark', nonce: VALID_NONCE }, '*');
    expect(postSpy).toHaveBeenCalledWith(
      { type: 'slt:set-scores-visible', scores_visible: false, nonce: VALID_NONCE },
      '*',
    );
    expect(postSpy).toHaveBeenCalledWith(
      { type: 'FUSE.select_pair', uid_l: '1', uid_r: '2', src_l: 'default', src_r: 'default', nonce: VALID_NONCE },
      '*',
    );
    expect(postSpy).toHaveBeenCalledWith(
      { type: 'FUSE.set_visible_columns', visible_columns: ['first_name', 'surname'], nonce: VALID_NONCE },
      '*',
    );

    postSpy.mockClear();
    rerender(
      <SltIframeBridge
        ticketUrl="http://127.0.0.1:8001/api/v1/review/tool/tkt_1"
        ticketNonce={VALID_NONCE}
        expectedOrigin="http://127.0.0.1:8001"
        iframeRef={iframeRef}
        scoresVisible={true}
        activePair={{ uid_l: '3', uid_r: '4', src_l: 'alpha', src_r: 'beta' }}
      />,
    );
    expect(postSpy).toHaveBeenCalledWith(
      { type: 'slt:set-scores-visible', scores_visible: true, nonce: VALID_NONCE },
      '*',
    );
    expect(postSpy).toHaveBeenCalledWith(
      { type: 'FUSE.select_pair', uid_l: '3', uid_r: '4', src_l: 'alpha', src_r: 'beta', nonce: VALID_NONCE },
      '*',
    );
  });
});

describe('SltIframeBridge postMessage origin, nonce & hotkey allowlist (S-03)', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
  });

  it('verifies event.source === iframe.contentWindow, expectedOrigin, and 128-bit nonce across all message types', () => {
    const iframeRef = createRef<HTMLIFrameElement>();
    const onLabelsValidated = vi.fn<(rows: ValidatedLabelEntry[]) => void>();
    const onColumnsDiscovered = vi.fn<(all: string[], vis: string[]) => void>();
    const onMessage = vi.fn<(data: unknown) => void>();
    renderWithMantine(
      <SltIframeBridge
        ticketUrl="http://127.0.0.1:8001/api/v1/review/tool/tkt_2"
        ticketNonce={VALID_NONCE}
        expectedOrigin="http://127.0.0.1:8001"
        iframeRef={iframeRef}
        scoresVisible={true}
        onLabelsValidated={onLabelsValidated}
        onColumnsDiscovered={onColumnsDiscovered}
        onMessage={onMessage}
      />,
    );

    const iframe = screen.getByTitle('Splink Review Framing');
    const fakeChildWin = { postMessage: vi.fn() } as unknown as Window;
    Object.defineProperty(iframe, 'contentWindow', { value: fakeChildWin, configurable: true });

    window.dispatchEvent(
      new MessageEvent('message', {
        source: window,
        origin: 'http://127.0.0.1:8001',
        data: { type: 'FUSE.labels', nonce: VALID_NONCE, rows: [{ uid_l: '1', uid_r: '2', label: 'match' }] },
      }),
    );
    expect(onLabelsValidated).not.toHaveBeenCalled();

    window.dispatchEvent(
      new MessageEvent('message', {
        source: fakeChildWin,
        origin: 'http://127.0.0.1:8001',
        data: { type: 'FUSE.labels', nonce: '00000000000000000000000000000000', rows: [{ uid_l: '1', uid_r: '2', label: 'match' }] },
      }),
    );
    expect(onLabelsValidated).not.toHaveBeenCalled();

    window.dispatchEvent(
      new MessageEvent('message', {
        source: fakeChildWin,
        origin: 'https://evil.example.com',
        data: { type: 'FUSE.columns', nonce: VALID_NONCE, all_columns: ['first_name'] },
      }),
    );
    expect(onColumnsDiscovered).not.toHaveBeenCalled();

    window.dispatchEvent(
      new MessageEvent('message', {
        source: fakeChildWin,
        origin: 'http://127.0.0.1:8001',
        data: { type: 'FUSE.columns', nonce: VALID_NONCE, all_columns: ['id', 2], visible_columns: ['id'] },
      }),
    );
    expect(onColumnsDiscovered).toHaveBeenCalledWith(['id', '2'], ['id']);

    window.dispatchEvent(
      new MessageEvent('message', {
        source: fakeChildWin,
        origin: 'null',
        data: { type: 'FUSE.columns', nonce: VALID_NONCE, all_columns: ['city'] },
      }),
    );
    expect(onColumnsDiscovered).toHaveBeenLastCalledWith(['city'], ['city']);

    window.dispatchEvent(
      new MessageEvent('message', {
        source: fakeChildWin,
        origin: 'null',
        data: {
          type: 'label_decision',
          nonce: VALID_NONCE,
          scores_visible: false,
          uid_l: '10',
          uid_r: '20',
          src_l: 'a',
          src_r: 'b',
          decision: 'non_match',
        },
      }),
    );
    expect(onLabelsValidated).toHaveBeenCalledTimes(1);
    const firstBatch = onLabelsValidated.mock.calls[0]?.[0];
    expect(firstBatch?.[0]).toMatchObject({
      uid_l: '10',
      uid_r: '20',
      clerical_match_score: 0.0,
      scores_visible: false,
    });

    window.dispatchEvent(
      new MessageEvent('message', {
        source: fakeChildWin,
        origin: 'null',
        data: { type: 'slt:ack', nonce: VALID_NONCE, scores_visible: true },
      }),
    );
    expect(onMessage).toHaveBeenCalledWith({ type: 'slt:ack', nonce: VALID_NONCE, scores_visible: true });
  });
});

describe('SltIframeBridge FUSE.hotkey allowlist', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
  });

  it('forwards allowlisted FUSE.hotkey keys onto document.body and blocks unallowlisted keys', () => {
    const iframeRef = createRef<HTMLIFrameElement>();
    renderWithMantine(
      <SltIframeBridge
        ticketUrl="http://127.0.0.1:8001/api/v1/review/tool/tkt_hk"
        ticketNonce={VALID_NONCE}
        expectedOrigin="http://127.0.0.1:8001"
        iframeRef={iframeRef}
        scoresVisible={true}
      />,
    );

    const iframe = screen.getByTitle('Splink Review Framing');
    const fakeChildWin = { postMessage: vi.fn() } as unknown as Window;
    Object.defineProperty(iframe, 'contentWindow', { value: fakeChildWin, configurable: true });

    const bodyKeys: Array<{ key: string; ctrlKey: boolean }> = [];
    const onBodyKey = (ev: KeyboardEvent): void => {
      bodyKeys.push({ key: ev.key, ctrlKey: ev.ctrlKey });
    };
    document.body.addEventListener('keydown', onBodyKey);
    try {
      window.dispatchEvent(
        new MessageEvent('message', {
          source: fakeChildWin,
          origin: 'null',
          data: { type: 'FUSE.hotkey', nonce: VALID_NONCE, key: 'm' },
        }),
      );
      window.dispatchEvent(
        new MessageEvent('message', {
          source: fakeChildWin,
          origin: 'null',
          data: { type: 'FUSE.hotkey', nonce: VALID_NONCE, key: 'mod+z' },
        }),
      );
      window.dispatchEvent(
        new MessageEvent('message', {
          source: fakeChildWin,
          origin: 'null',
          data: { type: 'FUSE.hotkey', nonce: VALID_NONCE, key: 'Delete', scores_visible: false },
        }),
      );
      expect(
        SltPostMessageSchema.safeParse({
          type: 'FUSE.hotkey',
          nonce: VALID_NONCE,
          key: 'Delete',
          scores_visible: false,
        }).success,
      ).toBe(false);
      expect(bodyKeys).toEqual([
        { key: 'm', ctrlKey: false },
        { key: 'z', ctrlKey: true },
      ]);
    } finally {
      document.body.removeEventListener('keydown', onBodyKey);
    }
  });
});

describe('labelValidator bounds & SltIframeBridge layout/error states', () => {
  it('validates nonce before reading rows getter and enforces labelValidator bounds', () => {
    let rowsAccessed = false;
    const hostilePayload = {
      type: 'FUSE.labels',
      nonce: 'wrong-nonce',
      get rows() {
        rowsAccessed = true;
        return [{ uid_l: '1', uid_r: '2', label: 1 }];
      },
    };
    const rejected = validateLabelPayload(hostilePayload, VALID_NONCE);
    expect(rejected.valid).toBe(false);
    expect(rowsAccessed).toBe(false);

    const shortNonce = 'short_nonce_21_chars!';
    expect(validateLabelPayload({ type: 'FUSE.labels', nonce: shortNonce, rows: [{ uid_l: '1', uid_r: '2', label: 1 }] }, shortNonce).valid).toBe(false);
    expect(SltPostMessageSchema.safeParse({ type: 'FUSE.columns', nonce: shortNonce, all_columns: ['id'] }).success).toBe(false);
    expect(SltPostMessageSchema.safeParse({ type: 'FUSE.columns', nonce: VALID_NONCE, all_columns: ['id'] }).success).toBe(true);
    expect(SltPostMessageSchema.safeParse({ nonce: shortNonce, scores_visible: true }).success).toBe(false);
    expect(SltPostMessageSchema.safeParse({ nonce: VALID_NONCE, scores_visible: true }).success).toBe(true);

    const missingId = validateLabelPayload(
      { type: 'FUSE.labels', nonce: VALID_NONCE, rows: [{ uid_l: '', uid_r: '9', label: 'match' }] },
      VALID_NONCE,
    );
    expect(missingId.valid).toBe(false);

    const fallbackId = validateLabelPayload(
      { type: 'FUSE.labels', nonce: VALID_NONCE, scores_visible: true, rows: [{ uid_l: '', unique_id_l: 'fallback_left', uid_r: '9', label: 'match' }] },
      VALID_NONCE,
    );
    expect(fallbackId.valid).toBe(true);
    if (fallbackId.valid) {
      expect(fallbackId.rows[0]?.uid_l).toBe('fallback_left');
    }

    const missingSv = validateLabelPayload(
      { type: 'FUSE.labels', nonce: VALID_NONCE, rows: [{ uid_l: '1', uid_r: '2', label: 'match' }] },
      VALID_NONCE,
    );
    expect(missingSv.valid).toBe(false);

    const rowVis = validateLabelPayload(
      { type: 'FUSE.labels', nonce: VALID_NONCE, rows: [{ uid_l: '1', uid_r: '2', label: 'match', scores_visible: false }] },
      VALID_NONCE,
    );
    expect(rowVis.valid && rowVis.rows[0]?.scores_visible).toBe(false);

    const longNote = 'x'.repeat(1500);
    const ok = validateLabelPayload(
      {
        type: 'FUSE.labels',
        nonce: VALID_NONCE,
        scores_visible: true,
        rows: [
          { uid_l: 101, uid_r: 202, label: 'yes', confidence: 4.5, note: longNote },
          { uid_l: 'a', uid_r: 'b', decision: 'unsure', confidence: -2 },
        ],
      },
      VALID_NONCE,
    );
    expect(ok.valid).toBe(true);
    if (ok.valid) {
      expect(ok.rows[0]?.clerical_match_score).toBe(1.0);
      expect(ok.rows[0]?.confidence).toBe(1);
      expect(ok.rows[0]?.note?.length).toBe(1000);
      expect(ok.rows[1]?.clerical_match_score).toBeNull();
      expect(ok.rows[1]?.confidence).toBe(0);
    }
  });

  it('normalizes queue_source against backend enum pattern (preserving bridge & holdout and mapping unknown -> uncertain)', () => {
    const res = validateLabelPayload(
      {
        type: 'FUSE.labels',
        nonce: VALID_NONCE,
        scores_visible: false,
        rows: [
          { uid_l: '1', uid_r: '2', label: 'match', queue_source: 'bridge' },
          { uid_l: '3', uid_r: '4', label: 'match', queue_source: 'holdout' },
          { uid_l: '5', uid_r: '6', label: 'match', queue_source: 'manual' },
          { uid_l: '7', uid_r: '8', label: 'match', queue_source: 'arbitrary_custom' },
          { uid_l: '9', uid_r: '10', label: 'match', queue_source: '  ' },
        ],
      },
      VALID_NONCE,
    );
    expect(res.valid).toBe(true);
    if (res.valid) {
      expect(res.rows.map((r) => r.queue_source)).toEqual(['bridge', 'holdout', 'manual', 'uncertain', 'uncertain']);
    }
  });
});

describe('SltIframeBridge layout, error recovery & axe accessibility', () => {
  it('uses default min-h-[260px] height, honors Focus Mode className, handles iframe error/retry, and passes axe', async () => {
    const user = userEvent.setup();
    const onRetryTicket = vi.fn();
    const { container, rerender } = renderWithMantine(
      <SltIframeBridge ticketUrl={null} ticketNonce={null} scoresVisible={true} />,
    );

    const wrapper = container.querySelector('div.relative') as HTMLElement;
    expect(wrapper.className).toContain('min-h-[260px]');
    expect(wrapper.className).toContain('h-[340px]');
    expect(wrapper.className).not.toContain('h-[185px]');
    expect(await axe(container)).toHaveNoViolations();

    rerender(
      <SltIframeBridge ticketUrl={null} ticketNonce={null} scoresVisible={true} className="h-[68vh] min-h-[420px]" />,
    );
    const focusWrapper = container.querySelector('div.relative') as HTMLElement;
    expect(focusWrapper.className).toContain('h-[68vh]');
    expect(focusWrapper.className).toContain('min-h-[420px]');
    expect(focusWrapper.className).not.toContain('h-[340px]');

    rerender(
      <SltIframeBridge
        ticketUrl="http://127.0.0.1:8001/api/v1/review/tool/tkt_err"
        ticketNonce={VALID_NONCE}
        scoresVisible={true}
        onRetryTicket={onRetryTicket}
      />,
    );
    const iframe = screen.getByTitle('Splink Review Framing');
    const reactPropsKey = Object.keys(iframe).find((key) => key.startsWith('__reactProps$')) ?? '';
    const reactProps = (iframe as unknown as Record<string, { onError?: () => void }>)[reactPropsKey];
    fireEvent.load(iframe);
    expect(typeof reactProps?.onError).toBe('function');
    act(() => {
      reactProps?.onError?.();
    });
    expect(screen.getByText('Failed to load sandboxed review ticket.')).toBeInstanceOf(HTMLElement);
    await user.click(screen.getByRole('button', { name: 'Retry Ticket Handshake' }));
    expect(onRetryTicket).toHaveBeenCalledTimes(1);
    expect(screen.getByTitle('Splink Review Framing')).toBeInstanceOf(HTMLElement);

    rerender(
      <SltIframeBridge
        ticketUrl={null}
        ticketNonce={null}
        ticketError="Ticket handshake failed"
        scoresVisible={true}
        onRetryTicket={onRetryTicket}
      />,
    );
    expect(screen.getByText('Ticket handshake failed')).toBeInstanceOf(HTMLElement);
    expect(screen.queryByTitle('Splink Review Framing')).toBeNull();
    expect(await axe(container)).toHaveNoViolations();
    await user.click(screen.getByRole('button', { name: 'Retry Ticket Handshake' }));
    expect(onRetryTicket).toHaveBeenCalledTimes(2);
  });
});

describe('ReviewRoundControls holdout band sizing & Orval-typed MSW handlers', () => {
  it('supports Quick/Standard/Full holdout band size selection, Abort Holdout escape hatch, and 4xN + 95% CI summary', async () => {
    const user = userEvent.setup();
    const sampleBodies: HoldoutSampleRequest[] = [];
    const cursorBodies: ReviewCursorUpdateRequest[] = [];
    const onReady = vi.fn();
    const onAborted = vi.fn();
    server.use(
      getHoldoutSampleApiV1ReviewHoldoutSamplePostMockHandler(async ({ request }) => {
        const body = await request.json();
        if (body !== null) {
          sampleBodies.push(body);
        }
        return buildHoldoutSampleResponse({ status: 'ready', round_id: 'r_ho_quick' });
      }),
      getUpdateRoundCursorApiV1ReviewRoundsRoundIdCursorPutMockHandler(async ({ request }) => {
        cursorBodies.push(await request.json());
        return buildReviewRoundResponse({ id: 'r_ho_quick', status: 'aborted' });
      }),
    );

    const { container } = renderWithProviders(
      <div>
        <HoldoutSampleButton onHoldoutReady={onReady} />
        <HoldoutRoundBanner roundId="r_ho_quick" currentIndex={42} onImportAnnotations={() => {}} onAborted={onAborted} />
        <RoundSummaryCard
          isHoldout
          roundId="r_ho_quick"
          summary={{
            roundNumber: 2,
            modelVersion: '1',
            labelsAdded: 200,
            totalLabels: 200,
            poolPairFlips: 0,
            poolFlipRate: null,
            thresholdWeightDrift: 0,
            currentF1: 0.912,
            f1Ci95: 0.024,
            nPerBand: 50,
          }}
          onNextRound={() => {}}
          onApplyModel={() => {}}
          onFinishReview={() => {}}
        />
      </div>,
    );

    await user.selectOptions(screen.getByTestId('holdout-size-select'), '50');
    await waitFor(async () => {
      await user.click(screen.getByTestId('generate-holdout-btn'));
      expect(sampleBodies).toContainEqual({ n_per_band: 50, cutpoints: [-4, 0, 4] });
    });
    expect(onReady).toHaveBeenCalledWith('r_ho_quick');

    await user.click(screen.getByTestId('abort-holdout-btn'));
    await waitFor(() => expect(cursorBodies).toEqual([{ current_index: 42, status: 'aborted' }]));
    expect(onAborted).toHaveBeenCalledTimes(1);

    expect(screen.getByText('4 × 50')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('±0.024 (approx. 95% CI, delta method)')).toBeInstanceOf(HTMLElement);
    expect(await axe(container)).toHaveNoViolations();
  });
});
