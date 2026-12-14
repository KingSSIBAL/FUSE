import { createRef } from 'react';
import type React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import type { Mock } from 'vitest';
import { act, fireEvent, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderWithMantine } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { SltIframeBridge, type SltBridgeHandle, type SltDecisionPayload } from './SltIframeBridge';
import { SltPostMessageSchema, validateLabelPayload } from './labelValidator';

const NONCE = 'f0e1d2c3b4a5968778695a4b3c2d1e0f';
const ORIGIN = 'http://127.0.0.1:8001';
const URL_A = `${ORIGIN}/api/v1/review/tool/tkt_a`;
const URL_B = `${ORIGIN}/api/v1/review/tool/tkt_b`;
const TITLE = 'Splink Review Framing';

interface ChildWindow {
  win: Window;
  post: Mock;
}

function attachChild(): ChildWindow {
  const post = vi.fn();
  const win = { postMessage: post } as unknown as Window;
  Object.defineProperty(screen.getByTitle(TITLE), 'contentWindow', { value: win, configurable: true });
  return { win, post };
}

function send(source: Window, data: unknown): void {
  act(() => {
    window.dispatchEvent(new MessageEvent('message', { source, origin: ORIGIN, data }));
  });
}

function fireIframeError(): void {
  const iframe = screen.getByTitle(TITLE);
  const key = Object.keys(iframe).find((k) => k.startsWith('__reactProps$')) ?? '';
  const props = (iframe as unknown as Record<string, { onError?: () => void } | undefined>)[key];
  act(() => {
    props?.onError?.();
  });
}

function postedTypes(post: Mock): string[] {
  return post.mock.calls.map((call) => (call[0] as { type: string }).type);
}

describe('SltIframeBridge outbound postMessage gating', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
  });

  it('posts nothing before iframe load, omits visible columns when absent, and re-gates on ticket change', () => {
    const { rerender } = renderWithMantine(
      <SltIframeBridge ticketUrl={URL_A} ticketNonce={NONCE} expectedOrigin={ORIGIN} scoresVisible />,
    );
    const { post } = attachChild();
    rerender(<SltIframeBridge ticketUrl={URL_A} ticketNonce={NONCE} expectedOrigin={ORIGIN} scoresVisible={false} />);
    expect(post).not.toHaveBeenCalled();

    fireEvent.load(screen.getByTitle(TITLE));
    expect(post).toHaveBeenCalledWith({ type: 'slt:set-scores-visible', scores_visible: false, nonce: NONCE }, '*');
    expect(postedTypes(post)).not.toContain('FUSE.set_visible_columns');

    post.mockClear();
    rerender(<SltIframeBridge ticketUrl={URL_B} ticketNonce={NONCE} expectedOrigin={ORIGIN} scoresVisible={false} />);
    rerender(<SltIframeBridge ticketUrl={URL_B} ticketNonce={NONCE} expectedOrigin={ORIGIN} scoresVisible />);
    expect(post).not.toHaveBeenCalled();
  });

  it('clears load errors on ticket change and resets the load gate on Retry', async () => {
    const user = userEvent.setup();
    const { rerender } = renderWithMantine(
      <SltIframeBridge ticketUrl={URL_A} ticketNonce={NONCE} scoresVisible />,
    );
    fireEvent.load(screen.getByTitle(TITLE));
    fireIframeError();
    expect(screen.getByText('Failed to load sandboxed review ticket.')).toBeInstanceOf(HTMLElement);

    await user.click(screen.getByRole('button', { name: 'Retry Ticket Handshake' }));
    const { post } = attachChild();
    rerender(<SltIframeBridge ticketUrl={URL_A} ticketNonce={NONCE} scoresVisible={false} />);
    expect(post).not.toHaveBeenCalled();

    fireIframeError();
    rerender(<SltIframeBridge ticketUrl={URL_B} ticketNonce={NONCE} scoresVisible={false} />);
    expect(screen.queryByText('Failed to load sandboxed review ticket.')).toBeNull();
    expect(screen.getByTitle(TITLE).getAttribute('src')).toBe(URL_B);
  });

  it('normalizes wrapper whitespace for default and custom height classes', () => {
    const { container, rerender } = renderWithMantine(
      <SltIframeBridge ticketUrl={null} ticketNonce={null} scoresVisible />,
    );
    const read = (): string => (container.querySelector('div.relative') as HTMLElement).className;
    expect(read()).toBe(read().trim());
    rerender(<SltIframeBridge ticketUrl={null} ticketNonce={null} scoresVisible className="h-[50vh]" />);
    expect(read()).not.toContain('  ');
    expect(read()).toContain('h-[50vh]');
    expect(read()).not.toContain('h-[340px]');
  });
});

describe('SltIframeBridge inbound message routing', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
  });

  it('rejects FUSE.columns without all_columns even when scores_visible is present', () => {
    expect(SltPostMessageSchema.safeParse({ type: 'FUSE.columns', nonce: NONCE, scores_visible: true }).success).toBe(false);
  });

  it('routes FUSE.labels to onLabelsValidated and generic acks to onMessage only', () => {
    const onLabelsValidated = vi.fn();
    const onColumnsDiscovered = vi.fn();
    const onMessage = vi.fn();
    renderWithMantine(
      <SltIframeBridge
        ticketUrl={URL_A}
        ticketNonce={NONCE}
        expectedOrigin={ORIGIN}
        scoresVisible
        onLabelsValidated={onLabelsValidated}
        onColumnsDiscovered={onColumnsDiscovered}
        onMessage={onMessage}
      />,
    );
    const { win } = attachChild();
    const keys: string[] = [];
    const onKey = (ev: KeyboardEvent): void => {
      keys.push(ev.key);
    };
    document.addEventListener('keydown', onKey);
    try {
      send(win, null);
      send(win, { type: 'FUSE.labels', nonce: NONCE, scores_visible: true, rows: [{ uid_l: '1', uid_r: '2', label: 'match' }] });
      expect(onLabelsValidated).toHaveBeenCalledTimes(1);
      expect(onMessage).not.toHaveBeenCalled();

      send(win, { type: 'slt:ack', nonce: NONCE, scores_visible: true, all_columns: ['a'], key: 'm' });
      expect(onColumnsDiscovered).not.toHaveBeenCalled();
      expect(keys).toEqual([]);
      expect(onMessage).toHaveBeenCalledTimes(1);
    } finally {
      document.removeEventListener('keydown', onKey);
    }
  });

  it('dispatches allowlisted hotkeys as bubbling, cancelable keydown events', () => {
    renderWithMantine(<SltIframeBridge ticketUrl={URL_A} ticketNonce={NONCE} scoresVisible />);
    const { win } = attachChild();
    const seen: Array<{ key: string; cancelable: boolean }> = [];
    const onKey = (ev: KeyboardEvent): void => {
      seen.push({ key: ev.key, cancelable: ev.cancelable });
    };
    document.addEventListener('keydown', onKey);
    try {
      send(win, { type: 'FUSE.hotkey', nonce: NONCE, key: 'n' });
      expect(seen).toEqual([{ key: 'n', cancelable: true }]);
    } finally {
      document.removeEventListener('keydown', onKey);
    }
  });
});

describe('SltIframeBridge listener lifecycle', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
  });

  it('uses the latest onMessage callback and removes its listener on unmount', () => {
    const win = { postMessage: vi.fn() } as unknown as Window;
    const fakeIframe = { contentWindow: win } as unknown as HTMLIFrameElement;
    const stickyRef = {} as React.RefObject<HTMLIFrameElement | null>;
    Object.defineProperty(stickyRef, 'current', { get: () => fakeIframe, set: () => undefined });
    const first = vi.fn();
    const second = vi.fn();
    const ack = { type: 'slt:ack', nonce: NONCE, scores_visible: true };

    const { rerender, unmount } = renderWithMantine(
      <SltIframeBridge ticketUrl={URL_A} ticketNonce={NONCE} iframeRef={stickyRef} scoresVisible onMessage={first} />,
    );
    rerender(
      <SltIframeBridge ticketUrl={URL_A} ticketNonce={NONCE} iframeRef={stickyRef} scoresVisible onMessage={second} />,
    );
    send(win, ack);
    expect(first).not.toHaveBeenCalled();
    expect(second).toHaveBeenCalledTimes(1);

    unmount();
    send(win, ack);
    expect(second).toHaveBeenCalledTimes(1);
  });
});

describe('SltIframeBridge imperative postDecision handle & guard edges', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
  });

  it('exposes postDecision via bridgeRef, updates nonce on prop change, and handles missing window/nonce or throw', () => {
    const bridgeRef = createRef<SltBridgeHandle>();
    const payload: SltDecisionPayload = {
      uid_l: '1',
      uid_r: '2',
      src_l: 'a',
      src_r: 'b',
      decision: 'match',
      clerical_match_score: 1.0,
      scores_visible: true,
    };
    const { rerender } = renderWithMantine(
      <SltIframeBridge bridgeRef={bridgeRef} ticketUrl={URL_A} ticketNonce={NONCE} scoresVisible />,
    );
    expect(() => bridgeRef.current?.postDecision(payload)).not.toThrow();

    const { post } = attachChild();
    bridgeRef.current?.postDecision(payload);
    expect(post).toHaveBeenCalledWith({ type: 'FUSE.decision', nonce: NONCE, ...payload }, '*');

    post.mockImplementationOnce(() => {
      throw new Error('postMessage failed');
    });
    expect(() => bridgeRef.current?.postDecision(payload)).not.toThrow();

    const nonceB = '00112233445566778899aabbccddeeff';
    rerender(<SltIframeBridge bridgeRef={bridgeRef} ticketUrl={URL_A} ticketNonce={nonceB} scoresVisible />);
    post.mockClear();
    bridgeRef.current?.postDecision(payload);
    expect(post).toHaveBeenCalledWith({ type: 'FUSE.decision', nonce: nonceB, ...payload }, '*');

    rerender(<SltIframeBridge bridgeRef={bridgeRef} ticketUrl={URL_A} ticketNonce={null} scoresVisible />);
    post.mockClear();
    bridgeRef.current?.postDecision(payload);
    expect(post).not.toHaveBeenCalled();
  });

  it('ignores valid inbound messages from non-iframe sources, null contentWindow, callable data, or wrong 22-char nonces', () => {
    const onLabelsValidated = vi.fn();
    const onColumnsDiscovered = vi.fn();
    const onMessage = vi.fn();
    renderWithMantine(
      <SltIframeBridge
        ticketUrl={URL_A}
        ticketNonce={NONCE}
        expectedOrigin={ORIGIN}
        scoresVisible
        onLabelsValidated={onLabelsValidated}
        onColumnsDiscovered={onColumnsDiscovered}
        onMessage={onMessage}
      />,
    );
    const iframe = screen.getByTitle(TITLE);
    Object.defineProperty(iframe, 'contentWindow', { value: null, configurable: true });
    act(() => {
      window.dispatchEvent(
        new MessageEvent('message', {
          source: null,
          origin: ORIGIN,
          data: { type: 'slt:ack', nonce: NONCE, scores_visible: true },
        }),
      );
    });
    expect(onMessage).not.toHaveBeenCalled();

    const { win } = attachChild();
    send(window, {
      type: 'FUSE.labels',
      nonce: NONCE,
      scores_visible: true,
      rows: [{ uid_l: '1', uid_r: '2', label: 'match' }],
    });
    send(window, { type: 'slt:ack', nonce: NONCE, scores_visible: true });
    expect(onLabelsValidated).not.toHaveBeenCalled();
    expect(onMessage).not.toHaveBeenCalled();

    const fnPayload = Object.assign(() => undefined, { type: 'slt:ack', nonce: NONCE, scores_visible: true });
    send(win, fnPayload);
    expect(onMessage).not.toHaveBeenCalled();

    let colsRead = false;
    send(win, {
      type: 'FUSE.columns',
      nonce: 'wrong_nonce_over_22_chars!',
      get all_columns(): string[] {
        colsRead = true;
        return ['a'];
      },
    });
    expect(colsRead).toBe(false);
    expect(onColumnsDiscovered).not.toHaveBeenCalled();
  });

  it('rejects null or callable row entries in validateLabelPayload before RowBatchSchema', () => {
    const nullRowRes = validateLabelPayload({ type: 'FUSE.labels', nonce: NONCE, rows: [null] }, NONCE);
    expect(nullRowRes).toEqual({ valid: false, error: 'Missing scores_visible flag' });

    const fnRow = Object.assign(() => undefined, {
      uid_l: '1',
      uid_r: '2',
      label: 'match',
      scores_visible: true,
    });
    const fnRowRes = validateLabelPayload({ type: 'FUSE.labels', nonce: NONCE, rows: [fnRow] }, NONCE);
    expect(fnRowRes).toEqual({ valid: false, error: 'Missing scores_visible flag' });
  });
});
