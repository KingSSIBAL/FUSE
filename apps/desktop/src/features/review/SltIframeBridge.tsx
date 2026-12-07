import React, { useEffect, useImperativeHandle, useRef, useState } from 'react';
import { z } from 'zod';
import { Button } from '@mantine/core';
import { Shield, RefreshCw, AlertTriangle } from 'lucide-react';
import { useUIStore } from '@/state/useUIStore';
import { validateLabelPayload, type ValidatedLabelEntry } from './labelValidator';

const ALLOWED_HOTKEYS = [
  'm',
  'M',
  'y',
  'Y',
  '1',
  'n',
  'N',
  '2',
  'u',
  'U',
  '3',
  'b',
  'B',
  'ArrowRight',
  'ArrowLeft',
  'Backspace',
  'Escape',
  'mod+z'
] as const;

export const SltPostMessageSchema = z.union([
  z.looseObject({
    type: z.literal('FUSE.columns'),
    nonce: z.string().min(22),
    all_columns: z.array(z.union([
      z.string(),
      z.number()
    ])),
    visible_columns: z.array(z.union([
      z.string(),
      z.number()
    ])).optional()
  }),
  z.looseObject({ type: z.literal('FUSE.hotkey'), nonce: z.string().min(22), key: z.enum(ALLOWED_HOTKEYS) }),
  z.looseObject({
    type: z.string().refine((t) => t !== 'FUSE.columns' &&
      t !== 'FUSE.hotkey').optional(),
    nonce: z.string().min(22),
    scores_visible: z.boolean()
  }),
]);

export interface SltDecisionPayload {
  uid_l: string;
  uid_r: string;
  src_l: string;
  src_r: string;
  decision: 'match' | 'non_match' | 'unsure';
  clerical_match_score: number | null;
  scores_visible: boolean;
}

export interface SltBridgeHandle {
  postDecision: (payload: SltDecisionPayload) => void;
}

export function SltIframeBridge(p: {
  ticketUrl: string |
  null;
  ticketNonce: string |
  null;
  ticketError?: string |
  null |
  undefined;
  expectedOrigin?: string |
  undefined;
  iframeRef?: React.RefObject<HTMLIFrameElement |
    null> |
  undefined;
  bridgeRef?: React.RefObject<SltBridgeHandle | null> | undefined;
  scoresVisible: boolean;
  visibleColumns?: string[] |
  null |
  undefined;
  activePair?: {
    uid_l: string;
    uid_r: string;
    src_l?: string |
    undefined;
    src_r?: string |
    undefined
  } |
  null |
  undefined;
  onRetryTicket?: (() => void) | undefined;
  onColumnsDiscovered?: ((all: string[], vis: string[]) => void) | undefined;
  onLabelsValidated?: ((rows: ValidatedLabelEntry[]) => void) |
  undefined;
  onMessage?: ((data: unknown) => void) |
  undefined;
  className?: string |
  undefined;
}): React.JSX.Element {
  const {
    ticketUrl,
    ticketNonce,
    ticketError,
    expectedOrigin,
    iframeRef: extRef,
    bridgeRef,
    scoresVisible,
    visibleColumns,
    activePair,
    onRetryTicket,
    onColumnsDiscovered,
    onLabelsValidated,
    onMessage,
    className = ''
  } = p;
  const internalRef = useRef<HTMLIFrameElement | null>(null), iframeRef = extRef ?? internalRef;
  const [loadSeq, setLoadSeq] = useState(0),
    [loadError, setLoadError] = useState<string |
      null>(null),
    theme = useUIStore((s) => s.theme);

  useEffect(() => { setLoadSeq(0); setLoadError(null); }, [ticketUrl]);
  useEffect(() => {
    const cw = iframeRef.current?.contentWindow;
    if (!cw || loadSeq === 0 || !ticketNonce) return;
    const send = (msg: Record<string, unknown>) => {
      try {
        cw.postMessage(
          {
            ...msg,
            nonce: ticketNonce
          },
          '*'
        );
      } catch { /* ignore */ }
    };
    send({ type: 'FUSE.set_theme', theme });
    send({ type: 'slt:set-scores-visible', scores_visible: scoresVisible });
    if (activePair)
      send({
        type: 'FUSE.select_pair',
        uid_l: activePair.uid_l,
        uid_r: activePair.uid_r,
        src_l: activePair.src_l ||
          'default',
        src_r: activePair.src_r ||
          'default'
      });
    if (visibleColumns) send({ type: 'FUSE.set_visible_columns', visible_columns: visibleColumns });
  }, [theme, scoresVisible, activePair, visibleColumns, loadSeq, ticketNonce, iframeRef]);
  useImperativeHandle(bridgeRef, () => ({
    postDecision: (payload: SltDecisionPayload) => {
      const cw = iframeRef.current?.contentWindow;
      if (!cw || !ticketNonce) return;
      try {
        cw.postMessage({ type: 'FUSE.decision', nonce: ticketNonce, ...payload }, '*');
      } catch { /* ignore */ }
    },
  }), [ticketNonce, iframeRef]);

  useEffect(() => {
    const onMsg = (ev: MessageEvent) => {
      if (!iframeRef.current?.contentWindow || ev.source !== iframeRef.current.contentWindow) return;
      if (expectedOrigin && ev.origin !== 'null' && ev.origin !== expectedOrigin) return;
      if (!ticketNonce || !ev.data || typeof ev.data !== 'object') return;
      const raw = ev.data as { nonce?: unknown; type?: unknown };
      if (raw.nonce !== ticketNonce) return;
      if (raw.type === 'FUSE.labels' || raw.type === 'label_decision') {
        const res = validateLabelPayload(ev.data, ticketNonce);
        if (res.valid) onLabelsValidated?.(res.rows);
        return;
      }
      const parsed = SltPostMessageSchema.safeParse(ev.data);
      if (!parsed.success || parsed.data.nonce !== ticketNonce) return;
      const d = parsed.data;
      if ('type' in d && d.type === 'FUSE.columns' && Array.isArray(d.all_columns)) {
        const allCols = (d.all_columns as Array<string | number>).map(String);
        onColumnsDiscovered?.(
          allCols,
          Array.isArray(d.visible_columns)
            ? (d.visible_columns as Array<string |
              number>).map(String)
            : allCols
        );
        return;
      }
      if ('type' in d &&
        d.type === 'FUSE.hotkey' &&
        typeof d.key === 'string' &&
        (ALLOWED_HOTKEYS as readonly string[]).includes(d.key)) {
        const isModZ = d.key === 'mod+z';
        document.body.dispatchEvent(new KeyboardEvent(
          'keydown',
          {
            key: isModZ
              ? 'z'
              : d.key,
            ctrlKey: isModZ,
            bubbles: true,
            cancelable: true
          }
        ));
        return;
      }
      if ('scores_visible' in d && typeof d.scores_visible === 'boolean') onMessage?.(ev.data);
    };
    window.addEventListener('message', onMsg);
    return () => window.removeEventListener('message', onMsg);
  }, [iframeRef, ticketNonce, expectedOrigin, onColumnsDiscovered, onLabelsValidated, onMessage]);

  const hasHeightClass = /\b(?:h|min-h)-\S+/.test(className);
  const heightCls = hasHeightClass ? '' : 'h-[340px] min-h-[260px]';
  const errorMessage = loadError ?? (ticketError || null);

  return (
    <div className={`relative flex flex-col w-full ${heightCls} shrink-0 rounded-xl overflow-hidden bg-card border border-border ${className}`.replace(
      /\s+/g,
      ' '
    ).trim()}>
      <div className="absolute top-2 right-2 z-10 flex items-center gap-1.5 px-2 py-1 rounded bg-card/95 border border-border text-xs text-muted-foreground font-mono">
        <Shield className="w-3 h-3 text-primary" />
        <span>Isolated View</span>
      </div>
      {errorMessage ? (
        <div className="flex-1 flex flex-col items-center justify-center p-6 text-center gap-2">
          <AlertTriangle className="w-7 h-7 text-stale" />
          <p className="text-xs text-muted-foreground">
            {errorMessage}
          </p>
          <Button
            size="xs"
            variant="default"
            leftSection={<RefreshCw size={13} />}
            onClick={() => {
              setLoadError(null);
              setLoadSeq(0);
              onRetryTicket?.();
            }}
          >Retry Ticket Handshake</Button>
        </div>
      ) : ticketUrl ? (
        <iframe
          ref={iframeRef as React.RefObject<HTMLIFrameElement>}
          src={ticketUrl}
          sandbox="allow-scripts"
          onLoad={() => setLoadSeq((n) => n + 1)}
          onError={() => setLoadError('Failed to load sandboxed review ticket.')}
          className="w-full h-full border-0 bg-transparent flex-1"
          title="Splink Review Framing"
        />
      ) : (
        <div className="flex-1 flex flex-col items-center justify-center p-8 text-center text-muted-foreground gap-2">
          <Shield className="w-7 h-7 opacity-40 text-primary" />
          <p className="text-xs">Awaiting active review ticket from backend supervisor...</p>
        </div>
      )}
    </div>
  );
}
