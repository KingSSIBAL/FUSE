import React, { useEffect, useId, useRef, useState } from 'react';
import { Popover } from '@mantine/core';
import { BookOpen } from 'lucide-react';
import { resolveGlossaryEntry } from '@/lib/glossaryData';
import { useUIStore } from '@/state/useUIStore';

export interface GlossaryTermProps {
  term: string;
  displayText?: string | undefined;
  children?: React.ReactNode;
  className?: string | undefined;
  defaultOpen?: boolean | undefined;
}

const OVERLAY_SHADOW = '0 4px 16px rgb(15 23 42 / 0.08)';

export function GlossaryTerm({
  term,
  displayText,
  children,
  className = '',
  defaultOpen = false,
}: GlossaryTermProps): React.JSX.Element {
  const entry = resolveGlossaryEntry(term);
  const [open, setOpen] = useState<boolean>(defaultOpen);
  const [pinned, setPinned] = useState<boolean>(defaultOpen);
  const tooltipId = useId();
  const ref = useRef<HTMLSpanElement>(null);
  const wrapRef = useRef<HTMLSpanElement>(null);
  const suppressFocusOpenRef = useRef<boolean>(false);
  const content = children ?? displayText ?? term;

  useEffect(() => {
    if (!open || typeof document === 'undefined') return undefined;
    const onPointerDown = (e: PointerEvent): void => {
      if (wrapRef.current && e.target instanceof Node && !wrapRef.current.contains(e.target)) {
        setPinned(false);
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent): void => {
      if (e.key === 'Escape' && wrapRef.current && e.target instanceof Node && wrapRef.current.contains(e.target)) {
        e.preventDefault();
        e.stopPropagation();
        setPinned(false);
        setOpen(false);
        suppressFocusOpenRef.current = true;
        ref.current?.focus();
        suppressFocusOpenRef.current = false;
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  if (!entry) return <span className={className}>{content}</span>;
  const { key: normalizedKey, title, definition, detail } = entry;

  const handleLearnMore = (): void => {
    setPinned(false);
    setOpen(false);
    useUIStore.getState().openModal('docs', { tab: 'glossary', term: normalizedKey });
  };

  return (
    <span
      ref={wrapRef}
      className="inline"
      onMouseLeave={(e) => {
        if (pinned) return;
        if (typeof document !== 'undefined' && wrapRef.current?.contains(document.activeElement)) return;
        const next = e.relatedTarget;
        if (next instanceof Node && !wrapRef.current?.contains(next)) {
          setOpen(false);
        }
      }}
      onBlur={(e) => {
        const next = e.relatedTarget;
        if (next instanceof Node && !wrapRef.current?.contains(next)) {
          setPinned(false);
          setOpen(false);
        }
      }}
    >
      <Popover
        opened={open}
        withinPortal={false}
        position="bottom-start"
        width={300}
        transitionProps={{ duration: 120, exitDuration: 0, timingFunction: 'ease-out' }}
        styles={{ dropdown: { boxShadow: OVERLAY_SHADOW } }}
      >
        <Popover.Target>
          <span
            ref={ref}
            tabIndex={0}
            role="button"
            aria-describedby={tooltipId}
            aria-expanded={open}
            aria-haspopup="dialog"
            onMouseEnter={() => setOpen(true)}
            onFocus={() => {
              if (!suppressFocusOpenRef.current) setOpen(true);
            }}
            onClick={() => {
              setPinned(true);
              setOpen(true);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                setOpen((prev) => {
                  const nextOpen = !prev;
                  setPinned(nextOpen);
                  return nextOpen;
                });
              }
            }}
            className={`border-b border-dotted border-subtle cursor-help hover:text-primary transition-colors duration-150 ease-out focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring rounded-sm ${className}`}
          >
            {content}
          </span>
        </Popover.Target>
        <Popover.Dropdown
          aria-label={`${title} glossary summary`}
          className="bg-card text-foreground border border-border p-3 space-y-2 text-left"
        >
          <div className="font-semibold text-xs text-foreground">{title}</div>
          <div className="text-xs text-muted-foreground leading-relaxed">{definition}</div>
          {detail && (
            <div className="pt-1.5 border-t border-border text-xs font-mono text-muted-foreground">{detail}</div>
          )}
          <div className="pt-1.5 border-t border-border flex justify-end">
            <button
              type="button"
              onClick={handleLearnMore}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 min-h-[28px] min-w-[28px] rounded-md text-xs font-medium text-primary bg-primary-tint hover:bg-muted border border-primary/30 transition-colors duration-150 ease-out"
            >
              <BookOpen className="w-3.5 h-3.5 shrink-0" strokeWidth={1.5} aria-hidden="true" />
              <span>Learn more</span>
            </button>
          </div>
        </Popover.Dropdown>
      </Popover>
      <span id={tooltipId} className="sr-only">{`${title}: ${definition}${detail ? ` ${detail}` : ''}`}</span>
    </span>
  );
}
