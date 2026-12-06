import React, { useState, useEffect, useCallback, useContext, useRef } from 'react';
import { QueryClientContext } from '@tanstack/react-query';
import { Button, Modal, TextInput } from '@mantine/core';
import { ShieldCheck, Cpu, Layers, Sparkles, ArrowRight, ArrowLeft } from 'lucide-react';
import { unwrap } from '@/api/client';
import { systemInfoApiV1SystemInfoGet } from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { useUIStore } from '@/state/useUIStore';
import { OVERLAY_SHADOW } from '@/theme';

export interface IntroDialogProps {
  isOpen?: boolean |
  undefined;
  onClose?: (() => void) |
  undefined;
  onComplete?: ((reviewerName: string) => void) |
  undefined;
}

const SCREENS = [
  [
    Sparkles,
    'text-primary',
    'Offline Entity-Resolution Workbench',
    'Deterministic & Probabilistic Record Linkage',
    'FUSE combines high-throughput DuckDB execution with the Fellegi-Sunter mathematical model to deduplicate and link millions of records completely offline on standard PC hardware.'
  ],
  [
    Layers,
    'text-match',
    'The 4 Guided Stages',
    'Ingest & Normalize → Matching → Review → Export',
    'Follow a structured workspace workflow. Ingest multi-format tables, normalize messy strings with phonetics, train Fellegi-Sunter m/u parameters, and review uncertain edge pairs.'
  ],
  [
    Cpu,
    'text-primary',
    'Active Learning Review Loop',
    'Human-in-the-Loop Bayesian Retraining',
    'Clerical review draws a stratified 70% uncertain / 20% mid-band / 10% suspicious record mix with blind scoring by default, then retrains Fellegi-Sunter weights in batch with Dirichlet shrinkage.'
  ],
  [
    ShieldCheck,
    'text-done',
    'Zero Network, Zero Data Leakage',
    'Your Data Never Leaves This Device',
    'FUSE runs completely inside an isolated Win32 Job Object with local in-memory DuckDB and SQLite WAL databases. No telemetry, no cloud APIs, and zero external network calls.'
  ],
] as const;

function readStoredReviewer(): string {
  try { return localStorage.getItem('fuse_reviewer_name')?.trim() || 'Analyst'; } catch { return 'Analyst'; }
}

export const IntroDialog: React.FC<IntroDialogProps> = ({ isOpen: propOpen, onClose, onComplete }) => {
  const { status, client } = useEngine();
  const queryClient = useContext(QueryClientContext);
  const activeModal = useUIStore((s) => s.activeModal), closeModal = useUIStore((s) => s.closeModal);
  const isOpen = (propOpen ?? false) || activeModal === 'intro';
  const [step, setStep] = useState(0), [reviewerName, setReviewerName] = useState(readStoredReviewer);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  useEffect(() => {
    if (!isOpen) return;
    setStep(0);
    setReviewerName(readStoredReviewer());
  }, [isOpen]);

  const handleClose = useCallback(() => {
    try { localStorage.setItem('fuse_intro_completed', 'true'); } catch { /* ignore */ }
    onClose?.();
    closeModal();
  }, [onClose, closeModal]);

  const triggerCalibrationCheck = useCallback(() => {
    if (status !== 'online' || !client) return;
    void systemInfoApiV1SystemInfoGet({ client })
      .then((resp) => {
        queryClient?.setQueryData(queryKeys.system.info(), unwrap(resp));
      })
      .catch(() => {
        /* non-blocking background calibration check */
      });
  }, [status, client, queryClient]);

  if (!isOpen) return null;

  const handleNext = () => {
    if (step < SCREENS.length - 1) { setStep((s) => s + 1); return; }
    const finalName = reviewerName.trim() || 'Analyst';
    try { localStorage.setItem('fuse_reviewer_name', finalName); } catch { /* ignore */ }
    triggerCalibrationCheck();
    onComplete?.(finalName);
    handleClose();
  };
  const [Icon, color, title, headline, body] = SCREENS[step] ?? SCREENS[0];

  return (
    <Modal
      opened={isOpen}
      onClose={handleClose}
      size="lg"
      transitionProps={{
        duration: 150,
        timingFunction: 'ease-out'
      }}
      styles={{ content: { boxShadow: OVERLAY_SHADOW } }}
      title={<span className="text-xs font-mono text-primary px-2 py-0.5 rounded bg-primary-tint border border-primary/30">Screen {step + 1} of 4 · First-Launch Tour</span>}
    >
      <div className="space-y-4">
        <div className="space-y-1">
          <div className="text-lg font-bold flex items-center space-x-2 text-foreground">
            <Icon
              className={`w-5 h-5 ${color}`}
              aria-hidden="true"
            />
            <span>
              {title}
            </span>
          </div>
          <div className="text-xs font-semibold text-muted-foreground">{headline}</div>
        </div>
        <div id="intro-tabpanel" role="tabpanel" aria-labelledby={`intro-tab-${step}`} className="py-2 space-y-4">
          <p className="text-xs text-muted-foreground leading-relaxed">{body}</p>
          {step === 3 &&
            <TextInput
              id="reviewer-name-input"
              label="Default Reviewer Name (recorded on all clerical labels)"
              value={reviewerName}
              onChange={(e) => setReviewerName(e.currentTarget.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  handleNext();
                }
              }}
              placeholder="e.g. Jane Doe"
              size="xs"
            />}
        </div>
        <div className="flex items-center justify-between pt-2 border-t border-border">
          <Button
            variant="subtle"
            size="xs"
            onClick={() => setStep((s) => Math.max(
              0,
              s - 1
            ))}
            disabled={step === 0}
            leftSection={<ArrowLeft className="w-3.5 h-3.5" />}
          >Back</Button>
          <div className="flex items-center gap-1" role="tablist" aria-label="Tour progress">
            {SCREENS.map((_, idx) => (
              <button
                key={idx}
                ref={(el) => {
                  tabRefs.current[idx] = el;
                }}
                id={`intro-tab-${idx}`}
                type="button"
                role="tab"
                aria-controls="intro-tabpanel"
                tabIndex={idx === step
                  ? 0
                  : -1}
                aria-selected={idx === step}
                aria-label={`Screen ${idx + 1} of ${SCREENS.length}`}
                onClick={() => setStep(idx)}
                onKeyDown={(e) => {
                  if (e.key !== 'ArrowRight' &&
                    e.key !== 'ArrowLeft')
                    return;
                  e.preventDefault();
                  const next = (step + (e.key === 'ArrowRight'
                    ? 1
                    : -1) + SCREENS.length) % SCREENS.length;
                  setStep(next);
                  tabRefs.current[next]?.focus();
                }}
                className="min-h-[28px] min-w-[28px] inline-flex items-center justify-center rounded-full border-0 p-1 cursor-pointer focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
              >
                <span
                  aria-hidden="true"
                  className={`block h-1.5 rounded-full transition-[width,background-color] duration-150 ease-out ${idx === step
                    ? 'w-5 bg-primary'
                    : 'w-1.5 bg-muted-foreground/30'}`}
                />
              </button>
            ))}
          </div>
          <Button
            size="xs"
            onClick={handleNext}
            rightSection={step < 3
              ? <ArrowRight className="w-3.5 h-3.5" />
              : undefined}
          >
            {step < 3
              ? 'Next'
              : 'Calibrate & Start'}
          </Button>
        </div>
      </div>
    </Modal>
  );
};
