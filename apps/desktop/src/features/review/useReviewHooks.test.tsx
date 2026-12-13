import React, { useEffect, useRef } from 'react';
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, cleanup, fireEvent, screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { ApiClient } from '@/api/client';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import * as EngineContext from '@/context/EngineContext';
import { showToast } from '@/lib/toast';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { useUIStore } from '@/state/useUIStore';
import { useRetrainRound, useReviewTicket } from './useReviewHooks';

function seedReviewProject(id = 'proj_rev_1'): void {
  useUIStore.getState().setSelectedProject(id, {
    id,
    name: id,
    path: `C:/${id}`,
    linkMode: 'dedupe_only',
    activeModelVersion: 1,
    isModelApplied: true,
    hasSources: true,
    isProfiled: true,
    isNormalized: true,
    hasModel: true,
    hasPredictions: true,
    hasClusters: true,
    labelCount: 8,
  });
}

function TicketHarness(props: {
  recordId: string | null;
  modelVersion?: string | null | undefined;
  roundId?: string | null | undefined;
  queueSource?: string | undefined;
  bridgeId?: string | null | undefined;
  scoresVisible?: boolean | undefined;
  currentProjectId?: string | null | undefined;
  enabled?: boolean | undefined;
}): React.JSX.Element {
  const { iframeUrl, nonce, error, refreshTicket } = useReviewTicket(props);
  return (
    <div>
      <span data-testid="ticket-url">{iframeUrl ?? 'none'}</span>
      <span data-testid="ticket-nonce">{nonce ?? 'none'}</span>
      <span data-testid="ticket-error">{error ?? 'none'}</span>
      <button type="button" onClick={() => { void refreshTicket(); }}>Refresh</button>
    </div>
  );
}

function RetrainHarness({ onComplete }: { onComplete?: (() => void) | undefined }): React.JSX.Element {
  const { status } = EngineContext.useEngine();
  const retrain = useRetrainRound(onComplete);
  return (
    <div>
      <span data-testid="engine-status">{status}</span>
      <span data-testid="retrain-polling">{String(retrain.isPolling)}</span>
      <span data-testid="retrain-pending">{String(retrain.isPending)}</span>
      <button type="button" onClick={() => { retrain.mutate('rnd_42'); }}>Retrain</button>
    </div>
  );
}

describe('useReviewTicket hook behavior', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useJobStore.getState().resetJobStore();
    useJobProgressStore.getState().resetProgress();
    seedReviewProject('proj_tkt_1');
  });

  afterEach(() => {
    vi.restoreAllMocks();
    cleanup();
  });

  it('acquires sandboxed ticket URL + nonce with optional params and handles disabled/error/offline states', async () => {
    const seenParams: Array<Record<string, string>> = [];
    server.use(
      http.get('*/api/v1/review/tool-ticket', ({ request }) => {
        seenParams.push(Object.fromEntries(new URL(request.url).searchParams.entries()));
        return HttpResponse.json({
          ticket_id: 'tkt_99',
          nonce: 'nonce_128bit_hex',
          url: '/api/v1/review/tool/tkt_99',
        });
      }),
    );

    const { rerender } = renderWithProviders(
      <TicketHarness
        recordId="src_a:1::src_a:2"
        modelVersion="v2"
        roundId="rnd_1"
        queueSource="bridge"
        bridgeId="br_7"
        scoresVisible
        currentProjectId="proj_tkt_1"
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId('ticket-url').textContent).toBe('http://127.0.0.1:8001/api/v1/review/tool/tkt_99');
    });
    expect(screen.getByTestId('ticket-nonce').textContent).toBe('nonce_128bit_hex');
    expect(seenParams[0]).toMatchObject({
      record_id: 'src_a:1::src_a:2',
      model_version: 'v2',
      round_id: 'rnd_1',
      queue_source: 'bridge',
      bridge_id: 'br_7',
      scores_visible: 'true',
    });

    rerender(<TicketHarness recordId={null} currentProjectId="proj_tkt_1" />);
    await waitFor(() => expect(screen.getByTestId('ticket-url').textContent).toBe('none'));

    server.use(
      http.get('*/api/v1/review/tool-ticket', () =>
        HttpResponse.json({ detail: 'Ticket quota exceeded' }, { status: 500 }),
      ),
    );
    rerender(<TicketHarness recordId="src_a:3::src_a:4" currentProjectId="proj_tkt_1" />);
    await waitFor(() => {
      expect(screen.getByTestId('ticket-error').textContent).toContain('Ticket quota exceeded');
    });
  });

  it('reports offline engine error and discards stale responses after project switch', async () => {
    const spy = vi.spyOn(EngineContext, 'useEngine').mockReturnValue({
      status: 'error',
      endpoint: null,
      client: null,
      error: new Error('offline'),
      retryConnect: vi.fn(),
      isTauriMode: false,
    });

    const { unmount } = renderWithProviders(
      <TicketHarness recordId="src_a:1::src_a:2" currentProjectId="proj_tkt_1" />,
    );
    await waitFor(() => {
      expect(screen.getByTestId('ticket-error').textContent).toContain('Review engine is offline');
    });
    unmount();
    spy.mockRestore();

    let resolveTicket: ((res: Response) => void) | undefined;
    server.use(
      http.get('*/api/v1/review/tool-ticket', () => new Promise<Response>((res) => { resolveTicket = res; })),
    );
    renderWithProviders(<TicketHarness recordId="src_a:9::src_a:10" currentProjectId="proj_tkt_1" />);
    await waitFor(() => expect(typeof resolveTicket).toBe('function'));
    act(() => {
      seedReviewProject('proj_tkt_2');
    });
    await act(async () => {
      resolveTicket?.(HttpResponse.json({ ticket_id: 'stale', nonce: 'stale_nonce', url: '/api/v1/review/tool/stale' }));
    });
    expect(screen.getByTestId('ticket-url').textContent).toBe('none');
  });
});

describe('useRetrainRound hook behavior (PA2-A9-01 & PA2-A9-07)', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useJobStore.getState().resetJobStore();
    useJobProgressStore.getState().resetProgress();
    seedReviewProject('proj_ret_1');
  });

  afterEach(() => {
    vi.restoreAllMocks();
    cleanup();
  });

  it('completes retraining, syncs active model, marks downstream stale, and prevents rapid double-submit', async () => {
    let retrainPosts = 0;
    const retrainUrls: string[] = [];
    let resolveJob: ((res: Response) => void) | undefined;
    const okSpy = vi.spyOn(showToast, 'success');
    const onComplete = vi.fn();

    server.use(
      http.post('*/api/v1/review/rounds/rnd_42/retrain', ({ request }) => {
        retrainPosts += 1;
        retrainUrls.push(request.url);
        return HttpResponse.json({ job_id: 'job_ret_ok' });
      }),
      http.get('*/api/v1/jobs/job_ret_ok', () => new Promise<Response>((res) => { resolveJob = res; })),
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({ rows: [{ version: 'v2', applied: true, threshold_weight: 3.1 }] }),
      ),
    );

    renderWithProviders(<RetrainHarness onComplete={onComplete} />);
    await waitFor(() => expect(screen.getByTestId('engine-status').textContent).toBe('online'));

    const btn = screen.getByRole('button', { name: 'Retrain' });
    fireEvent.click(btn);
    fireEvent.click(btn);

    await waitFor(() => expect(screen.getByTestId('retrain-polling').textContent).toBe('true'));
    expect(retrainPosts).toBe(1);
    expect(new URL(retrainUrls[0] ?? 'http://localhost').searchParams.get('exclude_suspected_mislabels')).toBeNull();

    await act(async () => {
      resolveJob?.(HttpResponse.json({ status: 'done' }));
    });

    await waitFor(() => expect(onComplete).toHaveBeenCalledTimes(1));
    expect(okSpy).toHaveBeenCalledWith('Model retrained with clerical labels.');
    expect(screen.getByTestId('retrain-polling').textContent).toBe('false');
    expect(useJobProgressStore.getState().status).toBe('done');
  });
});

describe('useRetrainRound exclude_suspected_mislabels object argument', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useJobStore.getState().resetJobStore();
    useJobProgressStore.getState().resetProgress();
    seedReviewProject('proj_ret_obj');
  });

  afterEach(() => {
    vi.restoreAllMocks();
    cleanup();
  });

  it('forwards exclude_suspected_mislabels when passed as object arg and omits it when false', async () => {
    const seenUrls: string[] = [];
    const onComplete = vi.fn();

    server.use(
      http.post('*/api/v1/review/rounds/rnd_obj/retrain', ({ request }) => {
        seenUrls.push(request.url);
        return HttpResponse.json({ job_id: `job_obj_${seenUrls.length}` });
      }),
      http.get('*/api/v1/jobs/:id', () => HttpResponse.json({ status: 'done' })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 'v2', applied: true }] })),
    );

    function ObjectRetrainHarness(): React.JSX.Element {
      const { status } = EngineContext.useEngine();
      const retrain = useRetrainRound(onComplete);
      return (
        <div>
          <span data-testid="engine-status-obj">{status}</span>
          <button type="button" onClick={() => { retrain.mutate({ roundId: 'rnd_obj', excludeSuspectedMislabels: true }); }}>
            RetrainExclude
          </button>
          <button type="button" onClick={() => { retrain.mutate({ roundId: 'rnd_obj', excludeSuspectedMislabels: false }); }}>
            RetrainInclude
          </button>
        </div>
      );
    }

    renderWithProviders(<ObjectRetrainHarness />);
    await waitFor(() => expect(screen.getByTestId('engine-status-obj').textContent).toBe('online'));

    fireEvent.click(screen.getByRole('button', { name: 'RetrainExclude' }));
    await waitFor(() => expect(onComplete).toHaveBeenCalledTimes(1));
    expect(new URL(seenUrls[0] ?? 'http://localhost').searchParams.get('exclude_suspected_mislabels')).toBe('true');

    fireEvent.click(screen.getByRole('button', { name: 'RetrainInclude' }));
    await waitFor(() => expect(onComplete).toHaveBeenCalledTimes(2));
    expect(new URL(seenUrls[1] ?? 'http://localhost').searchParams.get('exclude_suspected_mislabels')).toBeNull();
  });
});

describe('useRetrainRound error, cancel & project-switch handling', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useJobStore.getState().resetJobStore();
    useJobProgressStore.getState().resetProgress();
    seedReviewProject('proj_ret_1');
  });

  afterEach(() => {
    vi.restoreAllMocks();
    cleanup();
  });

  it('surfaces error toasts on start failure and waitForJob failure, skips toast on cancel, and resets on project switch', async () => {
    const errSpy = vi.spyOn(showToast, 'error');

    server.use(
      http.post('*/api/v1/review/rounds/rnd_42/retrain', () =>
        HttpResponse.json({ detail: 'No labels available' }, { status: 400 }),
      ),
    );

    renderWithProviders(<RetrainHarness />);
    await waitFor(() => expect(screen.getByTestId('engine-status').textContent).toBe('online'));

    const btn = screen.getByRole('button', { name: 'Retrain' });
    fireEvent.click(btn);
    await waitFor(() => {
      expect(errSpy).toHaveBeenCalledWith('Retraining failed to start: No labels available');
    });

    errSpy.mockClear();
    server.use(
      http.post('*/api/v1/review/rounds/rnd_42/retrain', () => HttpResponse.json({ job_id: 'job_ret_fail' })),
      http.get('*/api/v1/jobs/job_ret_fail', () =>
        HttpResponse.json({ status: 'failed', error: 'Singular covariance matrix' }),
      ),
    );
    fireEvent.click(btn);
    await waitFor(() => {
      expect(errSpy).toHaveBeenCalledWith('Model retraining failed: Singular covariance matrix');
    });
    expect(useJobProgressStore.getState().status).toBe('failed');

    errSpy.mockClear();
    server.use(
      http.post('*/api/v1/review/rounds/rnd_42/retrain', () => HttpResponse.json({ job_id: 'job_ret_cancel' })),
      http.get('*/api/v1/jobs/job_ret_cancel', () => HttpResponse.json({ status: 'cancelled' })),
    );
    fireEvent.click(btn);
    await waitFor(() => expect(useJobProgressStore.getState().status).toBe('cancelled'));
    expect(errSpy).not.toHaveBeenCalled();

    let resolveSwitchJob: ((res: Response) => void) | undefined;
    server.use(
      http.post('*/api/v1/review/rounds/rnd_42/retrain', () => HttpResponse.json({ job_id: 'job_ret_sw' })),
      http.get('*/api/v1/jobs/job_ret_sw', () => new Promise<Response>((res) => { resolveSwitchJob = res; })),
    );
    fireEvent.click(btn);
    await waitFor(() => expect(screen.getByTestId('retrain-polling').textContent).toBe('true'));
    act(() => {
      seedReviewProject('proj_ret_2');
    });
    await waitFor(() => expect(screen.getByTestId('retrain-polling').textContent).toBe('false'));
    await act(async () => {
      resolveSwitchJob?.(HttpResponse.json({ status: 'failed', error: 'Stale error' }));
    });
    expect(errSpy).not.toHaveBeenCalled();
  });
});

describe('useRetrainRound sidecar connect/restart clientRef freshness', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useJobStore.getState().resetJobStore();
    useJobProgressStore.getState().resetProgress();
    seedReviewProject('proj_ret_restart');
  });

  afterEach(() => {
    vi.restoreAllMocks();
    cleanup();
  });

  it('reads the latest ApiClient via clientRef when child effect triggers mutate before parent MutationObserver effect', async () => {
    const authHeaders: Array<string | null> = [];
    const onComplete = vi.fn();
    const staleClient = new ApiClient({ port: 8001, baseUrl: 'http://127.0.0.1:8001/api/v1', token: 'stale-tok' });
    const freshClient = new ApiClient({ port: 8001, baseUrl: 'http://127.0.0.1:8001/api/v1', token: 'fresh-tok' });

    server.use(
      http.post('*/api/v1/review/rounds/rnd_restart/retrain', ({ request }) => {
        const auth = request.headers.get('authorization');
        authHeaders.push(auth);
        if (auth !== 'Bearer fresh-tok') {
          return HttpResponse.json({ detail: 'Stale sidecar token' }, { status: 401 });
        }
        return HttpResponse.json({ job_id: 'job_ret_fresh' });
      }),
      http.get('*/api/v1/jobs/job_ret_fresh', () => HttpResponse.json({ status: 'done' })),
      http.get('*/api/v1/training/models', () => HttpResponse.json({ rows: [{ version: 'v2', applied: true }] })),
    );

    const spy = vi.spyOn(EngineContext, 'useEngine').mockReturnValue({
      status: 'connecting',
      endpoint: null,
      client: staleClient,
      error: null,
      retryConnect: vi.fn(),
      isTauriMode: false,
    });

    function ChildAutoTrigger({ trigger, onTrigger }: { trigger: boolean; onTrigger: () => void }): null {
      const firedRef = useRef(false);
      useEffect(() => {
        if (trigger && !firedRef.current) {
          firedRef.current = true;
          onTrigger();
        }
      }, [trigger, onTrigger]);
      return null;
    }

    function ParentRetrainView({ trigger }: { trigger: boolean }): React.JSX.Element {
      const retrain = useRetrainRound(onComplete);
      return <ChildAutoTrigger trigger={trigger} onTrigger={() => retrain.mutate('rnd_restart')} />;
    }

    const { rerender } = renderWithProviders(<ParentRetrainView trigger={false} />);
    spy.mockReturnValue({
      status: 'online',
      endpoint: { port: 8001, baseUrl: 'http://127.0.0.1:8001/api/v1', token: 'fresh-tok' },
      client: freshClient,
      error: null,
      retryConnect: vi.fn(),
      isTauriMode: false,
    });
    rerender(<ParentRetrainView trigger />);

    await waitFor(() => expect(onComplete).toHaveBeenCalledTimes(1));
    expect(authHeaders).toEqual(['Bearer fresh-tok']);
  });
});
