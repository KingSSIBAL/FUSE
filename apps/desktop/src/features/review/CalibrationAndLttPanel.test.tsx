import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { http, HttpResponse } from 'msw';
import { server } from '@/test/setup';
import { renderWithProviders } from '@/test/utils';
import { showToast } from '@/lib/toast';
import { useUIStore } from '@/state/useUIStore';
import { CalibrationAndLttPanel } from './CalibrationAndLttPanel';

describe('CalibrationAndLttPanel Stack C workflows & Okabe-Ito 3-zone band', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_cal', {
      id: 'proj_cal',
      name: 'Calibration Project',
      path: 'C:/proj_cal',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: false,
      labelCount: 220,
    });
  });

  it('scans suspected mislabels, fits Beta calibration, and renders Okabe-Ito 3-zone LTT band', async () => {
    server.use(
      http.get('*/api/v1/review/label-noise', () =>
        HttpResponse.json({
          model_version: 'v1',
          total_labeled: 2,
          suspected_count: 1,
          items: [
            {
              uid_l: '10',
              src_l: 'people',
              uid_r: '20',
              src_r: 'people',
              clerical_match_score: 1.0,
              predicted_probability: 0.04,
              self_confidence: 0.04,
              suspected_mislabel: true,
              label_set_id: 'ls_1',
              round_id: null,
            },
            {
              uid_l: '30',
              src_l: 'people',
              uid_r: '40',
              src_r: 'people',
              clerical_match_score: 1.0,
              predicted_probability: 0.96,
              self_confidence: 0.96,
              suspected_mislabel: false,
              label_set_id: 'ls_1',
              round_id: null,
            },
          ],
        }),
      ),
      http.post('*/api/v1/review/calibrate-beta', () =>
        HttpResponse.json({
          model_version: 'v1',
          sample_count: 200,
          a: 1.12,
          b: 0.94,
          c: -0.05,
          eta: 0.02,
          ece_before: 0.0812,
          ece_after: 0.0195,
          brier_before: 0.045,
          brier_after: 0.021,
          reliability_bins: [
            { bin_lower: 0.0, bin_upper: 0.1, count: 100, mean_predicted: 0.04, empirical_positive_rate: 0.02 },
            { bin_lower: 0.9, bin_upper: 1.0, count: 100, mean_predicted: 0.96, empirical_positive_rate: 0.98 },
          ],
          persisted: true,
        }),
      ),
      http.post('*/api/v1/review/ltt-thresholds', () =>
        HttpResponse.json({
          model_version: 'v1',
          certified: true,
          sample_count: 200,
          tau_lo: 0.18,
          tau_hi: 0.82,
          alpha: 0.05,
          alpha_fdr: 0.05,
          alpha_fnr: 0.05,
          delta: 0.05,
          empirical_fdr: 0.01,
          empirical_fnr: 0.01,
          auto_reject_count: 95,
          clerical_count: 10,
          auto_accept_count: 95,
          persisted: true,
        }),
      ),
    );

    renderWithProviders(<CalibrationAndLttPanel />);

    const scanBtn = screen.getByTestId('scan-label-noise-btn');
    await waitFor(() => expect((scanBtn as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(scanBtn);
    await waitFor(() => expect(screen.getByTestId('label-noise-table').textContent).toContain('people:10'));
    expect(screen.getByTestId('label-noise-table').textContent).not.toContain('people:30');

    fireEvent.click(screen.getByTestId('suspected-only-switch'));
    await waitFor(() => expect(screen.getByTestId('label-noise-table').textContent).toContain('people:30'));

    fireEvent.click(screen.getByTestId('fit-beta-btn'));
    await waitFor(() => expect(screen.getByTestId('beta-readout').textContent).toContain('0.0195'));

    fireEvent.click(screen.getByTestId('certify-ltt-btn'));
    const band = await screen.findByTestId('ltt-3zone-band');
    expect(band.textContent).toContain('0.180');
    expect(band.textContent).toContain('0.820');
    expect(screen.getByTestId('ltt-zone-reject').style.backgroundColor).toBe('var(--mantine-color-orange-filled)');
    expect(screen.getByTestId('ltt-zone-reject').style.color).toBe('var(--mantine-color-orange-filled-contrast)');
    expect(screen.getByTestId('ltt-zone-clerical').style.backgroundColor).toBe('var(--mantine-color-gray-filled)');
    expect(screen.getByTestId('ltt-zone-accept').style.backgroundColor).toBe('var(--mantine-color-blue-filled)');
  });
});

describe('CalibrationAndLttPanel stale-project guard (F-008)', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_cal', {
      id: 'proj_cal',
      name: 'Calibration Project',
      path: 'C:/proj_cal',
      linkMode: 'dedupe_only',
      activeModelVersion: 1,
      isModelApplied: true,
      hasSources: true,
      isProfiled: true,
      isNormalized: true,
      hasModel: true,
      hasPredictions: true,
      hasClusters: false,
      labelCount: 220,
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('suppresses stale-project error toasts across project switches in CalibrationAndLttPanel (F-008)', async () => {
    const probSpy = vi.spyOn(showToast, 'problem');
    let resolveScan!: (res: Response) => void;
    server.use(
      http.get('*/api/v1/review/label-noise', () => new Promise<Response>((r) => { resolveScan = r; })),
    );

    renderWithProviders(<CalibrationAndLttPanel />);
    const scanBtn = screen.getByTestId('scan-label-noise-btn');
    await waitFor(() => expect((scanBtn as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(scanBtn);
    await waitFor(() => expect(resolveScan).toBeTypeOf('function'));

    act(() => {
      useUIStore.getState().setSelectedProject('proj_cal_next');
    });
    await act(async () => {
      resolveScan(HttpResponse.json({ detail: 'Stale project error' }, { status: 500 }));
      await Promise.resolve();
    });

    expect(probSpy).not.toHaveBeenCalled();
    expect(screen.getByTestId('scan-label-noise-btn').hasAttribute('data-loading')).toBe(false);
  });

  it('surfaces error toasts for noise/beta/LTT, handles uncertified LTT, array model responses, and invokes onDiagnosticsUpdated', async () => {
    const probSpy = vi.spyOn(showToast, 'problem').mockReturnValue('p');
    const okSpy = vi.spyOn(showToast, 'success').mockReturnValue('s');
    const onDiagnosticsUpdated = vi.fn();

    let lttCall = 0;
    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json([
          {
            id: 'm1',
            version: 'v1',
            is_active: true,
            metrics: { cleanlab_excluded_count: 3 },
          },
        ]),
      ),
      http.get('*/api/v1/projects/config', () => HttpResponse.json({ ltt: { tau_lo: 0.2, tau_hi: 0.8 } })),
      http.get('*/api/v1/review/label-noise', () => HttpResponse.json({ detail: 'Noise fail' }, { status: 500 })),
      http.post('*/api/v1/review/calibrate-beta', () => HttpResponse.json({ detail: 'Beta fail' }, { status: 500 })),
      http.post('*/api/v1/review/ltt-thresholds', () => {
        lttCall += 1;
        if (lttCall === 1) {
          return HttpResponse.json({
            model_version: 'v1',
            certified: false,
            sample_count: 10,
            tau_lo: null,
            tau_hi: null,
            alpha: 0.05,
            alpha_fdr: 0.05,
            alpha_fnr: 0.05,
            delta: 0.05,
            empirical_fdr: 0.2,
            empirical_fnr: 0.2,
            auto_reject_count: 0,
            clerical_count: 10,
            auto_accept_count: 0,
            persisted: false,
          });
        }
        return HttpResponse.json({ detail: 'LTT fail' }, { status: 500 });
      }),
    );

    renderWithProviders(<CalibrationAndLttPanel onDiagnosticsUpdated={onDiagnosticsUpdated} />);
    const scanBtn = screen.getByTestId('scan-label-noise-btn');
    await waitFor(() => expect((scanBtn as HTMLButtonElement).disabled).toBe(false));

    fireEvent.click(scanBtn);
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('Failed to scan label noise', expect.anything()));

    fireEvent.click(screen.getByTestId('fit-beta-btn'));
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('Beta calibration failed', expect.anything()));

    // First LTT call returns certified=false -> no success toast, no onDiagnosticsUpdated
    fireEvent.click(screen.getByTestId('certify-ltt-btn'));
    await waitFor(() => expect(lttCall).toBe(1));
    expect(okSpy).not.toHaveBeenCalled();
    expect(onDiagnosticsUpdated).not.toHaveBeenCalled();

    // Second LTT call returns 500 -> problem toast
    fireEvent.click(screen.getByTestId('certify-ltt-btn'));
    await waitFor(() => expect(probSpy).toHaveBeenCalledWith('LTT threshold certification failed', expect.anything()));
  });
});

describe('CalibrationAndLttPanel section inputs, empty triage, and narrow LTT bands', () => {
  beforeEach(() => {
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_cal_sec');
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('exercises section inputs, empty label-noise messages, null beta fields, and narrow LTT zones', async () => {
    server.use(
      http.get('*/api/v1/training/models', () =>
        HttpResponse.json({
          items: [
            {
              id: 'm1',
              version: 'v1',
              is_active: true,
              metrics: { beta_calibration: { a: 1.0, b: 1.0, c: 0.0, eta: null, ece_before: null, ece_after: null } },
            },
          ],
        }),
      ),
      http.get('*/api/v1/projects/config', () => HttpResponse.json({})),
      http.get('*/api/v1/review/label-noise', () =>
        HttpResponse.json({ model_version: 'v1', total_labeled: 0, suspected_count: 0, items: [] }),
      ),
      http.post('*/api/v1/review/ltt-thresholds', () =>
        HttpResponse.json({
          model_version: 'v1',
          certified: true,
          sample_count: 100,
          tau_lo: 0.05,
          tau_hi: 0.95,
          alpha: 0.1,
          alpha_fdr: 0.1,
          alpha_fnr: 0.1,
          delta: 0.1,
          empirical_fdr: 0.02,
          empirical_fnr: 0.02,
          auto_reject_count: 5,
          clerical_count: 90,
          auto_accept_count: 5,
          persisted: false,
        }),
      ),
    );

    renderWithProviders(<CalibrationAndLttPanel />);
    const scanBtn = screen.getByTestId('scan-label-noise-btn');
    await waitFor(() => expect((scanBtn as HTMLButtonElement).disabled).toBe(false));

    // Empty noise items: suspectedOnly=true -> false
    fireEvent.click(scanBtn);
    await waitFor(() => expect(screen.getByText('No suspected mislabels flagged.')).toBeInstanceOf(HTMLElement));
    fireEvent.click(screen.getByTestId('suspected-only-switch'));
    await waitFor(() => expect(screen.getByText('No scored clerical labels found.')).toBeInstanceOf(HTMLElement));

    // Exercise Beta & LTT inputs (numeric + empty fallback)
    for (const label of ['Max noise η', 'α FDR', 'α FNR', 'δ', 'Grid Steps']) {
      const inp = screen.getByLabelText(label);
      fireEvent.change(inp, { target: { value: '' } });
      fireEvent.change(inp, { target: { value: label === 'Grid Steps' ? '50' : '0.1' } });
    }
    fireEvent.click(screen.getByLabelText('Exclude suspected mislabels'));
    fireEvent.click(screen.getByLabelText('Use Beta calibration'));

    // Certify narrow reject/accept bands (<14% width hides inline labels)
    fireEvent.click(screen.getByTestId('certify-ltt-btn'));
    await screen.findByTestId('ltt-3zone-band');
    expect(screen.getByTestId('ltt-zone-reject').textContent).toBe('');
    expect(screen.getByTestId('ltt-zone-accept').textContent).toBe('');
  });
});
