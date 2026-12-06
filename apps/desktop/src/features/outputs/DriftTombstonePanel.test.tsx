import { describe, it, expect, beforeEach, vi } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import { renderWithProviders } from '@/test/utils';
import { useUIStore } from '@/state/useUIStore';
import { orvalFetch } from '@/api/client';
import { DriftTombstonePanel } from './DriftTombstonePanel';

const mockEngineValue = { client: {}, status: 'ready', baseUrl: 'http://127.0.0.1:8001', error: null };

vi.mock('@/context/EngineContext', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/context/EngineContext')>();
  return {
    ...actual,
    useEngine: () => mockEngineValue,
  };
});

vi.mock('@/api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/api/client')>();
  return {
    ...actual,
    orvalFetch: vi.fn(),
  };
});

const mockOrvalFetch = vi.mocked(orvalFetch);

describe('DriftTombstonePanel', () => {
  beforeEach(() => {
    mockOrvalFetch.mockReset();
    useUIStore.getState().resetUIStore();
    useUIStore.getState().setSelectedProject('proj_de', {
      id: 'proj_de',
      name: 'Stack DE Project',
      path: 'C:/proj_de',
      linkMode: 'dedupe_only',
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

  it('renders E-C2ST drift alarm banner, online EM gate badge, and tombstone ledger rows', async () => {
    mockOrvalFetch.mockResolvedValue({
      status: 200,
      data: {
        total: 2,
        items: [
          { id: 2, old_cluster_id: 'c_small', new_cluster_id: 'c_big', event_type: 'merge', batch_id: 'bridge_1', created_at: '2026-12-06T00:00:00Z' },
          { id: 1, old_cluster_id: 'c_big', new_cluster_id: 'r5', event_type: 'split', batch_id: 'batch_01', created_at: '2026-12-06T00:00:00Z' },
        ],
        drift_telemetry: {
          steps: 3,
          e_value: 8.5,
          wealth: 24.2,
          log_wealth: 3.186,
          alarm_threshold: 20.0,
          accuracy: 0.72,
          alarmed: true,
          online_em_m_hat: 0.85,
          online_em_accepted: false,
          prior_shift_bits: -0.45,
          top_drift_features: [{ feature: 'match_weight', weight: 1.24 }],
          updated_at: '2026-12-06T00:00:00Z',
        },
      },
    });

    renderWithProviders(<DriftTombstonePanel />);

    await waitFor(() => {
      expect(screen.getByTestId('ec2st-drift-banner')).toBeInstanceOf(HTMLElement);
    });
    expect(screen.getByText(/Sequential E-C2ST Drift Alarm Triggered/i)).toBeInstanceOf(HTMLElement);
    expect(screen.getByTestId('online-em-gate-badge').textContent).toMatch(/Shock-Gated/i);
    expect(screen.getByTestId('tombstones-ledger-table')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('c_small')).toBeInstanceOf(HTMLElement);
    expect(screen.getByText('bridge_1')).toBeInstanceOf(HTMLElement);
  });

  it('renders empty state when no tombstones or drift telemetry exist', async () => {
    mockOrvalFetch.mockResolvedValue({
      status: 200,
      data: {
        total: 0,
        items: [],
        drift_telemetry: null,
      },
    });

    renderWithProviders(<DriftTombstonePanel />);

    await waitFor(() => {
      expect(screen.getByTestId('tombstones-empty')).toBeInstanceOf(HTMLElement);
    });
    expect(screen.queryByTestId('ec2st-drift-banner')).toBeNull();
  });
});
