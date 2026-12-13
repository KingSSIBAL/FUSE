import React from 'react';
import {
  Alert,
  Badge,
  Button,
  Group,
  NumberInput,
  Paper,
  SimpleGrid,
  Stack,
  Switch,
  Text,
  Title,
} from '@mantine/core';
import { AlertTriangle, CheckCircle2, ShieldCheck } from 'lucide-react';
import type { LttThresholdsResponse } from '@/api/generated/model';
import type { CertifiedLttThresholds } from './reviewDiagnostics';

function fmtPct(val: number | null | undefined): string {
  return val === null || val === undefined ? '—' : `${(val * 100).toFixed(2)}%`;
}

interface LttThresholdsSectionProps {
  lttData: LttThresholdsResponse | null;
  persistedLtt?: CertifiedLttThresholds | null | undefined;
  alphaFdr: number;
  alphaFnr: number;
  delta: number;
  gridSteps: number;
  useBeta: boolean;
  loading: boolean;
  disabled: boolean;
  onAlphaFdrChange: (val: number) => void;
  onAlphaFnrChange: (val: number) => void;
  onDeltaChange: (val: number) => void;
  onGridStepsChange: (val: number) => void;
  onUseBetaChange: (checked: boolean) => void;
  onCertifyLtt: () => void;
}

export function LttThresholdsSection({
  lttData,
  persistedLtt = null,
  alphaFdr,
  alphaFnr,
  delta,
  gridSteps,
  useBeta,
  loading,
  disabled,
  onAlphaFdrChange,
  onAlphaFnrChange,
  onDeltaChange,
  onGridStepsChange,
  onUseBetaChange,
  onCertifyLtt,
}: LttThresholdsSectionProps): React.JSX.Element {
  const tauLo = lttData?.tau_lo ?? null;
  const tauHi = lttData?.tau_hi ?? null;
  const rejectPct = lttData?.certified && tauLo !== null ? Math.max(0, Math.min(100, tauLo * 100)) : 0;
  const acceptPct = lttData?.certified && tauHi !== null ? Math.max(0, Math.min(100, (1 - tauHi) * 100)) : 0;
  const clericalPct = Math.max(0, 100 - rejectPct - acceptPct);

  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="sm">
        <Group justify="space-between" wrap="wrap" gap="xs">
          <Group gap="xs">
            <ShieldCheck size={16} aria-hidden="true" color="var(--mantine-color-blue-text)" />
            <Title order={4} size="h5">
              3-Zone LTT Thresholds
            </Title>
            {(Boolean(lttData?.certified && lttData.persisted) || persistedLtt !== null) && (
              <Badge size="xs" color="blue" leftSection={<CheckCircle2 size={11} aria-hidden="true" />}>
                Certified &amp; Saved
                {persistedLtt ? ` (${persistedLtt.tauLo.toFixed(2)}–${persistedLtt.tauHi.toFixed(2)})` : ''}
              </Badge>
            )}
          </Group>
          <Button
            size="xs"
            loading={loading}
            disabled={disabled || loading}
            onClick={onCertifyLtt}
            data-testid="certify-ltt-btn"
          >
            Certify 3-Zone Thresholds
          </Button>
        </Group>
        <Group gap="sm" wrap="wrap" align="flex-end">
          <NumberInput
            size="xs"
            label="α FDR"
            value={alphaFdr}
            min={0.01}
            max={0.5}
            step={0.01}
            decimalScale={2}
            w={90}
            onChange={(v) => onAlphaFdrChange(typeof v === 'number' ? v : 0.05)}
          />
          <NumberInput
            size="xs"
            label="α FNR"
            value={alphaFnr}
            min={0.01}
            max={0.5}
            step={0.01}
            decimalScale={2}
            w={90}
            onChange={(v) => onAlphaFnrChange(typeof v === 'number' ? v : 0.05)}
          />
          <NumberInput
            size="xs"
            label="δ"
            value={delta}
            min={0.01}
            max={0.5}
            step={0.01}
            decimalScale={2}
            w={80}
            onChange={(v) => onDeltaChange(typeof v === 'number' ? v : 0.05)}
          />
          <NumberInput
            size="xs"
            label="Grid Steps"
            value={gridSteps}
            min={10}
            max={1000}
            step={10}
            w={95}
            onChange={(v) => onGridStepsChange(typeof v === 'number' ? Math.round(v) : 100)}
          />
          <Switch
            size="xs"
            label="Use Beta calibration"
            checked={useBeta}
            onChange={(e) => onUseBetaChange(e.currentTarget.checked)}
          />
        </Group>

        {lttData && !lttData.certified && (
          <Alert color="orange" icon={<AlertTriangle size={15} />} role="alert">
            Could not certify finite-sample LTT bounds at α={lttData.alpha.toFixed(2)}, δ=
            {lttData.delta.toFixed(2)} on {lttData.sample_count ?? 0} labeled pairs. All pairs remain in the
            clerical review zone.
          </Alert>
        )}

        {lttData?.certified && tauLo !== null && tauHi !== null && (
          <Stack gap="xs" data-testid="ltt-3zone-band">
            <div
              aria-label="3-zone LTT threshold band"
              style={{
                display: 'flex',
                height: 24,
                width: '100%',
                borderRadius: 6,
                overflow: 'hidden',
                border: '1px solid var(--mantine-color-default-border)',
              }}
            >
              <div
                data-testid="ltt-zone-reject"
                title={`Auto-Reject: p <= ${tauLo.toFixed(3)}`}
                style={{
                  width: `${rejectPct}%`,
                  backgroundColor: 'var(--mantine-color-orange-filled)',
                  color: 'var(--mantine-color-orange-filled-contrast)',
                  fontSize: 11,
                  fontWeight: 600,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  whiteSpace: 'nowrap',
                  overflow: 'hidden',
                }}
              >
                {rejectPct >= 14 ? `Reject (${lttData.auto_reject_count ?? 0})` : ''}
              </div>
              <div
                data-testid="ltt-zone-clerical"
                title={`Clerical Review: ${tauLo.toFixed(3)} < p < ${tauHi.toFixed(3)}`}
                style={{
                  width: `${clericalPct}%`,
                  backgroundColor: 'var(--mantine-color-gray-filled)',
                  color: 'var(--mantine-color-gray-filled-contrast)',
                  fontSize: 11,
                  fontWeight: 600,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  whiteSpace: 'nowrap',
                  overflow: 'hidden',
                }}
              >
                {clericalPct >= 14 ? `Clerical (${lttData.clerical_count ?? 0})` : ''}
              </div>
              <div
                data-testid="ltt-zone-accept"
                title={`Auto-Accept: p >= ${tauHi.toFixed(3)}`}
                style={{
                  width: `${acceptPct}%`,
                  backgroundColor: 'var(--mantine-color-blue-filled)',
                  color: 'var(--mantine-color-blue-filled-contrast)',
                  fontSize: 11,
                  fontWeight: 600,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  whiteSpace: 'nowrap',
                  overflow: 'hidden',
                }}
              >
                {acceptPct >= 14 ? `Accept (${lttData.auto_accept_count ?? 0})` : ''}
              </div>
            </div>
            <SimpleGrid cols={{ base: 2, sm: 5 }} spacing="xs">
              <Paper withBorder p="xs">
                <Text size="xs" c="dimmed">
                  τ_lo (Auto-Reject)
                </Text>
                <Text size="xs" fw={700} ff="monospace" style={{ color: 'var(--mantine-color-orange-text)' }}>
                  {tauLo.toFixed(3)}
                </Text>
              </Paper>
              <Paper withBorder p="xs">
                <Text size="xs" c="dimmed">
                  τ_hi (Auto-Accept)
                </Text>
                <Text size="xs" fw={700} ff="monospace" style={{ color: 'var(--mantine-color-blue-text)' }}>
                  {tauHi.toFixed(3)}
                </Text>
              </Paper>
              <Paper withBorder p="xs">
                <Text size="xs" c="dimmed">
                  Certified α
                </Text>
                <Text size="xs" fw={700} ff="monospace">
                  {lttData.alpha.toFixed(3)}
                </Text>
              </Paper>
              <Paper withBorder p="xs">
                <Text size="xs" c="dimmed">
                  Empirical FDR
                </Text>
                <Text size="xs" fw={700} ff="monospace">
                  {fmtPct(lttData.empirical_fdr)}
                </Text>
              </Paper>
              <Paper withBorder p="xs">
                <Text size="xs" c="dimmed">
                  Empirical FNR
                </Text>
                <Text size="xs" fw={700} ff="monospace">
                  {fmtPct(lttData.empirical_fnr)}
                </Text>
              </Paper>
            </SimpleGrid>
          </Stack>
        )}
      </Stack>
    </Paper>
  );
}
