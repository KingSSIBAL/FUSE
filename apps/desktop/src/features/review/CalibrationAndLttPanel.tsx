import React, { useCallback, useRef, useState } from 'react';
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
  Table,
  Text,
  Title,
} from '@mantine/core';
import { AlertTriangle, CheckCircle2, RefreshCw, ShieldCheck, Sliders } from 'lucide-react';
import { unwrap } from '@/api/client';
import {
  calibrateBetaApiV1ReviewCalibrateBetaPost,
  certifyLttThresholdsEndpointApiV1ReviewLttThresholdsPost,
  getLabelNoiseApiV1ReviewLabelNoiseGet,
} from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { showToast } from '@/lib/toast';

export interface LabelNoiseItem {
  uid_l: string;
  src_l: string;
  uid_r: string;
  src_r: string;
  clerical_match_score: number;
  predicted_probability: number;
  self_confidence: number;
  suspected_mislabel: boolean;
  label_set_id: string | null;
  round_id: string | null;
}

export interface LabelNoiseResponse {
  model_version: string | null;
  total_labeled: number;
  suspected_count: number;
  items: LabelNoiseItem[];
}

export interface CalibrationReliabilityBin {
  bin_lower: number;
  bin_upper: number;
  count: number;
  mean_predicted: number;
  empirical_positive_rate: number;
}

export interface BetaCalibrationResponse {
  model_version: string | null;
  sample_count: number;
  a: number;
  b: number;
  c: number;
  eta: number;
  ece_before: number;
  ece_after: number;
  brier_before: number;
  brier_after: number;
  reliability_bins: CalibrationReliabilityBin[];
  persisted: boolean;
}

export interface LttThresholdsResponse {
  model_version: string | null;
  certified: boolean;
  sample_count: number;
  tau_lo: number | null;
  tau_hi: number | null;
  alpha: number;
  alpha_fdr: number;
  alpha_fnr: number;
  delta: number;
  empirical_fdr: number | null;
  empirical_fnr: number | null;
  auto_reject_count: number;
  clerical_count: number;
  auto_accept_count: number;
  persisted: boolean;
}

function fmtPct(val: number | null): string {
  return val === null ? '—' : `${(val * 100).toFixed(2)}%`;
}

export function CalibrationAndLttPanel(): React.JSX.Element {
  const { client } = useEngine();
  const [noiseData, setNoiseData] = useState<LabelNoiseResponse | null>(null);
  const [suspectedOnly, setSuspectedOnly] = useState(true);
  const [noiseLoading, setNoiseLoading] = useState(false);

  const [maxEta, setMaxEta] = useState<number>(0.3);
  const [excludeSuspected, setExcludeSuspected] = useState(false);
  const [betaData, setBetaData] = useState<BetaCalibrationResponse | null>(null);
  const [betaLoading, setBetaLoading] = useState(false);

  const [alphaFdr, setAlphaFdr] = useState<number>(0.05);
  const [alphaFnr, setAlphaFnr] = useState<number>(0.05);
  const [delta, setDelta] = useState<number>(0.05);
  const [gridSteps, setGridSteps] = useState<number>(100);
  const [useBeta, setUseBeta] = useState(true);
  const [lttData, setLttData] = useState<LttThresholdsResponse | null>(null);
  const [lttLoading, setLttLoading] = useState(false);

  const noiseSeqRef = useRef(0);
  const betaSeqRef = useRef(0);
  const lttSeqRef = useRef(0);

  const { captureGuard } = useProjectGuard(() => {
    noiseSeqRef.current += 1;
    betaSeqRef.current += 1;
    lttSeqRef.current += 1;
    setNoiseData(null);
    setBetaData(null);
    setLttData(null);
    setNoiseLoading(false);
    setBetaLoading(false);
    setLttLoading(false);
  });

  const handleScanNoise = useCallback(async () => {
    if (!client) return;
    const isProjectStale = captureGuard();
    const seq = ++noiseSeqRef.current;
    const isStale = () => isProjectStale() || seq !== noiseSeqRef.current;
    setNoiseLoading(true);
    try {
      const data = unwrap(await getLabelNoiseApiV1ReviewLabelNoiseGet(
        undefined,
        { client }
      )) as unknown as LabelNoiseResponse;
      if (isStale()) return;
      setNoiseData(data);
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Failed to scan label noise', e);
    } finally {
      if (!isStale()) setNoiseLoading(false);
    }
  }, [captureGuard, client]);

  const handleFitBeta = useCallback(async () => {
    if (!client) return;
    const isProjectStale = captureGuard();
    const seq = ++betaSeqRef.current;
    const isStale = () => isProjectStale() || seq !== betaSeqRef.current;
    setBetaLoading(true);
    try {
      const data = unwrap(
        await calibrateBetaApiV1ReviewCalibrateBetaPost(
          { max_eta: maxEta, exclude_suspected_mislabels: excludeSuspected },
          { client },
        ),
      ) as unknown as BetaCalibrationResponse;
      if (isStale()) return;
      setBetaData(data);
      showToast.success('Noise-aware Beta calibration updated.');
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('Beta calibration failed', e);
    } finally {
      if (!isStale()) setBetaLoading(false);
    }
  }, [captureGuard, client, excludeSuspected, maxEta]);

  const handleCertifyLtt = useCallback(async () => {
    if (!client) return;
    const isProjectStale = captureGuard();
    const seq = ++lttSeqRef.current;
    const isStale = () => isProjectStale() || seq !== lttSeqRef.current;
    setLttLoading(true);
    try {
      const data = unwrap(
        await certifyLttThresholdsEndpointApiV1ReviewLttThresholdsPost(
          {
            alpha_fdr: alphaFdr,
            alpha_fnr: alphaFnr,
            delta,
            grid_steps: gridSteps,
            use_beta_calibration: useBeta,
          },
          { client },
        ),
      ) as unknown as LttThresholdsResponse;
      if (isStale()) return;
      setLttData(data);
      if (data.certified) showToast.success('Certified 3-zone LTT thresholds persisted.');
    } catch (e: unknown) {
      if (!isStale()) showToast.problem('LTT threshold certification failed', e);
    } finally {
      if (!isStale()) setLttLoading(false);
    }
  }, [alphaFdr, alphaFnr, captureGuard, client, delta, gridSteps, useBeta]);

  const visibleNoiseItems = (noiseData?.items ?? []).filter((it) => !suspectedOnly || it.suspected_mislabel);
  const rejectPct = lttData?.certified &&
    lttData.tau_lo !== null
    ? Math.max(
      0,
      Math.min(
        100,
        lttData.tau_lo * 100
      )
    )
    : 0;
  const acceptPct = lttData?.certified &&
    lttData.tau_hi !== null
    ? Math.max(
      0,
      Math.min(
        100,
        (1 - lttData.tau_hi) * 100
      )
    )
    : 0;
  const clericalPct = Math.max(0, 100 - rejectPct - acceptPct);

  return (
    <Stack gap="md" data-testid="calibration-ltt-panel">
      <Paper withBorder p="md" radius="md">
        <Stack gap="sm">
          <Group justify="space-between" wrap="wrap" gap="xs">
            <Group gap="xs">
              <AlertTriangle size={16} aria-hidden="true" color="var(--mantine-color-orange-text)" />
              <Title order={4} size="h5">Suspected Mislabels (Confident Learning)</Title>
              {noiseData && (
                <Badge size="xs" color={noiseData.suspected_count > 0 ? 'orange' : 'blue'}>
                  {noiseData.suspected_count} suspected / {noiseData.total_labeled} labeled
                </Badge>
              )}
            </Group>
            <Group gap="xs">
              <Switch
                size="xs"
                label="Suspected mislabels only"
                checked={suspectedOnly}
                onChange={(e) => setSuspectedOnly(e.currentTarget.checked)}
                data-testid="suspected-only-switch"
              />
              <Button
                size="xs"
                variant="default"
                leftSection={<RefreshCw size={13} />}
                loading={noiseLoading}
                disabled={!client || noiseLoading}
                onClick={() => { void handleScanNoise(); }}
                data-testid="scan-label-noise-btn"
              >
                Scan Label Noise
              </Button>
            </Group>
          </Group>
          {noiseData === null ? (
            <Text
              size="xs"
              c="dimmed"
            >Run Confident Learning out-of-fold triage to flag clerical labels that disagree with model features.</Text>
          ) : visibleNoiseItems.length === 0 ? (
            <Text
              size="xs"
              c="dimmed"
            >
              {suspectedOnly
                ? 'No suspected mislabels flagged.'
                : 'No scored clerical labels found.'}
            </Text>
          ) : (
            <Table striped highlightOnHover withTableBorder fz="xs" data-testid="label-noise-table">
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Pair</Table.Th>
                  <Table.Th>Label</Table.Th>
                  <Table.Th>Model P</Table.Th>
                  <Table.Th>Self-Conf</Table.Th>
                  <Table.Th>Triage</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {visibleNoiseItems.slice(0, 50).map((it) => (
                  <Table.Tr key={`${it.label_set_id ?? ''}:${it.src_l}:${it.uid_l}:${it.src_r}:${it.uid_r}`}>
                    <Table.Td ff="monospace">{it.src_l}:{it.uid_l} ↔ {it.src_r}:{it.uid_r}</Table.Td>
                    <Table.Td>{it.clerical_match_score >= 0.5 ? 'Match' : 'Non-Match'}</Table.Td>
                    <Table.Td ff="monospace">{it.predicted_probability.toFixed(3)}</Table.Td>
                    <Table.Td ff="monospace">{it.self_confidence.toFixed(3)}</Table.Td>
                    <Table.Td>
                      <Badge
                        size="xs"
                        color={it.suspected_mislabel ? 'orange' : 'blue'}
                        leftSection={it.suspected_mislabel
                          ? <AlertTriangle
                            size={11}
                            aria-hidden="true"
                          />
                          : <CheckCircle2
                            size={11}
                            aria-hidden="true"
                          />}
                      >
                        {it.suspected_mislabel ? 'Suspected Mislabel' : 'Consistent'}
                      </Badge>
                    </Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          )}
        </Stack>
      </Paper>

      <Paper withBorder p="md" radius="md">
        <Stack gap="sm">
          <Group justify="space-between" wrap="wrap" gap="xs">
            <Group gap="xs">
              <Sliders size={16} aria-hidden="true" color="var(--mantine-color-blue-text)" />
              <Title order={4} size="h5">Noise-Aware Beta Calibration</Title>
              {betaData?.persisted && (
                <Badge size="xs" color="blue" leftSection={<CheckCircle2 size={11} aria-hidden="true" />}>
                  Saved to Model
                </Badge>
              )}
            </Group>
            <Button
              size="xs"
              loading={betaLoading}
              disabled={!client || betaLoading}
              onClick={() => { void handleFitBeta(); }}
              data-testid="fit-beta-btn"
            >
              Fit Beta Calibration
            </Button>
          </Group>
          <Group gap="sm" wrap="wrap" align="flex-end">
            <NumberInput
              size="xs"
              label="Max noise η"
              value={maxEta}
              min={0}
              max={0.49}
              step={0.05}
              decimalScale={2}
              w={110}
              onChange={(v) => setMaxEta(typeof v === 'number' ? v : 0.3)}
            />
            <Switch
              size="xs"
              label="Exclude suspected mislabels"
              checked={excludeSuspected}
              onChange={(e) => setExcludeSuspected(e.currentTarget.checked)}
            />
          </Group>
          {betaData && (
            <Stack gap="xs" data-testid="beta-readout">
              <SimpleGrid cols={{ base: 2, sm: 4 }} spacing="xs">
                <Paper
                  withBorder
                  p="xs"
                >
                  <Text
                    size="xs"
                    c="dimmed"
                  >Beta (a, b, c)</Text>
                  <Text
                    size="xs"
                    fw={700}
                    ff="monospace"
                  >{betaData.a.toFixed(3)}, {betaData.b.toFixed(3)}, {betaData.c.toFixed(3)}</Text>
                </Paper>
                <Paper
                  withBorder
                  p="xs"
                >
                  <Text
                    size="xs"
                    c="dimmed"
                  >Estimated Noise η</Text>
                  <Text
                    size="xs"
                    fw={700}
                    ff="monospace"
                  >
                    {fmtPct(betaData.eta)}
                  </Text>
                </Paper>
                <Paper
                  withBorder
                  p="xs"
                >
                  <Text
                    size="xs"
                    c="dimmed"
                  >ECE (Before → After)</Text>
                  <Text
                    size="xs"
                    fw={700}
                    ff="monospace"
                  >{betaData.ece_before.toFixed(4)} → {betaData.ece_after.toFixed(4)}</Text>
                </Paper>
                <Paper
                  withBorder
                  p="xs"
                >
                  <Text
                    size="xs"
                    c="dimmed"
                  >Brier (Before → After)</Text>
                  <Text
                    size="xs"
                    fw={700}
                    ff="monospace"
                  >{betaData.brier_before.toFixed(4)} → {betaData.brier_after.toFixed(4)}</Text>
                </Paper>
              </SimpleGrid>
              {betaData.reliability_bins.length > 0 && (
                <Table withTableBorder fz="xs">
                  <Table.Thead>
                    <Table.Tr>
                      <Table.Th>Bin</Table.Th>
                      <Table.Th>Count</Table.Th>
                      <Table.Th>Mean Pred</Table.Th>
                      <Table.Th>Empirical Rate</Table.Th>
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {betaData.reliability_bins.map((b) => (
                      <Table.Tr key={`${b.bin_lower}-${b.bin_upper}`}>
                        <Table.Td ff="monospace">[{b.bin_lower.toFixed(2)}, {b.bin_upper.toFixed(2)}]</Table.Td>
                        <Table.Td ff="monospace">{b.count}</Table.Td>
                        <Table.Td ff="monospace">{b.mean_predicted.toFixed(3)}</Table.Td>
                        <Table.Td ff="monospace">{b.empirical_positive_rate.toFixed(3)}</Table.Td>
                      </Table.Tr>
                    ))}
                  </Table.Tbody>
                </Table>
              )}
            </Stack>
          )}
        </Stack>
      </Paper>

      <Paper withBorder p="md" radius="md">
        <Stack gap="sm">
          <Group justify="space-between" wrap="wrap" gap="xs">
            <Group gap="xs">
              <ShieldCheck size={16} aria-hidden="true" color="var(--mantine-color-blue-text)" />
              <Title order={4} size="h5">3-Zone LTT Thresholds</Title>
              {lttData?.certified && lttData.persisted && (
                <Badge size="xs" color="blue" leftSection={<CheckCircle2 size={11} aria-hidden="true" />}>
                  Certified &amp; Saved
                </Badge>
              )}
            </Group>
            <Button
              size="xs"
              loading={lttLoading}
              disabled={!client || lttLoading}
              onClick={() => { void handleCertifyLtt(); }}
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
              onChange={(v) => setAlphaFdr(typeof v === 'number'
                ? v
                : 0.05)}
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
              onChange={(v) => setAlphaFnr(typeof v === 'number'
                ? v
                : 0.05)}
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
              onChange={(v) => setDelta(typeof v === 'number'
                ? v
                : 0.05)}
            />
            <NumberInput
              size="xs"
              label="Grid Steps"
              value={gridSteps}
              min={10}
              max={1000}
              step={10}
              w={95}
              onChange={(v) => setGridSteps(typeof v === 'number'
                ? Math.round(v)
                : 100)}
            />
            <Switch
              size="xs"
              label="Use Beta calibration"
              checked={useBeta}
              onChange={(e) => setUseBeta(e.currentTarget.checked)}
            />
          </Group>

          {lttData && !lttData.certified && (
            <Alert color="orange" icon={<AlertTriangle size={15} />} role="alert">
              Could not certify finite-sample LTT bounds at α={lttData.alpha.toFixed(2)}, δ={lttData.delta.toFixed(2)} on {lttData.sample_count} labeled pairs. All pairs remain in the clerical review zone.
            </Alert>
          )}

          {lttData?.certified && lttData.tau_lo !== null && lttData.tau_hi !== null && (
            <Stack gap="xs" data-testid="ltt-3zone-band">
              <div
                aria-label="3-zone LTT threshold band"
                style={{
                  display: 'flex',
                  height: 24,
                  width: '100%',
                  borderRadius: 6,
                  overflow: 'hidden',
                  border: '1px solid var(--mantine-color-default-border)'
                }}
              >
                <div
                  data-testid="ltt-zone-reject"
                  title={`Auto-Reject: p <= ${lttData.tau_lo.toFixed(3)}`}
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
                    overflow: 'hidden'
                  }}
                >
                  {rejectPct >= 14 ? `Reject (${lttData.auto_reject_count})` : ''}
                </div>
                <div
                  data-testid="ltt-zone-clerical"
                  title={`Clerical Review: ${lttData.tau_lo.toFixed(3)} < p < ${lttData.tau_hi.toFixed(3)}`}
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
                    overflow: 'hidden'
                  }}
                >
                  {clericalPct >= 14 ? `Clerical (${lttData.clerical_count})` : ''}
                </div>
                <div
                  data-testid="ltt-zone-accept"
                  title={`Auto-Accept: p >= ${lttData.tau_hi.toFixed(3)}`}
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
                    overflow: 'hidden'
                  }}
                >
                  {acceptPct >= 14 ? `Accept (${lttData.auto_accept_count})` : ''}
                </div>
              </div>
              <SimpleGrid cols={{ base: 2, sm: 5 }} spacing="xs">
                <Paper
                  withBorder
                  p="xs"
                >
                  <Text
                    size="xs"
                    c="dimmed"
                  >τ_lo (Auto-Reject)</Text>
                  <Text
                    size="xs"
                    fw={700}
                    ff="monospace"
                    style={{ color: 'var(--mantine-color-orange-text)' }}
                  >
                    {lttData.tau_lo.toFixed(3)}
                  </Text>
                </Paper>
                <Paper
                  withBorder
                  p="xs"
                >
                  <Text
                    size="xs"
                    c="dimmed"
                  >τ_hi (Auto-Accept)</Text>
                  <Text
                    size="xs"
                    fw={700}
                    ff="monospace"
                    style={{ color: 'var(--mantine-color-blue-text)' }}
                  >
                    {lttData.tau_hi.toFixed(3)}
                  </Text>
                </Paper>
                <Paper
                  withBorder
                  p="xs"
                >
                  <Text
                    size="xs"
                    c="dimmed"
                  >Certified α</Text>
                  <Text
                    size="xs"
                    fw={700}
                    ff="monospace"
                  >
                    {lttData.alpha.toFixed(3)}
                  </Text>
                </Paper>
                <Paper
                  withBorder
                  p="xs"
                >
                  <Text
                    size="xs"
                    c="dimmed"
                  >Empirical FDR</Text>
                  <Text
                    size="xs"
                    fw={700}
                    ff="monospace"
                  >
                    {fmtPct(lttData.empirical_fdr)}
                  </Text>
                </Paper>
                <Paper
                  withBorder
                  p="xs"
                >
                  <Text
                    size="xs"
                    c="dimmed"
                  >Empirical FNR</Text>
                  <Text
                    size="xs"
                    fw={700}
                    ff="monospace"
                  >
                    {fmtPct(lttData.empirical_fnr)}
                  </Text>
                </Paper>
              </SimpleGrid>
            </Stack>
          )}
        </Stack>
      </Paper>
    </Stack>
  );
}
