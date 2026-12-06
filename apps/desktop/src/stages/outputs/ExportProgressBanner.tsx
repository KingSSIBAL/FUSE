import React from 'react';
import { Alert, Group, Progress, Stack, Text } from '@mantine/core';
import { AlertTriangle, RefreshCw } from 'lucide-react';
import { formatInt } from '@/lib/format';
import { useJobProgressStore } from '@/state/useJobProgressStore';
import { useJobStore } from '@/state/useJobStore';
import { EXCEL_ROW_LIMIT } from './exportHelpers';

export function ExportProgressBanner({ totalRows }: { totalRows: number }): React.JSX.Element {
  const status = useJobProgressStore((s) => s.status);
  const pct = useJobProgressStore((s) => s.percentage);
  const msg = useJobProgressStore((s) => s.message);
  const step = useJobProgressStore((s) => s.step);
  const jobId = useJobProgressStore((s) => s.activeJobId);
  const targetJob = useJobStore((s) => {
    const id = jobId ?? s.recentJobIds[0];
    return id ? s.jobs[id] : undefined;
  });
  const isExp =
    targetJob?.kind === 'export' ||
    [step, msg, jobId].some((v) => Boolean(v?.toLowerCase().includes('export')));
  const effStatus =
    jobId || status !== 'idle' ? status : targetJob?.kind === 'export' ? targetJob.status : status;
  const effMsg = msg || (targetJob?.kind === 'export' ? targetJob.error || targetJob.message : null);

  return (
    <Stack gap="xs">
      {isExp && (effStatus === 'running' || effStatus === 'queued') && (
        <Alert color="blue" icon={<RefreshCw size={16} />} role="status" data-testid="export-status-banner">
          <Group justify="space-between">
            <Text size="xs" fw={600} className="tabular-nums">
              Export in progress ({pct}%) — {effMsg || step || 'Streaming...'}
            </Text>
            <Progress value={pct} w={120} size="sm" />
          </Group>
        </Alert>
      )}
      {isExp && (effStatus === 'failed' || effStatus === 'cancelled' || effStatus === 'interrupted') && (
        <Alert color="orange" icon={<AlertTriangle size={16} />} role="alert" data-testid="export-error-banner">
          <Text size="xs" fw={600}>
            Export failed: {effMsg || 'Job terminated with error.'}
          </Text>
        </Alert>
      )}
      {totalRows > EXCEL_ROW_LIMIT && (
        <Alert color="orange" icon={<AlertTriangle size={16} />} role="status" data-testid="excel-limit-warning">
          Dataset contains <strong className="tabular-nums">{formatInt(totalRows)}</strong> records, exceeding the
          1,048,575 row limit for Excel (.xlsx).
        </Alert>
      )}
    </Stack>
  );
}
