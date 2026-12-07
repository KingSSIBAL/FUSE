import React from 'react';
import type { FallbackProps } from 'react-error-boundary';
import { Alert, Button, Group, Text } from '@mantine/core';
import { AlertTriangle, RotateCcw } from 'lucide-react';
import { copyToClipboard } from '@/lib/clipboard';
import { exportSupportBundle, scrubDiagnosticText } from '@/lib/diagnosticsBundle';
import { showToast } from '@/lib/toast';
import { useUIStore } from '@/state/useUIStore';

function parseErrorDetails(error: unknown) {
  const anyErr = (error && typeof error === 'object' ? error : {}) as Record<string, unknown>;
  const p = (anyErr.problem && typeof anyErr.problem === 'object' ? anyErr.problem : anyErr) as Record<string, unknown>;
  let formattedDetail: string | undefined;
  if (typeof p.detail === 'string') {
    formattedDetail = p.detail;
  } else if (p.detail !== null && typeof p.detail === 'object') {
    try {
      formattedDetail = JSON.stringify(p.detail, null, 2);
    } catch {
      formattedDetail = undefined;
    }
  }
  const raw = formattedDetail ??
    (error instanceof Error
      ? error.message
      : typeof error === 'string'
        ? error
        : 'An unexpected error occurred.');
  return {
    title: typeof p.title === 'string' ? p.title : 'Stage Error Encountered',
    detail: raw === '[object Object]' ? 'An unexpected error occurred.' : raw || 'An unknown error occurred.',
    remediation: typeof p.remediation === 'string'
      ? p.remediation
      : typeof anyErr.remediation === 'string'
        ? anyErr.remediation
        : undefined,
    code: typeof p.code === 'string' ? p.code : undefined,
    status: typeof p.status === 'number' ? p.status : typeof anyErr.status === 'number' ? anyErr.status : undefined,
    requestId: typeof p.request_id === 'string'
      ? p.request_id
      : typeof anyErr.requestId === 'string'
        ? anyErr.requestId
        : undefined,
    jobId: typeof p.job_id === 'string' ? p.job_id : typeof anyErr.jobId === 'string' ? anyErr.jobId : undefined,
  };
}

export function StageErrorFallback({ error, resetErrorBoundary }: FallbackProps): React.JSX.Element {
  const parsed = parseErrorDetails(error);
  const handleCopy = (): void => {
    const payload = {
      timestamp: new Date().toISOString(), stage: useUIStore.getState().activeStage,
      title: scrubDiagnosticText(parsed.title), detail: scrubDiagnosticText(parsed.detail),
      ...(parsed.code ? { code: parsed.code } : {}), ...(parsed.status !== undefined ? { status: parsed.status } : {}),
      ...(parsed.requestId ? { request_id: parsed.requestId } : {}), ...(parsed.jobId ? { job_id: parsed.jobId } : {}),
      ...(parsed.remediation ? { remediation: scrubDiagnosticText(parsed.remediation) } : {}),
    };
    void copyToClipboard(JSON.stringify(payload, null, 2)).then((ok) => {
      if (ok) showToast.success('Diagnostic JSON copied to clipboard');
      else showToast.error('Failed to copy diagnostic JSON to clipboard');
    });
  };
  return (
    <div role="alert" aria-live="assertive" className="p-6 max-w-xl mx-auto my-12">
      <Alert color="red" variant="light" title={parsed.title} icon={<AlertTriangle className="w-5 h-5" />}>
        <div className="font-mono text-xs break-words max-h-40 overflow-y-auto whitespace-pre-wrap my-2">
          {parsed.detail}
        </div>
        <Text
          size="xs"
          c="dimmed"
          mb="sm"
        >
          <strong>Remediation: </strong>
          {parsed.remediation ||
            "Click 'Recover View' to reinitialize the stage, or return to Projects."}
        </Text>
        <Group justify="flex-end" gap="xs">
          <Button
            size="xs"
            variant="default"
            onClick={() => {
              if (useUIStore.getState().activeStage === 'projects')
                useUIStore.getState().resetUIStore(); else
                useUIStore.getState().setActiveStage('projects');
              resetErrorBoundary();
            }}
          >Return to Projects</Button>
          <Button
            size="xs"
            leftSection={<RotateCcw className="w-3.5 h-3.5" />}
            onClick={() => {
              if (useUIStore.getState().activeStage === 'projects')
                useUIStore.getState().resetUIStore();
              resetErrorBoundary();
            }}
          >Recover View</Button>
          <Button size="xs" variant="subtle" onClick={handleCopy}>Copy Diagnostic JSON</Button>
          <Button size="xs" variant="subtle" onClick={() => void exportSupportBundle()}>Export Support Bundle</Button>
        </Group>
      </Alert>
    </div>
  );
}

export default StageErrorFallback;
