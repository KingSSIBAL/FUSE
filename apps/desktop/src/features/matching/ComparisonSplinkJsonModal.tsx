import React from 'react';
import { Alert, Button, Code, Group, Modal, Stack, Text } from '@mantine/core';
import { AlertCircle, Copy } from 'lucide-react';
import type { SplinkSettingsJsonResponse } from '@/api/generated/model';

interface ComparisonSplinkJsonModalProps {
  opened: boolean;
  loading: boolean;
  error: string | null;
  splinkJson: SplinkSettingsJsonResponse | null;
  onClose: () => void;
  onCopy: () => void;
}

export function ComparisonSplinkJsonModal({
  opened,
  loading,
  error,
  splinkJson,
  onClose,
  onCopy,
}: ComparisonSplinkJsonModalProps): React.JSX.Element {
  return (
    <Modal
      opened={opened}
      onClose={onClose}
      title="Compiled Splink 5 Settings JSON"
      size="lg"
      withinPortal={false}
      transitionProps={{ duration: 0 }}
      closeButtonProps={{ 'aria-label': 'Close Splink settings JSON modal' }}
    >
      <Stack gap="sm">
        {loading ? (
          <Text size="xs" c="dimmed">
            Compiling Splink 5 settings dictionary...
          </Text>
        ) : error ? (
          <Alert color="orange" role="alert" icon={<AlertCircle size={16} aria-hidden="true" />}>
            <Text size="xs" fw={600}>
              Failed to compile Splink JSON: {error}
            </Text>
          </Alert>
        ) : splinkJson ? (
          <>
            <Group justify="space-between">
              <Text size="xs" c="dimmed">
                Read-only Splink 5 DuckDB settings dictionary
              </Text>
              <Button
                size="compact-xs"
                variant="default"
                data-testid="copy-splink-json-btn"
                leftSection={<Copy size={12} />}
                onClick={onCopy}
              >
                Copy JSON
              </Button>
            </Group>
            <Code
              block
              tabIndex={0}
              role="region"
              aria-label="Compiled Splink 5 settings JSON"
              data-testid="splink-settings-json-code"
              style={{ maxHeight: 380, overflowY: 'auto' }}
            >
              {JSON.stringify(splinkJson, null, 2)}
            </Code>
          </>
        ) : null}
      </Stack>
    </Modal>
  );
}
