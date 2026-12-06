import React from 'react';
import { Badge, Button, Card, Group, Modal, Stack, Text } from '@mantine/core';
import { Database } from 'lucide-react';
import type { SplinkPreset } from './projectHelpers';

export interface PresetModalProps {
  opened: boolean;
  onClose: () => void;
  presets: readonly SplinkPreset[];
  isOpeningProject: boolean;
  loadingPresetId: string | null;
  onLoadPreset: (preset: SplinkPreset) => void;
}

export function PresetModal({
  opened,
  onClose,
  presets,
  isOpeningProject,
  loadingPresetId,
  onLoadPreset,
}: PresetModalProps): React.JSX.Element {
  return (
    <Modal
      opened={opened}
      onClose={onClose}
      size="lg"
      centered
      title={
        <Group gap="xs">
          <Database className="w-4 h-4 text-primary" />
          <Text fw={700} size="sm">
            Try a Bundled Splink 5 Dataset Preset
          </Text>
        </Group>
      }
    >
      <Stack gap="xs">
        <Text size="xs" c="dimmed">
          Select an offline Splink 5 reference dataset with pre-filled schema, cleaning macros, blocking rules, and
          ground-truth clusters.
        </Text>
        {presets.map((p) => (
          <Card key={p.id} withBorder padding="sm" radius="md">
            <Group justify="space-between" wrap="nowrap" gap="sm">
              <div>
                <Group gap="xs" mb={2}>
                  <Text size="xs" fw={700} className="font-mono">
                    {p.title}
                  </Text>
                  <Badge size="xs" variant="light">
                    {p.linkMode}
                  </Badge>
                  <Badge size="xs" variant="outline" className="font-mono">
                    {p.rows.toLocaleString()} rows · {p.clusters.toLocaleString()} clusters
                  </Badge>
                </Group>
                <Text size="xs" c="dimmed">
                  {p.desc}
                </Text>
              </div>
              <Button
                size="xs"
                data-testid={`load-preset-${p.id}-btn`}
                disabled={isOpeningProject || loadingPresetId !== null}
                loading={loadingPresetId === p.id}
                onClick={() => onLoadPreset(p)}
                className="shrink-0"
              >
                Load Preset
              </Button>
            </Group>
          </Card>
        ))}
      </Stack>
    </Modal>
  );
}
