import React from 'react';
import { Badge, Button, Card, Group, Stack, Text } from '@mantine/core';
import { Check, History, RotateCcw, Trash2 } from 'lucide-react';
import type { ModelVersionItem } from './trainingModelHelpers';

export interface ModelHistoryListProps {
  models: ModelVersionItem[];
  actionBusy: boolean;
  onApply: (ver: number) => void;
  onRollback: (ver: number) => void;
  onDelete: (ver: number) => void;
}

export function ModelHistoryList({
  models,
  actionBusy,
  onApply,
  onRollback,
  onDelete,
}: ModelHistoryListProps): React.JSX.Element {
  const activeAppliedVer = models.find((x) => x.isApplied)?.version ?? 0;

  return (
    <>
      <Group gap="xs">
        <History size={14} aria-hidden="true" />
        <Text size="xs" fw={600} c="dimmed">
          Model version history &amp; rollback
        </Text>
      </Group>
      {models.length > 0 ? (
        <Stack gap={4}>
          {models.map((m) => (
            <Card key={m.version} withBorder padding="xs" radius="sm">
              <Group justify="space-between">
                <Group gap="xs">
                  <Text size="xs" ff="monospace" fw={700} className="tabular-nums">
                    v{m.version}
                  </Text>
                  {m.isApplied ? (
                    <Badge size="xs" color="teal">
                      Active
                    </Badge>
                  ) : null}
                  <Text size="xs" c="dimmed">
                    {m.trainingMode}
                  </Text>
                </Group>
                <Group gap="xs">
                  {m.f1Estimate !== undefined ? (
                    <Text size="xs" ff="monospace" c="dimmed" className="tabular-nums">
                      F1: {m.f1Estimate.toFixed(3)}
                    </Text>
                  ) : null}
                  {!m.isApplied ? (
                    <>
                      {m.version > activeAppliedVer ? (
                        <Button
                          size="compact-xs"
                          variant="light"
                          data-testid={`apply-stage2-model-v${m.version}-btn`}
                          disabled={actionBusy}
                          leftSection={<Check size={12} />}
                          onClick={() => onApply(m.version)}
                        >
                          Apply
                        </Button>
                      ) : (
                        <Button
                          size="compact-xs"
                          variant="subtle"
                          disabled={actionBusy}
                          leftSection={<RotateCcw size={12} />}
                          onClick={() => onRollback(m.version)}
                        >
                          Rollback
                        </Button>
                      )}
                      <Button
                        size="compact-xs"
                        variant="subtle"
                        color="red"
                        disabled={actionBusy}
                        leftSection={<Trash2 size={12} />}
                        onClick={() => onDelete(m.version)}
                      >
                        Delete
                      </Button>
                    </>
                  ) : null}
                </Group>
              </Group>
            </Card>
          ))}
        </Stack>
      ) : (
        <Text size="xs" c="dimmed" ta="center" py="sm">
          No model versions recorded yet. Train a new version to establish linkage parameters.
        </Text>
      )}
    </>
  );
}
