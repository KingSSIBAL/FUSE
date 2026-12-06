import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { Badge, Card, Group, Progress, SimpleGrid, Stack, Text } from '@mantine/core';
import { Activity, CheckCircle2, Cpu, FolderGit2, HardDrive } from 'lucide-react';
import { unwrap } from '@/api/client';
import {
  getProjectStatusApiV1ProjectsStatusGet,
  healthCheckApiV1HealthGet,
  systemInfoApiV1SystemInfoGet,
} from '@/api/generated/endpoints';
import { queryKeys } from '@/api/queryKeys';
import { useEngine } from '@/context/EngineContext';
import { formatBytes } from '@/lib/format';

const Meter = ({
  label,
  value,
  text,
  warn = false,
}: {
  label: string;
  value: number;
  text: string;
  warn?: boolean;
}) => (
  <Progress
    aria-label={label}
    aria-valuenow={value}
    aria-valuemin={0}
    aria-valuemax={100}
    aria-valuetext={text}
    value={value}
    size="sm"
    color={warn ? 'orange' : 'teal'}
  />
);

export function SystemGovernorCards(): React.JSX.Element {
  const { endpoint, status, client } = useEngine();
  const ready = status === 'online' && Boolean(client);
  const { data: health, isFetching } = useQuery({
    queryKey: queryKeys.system.health(),
    queryFn: async ({ signal }) =>
      unwrap(await healthCheckApiV1HealthGet({ client: client ?? undefined, skipAuth: true, signal })),
    enabled: ready,
    refetchInterval: 10000,
  });
  const { data: sys } = useQuery({
    queryKey: queryKeys.system.info(),
    queryFn: async ({ signal }) => unwrap(await systemInfoApiV1SystemInfoGet({ client: client ?? undefined, signal })),
    enabled: ready,
    refetchInterval: 15000,
  });
  const { data: proj } = useQuery({
    queryKey: queryKeys.projects.status(),
    queryFn: async ({ signal }) =>
      unwrap(await getProjectStatusApiV1ProjectsStatusGet({ client: client ?? undefined, signal })),
    enabled: ready,
    retry: false,
    refetchInterval: 15000,
  });

  const ramUsed =
    typeof sys?.ram_total_bytes === 'number' && typeof sys?.ram_available_bytes === 'number'
      ? Math.max(0, sys.ram_total_bytes - sys.ram_available_bytes)
      : 0;
  const ramPct = sys?.ram_total_bytes ? Math.min(100, Math.round((ramUsed / sys.ram_total_bytes) * 100)) : 0;
  const dbUsed = sys?.duckdb_memory_usage_bytes ?? 0;
  const dbLimit = sys?.duckdb_memory_limit_bytes ?? 0;
  const dbPct = dbLimit > 0 ? Math.min(100, Math.round((dbUsed / dbLimit) * 100)) : 0;
  const diskFree =
    proj?.is_open !== false && typeof proj?.disk_free_bytes === 'number'
      ? proj.disk_free_bytes
      : typeof sys?.disk_free_bytes === 'number'
        ? sys.disk_free_bytes
        : null;
  const diskBytes = diskFree ?? 0;
  const totalDiskBytes =
    typeof proj?.disk_total_bytes === 'number' && proj.disk_total_bytes > 0 ? proj.disk_total_bytes : 50 * 1024 ** 3;
  const diskPct = totalDiskBytes > 0 ? Math.min(100, Math.max(0, Math.round((diskBytes / totalDiskBytes) * 100))) : 0;
  const lowDisk = diskFree !== null && diskFree < 2 * 1024 ** 3;

  return (
    <SimpleGrid cols={{ base: 1, md: 2, lg: 4 }} spacing="md">
      <Card withBorder padding="sm" radius="md">
        <Group justify="space-between" mb="xs">
          <Group gap={6}>
            <HardDrive className="w-4 h-4 text-primary" />
            <Text size="xs" fw={600}>
              Memory governor
            </Text>
          </Group>
          <Badge size="xs" color={sys?.is_low_memory ? 'orange' : 'teal'} variant="light">
            {sys?.is_low_memory ? 'Low RAM' : 'Optimal'}
          </Badge>
        </Group>
        <Stack gap="xs">
          <div>
            <Group justify="space-between" mb={4}>
              <Text size="xs" c="dimmed">
                Physical RAM used
              </Text>
              <Text size="xs" className="font-mono tabular-nums">
                {ramPct}%
              </Text>
            </Group>
            <Meter
              label="Physical RAM utilization"
              value={ramPct}
              text={`${String(ramPct)}% (${formatBytes(ramUsed)} of ${formatBytes(sys?.ram_total_bytes)})`}
              warn={Boolean(sys?.is_low_memory)}
            />
          </div>
          <div>
            <Group justify="space-between" mb={4}>
              <Text size="xs" c="dimmed">
                DuckDB memory clamp
              </Text>
              <Text size="xs" fw={600} className="font-mono tabular-nums">
                {formatBytes(dbLimit)}
              </Text>
            </Group>
            <Meter
              label="DuckDB buffer pool allocation"
              value={dbPct}
              text={`${String(dbPct)}% (${formatBytes(dbUsed)} of ${formatBytes(dbLimit)})`}
            />
          </div>
        </Stack>
      </Card>
      <Card withBorder padding="sm" radius="md">
        <Group justify="space-between" mb="xs">
          <Group gap={6}>
            <FolderGit2 className="w-4 h-4 text-primary" />
            <Text size="xs" fw={600}>
              Temp &amp; storage governor
            </Text>
          </Group>
          <Badge size="xs" color={lowDisk ? 'orange' : 'teal'} variant="light">
            {lowDisk ? 'Low Disk' : 'Optimal'}
          </Badge>
        </Group>
        <Stack gap="xs">
          <Group justify="space-between">
            <Text size="xs" c="dimmed">
              Available disk space
            </Text>
            <Text size="xs" fw={600} className="font-mono tabular-nums">
              {diskFree !== null ? formatBytes(diskFree) : 'Measuring...'}
            </Text>
          </Group>
          <Meter
            label="Available disk storage space"
            value={diskPct}
            text={diskFree !== null ? `${formatBytes(diskFree)} free disk space` : 'Measuring free disk space'}
            warn={lowDisk}
          />
          <Group justify="space-between">
            <Text size="xs" c="dimmed">
              Spill guard: 2.0 GB
            </Text>
            <Text size="xs" c="dimmed" className="tabular-nums">
              Threads: {sys?.threads ?? 0}
            </Text>
          </Group>
        </Stack>
      </Card>
      <Card withBorder padding="sm" radius="md">
        <Group justify="space-between" mb="xs">
          <Group gap={6}>
            <Cpu className="w-4 h-4 text-primary" />
            <Text size="xs" fw={600}>
              Process supervisor
            </Text>
          </Group>
          <Badge size="xs" variant="light">
            Job Object
          </Badge>
        </Group>
        <Stack gap={4} className="text-xs">
          <Group justify="space-between">
            <Text size="xs" c="dimmed">
              Assigned port
            </Text>
            <Text size="xs" fw={600} className="font-mono tabular-nums">
              {endpoint?.port ?? 'N/A'}
            </Text>
          </Group>
          <Group justify="space-between">
            <Text size="xs" c="dimmed">
              Sidecar PID
            </Text>
            <Text size="xs" fw={600} className="font-mono tabular-nums">
              {endpoint?.pid ?? sys?.pid ?? 'N/A'}
            </Text>
          </Group>
          <Group justify="space-between">
            <Text size="xs" c="dimmed">
              Auth token
            </Text>
            <span className="inline-flex items-center gap-1 text-done font-medium">
              <CheckCircle2 className="w-3 h-3" />
              Bearer guarded
            </span>
          </Group>
        </Stack>
      </Card>
      <Card withBorder padding="sm" radius="md">
        <Group justify="space-between" mb="xs">
          <Group gap={6}>
            <Activity className="w-4 h-4 text-primary" />
            <Text size="xs" fw={600}>
              Engine health
            </Text>
          </Group>
          <Badge size="xs" color="teal" variant="light">
            {health?.status === 'ok' ? 'Healthy' : 'Pending'}
          </Badge>
        </Group>
        <Stack gap="xs">
          <Group gap="xs">
            <CheckCircle2 className="w-4 h-4 text-done shrink-0" />
            <div>
              <Text size="xs" fw={600}>
                FastAPI sidecar active
              </Text>
              <Text size="xs" c="dimmed">
                REST routers mounted
              </Text>
            </div>
          </Group>
          <Group justify="space-between">
            <Text size="xs" c="dimmed">
              Heartbeat: 10s
            </Text>
            <Text size="xs" c="dimmed">
              {isFetching ? 'Syncing...' : 'Synchronized'}
            </Text>
          </Group>
        </Stack>
      </Card>
    </SimpleGrid>
  );
}
