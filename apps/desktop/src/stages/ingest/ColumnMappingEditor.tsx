import React, { useEffect, useRef } from 'react';
import { Alert, Badge, Button, Card, Group, NativeSelect, Stack, Text, TextInput, Title } from '@mantine/core';
import { Check, Link2, Save, Unlink } from 'lucide-react';
import { useEngine } from '@/context/EngineContext';
import { useColumnMappings } from './useColumnMappings';

export function ColumnMappingEditor(): React.JSX.Element {
  const { client } = useEngine();
  const {
    mappings, duplicateRCols, sourceNames, secondarySources, selectRightSource,
    availableRCols, isSaving, isSingleSource, toggleMapped, updateMappingRCol,
    updateCanonicalName, handleSaveMappings,
  } = useColumnMappings(client);
  const saveRef = useRef(handleSaveMappings);
  saveRef.current = handleSaveMappings;
  useEffect(() => {
    const fn = (e: Event) => { e.preventDefault(); void saveRef.current(); };
    window.addEventListener('fuse:save-active', fn);
    return () => window.removeEventListener('fuse:save-active', fn);
  }, []);

  return (
    <Card withBorder padding="sm" radius="md">
      <Group justify="space-between" pb="sm" mb="sm" className="border-b border-border">
        <div>
          <Group gap="xs">
            <Link2 className="w-4 h-4 text-primary" /><Title order={2} fz={18} lh="28px" fw={600}>Cross-Source Column Alignment</Title>
            {sourceNames.left && sourceNames.right && (secondarySources.length > 1
              ? <Group gap={6}><Badge variant="outline" size="xs">{sourceNames.left} (anchor)</Badge><span className="text-xs text-muted-foreground">↔</span><NativeSelect size="xs" aria-label="Select secondary source to align" value={sourceNames.right} data={secondarySources} onChange={(e) => selectRightSource(e.currentTarget.value)} /></Group>
              : <Badge variant="outline" size="xs">{sourceNames.left} ↔ {sourceNames.right}</Badge>)}
          </Group>
          <Text size="xs" c="dimmed" mt={2}>Align attributes across sources against your primary anchor table.</Text>
        </div>
        <Button size="xs" data-testid="save-column-mappings-btn" leftSection={<Save className="w-3.5 h-3.5" />} loading={isSaving} disabled={isSingleSource || mappings.length === 0 || duplicateRCols.length > 0} onClick={() => void handleSaveMappings()}>Save Mappings</Button>
      </Group>
      {duplicateRCols.length > 0 && <Alert color="red" role="alert" mb="sm">Duplicate target column selection ({duplicateRCols.join(', ')}). Map each secondary column at most once before saving.</Alert>}
      {mappings.length > 0 ? (
        <Stack gap="xs">{mappings.map((m, idx) => {
          const opts = [{ value: '', label: '-- Unmapped --' }, ...(m.sourceRCol && !availableRCols.includes(m.sourceRCol) ? [{ value: m.sourceRCol, label: `${m.sourceRCol} (unlisted)` }] : []), ...availableRCols.map((c) => ({ value: c, label: c }))];
          return (
            <div key={m.id} data-testid="column-mapping-row" className={`p-2 rounded-lg border border-border flex items-center justify-between gap-2 ${m.isMapped ? 'bg-card' : 'bg-muted/40 opacity-60'}`}>
              <Group gap="xs" wrap="wrap">
                <span className="text-xs font-mono text-muted-foreground w-5">{idx + 1}.</span><span className="text-xs font-mono bg-card px-2 py-0.5 rounded border border-border">{m.sourceLCol}</span><Link2 className="w-3.5 h-3.5 text-muted-foreground" />
                {availableRCols.length > 0 ? <NativeSelect size="xs" aria-label={`Target column for ${m.sourceLCol}`} value={m.sourceRCol} data={opts} onChange={(e) => updateMappingRCol(m.id, e.currentTarget.value)} /> : <span className="text-xs font-mono bg-card px-2 py-0.5 rounded border border-border">{m.sourceRCol || '—'}</span>}
                <span className="text-xs text-muted-foreground">as</span>
                <TextInput size="xs" aria-label={`Canonical column name for ${m.sourceLCol}`} value={m.canonicalName} onChange={(e) => updateCanonicalName(m.id, e.currentTarget.value)} placeholder={m.sourceLCol} className="w-36 font-mono" />
                <Badge size="xs" variant="light">{m.semanticType}</Badge>
              </Group>
              <Group gap={4} wrap="nowrap">
                <Button size="compact-xs" data-testid="toggle-mapped-btn" variant={m.isMapped ? 'default' : 'subtle'} disabled={!m.sourceLCol || !m.sourceRCol} leftSection={m.isMapped ? <Check className="w-3 h-3 text-primary" /> : <Unlink className="w-3 h-3" />} onClick={() => toggleMapped(m.id)}>{m.isMapped ? 'Linked' : 'Ignored'}</Button>
              </Group>
            </div>
          );
        })}</Stack>
      ) : <div className="p-8 text-center rounded-lg bg-muted/40 border border-border text-xs text-muted-foreground">No column mappings configured. Ingest at least two sources to align columns.</div>}
    </Card>
  );
}
