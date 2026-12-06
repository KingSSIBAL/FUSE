import React, { useEffect, useRef } from 'react';
import {
  ActionIcon,
  Badge,
  Button,
  Card,
  Group,
  NativeSelect,
  SegmentedControl,
  Stack,
  Text,
  TextInput,
} from '@mantine/core';
import {
  BookOpen,
  Building2,
  ChevronLeft,
  ChevronRight,
  Download,
  Globe,
  Plus,
  Search,
  Trash2,
  Upload,
} from 'lucide-react';
import { useEngine } from '@/context/EngineContext';
import { useUIStore } from '@/state/useUIStore';
import { DEFAULT_CATEGORIES, type SynonymEntry, useLibraries } from './useLibraries';

export type { SynonymEntry };

export function LibrariesEditor(): React.JSX.Element {
  const { client } = useEngine();
  const canonicalInputRef = useRef<HTMLInputElement>(null);
  const {
    entries,
    total,
    allTotal,
    debouncedQuery,
    tier,
    setTier,
    searchTerm,
    setSearchTerm,
    page,
    setPage,
    newRaw,
    setNewRaw,
    newCanonical,
    setNewCanonical,
    selectedCategory,
    setSelectedCategory,
    isAdding,
    isImporting,
    isExporting,
    handleAddOverride,
    handleImportCsv,
    handleExportCsv,
    handleDelete,
  } = useLibraries(client);
  const totalPages = Math.ceil(total / 100);
  const safePage = page >= totalPages && totalPages > 0 ? totalPages - 1 : page;
  const allCount = tier === 'all' && !debouncedQuery ? (allTotal ?? total) : allTotal;
  const categoryOptions = DEFAULT_CATEGORIES.includes(selectedCategory)
    ? DEFAULT_CATEGORIES
    : [selectedCategory, ...DEFAULT_CATEGORIES];

  const saveRef = useRef<() => void>(() => {});
  saveRef.current = () => {
    if (newRaw.trim() || newCanonical.trim()) {
      void handleAddOverride();
    }
  };
  useEffect(() => {
    const onSave = (e: Event) => {
      if (useUIStore.getState().activeModal !== null) return;
      e.preventDefault();
      saveRef.current();
    };
    window.addEventListener('fuse:save-active', onSave);
    return () => { window.removeEventListener('fuse:save-active', onSave); };
  }, []);

  const handlePrefillSeedOverride = (entry: SynonymEntry) => {
    setSelectedCategory(entry.domain || 'project_custom');
    setNewRaw(entry.rawTerm);
    setNewCanonical(entry.canonicalTerm);
    canonicalInputRef.current?.focus();
    canonicalInputRef.current?.select();
  };

  return (
    <Card withBorder padding="sm" radius="md">
      <Group justify="space-between" pb="sm" mb="sm" className="border-b border-border" wrap="wrap">
        <div>
          <Group gap="xs">
            <BookOpen className="w-4 h-4 text-primary" />
            <Text size="sm" fw={600}>
              Synonym &amp; Acronym Standardization Libraries
            </Text>
          </Group>
          <Text size="xs" c="dimmed">
            Global built-in seed dictionaries and project-specific custom overrides.
          </Text>
        </div>
        <SegmentedControl
          size="xs"
          value={tier}
          onChange={(v) => setTier(v as typeof tier)}
          data={[
            { value: 'all', label: allCount !== null ? `All (${String(allCount)})` : 'All' },
            { value: 'global', label: 'Global Seeds' },
            { value: 'project', label: 'Project Overrides' },
          ]}
        />
      </Group>
      <Stack gap="sm">
        <Group gap="xs" wrap="wrap">
          <TextInput
            size="xs"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.currentTarget.value)}
            placeholder="Search synonym terms or canonical replacements..."
            aria-label="Search synonyms"
            leftSection={<Search className="w-4 h-4" />}
            className="flex-1 min-w-[200px]"
          />
          <NativeSelect
            size="xs"
            aria-label="Synonym category"
            value={selectedCategory}
            data={categoryOptions}
            onChange={(e) => setSelectedCategory(e.currentTarget.value)}
          />
          <TextInput
            size="xs"
            value={newRaw}
            onChange={(e) => setNewRaw(e.currentTarget.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                void handleAddOverride();
              }
            }}
            placeholder="Raw (e.g. corp)"
            aria-label="Raw synonym variant"
            className="w-32"
          />
          <TextInput
            ref={canonicalInputRef}
            size="xs"
            value={newCanonical}
            onChange={(e) => setNewCanonical(e.currentTarget.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                void handleAddOverride();
              }
            }}
            placeholder="Canonical"
            aria-label="Canonical replacement term"
            className="w-36"
          />
          <Button
            size="xs"
            loading={isAdding}
            leftSection={<Plus className="w-3.5 h-3.5" />}
            onClick={() => void handleAddOverride()}
          >
            Add Override
          </Button>
          <Button
            size="xs"
            variant="default"
            data-testid="import-library-csv-btn"
            loading={isImporting}
            leftSection={<Upload className="w-3.5 h-3.5 text-primary" />}
            onClick={() => void handleImportCsv()}
          >
            Import CSV
          </Button>
          <Button
            size="xs"
            variant="default"
            data-testid="export-library-csv-btn"
            loading={isExporting}
            leftSection={<Download className="w-3.5 h-3.5 text-primary" />}
            onClick={() => void handleExportCsv()}
          >
            Export CSV
          </Button>
        </Group>
        {entries.length > 0 ? (
          <>
            <Stack
              gap={6}
              tabIndex={0}
              role="region"
              aria-label="Synonym entries"
              className="max-h-[440px] overflow-y-auto pr-1"
            >
              {entries.map((e) => (
                <Group key={e.id} justify="space-between" p="xs" className="rounded-lg border border-border bg-card">
                  <Group gap="xs">
                    <span className="text-xs font-mono font-semibold">{e.rawTerm}</span>
                    <span className="text-xs text-muted-foreground">→</span>
                    <Badge variant="light">{e.canonicalTerm}</Badge>
                    <Badge variant="outline" size="xs">
                      {e.domain}
                    </Badge>
                  </Group>
                  <Group gap="xs">
                    <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
                      {e.isProjectOverride ? (
                        <>
                          <Building2 className="w-3 h-3 text-primary" />
                          Project Override
                        </>
                      ) : (
                        <>
                          <Globe className="w-3 h-3" />
                          Global Seed
                        </>
                      )}
                    </span>
                    {e.isProjectOverride ? (
                      <ActionIcon
                        variant="subtle"
                        color="red"
                        size="sm"
                        aria-label={`Delete mapping ${e.rawTerm}`}
                        onClick={() => void handleDelete(e.id)}
                      >
                        <Trash2 className="w-3 h-3" />
                      </ActionIcon>
                    ) : (
                      <Button
                        size="compact-xs"
                        variant="subtle"
                        data-testid={`override-seed-${e.rawTerm}-btn`}
                        aria-label={`Override global seed ${e.rawTerm}`}
                        onClick={() => handlePrefillSeedOverride(e)}
                      >
                        Override
                      </Button>
                    )}
                  </Group>
                </Group>
              ))}
            </Stack>
            <Group justify="space-between" className="text-xs text-muted-foreground">
              <span>
                Page {safePage + 1} of {Math.max(1, totalPages)} ({total} entries)
              </span>
              <Group gap="xs">
                <Button
                  size="compact-xs"
                  variant="default"
                  disabled={safePage === 0}
                  leftSection={<ChevronLeft className="w-3.5 h-3.5" />}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                >
                  Previous
                </Button>
                <Button
                  size="compact-xs"
                  variant="default"
                  disabled={safePage >= totalPages - 1}
                  rightSection={<ChevronRight className="w-3.5 h-3.5" />}
                  onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                >
                  Next
                </Button>
              </Group>
            </Group>
          </>
        ) : (
          <div className="p-8 text-center rounded-lg bg-muted/40 border border-border text-xs text-muted-foreground">
            No standardization entries found for the selected tier.
          </div>
        )}
      </Stack>
    </Card>
  );
}
