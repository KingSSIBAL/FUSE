import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ActionIcon, Badge, Button, Group, Loader, Stack, Text, TextInput } from '@mantine/core';
import { Plus, RotateCcw, Search, Trash2 } from 'lucide-react';
import { unwrap } from '@/api/client';
import {
  createSynonymApiV1LibrariesSynonymsPost,
  deleteSynonymApiV1LibrariesSynonymsSynonymIdDelete,
  listSynonymsApiV1LibrariesSynonymsGet,
} from '@/api/generated/endpoints';
import type { SynonymEntry } from '@/api/generated/model';
import { useEngine } from '@/context/EngineContext';
import { useProjectGuard } from '@/hooks/useProjectGuard';
import { markDownstreamStale } from '@/lib/columnUtils';
import { showToast } from '@/lib/toast';

export interface InlineLibraryPanelProps {
  category: string;
  expanded?: boolean | undefined;
  onLibraryChange?: (() => void) | undefined;
}

export function InlineLibraryPanel({
  category,
  expanded = true,
  onLibraryChange,
}: InlineLibraryPanelProps): React.JSX.Element | null {
  const { client } = useEngine();
  const [entries, setEntries] = useState<SynonymEntry[]>([]);
  const [total, setTotal] = useState(0);
  const [query, setQuery] = useState('');
  const [debouncedQuery, setDebouncedQuery] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isMutating, setIsMutating] = useState(false);
  const [rawInput, setRawInput] = useState('');
  const [canonicalInput, setCanonicalInput] = useState('');
  const reqSeqRef = useRef(0);
  const mutatingRef = useRef(false);
  const categoryRef = useRef(category);
  categoryRef.current = category;

  const { selectedProject, captureGuard } = useProjectGuard(() => {
    reqSeqRef.current += 1;
    mutatingRef.current = false;
    setEntries([]);
    setTotal(0);
    setQuery('');
    setDebouncedQuery('');
    setRawInput('');
    setCanonicalInput('');
    setIsLoading(false);
    setIsMutating(false);
  });

  useEffect(() => {
    const trimmed = query.trim();
    if (!trimmed) {
      setDebouncedQuery('');
      return;
    }
    const timer = setTimeout(() => setDebouncedQuery(trimmed), 150);
    return () => clearTimeout(timer);
  }, [query]);

  const loadEntries = useCallback(
    async (signal?: AbortSignal) => {
      if (!client || !expanded) return;
      const reqCategory = category;
      const seq = ++reqSeqRef.current;
      const isStale = captureGuard();
      const isInvalid = (): boolean =>
        Boolean(signal?.aborted) || seq !== reqSeqRef.current || isStale() || categoryRef.current !== reqCategory;
      setIsLoading(true);
      try {
        const res = unwrap(
          await listSynonymsApiV1LibrariesSynonymsGet(
            {
              category: reqCategory,
              limit: 100,
              ...(debouncedQuery ? { query: debouncedQuery } : {}),
            },
            { client, ...(signal ? { signal } : {}) },
          ),
        );
        if (isInvalid()) return;
        const items = Array.isArray(res?.items) ? res.items : [];
        setEntries(items);
        setTotal(typeof res?.total === 'number' ? res.total : items.length);
      } catch (err: unknown) {
        if (!isInvalid() && !(err instanceof DOMException && err.name === 'AbortError')) {
          showToast.problem('Failed to load synonym library', err);
        }
      } finally {
        if (!isInvalid()) {
          setIsLoading(false);
        }
      }
    },
    [client, expanded, category, debouncedQuery, captureGuard],
  );

  useEffect(() => {
    if (!expanded || !client) return;
    const controller = new AbortController();
    void loadEntries(controller.signal);
    return () => controller.abort();
  }, [expanded, client, loadEntries, selectedProject]);

  if (!expanded) return null;

  const afterMutation = async (
    message: string,
    isStale: () => boolean,
    reqCategory: string,
  ): Promise<void> => {
    markDownstreamStale('normalize', 'Synonym overrides modified');
    if (isStale()) return;
    if (categoryRef.current === reqCategory) {
      await loadEntries();
    }
    if (isStale()) return;
    onLibraryChange?.();
    showToast.success(message);
  };

  const handleAdd = async (): Promise<void> => {
    if (mutatingRef.current || !client) return;
    const term = rawInput.trim().toLowerCase();
    const canonical = canonicalInput.trim();
    if (!term || !canonical) {
      showToast.error('Please enter both raw term and canonical replacement.');
      return;
    }
    const reqCategory = category;
    const isStale = captureGuard();
    mutatingRef.current = true;
    setIsMutating(true);
    try {
      unwrap(
        await createSynonymApiV1LibrariesSynonymsPost(
          { category: reqCategory, term, canonical, variants: [term], scope: 'project' },
          { client },
        ),
      );
      if (isStale()) return;
      setRawInput('');
      setCanonicalInput('');
      await afterMutation(`Added override "${term}" → "${canonical}".`, isStale, reqCategory);
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to add synonym override', err);
    } finally {
      if (!isStale()) {
        mutatingRef.current = false;
        setIsMutating(false);
      }
    }
  };

  const handleRemoveSeed = async (entry: SynonymEntry): Promise<void> => {
    if (mutatingRef.current || !client) return;
    const reqCategory = category;
    const isStale = captureGuard();
    mutatingRef.current = true;
    setIsMutating(true);
    try {
      unwrap(
        await createSynonymApiV1LibrariesSynonymsPost(
          { category: reqCategory, term: entry.term, canonical: entry.term, variants: [entry.term], scope: 'project' },
          { client },
        ),
      );
      if (isStale()) return;
      await afterMutation(`Removed seed "${entry.term}" for this project.`, isStale, reqCategory);
    } catch (err: unknown) {
      if (!isStale()) showToast.problem('Failed to remove global seed', err);
    } finally {
      if (!isStale()) {
        mutatingRef.current = false;
        setIsMutating(false);
      }
    }
  };

  const handleDeleteEntry = async (entry: SynonymEntry, mode: 'delete' | 'restore'): Promise<void> => {
    if (mutatingRef.current || !client) return;
    const reqCategory = category;
    const isStale = captureGuard();
    mutatingRef.current = true;
    setIsMutating(true);
    try {
      await deleteSynonymApiV1LibrariesSynonymsSynonymIdDelete(entry.id, { client });
      if (isStale()) return;
      await afterMutation(
        mode === 'restore'
          ? `Restored global seed "${entry.term}".`
          : `Deleted project override "${entry.term}".`,
        isStale,
        reqCategory,
      );
    } catch (err: unknown) {
      if (!isStale()) {
        showToast.problem(
          mode === 'restore' ? 'Failed to restore global seed' : 'Failed to delete project override',
          err,
        );
      }
    } finally {
      if (!isStale()) {
        mutatingRef.current = false;
        setIsMutating(false);
      }
    }
  };

  const handleAddKeyDown = (e: React.KeyboardEvent<HTMLInputElement>): void => {
    if (e.key === 'Enter') {
      e.preventDefault();
      e.stopPropagation();
      void handleAdd();
    }
  };

  return (
    <Stack
      role="region"
      gap="xs"
      mt={4}
      p="xs"
      className="rounded-md border border-border bg-muted/30"
      aria-label={`Synonym library editor for ${category}`}
    >
      <Group justify="space-between" gap="xs" wrap="wrap">
        <Group gap={6}>
          <Text size="xs" fw={600}>
            {category}
          </Text>
          <Badge size="xs" variant="outline">
            {total}
          </Badge>
        </Group>
        <TextInput
          size="xs"
          value={query}
          onChange={(e) => setQuery(e.currentTarget.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              e.stopPropagation();
            }
          }}
          placeholder="Search terms..."
          aria-label="Search synonym entries"
          leftSection={<Search className="w-3.5 h-3.5" aria-hidden="true" />}
          className="w-48"
        />
      </Group>

      <Group gap="xs" wrap="wrap">
        <TextInput
          size="xs"
          value={rawInput}
          onChange={(e) => setRawInput(e.currentTarget.value)}
          onKeyDown={handleAddKeyDown}
          placeholder="Raw"
          aria-label="Raw synonym term"
          className="w-32 font-mono"
        />
        <TextInput
          size="xs"
          value={canonicalInput}
          onChange={(e) => setCanonicalInput(e.currentTarget.value)}
          onKeyDown={handleAddKeyDown}
          placeholder="Canonical"
          aria-label="Canonical synonym term"
          className="w-36"
        />
        <Button
          size="compact-xs"
          loading={isMutating}
          leftSection={<Plus className="w-3.5 h-3.5" aria-hidden="true" />}
          onClick={() => void handleAdd()}
        >
          Add
        </Button>
      </Group>

      {isLoading && entries.length === 0 ? (
        <Group gap="xs" py="xs">
          <Loader size="xs" />
          <Text size="xs" c="dimmed">
            Loading synonym entries...
          </Text>
        </Group>
      ) : entries.length > 0 ? (
        <>
          <Stack gap={4} className="max-h-48 overflow-y-auto pr-1" role="list" aria-label="Synonym entries">
            {entries.map((entry) => {
              const isProject = entry.scope === 'project';
              const isSuppressed = isProject && entry.term.toLowerCase() === entry.canonical.toLowerCase();
              return (
                <Group
                  key={entry.id}
                  role="listitem"
                  justify="space-between"
                  gap="xs"
                  px="xs"
                  py={4}
                  className="rounded border border-border bg-card"
                >
                  <Group gap="xs" wrap="nowrap" className="min-w-0">
                    {isSuppressed ? (
                      <span className="text-xs font-mono line-through text-muted-foreground truncate">
                        {entry.term}
                      </span>
                    ) : (
                      <>
                        <span className="text-xs font-mono font-semibold truncate">{entry.term}</span>
                        <span className="text-xs text-muted-foreground" aria-hidden="true">
                          →
                        </span>
                        <span className="text-xs truncate">{entry.canonical}</span>
                      </>
                    )}
                  </Group>
                  <Group gap={6} wrap="nowrap">
                    {isSuppressed ? (
                      <>
                        <Badge size="xs" color="gray" variant="light">
                          Removed
                        </Badge>
                        <Button
                          size="compact-xs"
                          variant="subtle"
                          disabled={isMutating}
                          leftSection={<RotateCcw className="w-3 h-3" aria-hidden="true" />}
                          aria-label={`Restore ${entry.term}`}
                          onClick={() => void handleDeleteEntry(entry, 'restore')}
                        >
                          Restore
                        </Button>
                      </>
                    ) : isProject ? (
                      <>
                        <Badge size="xs" color="blue" variant="light">
                          Project
                        </Badge>
                        <ActionIcon
                          variant="subtle"
                          color="red"
                          size="sm"
                          disabled={isMutating}
                          aria-label={`Delete ${entry.term}`}
                          onClick={() => void handleDeleteEntry(entry, 'delete')}
                        >
                          <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                        </ActionIcon>
                      </>
                    ) : (
                      <>
                        <Badge size="xs" color="gray" variant="outline">
                          Seed
                        </Badge>
                        <Button
                          size="compact-xs"
                          variant="subtle"
                          color="gray"
                          disabled={isMutating}
                          aria-label={`Remove ${entry.term}`}
                          onClick={() => void handleRemoveSeed(entry)}
                        >
                          Remove
                        </Button>
                      </>
                    )}
                  </Group>
                </Group>
              );
            })}
          </Stack>
          {total > entries.length && (
            <Text size="xs" c="dimmed">
              Showing {entries.length} of {total} — use search to filter
            </Text>
          )}
        </>
      ) : (
        <Text size="xs" c="dimmed" py="xs">
          No synonym entries found for {category}.
        </Text>
      )}
    </Stack>
  );
}
