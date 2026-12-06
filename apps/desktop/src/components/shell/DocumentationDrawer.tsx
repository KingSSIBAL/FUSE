import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ActionIcon, Button, Drawer, Tabs, TextInput } from '@mantine/core';
import { BookOpen, Compass, Database, Info, Layers, Search, SearchX, X } from 'lucide-react';
import { copyToClipboard } from '@/lib/clipboard';
import { GLOSSARY_ENTRIES, normalizeGlossaryKey } from '@/lib/glossaryData';
import { showToast } from '@/lib/toast';
import { useUIStore, type DocsModalPayload, type PipelineStage } from '@/state/useUIStore';
import { OVERLAY_SHADOW } from '@/theme';
import { DocsGlossaryPanel, DocsQuickstartPanel, DocsSqlPanel, DocsStagesPanel } from './DocsSections';
import {
  QUICKSTART_STEPS,
  SQL_VIEW_CATALOG,
  STAGE_GUIDE_ITEMS,
  STALENESS_MATRIX,
  TROUBLESHOOTING_TOPICS,
} from './documentationContent';

type DocsTab = 'quickstart' | 'stages' | 'glossary' | 'sql';

export interface DocumentationDrawerProps {
  opened?: boolean | undefined;
  onClose?: (() => void) | undefined;
}

const VALID_TABS: readonly DocsTab[] = ['quickstart', 'stages', 'glossary', 'sql'];
const VALID_STAGES: readonly PipelineStage[] = ['projects', 'ingest', 'matching', 'review', 'outputs'];

function parseDocsPayload(raw: unknown): DocsModalPayload {
  if (!raw || typeof raw !== 'object') return {};
  const rec = raw as Record<string, unknown>;
  const tab = typeof rec.tab === 'string' && VALID_TABS.includes(rec.tab as DocsTab) ? (rec.tab as DocsTab) : undefined;
  const stage =
    typeof rec.stage === 'string' && VALID_STAGES.includes(rec.stage as PipelineStage)
      ? (rec.stage as PipelineStage)
      : undefined;
  const term = typeof rec.term === 'string' && rec.term.trim() ? normalizeGlossaryKey(rec.term) : undefined;
  return { tab, stage, term };
}

function matchesQuery(q: string, parts: ReadonlyArray<string | undefined>): boolean {
  if (!q) return true;
  return parts.some((part) => part !== undefined && part.toLowerCase().includes(q));
}

export function DocumentationDrawer({ opened, onClose }: DocumentationDrawerProps = {}): React.JSX.Element | null {
  const storeOpen = useUIStore((s) => s.activeModal === 'docs');
  const modalPayload = useUIStore((s) => s.modalPayload);
  const activeStage = useUIStore((s) => s.activeStage);
  const selectedProject = useUIStore((s) => s.selectedProject);
  const isStageUnlocked = useUIStore((s) => s.isStageUnlocked);
  const setActiveStage = useUIStore((s) => s.setActiveStage);
  const openModal = useUIStore((s) => s.openModal);
  const closeModal = useUIStore((s) => s.closeModal);

  const isOpen = opened ?? storeOpen;
  const handleClose = onClose ?? closeModal;
  const payload = useMemo(() => parseDocsPayload(modalPayload), [modalPayload]);

  const [activeTab, setActiveTab] = useState<DocsTab>(
    () => payload.tab ?? (payload.term ? 'glossary' : payload.stage ? 'stages' : 'quickstart'),
  );
  const [searchQuery, setSearchQuery] = useState('');
  const [copiedViewId, setCopiedViewId] = useState<string | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const bodyRef = useRef<HTMLDivElement>(null);

  useEffect(
    () => () => {
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    },
    [],
  );

  useEffect(() => {
    if (!isOpen) return;
    const nextTab: DocsTab = payload.tab ?? (payload.term ? 'glossary' : payload.stage ? 'stages' : 'quickstart');
    setActiveTab(nextTab);
    if (payload.term) setSearchQuery('');
  }, [isOpen, payload.tab, payload.stage, payload.term]);

  const normalizedQuery = searchQuery.trim().toLowerCase();
  const highlightedStage: PipelineStage = payload.stage ?? activeStage;
  const highlightedTerm = payload.term;

  const filteredQuickstart = useMemo(
    () =>
      QUICKSTART_STEPS.filter((s) => matchesQuery(normalizedQuery, [s.title, s.summary, s.shortcut, ...s.highlights])),
    [normalizedQuery],
  );
  const filteredStages = useMemo(
    () =>
      STAGE_GUIDE_ITEMS.filter((s) =>
        matchesQuery(normalizedQuery, [s.title, s.shortcut, s.workflow, s.whatGoodLooksLike, s.commonPitfalls]),
      ),
    [normalizedQuery],
  );
  const filteredGlossary = useMemo(
    () =>
      GLOSSARY_ENTRIES.filter((g) =>
        matchesQuery(normalizedQuery, [g.key, g.title, g.category, g.definition, g.detail, g.goodLooksLike]),
      ),
    [normalizedQuery],
  );
  const filteredViews = useMemo(
    () =>
      SQL_VIEW_CATALOG.filter((v) => matchesQuery(normalizedQuery, [v.pattern, v.storage, v.description, v.sampleSql])),
    [normalizedQuery],
  );
  const filteredStaleness = useMemo(
    () => STALENESS_MATRIX.filter((r) => matchesQuery(normalizedQuery, [r.change, r.markedStale, r.resolution])),
    [normalizedQuery],
  );
  const filteredTroubleshooting = useMemo(
    () => TROUBLESHOOTING_TOPICS.filter((t) => matchesQuery(normalizedQuery, [t.title, t.summary, ...t.bullets])),
    [normalizedQuery],
  );

  const sqlSectionCount = filteredViews.length + filteredStaleness.length + filteredTroubleshooting.length;
  const tabCounts: Record<DocsTab, number> = {
    quickstart: filteredQuickstart.length,
    stages: filteredStages.length,
    glossary: filteredGlossary.length,
    sql: sqlSectionCount,
  };
  const totalMatches = tabCounts.quickstart + tabCounts.stages + tabCounts.glossary + tabCounts.sql;
  const effectiveTab: DocsTab =
    normalizedQuery && tabCounts[activeTab] === 0 && totalMatches > 0
      ? (VALID_TABS.find((t) => tabCounts[t] > 0) ?? activeTab)
      : activeTab;

  useEffect(() => {
    if (!isOpen || effectiveTab !== 'glossary' || !highlightedTerm) return;
    const el = bodyRef.current?.querySelector<HTMLElement>(`[data-glossary-term="${highlightedTerm}"]`);
    el?.scrollIntoView?.({ block: 'nearest' });
  }, [isOpen, effectiveTab, highlightedTerm]);

  const handleCopySql = (viewId: string, sql: string): void => {
    void copyToClipboard(sql).then((ok) => {
      if (ok) {
        setCopiedViewId(viewId);
        showToast.success('Sample SQL query copied to clipboard');
        if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
        copyTimerRef.current = setTimeout(() => setCopiedViewId(null), 2000);
      } else {
        showToast.error('Failed to copy SQL query to clipboard');
      }
    });
  };

  const handleJumpStage = (stage: PipelineStage): void => {
    if (setActiveStage(stage)) handleClose();
  };

  if (!isOpen) return null;

  return (
    <Drawer.Root
      opened={isOpen}
      onClose={handleClose}
      position="right"
      size="xl"
      trapFocus
      withinPortal={false}
      transitionProps={{ duration: 150, exitDuration: 0, timingFunction: 'ease-out' }}
    >
      <Drawer.Overlay />
      <Drawer.Content
        aria-label="Documentation & Splink glossary"
        style={{
          boxShadow: OVERLAY_SHADOW,
          backgroundColor: 'rgb(var(--card))',
          borderLeft: '1px solid rgb(var(--border))',
          display: 'flex',
          flexDirection: 'column',
        }}
      >
        <Drawer.Body style={{ padding: 0, height: '100%', display: 'flex', flexDirection: 'column' }}>
          <div
            role="region"
            aria-label="Offline documentation and glossary"
            className="flex flex-col h-full overflow-hidden bg-card text-foreground"
          >
            <div className="px-5 py-3.5 flex items-center justify-between gap-3 border-b border-border bg-card shrink-0">
              <div className="flex items-center gap-2.5 min-w-0">
                <div className="p-1.5 rounded-lg bg-primary-tint text-primary border border-primary/30 shrink-0">
                  <BookOpen className="w-4 h-4" strokeWidth={1.5} aria-hidden="true" />
                </div>
                <div className="min-w-0">
                  <h2 className="text-sm font-semibold text-foreground truncate">Documentation &amp; Splink glossary</h2>
                  <p className="text-xs text-muted-foreground truncate">
                    Offline reference for guided stages, Fellegi-Sunter weights, and DuckDB views
                  </p>
                </div>
              </div>
              <ActionIcon variant="subtle" size="sm" onClick={handleClose} aria-label="Close documentation drawer">
                <X className="w-4 h-4" strokeWidth={1.5} />
              </ActionIcon>
            </div>
            <div className="px-5 py-3 border-b border-border bg-muted/40 shrink-0">
              <TextInput
                aria-label="Search documentation and glossary"
                placeholder="Filter stage guides, Splink terms, and DuckDB SQL views..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.currentTarget.value)}
                leftSection={<Search className="w-4 h-4 text-muted-foreground" strokeWidth={1.5} />}
                rightSection={
                  searchQuery ? (
                    <ActionIcon
                      variant="subtle"
                      size="xs"
                      onClick={() => setSearchQuery('')}
                      aria-label="Clear documentation search"
                    >
                      <X className="w-3.5 h-3.5" strokeWidth={1.5} />
                    </ActionIcon>
                  ) : null
                }
              />
            </div>
            {totalMatches === 0 ? (
              <div className="flex-1 flex flex-col items-center justify-center p-8 text-center space-y-3">
                <div className="p-2.5 rounded-full bg-muted border border-border text-muted-foreground">
                  <SearchX className="w-5 h-5" strokeWidth={1.5} aria-hidden="true" />
                </div>
                <p className="text-sm text-foreground font-medium">
                  No guides, glossary terms, or SQL views match &ldquo;{searchQuery.trim()}&rdquo;.
                </p>
                <Button variant="default" size="xs" onClick={() => setSearchQuery('')}>
                  Clear search filter
                </Button>
              </div>
            ) : (
              <Tabs
                value={effectiveTab}
                onChange={(val) => {
                  if (val && VALID_TABS.includes(val as DocsTab)) setActiveTab(val as DocsTab);
                }}
                className="flex-1 flex flex-col overflow-hidden"
              >
                <Tabs.List className="px-5 pt-2 bg-card border-b border-border shrink-0">
                  <Tabs.Tab value="quickstart" leftSection={<Compass className="w-3.5 h-3.5" strokeWidth={1.5} />}>
                    <span className="text-xs font-medium">Quickstart</span>
                    {normalizedQuery && (
                      <span className="ml-1.5 font-mono text-xs text-muted-foreground tabular-nums">
                        ({tabCounts.quickstart})
                      </span>
                    )}
                  </Tabs.Tab>
                  <Tabs.Tab value="stages" leftSection={<Layers className="w-3.5 h-3.5" strokeWidth={1.5} />}>
                    <span className="text-xs font-medium">Stage guides</span>
                    {normalizedQuery && (
                      <span className="ml-1.5 font-mono text-xs text-muted-foreground tabular-nums">
                        ({tabCounts.stages})
                      </span>
                    )}
                  </Tabs.Tab>
                  <Tabs.Tab value="glossary" leftSection={<BookOpen className="w-3.5 h-3.5" strokeWidth={1.5} />}>
                    <span className="text-xs font-medium">Splink glossary</span>
                    <span className="ml-1.5 font-mono text-xs text-muted-foreground tabular-nums">
                      ({tabCounts.glossary})
                    </span>
                  </Tabs.Tab>
                  <Tabs.Tab value="sql" leftSection={<Database className="w-3.5 h-3.5" strokeWidth={1.5} />}>
                    <span className="text-xs font-medium">SQL &amp; troubleshooting</span>
                    {normalizedQuery && (
                      <span className="ml-1.5 font-mono text-xs text-muted-foreground tabular-nums">
                        ({tabCounts.sql})
                      </span>
                    )}
                  </Tabs.Tab>
                </Tabs.List>
                <div ref={bodyRef} className="flex-1 overflow-y-auto p-5 scroll-pb-12">
                  <DocsQuickstartPanel
                    items={filteredQuickstart}
                    isStageUnlocked={isStageUnlocked}
                    onJumpStage={handleJumpStage}
                  />
                  <DocsStagesPanel
                    items={filteredStages}
                    highlightedStage={highlightedStage}
                    activeStage={activeStage}
                    isStageUnlocked={isStageUnlocked}
                    onJumpStage={handleJumpStage}
                  />
                  <DocsGlossaryPanel items={filteredGlossary} highlightedTerm={highlightedTerm} />
                  <DocsSqlPanel
                    views={filteredViews}
                    staleness={filteredStaleness}
                    troubleshooting={filteredTroubleshooting}
                    selectedProject={selectedProject}
                    copiedViewId={copiedViewId}
                    onOpenSqlConsole={() => openModal('sql_console')}
                    onCopySql={handleCopySql}
                  />
                </div>
              </Tabs>
            )}
            <div className="px-5 py-3 border-t border-border bg-card flex items-center justify-between gap-2 shrink-0">
              <Button
                variant="subtle"
                size="xs"
                leftSection={<Info className="w-3.5 h-3.5" strokeWidth={1.5} />}
                onClick={() => openModal('about')}
              >
                About FUSE
              </Button>
              <Button variant="default" size="xs" onClick={handleClose}>
                Close
              </Button>
            </div>
          </div>
        </Drawer.Body>
      </Drawer.Content>
    </Drawer.Root>
  );
}

export default function LazyDocumentationDrawerEntry(props: DocumentationDrawerProps): React.JSX.Element | null {
  return <DocumentationDrawer {...props} />;
}
