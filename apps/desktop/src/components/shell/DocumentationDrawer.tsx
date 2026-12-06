import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ActionIcon, Badge, Button, Drawer, Tabs, TextInput } from '@mantine/core';
import {
  AlertTriangle,
  Archive,
  ArrowRight,
  BookOpen,
  Check,
  Compass,
  Copy,
  Database,
  HardDrive,
  Info,
  Layers,
  Search,
  SearchX,
  ShieldCheck,
  Terminal,
  X,
} from 'lucide-react';
import { copyToClipboard } from '@/lib/clipboard';
import { exportSupportBundle } from '@/lib/diagnosticsBundle';
import { GLOSSARY_ENTRIES, normalizeGlossaryKey } from '@/lib/glossaryData';
import { showToast } from '@/lib/toast';
import { useUIStore, type DocsModalPayload, type PipelineStage } from '@/state/useUIStore';
import { OVERLAY_SHADOW } from '@/theme';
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

  const [activeTab, setActiveTab] = useState<DocsTab>(() => payload.tab ??
    (payload.term
      ? 'glossary'
      : payload.stage
        ? 'stages'
        : 'quickstart'));
  const [searchQuery, setSearchQuery] = useState('');
  const [copiedViewId, setCopiedViewId] = useState<string | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const bodyRef = useRef<HTMLDivElement>(null);

  useEffect(() => () => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
  }, []);

  useEffect(() => {
    if (!isOpen) return;
    const nextTab: DocsTab = payload.tab ?? (payload.term ? 'glossary' : payload.stage ? 'stages' : 'quickstart');
    setActiveTab(nextTab);
    if (payload.term) {
      setSearchQuery('');
    }
  }, [isOpen, payload.tab, payload.stage, payload.term]);

  const normalizedQuery = searchQuery.trim().toLowerCase();
  const highlightedStage: PipelineStage = payload.stage ?? activeStage;
  const highlightedTerm = payload.term;

  const filteredQuickstart = useMemo(
    () => QUICKSTART_STEPS.filter((s) => matchesQuery(
      normalizedQuery,
      [
        s.title,
        s.summary,
        s.shortcut,
        ...s.highlights
      ]
    )),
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
    () => SQL_VIEW_CATALOG.filter((v) => matchesQuery(
      normalizedQuery,
      [
        v.pattern,
        v.storage,
        v.description,
        v.sampleSql
      ]
    )),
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
    if (setActiveStage(stage)) {
      handleClose();
    }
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
                  <p className="text-xs text-muted-foreground truncate">Offline reference for guided stages, Fellegi-Sunter weights, and DuckDB views</p>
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
                  if (val && VALID_TABS.includes(val as DocsTab)) {
                    setActiveTab(val as DocsTab);
                  }
                }}
                className="flex-1 flex flex-col overflow-hidden"
              >
                <Tabs.List className="px-5 pt-2 bg-card border-b border-border shrink-0">
                  <Tabs.Tab value="quickstart" leftSection={<Compass className="w-3.5 h-3.5" strokeWidth={1.5} />}>
                    <span className="text-xs font-medium">Quickstart</span>
                    {normalizedQuery &&
                      <span className="ml-1.5 font-mono text-xs text-muted-foreground tabular-nums">({tabCounts.quickstart})</span>}
                  </Tabs.Tab>
                  <Tabs.Tab value="stages" leftSection={<Layers className="w-3.5 h-3.5" strokeWidth={1.5} />}>
                    <span className="text-xs font-medium">Stage guides</span>
                    {normalizedQuery &&
                      <span className="ml-1.5 font-mono text-xs text-muted-foreground tabular-nums">({tabCounts.stages})</span>}
                  </Tabs.Tab>
                  <Tabs.Tab value="glossary" leftSection={<BookOpen className="w-3.5 h-3.5" strokeWidth={1.5} />}>
                    <span className="text-xs font-medium">Splink glossary</span>
                    <span className="ml-1.5 font-mono text-xs text-muted-foreground tabular-nums">({tabCounts.glossary})</span>
                  </Tabs.Tab>
                  <Tabs.Tab value="sql" leftSection={<Database className="w-3.5 h-3.5" strokeWidth={1.5} />}>
                    <span className="text-xs font-medium">SQL &amp; troubleshooting</span>
                    {normalizedQuery &&
                      <span className="ml-1.5 font-mono text-xs text-muted-foreground tabular-nums">({tabCounts.sql})</span>}
                  </Tabs.Tab>
                </Tabs.List>

                <div ref={bodyRef} className="flex-1 overflow-y-auto p-5 scroll-pb-12">
                  <Tabs.Panel value="quickstart" className="space-y-3">
                    <p className="text-xs text-muted-foreground leading-relaxed">
                      Follow these five ordered milestones to take raw datasets from initial profiling to calibrated entity clusters and auditable exports entirely offline.
                    </p>
                    {filteredQuickstart.map((item) => {
                      const unlocked = isStageUnlocked(item.stage);
                      return (
                        <div key={item.step} className="p-4 rounded-lg bg-card border border-border space-y-2.5">
                          <div className="flex items-start justify-between gap-3">
                            <div className="flex items-center gap-2.5 min-w-0">
                              <span className="w-6 h-6 rounded-full bg-primary-tint text-primary border border-primary/30 inline-flex items-center justify-center text-xs font-semibold tabular-nums shrink-0">
                                {item.step}
                              </span>
                              <h3 className="text-sm font-semibold text-foreground">{item.title}</h3>
                            </div>
                            <div className="flex items-center gap-2 shrink-0">
                              <kbd className="px-1.5 py-0.5 rounded bg-muted border border-border font-mono text-xs text-muted-foreground">
                                {item.shortcut}
                              </kbd>
                              {unlocked && (
                                <Button
                                  variant="subtle"
                                  size="compact-xs"
                                  rightSection={<ArrowRight className="w-3 h-3" strokeWidth={1.5} />}
                                  onClick={() => handleJumpStage(item.stage)}
                                >
                                  Open stage
                                </Button>
                              )}
                            </div>
                          </div>
                          <p className="text-xs text-muted-foreground leading-relaxed">{item.summary}</p>
                          <ul className="space-y-1 pt-1 text-xs text-foreground list-disc pl-5">
                            {item.highlights.map((line) => (
                              <li key={line} className="leading-relaxed">{line}</li>
                            ))}
                          </ul>
                        </div>
                      );
                    })}
                  </Tabs.Panel>

                  <Tabs.Panel value="stages" className="space-y-3">
                    {filteredStages.map((guide) => {
                      const isHighlighted = guide.stage === highlightedStage;
                      const unlocked = isStageUnlocked(guide.stage);
                      return (
                        <div
                          key={guide.stage}
                          data-testid={`stage-guide-${guide.stage}`}
                          data-highlighted={isHighlighted ? 'true' : 'false'}
                          className={`p-4 rounded-lg border space-y-3 transition-colors duration-150 ease-out ${isHighlighted
                            ? 'bg-primary-tint/50 border-primary/50'
                            : 'bg-card border-border'
                            }`}
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <h3 className="text-sm font-semibold text-foreground">{guide.title}</h3>
                              {isHighlighted && (
                                <Badge size="xs" color="teal" variant="light">
                                  Current stage
                                </Badge>
                              )}
                            </div>
                            <div className="flex items-center gap-2">
                              <kbd className="px-1.5 py-0.5 rounded bg-muted border border-border font-mono text-xs text-muted-foreground">
                                {guide.shortcut}
                              </kbd>
                              {unlocked && guide.stage !== activeStage && (
                                <Button
                                  variant="subtle"
                                  size="compact-xs"
                                  rightSection={<ArrowRight className="w-3 h-3" strokeWidth={1.5} />}
                                  onClick={() => handleJumpStage(guide.stage)}
                                >
                                  Go to stage
                                </Button>
                              )}
                            </div>
                          </div>
                          <div className="space-y-2 text-xs leading-relaxed">
                            <div>
                              <span className="font-semibold text-foreground">Workflow: </span>
                              <span className="text-muted-foreground">{guide.workflow}</span>
                            </div>
                            <div className="p-2.5 rounded-md bg-muted/60 border border-border">
                              <span className="font-semibold text-foreground">What good looks like: </span>
                              <span className="text-foreground">{guide.whatGoodLooksLike}</span>
                            </div>
                            <div>
                              <span className="font-semibold text-foreground">Common pitfalls: </span>
                              <span className="text-muted-foreground">{guide.commonPitfalls}</span>
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </Tabs.Panel>

                  <Tabs.Panel value="glossary" className="space-y-3">
                    {filteredGlossary.map((entry) => {
                      const isHighlighted = highlightedTerm === entry.key;
                      return (
                        <div
                          key={entry.key}
                          id={`docs-glossary-${entry.key}`}
                          data-testid={`glossary-card-${entry.key}`}
                          data-glossary-term={entry.key}
                          data-highlighted={isHighlighted ? 'true' : 'false'}
                          className={`p-4 rounded-lg border space-y-2 transition-colors duration-150 ease-out ${isHighlighted
                            ? 'bg-primary-tint/60 border-primary ring-1 ring-primary/30'
                            : 'bg-card border-border'
                            }`}
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex flex-wrap items-center gap-2">
                              <h3 className="text-sm font-semibold text-foreground">{entry.title}</h3>
                              <code className="px-1.5 py-0.5 rounded bg-muted border border-border font-mono text-xs text-primary">
                                {entry.key}
                              </code>
                              {isHighlighted && (
                                <Badge size="xs" color="teal" variant="filled">
                                  Selected term
                                </Badge>
                              )}
                            </div>
                            <Badge size="xs" variant="outline" color="gray">
                              {entry.category}
                            </Badge>
                          </div>
                          <p className="text-xs text-muted-foreground leading-relaxed">{entry.definition}</p>
                          {entry.detail && (
                            <div className="px-2.5 py-1.5 rounded bg-muted border border-border font-mono text-xs text-foreground tabular-nums">
                              {entry.detail}
                            </div>
                          )}
                          <div className="text-xs leading-relaxed pt-0.5">
                            <span className="font-semibold text-foreground">What good looks like: </span>
                            <span className="text-muted-foreground">{entry.goodLooksLike}</span>
                          </div>
                        </div>
                      );
                    })}
                  </Tabs.Panel>

                  <Tabs.Panel value="sql" className="space-y-6">
                    {filteredViews.length > 0 && (
                      <section aria-label="Workspace DuckDB view catalog" className="space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div>
                            <h3 className="text-sm font-semibold text-foreground">Workspace DuckDB view catalog</h3>
                            <p className="text-xs text-muted-foreground">
                              Mounted automatically in read-only :memory: DuckDB on workspace open. Copy any sample SELECT statement into the SQL console.
                            </p>
                          </div>
                          {selectedProject && (
                            <Button
                              variant="light"
                              size="xs"
                              leftSection={<Terminal className="w-3.5 h-3.5" strokeWidth={1.5} />}
                              onClick={() => openModal('sql_console')}
                            >
                              Open SQL console
                            </Button>
                          )}
                        </div>
                        <div className="space-y-2.5">
                          {filteredViews.map((view) => {
                            const isCopied = copiedViewId === view.id;
                            return (
                              <div key={view.id} className="p-3.5 rounded-lg bg-card border border-border space-y-2">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <code className="px-2 py-0.5 rounded bg-primary-tint border border-primary/30 font-mono text-xs font-semibold text-primary">
                                      {view.pattern}
                                    </code>
                                    <span className="text-xs font-mono text-muted-foreground">{view.storage}</span>
                                  </div>
                                  <Button
                                    variant="default"
                                    size="compact-xs"
                                    data-testid={`copy-sql-${view.id}`}
                                    aria-label={`Copy SQL for ${view.pattern}`}
                                    leftSection={
                                      isCopied ? (
                                        <Check className="w-3.5 h-3.5 text-done" strokeWidth={1.5} />
                                      ) : (
                                        <Copy className="w-3.5 h-3.5" strokeWidth={1.5} />
                                      )
                                    }
                                    onClick={() => handleCopySql(view.id, view.sampleSql)}
                                  >
                                    {isCopied ? 'Copied' : 'Copy SQL'}
                                  </Button>
                                </div>
                                <p className="text-xs text-muted-foreground leading-relaxed">{view.description}</p>
                                <pre className="p-2.5 rounded bg-muted border border-border font-mono text-xs text-foreground overflow-x-auto">
                                  <code>{view.sampleSql}</code>
                                </pre>
                              </div>
                            );
                          })}
                        </div>
                      </section>
                    )}

                    {filteredStaleness.length > 0 && (
                      <section aria-label="Downstream staleness resolution matrix" className="space-y-2.5">
                        <div className="flex items-center gap-2">
                          <AlertTriangle className="w-4 h-4 text-stale shrink-0" strokeWidth={1.5} aria-hidden="true" />
                          <h3 className="text-sm font-semibold text-foreground">Downstream Stale resolution matrix</h3>
                        </div>
                        <p className="text-xs text-muted-foreground leading-relaxed">
                          Upstream edits mark dependent artifacts Stale in meta.stage_state_json without auto-running heavy jobs or discarding clerical labels.
                        </p>
                        <div className="overflow-x-auto rounded-lg border border-border">
                          <table className="w-full text-left border-collapse text-xs">
                            <thead className="bg-muted text-foreground border-b border-border">
                              <tr>
                                <th scope="col" className="py-2 px-3 font-semibold">Upstream change</th>
                                <th scope="col" className="py-2 px-3 font-semibold">Marked Stale</th>
                                <th scope="col" className="py-2 px-3 font-semibold">Recommended action</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-border bg-card">
                              {filteredStaleness.map((row) => (
                                <tr key={row.change}>
                                  <td className="py-2 px-3 font-medium text-foreground align-top">{row.change}</td>
                                  <td className="py-2 px-3 text-muted-foreground align-top">{row.markedStale}</td>
                                  <td className="py-2 px-3 text-muted-foreground align-top">{row.resolution}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </section>
                    )}

                    {filteredTroubleshooting.map((topic) => (
                      <section
                        key={topic.id}
                        aria-label={topic.title}
                        className="p-4 rounded-lg bg-card border border-border space-y-2.5"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            {topic.id === 'low-memory-spill' ? (
                              <HardDrive
                                className="w-4 h-4 text-primary shrink-0"
                                strokeWidth={1.5}
                                aria-hidden="true"
                              />
                            ) : (
                              <ShieldCheck
                                className="w-4 h-4 text-primary shrink-0"
                                strokeWidth={1.5}
                                aria-hidden="true"
                              />
                            )}
                            <h3 className="text-sm font-semibold text-foreground">{topic.title}</h3>
                          </div>
                          {topic.id === 'support-bundle' && (
                            <Button
                              variant="default"
                              size="xs"
                              leftSection={<Archive className="w-3.5 h-3.5" strokeWidth={1.5} />}
                              onClick={() => void exportSupportBundle()}
                            >
                              Export support bundle (.zip)
                            </Button>
                          )}
                        </div>
                        <p className="text-xs text-muted-foreground leading-relaxed">{topic.summary}</p>
                        <ul className="space-y-1 text-xs text-foreground list-disc pl-5">
                          {topic.bullets.map((bullet) => (
                            <li key={bullet} className="leading-relaxed">{bullet}</li>
                          ))}
                        </ul>
                      </section>
                    ))}
                  </Tabs.Panel>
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
