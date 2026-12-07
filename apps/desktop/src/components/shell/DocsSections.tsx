import React from 'react';
import { Badge, Button, Tabs } from '@mantine/core';
import { AlertTriangle, Archive, ArrowRight, Check, Copy, HardDrive, ShieldCheck, Terminal } from 'lucide-react';
import { exportSupportBundle } from '@/lib/diagnosticsBundle';
import type { GlossaryEntry } from '@/lib/glossaryData';
import type { PipelineStage } from '@/state/useUIStore';
import type {
  QuickstartStep,
  SqlViewItem,
  StageGuideItem,
  StalenessMatrixRow,
  TroubleshootingTopic,
} from './documentationContent';

export function DocsQuickstartPanel({
  items,
  isStageUnlocked,
  onJumpStage,
}: {
  items: readonly QuickstartStep[];
  isStageUnlocked: (stage: PipelineStage) => boolean;
  onJumpStage: (stage: PipelineStage) => void;
}): React.JSX.Element {
  return (
    <Tabs.Panel value="quickstart" className="space-y-3">
      <p className="text-xs text-muted-foreground leading-relaxed">
        Follow these five ordered milestones to take raw datasets from initial profiling to calibrated entity clusters
        and auditable exports entirely offline.
      </p>
      {items.map((item) => {
        const unlocked = isStageUnlocked(item.stage);
        return (
          <div key={item.step} className="p-4 rounded-lg bg-card border border-border space-y-2.5">
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-2.5 min-w-0">
                <span
                  className={
                    'w-6 h-6 rounded-full bg-primary-tint text-primary border border-primary/30 ' +
                    'inline-flex items-center justify-center text-xs font-semibold tabular-nums shrink-0'
                  }
                >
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
                    onClick={() => onJumpStage(item.stage)}
                  >
                    Open stage
                  </Button>
                )}
              </div>
            </div>
            <p className="text-xs text-muted-foreground leading-relaxed">{item.summary}</p>
            <ul className="space-y-1 pt-1 text-xs text-foreground list-disc pl-5">
              {item.highlights.map((line) => (
                <li key={line} className="leading-relaxed">
                  {line}
                </li>
              ))}
            </ul>
          </div>
        );
      })}
    </Tabs.Panel>
  );
}

export function DocsStagesPanel({
  items,
  highlightedStage,
  activeStage,
  isStageUnlocked,
  onJumpStage,
}: {
  items: readonly StageGuideItem[];
  highlightedStage: PipelineStage;
  activeStage: PipelineStage;
  isStageUnlocked: (stage: PipelineStage) => boolean;
  onJumpStage: (stage: PipelineStage) => void;
}): React.JSX.Element {
  return (
    <Tabs.Panel value="stages" className="space-y-3">
      {items.map((guide) => {
        const isHighlighted = guide.stage === highlightedStage;
        const unlocked = isStageUnlocked(guide.stage);
        return (
          <div
            key={guide.stage}
            data-testid={`stage-guide-${guide.stage}`}
            data-highlighted={isHighlighted ? 'true' : 'false'}
            className={`p-4 rounded-lg border space-y-3 transition-colors duration-150 ease-out ${
              isHighlighted ? 'bg-primary-tint/50 border-primary/50' : 'bg-card border-border'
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
                    onClick={() => onJumpStage(guide.stage)}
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
  );
}

export function DocsGlossaryPanel({
  items,
  highlightedTerm,
}: {
  items: readonly GlossaryEntry[];
  highlightedTerm: string | undefined;
}): React.JSX.Element {
  return (
    <Tabs.Panel value="glossary" className="space-y-3">
      {items.map((entry) => {
        const isHighlighted = highlightedTerm === entry.key;
        return (
          <div
            key={entry.key}
            id={`docs-glossary-${entry.key}`}
            data-testid={`glossary-card-${entry.key}`}
            data-glossary-term={entry.key}
            data-highlighted={isHighlighted ? 'true' : 'false'}
            className={`p-4 rounded-lg border space-y-2 transition-colors duration-150 ease-out ${
              isHighlighted ? 'bg-primary-tint/60 border-primary ring-1 ring-primary/30' : 'bg-card border-border'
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
  );
}

export function DocsSqlPanel({
  views,
  staleness,
  troubleshooting,
  selectedProject,
  copiedViewId,
  onOpenSqlConsole,
  onCopySql,
}: {
  views: readonly SqlViewItem[];
  staleness: readonly StalenessMatrixRow[];
  troubleshooting: readonly TroubleshootingTopic[];
  selectedProject: string | null;
  copiedViewId: string | null;
  onOpenSqlConsole: () => void;
  onCopySql: (id: string, sql: string) => void;
}): React.JSX.Element {
  return (
    <Tabs.Panel value="sql" className="space-y-6">
      {views.length > 0 && (
        <section aria-label="Workspace DuckDB view catalog" className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-foreground">Workspace DuckDB view catalog</h3>
              <p className="text-xs text-muted-foreground">
                Mounted automatically in read-only :memory: DuckDB on workspace open. Copy any sample SELECT statement
                into the SQL console.
              </p>
            </div>
            {selectedProject && (
              <Button
                variant="light"
                size="xs"
                leftSection={<Terminal className="w-3.5 h-3.5" strokeWidth={1.5} />}
                onClick={onOpenSqlConsole}
              >
                Open SQL console
              </Button>
            )}
          </div>
          <div className="space-y-2.5">
            {views.map((view) => {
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
                      onClick={() => onCopySql(view.id, view.sampleSql)}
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
      {staleness.length > 0 && (
        <section aria-label="Downstream staleness resolution matrix" className="space-y-2.5">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-stale shrink-0" strokeWidth={1.5} aria-hidden="true" />
            <h3 className="text-sm font-semibold text-foreground">Downstream Stale resolution matrix</h3>
          </div>
          <p className="text-xs text-muted-foreground leading-relaxed">
            Upstream edits mark dependent artifacts Stale in meta.stage_state_json without auto-running heavy jobs or
            discarding clerical labels.
          </p>
          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="bg-muted text-foreground border-b border-border">
                <tr>
                  <th scope="col" className="py-2 px-3 font-semibold">
                    Upstream change
                  </th>
                  <th scope="col" className="py-2 px-3 font-semibold">
                    Marked Stale
                  </th>
                  <th scope="col" className="py-2 px-3 font-semibold">
                    Recommended action
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border bg-card">
                {staleness.map((row) => (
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
      {troubleshooting.map((topic) => (
        <section key={topic.id} aria-label={topic.title} className="p-4 rounded-lg bg-card border border-border space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {topic.id === 'low-memory-spill' ? (
                <HardDrive className="w-4 h-4 text-primary shrink-0" strokeWidth={1.5} aria-hidden="true" />
              ) : (
                <ShieldCheck className="w-4 h-4 text-primary shrink-0" strokeWidth={1.5} aria-hidden="true" />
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
              <li key={bullet} className="leading-relaxed">
                {bullet}
              </li>
            ))}
          </ul>
        </section>
      ))}
    </Tabs.Panel>
  );
}
