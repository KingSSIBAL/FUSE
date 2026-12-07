import React from 'react';
import { ActionIcon, Badge, Popover, SegmentedControl, Switch, Tooltip } from '@mantine/core';
import { Archive, BookOpen, HelpCircle, Monitor, Moon, Sun, Terminal } from 'lucide-react';
import { useEngine } from '@/context/EngineContext';
import { exportSupportBundle } from '@/lib/diagnosticsBundle';
import { useUIStore, type ThemePreference } from '@/state/useUIStore';
import { OVERLAY_SHADOW } from '@/theme';
import pkg from '../../../package.json';

function FuseBinaryOrbitLogo(): React.JSX.Element {
  return (
    <svg
      width="20"
      height="20"
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      focusable="false"
      className="w-5 h-5"
    >
      <path d="M12 4.2A7.8 7.8 0 0 1 19.13 15.17" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" />
      <path d="M12 19.8A7.8 7.8 0 0 1 4.87 8.83" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" />
      <circle cx="12" cy="12" r="3.4" fill="currentColor" />
    </svg>
  );
}

export function TopBar(): React.JSX.Element {
  const { endpoint } = useEngine();
  const activeStage = useUIStore((s) => s.activeStage);
  const selectedProject = useUIStore((s) => s.selectedProject);
  const projectMetadata = useUIStore((s) => s.projectMetadata);
  const openModal = useUIStore((s) => s.openModal);
  const theme = useUIStore((s) => s.theme);
  const themePreference = useUIStore((s) => s.themePreference);
  const setTheme = useUIStore((s) => s.setTheme);
  const toggleTheme = useUIStore((s) => s.toggleTheme);
  const fitToScreenZoom = useUIStore((s) => s.fitToScreenZoom);
  const setFitToScreenZoom = useUIStore((s) => s.setFitToScreenZoom);
  const versionStr = endpoint?.version || pkg.version;

  return (
    <header className="flex items-center justify-between px-6 py-3 border-b border-border bg-card sticky top-0 z-40 select-none">
      <div className="flex items-center space-x-4">
        <div data-tour="header-branding" className="flex items-center space-x-2.5">
          <div className="p-1.5 rounded-lg bg-primary-tint text-primary border border-primary/30">
            <FuseBinaryOrbitLogo />
          </div>
          <div className="flex items-center space-x-2">
            <span className="text-base font-bold tracking-tight text-foreground">FUSE</span>
            <Tooltip label="About FUSE" withinPortal={false}>
              <button
                type="button"
                data-testid="topbar-version-about-btn"
                aria-label={`About FUSE v${versionStr}`}
                onClick={() => openModal('about')}
                className={
                  'min-h-[28px] min-w-[28px] inline-flex items-center px-2 py-0.5 rounded bg-muted ' +
                  'text-muted-foreground hover:text-foreground hover:border-input border border-border ' +
                  'text-xs font-mono tabular-nums transition-colors duration-150 ease-out'
                }
              >
                v{versionStr}
              </button>
            </Tooltip>
          </div>
        </div>
        <div className="h-4 w-px bg-border" />
        {selectedProject && projectMetadata ? (
          <div className="flex items-center space-x-2">
            <span className="text-xs font-semibold text-foreground">{projectMetadata.name}</span>
            <Badge variant="outline" size="xs" className="font-mono">
              {projectMetadata.linkMode}
            </Badge>
            <Badge variant="outline" size="xs" className="font-mono" data-testid="topbar-seed-badge">
              Seed #{String(projectMetadata.seed ?? 42)}
            </Badge>
            {projectMetadata.activeModelVersion !== null && projectMetadata.activeModelVersion !== undefined && (
              <Badge variant="light" size="xs" color={projectMetadata.isModelApplied ? 'teal' : 'yellow'}>
                Model v{projectMetadata.activeModelVersion}
                {!projectMetadata.isModelApplied && ' (Unapplied)'}
              </Badge>
            )}
          </div>
        ) : (
          <span className="text-xs text-muted-foreground italic">No project loaded</span>
        )}
      </div>
      <div className="flex items-center space-x-2">
        <Tooltip
          label={selectedProject ? 'Read-Only SQL Console' : 'Open a project to run SQL queries'}
          withinPortal={false}
        >
          <ActionIcon
            variant="subtle"
            size="md"
            data-testid="open-sql-console-btn"
            disabled={!selectedProject}
            onClick={() => openModal('sql_console')}
            aria-label="Open Read-Only SQL Console"
          >
            <Terminal className="w-4 h-4" />
          </ActionIcon>
        </Tooltip>
        <Tooltip label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'} withinPortal={false}>
          <ActionIcon variant="subtle" size="md" onClick={toggleTheme} aria-label="Toggle light/dark theme">
            {theme === 'dark' ? <Sun className="w-4 h-4 text-stale" /> : <Moon className="w-4 h-4 text-primary" />}
          </ActionIcon>
        </Tooltip>
        <Popover
          position="bottom-end"
          width={288}
          trapFocus
          withinPortal={false}
          styles={{ dropdown: { boxShadow: OVERLAY_SHADOW } }}
        >
          <Popover.Target>
            <ActionIcon
              variant="subtle"
              size="md"
              data-testid="display-settings-menu-btn"
              title="Display and theme options"
              aria-label="Display and theme options"
            >
              <Monitor className="w-4 h-4" />
            </ActionIcon>
          </Popover.Target>
          <Popover.Dropdown aria-label="Display and theme settings" className="bg-card border border-border p-3 space-y-3">
            <div className="space-y-1.5">
              <div className="text-xs font-semibold text-foreground">Theme</div>
              <SegmentedControl
                fullWidth
                size="xs"
                aria-label="Color theme"
                value={themePreference}
                onChange={(val) => setTheme(val as ThemePreference)}
                data={[
                  { value: 'light', label: 'Light' },
                  { value: 'dark', label: 'Dark' },
                  { value: 'system', label: 'Follow Windows' },
                ]}
              />
            </div>
            <div className="pt-2 border-t border-border">
              <Switch
                size="xs"
                label="Fit to screen (85% zoom)"
                checked={fitToScreenZoom}
                onChange={(e) => setFitToScreenZoom(e.currentTarget.checked)}
              />
            </div>
          </Popover.Dropdown>
        </Popover>
        <Tooltip label="Export PII-redacted Support Bundle (.zip)" withinPortal={false}>
          <ActionIcon
            variant="subtle"
            size="md"
            onClick={() => void exportSupportBundle()}
            aria-label="Export PII-redacted support bundle"
          >
            <Archive className="w-4 h-4" />
          </ActionIcon>
        </Tooltip>
        <Tooltip label="Documentation & Glossary" withinPortal={false}>
          <ActionIcon
            variant="subtle"
            size="md"
            data-testid="open-docs-btn"
            onClick={() => openModal('docs', { tab: 'stages', stage: activeStage })}
            aria-label="Documentation and glossary"
          >
            <BookOpen className="w-4 h-4" />
          </ActionIcon>
        </Tooltip>
        <Tooltip label="What is this? (F1)" withinPortal={false}>
          <ActionIcon
            variant="subtle"
            size="md"
            data-tour="tour-trigger"
            onClick={() => openModal('shortcuts')}
            aria-label="Help and shortcuts (F1)"
          >
            <HelpCircle className="w-4 h-4" />
          </ActionIcon>
        </Tooltip>
      </div>
    </header>
  );
}
