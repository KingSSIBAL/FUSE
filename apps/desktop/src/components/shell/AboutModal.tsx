import React, { useEffect, useRef, useState } from 'react';
import { Badge, Button, Modal, Tabs } from '@mantine/core';
import {
  Archive,
  BookOpen,
  Check,
  Copy,
  Cpu,
  Info,
  Lock,
  ShieldCheck,
  WifiOff,
  type LucideIcon,
} from 'lucide-react';
import { setActiveApiClient } from '@/api/client';
import { systemInfoApiV1SystemInfoGet, useSystemInfoApiV1SystemInfoGet } from '@/api/generated/endpoints';
import { useEngine } from '@/context/EngineContext';
import { copyToClipboard } from '@/lib/clipboard';
import { exportSupportBundle } from '@/lib/diagnosticsBundle';
import { formatBytes, formatInt } from '@/lib/format';
import { showToast } from '@/lib/toast';
import { OVERLAY_SHADOW } from '@/theme';

const REPO_URL = 'https://github.com/KingSSIBAL/FUSE';
const PAPER_URL = 'https://kingssibal.github.io/FUSE/';
const COPY_FEEDBACK_MS = 2000;

type CopySlot = 'repo' | 'paper' | 'bibtex' | 'summary';

interface SecurityGuaranteeRow {
  readonly id: string;
  readonly icon: LucideIcon;
  readonly title: string;
  readonly detail: string;
}

interface LicenseInventoryRow {
  readonly component: string;
  readonly version: string;
  readonly license: string;
}

const SECURITY_GUARANTEES: readonly SecurityGuaranteeRow[] = [
  {
    id: 'offline',
    icon: WifiOff,
    title: 'Zero runtime network calls',
    detail:
      'WebView2 runs with background networking disabled, strict W3C CSP Level 3, bundled variable fonts, and offline DuckDB extensions.',
  },
  {
    id: 'auth',
    icon: Lock,
    title: 'Ephemeral 127.0.0.1 Bearer token & 128-bit slt.js nonce',
    detail:
      'Loopback IPC enforces per-session Bearer credentials while clerical review iframes verify origin, event.source, and a 128-bit ticket nonce.',
  },
  {
    id: 'job-object',
    icon: ShieldCheck,
    title: 'Win32 Job Object sidecar supervision',
    detail:
      'Safe Rust RAII KILL_ON_JOB_CLOSE handle guarantees deterministic Python sidecar termination with zero orphaned background processes.',
  },
];

const LICENSE_INVENTORY: readonly LicenseInventoryRow[] = [
  { component: 'Splink', version: '5.0.0', license: 'MIT' },
  { component: 'DuckDB', version: '1.5.6', license: 'MIT' },
  { component: 'splink_udfs & excel extensions', version: '1.5.6 (windows_amd64)', license: 'MIT' },
  { component: 'python-igraph', version: 'Pinned via uv.lock', license: 'GPL-2.0-or-later' },
  { component: 'PyArrow', version: 'Pinned via uv.lock', license: 'Apache-2.0' },
  { component: 'SQLGlot', version: 'Pinned via uv.lock', license: 'MIT' },
  {
    component: 'FastAPI / Pydantic / SQLAlchemy',
    version: 'Pinned via uv.lock',
    license: 'MIT / BSD-3-Clause / Apache-2.0',
  },
  { component: 'Tauri 2', version: '2.x', license: 'Apache-2.0 / MIT' },
  { component: 'React 18 / Mantine v7 / TanStack', version: '18.3 / 7.17 / 5.x–8.x', license: 'MIT' },
  { component: 'Vega-Lite / D3', version: '6.5 / 7.8.5', license: 'BSD-3-Clause / ISC' },
  { component: 'Inter & JetBrains Mono', version: 'Variable WOFF2', license: 'SIL OFL 1.1' },
];

function buildBibtexCitation(version: string): string {
  return [
    '@software{agub2026fuse,',
    '  author = {Agub, Reijel C.},',
    '  title = {FUSE: Offline Desktop Entity-Resolution Workbench},',
    `  version = {${version}},`,
    '  year = {2026},',
    '  license = {GPL-3.0-or-later},',
    `  url = {${REPO_URL}}`,
    '}',
  ].join('\n');
}

function buildSystemSummary(params: {
  version: string;
  status: string;
  threads: string;
  duckdbMemoryLimit: string;
  hostRamTotal: string;
}): string {
  return [
    `FUSE v${params.version} (GPL-3.0-or-later)`,
    'Stack: Splink 5.0.0 · DuckDB 1.5.6 · Python 3.12 · Tauri 2',
    `Engine status: ${params.status}`,
    `Worker threads: ${params.threads}`,
    `DuckDB memory limit: ${params.duckdbMemoryLimit}`,
    `Host RAM total: ${params.hostRamTotal}`,
  ].join('\n');
}

function BinaryOrbitMark(): React.JSX.Element {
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
      <path d="M12 4.2A7.8 7.8 0 0 1 19.13 15.17" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
      <path d="M12 19.8A7.8 7.8 0 0 1 4.87 8.83" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
      <circle cx="12" cy="12" r="3.4" fill="currentColor" />
    </svg>
  );
}

export interface AboutModalProps {
  opened: boolean;
  onClose: () => void;
  onOpenDocs?: (() => void) | undefined;
}

export function AboutModal({ opened, onClose, onOpenDocs }: AboutModalProps): React.JSX.Element {
  const { endpoint, status, client } = useEngine();
  const sysQuery = useSystemInfoApiV1SystemInfoGet({
    query: {
      enabled: opened && status === 'online' && Boolean(client),
      queryFn: async ({ signal }) => {
        if (client) {
          setActiveApiClient(client);
        }
        return systemInfoApiV1SystemInfoGet({ signal });
      },
    },
  });
  const sysInfo = sysQuery.data?.status === 200 ? sysQuery.data.data : undefined;

  const version = endpoint?.version ?? sysInfo?.version ?? '0.4.0';
  const threadsLabel = formatInt(sysInfo?.threads, '—');
  const duckdbMemoryLabel = formatBytes(sysInfo?.duckdb_memory_limit_bytes, 1, '—');
  const hostRamLabel = formatBytes(sysInfo?.ram_total_bytes, 1, '—');
  const bibtex = buildBibtexCitation(version);
  const systemSummary = buildSystemSummary({
    version,
    status,
    threads: threadsLabel,
    duckdbMemoryLimit: duckdbMemoryLabel,
    hostRamTotal: hostRamLabel,
  });

  const [activeTab, setActiveTab] = useState<'overview' | 'runtime'>('overview');
  const [copiedSlot, setCopiedSlot] = useState<CopySlot | null>(null);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (timerRef.current) {
        clearTimeout(timerRef.current);
      }
    };
  }, []);

  const handleCopy = (slot: CopySlot, payload: string, label: string): void => {
    void copyToClipboard(payload).then((ok) => {
      if (!mountedRef.current) return;
      if (!ok) {
        showToast.error(`Failed to copy ${label} to clipboard`);
        return;
      }
      if (timerRef.current) {
        clearTimeout(timerRef.current);
      }
      setCopiedSlot(slot);
      showToast.success(`Copied ${label} to clipboard`);
      timerRef.current = setTimeout(() => {
        if (mountedRef.current) {
          setCopiedSlot((prev) => (prev === slot ? null : prev));
        }
      }, COPY_FEEDBACK_MS);
    });
  };

  return (
    <Modal
      opened={opened}
      onClose={onClose}
      size="lg"
      closeButtonProps={{ 'aria-label': 'Close About FUSE dialog' }}
      styles={{ content: { boxShadow: OVERLAY_SHADOW } }}
      title={
        <div className="flex flex-wrap items-center gap-2">
          <span className="p-1.5 rounded-lg bg-primary-tint text-primary border border-primary/30 inline-flex items-center justify-center">
            <BinaryOrbitMark />
          </span>
          <span className="text-sm font-semibold text-foreground">About FUSE</span>
          <span
            data-testid="about-version-pill"
            className="px-1.5 py-0.5 rounded bg-muted text-foreground border border-border font-mono text-xs tabular-nums"
          >
            v{version}
          </span>
          <Badge variant="outline" color="gray" size="xs" className="font-mono">
            GPL-3.0-or-later
          </Badge>
        </div>
      }
    >
      <div className="space-y-4">
        <Tabs
          value={activeTab}
          onChange={(val) => {
            if (val === 'overview' || val === 'runtime') {
              setActiveTab(val);
            }
          }}
          keepMounted={false}
        >
          <Tabs.List>
            <Tabs.Tab
              value="overview"
              leftSection={<Info
                className="w-3.5 h-3.5"
                strokeWidth={1.5}
                aria-hidden="true"
              />}
            >
              Overview
            </Tabs.Tab>
            <Tabs.Tab
              value="runtime"
              leftSection={<Cpu
                className="w-3.5 h-3.5"
                strokeWidth={1.5}
                aria-hidden="true"
              />}
            >
              Runtime &amp; licenses
            </Tabs.Tab>
          </Tabs.List>

          <Tabs.Panel value="overview" pt="sm">
            <div className="space-y-4">
              <section
                aria-label="Creator and attribution"
                className="rounded-lg border border-border bg-muted/50 p-3.5 space-y-2.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-foreground">Reijel C. Agub</span>
                    <Badge variant="outline" color="gray" size="xs" className="font-mono">
                      @KingSSIBAL
                    </Badge>
                  </div>
                  <span className="text-xs text-muted-foreground tabular-nums">
                    Creator &amp; lead engineer · Copyright © 2026 Reijel C. Agub
                  </span>
                </div>
                <p className="text-xs text-muted-foreground leading-relaxed">
                  Offline desktop entity-resolution workbench combining Fellegi-Sunter probabilistic linkage,
                  out-of-core DuckDB + Splink 5 graph clustering, and active-learning clerical review.
                </p>
              </section>

              <section
                aria-label="Project and research links"
                className="rounded-lg border border-border bg-card divide-y divide-border"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2.5">
                  <div className="min-w-0 space-y-0.5">
                    <div className="text-xs font-medium text-foreground">Source repository</div>
                    <div className="text-xs font-mono text-muted-foreground truncate">{REPO_URL}</div>
                  </div>
                  <Button
                    variant="default"
                    size="xs"
                    className="min-h-[28px] shrink-0"
                    leftSection={
                      copiedSlot === 'repo' ? (
                        <Check className="w-3.5 h-3.5 text-primary" strokeWidth={1.5} aria-hidden="true" />
                      ) : (
                        <Copy className="w-3.5 h-3.5" strokeWidth={1.5} aria-hidden="true" />
                      )
                    }
                    onClick={() => handleCopy('repo', REPO_URL, 'repository URL')}
                  >
                    Copy repo URL
                  </Button>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2.5">
                  <div className="min-w-0 space-y-0.5">
                    <div className="text-xs font-medium text-foreground">Academic research portal</div>
                    <div className="text-xs font-mono text-muted-foreground truncate">{PAPER_URL}</div>
                  </div>
                  <Button
                    variant="default"
                    size="xs"
                    className="min-h-[28px] shrink-0"
                    leftSection={
                      copiedSlot === 'paper' ? (
                        <Check className="w-3.5 h-3.5 text-primary" strokeWidth={1.5} aria-hidden="true" />
                      ) : (
                        <Copy className="w-3.5 h-3.5" strokeWidth={1.5} aria-hidden="true" />
                      )
                    }
                    onClick={() => handleCopy('paper', PAPER_URL, 'paper URL')}
                  >
                    Copy paper URL
                  </Button>
                </div>
              </section>

              <section aria-labelledby="about-bibtex-heading" className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <h3 id="about-bibtex-heading" className="text-xs font-semibold text-foreground">
                    BibTeX citation
                  </h3>
                  <Button
                    size="xs"
                    className="min-h-[28px]"
                    leftSection={
                      copiedSlot === 'bibtex' ? (
                        <Check className="w-3.5 h-3.5" strokeWidth={1.5} aria-hidden="true" />
                      ) : (
                        <Copy className="w-3.5 h-3.5" strokeWidth={1.5} aria-hidden="true" />
                      )
                    }
                    onClick={() => handleCopy('bibtex', bibtex, 'BibTeX citation')}
                  >
                    Copy BibTeX
                  </Button>
                </div>
                <pre
                  data-testid="about-bibtex-pre"
                  className="m-0 rounded-lg border border-border bg-muted p-3 font-mono text-xs leading-relaxed text-foreground overflow-x-auto tabular-nums"
                >
                  {bibtex}
                </pre>
              </section>

              <section aria-labelledby="about-security-heading" className="space-y-2">
                <h3 id="about-security-heading" className="text-xs font-semibold text-foreground">
                  Offline security guarantees
                </h3>
                <ul className="m-0 p-0 list-none rounded-lg border border-border bg-card divide-y divide-border">
                  {SECURITY_GUARANTEES.map(({ id, icon: RowIcon, title, detail }) => (
                    <li key={id} className="flex items-start gap-2.5 px-3 py-2.5">
                      <RowIcon className="w-4 h-4 text-primary shrink-0 mt-0.5" strokeWidth={1.5} aria-hidden="true" />
                      <div className="space-y-0.5 text-xs">
                        <div className="font-medium text-foreground">{title}</div>
                        <div className="text-muted-foreground leading-relaxed">{detail}</div>
                      </div>
                    </li>
                  ))}
                </ul>
              </section>
            </div>
          </Tabs.Panel>

          <Tabs.Panel value="runtime" pt="sm">
            <div className="space-y-4">
              <section aria-labelledby="about-runtime-heading" className="space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 id="about-runtime-heading" className="text-xs font-semibold text-foreground">
                    Engine &amp; host summary
                  </h3>
                  <div className="flex flex-wrap items-center gap-2">
                    <Button
                      variant="default"
                      size="xs"
                      className="min-h-[28px]"
                      leftSection={
                        copiedSlot === 'summary' ? (
                          <Check className="w-3.5 h-3.5 text-primary" strokeWidth={1.5} aria-hidden="true" />
                        ) : (
                          <Copy className="w-3.5 h-3.5" strokeWidth={1.5} aria-hidden="true" />
                        )
                      }
                      onClick={() => handleCopy('summary', systemSummary, 'system summary')}
                    >
                      Copy system summary
                    </Button>
                    <Button
                      size="xs"
                      className="min-h-[28px]"
                      leftSection={<Archive className="w-3.5 h-3.5" strokeWidth={1.5} aria-hidden="true" />}
                      onClick={() => void exportSupportBundle()}
                    >
                      Export support bundle (.zip)
                    </Button>
                  </div>
                </div>

                <dl className="m-0 grid grid-cols-2 sm:grid-cols-4 gap-x-4 gap-y-2.5 rounded-lg border border-border bg-muted/50 p-3 text-xs tabular-nums">
                  <div>
                    <dt className="text-muted-foreground">Application</dt>
                    <dd className="m-0 font-mono font-medium text-foreground">FUSE v{version}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Linkage core</dt>
                    <dd className="m-0 font-mono font-medium text-foreground">Splink 5.0.0</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Analytical SQL</dt>
                    <dd className="m-0 font-mono font-medium text-foreground">DuckDB 1.5.6</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Sidecar &amp; shell</dt>
                    <dd className="m-0 font-mono font-medium text-foreground">Python 3.12 · Tauri 2</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Engine status</dt>
                    <dd className="m-0 font-mono font-medium text-foreground">{status}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Worker threads</dt>
                    <dd data-testid="about-runtime-threads" className="m-0 font-mono font-medium text-foreground">
                      {threadsLabel}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">DuckDB memory clamp</dt>
                    <dd data-testid="about-runtime-duckdb-mem" className="m-0 font-mono font-medium text-foreground">
                      {duckdbMemoryLabel}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Host RAM total</dt>
                    <dd data-testid="about-runtime-host-ram" className="m-0 font-mono font-medium text-foreground">
                      {hostRamLabel}
                    </dd>
                  </div>
                </dl>
              </section>

              <section aria-labelledby="about-licenses-heading" className="space-y-2">
                <h3 id="about-licenses-heading" className="text-xs font-semibold text-foreground">
                  Third-party licenses &amp; supply chain
                </h3>
                <div className="rounded-lg border border-border overflow-x-auto bg-card">
                  <table className="w-full border-collapse text-left text-xs tabular-nums">
                    <thead className="bg-muted border-b border-border">
                      <tr>
                        <th scope="col" className="px-3 py-2 font-semibold text-foreground">
                          Component
                        </th>
                        <th scope="col" className="px-3 py-2 font-semibold text-foreground">
                          Version
                        </th>
                        <th scope="col" className="px-3 py-2 font-semibold text-foreground">
                          License
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border">
                      {LICENSE_INVENTORY.map((row) => (
                        <tr key={row.component} className="hover:bg-muted/50">
                          <td className="px-3 py-1.5 font-medium text-foreground">{row.component}</td>
                          <td className="px-3 py-1.5 font-mono text-muted-foreground">{row.version}</td>
                          <td className="px-3 py-1.5 font-mono text-foreground">{row.license}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </div>
          </Tabs.Panel>
        </Tabs>

        <div className="pt-3 border-t border-border flex items-center justify-between gap-2">
          <div>
            {onOpenDocs && (
              <Button
                variant="light"
                size="xs"
                className="min-h-[28px]"
                leftSection={<BookOpen className="w-3.5 h-3.5" strokeWidth={1.5} aria-hidden="true" />}
                onClick={onOpenDocs}
              >
                Open documentation
              </Button>
            )}
          </div>
          <Button variant="default" size="xs" className="min-h-[28px]" onClick={onClose}>
            Close
          </Button>
        </div>
      </div>
    </Modal>
  );
}

export default function LazyAboutModal(props: AboutModalProps): React.JSX.Element {
  return <AboutModal {...props} />;
}
