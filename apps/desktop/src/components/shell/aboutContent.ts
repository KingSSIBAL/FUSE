import { Lock, ShieldCheck, WifiOff, type LucideIcon } from 'lucide-react';

export const REPO_URL = 'https://github.com/KingSSIBAL/FUSE';
export const PAPER_URL = 'https://kingssibal.github.io/FUSE/';

export interface SecurityGuaranteeRow {
  readonly id: string;
  readonly icon: LucideIcon;
  readonly title: string;
  readonly detail: string;
}

export interface LicenseInventoryRow {
  readonly component: string;
  readonly version: string;
  readonly license: string;
}

export const SECURITY_GUARANTEES: readonly SecurityGuaranteeRow[] = [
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

export const LICENSE_INVENTORY: readonly LicenseInventoryRow[] = [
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

export interface ComplianceNoticeRow {
  readonly id: string;
  readonly title: string;
  readonly detail: string;
}

export const LICENSE_AND_SBOM_NOTES: readonly ComplianceNoticeRow[] = [
  {
    id: 'gpl-source',
    title: 'GNU GPL-3.0-or-later & Corresponding Source',
    detail:
      'FUSE is free software licensed under GPL-3.0-or-later. Complete Corresponding Source, lockfiles, and build scripts are published at https://github.com/KingSSIBAL/FUSE and referenced in the bundled LICENSE file.',
  },
  {
    id: 'sbom-notices',
    title: 'Bundled CycloneDX SBOM & Third-Party Notices',
    detail:
      'Portable releases ship sbom.cdx.json (CycloneDX SBOM), THIRD_PARTY_NOTICES.txt, and docs/licenses.md beside FUSE.exe for offline license and supply-chain verification.',
  },
];

export const PORTABLE_UPGRADE_STEPS: readonly string[] = [
  'Close FUSE completely and confirm no background jobs are active.',
  'Verify the new FUSE-win-x64.zip SHA-256 hash offline (Get-FileHash -Algorithm SHA256) before extracting.',
  'Extract the new release into a clean folder without modifying your existing .fuse project folders.',
  'If running in portable mode (portable.flag beside FUSE.exe), copy portable.flag and your .\\data\\ folder into the new release folder, then launch FUSE.exe.',
];

export function buildBibtexCitation(version: string): string {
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

export function buildSystemSummary(params: {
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
