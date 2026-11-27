# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | :white_check_mark: Yes |
| `< 0.1.0` | :x: No |

## Offline Desktop Security Model

FUSE is an offline Windows x64 desktop workbench designed for sensitive record-linkage datasets. Its security architecture enforces strict local isolation:

- **Zero Runtime Network Calls:** WebView2 launches with `--disable-background-networking` and a W3C CSP Level 3 policy (`frame-src http://127.0.0.1:*` only for the local `slt.js` viewer). DuckDB disables remote extension downloads (`autoinstall_known_extensions=false`, `autoload_known_extensions=false`) and loads only bundled, SHA-256-pinned extensions.
- **Localhost API Authentication:** The embedded Python sidecar binds exclusively to `127.0.0.1` on an ephemeral port (`--port 0`) and requires a per-session cryptographically random Bearer token (`FUSED_TOKEN`) on every authenticated API request.
- **Process Supervision:** The Tauri Rust shell (`#![forbid(unsafe_code)]`) supervises the Python sidecar inside a Win32 Job Object (`win32job` with `KILL_ON_JOB_CLOSE`) to prevent orphaned background processes after exit or crash.
- **Sandboxed Iframe Bridge:** The Splink Labelling Tool (`slt.js`) bridge validates `event.source`, a 128-bit per-session `nonce`, and `scores_visible` state on every `postMessage` exchange.
- **Project Locking & Export Hygiene:** Exclusive Win32 `LockFileEx` locks (`.fuse.lock`) prevent concurrent project corruption, CSV/XLSX exports support OWASP formula sanitization, and portable releases publish SHA-256 checksums, CycloneDX v1.6 SBOMs, and SLSA build provenance attestations.

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, report vulnerabilities confidentially using **GitHub Private Vulnerability Reporting**:

1. Navigate to the repository's **Security** tab on GitHub.
2. Select **Advisories** and click **Report a vulnerability**.
3. Provide a clear description of the issue, affected version (`0.1.x`), reproduction steps or proof of concept, and potential impact.

We aim to acknowledge new reports within **72 hours** and provide an initial assessment and remediation plan within **7 days**. Please allow reasonable time for a coordinated fix and advisory publication before public disclosure.
