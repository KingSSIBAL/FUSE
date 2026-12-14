# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.9.x` | :white_check_mark: Yes |
| `< 0.9.0` | :x: No |

### `1.0.x` GA Support Policy

Once `v1.0.0` reaches General Availability, the `1.0.x` release line will be maintained from the `release/1.0` branch:

- **Security & Critical Data-Integrity Fixes:** Backported to `release/1.0` and shipped as signed `v1.0.x` patch releases with updated SHA-256 checksums, CycloneDX SBOMs, and SLSA provenance attestations.
- **Pre-`1.0` Releases:** `0.x` builds transition to end-of-life once `1.0.0` GA ships; users should upgrade to the latest `1.0.x` patch release.
- **Upgrade Path:** All `1.0.x` patch releases preserve backwards-compatible `.fuse` project workspaces (`project.sqlite` WAL + Parquet caches).

## Offline Threat Model

FUSE is an offline Windows x64 desktop workbench designed for sensitive record-linkage datasets (healthcare, public-sector, and institutional PII).

### In-Scope Threats & Mitigations

- **Unintended Network Egress (`NFR-S1`):** WebView2 launches with `--disable-background-networking` and a W3C CSP Level 3 policy (`default-src 'self'; script-src 'self'; frame-src http://127.0.0.1:*` solely for the local `slt.js` viewer). DuckDB sets `autoinstall_known_extensions=false`, `autoload_known_extensions=false`, and `allow_community_extensions=false`. Automated verification (`tools/smoke_zero_egress.ps1`) asserts 0 non-loopback TCP/UDP packets across the full offline pipeline.
- **Localhost API Unauthorized Access:** The embedded Python sidecar binds exclusively to `127.0.0.1` on an ephemeral port (`--port 0`) and enforces a per-session 256-bit cryptographically random Bearer token (`FUSED_TOKEN`) on every authenticated route.
- **App-Directory Binary Planting & Read-Only Install Safety:** Native Windows helpers invoked by the Tauri shell (`reg.exe`, `powershell.exe`) resolve full `%SystemRoot%\System32` paths rather than searching the current working directory. The Rust `Supervisor` enforces `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`, and `PYTHONUTF8=1` on the spawned sidecar so read-only `Program Files` installations never write `.pyc` files.
- **Tampered Bundled Extensions:** Bundled `.duckdb_extension` binaries (`excel`, `splink_udfs`) are SHA-256 verified against pinned digests (`tools/pins.toml`) at runtime before `LOAD`.
- **Orphaned Processes & Concurrent Project Corruption:** The `#![forbid(unsafe_code)]` Rust shell supervises the Python sidecar inside a Win32 Job Object (`KILL_ON_JOB_CLOSE`), acquires exclusive Win32 `LockFileEx` project locks (`.fuse.lock`), validates `event.source`, a 128-bit `nonce`, and `scores_visible` on the `slt.js` iframe `postMessage` bridge, and offers OWASP formula sanitization on CSV/`.xlsx` exports.

### Out-of-Scope Threats

- **Compromised Local OS / Administrator Account:** A malicious process running as the same Windows user or `SYSTEM` can inspect local memory, environment variables, or unencrypted `.fuse` workspace files on disk. Protect sensitive `.fuse` directories with BitLocker / NTFS ACLs.
- **Physical Access & Evil-Maid Attacks:** Disk-at-rest encryption and Windows host hardening are the responsibility of the operator's IT environment.
- **Third-Party Upstream OS / WebView2 Vulnerabilities:** Managed via Windows Update / Evergreen WebView2 (or offline Fixed-Version WebView2 runtime updates on air-gapped LTSC hosts).

## Verifying Releases

Every `v1.0.x` GA release publishes Authenticode-signed Windows binaries (certificate by SignPath Foundation via SignPath.io; see [Code Signing Policy](#code-signing-policy)), SHA-256 checksums, a CycloneDX v1.6 SBOM, and GitHub Attestations (SLSA Build Provenance + SBOM) on [GitHub Releases](https://github.com/KingSSIBAL/FUSE/releases).

### 1. Verify SHA-256 Checksums (`CHECKSUMS.txt`)

```powershell
Get-Content CHECKSUMS.txt | ForEach-Object {
    $expected, $file = $_ -split '\s+', 2
    $actual = (Get-FileHash -LiteralPath $file.Trim() -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected.ToLowerInvariant()) { throw "Checksum mismatch: $file" }
    Write-Host "OK: $file"
}
```

### 2. Verify Windows Authenticode Signature & RFC 3161 Timestamp

```powershell
Get-AuthenticodeSignature -LiteralPath .\FUSE-1.0.0-win-x64-setup.exe, .\FUSE-1.0.0-win-x64.msi |
    Format-Table Path, Status, @{Name='Signer';Expression={$_.SignerCertificate.Subject}}, @{Name='Timestamp';Expression={$_.TimeStamperCertificate.Subject}} -AutoSize
```

### 3. Verify SLSA Build Provenance & CycloneDX SBOM Attestations

```powershell
# Verify SLSA v1 build provenance attestation
gh attestation verify FUSE-1.0.0-win-x64.zip --repo KingSSIBAL/FUSE
gh attestation verify FUSE-1.0.0-win-x64-setup.exe --repo KingSSIBAL/FUSE
gh attestation verify FUSE-1.0.0-win-x64.msi --repo KingSSIBAL/FUSE

# Verify CycloneDX SBOM attestation
gh attestation verify FUSE-1.0.0-win-x64.zip --repo KingSSIBAL/FUSE --predicate-type https://cyclonedx.org/bom
```

## Code Signing Policy

Free code signing provided by SignPath.io, certificate by SignPath Foundation. SignPath Foundation HSM cutover is scheduled for ~`2026-12-29`; pre-cutover `v0.9.x` builds are unsigned previews.

- **Official Distribution:** Signed Windows binaries are published exclusively on [GitHub Releases](https://github.com/KingSSIBAL/FUSE/releases).
- **Isolated CI Provenance:** Builds and signing requests originate exclusively from the isolated [`.github/workflows/release.yml`](.github/workflows/release.yml) workflow on tagged commits reachable from `main` or `release/*`, paired with SLSA Build L2 provenance and CycloneDX SBOM attestations.
- **HSM Key Custody:** The private signing key is generated and stored solely inside SignPath Foundation's managed Hardware Security Module (HSM) and is never exported to developer machines or CI runners.
- **Team Roles & MFA:** Committer, Reviewer, and Approver roles are enforced with multi-factor authentication (MFA) for maintainer Reijel C. Agub (`@KingSSIBAL`).
- **Privacy & Zero Telemetry:** FUSE is strictly offline-first with zero telemetry, zero analytics, zero auto-updaters, and zero non-loopback network egress (`NFR-S1`); binaries do not transfer personal data to external servers.

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, report vulnerabilities confidentially using **GitHub Private Vulnerability Reporting**:

1. Navigate to the repository's **Security** tab on GitHub.
2. Select **Advisories** and click **Report a vulnerability**.
3. Provide a clear description of the issue, affected version (`0.9.x`), reproduction steps or proof of concept, and potential impact.

### Disclosure SLA

- **Acknowledgement:** Within **72 hours** of report submission.
- **Initial Triage & Severity Assessment:** Within **7 days**, including confirmation of scope and target remediation timeline.
- **Coordinated Disclosure:** We coordinate fix releases (`v1.0.x` patch + GitHub Security Advisory / CVE assignment where warranted) before public disclosure; please allow reasonable remediation time prior to publishing details.
