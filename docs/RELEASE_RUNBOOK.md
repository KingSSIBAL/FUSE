# FUSE Release & Hotfix Runbook

Runbook for cutting, signing, verifying, soaking, publishing, and patching FUSE Windows x64 releases (`v0.9.0`, `v1.0.0-rc1`, `v1.0.0`, and `v1.0.x`).

All PowerShell commands below run from the repository root using Windows PowerShell 5.1 (`powershell.exe`) or PowerShell 7 (`pwsh`).

---

## 1. Pre-Release Quality & Security Gate

Run the full verification suite on a clean tree before bumping versions or cutting a tag:

```powershell
# Full Python + Drift + UI + Rust gate (coverage >=90% Py, >=95%/90% UI, >=90% Rust; bundle <=300 KB)
uv run --frozen --directory engine just --justfile ../Justfile check
# Equivalent standalone wrapper:
# powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/ci_local.ps1

# Formal mathematical verification (Z3/SymPy/SciPy/mpmath proofs)
uv run --frozen --directory engine just --justfile ../Justfile verify-formal

# Low-memory spill & Splink accuracy integration suites
uv run --frozen --directory engine pytest tests/integration -m "lowmem or accuracy" --tb=short -q

# Playwright Chromium E2E + native Tauri WebView2 E2E (requires msedgedriver + tauri-driver)
uv run --frozen --directory engine just --justfile ../Justfile e2e
uv run --frozen --directory engine just --justfile ../Justfile e2e-tauri

# Supply-chain vulnerability audit (cargo-deny, pip-audit, pnpm audit) + runtime footprint ceiling (<=200 MiB)
uv run --frozen --directory engine just --justfile ../Justfile audit
uv run --frozen --directory engine python ../tools/check_drift.py --runtime-footprint
uv run --frozen --directory engine python ../tools/check_splink_compat.py
```

### Touched-File Mutation Gate (`>= 90%` Kill Rate on `main..HEAD`)

```powershell
# Python (Cosmic Ray diff-scoped)
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File tools/run_mutation.ps1 -Diff main..HEAD

# TypeScript (Stryker scoped to touched UI files)
uv run --frozen --directory engine just --justfile ../Justfile mutate-ui "apps/desktop/src/path/to/changed.tsx"

# Rust (cargo-mutants diff-scoped)
uv run --frozen --directory engine just --justfile ../Justfile mutate-rust "main..HEAD"
```

### Runtime Security Smokes (Against Staged `dist\FUSE`)

After staging a portable build (`tools/build_portable.ps1`):

```powershell
# 1. Read-only Program Files NTFS ACL smoke (proves zero writes inside install dir, including zero .pyc writes)
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File tools/smoke_readonly_ntfs.ps1 -StageDir dist\FUSE

# 2. Zero-egress smoke (NFR-S1: asserts 0 non-loopback TCP/UDP packets across all 12 offline stages)
# Run in an elevated Administrator PowerShell to enforce Windows Firewall block rules + ETW Microsoft-Windows-TCPIP:
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File tools/smoke_zero_egress.ps1 -StageDir dist\FUSE -RequireFirewallAudit
# Non-admin dry-run / engine-venv sanity check:
# powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File tools/smoke_zero_egress.ps1 -UseEngineVenv -DryRun
```

---

## 2. Version Bump, Changelog & Drift Verification

`tools/bump_version.py` accepts strict `X.Y.Z` (e.g., `0.9.0`, `1.0.0`, `1.0.1`) or `X.Y.Z-rcN` (`N >= 1`, e.g., `1.0.0-rc1`) and atomically updates all 20 tracked version files:

| Target Format | Updated Files | Example (`1.0.0-rc1`) |
| :--- | :--- | :--- |
| SemVer (`X.Y.Z` / `X.Y.Z-rcN`) | `package.json`, `apps/desktop/package.json`, `Cargo.toml`, `crates/fuse-shell-core/Cargo.toml`, `Cargo.lock`, `tauri.conf.json`, `CITATION.cff`, `THIRD_PARTY_NOTICES.txt`, `.github/ISSUE_TEMPLATE/bug_report.yml`, `site/*.html`, `site/assets/citation-studio.js` | `1.0.0-rc1` |
| PEP-440 | `engine/pyproject.toml`, `engine/uv.lock`, `engine/src/fused_engine/__init__.py` | `1.0.0rc1` |
| Win32 4-part numeric | `apps/desktop/src-tauri/windows-app-manifest.xml` | `1.0.0.0` |
| Support series | `SECURITY.md` (`major.minor.x` / `< major.minor.0`) | `1.0.x` / `< 1.0.0` |

### Step-by-Step Bump Flow

```powershell
$Version = "1.0.0-rc1"   # or "0.9.0", "1.0.0", "1.0.1"
$Date    = (Get-Date).ToUniversalTime().ToString("yyyy-MM-dd")

# 1. Dry-run first (verifies patterns, leaves working tree untouched)
uv run --frozen --directory engine python ../tools/bump_version.py $Version --date $Date --dry-run

# 2. Live atomic bump (also runs scripts/generate_client.ps1 unless --skip-client-gen is passed)
uv run --frozen --directory engine python ../tools/bump_version.py $Version --date $Date
```

3. Update `CHANGELOG.md` by adding a top section heading matching `## [<version>] - <YYYY-MM-DD>` with release notes.
4. Verify changelog extraction, contract/version parity, and the offline academic site:

```powershell
# Extract release notes from CHANGELOG.md (strict X.Y.Z or X.Y.Z-rcN releases)
uv run --frozen --directory engine python ../tools/release_notes.py extract-changelog `
  --version $Version --changelog ../CHANGELOG.md --output ../dist/release_notes.md

# Full contract, OpenAPI, Orval, SBOM, DuckDB extension SHA-256, and version parity check
uv run --frozen --directory engine python ../tools/check_drift.py
# Python-only parity + OpenAPI check (no Node/pnpm required):
# uv run --frozen --directory engine python ../tools/check_drift.py --openapi-only

# Offline academic portal & CITATION.cff integrity check
uv run --frozen --directory engine python ../tools/check_academic_site.py
```

Commit the version bump and `CHANGELOG.md` updates and merge to `main` before tagging.

---

## 3. Tagging, Optional Signing & 14-Day RC Freeze Policy

### Optional Signing Secrets (`.github/workflows/release.yml`)

Signing is deferred; when ready to enable Authenticode signing, configure one of the following credential sets in GitHub Repository Secrets:

- **Azure Trusted Signing (recommended):**
  - `AZURE_SIGNING_ENDPOINT`
  - `AZURE_SIGNING_ACCOUNT`
  - `AZURE_SIGNING_PROFILE`
  - `AZURE_TENANT_ID`
  - `AZURE_CLIENT_ID`
  - `AZURE_CLIENT_SECRET`
- **PFX or Certificate Store fallback:**
  - `FUSE_SIGNING_PFX_PATH` + `FUSE_SIGNING_PFX_PASSWORD` (imported transiently into `Cert:\CurrentUser\My` and removed in `finally`), **or**
  - `FUSE_SIGNING_CERT_THUMBPRINT` (optional `FUSE_SIGNING_CERT_STORE`)

### Deferred `v1.*` Signing Policy

- Authenticode signing is deferred until SignPath or a signing certificate is configured. If signing secrets are absent, `.github/workflows/release.yml` falls back to unsigned `[DRY-RUN]` packaging even on `v1.*` tags.
- Whenever signing credentials are configured on any `v*` tag, `build_portable.ps1` passes `-RequireSignature` and `release.yml` runs `tools/sign_artifacts.ps1 -VerifyOnly` on `dist/FUSE/FUSE.exe`, `FUSE-<ver>-win-x64-setup.exe`, and `FUSE-<ver>-win-x64.msi`.
- `release.yml` also enforces tag-to-`package.json` parity (`v<version>`) and branch ancestry against `origin/main` or `origin/release/<major>.<minor>`.

### Cutting Release Tags

```powershell
# Ensure local HEAD is the merged commit on origin/main
git fetch origin
git checkout main
git pull --ff-only origin main

# Cut and push signed/annotated tag (example: v1.0.0-rc1 or v1.0.0)
git tag -a v1.0.0-rc1 -m "FUSE v1.0.0-rc1"
git push origin v1.0.0-rc1
```

### 14-Day `v1.0.0-rc1` Freeze Policy

- Cut `release/1.0` at `v1.0.0-rc1` and enter a **14-day stabilization freeze**.
- During the freeze, only Sev-1/Sev-2 bugfixes, security patches, and documentation typos may merge to `release/1.0`.
- Complete the clean-VM / air-gapped LTSC soak matrix (Section 5) and Microsoft Defender / SmartScreen submission (Section 6) during the freeze.
- Promote to `v1.0.0` GA only after 14 consecutive days with zero open Sev-1/Sev-2 regressions.

---

## 4. Post-Build Artifact Verification

Download all assets from the GitHub Release (or `fuse-release-artifacts` workflow artifact) into a local directory (`.\release-verify`) and run every check below:

```powershell
$Ver = "1.0.0"   # e.g. 0.9.0, 1.0.0-rc1, 1.0.0
Set-Location .\release-verify

# 1. Verify SHA-256 checksums (CHECKSUMS.txt + per-file .sha256 sidecars)
Get-Content CHECKSUMS.txt | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | ForEach-Object {
    $expected, $file = $_ -split '\s+', 2
    $file = $file.Trim()
    $actual = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected.ToLowerInvariant()) { throw "CHECKSUMS.txt mismatch: $file" }
    $sidecar = (Get-Content -LiteralPath "$file.sha256" -Raw).Trim()
    if ($sidecar -ne $_.Trim()) { throw "Sidecar mismatch: $file.sha256" }
    Write-Host "SHA256 OK: $file"
}

# 2. Verify Authenticode signatures and RFC 3161 timestamps (only when signing secrets are configured)
Get-AuthenticodeSignature -LiteralPath ".\FUSE-$Ver-win-x64-setup.exe", ".\FUSE-$Ver-win-x64.msi" |
    ForEach-Object {
        if ($_.Status -ne "Valid") { throw "Invalid Authenticode signature on $($_.Path): $($_.Status)" }
        if (-not $_.TimeStamperCertificate) { throw "Missing RFC 3161 timestamp on $($_.Path)" }
        $_
    } | Format-Table Path, Status,
        @{Name="Signer"; Expression={$_.SignerCertificate.Subject}},
        @{Name="Timestamp"; Expression={$_.TimeStamperCertificate.Subject}} -AutoSize

# Also extract FUSE.exe from portable zip and verify its Authenticode signature
Expand-Archive -LiteralPath ".\FUSE-$Ver-win-x64.zip" -DestinationPath ".\unzipped" -Force
$exeSig = Get-AuthenticodeSignature -LiteralPath ".\unzipped\FUSE\FUSE.exe"
if ($exeSig.Status -ne "Valid" -or -not $exeSig.TimeStamperCertificate) {
    throw "Invalid Authenticode signature on portable FUSE.exe: $($exeSig.Status)"
}

# 3. Verify GitHub Attestations (SLSA Build L2 provenance + CycloneDX SBOM)
gh attestation verify "FUSE-$Ver-win-x64.zip" --repo KingSSIBAL/FUSE
gh attestation verify "FUSE-$Ver-win-x64-setup.exe" --repo KingSSIBAL/FUSE
gh attestation verify "FUSE-$Ver-win-x64.msi" --repo KingSSIBAL/FUSE

gh attestation verify "FUSE-$Ver-win-x64.zip" --repo KingSSIBAL/FUSE --predicate-type https://cyclonedx.org/bom
gh attestation verify "FUSE-$Ver-win-x64-setup.exe" --repo KingSSIBAL/FUSE --predicate-type https://cyclonedx.org/bom
gh attestation verify "FUSE-$Ver-win-x64.msi" --repo KingSSIBAL/FUSE --predicate-type https://cyclonedx.org/bom

# 4. Verify GPL-3.0 legal bundle & Corresponding Source notice inside portable archive
foreach ($req in @("LICENSE", "THIRD_PARTY_NOTICES.txt", "docs\licenses.md", "sbom.cdx.json")) {
    $p = Join-Path ".\unzipped\FUSE" $req
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { throw "Missing legal/SBOM file: $p" }
}
Select-String -LiteralPath ".\unzipped\FUSE\THIRD_PARTY_NOTICES.txt" -Pattern "Corresponding Source" -Quiet |
    ForEach-Object { if (-not $_) { throw "Missing Corresponding Source notice in THIRD_PARTY_NOTICES.txt" } }
Select-String -LiteralPath ".\unzipped\FUSE\THIRD_PARTY_NOTICES.txt" -Pattern "v$Ver" -Quiet |
    ForEach-Object { if (-not $_) { throw "THIRD_PARTY_NOTICES.txt version does not match v$Ver" } }
Write-Host "All artifact integrity, signature, attestation, and GPL-3.0 checks PASSED."
```

---

## 5. Clean-VM & Air-Gapped LTSC Soak Matrix

Run this matrix on fresh VM snapshots before promoting `v1.0.0-rc1` to `v1.0.0` GA. Zero Sev-1/Sev-2 defects are allowed.

### OS & Distribution Matrix

| Target OS | `.msi` (`C:\Program Files\FUSE\` Read-Only) | `-setup.exe` (Per-User NSIS) | `.zip` (Standard `%APPDATA%` + `portable.flag` USB) | WebView2 Verification |
| :--- | :---: | :---: | :---: | :--- |
| **Windows 10 22H2 x64** (clean) | [ ] | [ ] | [ ] | Evergreen WebView2 launch + cold start `<= 1.8 s` |
| **Windows 11 24H2 x64** (clean) | [ ] | [ ] | [ ] | Evergreen WebView2 launch + cold start `<= 1.8 s` |
| **Windows 10/11 LTSC x64** (air-gapped, NIC disabled) | [ ] | [ ] | [ ] | Missing-WebView2 dialog -> drop-in `WebView2/` folder & `FUSE_WEBVIEW2_DIR` env var |

### Functional, Upgrade & Scale Soak Checklist

- [ ] **Read-only install dir:** Launch `.msi`-installed `C:\Program Files\FUSE\FUSE.exe` as a standard (non-admin) user; confirm zero writes under `C:\Program Files\FUSE\` and all logs/WebView2 state land under `%APPDATA%\FUSE\`.
- [ ] **Portable USB mode:** Place an empty `portable.flag` next to `FUSE.exe` inside the extracted `.zip` folder; confirm logs and WebView2 state write alongside `FUSE.exe` with zero writes to `%APPDATA%\FUSE\`.
- [ ] **Multi-version `.fuse` workspace upgrades:** Open and test real `v0.3.0`, `v0.4.0`, `v0.6.0`, and `v0.8.0` `.fuse` workspaces in the release build; verify `manifest.json` (`1.0.0`), `PRAGMA integrity_check == ok`, preserved models/labels/reviews/clusters, post-upgrade query/predict/cluster, and clean backup.
- [ ] **Guided tutorials:** Complete both bundled `fake_1000` (deduplication) and `febrl4` (record linkage) end-to-end tutorials including clerical review (`slt.js`), diagnostics charts, and CSV/`.xlsx`/Parquet export.
- [ ] **10M-row 4 GB spill soak:** Run constrained-RAM scale benchmark and verify `Status: PASS` within the `1.35x` RSS budget and clean temp spill cleanup:
  ```powershell
  uv run --frozen --directory engine python ../tools/bench_10m_scale.py `
    --rows 10000000 --ram-limit-mb 4096 --output-json ../dist/soak_10m.json
  ```
- [ ] **In-place upgrade & clean uninstall:** Upgrade an older installed `.msi` and `-setup.exe` in place to the new version, confirm existing `.fuse` workspaces remain intact, then uninstall and verify zero leftover `FUSE.exe` / `python.exe` processes or install-dir binaries.

---

## 6. Microsoft Defender & SmartScreen Submission

Embedded-Python Windows executables can trigger heuristic SmartScreen or Defender alerts until reputation warms up. Submit release binaries **during `v0.9.0` / `v1.0.0-rc1`** (or before GA announcement):

1. Collect the binaries from the release build:
   - `FUSE.exe` (extracted from `FUSE-<ver>-win-x64.zip`)
   - `FUSE-<ver>-win-x64-setup.exe`
   - `FUSE-<ver>-win-x64.msi`
2. Open **Microsoft Security Intelligence File Submission** (`https://www.microsoft.com/en-us/wdsi/filesubmission`).
3. Sign in and select **Software developer**.
4. Upload each binary individually (up to portal size limit; include the SHA-256 hash and release URL `https://github.com/KingSSIBAL/FUSE/releases/tag/v<ver>` in notes).
5. Select **Incorrectly detected as malware/PUA** (or **SmartScreen / reputation review**), confirm Authenticode signature details (when signed), and record the submission tracking IDs.
6. After Microsoft resolves the submissions as **Clean**, verify locally on a clean Windows 11 24H2 VM:

```powershell
Update-MpSignature
Start-MpScan -ScanType CustomScan -ScanPath "$PWD\release-verify"
Get-MpThreatDetection
```

Confirm zero threat detections and clean SmartScreen launch before publishing GA.

---

## 7. `winget-pkgs` PR Procedure

`release.yml` automatically generates validated WinGet 1.6.0 manifests (`KingSSIBAL.FUSE`) and uploads them as the `fuse-winget-manifests` workflow artifact.

### Generate or Refresh Manifests Locally

```powershell
$Ver = "1.0.0"
uv run --frozen --directory engine python ../packaging/winget/generate_manifests.py `
  --version $Ver `
  --exe-path "../release-verify/FUSE-$Ver-win-x64-setup.exe" `
  --msi-path "../release-verify/FUSE-$Ver-win-x64.msi" `
  --output-dir "../release-verify/winget"
```

This writes three files under `release-verify\winget\<ver>\`:
- `KingSSIBAL.FUSE.yaml`
- `KingSSIBAL.FUSE.locale.en-US.yaml`
- `KingSSIBAL.FUSE.installer.yaml`

### Validate & Submit PR to `microsoft/winget-pkgs`

```powershell
# 1. Validate manifests with winget CLI (must pass with zero errors)
winget validate --manifest ".\release-verify\winget\$Ver"

# 2. Test local manifest install on a clean VM (requires EnableLocalManifestFiles)
# winget settings --enable LocalManifestFiles
# winget install --manifest ".\release-verify\winget\$Ver"

# 3. Copy into a fork of microsoft/winget-pkgs and open PR
# Target path: manifests/k/KingSSIBAL/FUSE/<ver>/
# Commit title: "New version: KingSSIBAL.FUSE version <ver>"
# Alternatively, use wingetcreate:
# wingetcreate submit --prtitle "New version: KingSSIBAL.FUSE version $Ver" ".\release-verify\winget\$Ver"
```

---

## 8. `release/1.0` Hotfix Branch Workflow (`v1.0.x`)

Use this workflow for post-GA security patches and critical data-integrity fixes on the `1.0.x` maintenance line (`SECURITY.md`):

```powershell
# 1. Ensure release/1.0 exists from v1.0.0 (first time only)
git fetch origin
git checkout -b release/1.0 v1.0.0
git push -u origin release/1.0

# 2. Fix on main first (or open a hotfix PR), then cherry-pick onto release/1.0
git checkout release/1.0
git pull --ff-only origin release/1.0
git cherry-pick -x <fix_commit_sha>

# 3. Bump patch version (e.g., 1.0.1), update CHANGELOG.md, and run full verification
$HotfixVer = "1.0.1"
$Date = (Get-Date).ToUniversalTime().ToString("yyyy-MM-dd")
uv run --frozen --directory engine python ../tools/bump_version.py $HotfixVer --date $Date
# Add ## [1.0.1] - <Date> section to CHANGELOG.md, then verify:
uv run --frozen --directory engine python ../tools/check_drift.py
uv run --frozen --directory engine python ../tools/check_academic_site.py
uv run --frozen --directory engine just --justfile ../Justfile check

git add -A
git commit -m "chore(release): prepare v$HotfixVer"
git push origin release/1.0
```

### Back-Merge & Tagging Note

`.github/workflows/release.yml` verifies that tagged commits are reachable from `origin/main` or `origin/release/<major>.<minor>` (e.g., `origin/release/1.0` for `v1.0.x` hotfixes). After pushing the hotfix branch, back-merge `release/1.0` into `main` so `main` keeps `CHANGELOG.md` and hotfix commits in sync:

```powershell
# Back-merge release/1.0 -> main so main keeps CHANGELOG.md and hotfix commits
# (if main has moved to 1.1.0+, resolve version-file conflicts by retaining main's newer versions)
git checkout main
git pull --ff-only origin main
git merge --no-ff release/1.0 -m "chore: back-merge release/1.0 (v$HotfixVer) into main"
git push origin main

# Tag and push v1.0.x to trigger release.yml
git checkout release/1.0
git tag -a "v$HotfixVer" -m "FUSE v$HotfixVer"
git push origin "v$HotfixVer"
```

After the `Release` workflow publishes `v1.0.x`, complete Section 4 (Artifact Verification), Section 6 (if new binaries need Defender review), and Section 7 (`winget-pkgs` PR for `v1.0.x`).
