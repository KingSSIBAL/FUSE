# FUSE Troubleshooting Guide

Practical fixes for Windows installation, offline WebView2 runtimes, workspace locks, low-RAM disk spill, read-only permissions, and PII-scrubbed diagnostics.

---

## 1. Windows SmartScreen ("Windows protected your PC")

If Windows SmartScreen warns on an unsigned preview build or freshly downloaded installer:

1. Verify the file's SHA-256 checksum against the release `CHECKSUMS.txt` / `.sha256` sidecar using PowerShell:
   ```powershell
   Get-FileHash .\FUSE-<version>-win-x64.zip -Algorithm SHA256
   ```
   *(Versioned release artifacts from `v0.7.0+` also include RFC 3161 Authenticode signatures and SLSA build provenance attestations.)*
2. Right-click the downloaded `.zip` **before extracting** → **Properties** → check **Unblock** → **Apply** → extract.
3. On an already-extracted SmartScreen dialog, click **More info** → **Run anyway** (only after confirming the SHA-256 digest matches).

---

## 2. Windows 10 LTSC / Air-Gapped Systems Missing WebView2

FUSE uses the Windows OS **Evergreen WebView2 Runtime** by default. On Windows 10 LTSC or locked-down air-gapped machines where Evergreen WebView2 is absent, `FUSE.exe` (`webview2_check.rs`) runs a pre-launch check and shows a native dialog (`FUSE - Microsoft Edge WebView2 Runtime Required`) instead of failing silently.

**Offline Fix (No Internet Required on Target Machine):**

1. On an internet-connected workstation, download the **Microsoft Edge WebView2 Fixed Version (x64)** `.cab` archive from Microsoft's WebView2 distribution page and extract it (`expand.exe <archive>.cab -F:* <dest>`).
2. Deploy the extracted runtime (containing `msedgewebview2.exe`) using **either** method:
   - **Drop-in folder beside `FUSE.exe`:** Copy the extracted folder to `<exe_dir>\WebView2\` so `<exe_dir>\WebView2\msedgewebview2.exe` (or `<exe_dir>\WebView2\<version>\msedgewebview2.exe`) exists.
   - **Explicit local directory override:** Set the environment variable `FUSE_WEBVIEW2_DIR` to the local fixed-version directory path (relative paths and `\\server\share` UNC paths are intentionally rejected for security).

---

## 3. Antivirus False Positives on Embedded Python / Native Wheels

Because FUSE bundles a standalone `python.exe`, DuckDB (`duckdb.pyd` + bundled extensions), and PyArrow native DLLs inside a single desktop directory, heuristic antivirus scanners occasionally quarantine `python.exe` or slow cold-start imports.

- **Verify integrity first:** Confirm `python.exe` and `python312.dll` carry valid Python Software Foundation (PSF) Authenticode signatures and match `CHECKSUMS.txt`.
- **Recommended action:** Add an exclusion for the FUSE install directory (e.g., `C:\Program Files\FUSE` or your portable folder) in Windows Defender / endpoint security rather than disabling real-time protection globally.

---

## 4. Stale `.fuse.lock` ("Project is already open" / Lock Conflict)

FUSE acquires an OS-level Win32 `LockFileEx` exclusive handle on `<project>/.fuse.lock` whenever a workspace is open to prevent concurrent SQLite/Parquet corruption.

- **Cause:** A hard power loss, forced process kill, or lingering process left `.fuse.lock` behind, or another FUSE instance already holds the workspace open.
- **Fix:**
  1. Open Task Manager and confirm no `FUSE.exe` or child `python.exe` process is still running.
  2. Delete the stale `<project>/.fuse.lock` file in File Explorer or PowerShell (`Remove-Item "<project>\.fuse.lock"`).
  3. Reopen the workspace in FUSE. *(Never delete `project.sqlite`, `project.sqlite-wal`, or `project.sqlite-shm` while a lock is held—FUSE auto-recovers WAL journals cleanly on reopen.)*

---

## 5. `4 GB` RAM Out-of-Core Spill Tuning & Low-Disk Warnings

FUSE's `MemoryGovernor` (`engine/src/fused_engine/governor.py`) configures DuckDB `:memory:` dynamically:

- `memory_limit = max(256 MiB, min(0.45 * available_ram, total_ram - 1536 MiB))`
- `threads = min(cpu_count, max(1, memory_limit // 384 MiB))`

On **`4 GB` RAM machines** or large workloads (`>= 1M` rows):

1. **Free disk space for spill:** Ensure at least `15–40 GB` of free space on the drive holding your `.fuse` project's `temp/` directory (or `%TEMP%\fused_temp`, which FUSE automatically picks if it has more free space than the project drive).
2. **Enable ARCS RCNP Meta-Blocking:** Turn on **`arcs_rcnp`** under **Stage 2 → Blocking Rules** to prune redundant candidate pairs before scoring.
3. **Close background memory hogs** before running **Predict & Cluster** so `available_ram` stays above the `600 MiB` low-memory threshold (`is_low_memory()`).
4. **Watch the `1,048,575`-row Excel limit:** For large exports, choose **Parquet** or **CSV** instead of `.xlsx`.

---

## 6. Read-Only `C:\Program Files\FUSE\` vs. `portable.flag`

FUSE supports two filesystem layouts (`apps/desktop/src-tauri/src/paths.rs`):

| Mode | Trigger | Where State, Logs & WebView2 Data Are Written |
| :--- | :--- | :--- |
| **Standard Installed Mode** *(per-machine / `Program Files`)* | No `portable.flag` beside `FUSE.exe` | **Zero writes to `<exe_dir>`** (`PYTHONDONTWRITEBYTECODE=1`). App data, logs, and `WebView2Data` go to `%APPDATA%\FUSE\` (or `FUSED_DATA_DIR` / `FUSE_LOG_DIR`). Works under strict read-only NTFS ACLs. |
| **Portable USB / Self-Contained Mode** | Empty file named `portable.flag` placed beside `FUSE.exe` (or `FUSE_PORTABLE_DIR` set) | All app data, logs, temp spill, and WebView2 profile write to `<exe_dir>\data\`, leaving `%APPDATA%` untouched. |

- **Symptom:** FUSE fails to write settings in portable mode when placed inside a read-only folder such as `C:\Program Files\FUSE\`.
- **Fix:** Remove `portable.flag` when installing into `C:\Program Files\FUSE\`, **or** move the portable folder to a user-writable directory (e.g., `D:\Tools\FUSE\` or a USB drive) if you want `portable.flag` self-containment.

---

## 7. Exporting a PII-Scrubbed Diagnostics Bundle

When reporting a bug or crash, never attach raw CSVs or `project.sqlite` files containing sensitive records. Instead, generate a **PII-scrubbed diagnostics `.zip` bundle** from inside FUSE (**About / Diagnostics → Export Diagnostics Bundle**):

- **What Is Included:** Tailed engine & boot logs, hardware/governor telemetry, active project metadata summary, and non-sensitive configuration state.
- **Automatic Rust-Side Redaction (`apps/desktop/src-tauri/src/diagnostics/`):** Before archiving, the Rust diagnostics collector strips `FUSED_TOKEN` / `Bearer` secrets, email addresses, SSNs, Windows/UNC OS usernames (`C:\Users\<REDACTED_USER>`), and SQL string literals (`sql_redact.rs`), and rejects UNC/relative target paths (`..` or `\\server\share`) to prevent SMB/NTLM credential leaks.
- **Inspect Before Sharing:** Unzip and inspect the generated archive locally if your organization requires a second compliance check before uploading it to a GitHub issue.
