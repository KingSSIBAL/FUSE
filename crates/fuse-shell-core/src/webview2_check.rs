//! Windows 10 LTSC and air-gapped `WebView2` pre-launch detection and offline guidance.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::boot_log::record_startup_error;
use crate::paths::{find_drop_in_webview2_dir, is_noninteractive, resolve_logs_dir};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Test seam environment variable that forces `WebView2` detection to report missing.
pub const SIMULATE_MISSING_WEBVIEW2_ENV: &str = "FUSE_SIMULATE_MISSING_WEBVIEW2";

/// Native dialog title displayed when `WebView2` cannot be located at startup.
pub const WEBVIEW2_MISSING_TITLE: &str = "FUSE - Microsoft Edge WebView2 Runtime Required";

/// Windows registry keys queried for the Evergreen `WebView2` Runtime `pv` version value.
pub const EVERGREEN_REGISTRY_KEYS: [&str; 3] = [
    r"HKLM\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
    r"HKLM\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
    r"HKCU\Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
];

/// PowerShell script invoking Win32 `MessageBox` with message and title sourced solely from env vars.
const MESSAGEBOX_PS_SCRIPT: &str = "Add-Type -AssemblyName System.Windows.Forms; \
[void][System.Windows.Forms.MessageBox]::Show(\
$env:FUSE_DIALOG_MESSAGE, $env:FUSE_DIALOG_TITLE, \
[System.Windows.Forms.MessageBoxButtons]::OK, \
[System.Windows.Forms.MessageBoxIcon]::Error)";

/// Detected `WebView2` runtime source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WebView2Runtime {
    /// Drop-in Fixed Version runtime from `<exe_dir>\WebView2` or `FUSE_WEBVIEW2_DIR`.
    DropIn(PathBuf),
    /// Evergreen `WebView2` Runtime registered under `EdgeUpdate\Clients`.
    EvergreenRegistry { key: String, version: String },
    /// Evergreen `WebView2` Runtime located under a standard Windows install directory.
    EvergreenPath(PathBuf),
}

/// Return `true` when `raw` is a dot-separated numeric version containing at least one non-zero digit.
#[must_use]
pub fn is_valid_webview2_version(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let mut has_nonzero = false;
    for part in trimmed.split('.') {
        if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        if part.bytes().any(|b| b != b'0') {
            has_nonzero = true;
        }
    }
    has_nonzero
}

/// Parse a valid non-zero `pv` version string from `reg.exe query <key> /v pv` stdout.
#[must_use]
pub fn parse_reg_query_pv(stdout: &str) -> Option<String> {
    for line in stdout.lines() {
        let mut tokens = line.split_ascii_whitespace();
        let (Some(name), Some(reg_type), Some(value)) =
            (tokens.next(), tokens.next(), tokens.next())
        else {
            continue;
        };
        if name.eq_ignore_ascii_case("pv")
            && reg_type.to_ascii_uppercase().starts_with("REG_")
            && is_valid_webview2_version(value)
        {
            return Some(value.to_string());
        }
    }
    None
}

/// Check whether `dir` or an immediate version subdirectory contains `msedgewebview2.exe`.
#[must_use]
pub fn find_webview2_exe_in_dir(dir: &Path) -> Option<PathBuf> {
    if dir.join("msedgewebview2.exe").is_file() {
        return Some(dir.to_path_buf());
    }
    let entries = fs::read_dir(dir).ok()?;
    let mut subdirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    subdirs.sort();
    subdirs
        .into_iter()
        .find(|sub| sub.join("msedgewebview2.exe").is_file())
}

/// Collect standard Windows Evergreen `WebView2` installation directories from environment variables.
#[must_use]
pub fn default_evergreen_install_dirs() -> Vec<PathBuf> {
    ["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"]
        .into_iter()
        .filter_map(|var| std::env::var(var).ok())
        .filter(|val| !val.trim().is_empty())
        .map(|base| {
            PathBuf::from(base)
                .join("Microsoft")
                .join("EdgeWebView")
                .join("Application")
        })
        .collect()
}

/// Default Windows system root fallback when `SystemRoot` is absent or invalid.
const DEFAULT_WINDOWS_SYSTEM_ROOT: &str = r"C:\Windows";

fn is_local_windows_drive_root(raw: &str) -> bool {
    let b = raw.as_bytes();
    (b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && matches!(b[2], b'\\' | b'/'))
        || crate::diagnostics::is_local_verbatim_disk_str(raw)
}

fn is_valid_system_root(raw: &str) -> bool {
    let path = Path::new(raw);
    !raw.is_empty()
        && !crate::diagnostics::is_unc_path(path)
        && is_local_windows_drive_root(raw)
        && (!cfg!(windows) || path.is_absolute())
        && !raw.split(['\\', '/']).any(|seg| seg == "..")
        && !path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
}

/// Resolve a trusted Windows executable under `%SystemRoot%` (falling back to `C:\Windows`).
#[must_use]
pub fn resolve_system_binary_with(system_root: Option<&str>, segments: &[&str]) -> PathBuf {
    let root = system_root
        .map(str::trim)
        .filter(|val| is_valid_system_root(val))
        .unwrap_or(DEFAULT_WINDOWS_SYSTEM_ROOT);
    let mut path = PathBuf::from(root);
    for seg in segments {
        path.push(seg);
    }
    path
}

/// Resolve `%SystemRoot%\System32\reg.exe` by full path to eliminate app-dir binary planting.
#[must_use]
pub fn resolve_reg_exe_path() -> PathBuf {
    let sys_root = std::env::var("SystemRoot").ok();
    resolve_system_binary_with(sys_root.as_deref(), &["System32", "reg.exe"])
}

/// Resolve `%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe` by full path.
#[must_use]
pub fn resolve_powershell_exe_path() -> PathBuf {
    let sys_root = std::env::var("SystemRoot").ok();
    resolve_system_binary_with(
        sys_root.as_deref(),
        &["System32", "WindowsPowerShell", "v1.0", "powershell.exe"],
    )
}

/// Build a hidden `reg.exe query <key> /v pv` command targeting `%SystemRoot%\System32\reg.exe`.
#[must_use]
pub fn build_reg_query_command(key: &str) -> Command {
    let mut cmd = Command::new(resolve_reg_exe_path());
    cmd.args(["query", key, "/v", "pv"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

/// Query a Windows registry key for its `pv` value using `reg.exe` without opening a console window.
#[must_use]
pub fn query_registry_pv(key: &str) -> Option<String> {
    let output = build_reg_query_command(key).output().ok()?;
    if !output.status.success() {
        return None;
    }
    parse_reg_query_pv(&String::from_utf8_lossy(&output.stdout))
}

/// Pure, deterministic `WebView2` runtime detection across drop-in, registry, and standard paths.
#[must_use]
pub fn detect_webview2_runtime_with<FReg>(
    simulate_missing: bool,
    drop_in_dir: Option<PathBuf>,
    registry_keys: &[&str],
    mut query_reg: FReg,
    evergreen_dirs: &[PathBuf],
) -> Option<WebView2Runtime>
where
    FReg: FnMut(&str) -> Option<String>,
{
    if simulate_missing {
        return None;
    }
    if let Some(dir) = drop_in_dir {
        return Some(WebView2Runtime::DropIn(dir));
    }
    for key in registry_keys {
        if let Some(version) = query_reg(key).filter(|v| is_valid_webview2_version(v)) {
            return Some(WebView2Runtime::EvergreenRegistry {
                key: (*key).to_string(),
                version,
            });
        }
    }
    for dir in evergreen_dirs {
        if let Some(found) = find_webview2_exe_in_dir(dir) {
            return Some(WebView2Runtime::EvergreenPath(found));
        }
    }
    None
}

/// Format an actionable offline remediation message for Windows 10 LTSC and air-gapped machines.
#[must_use]
pub fn format_missing_webview2_message(exe_dir: Option<&Path>) -> String {
    let drop_in_target = exe_dir.map_or_else(
        || r"<FUSE_install_dir>\WebView2".to_string(),
        |dir| dir.join("WebView2").display().to_string(),
    );
    format!(
        "FUSE could not find a Microsoft Edge WebView2 Runtime on this computer.\n\n\
         This is common on Windows 10 LTSC or air-gapped machines without Evergreen WebView2.\n\n\
         Offline remediation options:\n\
         1. Extract the Microsoft Edge WebView2 Fixed Version Runtime (x64) so that \
         msedgewebview2.exe is located at:\n   {drop_in_target}\\msedgewebview2.exe\n\
         2. Or set the FUSE_WEBVIEW2_DIR environment variable to a local folder containing \
         msedgewebview2.exe.\n\
         3. Or install the Microsoft Edge WebView2 Evergreen Standalone Installer (x64).\n\n\
         Restart FUSE after placing the runtime."
    )
}

/// Build the safe hidden `powershell.exe` command that displays a native Win32 `MessageBox`.
///
/// The title and message are passed exclusively via environment variables to avoid shell escaping
/// or injection hazards while preserving `#![forbid(unsafe_code)]`.
#[must_use]
pub fn build_missing_webview2_dialog_command(title: &str, message: &str) -> Command {
    let mut cmd = Command::new(resolve_powershell_exe_path());
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-WindowStyle",
        "Hidden",
        "-Command",
        MESSAGEBOX_PS_SCRIPT,
    ])
    .env("FUSE_DIALOG_TITLE", title)
    .env("FUSE_DIALOG_MESSAGE", message)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

/// Display a native Win32 error dialog when `WebView2` is missing.
pub fn show_missing_webview2_dialog(title: &str, message: &str) {
    let _ = build_missing_webview2_dialog_command(title, message).status();
}

/// Testable pre-launch `WebView2` gate: logs startup errors and conditionally shows a native dialog.
///
/// # Errors
///
/// Returns the formatted offline remediation message when no `WebView2` runtime is detected.
pub fn ensure_webview2_available_with<FDetect, FDialog>(
    exe_dir: Option<&Path>,
    logs_dir: &Path,
    noninteractive: bool,
    detect: FDetect,
    show_dialog: FDialog,
) -> Result<WebView2Runtime, String>
where
    FDetect: FnOnce() -> Option<WebView2Runtime>,
    FDialog: FnOnce(&str, &str),
{
    if let Some(runtime) = detect() {
        return Ok(runtime);
    }
    let message = format_missing_webview2_message(exe_dir);
    record_startup_error(
        logs_dir,
        "Microsoft Edge WebView2 Runtime not found",
        &message,
    );
    if !noninteractive {
        show_dialog(WEBVIEW2_MISSING_TITLE, &message);
    }
    Err(message)
}

/// Verify that a drop-in or Evergreen `WebView2` runtime is available before initializing Tauri.
///
/// Respects `FUSE_SIMULATE_MISSING_WEBVIEW2=1` as a deterministic test seam and suppresses the
/// blocking Win32 dialog only when `FUSE_NONINTERACTIVE` is explicitly set (`"1"` or `"true"`).
///
/// # Errors
///
/// Returns the formatted remediation message after recording it to `startup_error.log`.
pub fn ensure_webview2_available() -> Result<WebView2Runtime, String> {
    let simulate_missing = std::env::var(SIMULATE_MISSING_WEBVIEW2_ENV)
        .ok()
        .is_some_and(|val| matches!(val.trim(), "1" | "true" | "TRUE"));
    let current_exe = std::env::current_exe().ok();
    let exe_dir = current_exe.as_deref().and_then(Path::parent);
    let drop_in = find_drop_in_webview2_dir(current_exe.as_deref());
    let evergreen_dirs = default_evergreen_install_dirs();
    let logs_dir = resolve_logs_dir();
    let noninteractive = is_noninteractive();

    ensure_webview2_available_with(
        exe_dir,
        &logs_dir,
        noninteractive,
        || {
            detect_webview2_runtime_with(
                simulate_missing,
                drop_in,
                &EVERGREEN_REGISTRY_KEYS,
                query_registry_pv,
                &evergreen_dirs,
            )
        },
        show_missing_webview2_dialog,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_system_binary_uses_system_root_and_falls_back_to_c_windows() {
        let reg = resolve_system_binary_with(Some(r"D:\WinSys"), &["System32", "reg.exe"]);
        assert_eq!(
            reg,
            PathBuf::from(r"D:\WinSys").join("System32").join("reg.exe")
        );

        let ps = resolve_system_binary_with(
            Some(r"  C:\Windows  "),
            &["System32", "WindowsPowerShell", "v1.0", "powershell.exe"],
        );
        assert_eq!(
            ps,
            PathBuf::from(r"C:\Windows")
                .join("System32")
                .join("WindowsPowerShell")
                .join("v1.0")
                .join("powershell.exe")
        );

        let fallback_none = resolve_system_binary_with(None, &["System32", "reg.exe"]);
        assert_eq!(
            fallback_none,
            PathBuf::from(r"C:\Windows")
                .join("System32")
                .join("reg.exe")
        );

        let fallback_blank = resolve_system_binary_with(Some("   "), &["System32", "reg.exe"]);
        assert_eq!(
            fallback_blank,
            PathBuf::from(r"C:\Windows")
                .join("System32")
                .join("reg.exe")
        );

        for rejected in [
            r"\\evil\share\Windows",
            "//evil/share/Windows",
            r"\\?\UNC\evil\share\Windows",
            r"\??\UNC\evil\share\Windows",
            r"\\.\pipe\evil",
            r"\Windows",
            "C:Windows",
            r".\planted",
            "Windows",
            r"C:\Windows\..\evil",
            "C:/Windows/../evil",
        ] {
            let fallback = resolve_system_binary_with(Some(rejected), &["System32", "reg.exe"]);
            assert_eq!(
                fallback,
                PathBuf::from(r"C:\Windows")
                    .join("System32")
                    .join("reg.exe"),
                "expected fallback for untrusted SystemRoot {rejected:?}"
            );
        }

        let verbatim_local =
            resolve_system_binary_with(Some(r"\\?\D:\WinSys"), &["System32", "reg.exe"]);
        assert_eq!(
            verbatim_local,
            PathBuf::from(r"\\?\D:\WinSys")
                .join("System32")
                .join("reg.exe")
        );

        assert!(is_local_windows_drive_root(r"C:\Windows"));
        assert!(is_local_windows_drive_root("C:/Windows"));
        assert!(is_local_windows_drive_root(r"\\?\D:\WinSys"));
        assert!(!is_local_windows_drive_root("C:"));
        assert!(!is_local_windows_drive_root(r"1:\Windows"));
        assert!(!is_local_windows_drive_root(r"CA\Windows"));
        assert!(!is_local_windows_drive_root("C:Windows"));
    }

    #[test]
    fn commands_target_full_system32_executables() {
        let reg_cmd = build_reg_query_command(EVERGREEN_REGISTRY_KEYS[0]);
        assert_eq!(reg_cmd.get_program(), resolve_reg_exe_path().as_os_str());
        let reg_path = Path::new(reg_cmd.get_program());
        assert!(reg_path.ends_with(Path::new("System32").join("reg.exe")));

        let ps_cmd = build_missing_webview2_dialog_command("title", "msg");
        assert_eq!(
            ps_cmd.get_program(),
            resolve_powershell_exe_path().as_os_str()
        );
        let ps_path = Path::new(ps_cmd.get_program());
        assert!(ps_path.ends_with(
            Path::new("System32")
                .join("WindowsPowerShell")
                .join("v1.0")
                .join("powershell.exe")
        ));
    }
}
