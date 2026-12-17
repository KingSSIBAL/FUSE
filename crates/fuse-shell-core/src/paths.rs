//! Filesystem path resolution and `WebView2` environment configuration for FUSE.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::diagnostics;
use std::fs;
use std::path::{Path, PathBuf};

/// Marker file beside `FUSE.exe` that activates self-contained portable mode.
pub const PORTABLE_FLAG_FILE: &str = "portable.flag";

/// Explicit opt-in environment variable suppressing blocking native dialogs in headless/CI runs.
pub const NONINTERACTIVE_ENV: &str = "FUSE_NONINTERACTIVE";

/// Optional override root directory for headless diagnostics bundle exports under `FUSE_NONINTERACTIVE=1`.
pub const DIAGNOSTICS_EXPORT_DIR_ENV: &str = "FUSE_DIAGNOSTICS_EXPORT_DIR";

/// Return `true` when `raw` enables a boolean env flag (`"1"` or `"true"`, ASCII case-insensitive).
#[must_use]
pub fn parse_env_flag(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let trimmed = v.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    })
}

/// Return `true` when `FUSE_NONINTERACTIVE` is explicitly set to `"1"` or `"true"`.
///
/// Unlike ambient `CI` env vars (which real users may have set in developer shells),
/// this requires explicit opt-in before suppressing startup/close dialogs or allowing
/// headless diagnostics export paths.
#[must_use]
pub fn is_noninteractive() -> bool {
    let val = std::env::var(NONINTERACTIVE_ENV).ok();
    parse_env_flag(val.as_deref())
}

/// Resolve the approved root directory for non-interactive diagnostics bundle exports.
///
/// Uses `FUSE_DIAGNOSTICS_EXPORT_DIR` when set and non-empty, otherwise the parent of
/// `resolve_logs_dir()` (falling back to `resolve_logs_dir()` itself if it has no parent).
#[must_use]
pub fn resolve_diagnostics_export_dir() -> PathBuf {
    if let Some(dir) = std::env::var(DIAGNOSTICS_EXPORT_DIR_ENV)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
    {
        return dir;
    }
    let logs = resolve_logs_dir();
    logs.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or(logs)
}

/// Detect portable mode from an executable path by checking for a sibling `portable.flag` file.
/// Returns `Some(<exe_dir>)` when `portable.flag` exists as a regular file beside `exe_path`.
#[must_use]
pub fn detect_portable_root(exe_path: &Path) -> Option<PathBuf> {
    let dir = exe_path.parent()?;
    dir.join(PORTABLE_FLAG_FILE)
        .is_file()
        .then(|| dir.to_path_buf())
}

/// Resolve the portable `<root>/data` directory when portable mode is active.
///
/// Checks `FUSE_PORTABLE_DIR` (test seam / explicit portable root override) first, then checks
/// for a `portable.flag` sibling to `std::env::current_exe()`.
#[must_use]
pub fn resolve_portable_data_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var("FUSE_PORTABLE_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
    {
        return Some(dir.join("data"));
    }
    let exe = std::env::current_exe().ok()?;
    detect_portable_root(&exe).map(|root| root.join("data"))
}

/// Resolve a FUSE directory from `var` when set and non-empty, falling back to
/// `<portable_root>/data/<sub...>` in portable mode or `<config_dir|temp_dir>/<rel...>` otherwise.
#[must_use]
pub fn resolve_env_or_config_dir(var: &str, rel: &[&str]) -> PathBuf {
    std::env::var(var)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map_or_else(
            || {
                if let Some(mut portable_data) = resolve_portable_data_dir() {
                    let sub = rel.strip_prefix(&["FUSE"]).unwrap_or(rel);
                    for segment in sub {
                        portable_data.push(segment);
                    }
                    return portable_data;
                }
                let mut base = dirs::config_dir().unwrap_or_else(std::env::temp_dir);
                for segment in rel {
                    base.push(segment);
                }
                base
            },
            PathBuf::from,
        )
}

/// Resolve the FUSE logs directory (`FUSE_LOG_DIR` -> `<exe_dir>/data/logs` in portable mode ->
/// `%APPDATA%\FUSE\logs` -> `%TEMP%\FUSE\logs`).
#[must_use]
pub fn resolve_logs_dir() -> PathBuf {
    let dir = resolve_env_or_config_dir("FUSE_LOG_DIR", &["FUSE", "logs"]);
    let _ = fs::create_dir_all(&dir);
    dir
}

/// Resolve the FUSE data directory (`FUSED_DATA_DIR` -> `<exe_dir>/data` in portable mode ->
/// `%APPDATA%\FUSE` -> `%TEMP%\FUSE`).
#[must_use]
pub fn resolve_data_dir() -> PathBuf {
    let dir = resolve_env_or_config_dir("FUSED_DATA_DIR", &["FUSE"]);
    if resolve_portable_data_dir().is_some() {
        let _ = fs::create_dir_all(&dir);
    }
    dir
}

/// Resolve the portable sidecar temporary directory (`<resolve_data_dir()>/temp`) when portable
/// mode is active, honoring explicit `FUSED_DATA_DIR` overrides so smoke tests or custom data
/// locations never write into `<exe_dir>/data/temp`.
#[must_use]
pub fn resolve_portable_temp_dir() -> Option<PathBuf> {
    resolve_portable_data_dir().map(|_| {
        let tmp = resolve_data_dir().join("temp");
        let _ = fs::create_dir_all(&tmp);
        tmp
    })
}

fn resolve_release_python_path(exe: Option<&Path>) -> PathBuf {
    exe.and_then(Path::parent)
        .map_or_else(PathBuf::new, |p| p.join("python").join("python.exe"))
}

fn resolve_release_resources_dir(exe: Option<&Path>) -> PathBuf {
    exe.and_then(Path::parent)
        .map_or_else(|| PathBuf::from("resources"), |p| p.join("resources"))
}

/// Resolve the Python executable path across portable release and dev environments.
#[must_use]
pub fn resolve_python_path() -> PathBuf {
    #[cfg(debug_assertions)]
    {
        if let Some(p) = std::env::var("FUSED_PYTHON_PATH")
            .ok()
            .map(PathBuf::from)
            .filter(|p| p.exists())
        {
            return p;
        }
        let exe = std::env::current_exe().ok();
        let bundled = resolve_release_python_path(exe.as_deref());
        if !bundled.as_os_str().is_empty() && bundled.exists() {
            return bundled;
        }
        if let Some(v) = exe
            .as_deref()
            .into_iter()
            .flat_map(|e| e.ancestors().skip(1))
            .map(|a| {
                a.join("engine")
                    .join(".venv")
                    .join("Scripts")
                    .join("python.exe")
            })
            .find(|p| p.exists())
        {
            return v;
        }
        for depth in 0..=3 {
            let mut p = PathBuf::new();
            for _ in 0..depth {
                p.push("..");
            }
            p.push("engine");
            p.push(".venv");
            p.push("Scripts");
            p.push("python.exe");
            if p.exists() {
                return p;
            }
        }
        PathBuf::from(if cfg!(windows) {
            "python.exe"
        } else {
            "python3"
        })
    }
    #[cfg(not(debug_assertions))]
    {
        let exe = std::env::current_exe().ok();
        resolve_release_python_path(exe.as_deref())
    }
}

/// Resolve the bundled resources directory across portable release and dev layouts.
#[must_use]
pub fn resolve_resources_dir() -> PathBuf {
    #[cfg(debug_assertions)]
    {
        if let Some(p) = std::env::var("FUSE_RESOURCES_DIR")
            .ok()
            .map(PathBuf::from)
            .filter(|p| p.exists())
        {
            return p;
        }
        let exe = std::env::current_exe().ok();
        let portable = resolve_release_resources_dir(exe.as_deref());
        if portable.exists() {
            return portable;
        }
        if let Some(anc) = exe
            .as_deref()
            .into_iter()
            .flat_map(|e| e.ancestors().skip(2))
            .map(|a| a.join("resources"))
            .find(|p| p.exists())
        {
            return anc;
        }
        if let Some(rel) = [
            "resources",
            "../resources",
            "../../resources",
            "../../../resources",
        ]
        .into_iter()
        .map(PathBuf::from)
        .find(|p| p.exists())
        {
            return rel;
        }
        portable
    }
    #[cfg(not(debug_assertions))]
    {
        let exe = std::env::current_exe().ok();
        resolve_release_resources_dir(exe.as_deref())
    }
}

fn is_local_absolute_webview2_dir(path: &Path) -> bool {
    let raw = path.as_os_str().to_string_lossy();
    (path.is_absolute() || diagnostics::is_local_verbatim_disk_str(&raw))
        && !diagnostics::is_unc_path(path)
}

/// Locate an optional drop-in `WebView2/` runtime strictly inside the executable's own directory,
/// falling back to a local non-UNC absolute `FUSE_WEBVIEW2_DIR` environment variable.
#[must_use]
pub fn find_drop_in_webview2_dir(exe_path: Option<&Path>) -> Option<PathBuf> {
    exe_path
        .and_then(Path::parent)
        .map(|dir| dir.join("WebView2"))
        .filter(|candidate| candidate.join("msedgewebview2.exe").is_file())
        .or_else(|| {
            std::env::var("FUSE_WEBVIEW2_DIR")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .map(PathBuf::from)
                .filter(|p| {
                    is_local_absolute_webview2_dir(p) && p.join("msedgewebview2.exe").is_file()
                })
        })
}

/// Configure `WebView2` user-data and browser-argument environment variables while respecting caller overrides.
pub fn configure_webview2_env() {
    let webview_dir =
        resolve_env_or_config_dir("WEBVIEW2_USER_DATA_FOLDER", &["FUSE", "WebView2Data"]);
    let _ = fs::create_dir_all(&webview_dir);
    std::env::set_var("WEBVIEW2_USER_DATA_FOLDER", &webview_dir);
    let hardened_args =
        "--disable-features=msSmartScreenProtection,Translate --disable-background-networking --disable-sync --no-first-run --no-proxy-server \"--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost\"";
    let merged_args = match std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS")
        .ok()
        .filter(|v| !v.trim().is_empty())
    {
        Some(existing) if existing.contains("--disable-background-networking") => existing,
        Some(existing) => format!("{existing} {hardened_args}"),
        None => hardened_args.to_string(),
    };
    std::env::set_var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", merged_args);
    let current_exe = std::env::current_exe().ok();
    if let Some(dir) = find_drop_in_webview2_dir(current_exe.as_deref()) {
        std::env::set_var("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER", dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supervisor::SupervisorError;
    use std::process::Command;

    #[test]
    fn webview2_env_path_predicate_rejects_relative_and_unc_paths() {
        assert!(is_local_absolute_webview2_dir(Path::new(
            r"\\?\C:\FUSE\WebView2"
        )));
        assert!(is_local_absolute_webview2_dir(&std::env::temp_dir()));
        for rejected in [
            "WebView2",
            "./WebView2",
            r".\WebView2",
            r"\\server\share\WebView2",
            "//server/share/WebView2",
            r"\\?\UNC\server\share\WebView2",
            r"\\.\GLOBALROOT\WebView2",
        ] {
            assert!(
                !is_local_absolute_webview2_dir(Path::new(rejected)),
                "expected false for {rejected}"
            );
        }
    }

    #[test]
    fn release_resolvers_bind_strictly_to_exe_dir_and_fail_closed_when_missing() {
        let exe_dir = std::env::temp_dir().join("fuse_release_resolver_nonexistent");
        let exe = exe_dir.join("FUSE.exe");
        let py = resolve_release_python_path(Some(&exe));
        let res = resolve_release_resources_dir(Some(&exe));
        assert_eq!(py, exe_dir.join("python").join("python.exe"));
        #[cfg(windows)]
        assert!(
            !py.to_string_lossy().contains('/'),
            "Windows release python path must not contain forward slashes: {}",
            py.display()
        );
        assert_eq!(res, exe_dir.join("resources"));
        assert_eq!(resolve_release_python_path(None), PathBuf::new());
        assert_eq!(
            resolve_release_resources_dir(None),
            PathBuf::from("resources")
        );
        let spawn_err = Command::new(&py)
            .spawn()
            .map_err(|source| SupervisorError::Spawn {
                path: py.clone(),
                source,
            })
            .expect_err("missing bundled python must fail closed with SupervisorError::Spawn");
        assert!(matches!(spawn_err, SupervisorError::Spawn { path, .. } if path == py));
    }

    #[test]
    fn resolve_env_or_config_dir_falls_back_when_unset_or_blank() {
        let missing = "FUSE_TEST_UNSET_PATH_VAR_9F2A";
        std::env::remove_var(missing);
        let resolved = resolve_env_or_config_dir(missing, &["FUSE", "sub"]);
        assert!(resolved.ends_with(Path::new("FUSE").join("sub")));
    }

    #[test]
    fn parse_env_flag_accepts_only_explicit_truthy_values() {
        for truthy in ["1", " 1 ", "true", "TRUE", "True", "  true\t"] {
            assert!(parse_env_flag(Some(truthy)), "expected true for {truthy:?}");
        }
        for falsy in [
            None,
            Some(""),
            Some("   "),
            Some("0"),
            Some("false"),
            Some("yes"),
            Some("2"),
        ] {
            assert!(!parse_env_flag(falsy), "expected false for {falsy:?}");
        }
    }
}
