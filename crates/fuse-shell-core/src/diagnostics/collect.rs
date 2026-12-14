//! Log tailing, path validation, loopback engine snapshot capture, and bundle assembly.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use super::redact::ScrubContext;
use super::zip::{is_symlink_or_reparse_metadata, reject_symlink_or_reparse, write_deflate_zip};
use crate::format_utc_now;
use crate::supervisor::{loopback_agent, EngineEndpoint, SupervisorError};
use serde_json::Value;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf, Prefix};
use std::time::{Duration, SystemTime};

/// Maximum trailing bytes read per log file when assembling a diagnostics bundle.
pub const ENGINE_LOG_TAIL_BYTES: usize = 256 * 1024;

const MAX_SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(3);

/// Read at most `ENGINE_LOG_TAIL_BYTES` trailing bytes from `path`, dropping any partial leading line.
///
/// # Errors
/// Returns an `io::Error` if opening, seeking, or reading `path` fails.
pub fn read_log_tail(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let size = file.seek(SeekFrom::End(0))?;
    let tail_u64 = u64::try_from(ENGINE_LOG_TAIL_BYTES).unwrap_or(u64::MAX);
    if size <= tail_u64 {
        file.seek(SeekFrom::Start(0))?;
        let mut buf = Vec::with_capacity(usize::try_from(size).unwrap_or(ENGINE_LOG_TAIL_BYTES));
        file.take(tail_u64).read_to_end(&mut buf)?;
        return Ok(String::from_utf8_lossy(&buf).into_owned());
    }
    file.seek(SeekFrom::Start(size - tail_u64 - 1))?;
    let mut buf = Vec::with_capacity(ENGINE_LOG_TAIL_BYTES + 1);
    file.take(tail_u64 + 1).read_to_end(&mut buf)?;
    if buf.is_empty() {
        return Ok(String::new());
    }
    let slice = &buf[1..];
    let data = if buf[0] == b'\n' {
        slice
    } else {
        match slice.iter().position(|&b| b == b'\n') {
            Some(nl) => &slice[nl + 1..],
            None => &[],
        }
    };
    Ok(String::from_utf8_lossy(data).into_owned())
}

fn is_windows_reserved_stem(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "CONIN$"
            | "CONOUT$"
            | "COM0"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT0"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

#[must_use]
pub(crate) fn is_local_verbatim_disk_str(raw: &str) -> bool {
    let b = raw.as_bytes();
    b.len() >= 7
        && &b[..4] == br"\\?\"
        && b[4].is_ascii_alphabetic()
        && b[5] == b':'
        && matches!(b[6], b'\\' | b'/')
}

#[must_use]
pub(crate) fn is_unc_path(path: &Path) -> bool {
    let raw = path.as_os_str().to_string_lossy();
    let bytes = raw.as_bytes();
    let starts_two_seps =
        bytes.len() >= 2 && matches!(bytes[0], b'\\' | b'/') && matches!(bytes[1], b'\\' | b'/');
    let starts_nt_native = bytes.len() >= 4
        && matches!(bytes[0], b'\\' | b'/')
        && &bytes[1..3] == b"??"
        && matches!(bytes[3], b'\\' | b'/');
    if (starts_two_seps || starts_nt_native) && !is_local_verbatim_disk_str(&raw) {
        return true;
    }
    path.components().any(|c| {
        matches!(
            c,
            Component::Prefix(p)
                if !matches!(p.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))
        )
    })
}

/// Check whether `output_path` is a safe, non-directory, non-UNC, non-traversal, non-reserved `.zip` file path.
#[must_use]
pub fn is_valid_diagnostics_zip_path(output_path: &Path) -> bool {
    let raw = output_path.as_os_str().to_string_lossy();
    if raw.is_empty()
        || raw.ends_with(['/', '\\'])
        || is_unc_path(output_path)
        || output_path
            .components()
            .any(|c| matches!(c, Component::ParentDir))
        || raw.split(['/', '\\']).any(|seg| seg == "..")
    {
        return false;
    }
    let leaf = Path::new(raw.rsplit(['/', '\\']).next().unwrap_or(""));
    let (Some(raw_name), Some(raw_stem), Some(ext)) =
        (leaf.file_name(), leaf.file_stem(), leaf.extension())
    else {
        return false;
    };
    if !ext.eq_ignore_ascii_case("zip") {
        return false;
    }
    let file_name = raw_name.to_string_lossy();
    if file_name
        .chars()
        .any(|c| c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*'))
    {
        return false;
    }
    let stem = raw_stem.to_string_lossy();
    let trimmed = stem.trim_matches(|c: char| c.is_whitespace() || c == '.');
    if trimmed.is_empty() {
        return false;
    }
    let primary = trimmed.split('.').next().unwrap_or("").trim();
    if is_windows_reserved_stem(trimmed) || is_windows_reserved_stem(primary) {
        return false;
    }
    !output_path.is_dir()
}

/// Validate that `output_path` is a safe `.zip` destination residing strictly inside `allowed_root`
/// with zero symlink/reparse traversal along `allowed_root` or any existing component beneath it.
///
/// # Errors
/// Returns `SupervisorError::DiagnosticsSubprocess` if `output_path` is not a valid absolute `.zip`
/// path, escapes `allowed_root`, or traverses a symlink/reparse point.
pub fn resolve_confined_diagnostics_output_path(
    output_path: &Path,
    allowed_root: &Path,
) -> Result<PathBuf, SupervisorError> {
    if !is_valid_diagnostics_zip_path(output_path) || !output_path.is_absolute() {
        return Err(SupervisorError::DiagnosticsSubprocess(
            "Output path must be an absolute file path with a .zip extension".to_string(),
        ));
    }
    if !allowed_root.is_absolute() || is_unc_path(allowed_root) {
        return Err(SupervisorError::DiagnosticsSubprocess(
            "Approved diagnostics export directory must be a local absolute path".to_string(),
        ));
    }
    let root_meta = fs::symlink_metadata(allowed_root).map_err(|err| {
        SupervisorError::DiagnosticsSubprocess(format!(
            "Approved diagnostics export directory is unavailable: {err}"
        ))
    })?;
    if !root_meta.is_dir() || is_symlink_or_reparse_metadata(&root_meta) {
        return Err(SupervisorError::DiagnosticsSubprocess(
            "Approved diagnostics export directory must be a non-symlink directory".to_string(),
        ));
    }
    let canon_root = fs::canonicalize(allowed_root)?;
    reject_symlink_or_reparse(output_path)?;

    let parent = output_path.parent().ok_or_else(|| {
        SupervisorError::DiagnosticsSubprocess(
            "Output path is missing parent directory".to_string(),
        )
    })?;
    let mut existing = parent;
    loop {
        match fs::symlink_metadata(existing) {
            Ok(meta) => {
                if !meta.is_dir() || is_symlink_or_reparse_metadata(&meta) {
                    return Err(SupervisorError::DiagnosticsSubprocess(
                        "Output parent path must be a non-symlink directory".to_string(),
                    ));
                }
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                let Some(next) = existing.parent() else {
                    return Err(SupervisorError::DiagnosticsSubprocess(
                        "Output path escapes approved diagnostics export directory".to_string(),
                    ));
                };
                existing = next;
            }
            Err(err) => return Err(err.into()),
        }
    }

    let canon_ancestor = fs::canonicalize(existing)?;
    let rel_existing = canon_ancestor.strip_prefix(&canon_root).map_err(|_| {
        SupervisorError::DiagnosticsSubprocess(
            "Output path must reside inside the approved diagnostics export directory".to_string(),
        )
    })?;

    let mut walk = existing;
    loop {
        let meta = fs::symlink_metadata(walk)?;
        if is_symlink_or_reparse_metadata(&meta) {
            return Err(SupervisorError::DiagnosticsSubprocess(
                "Output path traverses a symlink or reparse directory".to_string(),
            ));
        }
        if fs::canonicalize(walk).ok().as_deref() == Some(canon_root.as_path()) {
            break;
        }
        let Some(next) = walk.parent() else {
            return Err(SupervisorError::DiagnosticsSubprocess(
                "Output path escapes approved diagnostics export directory".to_string(),
            ));
        };
        walk = next;
    }

    let rel_tail = output_path.strip_prefix(existing).map_err(|_| {
        SupervisorError::DiagnosticsSubprocess(
            "Output path escapes approved diagnostics export directory".to_string(),
        )
    })?;
    Ok(allowed_root.join(rel_existing).join(rel_tail))
}

fn is_timeout_error(err: &ureq::Error) -> bool {
    match err {
        ureq::Error::Timeout(_) => true,
        ureq::Error::Io(io_err) => matches!(
            io_err.kind(),
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
        ),
        _ => false,
    }
}

fn fetch_engine_snapshot(
    endpoint: &EngineEndpoint,
    token: Option<&str>,
    timeout: Duration,
    ctx: &ScrubContext,
) -> Result<String, String> {
    if timeout.is_zero() {
        return Err("timed out".to_string());
    }
    let url = format!(
        "http://127.0.0.1:{}/api/v1/system/diagnostics-snapshot",
        endpoint.port
    );
    let auth = format!("Bearer {}", token.unwrap_or(""));
    let mut resp = loopback_agent(timeout)
        .get(&url)
        .header("Authorization", &auth)
        .call()
        .map_err(|err| {
            if is_timeout_error(&err) {
                "timed out".to_string()
            } else {
                ctx.scrub_text(&err.to_string())
            }
        })?;
    let raw = resp.body_mut().read_to_string().map_err(|err| {
        if is_timeout_error(&err) {
            "timed out".to_string()
        } else {
            ctx.scrub_text(&err.to_string())
        }
    })?;
    let scrubbed = match serde_json::from_str::<Value>(&raw) {
        Ok(parsed) => serde_json::to_string_pretty(&ctx.scrub_json_value(parsed))
            .unwrap_or_else(|_| ctx.scrub_text(&raw)),
        Err(_) => ctx.scrub_text(&raw),
    };
    Ok(scrubbed)
}

fn latest_sidecar_boot_log(logs_dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(logs_dir).ok()?;
    let mut best: Option<(SystemTime, String, PathBuf)> = None;
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("sidecar_boot.log") {
            continue;
        }
        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        if best
            .as_ref()
            .is_none_or(|(bm, bn, _)| (&mtime, &name) > (bm, bn))
        {
            best = Some((mtime, name, path));
        }
    }
    best.map(|(_, _, path)| path)
}

/// Build a deflate-compressed, PII-redacted `.zip` diagnostic support bundle natively in Rust.
///
/// # Errors
/// Returns an error if `output_path` is not a valid `.zip` file path or writing the archive fails.
pub fn build_diagnostics_bundle(
    output_path: &Path,
    logs_dir: &Path,
    endpoint: Option<&EngineEndpoint>,
) -> Result<PathBuf, SupervisorError> {
    build_diagnostics_bundle_with_timeout(output_path, logs_dir, endpoint, MAX_SNAPSHOT_TIMEOUT)
}

/// Build a `.zip` diagnostic support bundle natively in Rust with a configurable snapshot `timeout`
/// (capped at 3 seconds; snapshot timeouts or HTTP errors degrade gracefully to an offline bundle).
///
/// # Errors
/// Returns an error if `output_path` is not a valid `.zip` file path or writing the archive fails.
pub fn build_diagnostics_bundle_with_timeout(
    output_path: &Path,
    logs_dir: &Path,
    endpoint: Option<&EngineEndpoint>,
    timeout: Duration,
) -> Result<PathBuf, SupervisorError> {
    if !is_valid_diagnostics_zip_path(output_path) {
        return Err(SupervisorError::DiagnosticsSubprocess(
            "Output path must be a file with a .zip extension".to_string(),
        ));
    }

    let token = endpoint.map(|e| e.token.as_str()).filter(|t| !t.is_empty());
    let ctx = ScrubContext::from_env(token);
    let snapshot_timeout = timeout.min(MAX_SNAPSHOT_TIMEOUT);
    let (engine_reachable, engine_error, snapshot) = match endpoint {
        None => (
            false,
            Some("Python engine endpoint not initialized".to_string()),
            None,
        ),
        Some(ep) => match fetch_engine_snapshot(ep, token, snapshot_timeout, &ctx) {
            Ok(snap) => (true, None, Some(snap)),
            Err(err) => (false, Some(err), None),
        },
    };

    let (epoch_seconds, timestamp_utc) = format_utc_now();
    let manifest = serde_json::json!({
        "app_version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "timestamp_utc": timestamp_utc,
        "epoch_seconds": epoch_seconds,
        "engine_reachable": engine_reachable,
        "engine_error": engine_error,
    });
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| SupervisorError::DiagnosticsSubprocess(e.to_string()))?;

    let mut entries: Vec<(String, Vec<u8>)> =
        vec![("manifest.json".to_string(), manifest_json.into_bytes())];
    if let Some(snap) = snapshot {
        entries.push((
            "engine_diagnostics_snapshot.json".to_string(),
            snap.into_bytes(),
        ));
    }

    let mut raw_logs = vec![
        logs_dir.join("rust_panic.log"),
        logs_dir.join("native_crash.log"),
        logs_dir.join("startup_error.log"),
    ];
    if let Some(boot_log) = latest_sidecar_boot_log(logs_dir) {
        raw_logs.push(boot_log);
    }
    for log_path in raw_logs {
        if !log_path.is_file() {
            continue;
        }
        let Ok(tail) = read_log_tail(&log_path) else {
            continue;
        };
        if let Some(name) = log_path.file_name() {
            let scrubbed = ctx.scrub_text(&tail);
            entries.push((name.to_string_lossy().into_owned(), scrubbed.into_bytes()));
        }
    }

    let engine_log = logs_dir.join("fused_engine.log");
    if engine_log.is_file() {
        if let Ok(tail) = read_log_tail(&engine_log) {
            let scrubbed: String = tail
                .split('\n')
                .map(|line| ctx.scrub_json_log_line(line))
                .collect::<Vec<_>>()
                .join("\n");
            entries.push(("fused_engine.log".to_string(), scrubbed.into_bytes()));
        }
    }

    write_deflate_zip(output_path, &entries, epoch_seconds)?;
    Ok(output_path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::UNIX_EPOCH;

    fn unique_unit_dir(label: &str) -> io::Result<PathBuf> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "fuse_diag_unit_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn read_log_tail_handles_exact_threshold_and_line_boundaries() -> io::Result<()> {
        let dir = unique_unit_dir("tail")?;
        let res = (|| -> io::Result<()> {
            let exact = dir.join("exact.log");
            let exact_bytes = vec![b'A'; ENGINE_LOG_TAIL_BYTES];
            fs::write(&exact, &exact_bytes)?;
            assert_eq!(read_log_tail(&exact)?.len(), ENGINE_LOG_TAIL_BYTES);

            let nl_at_zero = dir.join("nl_zero.log");
            let mut nl_bytes = Vec::with_capacity(ENGINE_LOG_TAIL_BYTES + 1);
            nl_bytes.push(b'\n');
            nl_bytes.extend(std::iter::repeat_n(b'B', ENGINE_LOG_TAIL_BYTES));
            fs::write(&nl_at_zero, &nl_bytes)?;
            let tail_nl = read_log_tail(&nl_at_zero)?;
            assert_eq!(tail_nl.len(), ENGINE_LOG_TAIL_BYTES);
            assert!(tail_nl.bytes().all(|b| b == b'B'));

            let partial = dir.join("partial.log");
            let mut part_bytes = vec![b'X'; 10];
            part_bytes.extend_from_slice(b"DROP_ME\nKEEP_LINE\n");
            part_bytes.resize(ENGINE_LOG_TAIL_BYTES + 10, b'C');
            fs::write(&partial, &part_bytes)?;
            let tail_part = read_log_tail(&partial)?;
            assert!(!tail_part.contains("DROP_ME"));
            assert!(tail_part.starts_with("KEEP_LINE\n"));

            let no_nl = dir.join("no_nl.log");
            fs::write(&no_nl, vec![b'Z'; ENGINE_LOG_TAIL_BYTES + 10])?;
            assert_eq!(read_log_tail(&no_nl)?, "");
            Ok(())
        })();
        let _ = fs::remove_dir_all(&dir);
        res
    }

    #[test]
    fn helpers_classify_timeouts_and_select_latest_boot_log() -> io::Result<()> {
        assert!(is_timeout_error(&ureq::Error::Timeout(
            ureq::Timeout::Global
        )));
        assert!(is_timeout_error(&ureq::Error::Io(io::Error::new(
            io::ErrorKind::TimedOut,
            "t",
        ))));
        assert!(is_timeout_error(&ureq::Error::Io(io::Error::new(
            io::ErrorKind::WouldBlock,
            "wb",
        ))));
        assert!(!is_timeout_error(&ureq::Error::Io(io::Error::new(
            io::ErrorKind::ConnectionRefused,
            "refused",
        ))));

        let dir = unique_unit_dir("bootlog")?;
        let res = (|| -> io::Result<()> {
            fs::create_dir_all(dir.join("sidecar_boot.log.dir"))?;
            fs::write(dir.join("other.log"), "ignore")?;
            let older = dir.join("sidecar_boot.log.2026-10-30");
            let newer = dir.join("sidecar_boot.log.2026-10-31");
            fs::write(&older, "old")?;
            fs::write(&newer, "new")?;
            assert_eq!(latest_sidecar_boot_log(&dir), Some(newer));
            Ok(())
        })();
        let _ = fs::remove_dir_all(&dir);
        res
    }

    #[test]
    fn zip_path_validator_rejects_parent_dir_and_unc_while_allowing_local_verbatim_disk() {
        for bad in [
            "../escape.zip",
            "..\\escape.zip",
            "/tmp/sub/../escape.zip",
            r"C:\Temp\sub\..\escape.zip",
            r"\\server\share\bundle.zip",
            "//server/share/bundle.zip",
            r"\/server\share\bundle.zip",
            r"/\server/share/bundle.zip",
            r"\\?\UNC\server\share\bundle.zip",
            r"\/?\UNC\server\share\bundle.zip",
            r"/\?\C:\Temp\bundle.zip",
            "//?/UNC/server/share/bundle.zip",
            r"\\.\pipe\bundle.zip",
            r"\/.\pipe\bundle.zip",
            r"\??\UNC\server\share\bundle.zip",
            r"\??\C:\Temp\bundle.zip",
        ] {
            assert!(
                !is_valid_diagnostics_zip_path(Path::new(bad)),
                "expected false for {bad}"
            );
        }
        for unc in [
            r"\/server\share\bundle.zip",
            r"/\server/share/bundle.zip",
            r"\/?\UNC\server\share\bundle.zip",
            r"\??\UNC\server\share\bundle.zip",
        ] {
            assert!(
                is_unc_path(Path::new(unc)),
                "expected is_unc_path for {unc}"
            );
        }
        assert!(is_valid_diagnostics_zip_path(Path::new(
            r"\\?\C:\Temp\valid_bundle.zip"
        )));
        assert!(is_valid_diagnostics_zip_path(Path::new(
            "/tmp/valid..dots_in_stem.zip"
        )));

        // Existing directory ending with .zip must still be rejected by trailing is_dir() check
        let dir = unique_unit_dir("zip_dir").expect("create temp dir");
        let dir_zip = dir.join("folder.zip");
        fs::create_dir_all(&dir_zip).expect("create folder.zip dir");
        let valid = is_valid_diagnostics_zip_path(&dir_zip);
        let _ = fs::remove_dir_all(&dir);
        assert!(!valid);
    }

    fn create_test_junction(link: &Path, target: &Path) -> io::Result<()> {
        #[cfg(windows)]
        {
            let status = std::process::Command::new("cmd.exe")
                .args([
                    "/c",
                    "mklink",
                    "/J",
                    &link.to_string_lossy(),
                    &target.to_string_lossy(),
                ])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()?;
            if !status.success() {
                return Err(io::Error::other("mklink /J failed"));
            }
            Ok(())
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(target, link)
        }
    }

    #[test]
    fn resolve_confined_diagnostics_output_path_enforces_root_and_rejects_symlinks(
    ) -> io::Result<()> {
        let root_parent = unique_unit_dir("confined_diag")?;
        let res = (|| -> io::Result<()> {
            let approved = root_parent.join("approved");
            let outside = root_parent.join("outside");
            let nested_real = approved.join("real").join("deep");
            fs::create_dir_all(&nested_real)?;
            fs::create_dir_all(&outside)?;

            // Valid direct child, existing regular file, and nested non-existent subdir.
            let direct = approved.join("bundle.zip");
            assert_eq!(
                resolve_confined_diagnostics_output_path(&direct, &approved).ok(),
                Some(direct.clone())
            );
            fs::write(&direct, b"old")?;
            assert_eq!(
                resolve_confined_diagnostics_output_path(&direct, &approved).ok(),
                Some(direct)
            );
            let nested_new = approved.join("out").join("sub").join("bundle.zip");
            assert_eq!(
                resolve_confined_diagnostics_output_path(&nested_new, &approved).ok(),
                Some(nested_new)
            );

            // Relative path, invalid extension, outside approved root, and file-as-parent rejected.
            assert!(
                resolve_confined_diagnostics_output_path(Path::new("relative.zip"), &approved)
                    .is_err()
            );
            assert!(
                resolve_confined_diagnostics_output_path(&approved.join("bad.txt"), &approved)
                    .is_err()
            );
            assert!(resolve_confined_diagnostics_output_path(
                &outside.join("escape.zip"),
                &approved
            )
            .is_err());
            let blocker = approved.join("not_a_dir");
            fs::write(&blocker, b"x")?;
            assert!(resolve_confined_diagnostics_output_path(
                &blocker.join("bundle.zip"),
                &approved
            )
            .is_err());

            // Invalid/relative/UNC/missing/file approved_root rejected with specific diagnostics errors.
            let rel_root_err = resolve_confined_diagnostics_output_path(
                &approved.join("ok.zip"),
                Path::new("rel"),
            )
            .expect_err("relative approved_root must fail");
            assert!(rel_root_err.to_string().contains("local absolute path"));

            let unc_root_err = resolve_confined_diagnostics_output_path(
                &approved.join("ok.zip"),
                Path::new(r"\\server\share"),
            )
            .expect_err("UNC approved_root must fail");
            assert!(unc_root_err.to_string().contains("local absolute path"));

            let missing_root_err = resolve_confined_diagnostics_output_path(
                &approved.join("ok.zip"),
                &root_parent.join("missing_root"),
            )
            .expect_err("missing approved_root must fail");
            assert!(missing_root_err.to_string().contains("unavailable"));

            let file_root_err =
                resolve_confined_diagnostics_output_path(&approved.join("ok.zip"), &blocker)
                    .expect_err("file approved_root must fail");
            assert!(file_root_err.to_string().contains("non-symlink directory"));
            Ok(())
        })();
        let _ = fs::remove_dir_all(&root_parent);
        res
    }

    #[test]
    fn resolve_confined_diagnostics_output_path_rejects_symlink_and_reparse_traversals(
    ) -> io::Result<()> {
        let root_parent = unique_unit_dir("confined_diag_links")?;
        let res = (|| -> io::Result<()> {
            let approved = root_parent.join("approved");
            let outside = root_parent.join("outside");
            let nested_real = approved.join("real").join("deep");
            fs::create_dir_all(&nested_real)?;
            fs::create_dir_all(&outside)?;

            // Symlink/junction approved_root, junction targeting approved_root, junction parent,
            // intra-root junction ancestor, and dangling reparse target rejected.
            let root_link = root_parent.join("root_link");
            create_test_junction(&root_link, &approved)?;
            let link_root_err =
                resolve_confined_diagnostics_output_path(&root_link.join("ok.zip"), &root_link)
                    .expect_err("junction approved_root must fail");
            assert!(link_root_err.to_string().contains("non-symlink directory"));

            // Junction pointing to approved_root with existing subdir must be rejected, not skipped on loop exit.
            let root_alias_err = resolve_confined_diagnostics_output_path(
                &root_link.join("real").join("bundle.zip"),
                &approved,
            )
            .expect_err("junction aliasing approved_root must be rejected");
            assert!(root_alias_err.to_string().contains("symlink or reparse"));

            // Ancestor junction above approved_root must return a path strictly anchored to approved_root.
            let parent_link = root_parent.join("parent_link");
            create_test_junction(&parent_link, &root_parent)?;
            let anchored = resolve_confined_diagnostics_output_path(
                &parent_link.join("approved").join("real").join("bundle.zip"),
                &approved,
            )
            .expect("path anchored inside approved should resolve to approved_root");
            assert_eq!(anchored, approved.join("real").join("bundle.zip"));
            let _ = fs::remove_dir(&parent_link);

            let out_link = approved.join("escape_link");
            create_test_junction(&out_link, &outside)?;
            assert!(resolve_confined_diagnostics_output_path(
                &out_link.join("bundle.zip"),
                &approved
            )
            .is_err());

            let intra_link = approved.join("intra_link");
            create_test_junction(&intra_link, &approved.join("real"))?;
            assert!(resolve_confined_diagnostics_output_path(
                &intra_link.join("deep").join("bundle.zip"),
                &approved
            )
            .is_err());

            // Dangling junction at exact target path bypasses is_dir() and must be caught by reject_symlink_or_reparse.
            let ephemeral_target = root_parent.join("ephemeral_target");
            fs::create_dir_all(&ephemeral_target)?;
            let target_link = approved.join("reparse_target.zip");
            create_test_junction(&target_link, &ephemeral_target)?;
            fs::remove_dir(&ephemeral_target)?;
            let target_link_err = resolve_confined_diagnostics_output_path(&target_link, &approved)
                .expect_err("dangling reparse point at target path must fail");
            assert!(matches!(
                target_link_err,
                SupervisorError::DiagnosticsIo(ref e) if e.kind() == io::ErrorKind::PermissionDenied
            ));

            let _ = fs::remove_dir(&target_link);
            let _ = fs::remove_dir(&intra_link);
            let _ = fs::remove_dir(&out_link);
            let _ = fs::remove_dir(&root_link);
            Ok(())
        })();
        let _ = fs::remove_dir_all(&root_parent);
        res
    }
}
