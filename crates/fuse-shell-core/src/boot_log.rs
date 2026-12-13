//! UTC timestamp formatting, startup/panic logging, and daily-rotated sidecar boot logs.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::paths::resolve_logs_dir;
use std::fmt::Display;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const BOOT_LOG_PREFIX: &str = "sidecar_boot.log";
const MAX_BOOT_LOG_FILES: usize = 7;

/// Format current wall-clock time as `(epoch_seconds, "YYYY-MM-DDTHH:MM:SS.mmmZ")`.
#[must_use]
pub fn format_utc_now() -> (u64, String) {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    (
        dur.as_secs(),
        format_epoch_utc(dur.as_secs(), dur.subsec_millis()),
    )
}

/// Format `(epoch_seconds, subsec_millis)` as `"YYYY-MM-DDTHH:MM:SS.mmmZ"`.
#[must_use]
pub fn format_epoch_utc(secs: u64, millis: u32) -> String {
    let dt = time::OffsetDateTime::from_unix_timestamp(i64::try_from(secs).unwrap_or(0))
        .unwrap_or(time::OffsetDateTime::UNIX_EPOCH);
    let (yr, mo, dy, hr, mn, sc) = (
        dt.year(),
        u8::from(dt.month()),
        dt.day(),
        dt.hour(),
        dt.minute(),
        dt.second(),
    );
    format!("{yr:04}-{mo:02}-{dy:02}T{hr:02}:{mn:02}:{sc:02}.{millis:03}Z")
}

/// Persist a timestamped startup or watchdog failure to `<logs_dir>/startup_error.log` and stderr.
pub fn record_startup_error(logs_dir: &Path, context: &str, err: &dyn Display) {
    let (epoch, iso) = format_utc_now();
    eprintln!("[tauri] {context}: {err}");
    let _ = fs::create_dir_all(logs_dir);
    if let Ok(mut f) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(logs_dir.join("startup_error.log"))
    {
        let _ = writeln!(f, "[{iso} epoch={epoch}] {context}: {err}");
    }
}

/// Install a process-wide panic hook appending crash metadata to `<logs_dir>/rust_panic.log`.
pub fn install_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let ((epoch, iso), cur) = (format_utc_now(), std::thread::current());
        let th = cur.name().unwrap_or("<unnamed>");
        let loc = info
            .location()
            .map_or_else(|| "<unknown>".to_string(), ToString::to_string);
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "<non-string panic payload>".to_string());
        let logs_dir = resolve_logs_dir();
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(logs_dir.join("rust_panic.log"))
        {
            let _ = writeln!(
                f,
                "[{iso} epoch={epoch}] thread={th} location={loc} panic={msg}"
            );
        }
        prev(info);
    }));
}

pub(crate) struct DailyBootLogWriter {
    logs_dir: PathBuf,
    current_date: String,
    file: Option<File>,
}

impl DailyBootLogWriter {
    pub(crate) fn new(logs_dir: PathBuf) -> Self {
        let mut writer = Self {
            logs_dir,
            current_date: String::new(),
            file: None,
        };
        let (_, iso) = format_utc_now();
        writer.rotate_if_needed(&iso[..10]);
        writer
    }

    fn rotate_if_needed(&mut self, date: &str) {
        if self.current_date == date && self.file.is_some() {
            return;
        }
        let _ = fs::create_dir_all(&self.logs_dir);
        let path = self.logs_dir.join(format!("{BOOT_LOG_PREFIX}.{date}"));
        self.file = OpenOptions::new().create(true).append(true).open(path).ok();
        self.current_date.clear();
        self.current_date.push_str(date);
        prune_old_boot_logs(&self.logs_dir, MAX_BOOT_LOG_FILES);
    }

    pub(crate) fn write_line(&mut self, line: &str) {
        let (_, iso) = format_utc_now();
        self.rotate_if_needed(&iso[..10]);
        if let Some(ref mut f) = self.file {
            let _ = writeln!(f, "{line}");
            let _ = f.flush();
        }
    }
}

fn is_dated_boot_log(name: &str) -> bool {
    let Some(date) = name.strip_prefix("sidecar_boot.log.") else {
        return false;
    };
    date.len() == 10
        && date.as_bytes()[4] == b'-'
        && date.as_bytes()[7] == b'-'
        && date
            .bytes()
            .enumerate()
            .all(|(i, b)| matches!(i, 4 | 7) || b.is_ascii_digit())
}

fn prune_old_boot_logs(logs_dir: &Path, keep: usize) {
    let Ok(entries) = fs::read_dir(logs_dir) else {
        return;
    };
    let mut logs: Vec<(String, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter(|e| e.path().is_file())
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            is_dated_boot_log(&name).then(|| (name, e.path()))
        })
        .collect();
    if logs.len() <= keep {
        return;
    }
    logs.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, old_path) in logs.iter().take(logs.len() - keep) {
        let _ = fs::remove_file(old_path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_utc_now_returns_recent_iso_timestamp() {
        let (epoch, iso) = format_utc_now();
        assert!(epoch > 1_700_000_000, "unexpected epoch: {epoch}");
        assert_eq!(iso.len(), 24);
        assert!(iso.ends_with('Z'));
        assert_eq!(&iso[..19], &format_epoch_utc(epoch, 0)[..19]);
    }

    #[test]
    fn daily_boot_log_writer_rotates_by_date_and_retains_seven_files() -> Result<(), std::io::Error>
    {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("fuse_boot_log_unit_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let res = (|| -> Result<(), std::io::Error> {
            // Unrelated files and non-dated directories must never be deleted by retention pruning.
            fs::create_dir_all(dir.join("sidecar_boot.log.dir"))?;
            fs::write(dir.join("startup_error.log"), "keep")?;

            let mut writer = DailyBootLogWriter {
                logs_dir: dir.clone(),
                current_date: String::new(),
                file: None,
            };
            for day in 1..=9 {
                let date = format!("2026-10-{day:02}");
                writer.rotate_if_needed(&date);
                if let Some(ref mut f) = writer.file {
                    writeln!(f, "entry-{day}")?;
                }
            }
            drop(writer);

            let mut dated: Vec<String> = fs::read_dir(&dir)?
                .filter_map(Result::ok)
                .filter(|e| e.path().is_file())
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| is_dated_boot_log(n))
                .collect();
            dated.sort();
            assert_eq!(dated.len(), 7);
            assert_eq!(
                dated.first().map(String::as_str),
                Some("sidecar_boot.log.2026-10-03")
            );
            assert_eq!(
                dated.last().map(String::as_str),
                Some("sidecar_boot.log.2026-10-09")
            );
            assert!(dir.join("startup_error.log").is_file());
            assert!(dir.join("sidecar_boot.log.dir").is_dir());

            // Verify dated-name validation rejects bad separators and pruning removes N - keep files at once.
            assert!(is_dated_boot_log("sidecar_boot.log.2026-10-01"));
            assert!(!is_dated_boot_log("sidecar_boot.log.2026X10-01"));
            assert!(!is_dated_boot_log("sidecar_boot.log.2026-10X01"));
            for day in 10..=12 {
                fs::write(dir.join(format!("sidecar_boot.log.2026-10-{day:02}")), "x")?;
            }
            prune_old_boot_logs(&dir, 7);
            let remaining = fs::read_dir(&dir)?
                .filter_map(Result::ok)
                .filter(|e| e.path().is_file())
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| is_dated_boot_log(n))
                .count();
            assert_eq!(remaining, 7);
            Ok(())
        })();
        let _ = fs::remove_dir_all(&dir);
        res
    }
}
