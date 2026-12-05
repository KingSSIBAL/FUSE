//! Shared test harness utilities for FUSE desktop shell integration suites.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![allow(dead_code)]

use fuse_desktop_lib::supervisor::resolve_python_path;
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

pub static ENV_LOCK: Mutex<()> = Mutex::new(());
static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

pub struct EnvVarGuard {
    key: &'static str,
    prev: Option<OsString>,
}

impl EnvVarGuard {
    pub fn set(key: &'static str, val: impl AsRef<OsStr>) -> Self {
        let prev = std::env::var_os(key);
        std::env::set_var(key, val);
        Self { key, prev }
    }

    pub fn remove(key: &'static str) -> Self {
        let prev = std::env::var_os(key);
        std::env::remove_var(key);
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match self.prev.take() {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

pub fn unique_temp_dir(label: &str) -> Result<PathBuf, std::io::Error> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "fuse_test_{label}_{}_{nanos}_{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

pub fn require_python_interpreter() -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    let python = resolve_python_path();
    let ok = Command::new(&python)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if ok {
        return Ok(Some(python));
    }
    if std::env::var("CI").as_deref() == Ok("true") {
        return Err("Python interpreter missing in CI".into());
    }
    eprintln!(
        "Python interpreter failed `--version` probe ({}); skipping test outside CI",
        python.display()
    );
    Ok(None)
}

pub fn read_zip_entries_with_py(
    py: &Path,
    zip_path: &Path,
) -> Result<BTreeMap<String, String>, Box<dyn std::error::Error>> {
    let script = "import json,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); print(json.dumps({n:z.read(n).decode('utf-8','replace') for n in z.namelist()}))";
    let out = Command::new(py)
        .args(["-c", script, &zip_path.to_string_lossy()])
        .env("PYTHONUTF8", "1")
        .output()?;
    if !out.status.success() {
        return Err(format!(
            "Failed reading zip {}: {}",
            zip_path.display(),
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    Ok(serde_json::from_slice(&out.stdout)?)
}

pub fn read_zip_entries(
    zip_path: &Path,
) -> Result<BTreeMap<String, String>, Box<dyn std::error::Error>> {
    read_zip_entries_with_py(&resolve_python_path(), zip_path)
}
