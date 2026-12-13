//! Shared Tauri-free test harness utilities for `fuse-shell-core` integration tests.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![allow(dead_code)]

pub mod mock_http;

#[allow(unused_imports)]
pub use mock_http::{MockHttpResponse, MockHttpServer};

use flate2::read::DeflateDecoder;
use flate2::Crc;
use fuse_shell_core::paths::resolve_python_path;
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Read as _;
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
        "fuse_core_test_{label}_{}_{nanos}_{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn allow_python_skip() -> bool {
    std::env::var("CI").as_deref() != Ok("true")
        && std::env::var("FUSE_ALLOW_SKIP_PYTHON_INTEGRATION").as_deref() == Ok("1")
}

/// Probe the configured Python interpreter; fail fast unless `FUSE_ALLOW_SKIP_PYTHON_INTEGRATION=1`
/// is explicitly set outside CI.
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
    if allow_python_skip() {
        eprintln!(
            "Python interpreter failed `--version` probe ({}); skipping via FUSE_ALLOW_SKIP_PYTHON_INTEGRATION=1",
            python.display()
        );
        return Ok(None);
    }
    Err(format!(
        "Python interpreter missing or failed `--version` ({}). Set FUSE_ALLOW_SKIP_PYTHON_INTEGRATION=1 to explicitly opt out outside CI.",
        python.display()
    )
    .into())
}

/// Parse and inflate all Deflate-compressed entries from a PKZIP archive in pure Rust.
pub fn read_zip_entries(
    zip_path: &Path,
) -> Result<BTreeMap<String, String>, Box<dyn std::error::Error>> {
    let bytes = fs::read(zip_path)?;
    if bytes.len() < 22 {
        return Err("zip shorter than EOCD".into());
    }
    let eocd_off = bytes.len() - 22;
    if &bytes[eocd_off..eocd_off + 4] != b"PK\x05\x06" {
        return Err("missing EOCD signature".into());
    }
    let entry_count = usize::from(u16::from_le_bytes([
        bytes[eocd_off + 8],
        bytes[eocd_off + 9],
    ]));
    let cd_offset = usize::try_from(u32::from_le_bytes([
        bytes[eocd_off + 16],
        bytes[eocd_off + 17],
        bytes[eocd_off + 18],
        bytes[eocd_off + 19],
    ]))?;

    let mut pos = cd_offset;
    let mut out = BTreeMap::new();
    for _ in 0..entry_count {
        if pos + 46 > eocd_off || &bytes[pos..pos + 4] != b"PK\x01\x02" {
            return Err("bad central dir header".into());
        }
        let expected_crc = u32::from_le_bytes([
            bytes[pos + 16],
            bytes[pos + 17],
            bytes[pos + 18],
            bytes[pos + 19],
        ]);
        let comp_len = usize::try_from(u32::from_le_bytes([
            bytes[pos + 20],
            bytes[pos + 21],
            bytes[pos + 22],
            bytes[pos + 23],
        ]))?;
        let uncomp_len = usize::try_from(u32::from_le_bytes([
            bytes[pos + 24],
            bytes[pos + 25],
            bytes[pos + 26],
            bytes[pos + 27],
        ]))?;
        let name_len = usize::from(u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]));
        let local_off = usize::try_from(u32::from_le_bytes([
            bytes[pos + 42],
            bytes[pos + 43],
            bytes[pos + 44],
            bytes[pos + 45],
        ]))?;
        let name = String::from_utf8(bytes[pos + 46..pos + 46 + name_len].to_vec())?;
        pos += 46 + name_len;

        if local_off + 30 + name_len + comp_len > cd_offset
            || &bytes[local_off..local_off + 4] != b"PK\x03\x04"
        {
            return Err("bad local header".into());
        }
        let comp_start = local_off + 30 + name_len;
        let mut dec = DeflateDecoder::new(&bytes[comp_start..comp_start + comp_len]);
        let mut inflated = Vec::with_capacity(uncomp_len);
        dec.read_to_end(&mut inflated)?;
        if inflated.len() != uncomp_len {
            return Err("uncompressed length mismatch".into());
        }
        let mut crc = Crc::new();
        crc.update(&inflated);
        if crc.sum() != expected_crc {
            return Err("crc32 mismatch".into());
        }
        out.insert(name, String::from_utf8_lossy(&inflated).into_owned());
    }
    Ok(out)
}

pub fn write_platform_script(
    dir: &Path,
    stem: &str,
    win_body: &str,
    unix_body: &str,
) -> Result<PathBuf, std::io::Error> {
    let path = dir.join(if cfg!(windows) {
        format!("{stem}.cmd")
    } else {
        format!("{stem}.sh")
    });
    let body = if cfg!(windows) { win_body } else { unix_body };
    fs::write(&path, body)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755))?;
    }
    Ok(path)
}

pub fn write_python_wrapper(
    dir: &Path,
    real_py: &Path,
    stem: &str,
    script_path: &Path,
) -> Result<PathBuf, std::io::Error> {
    write_platform_script(
        dir,
        stem,
        &format!(
            "@echo off\r\n\"{}\" \"{}\"\r\n",
            real_py.display(),
            script_path.display()
        ),
        &format!(
            "#!/bin/sh\nexec \"{}\" \"{}\"\n",
            real_py.display(),
            script_path.display()
        ),
    )
}
