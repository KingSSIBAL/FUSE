//! Shared test harness utilities for FUSE desktop shell integration suites.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![allow(dead_code)]

pub mod mock_http;

#[allow(unused_imports)]
pub use mock_http::{MockHttpResponse, MockHttpServer};

use fuse_desktop_lib::specta_builder;
use fuse_desktop_lib::supervisor::{resolve_python_path, AppState};
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::ipc::{CallbackFn, InvokeBody, InvokeResponseBody};
use tauri::test::{
    get_ipc_response, mock_builder, mock_context, noop_assets, MockRuntime, INVOKE_KEY,
};
use tauri::webview::InvokeRequest;
use tauri::{App, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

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

/// Probe `import fused_engine, psutil` in the configured Python interpreter; fail fast unless
/// `FUSE_ALLOW_SKIP_PYTHON_INTEGRATION=1` is explicitly set outside CI.
pub fn require_real_sidecar_python() -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    let py = resolve_python_path();
    let probe = Command::new(&py)
        .args(["-c", "import fused_engine, psutil"])
        .env("PYTHONUTF8", "1")
        .env("PYTHONNOUSERSITE", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();
    match probe {
        Ok(out) if out.status.success() => Ok(Some(py)),
        Ok(out) if !allow_python_skip() => Err(format!(
            "Real sidecar Python ({}) failed `import fused_engine, psutil`: {}",
            py.display(),
            String::from_utf8_lossy(&out.stderr)
        )
        .into()),
        Err(e) if !allow_python_skip() => Err(e.into()),
        _ => Ok(None),
    }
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

pub fn write_mock_sidecar_wrapper(
    dir: &Path,
    real_py: &Path,
    stem: &str,
) -> Result<PathBuf, std::io::Error> {
    let script_path = dir.join(format!("{stem}.py"));
    let py_source = [
        "import http.server, json, os, socketserver, sys, threading",
        "class H(http.server.BaseHTTPRequestHandler):",
        "    def log_message(self, *a): pass",
        "    def do_POST(self):",
        "        self.send_response(200); self.end_headers()",
        "        threading.Thread(target=self.server.shutdown, daemon=True).start()",
        "    def do_GET(self):",
        "        self.send_response(200); self.end_headers(); self.wfile.write(b'{\"status\":\"ok\"}')",
        "srv = socketserver.TCPServer(('127.0.0.1', 0), H)",
        "port = srv.server_address[1]",
        "sys.stdout.write('FUSED_READY ' + json.dumps({'port': port, 'pid': os.getpid(), 'version': '0.1.0'}) + '\\n')",
        "sys.stdout.flush()",
        "srv.serve_forever()",
    ]
    .join("\n");
    fs::write(&script_path, py_source)?;
    write_python_wrapper(dir, real_py, stem, &script_path)
}

pub fn build_mock_app(
) -> Result<(App<MockRuntime>, WebviewWindow<MockRuntime>), Box<dyn std::error::Error>> {
    let specta = specta_builder::<MockRuntime>();
    let app = mock_builder()
        .manage(AppState::default())
        .invoke_handler(specta.invoke_handler())
        .build(mock_context(noop_assets()))?;
    specta.mount_events(&app);
    let webview = WebviewWindowBuilder::new(&app, "main", WebviewUrl::default()).build()?;
    Ok((app, webview))
}

pub fn repo_resources_dir() -> PathBuf {
    let raw = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../resources");
    raw.canonicalize().map_or(raw, |canon| {
        let s = canon.to_string_lossy();
        s.strip_prefix(r"\\?\")
            .map_or_else(|| canon.clone(), PathBuf::from)
    })
}

pub fn ensure_test_exe_resources_linked() -> Result<(), Box<dyn std::error::Error>> {
    let exe_path = std::env::current_exe()?;
    let exe_dir = exe_path.parent().ok_or("missing current_exe parent")?;
    let target_res = exe_dir.join("resources");
    if target_res.join("duckdb_extensions").is_dir() {
        return Ok(());
    }
    let src_res = repo_resources_dir();
    #[cfg(windows)]
    {
        let status = Command::new("cmd.exe")
            .args([
                "/c",
                "mklink",
                "/J",
                &target_res.to_string_lossy(),
                &src_res.to_string_lossy(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()?;
        if !status.success() && !target_res.join("duckdb_extensions").is_dir() {
            return Err("Failed to link resources into test exe_dir".into());
        }
    }
    #[cfg(not(windows))]
    {
        std::os::unix::fs::symlink(&src_res, &target_res)?;
    }
    Ok(())
}

pub fn guard_real_sidecar_python() -> Option<EnvVarGuard> {
    let win_venv =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../engine/.venv/Scripts/python.exe");
    if win_venv.is_file() {
        return Some(EnvVarGuard::remove("FUSED_PYTHON_PATH"));
    }
    let unix_venv =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../engine/.venv/bin/python");
    if unix_venv.is_file() {
        return Some(EnvVarGuard::set("FUSED_PYTHON_PATH", unix_venv));
    }
    None
}

pub fn invoke_ipc(
    webview: &WebviewWindow<MockRuntime>,
    cmd: &str,
    body: InvokeBody,
) -> Result<Result<InvokeResponseBody, serde_json::Value>, Box<dyn std::error::Error>> {
    let url = if cfg!(any(windows, target_os = "android")) {
        "http://tauri.localhost"
    } else {
        "tauri://localhost"
    }
    .parse()?;
    Ok(get_ipc_response(
        webview,
        InvokeRequest {
            cmd: cmd.to_string(),
            callback: CallbackFn(0),
            error: CallbackFn(1),
            url,
            body,
            headers: tauri::http::HeaderMap::default(),
            invoke_key: INVOKE_KEY.to_string(),
        },
    ))
}
