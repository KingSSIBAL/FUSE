//! FUSE Desktop Shell: Tauri IPC, `WebView2` Isolation, Watchdog & Diagnostics Bundle.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub mod supervisor;

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
pub use supervisor::{
    export_diagnostics_bundle, get_engine_endpoint, resolve_python_path, restart_engine, AppState,
    EngineEndpoint, Supervisor, SupervisorError,
};
use tauri::{Emitter, Manager};
use wait_timeout::ChildExt;

/// Resolve the FUSE logs directory (`FUSE_LOG_DIR` -> `%APPDATA%\FUSE\logs` -> `%TEMP%\FUSE\logs`).
#[must_use]
pub fn resolve_logs_dir() -> PathBuf {
    let dir = std::env::var("FUSE_LOG_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| dirs::config_dir().map(|d| d.join("FUSE/logs")))
        .unwrap_or_else(|| std::env::temp_dir().join("FUSE/logs"));
    let _ = fs::create_dir_all(&dir);
    dir
}

/// Format current wall-clock time as `(epoch_seconds, "YYYY-MM-DDTHH:MM:SS.mmmZ")`.
#[must_use]
pub fn format_utc_now() -> (u64, String) {
    let dur = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    (dur.as_secs(), format_epoch_utc(dur.as_secs(), dur.subsec_millis()))
}

/// Format `(epoch_seconds, subsec_millis)` as `"YYYY-MM-DDTHH:MM:SS.mmmZ"`.
#[must_use]
pub fn format_epoch_utc(secs: u64, millis: u32) -> String {
    let dt = time::OffsetDateTime::from_unix_timestamp(i64::try_from(secs).unwrap_or(0))
        .unwrap_or(time::OffsetDateTime::UNIX_EPOCH);
    let (yr, mo, dy, hr, mn, sc) = (dt.year(), u8::from(dt.month()), dt.day(), dt.hour(), dt.minute(), dt.second());
    format!("{yr:04}-{mo:02}-{dy:02}T{hr:02}:{mn:02}:{sc:02}.{millis:03}Z")
}

/// Install a process-wide panic hook appending crash metadata to `<logs_dir>/rust_panic.log`.
pub fn install_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let ((epoch, iso), cur) = (format_utc_now(), std::thread::current());
        let th = cur.name().unwrap_or("<unnamed>");
        let loc = info.location().map_or_else(|| "<unknown>".to_string(), ToString::to_string);
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "<non-string panic payload>".to_string());
        let logs_dir = resolve_logs_dir();
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(logs_dir.join("rust_panic.log")) {
            let _ = writeln!(f, "[{iso} epoch={epoch}] thread={th} location={loc} panic={msg}");
        }
        prev(info);
    }));
}

fn python_diag_cmd(token: Option<&str>) -> Command {
    let mut cmd = Command::new(resolve_python_path());
    cmd.args(["-m", "fused_engine.diagnostics"])
        .env("PYTHONUTF8", "1")
        .env("PYTHONNOUSERSITE", "1");
    #[cfg(debug_assertions)]
    {
        let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../engine/src");
        if src.exists() {
            cmd.env("PYTHONPATH", src);
        }
    }
    if let Some(tok) = token.filter(|t| !t.is_empty()) {
        cmd.env("FUSED_DIAG_TOKEN", tok);
    }
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    cmd
}

fn run_diag_cmd(mut cmd: Command, timeout: Duration) -> Result<Option<Output>, SupervisorError> {
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    let mut job = Some(supervisor::create_kill_on_close_job()?);
    let mut child = cmd.spawn()?;
    #[cfg(windows)]
    if let Some(j) = job.as_ref() {
        if let Err(e) = supervisor::assign_process_to_job(j, &child) {
            drop(job.take());
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
    }
    let (sout, serr) = (child.stdout.take(), child.stderr.take());
    let (status, stdout, stderr) = std::thread::scope(|s| {
        let out_h = s.spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut pipe) = sout {
                let _ = pipe.read_to_end(&mut buf);
            }
            buf
        });
        let err_h = s.spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut pipe) = serr {
                let _ = pipe.read_to_end(&mut buf);
            }
            buf
        });
        let status = if let Ok(Some(st)) = child.wait_timeout(timeout) {
            Some(st)
        } else {
            #[cfg(windows)]
            drop(job.take());
            let _ = child.kill();
            let _ = child.wait();
            None
        };
        (status, out_h.join().unwrap_or_default(), err_h.join().unwrap_or_default())
    });
    Ok(status.map(|st| Output { status: st, stdout, stderr }))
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

/// Check whether `output_path` is a safe, non-directory, non-reserved `.zip` file path.
#[must_use]
pub fn is_valid_diagnostics_zip_path(output_path: &Path) -> bool {
    if output_path.is_dir() || output_path.as_os_str().to_string_lossy().ends_with(['/', '\\']) {
        return false;
    }
    let (Some(raw_name), Some(raw_stem), Some(ext)) = (
        output_path.file_name(),
        output_path.file_stem(),
        output_path.extension(),
    ) else {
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
    !is_windows_reserved_stem(trimmed) && !is_windows_reserved_stem(primary)
}

/// Build a deflate-compressed, PII-redacted `.zip` diagnostic support bundle via Python delegator.
///
/// # Errors
/// Returns an error if `output_path` is not a valid `.zip` file path or the Python diagnostics delegator fails.
pub fn build_diagnostics_bundle(
    output_path: &Path,
    logs_dir: &Path,
    endpoint: Option<&EngineEndpoint>,
) -> Result<PathBuf, SupervisorError> {
    build_diagnostics_bundle_with_timeout(output_path, logs_dir, endpoint, Duration::from_secs(15))
}

/// Build a `.zip` diagnostic support bundle via Python delegator with a configurable `timeout`.
///
/// # Errors
/// Returns an error if `output_path` is not a valid `.zip` file path, the delegator times out, or it fails.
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
    let tok = endpoint.map(|e| e.token.as_str()).filter(|t| !t.is_empty());
    let port = endpoint.map_or_else(String::new, |e| e.port.to_string());
    let (op, ld) = (output_path.to_string_lossy(), logs_dir.to_string_lossy());
    let mut cmd = python_diag_cmd(tok);
    cmd.args(["bundle", &op, &ld, &port, env!("CARGO_PKG_VERSION"), std::env::consts::OS, std::env::consts::ARCH]);
    let Some(out) = run_diag_cmd(cmd, timeout)? else {
        return Err(SupervisorError::DiagnosticsSubprocess(format!("Diagnostics bundle timed out after {timeout:?}")));
    };
    if !out.status.success() {
        return Err(SupervisorError::DiagnosticsSubprocess(String::from_utf8_lossy(&out.stderr).into_owned()));
    }
    Ok(output_path.to_path_buf())
}

/// Register all desktop shell IPC commands on any `tauri::Builder<R>`.
#[must_use]
pub fn register_ipc_handlers<R: tauri::Runtime>(builder: tauri::Builder<R>) -> tauri::Builder<R> {
    builder.invoke_handler(tauri::generate_handler![
        get_engine_endpoint,
        restart_engine,
        export_diagnostics_bundle,
    ])
}

/// Construct the typed `tauri-specta` IPC builder registering all desktop shell commands.
#[must_use]
pub fn specta_builder() -> tauri_specta::Builder<tauri::Wry> {
    tauri_specta::Builder::<tauri::Wry>::new().commands(tauri_specta::collect_commands![
        get_engine_endpoint,
        restart_engine::<tauri::Wry>,
        export_diagnostics_bundle,
    ])
}

/// Export auto-generated TypeScript IPC bindings to `output`.
///
/// # Errors
///
/// Returns an error string if TypeScript generation or writing to `output` fails.
pub fn export_ts_bindings(output: &Path) -> Result<(), String> {
    specta_builder().export(specta_typescript::Typescript::default(), output).map_err(|e| e.to_string())
}

/// RAII guard signaling the health watchdog thread to stop when dropped.
pub struct WatchdogStopGuard(pub SyncSender<()>);

impl Drop for WatchdogStopGuard {
    fn drop(&mut self) {
        let _ = self.0.try_send(());
    }
}

/// Poll engine health on `poll_interval`, restarting under `supervisor_lock` after 3 consecutive misses.
pub fn run_health_watchdog<S>(
    stop_rx: &Receiver<()>,
    poll_interval: Duration,
    supervisor_lock: &Mutex<S>,
    mut is_healthy: impl FnMut() -> bool,
    mut on_restart: impl FnMut(&mut S),
) {
    let mut misses: u8 = 0;
    while matches!(stop_rx.recv_timeout(poll_interval), Err(RecvTimeoutError::Timeout)) {
        if is_healthy() {
            misses = 0;
            continue;
        }
        misses = misses.saturating_add(1);
        if misses >= 3 {
            misses = 0;
            if let Ok(mut sup_guard) = supervisor_lock.lock() {
                if matches!(stop_rx.try_recv(), Ok(()) | Err(TryRecvError::Disconnected)) {
                    break;
                }
                if !is_healthy() {
                    on_restart(&mut sup_guard);
                }
            }
        }
    }
}

/// Spawn the background sidecar health-check and auto-restart watchdog thread.
pub fn spawn_health_watchdog<R: tauri::Runtime>(
    app_handle: tauri::AppHandle<R>,
    state: &AppState,
    stop_rx: Receiver<()>,
    poll_interval: Duration,
) {
    let (endpoint_lock, supervisor_lock) = (Arc::clone(&state.endpoint), Arc::clone(&state.supervisor));
    std::thread::spawn(move || {
        let is_healthy = || {
            endpoint_lock
                .read()
                .ok()
                .and_then(|g| g.as_ref().map(|ep| ep.port))
                .is_some_and(supervisor::check_health)
        };
        run_health_watchdog(&stop_rx, poll_interval, &supervisor_lock, is_healthy, |sup_guard| {
            if let Ok(ep) = AppState::restart_with_guard(sup_guard, &endpoint_lock) {
                let _ = app_handle.emit("engine-restarted", &ep);
            }
        });
    });
}

/// Unminimize, show, and focus the `"main"` webview window on single-instance handoff.
pub fn focus_main_window<R: tauri::Runtime>(app: &tauri::AppHandle<R>) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

/// Start the Python engine sidecar and spawn the background health watchdog.
///
/// # Errors
///
/// Returns an error if starting the Python sidecar fails.
pub fn initialize_shell_runtime<R: tauri::Runtime>(
    app_handle: tauri::AppHandle<R>,
    state: &AppState,
    watchdog_rx: Option<Receiver<()>>,
    poll_interval: Duration,
) -> Result<(), SupervisorError> {
    state
        .restart_sidecar()
        .inspect_err(|e| eprintln!("[supervisor] Failed to start engine: {e}"))?;
    if let Some(rx) = watchdog_rx {
        spawn_health_watchdog(app_handle, state, rx, poll_interval);
    }
    Ok(())
}

/// Stop the health watchdog and drop the active `Supervisor` on application exit.
pub fn shutdown_shell_runtime(watchdog_tx: &SyncSender<()>, state: &AppState) {
    let _ = watchdog_tx.try_send(());
    if let Ok(mut guard) = state.supervisor.lock() {
        let _ = guard.take();
    }
}

/// Configure `WebView2` user-data and browser-argument environment variables while respecting caller overrides.
pub fn configure_webview2_env() {
    let webview_dir = std::env::var("WEBVIEW2_USER_DATA_FOLDER")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map_or_else(
            || dirs::config_dir().unwrap_or_else(std::env::temp_dir).join("FUSE/WebView2Data"),
            PathBuf::from,
        );
    let _ = fs::create_dir_all(&webview_dir);
    std::env::set_var("WEBVIEW2_USER_DATA_FOLDER", &webview_dir);
    let hardened_args =
        "--disable-features=msSmartScreenProtection,Translate --disable-background-networking --disable-sync --no-first-run";
    let merged_args = match std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS")
        .ok()
        .filter(|v| !v.trim().is_empty())
    {
        Some(existing) if existing.contains("--disable-background-networking") => existing,
        Some(existing) => format!("{existing} {hardened_args}"),
        None => hardened_args.to_string(),
    };
    std::env::set_var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", merged_args);
    let fixed = std::env::current_exe()
        .ok()
        .and_then(|e| e.ancestors().skip(1).map(|p| p.join("WebView2")).find(|c| c.join("msedgewebview2.exe").exists()))
        .or_else(|| {
            std::env::var("FUSE_WEBVIEW2_DIR")
                .ok()
                .map(PathBuf::from)
                .filter(|p| p.join("msedgewebview2.exe").exists())
        });
    if let Some(dir) = fixed {
        std::env::set_var("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER", dir);
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    install_panic_hook();

    #[cfg(windows)]
    configure_webview2_env();

    let (watchdog_tx, watchdog_rx) = sync_channel::<()>(1);
    let _stop_guard = WatchdogStopGuard(watchdog_tx.clone());
    let mut rx_opt = Some(watchdog_rx);

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| focus_main_window(app)))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_window_state::Builder::default().build())
        .plugin(tauri_plugin_clipboard_manager::init())
        .manage(AppState::default())
        .setup(move |app| {
            let app_state = app.state::<AppState>();
            initialize_shell_runtime(app.handle().clone(), &app_state, rx_opt.take(), Duration::from_secs(5))?;
            Ok(())
        })
        .invoke_handler(specta_builder().invoke_handler())
        .build(tauri::generate_context!());

    match app {
        Ok(app) => app.run(move |app_handle, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                shutdown_shell_runtime(&watchdog_tx, &app_handle.state::<AppState>());
            }
        }),
        Err(e) => eprintln!("[tauri] Error while running application: {e}"),
    }
}
