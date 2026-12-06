//! FUSE Desktop Shell: Tauri IPC, `WebView2` Isolation, Watchdog & Diagnostics Bundle.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub mod diagnostics;
pub mod supervisor;

pub use diagnostics::{
    build_diagnostics_bundle, build_diagnostics_bundle_with_timeout, is_valid_diagnostics_zip_path,
    ENGINE_LOG_TAIL_BYTES,
};
use std::fmt::Display;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
pub use supervisor::{
    cancel_and_drain_jobs, export_diagnostics_bundle, fetch_active_jobs, get_engine_endpoint,
    resolve_python_path, restart_engine, try_fetch_active_jobs, ActiveJobSummary, AppState,
    EngineEndpoint, EngineRestarted, EngineWatchdogTripped, Supervisor, SupervisorError,
    GRACEFUL_SHUTDOWN_WAIT,
};
use tauri::Manager;
use tauri_specta::Event as _;

/// Resolve the FUSE logs directory (`FUSE_LOG_DIR` -> `%APPDATA%\FUSE\logs` -> `%TEMP%\FUSE\logs`).
#[must_use]
pub fn resolve_logs_dir() -> PathBuf {
    let dir = std::env::var("FUSE_LOG_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| dirs::config_dir().map(|d| d.join("FUSE").join("logs")))
        .unwrap_or_else(|| std::env::temp_dir().join("FUSE").join("logs"));
    let _ = fs::create_dir_all(&dir);
    dir
}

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

/// Construct the typed `tauri-specta` IPC builder registering all desktop shell commands and events.
#[must_use]
pub fn specta_builder<R: tauri::Runtime>() -> tauri_specta::Builder<R> {
    tauri_specta::Builder::<R>::new()
        .commands(tauri_specta::collect_commands![
            get_engine_endpoint,
            restart_engine::<tauri::Wry>,
            export_diagnostics_bundle,
        ])
        .events(tauri_specta::collect_events![
            EngineRestarted,
            EngineWatchdogTripped,
        ])
}

/// Export auto-generated TypeScript IPC bindings to `output`.
///
/// # Errors
///
/// Returns an error string if TypeScript generation or writing to `output` fails.
#[cfg(feature = "ts-export")]
pub fn export_ts_bindings(output: &Path) -> Result<(), String> {
    specta_builder::<tauri::Wry>()
        .export(specta_typescript::Typescript::default(), output)
        .map_err(|e| e.to_string())
}

/// RAII guard signaling the health watchdog thread to stop when dropped.
pub struct WatchdogStopGuard(pub SyncSender<()>);

impl Drop for WatchdogStopGuard {
    fn drop(&mut self) {
        let _ = self.0.try_send(());
    }
}

/// Termination reason returned by [`run_health_watchdog_with_liveness`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchdogExitReason {
    Stopped,
    LockPoisoned,
    CircuitBreakerTripped { attempts: usize },
}

/// Poll multiplier for the live-sidecar grace window (`5s * 15 = 75s` in production).
pub const WATCHDOG_LIVE_HANG_POLLS: u32 = 15;
/// Grace window granted to a live sidecar (`child.try_wait() == Ok(None)`) under heavy load
/// before the health watchdog treats persistent `/health` timeouts as a deadlock and restarts it.
pub const WATCHDOG_LIVE_HANG_TIMEOUT: Duration = Duration::from_secs(75);
/// Maximum time the `CloseRequested` guard waits for cancelled active jobs to drain before closing.
pub const CLOSE_JOB_DRAIN_TIMEOUT: Duration = Duration::from_secs(3);

/// Decision returned by [`evaluate_close_guard`] when a window close is requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseGuardOutcome {
    AllowClose,
    KeepOpen,
}

/// Re-entrancy and approval flags for the main window `CloseRequested` active-job guard.
#[derive(Default)]
pub struct CloseGuardState {
    closing_approved: AtomicBool,
    close_in_progress: AtomicBool,
}

struct CloseInProgressGuard {
    state: Arc<CloseGuardState>,
    armed: bool,
}

impl Drop for CloseInProgressGuard {
    fn drop(&mut self) {
        if self.armed {
            self.state.close_in_progress.store(false, Ordering::Release);
        }
    }
}

fn run_close_guard_task(
    mut progress_guard: CloseInProgressGuard,
    get_endpoint: impl Fn() -> Option<EngineEndpoint>,
    confirm_cancel: impl FnOnce(&[ActiveJobSummary]) -> bool,
    on_allow_close: impl FnOnce(),
) {
    if evaluate_close_guard_with_provider(get_endpoint, confirm_cancel, CLOSE_JOB_DRAIN_TIMEOUT)
        == CloseGuardOutcome::AllowClose
    {
        progress_guard
            .state
            .closing_approved
            .store(true, Ordering::Release);
        progress_guard.armed = false;
        on_allow_close();
    }
}

/// Inspect active sidecar jobs on window close, re-reading the current endpoint after user
/// confirmation so a sidecar restart while the dialog is open targets the live sidecar.
pub fn evaluate_close_guard_with_provider(
    get_endpoint: impl Fn() -> Option<EngineEndpoint>,
    confirm_cancel: impl FnOnce(&[ActiveJobSummary]) -> bool,
    drain_timeout: Duration,
) -> CloseGuardOutcome {
    let Some(initial_ep) = get_endpoint() else {
        return CloseGuardOutcome::AllowClose;
    };
    let active = fetch_active_jobs(&initial_ep, Duration::from_millis(1500));
    if active.is_empty() {
        return CloseGuardOutcome::AllowClose;
    }
    if !confirm_cancel(&active) {
        return CloseGuardOutcome::KeepOpen;
    }
    let Some(current_ep) = get_endpoint() else {
        return CloseGuardOutcome::AllowClose;
    };
    if current_ep == initial_ep {
        let _ = cancel_and_drain_jobs(&current_ep, &active, drain_timeout);
    } else {
        let live_active = fetch_active_jobs(&current_ep, Duration::from_millis(1500));
        if !live_active.is_empty() {
            let _ = cancel_and_drain_jobs(&current_ep, &live_active, drain_timeout);
        }
    }
    CloseGuardOutcome::AllowClose
}

/// Inspect active sidecar jobs on window close, prompting before cancelling and draining them.
pub fn evaluate_close_guard(
    endpoint: Option<&EngineEndpoint>,
    confirm_cancel: impl FnOnce(&[ActiveJobSummary]) -> bool,
    drain_timeout: Duration,
) -> CloseGuardOutcome {
    evaluate_close_guard_with_provider(|| endpoint.cloned(), confirm_cancel, drain_timeout)
}

/// Guard `WindowEvent::CloseRequested` off the UI thread so active jobs are confirmed and
/// cancelled cleanly before closing without freezing the Win32 message loop.
pub fn handle_close_requested<R: tauri::Runtime>(
    window: &tauri::Window<R>,
    api: &tauri::CloseRequestApi,
    guard: &Arc<CloseGuardState>,
    confirm_cancel: impl FnOnce(&[ActiveJobSummary]) -> bool + Send + 'static,
) {
    if guard.closing_approved.load(Ordering::Acquire) {
        return;
    }
    api.prevent_close();
    if guard
        .close_in_progress
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let progress_guard = CloseInProgressGuard {
        state: Arc::clone(guard),
        armed: true,
    };
    let endpoint_lock = Arc::clone(&window.app_handle().state::<AppState>().endpoint);
    let win = window.clone();
    std::thread::spawn(move || {
        run_close_guard_task(
            progress_guard,
            move || endpoint_lock.read().ok().and_then(|g| g.clone()),
            confirm_cancel,
            || {
                if win.close().is_err() {
                    let _ = win.destroy();
                }
            },
        );
    });
}

fn sync_manual_restart_gen(
    manual_restart_gen: Option<&AtomicU64>,
    observed_gen: &mut u64,
    misses: &mut u8,
    consecutive_restarts: &mut usize,
    unhealthy_since: &mut Option<Instant>,
) -> bool {
    if let Some(gen_counter) = manual_restart_gen {
        let cur = gen_counter.load(Ordering::Acquire);
        if cur != *observed_gen {
            *observed_gen = cur;
            *misses = 0;
            *consecutive_restarts = 0;
            *unhealthy_since = None;
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn run_health_watchdog_inner<S>(
    stop_rx: &Receiver<()>,
    poll_interval: Duration,
    live_hang_timeout: Duration,
    supervisor_lock: &Mutex<S>,
    manual_restart_gen: Option<&AtomicU64>,
    mut is_healthy: impl FnMut() -> bool,
    mut is_alive: impl FnMut(&mut S) -> bool,
    mut on_restart: impl FnMut(&mut S),
) -> (WatchdogExitReason, u64) {
    const MISSES_BEFORE_RESTART: u8 = 3;
    const MAX_CONSECUTIVE_RESTARTS: usize = 5;

    let max_backoff = poll_interval.saturating_mul(16);
    let mut misses: u8 = 0;
    let mut consecutive_restarts: usize = 0;
    let mut unhealthy_since: Option<Instant> = None;
    let mut observed_gen = manual_restart_gen.map_or(0, |g| g.load(Ordering::Acquire));

    while matches!(
        stop_rx.recv_timeout(poll_interval),
        Err(RecvTimeoutError::Timeout)
    ) {
        let _ = sync_manual_restart_gen(
            manual_restart_gen,
            &mut observed_gen,
            &mut misses,
            &mut consecutive_restarts,
            &mut unhealthy_since,
        );
        if is_healthy() {
            misses = 0;
            consecutive_restarts = 0;
            unhealthy_since = None;
            continue;
        }
        let first_miss_at = *unhealthy_since.get_or_insert_with(Instant::now);
        misses = misses.saturating_add(1);
        if misses < MISSES_BEFORE_RESTART {
            continue;
        }

        let restarted = {
            let Ok(mut sup_guard) = supervisor_lock.lock() else {
                eprintln!("[watchdog] supervisor mutex poisoned; stopping health watchdog");
                return (WatchdogExitReason::LockPoisoned, observed_gen);
            };
            if matches!(stop_rx.try_recv(), Ok(()) | Err(TryRecvError::Disconnected)) {
                return (WatchdogExitReason::Stopped, observed_gen);
            }
            if sync_manual_restart_gen(
                manual_restart_gen,
                &mut observed_gen,
                &mut misses,
                &mut consecutive_restarts,
                &mut unhealthy_since,
            ) || (is_alive(&mut sup_guard) && first_miss_at.elapsed() < live_hang_timeout)
            {
                false
            } else if is_healthy() {
                misses = 0;
                consecutive_restarts = 0;
                unhealthy_since = None;
                false
            } else {
                misses = 0;
                unhealthy_since = None;
                if consecutive_restarts >= MAX_CONSECUTIVE_RESTARTS {
                    return (
                        WatchdogExitReason::CircuitBreakerTripped {
                            attempts: consecutive_restarts,
                        },
                        observed_gen,
                    );
                }
                on_restart(&mut sup_guard);
                true
            }
        };

        if restarted {
            let shift = u32::try_from(consecutive_restarts).unwrap_or(30).min(30);
            let backoff = poll_interval
                .saturating_mul(1_u32 << shift)
                .min(max_backoff);
            consecutive_restarts = consecutive_restarts.saturating_add(1);
            if !backoff.is_zero()
                && !matches!(
                    stop_rx.recv_timeout(backoff),
                    Err(RecvTimeoutError::Timeout)
                )
            {
                return (WatchdogExitReason::Stopped, observed_gen);
            }
            let _ = sync_manual_restart_gen(
                manual_restart_gen,
                &mut observed_gen,
                &mut misses,
                &mut consecutive_restarts,
                &mut unhealthy_since,
            );
        }
    }
    (WatchdogExitReason::Stopped, observed_gen)
}

/// Poll engine health on `poll_interval`, deferring restart up to `live_hang_timeout` when
/// `is_alive` reports the sidecar process is still running under heavy load, while restarting
/// immediately after 3 consecutive misses if the process has exited.
pub fn run_health_watchdog_with_liveness<S>(
    stop_rx: &Receiver<()>,
    poll_interval: Duration,
    live_hang_timeout: Duration,
    supervisor_lock: &Mutex<S>,
    is_healthy: impl FnMut() -> bool,
    is_alive: impl FnMut(&mut S) -> bool,
    on_restart: impl FnMut(&mut S),
) -> WatchdogExitReason {
    run_health_watchdog_inner(
        stop_rx,
        poll_interval,
        live_hang_timeout,
        supervisor_lock,
        None,
        is_healthy,
        is_alive,
        on_restart,
    )
    .0
}

#[cfg(test)]
fn run_health_watchdog<S>(
    stop_rx: &Receiver<()>,
    poll_interval: Duration,
    supervisor_lock: &Mutex<S>,
    is_healthy: impl FnMut() -> bool,
    on_restart: impl FnMut(&mut S),
) -> WatchdogExitReason {
    run_health_watchdog_with_liveness(
        stop_rx,
        poll_interval,
        WATCHDOG_LIVE_HANG_TIMEOUT,
        supervisor_lock,
        is_healthy,
        |_| false,
        on_restart,
    )
}

fn try_trip_circuit_breaker<S>(
    supervisor_lock: &Mutex<S>,
    manual_restart_gen: &AtomicU64,
    shutting_down: &AtomicBool,
    armed_gen: u64,
    emit_tripped: impl FnOnce(),
) -> Result<bool, WatchdogExitReason> {
    let Ok(_sup_guard) = supervisor_lock.lock() else {
        return Err(WatchdogExitReason::LockPoisoned);
    };
    if shutting_down.load(Ordering::Acquire) {
        return Err(WatchdogExitReason::Stopped);
    }
    if manual_restart_gen.load(Ordering::Acquire) != armed_gen {
        return Ok(false);
    }
    emit_tripped();
    Ok(true)
}

fn park_watchdog_until_rearmed(
    stop_rx: &Receiver<()>,
    manual_restart_gen: &AtomicU64,
    shutting_down: &AtomicBool,
    armed_gen: u64,
    tripped_poll: Duration,
) -> bool {
    while manual_restart_gen.load(Ordering::Acquire) == armed_gen {
        if shutting_down.load(Ordering::Acquire)
            || !matches!(
                stop_rx.recv_timeout(tripped_poll),
                Err(RecvTimeoutError::Timeout)
            )
        {
            return false;
        }
    }
    true
}

/// Spawn the background sidecar health-check and auto-restart watchdog thread.
/// When the circuit breaker trips, the thread parks until either shutdown or a manual
/// `restart_engine` / `AppState::restart_sidecar` call advances `manual_restart_gen`.
pub fn spawn_health_watchdog<R: tauri::Runtime>(
    app_handle: tauri::AppHandle<R>,
    state: &AppState,
    stop_rx: Receiver<()>,
    poll_interval: Duration,
) {
    let (endpoint_lock, supervisor_lock, shutting_down, manual_restart_gen) = (
        Arc::clone(&state.endpoint),
        Arc::clone(&state.supervisor),
        Arc::clone(&state.shutting_down),
        Arc::clone(&state.manual_restart_gen),
    );
    std::thread::spawn(move || {
        let is_healthy = || {
            endpoint_lock
                .read()
                .ok()
                .and_then(|g| g.as_ref().map(|ep| ep.port))
                .is_some_and(supervisor::check_health)
        };
        let live_hang_timeout = poll_interval
            .saturating_mul(WATCHDOG_LIVE_HANG_POLLS)
            .min(WATCHDOG_LIVE_HANG_TIMEOUT);
        let tripped_poll = poll_interval
            .min(Duration::from_millis(250))
            .max(Duration::from_millis(5));

        loop {
            let (reason, armed_gen) = run_health_watchdog_inner(
                &stop_rx,
                poll_interval,
                live_hang_timeout,
                &supervisor_lock,
                Some(&manual_restart_gen),
                is_healthy,
                |sup_guard| sup_guard.as_mut().is_some_and(Supervisor::is_child_alive),
                |sup_guard| match AppState::restart_with_guard(
                    sup_guard,
                    &endpoint_lock,
                    &shutting_down,
                ) {
                    Ok(ep) => {
                        let _ = EngineRestarted(ep).emit(&app_handle);
                    }
                    Err(SupervisorError::ShuttingDown) => {}
                    Err(err) => {
                        record_startup_error(
                            &resolve_logs_dir(),
                            "Engine health watchdog restart failed",
                            &err,
                        );
                    }
                },
            );
            match reason {
                WatchdogExitReason::Stopped => break,
                WatchdogExitReason::LockPoisoned => {
                    record_startup_error(
                        &resolve_logs_dir(),
                        "Engine health watchdog halted",
                        &SupervisorError::LockPoisoned,
                    );
                    break;
                }
                WatchdogExitReason::CircuitBreakerTripped { attempts } => {
                    let attempts_u32 = u32::try_from(attempts).unwrap_or(u32::MAX);
                    match try_trip_circuit_breaker(
                        &supervisor_lock,
                        &manual_restart_gen,
                        &shutting_down,
                        armed_gen,
                        || {
                            let _ = EngineWatchdogTripped(attempts_u32).emit(&app_handle);
                        },
                    ) {
                        Ok(false) => continue,
                        Err(WatchdogExitReason::Stopped) => break,
                        Err(_) => {
                            record_startup_error(
                                &resolve_logs_dir(),
                                "Engine health watchdog halted",
                                &SupervisorError::LockPoisoned,
                            );
                            break;
                        }
                        Ok(true) => {}
                    }
                    record_startup_error(
                        &resolve_logs_dir(),
                        "Engine health watchdog circuit breaker tripped",
                        &format!("Halted auto-restart after {attempts} consecutive restarts"),
                    );
                    if !park_watchdog_until_rearmed(
                        &stop_rx,
                        &manual_restart_gen,
                        &shutting_down,
                        armed_gen,
                        tripped_poll,
                    ) {
                        break;
                    }
                }
            }
        }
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

/// Set the shutdown barrier, stop the health watchdog, and drop the active `Supervisor` on exit.
pub fn shutdown_shell_runtime(watchdog_tx: &SyncSender<()>, state: &AppState) {
    state.shutting_down.store(true, Ordering::SeqCst);
    let _ = watchdog_tx.try_send(());
    if let Ok(mut guard) = state.supervisor.lock() {
        if let Ok(mut ep) = state.endpoint.write() {
            *ep = None;
        }
        let _ = guard.take();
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
    let webview_dir = std::env::var("WEBVIEW2_USER_DATA_FOLDER")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map_or_else(
            || {
                dirs::config_dir()
                    .unwrap_or_else(std::env::temp_dir)
                    .join("FUSE")
                    .join("WebView2Data")
            },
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
    let current_exe = std::env::current_exe().ok();
    if let Some(dir) = find_drop_in_webview2_dir(current_exe.as_deref()) {
        std::env::set_var("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER", dir);
    }
}

pub fn run() {
    install_panic_hook();

    #[cfg(windows)]
    configure_webview2_env();

    let (watchdog_tx, watchdog_rx) = sync_channel::<()>(1);
    let _stop_guard = WatchdogStopGuard(watchdog_tx.clone());
    let mut rx_opt = Some(watchdog_rx);
    let close_guard = Arc::new(CloseGuardState::default());

    let specta = specta_builder::<tauri::Wry>();
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            focus_main_window(app);
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_window_state::Builder::default().build())
        .plugin(tauri_plugin_clipboard_manager::init())
        .manage(AppState::default())
        .on_window_event(move |window, event| {
            if window.label() != "main" {
                return;
            }
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let app_for_dialog = window.app_handle().clone();
                handle_close_requested(window, api, &close_guard, move |jobs| {
                    if std::env::var_os("CI").is_some() {
                        return true;
                    }
                    let summary = jobs
                        .iter()
                        .map(|j| j.kind.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    tauri_plugin_dialog::DialogExt::dialog(&app_for_dialog)
                        .message(format!(
                            "A FUSE background job is still active ({summary}).\n\n\
                             Closing now will cancel the job and wait for it to flush safely. \
                             Do you want to cancel and exit?"
                        ))
                        .title("Active Job Running")
                        .kind(tauri_plugin_dialog::MessageDialogKind::Warning)
                        .buttons(tauri_plugin_dialog::MessageDialogButtons::OkCancelCustom(
                            "Cancel Job & Exit".to_string(),
                            "Keep Running".to_string(),
                        ))
                        .blocking_show()
                });
            }
        })
        .setup(move |app| {
            specta.mount_events(app);
            let app_state = app.state::<AppState>();
            if let Err(err) = initialize_shell_runtime(
                app.handle().clone(),
                &app_state,
                rx_opt.take(),
                Duration::from_secs(5),
            ) {
                record_startup_error(
                    &resolve_logs_dir(),
                    "Failed to initialize FUSE engine",
                    &err,
                );
                if std::env::var_os("CI").is_none() {
                    tauri_plugin_dialog::DialogExt::dialog(app)
                        .message(format!("FUSE failed to start the Python engine:\n\n{err}"))
                        .title("FUSE Startup Error")
                        .kind(tauri_plugin_dialog::MessageDialogKind::Error)
                        .blocking_show();
                }
                return Err(Box::new(err));
            }
            Ok(())
        })
        .invoke_handler(specta_builder::<tauri::Wry>().invoke_handler())
        .build(tauri::generate_context!());

    match app {
        Ok(app) => app.run(move |app_handle, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                shutdown_shell_runtime(&watchdog_tx, &app_handle.state::<AppState>());
            }
        }),
        Err(e) => {
            if !matches!(e, tauri::Error::Setup(_)) {
                record_startup_error(&resolve_logs_dir(), "Error while running application", &e);
            }
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn format_utc_now_returns_recent_iso_timestamp() {
        let (epoch, iso) = format_utc_now();
        assert!(epoch > 1_700_000_000, "unexpected epoch: {epoch}");
        assert_eq!(iso.len(), 24);
        assert!(iso.ends_with('Z'));
        assert_eq!(&iso[..19], &format_epoch_utc(epoch, 0)[..19]);
    }

    #[test]
    fn watchdog_stop_guard_signals_channel_on_drop() {
        let (tx, rx) = sync_channel::<()>(1);
        let guard = WatchdogStopGuard(tx);
        drop(guard);
        assert!(rx.try_recv().is_ok());
    }

    #[test]
    fn run_health_watchdog_counts_misses_and_grows_backoff() {
        let (stop_tx, stop_rx) = sync_channel::<()>(1);
        let lock = Mutex::new(());
        let probes = [false, false, true, true];
        let mut idx = 0usize;
        let mut restarts = 0u32;
        let exit = run_health_watchdog(
            &stop_rx,
            Duration::ZERO,
            &lock,
            || {
                let ok = probes.get(idx).copied().unwrap_or(true);
                idx += 1;
                if idx == probes.len() {
                    let _ = stop_tx.try_send(());
                }
                ok
            },
            |()| restarts += 1,
        );
        assert_eq!(exit, WatchdogExitReason::Stopped);
        assert_eq!(restarts, 0);

        let (_tx2, rx2) = sync_channel::<()>(1);
        let restart_times: RefCell<Vec<std::time::Instant>> = RefCell::new(Vec::new());
        let exit2 = run_health_watchdog(
            &rx2,
            Duration::from_millis(8),
            &lock,
            || false,
            |()| restart_times.borrow_mut().push(std::time::Instant::now()),
        );
        assert_eq!(
            exit2,
            WatchdogExitReason::CircuitBreakerTripped { attempts: 5 }
        );
        let times = restart_times.into_inner();
        assert_eq!(times.len(), 5);
        assert!(times[4].duration_since(times[0]) >= Duration::from_millis(100));
        assert!(times[3].duration_since(times[2]) > times[1].duration_since(times[0]));
    }

    #[test]
    fn run_health_watchdog_breaks_cleanly_when_supervisor_lock_is_poisoned() {
        let (_stop_tx, stop_rx) = sync_channel::<()>(1);
        let poisoned = Arc::new(Mutex::new(()));
        let p_clone = Arc::clone(&poisoned);
        let _ = std::thread::spawn(move || {
            let _guard = p_clone.lock();
            panic!("poison supervisor mutex");
        })
        .join();
        assert!(poisoned.is_poisoned());

        let mut polls = 0usize;
        let exit = run_health_watchdog(
            &stop_rx,
            Duration::ZERO,
            &poisoned,
            || {
                polls += 1;
                false
            },
            |()| unreachable!("must not restart on poisoned mutex"),
        );
        assert_eq!(exit, WatchdogExitReason::LockPoisoned);
        assert_eq!(polls, 3);
    }

    #[test]
    fn try_trip_circuit_breaker_guards_against_concurrent_manual_restart_and_shutdown() {
        let lock = Arc::new(Mutex::new(()));
        let restart_gen = Arc::new(AtomicU64::new(1));
        let shutting_down = AtomicBool::new(false);

        // 1. Concurrent manual restart holds `supervisor_lock`, advances `manual_restart_gen` + emits
        //    `"engine-restarted"`, then releases lock -> `try_trip_circuit_breaker` suppresses `"tripped"`.
        let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let held_guard = lock.lock().expect("unpoisoned");
        let lock_bg = Arc::clone(&lock);
        let gen_bg = Arc::clone(&restart_gen);
        let ev_bg = Arc::clone(&events);
        let trip_thread = std::thread::spawn(move || {
            let shut = AtomicBool::new(false);
            try_trip_circuit_breaker(&lock_bg, &gen_bg, &shut, 1, || {
                ev_bg.lock().expect("unpoisoned").push("tripped");
            })
        });
        restart_gen.fetch_add(1, Ordering::Release);
        events.lock().expect("unpoisoned").push("restarted");
        drop(held_guard);
        let res_suppressed = trip_thread.join().expect("trip_thread ok");
        assert_eq!(res_suppressed, Ok(false));
        assert_eq!(*events.lock().expect("unpoisoned"), vec!["restarted"]);

        // 2. When `manual_restart_gen == armed_gen`, `emit_tripped` runs while holding `supervisor_lock`.
        let mut emitted = false;
        let res_tripped = try_trip_circuit_breaker(&lock, &restart_gen, &shutting_down, 2, || {
            assert!(
                lock.try_lock().is_err(),
                "emit_tripped must execute while holding supervisor_lock"
            );
            emitted = true;
        });
        assert_eq!(res_tripped, Ok(true));
        assert!(emitted);

        // 3. Shutdown suppresses stale trip emission.
        shutting_down.store(true, Ordering::Release);
        let res_shut = try_trip_circuit_breaker(&lock, &restart_gen, &shutting_down, 2, || {
            unreachable!("must not emit engine-watchdog-tripped during shutdown");
        });
        assert_eq!(res_shut, Err(WatchdogExitReason::Stopped));
    }

    #[test]
    fn close_in_progress_guard_resets_flag_on_unwind_unless_disarmed() {
        let state = Arc::new(CloseGuardState::default());
        state.close_in_progress.store(true, Ordering::Release);
        let g_panic = CloseInProgressGuard {
            state: Arc::clone(&state),
            armed: true,
        };
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            run_close_guard_task(g_panic, || None, |_| true, || panic!("dialog panic"));
        }));
        assert!(unwind.is_err());
        assert!(state.close_in_progress.load(Ordering::Acquire));
        assert!(state.closing_approved.load(Ordering::Acquire));

        let state2 = Arc::new(CloseGuardState::default());
        state2.close_in_progress.store(true, Ordering::Release);
        let g_confirm_panic = CloseInProgressGuard {
            state: Arc::clone(&state2),
            armed: true,
        };
        let unwind2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _hold = g_confirm_panic;
            panic!("confirm_cancel panicked before disarm");
        }));
        assert!(unwind2.is_err());
        assert!(!state2.close_in_progress.load(Ordering::Acquire));
        assert!(!state2.closing_approved.load(Ordering::Acquire));
    }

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
    fn manual_restart_mid_backoff_resets_watchdog_consecutive_restarts() {
        let (_stop_tx, stop_rx) = sync_channel::<()>(1);
        let lock = Mutex::new(());
        let manual_gen = AtomicU64::new(1);
        let mut restarts = 0usize;

        let (exit, armed_gen) = run_health_watchdog_inner(
            &stop_rx,
            Duration::ZERO,
            Duration::from_secs(10),
            &lock,
            Some(&manual_gen),
            || false,
            |()| false,
            |()| {
                restarts += 1;
                if restarts == 4 {
                    // Simulate manual `restart_engine` after 4 failed auto-restarts.
                    manual_gen.fetch_add(1, Ordering::Release);
                }
            },
        );
        assert_eq!(
            exit,
            WatchdogExitReason::CircuitBreakerTripped { attempts: 5 }
        );
        assert_eq!(armed_gen, 2);
        assert_eq!(
            restarts, 9,
            "4 restarts before manual restart + fresh 5-attempt budget after reset = 9"
        );
    }
}
