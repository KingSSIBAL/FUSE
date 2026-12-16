//! FUSE Desktop Shell: Tauri IPC, `WebView2` Isolation, Watchdog & Diagnostics Bundle.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub use fuse_shell_core::{boot_log, diagnostics, paths, sidecar_http, webview2_check};

pub mod close_guard;
pub mod ipc;
pub mod state;
pub mod supervisor;
pub mod watchdog;

pub use boot_log::{format_epoch_utc, format_utc_now, install_panic_hook, record_startup_error};
pub use close_guard::{
    evaluate_close_guard, evaluate_close_guard_with_provider, handle_close_requested,
    CloseGuardOutcome, CloseGuardState, CLOSE_JOB_DRAIN_TIMEOUT,
};
pub use diagnostics::{
    build_diagnostics_bundle, build_diagnostics_bundle_with_timeout, is_valid_diagnostics_zip_path,
    resolve_confined_diagnostics_output_path, ENGINE_LOG_TAIL_BYTES,
};
#[cfg(feature = "ts-export")]
pub use ipc::export_ts_bindings;
pub use ipc::{export_diagnostics_bundle, get_engine_endpoint, restart_engine, specta_builder};
pub use paths::{
    configure_webview2_env, detect_portable_root, find_drop_in_webview2_dir, is_noninteractive,
    parse_env_flag, resolve_data_dir, resolve_diagnostics_export_dir, resolve_env_or_config_dir,
    resolve_logs_dir, resolve_portable_data_dir, resolve_portable_temp_dir, resolve_python_path,
    resolve_resources_dir, DIAGNOSTICS_EXPORT_DIR_ENV, NONINTERACTIVE_ENV, PORTABLE_FLAG_FILE,
};
pub use sidecar_http::{
    cancel_and_drain_jobs, fetch_active_jobs, try_fetch_active_jobs, ActiveJobSummary,
};
pub use supervisor::{
    AppState, EngineEndpoint, EngineRestarted, EngineWatchdogTripped, Supervisor, SupervisorError,
    GRACEFUL_SHUTDOWN_WAIT,
};
pub use watchdog::{
    run_health_watchdog_with_liveness, spawn_health_watchdog, WatchdogExitReason,
    WatchdogStopGuard, WATCHDOG_LIVE_HANG_POLLS, WATCHDOG_LIVE_HANG_TIMEOUT,
};
pub use webview2_check::{
    build_missing_webview2_dialog_command, default_evergreen_install_dirs,
    detect_webview2_runtime_with, ensure_webview2_available, ensure_webview2_available_with,
    find_webview2_exe_in_dir, format_missing_webview2_message, is_valid_webview2_version,
    parse_reg_query_pv, query_registry_pv, WebView2Runtime, EVERGREEN_REGISTRY_KEYS,
    SIMULATE_MISSING_WEBVIEW2_ENV, WEBVIEW2_MISSING_TITLE,
};

use std::sync::atomic::Ordering;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;
use std::time::Duration;
use tauri::Manager;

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

/// Append a timestamped boot step to `<logs>/boot_trace.log` for startup diagnostics.
fn trace_boot_step(step: &str) {
    use std::io::Write as _;
    let (_, stamp) = format_utc_now();
    let path = resolve_logs_dir().join("boot_trace.log");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(f, "[{stamp}] {step}");
    }
}

/// Verify the `WebView2` runtime and point it at the app data dir on Windows.
#[cfg(windows)]
fn prepare_webview2() {
    if ensure_webview2_available().is_err() {
        std::process::exit(1);
    }
    trace_boot_step("ensure_webview2_available:ok");
    configure_webview2_env();
    trace_boot_step("configure_webview2_env:ok");
}

pub fn run() {
    trace_boot_step("run:start");
    install_panic_hook();

    #[cfg(windows)]
    prepare_webview2();

    let (watchdog_tx, watchdog_rx) = sync_channel::<()>(1);
    let _stop_guard = WatchdogStopGuard(watchdog_tx.clone());
    let mut rx_opt = Some(watchdog_rx);
    let close_guard = Arc::new(CloseGuardState::default());

    let specta = specta_builder::<tauri::Wry>();
    let portable_mode = resolve_portable_data_dir().is_some();
    let mut builder = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            focus_main_window(app);
        }))
        .plugin(tauri_plugin_dialog::init());
    if !portable_mode {
        builder = builder.plugin(tauri_plugin_window_state::Builder::default().build());
    }
    let app = builder
        .plugin(tauri_plugin_clipboard_manager::init())
        .manage(AppState::default())
        .on_window_event(move |window, event| {
            if window.label() != "main" {
                return;
            }
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let app_for_dialog = window.app_handle().clone();
                handle_close_requested(window, api, &close_guard, move |jobs| {
                    if is_noninteractive() {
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
            trace_boot_step("setup:entered");
            specta.mount_events(app);
            let app_state = app.state::<AppState>();
            trace_boot_step("initialize_shell_runtime:start");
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
                if !is_noninteractive() {
                    tauri_plugin_dialog::DialogExt::dialog(app)
                        .message(format!("FUSE failed to start the Python engine:\n\n{err}"))
                        .title("FUSE Startup Error")
                        .kind(tauri_plugin_dialog::MessageDialogKind::Error)
                        .blocking_show();
                }
                return Err(Box::new(err));
            }
            trace_boot_step("initialize_shell_runtime:ok");
            Ok(())
        })
        .invoke_handler(specta_builder::<tauri::Wry>().invoke_handler())
        .build(tauri::generate_context!());
    trace_boot_step("builder_build:done");

    match app {
        Ok(app) => {
            trace_boot_step("app_run:start");
            app.run(move |app_handle, event| {
                if matches!(event, tauri::RunEvent::Exit) {
                    shutdown_shell_runtime(&watchdog_tx, &app_handle.state::<AppState>());
                }
            });
        }
        Err(e) => {
            if !matches!(e, tauri::Error::Setup(_)) {
                record_startup_error(&resolve_logs_dir(), "Error while running application", &e);
            }
            std::process::exit(1);
        }
    }
}
