//! FUSE Shell Core: Tauri-free sidecar supervision, loopback HTTP, diagnostics,
//! path resolution, `WebView2` detection, close-guard logic, and health watchdog.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub mod boot_log;
pub mod close_guard;
pub mod diagnostics;
pub mod paths;
pub mod sidecar_http;
pub mod state;
pub mod supervisor;
pub mod watchdog;
pub mod webview2_check;

pub use boot_log::{format_epoch_utc, format_utc_now, install_panic_hook, record_startup_error};
pub use close_guard::{
    evaluate_close_guard, evaluate_close_guard_with_provider, CloseGuardOutcome, CloseGuardState,
    CLOSE_JOB_DRAIN_TIMEOUT,
};
pub use diagnostics::{
    build_diagnostics_bundle, build_diagnostics_bundle_with_timeout, is_valid_diagnostics_zip_path,
    resolve_confined_diagnostics_output_path, ENGINE_LOG_TAIL_BYTES,
};
pub use paths::{
    configure_webview2_env, detect_portable_root, find_drop_in_webview2_dir, is_noninteractive,
    parse_env_flag, resolve_data_dir, resolve_diagnostics_export_dir, resolve_env_or_config_dir,
    resolve_logs_dir, resolve_portable_data_dir, resolve_portable_temp_dir, resolve_python_path,
    resolve_resources_dir, DIAGNOSTICS_EXPORT_DIR_ENV, NONINTERACTIVE_ENV, PORTABLE_FLAG_FILE,
};
pub use sidecar_http::{
    cancel_and_drain_jobs, check_health, fetch_active_jobs, try_fetch_active_jobs, ActiveJobSummary,
};
pub use state::{AppState, EngineEndpoint, SupervisorError};
pub use supervisor::{Supervisor, GRACEFUL_SHUTDOWN_WAIT};
pub use watchdog::{
    run_health_watchdog_with_liveness, WatchdogExitReason, WatchdogStopGuard,
    WATCHDOG_LIVE_HANG_POLLS, WATCHDOG_LIVE_HANG_TIMEOUT,
};
pub use webview2_check::{
    build_missing_webview2_dialog_command, default_evergreen_install_dirs,
    detect_webview2_runtime_with, ensure_webview2_available, ensure_webview2_available_with,
    find_webview2_exe_in_dir, format_missing_webview2_message, is_valid_webview2_version,
    parse_reg_query_pv, query_registry_pv, WebView2Runtime, EVERGREEN_REGISTRY_KEYS,
    SIMULATE_MISSING_WEBVIEW2_ENV, WEBVIEW2_MISSING_TITLE,
};
