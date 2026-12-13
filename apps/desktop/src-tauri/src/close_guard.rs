//! Window `CloseRequested` guard confirming and draining active engine jobs before shutdown.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub use fuse_shell_core::close_guard::{
    evaluate_close_guard, evaluate_close_guard_with_provider, CloseGuardOutcome, CloseGuardState,
    CLOSE_JOB_DRAIN_TIMEOUT,
};

use crate::sidecar_http::ActiveJobSummary;
use crate::state::AppState;
use fuse_shell_core::close_guard::run_close_guard_task;
use std::sync::Arc;
use tauri::Manager;

/// Guard `WindowEvent::CloseRequested` off the UI thread so active jobs are confirmed and
/// cancelled cleanly before closing without freezing the Win32 message loop.
pub fn handle_close_requested<R: tauri::Runtime>(
    window: &tauri::Window<R>,
    api: &tauri::CloseRequestApi,
    guard: &Arc<CloseGuardState>,
    confirm_cancel: impl FnOnce(&[ActiveJobSummary]) -> bool + Send + 'static,
) {
    if guard.is_closing_approved() {
        return;
    }
    api.prevent_close();
    let Some(progress_guard) = guard.try_begin_close() else {
        return;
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
