//! Window `CloseRequested` guard confirming and draining active engine jobs before shutdown.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::sidecar_http::{cancel_and_drain_jobs, fetch_active_jobs, ActiveJobSummary};
use crate::supervisor::{AppState, EngineEndpoint};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tauri::Manager;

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
