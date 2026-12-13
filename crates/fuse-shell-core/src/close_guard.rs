//! Tauri-free close-guard state machine and active-job drain evaluation.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::sidecar_http::{cancel_and_drain_jobs, fetch_active_jobs, ActiveJobSummary};
use crate::state::EngineEndpoint;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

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

impl CloseGuardState {
    /// Returns `true` once the close guard has approved closing the window.
    #[must_use]
    pub fn is_closing_approved(&self) -> bool {
        self.closing_approved.load(Ordering::Acquire)
    }

    /// Atomically acquire the in-progress guard if no close-guard check is currently running.
    #[must_use]
    pub fn try_begin_close(self: &Arc<Self>) -> Option<CloseInProgressGuard> {
        self.close_in_progress
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| CloseInProgressGuard {
                state: Arc::clone(self),
                armed: true,
            })
    }
}

/// RAII guard clearing `close_in_progress` on drop unless disarmed after approving window close.
pub struct CloseInProgressGuard {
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

/// Execute the off-thread close-guard check, disarming `progress_guard` and invoking
/// `on_allow_close` when closing is approved.
pub fn run_close_guard_task(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_in_progress_guard_resets_flag_on_unwind_unless_disarmed() {
        let state = Arc::new(CloseGuardState::default());
        assert!(!state.is_closing_approved());
        let g_panic = state.try_begin_close().expect("first acquire succeeds");
        assert!(
            state.try_begin_close().is_none(),
            "re-entrant acquire must return None"
        );
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            run_close_guard_task(g_panic, || None, |_| true, || panic!("dialog panic"));
        }));
        assert!(unwind.is_err());
        assert!(state.close_in_progress.load(Ordering::Acquire));
        assert!(state.is_closing_approved());

        let state2 = Arc::new(CloseGuardState::default());
        let g_confirm_panic = state2.try_begin_close().expect("acquire succeeds");
        let unwind2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _hold = g_confirm_panic;
            panic!("confirm_cancel panicked before disarm");
        }));
        assert!(unwind2.is_err());
        assert!(!state2.close_in_progress.load(Ordering::Acquire));
        assert!(!state2.is_closing_approved());
    }
}
