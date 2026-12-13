//! Tauri-free sidecar health-check and auto-restart watchdog state machine with circuit breaker.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::sync::Mutex;
use std::time::{Duration, Instant};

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

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn run_health_watchdog_inner<S>(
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

/// Attempt to trip the watchdog circuit breaker under `supervisor_lock`, suppressing the event
/// if shutdown started or a concurrent manual restart advanced `manual_restart_gen`.
///
/// # Errors
///
/// Returns `WatchdogExitReason::LockPoisoned` if `supervisor_lock` is poisoned, or
/// `WatchdogExitReason::Stopped` if `shutting_down` is set.
#[doc(hidden)]
pub fn try_trip_circuit_breaker<S>(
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

/// Park a tripped watchdog thread until shutdown/stop (`false`) or manual re-arm (`true`).
#[doc(hidden)]
pub fn park_watchdog_until_rearmed(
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

#[cfg(test)]
#[path = "watchdog_tests.rs"]
mod tests;
