//! Background sidecar health-check and auto-restart watchdog with circuit breaker.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::boot_log::record_startup_error;
use crate::paths::resolve_logs_dir;
use crate::sidecar_http::check_health;
use crate::supervisor::{
    AppState, EngineRestarted, EngineWatchdogTripped, Supervisor, SupervisorError,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri_specta::Event as _;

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
                .is_some_and(check_health)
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

#[cfg(test)]
#[path = "watchdog_tests.rs"]
mod tests;
