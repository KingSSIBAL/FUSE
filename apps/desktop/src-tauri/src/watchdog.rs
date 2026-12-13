//! Background sidecar health-check and auto-restart watchdog Tauri wiring.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub use fuse_shell_core::watchdog::{
    run_health_watchdog_with_liveness, WatchdogExitReason, WatchdogStopGuard,
    WATCHDOG_LIVE_HANG_POLLS, WATCHDOG_LIVE_HANG_TIMEOUT,
};

use crate::boot_log::record_startup_error;
use crate::paths::resolve_logs_dir;
use crate::sidecar_http::check_health;
use crate::supervisor::{
    AppState, EngineRestarted, EngineWatchdogTripped, Supervisor, SupervisorError,
};
use fuse_shell_core::watchdog::{
    park_watchdog_until_rearmed, run_health_watchdog_inner, try_trip_circuit_breaker,
};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::Duration;
use tauri_specta::Event as _;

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
