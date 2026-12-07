//! Integration tests for the background health watchdog: transient misses,
//! exponential backoff, circuit breaker, and live-hang grace window.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

mod common;

use common::TestResult;
use fuse_desktop_lib::supervisor::GRACEFUL_SHUTDOWN_WAIT;
use fuse_desktop_lib::{
    run_health_watchdog_with_liveness, WatchdogExitReason, WATCHDOG_LIVE_HANG_TIMEOUT,
};
use std::sync::mpsc::sync_channel;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[test]
fn test_health_watchdog_recovery_and_stop_signal() -> TestResult {
    let (stop_tx, stop_rx) = sync_channel::<()>(1);
    let supervisor_lock = Mutex::new(0u32);
    let responses = [
        false, false, true, // transient misses reset counter
        false, false, false, false, // 3 misses + post-lock unhealthy -> restart
        false, false, false, true, // 3 misses + post-lock healthy -> skip restart
        true, // triggers stop signal
    ];
    let mut idx = 0usize;
    let mut restarts = 0u32;

    run_health_watchdog_with_liveness(
        &stop_rx,
        Duration::ZERO,
        WATCHDOG_LIVE_HANG_TIMEOUT,
        &supervisor_lock,
        || {
            let healthy = responses.get(idx).copied().unwrap_or(true);
            idx += 1;
            if idx == responses.len() {
                let _ = stop_tx.try_send(());
            }
            healthy
        },
        |_| false,
        |guard| {
            *guard += 1;
            restarts += 1;
        },
    );

    assert_eq!(idx, responses.len());
    assert_eq!(restarts, 1);
    assert_eq!(*supervisor_lock.lock().map_err(|_| "poisoned")?, 1);

    let (shutdown_send, shutdown_recv) = sync_channel::<()>(1);
    let mut checks2 = 0usize;
    let mut restarts2 = 0u32;
    run_health_watchdog_with_liveness(
        &shutdown_recv,
        Duration::ZERO,
        WATCHDOG_LIVE_HANG_TIMEOUT,
        &supervisor_lock,
        || {
            checks2 += 1;
            if checks2 == 3 {
                let _ = shutdown_send.try_send(());
            }
            false
        },
        |_| false,
        |_| {
            restarts2 += 1;
        },
    );
    assert_eq!(checks2, 3);
    assert_eq!(restarts2, 0);
    Ok(())
}

#[test]
fn test_watchdog_exponential_backoff_and_circuit_breaker() -> TestResult {
    let (_stop_tx, stop_rx) = sync_channel::<()>(1);
    let supervisor_lock = Mutex::new(0u32);
    let restarts = std::cell::Cell::new(0u32);
    let mut injected_healthy = false;
    let exit_reason = run_health_watchdog_with_liveness(
        &stop_rx,
        Duration::ZERO,
        WATCHDOG_LIVE_HANG_TIMEOUT,
        &supervisor_lock,
        || {
            if restarts.get() == 4 && !injected_healthy {
                injected_healthy = true;
                return true;
            }
            false
        },
        |_| false,
        |guard| {
            *guard += 1;
            restarts.set(restarts.get() + 1);
        },
    );
    assert_eq!(
        exit_reason,
        WatchdogExitReason::CircuitBreakerTripped { attempts: 5 }
    );
    assert_eq!(restarts.get(), 9);
    assert_eq!(*supervisor_lock.lock().map_err(|_| "poisoned")?, 9);

    let (_stop_tx2, stop_rx2) = sync_channel::<()>(1);
    let mut prod_restarts = 0u32;
    let start_prod = Instant::now();
    let exit_prod = run_health_watchdog_with_liveness(
        &stop_rx2,
        Duration::from_millis(2),
        WATCHDOG_LIVE_HANG_TIMEOUT,
        &supervisor_lock,
        || false,
        |_| false,
        |_| {
            prod_restarts += 1;
        },
    );
    assert_eq!(
        exit_prod,
        WatchdogExitReason::CircuitBreakerTripped { attempts: 5 }
    );
    assert_eq!(prod_restarts, 5);
    assert!(
        start_prod.elapsed() >= Duration::from_millis(50),
        "Expected non-zero exponential backoff across 5 restarts"
    );

    let (cancel_send, cancel_recv) = sync_channel::<()>(1);
    let mut restart_at: Option<Instant> = None;
    let exit_reason2 = run_health_watchdog_with_liveness(
        &cancel_recv,
        Duration::from_millis(80),
        WATCHDOG_LIVE_HANG_TIMEOUT,
        &supervisor_lock,
        || false,
        |_| false,
        |_| {
            restart_at = Some(Instant::now());
            let _ = cancel_send.try_send(());
        },
    );
    assert_eq!(exit_reason2, WatchdogExitReason::Stopped);
    let elapsed_after_restart = restart_at.ok_or("expected restart before stop")?.elapsed();
    assert!(
        elapsed_after_restart < Duration::from_millis(40),
        "Stop signal during backoff should cancel immediately, took {elapsed_after_restart:?}"
    );
    Ok(())
}

#[test]
fn test_health_watchdog_defers_live_busy_sidecar_and_restarts_immediately_when_dead() {
    assert!(
        (60..=90).contains(&WATCHDOG_LIVE_HANG_TIMEOUT.as_secs()),
        "Live hang timeout must be 60-90s, got {WATCHDOG_LIVE_HANG_TIMEOUT:?}"
    );
    assert!(
        GRACEFUL_SHUTDOWN_WAIT >= Duration::from_secs(6),
        "Graceful shutdown wait must exceed 2s JobManager cancel window with WAL checkpoint headroom, got {GRACEFUL_SHUTDOWN_WAIT:?}"
    );

    let (busy_send, busy_recv) = sync_channel::<()>(1);
    let lock = Mutex::new(true);
    let mut polls = 0usize;
    let mut restarts = 0u32;
    let exit = run_health_watchdog_with_liveness(
        &busy_recv,
        Duration::from_millis(5),
        Duration::from_secs(10),
        &lock,
        || {
            polls += 1;
            if polls >= 6 {
                let _ = busy_send.try_send(());
                return true;
            }
            false
        },
        |alive| *alive,
        |_| restarts += 1,
    );
    assert_eq!(exit, WatchdogExitReason::Stopped);
    assert_eq!(restarts, 0, "Live busy sidecar must not be killed early");

    let (crash_send, crash_recv) = sync_channel::<()>(1);
    let lock2 = Mutex::new(true);
    let polls2 = std::cell::Cell::new(0usize);
    let mut restarts2 = 0u32;
    let start2 = Instant::now();
    let exit2 = run_health_watchdog_with_liveness(
        &crash_recv,
        Duration::from_millis(5),
        Duration::from_secs(10),
        &lock2,
        || {
            polls2.set(polls2.get() + 1);
            false
        },
        |alive| {
            if polls2.get() >= 4 {
                *alive = false;
            }
            *alive
        },
        |_| {
            restarts2 += 1;
            let _ = crash_send.try_send(());
        },
    );
    assert_eq!(exit2, WatchdogExitReason::Stopped);
    assert_eq!(restarts2, 1);
    assert!(
        start2.elapsed() < Duration::from_secs(2),
        "Dead sidecar must recover immediately, took {:?}",
        start2.elapsed()
    );

    let (hang_send, hang_recv) = sync_channel::<()>(1);
    let lock3 = Mutex::new(true);
    let mut restarts3 = 0u32;
    let start3 = Instant::now();
    let exit3 = run_health_watchdog_with_liveness(
        &hang_recv,
        Duration::from_millis(5),
        Duration::from_millis(50),
        &lock3,
        || false,
        |alive| *alive,
        |_| {
            restarts3 += 1;
            let _ = hang_send.try_send(());
        },
    );
    assert_eq!(exit3, WatchdogExitReason::Stopped);
    assert_eq!(restarts3, 1);
    assert!(start3.elapsed() >= Duration::from_millis(50));
}
