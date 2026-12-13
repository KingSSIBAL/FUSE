//! Unit tests for the background sidecar health watchdog.

use super::*;
use std::cell::RefCell;
use std::sync::mpsc::sync_channel;
use std::sync::Arc;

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
    let restart_times: RefCell<Vec<Instant>> = RefCell::new(Vec::new());
    let exit2 = run_health_watchdog(
        &rx2,
        Duration::from_millis(8),
        &lock,
        || false,
        |()| restart_times.borrow_mut().push(Instant::now()),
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

    shutting_down.store(true, Ordering::Release);
    let res_shut = try_trip_circuit_breaker(&lock, &restart_gen, &shutting_down, 2, || {
        unreachable!("must not emit engine-watchdog-tripped during shutdown");
    });
    assert_eq!(res_shut, Err(WatchdogExitReason::Stopped));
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
                manual_gen.fetch_add(1, Ordering::Release);
            }
        },
    );
    assert_eq!(
        exit,
        WatchdogExitReason::CircuitBreakerTripped { attempts: 5 }
    );
    assert_eq!(armed_gen, 2);
    assert_eq!(restarts, 9);
}

#[test]
fn park_watchdog_until_rearmed_handles_rearm_shutdown_and_stop_signal() {
    let (_stop_tx, stop_rx) = sync_channel::<()>(1);
    let manual_gen = AtomicU64::new(3);
    let shutting_down = AtomicBool::new(false);

    // Already re-armed generation returns true immediately.
    assert!(park_watchdog_until_rearmed(
        &stop_rx,
        &manual_gen,
        &shutting_down,
        2,
        Duration::from_millis(5),
    ));

    // Shutting down flag returns false.
    shutting_down.store(true, Ordering::Release);
    assert!(!park_watchdog_until_rearmed(
        &stop_rx,
        &manual_gen,
        &shutting_down,
        3,
        Duration::from_millis(5),
    ));

    // Explicit stop signal returns false while not shutting down.
    let (explicit_tx, explicit_rx) = sync_channel::<()>(1);
    let active_flag = AtomicBool::new(false);
    assert!(explicit_tx.try_send(()).is_ok());
    assert!(!park_watchdog_until_rearmed(
        &explicit_rx,
        &manual_gen,
        &active_flag,
        3,
        Duration::from_millis(5),
    ));

    // Disconnected stop channel returns false.
    let (dropped_tx, closed_rx) = sync_channel::<()>(1);
    drop(dropped_tx);
    assert!(!park_watchdog_until_rearmed(
        &closed_rx,
        &manual_gen,
        &active_flag,
        3,
        Duration::from_millis(5),
    ));

    // Concurrent manual_restart_gen advance wakes parked watchdog and returns true.
    let (_keep_tx, wait_rx) = sync_channel::<()>(1);
    let gen_shared = Arc::new(AtomicU64::new(10));
    let gen_bg = Arc::clone(&gen_shared);
    let bumper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(15));
        gen_bg.fetch_add(1, Ordering::Release);
    });
    assert!(park_watchdog_until_rearmed(
        &wait_rx,
        &gen_shared,
        &active_flag,
        10,
        Duration::from_millis(5),
    ));
    assert!(bumper.join().is_ok());
}

#[test]
fn try_trip_circuit_breaker_returns_lock_poisoned_when_mutex_is_poisoned() {
    let poisoned = Arc::new(Mutex::new(()));
    let p_clone = Arc::clone(&poisoned);
    let _ = std::thread::spawn(move || {
        let _guard = p_clone.lock();
        panic!("poison for try_trip_circuit_breaker");
    })
    .join();
    let restart_gen = AtomicU64::new(0);
    let shutting_down = AtomicBool::new(false);
    let res = try_trip_circuit_breaker(&poisoned, &restart_gen, &shutting_down, 0, || {
        unreachable!("must not emit on poisoned lock");
    });
    assert_eq!(res, Err(WatchdogExitReason::LockPoisoned));
}

#[test]
fn manual_restart_while_lock_held_skips_auto_restart_and_resets_misses() {
    let (stop_tx, stop_rx) = sync_channel::<()>(1);
    let (third_miss_tx, third_miss_rx) = sync_channel::<()>(1);
    let lock = Arc::new(Mutex::new(()));
    let manual_gen = Arc::new(AtomicU64::new(0));
    let lock_bg = Arc::clone(&lock);
    let gen_bg = Arc::clone(&manual_gen);

    let held = lock.lock().expect("unpoisoned");
    let worker = std::thread::spawn(move || {
        let mut polls = 0usize;
        let mut restarts = 0usize;
        let res = run_health_watchdog_inner(
            &stop_rx,
            Duration::from_millis(1),
            Duration::from_secs(10),
            &lock_bg,
            Some(&gen_bg),
            || {
                polls += 1;
                if polls == 3 {
                    let _ = third_miss_tx.try_send(());
                }
                if polls >= 4 {
                    let _ = stop_tx.try_send(());
                    return true;
                }
                false
            },
            |()| false,
            |()| restarts += 1,
        );
        (res, restarts, polls)
    });
    // Wait deterministically until poll #3 has failed (misses == 3) and the worker is about
    // to contend on `supervisor_lock`, then bump `manual_gen` and release the lock.
    third_miss_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("worker reached poll #3");
    manual_gen.fetch_add(1, Ordering::Release);
    drop(held);

    let ((exit, observed_gen), restarts, polls) = worker.join().expect("worker joined");
    assert_eq!(exit, WatchdogExitReason::Stopped);
    assert_eq!(observed_gen, 1);
    assert_eq!(restarts, 0);
    assert!(polls >= 4);
}
