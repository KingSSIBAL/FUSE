//! Unit tests for the background sidecar health watchdog.

use super::*;
use std::cell::RefCell;
use std::sync::mpsc::sync_channel;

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
