//! In-process Tauri IPC integration tests for watchdog auto-restart,
//! circuit-breaker re-arming, shutdown barrier, and live-hang grace window.

use crate::common::{
    build_mock_app, invoke_ipc, require_python_interpreter, unique_temp_dir,
    write_mock_sidecar_wrapper, write_platform_script, write_python_wrapper, EnvVarGuard,
    MockHttpServer, TestResult, ENV_LOCK,
};
use fuse_desktop_lib::supervisor::{AppState, EngineEndpoint};
use fuse_desktop_lib::{
    focus_main_window, initialize_shell_runtime, shutdown_shell_runtime, spawn_health_watchdog,
    WatchdogStopGuard,
};
use std::fs;
use std::time::Duration;
use tauri::ipc::InvokeBody;
use tauri::{Listener, Manager};

#[test]
fn test_ipc_watchdog_rearms_after_circuit_breaker_and_respects_shutdown_barrier() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(real_py) = require_python_interpreter()? else {
        return Ok(());
    };

    let dir = unique_temp_dir("watchdog_rearm_shutdown")?;
    let logs_dir = dir.join("logs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&data_dir)?;

    let healthy_wrapper = write_mock_sidecar_wrapper(&dir, &real_py, "rearm_healthy")?;
    let failing_wrapper = write_platform_script(
        &dir,
        "rearm_fail",
        "@echo boot_fail 1>&2\r\n@exit /b 4\r\n",
        "#!/bin/sh\necho boot_fail >&2\nexit 4\n",
    )?;

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &healthy_wrapper);

        let (app, webview) = build_mock_app()?;
        let (restarted_tx, restarted_rx) = std::sync::mpsc::channel::<EngineEndpoint>();
        let (tripped_tx, tripped_rx) = std::sync::mpsc::channel::<usize>();
        let l_restart = app.listen("engine-restarted", move |ev| {
            if let Ok(ep) = serde_json::from_str::<EngineEndpoint>(ev.payload()) {
                let _ = restarted_tx.send(ep);
            }
        });
        let l_tripped = app.listen("engine-watchdog-tripped", move |ev| {
            if let Ok(attempts) = serde_json::from_str::<usize>(ev.payload()) {
                let _ = tripped_tx.send(attempts);
            }
        });

        let (watchdog_tx, watchdog_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let stop_guard = WatchdogStopGuard(watchdog_tx.clone());
        let state = app.state::<AppState>();
        initialize_shell_runtime(
            app.handle().clone(),
            &state,
            Some(watchdog_rx),
            Duration::from_millis(4),
        )?;

        {
            let _fail_py = EnvVarGuard::set("FUSED_PYTHON_PATH", &failing_wrapper);
            if let Ok(mut sup_guard) = state.supervisor.lock() {
                let _ = sup_guard.take();
            }
            if let Ok(mut ep_guard) = state.endpoint.write() {
                *ep_guard = None;
            }
            let attempts = tripped_rx.recv_timeout(Duration::from_secs(5))?;
            assert_eq!(attempts, 5);
        }

        let ep_manual: EngineEndpoint =
            invoke_ipc(&webview, "restart_engine", InvokeBody::default())?
                .map_err(|e| format!("manual restart_engine failed: {e}"))?
                .deserialize()?;
        let _ = restarted_rx.recv_timeout(Duration::from_secs(2))?;

        if let Ok(mut sup_guard) = state.supervisor.lock() {
            let _ = sup_guard.take();
        }
        if let Ok(mut ep_guard) = state.endpoint.write() {
            *ep_guard = None;
        }
        let ep_rearmed = restarted_rx.recv_timeout(Duration::from_secs(5))?;
        assert_ne!(ep_rearmed.pid, ep_manual.pid);

        shutdown_shell_runtime(&watchdog_tx, &state);
        let post_shutdown = invoke_ipc(&webview, "restart_engine", InvokeBody::default())?;
        match post_shutdown {
            Err(serde_json::Value::String(msg)) => {
                assert!(
                    msg.to_ascii_lowercase().contains("shutting down"),
                    "Expected shutting down error, got: {msg}"
                );
            }
            other => return Err(format!("Expected Err after shutdown, got {other:?}").into()),
        }
        assert!(state.supervisor.lock().map_err(|_| "poisoned")?.is_none());

        app.unlisten(l_restart);
        app.unlisten(l_tripped);
        drop(stop_guard);
        Ok(())
    })();

    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_shell_runtime_watchdog_auto_restart_emits_event() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(real_py) = require_python_interpreter()? else {
        return Ok(());
    };
    let dir = unique_temp_dir("watchdog_shell")?;
    let logs_dir = dir.join("logs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&data_dir)?;

    let healthy_wrapper = write_mock_sidecar_wrapper(&dir, &real_py, "healthy_sidecar")?;

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &healthy_wrapper);
        let (app, _webview) = build_mock_app()?;
        focus_main_window(app.handle());

        let (watchdog_tx, watchdog_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let stop_guard = WatchdogStopGuard(watchdog_tx.clone());
        let (restarted_tx, restarted_rx) = std::sync::mpsc::channel::<EngineEndpoint>();
        let listener_id = app.listen("engine-restarted", move |ev| {
            if let Ok(ep) = serde_json::from_str::<EngineEndpoint>(ev.payload()) {
                let _ = restarted_tx.send(ep);
            }
        });

        let state = app.state::<AppState>();
        initialize_shell_runtime(
            app.handle().clone(),
            &state,
            Some(watchdog_rx),
            Duration::from_millis(15),
        )?;
        let initial_ep = state
            .endpoint
            .read()
            .map_err(|_| "poisoned")?
            .clone()
            .ok_or("missing initial endpoint")?;

        let dead_srv = MockHttpServer::spawn_drop_all()?;
        if let Some(ref mut ep) = *state.endpoint.write().map_err(|_| "poisoned")? {
            ep.port = dead_srv.port();
        }

        let recovered_ep = restarted_rx.recv_timeout(Duration::from_secs(5))?;
        assert_ne!(recovered_ep.pid, initial_ep.pid);
        assert_ne!(recovered_ep.token, initial_ep.token);

        app.unlisten(listener_id);
        shutdown_shell_runtime(&watchdog_tx, &state);
        drop(stop_guard);
        drop(dead_srv);
        Ok(())
    })();

    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_ipc_spawn_health_watchdog_spares_live_busy_sidecar_until_exit() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(real_py) = require_python_interpreter()? else {
        return Ok(());
    };
    let dir = unique_temp_dir("live_busy_watchdog")?;
    let logs_dir = dir.join("logs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&data_dir)?;

    let py_script = dir.join("busy_sidecar.py");
    let py_src = [
        "import http.server, json, os, socketserver, sys, threading",
        "class H(http.server.BaseHTTPRequestHandler):",
        "    def log_message(self, *a): pass",
        "    def do_GET(self):",
        "        self.send_response(503); self.end_headers()",
        "    def do_POST(self):",
        "        self.send_response(200); self.end_headers()",
        "        threading.Thread(target=self.server.shutdown, daemon=True).start()",
        "srv = socketserver.TCPServer(('127.0.0.1', 0), H)",
        "port = srv.server_address[1]",
        "sys.stdout.write('FUSED_READY ' + json.dumps({'port': port, 'pid': os.getpid(), 'version': '0.2.0'}) + '\\n')",
        "sys.stdout.flush()",
        "srv.serve_forever()",
    ]
    .join("\n");
    fs::write(&py_script, py_src)?;
    let wrapper = write_python_wrapper(&dir, &real_py, "busy_sidecar", &py_script)?;

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &wrapper);

        let (app, _webview) = build_mock_app()?;
        let (restarted_tx, restarted_rx) = std::sync::mpsc::channel::<EngineEndpoint>();
        let listener_id = app.listen("engine-restarted", move |ev| {
            if let Ok(ep) = serde_json::from_str::<EngineEndpoint>(ev.payload()) {
                let _ = restarted_tx.send(ep);
            }
        });

        let state = app.state::<AppState>();
        let ep1 = state.restart_sidecar()?;
        let (watchdog_tx, watchdog_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let stop_guard = WatchdogStopGuard(watchdog_tx.clone());
        spawn_health_watchdog(
            app.handle().clone(),
            &state,
            watchdog_rx,
            Duration::from_millis(40),
        );

        assert!(
            restarted_rx
                .recv_timeout(Duration::from_millis(350))
                .is_err(),
            "Watchdog must not kill a live sidecar during the live-hang grace window"
        );

        let _ = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(2)))
            .proxy(None)
            .build()
            .new_agent()
            .post(&format!("{}/system/shutdown", ep1.base_url))
            .header("Authorization", &format!("Bearer {}", ep1.token))
            .send_empty();

        let ep2 = restarted_rx.recv_timeout(Duration::from_secs(10))?;
        assert_ne!(ep2.pid, ep1.pid);

        app.unlisten(listener_id);
        shutdown_shell_runtime(&watchdog_tx, &state);
        drop(stop_guard);
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_ipc_spawn_health_watchdog_poisoned_lock_and_stop_while_parked() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("watchdog_poison_and_park")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;

    let failing_wrapper = write_platform_script(
        &dir,
        "park_fail",
        "@echo park_fail 1>&2\r\n@exit /b 4\r\n",
        "#!/bin/sh\necho park_fail >&2\nexit 4\n",
    )?;

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &failing_wrapper);

        // 1. Poisoned supervisor mutex halts watchdog cleanly and records startup_error.log.
        let (app_poison, _wv_poison) = build_mock_app()?;
        let state_p = app_poison.state::<AppState>();
        let sup_arc = std::sync::Arc::clone(&state_p.supervisor);
        let _ = std::thread::spawn(move || {
            let _g = sup_arc.lock();
            panic!("intentional supervisor poison");
        })
        .join();
        let (poison_send, poison_recv) = std::sync::mpsc::sync_channel::<()>(1);
        let _guard_p = WatchdogStopGuard(poison_send);
        spawn_health_watchdog(
            app_poison.handle().clone(),
            &state_p,
            poison_recv,
            Duration::from_millis(5),
        );
        let err_log = logs_dir.join("startup_error.log");
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        let mut body = String::new();
        while std::time::Instant::now() < deadline {
            if let Ok(content) = fs::read_to_string(&err_log) {
                body = content;
                if body.contains("Engine health watchdog halted") {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            body.contains("Engine health watchdog halted"),
            "startup_error.log body was: {body:?}"
        );

        // 2. Circuit breaker trips, parks, and exits cleanly on stop signal without re-arming.
        let (app_park, _wv_park) = build_mock_app()?;
        let (tripped_tx, tripped_rx) = std::sync::mpsc::channel::<usize>();
        let l_trip = app_park.listen("engine-watchdog-tripped", move |ev| {
            if let Ok(n) = serde_json::from_str::<usize>(ev.payload()) {
                let _ = tripped_tx.send(n);
            }
        });
        let (park_send, park_recv) = std::sync::mpsc::sync_channel::<()>(1);
        let state_k = app_park.state::<AppState>();
        spawn_health_watchdog(
            app_park.handle().clone(),
            &state_k,
            park_recv,
            Duration::from_millis(4),
        );
        let attempts = tripped_rx.recv_timeout(Duration::from_secs(5))?;
        assert_eq!(attempts, 5);
        // Stop while parked -> park_watchdog_until_rearmed returns false and breaks loop.
        let _ = park_send.try_send(());
        let park_deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::sync::Arc::strong_count(&state_k.shutting_down) > 1
            && std::time::Instant::now() < park_deadline
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(std::sync::Arc::strong_count(&state_k.shutting_down), 1);
        app_park.unlisten(l_trip);
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_ipc_spawn_health_watchdog_shutting_down_swallows_error_and_exits() -> TestResult {
    use std::sync::atomic::Ordering;

    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("watchdog_shutting_down")?;
    let shut_logs_dir = dir.join("logs_shut");
    fs::create_dir_all(&shut_logs_dir)?;

    let res = (|| -> TestResult {
        let _shut_log_g = EnvVarGuard::set("FUSE_LOG_DIR", &shut_logs_dir);

        let (app_shut, _wv_shut) = build_mock_app()?;
        let (shut_trip_tx, shut_trip_rx) = std::sync::mpsc::channel::<String>();
        let l_shut_trip = app_shut.listen("engine-watchdog-tripped", move |ev| {
            let _ = shut_trip_tx.send(ev.payload().to_owned());
        });
        let (shut_restart_tx, shut_restart_rx) = std::sync::mpsc::channel::<String>();
        let l_shut_restart = app_shut.listen("engine-restarted", move |ev| {
            let _ = shut_restart_tx.send(ev.payload().to_owned());
        });
        let (shut_send, shut_recv) = std::sync::mpsc::sync_channel::<()>(1);
        let state_s = app_shut.state::<AppState>();
        state_s.shutting_down.store(true, Ordering::Release);
        let baseline_refs = std::sync::Arc::strong_count(&state_s.shutting_down);
        spawn_health_watchdog(
            app_shut.handle().clone(),
            &state_s,
            shut_recv,
            Duration::from_millis(1),
        );
        // Wait deterministically for the watchdog thread to traverse the ShuttingDown restart
        // path, exit on the shutting_down circuit-breaker guard, and drop its Arc<AtomicBool>.
        let shut_deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::sync::Arc::strong_count(&state_s.shutting_down) > baseline_refs
            && std::time::Instant::now() < shut_deadline
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            std::sync::Arc::strong_count(&state_s.shutting_down),
            baseline_refs,
            "watchdog thread must exit cleanly when shutting_down is true"
        );
        assert!(matches!(
            shut_send.try_send(()),
            Err(std::sync::mpsc::TrySendError::Disconnected(()))
        ));
        assert!(shut_trip_rx.try_recv().is_err());
        assert!(shut_restart_rx.try_recv().is_err());
        assert!(
            !shut_logs_dir.join("startup_error.log").exists(),
            "ShuttingDown must not write startup_error.log"
        );
        app_shut.unlisten(l_shut_trip);
        app_shut.unlisten(l_shut_restart);
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}
