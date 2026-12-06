//! End-to-end in-process Tauri IPC integration harness (`tauri::test::mock_builder`)
//! covering `get_engine_endpoint`, `restart_engine`, `export_diagnostics_bundle`,
//! `configure_webview2_env`, and `Supervisor` handshake failure modes.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

mod common;

use common::{
    read_zip_entries_with_py, require_python_interpreter, unique_temp_dir, EnvVarGuard, TestResult,
    ENV_LOCK,
};
use fuse_desktop_lib::supervisor::{
    check_health, resolve_python_path, resolve_resources_dir, AppState, EngineEndpoint, Supervisor,
    SupervisorError,
};
use fuse_desktop_lib::{
    build_diagnostics_bundle_with_timeout, configure_webview2_env, focus_main_window,
    handle_close_requested, initialize_shell_runtime, shutdown_shell_runtime,
    spawn_health_watchdog, specta_builder, CloseGuardState, WatchdogStopGuard,
};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::ipc::{CallbackFn, InvokeBody, InvokeResponseBody};
use tauri::test::{
    get_ipc_response, mock_builder, mock_context, noop_assets, MockRuntime, INVOKE_KEY,
};
use tauri::webview::InvokeRequest;
use tauri::{App, Listener, Manager, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

fn build_mock_app(
) -> Result<(App<MockRuntime>, WebviewWindow<MockRuntime>), Box<dyn std::error::Error>> {
    let specta = specta_builder::<MockRuntime>();
    let app = mock_builder()
        .manage(AppState::default())
        .invoke_handler(specta.invoke_handler())
        .build(mock_context(noop_assets()))?;
    specta.mount_events(&app);
    let webview = WebviewWindowBuilder::new(&app, "main", WebviewUrl::default()).build()?;
    Ok((app, webview))
}

fn invoke_ipc(
    webview: &WebviewWindow<MockRuntime>,
    cmd: &str,
    body: InvokeBody,
) -> Result<Result<InvokeResponseBody, serde_json::Value>, Box<dyn std::error::Error>> {
    let url = if cfg!(any(windows, target_os = "android")) {
        "http://tauri.localhost"
    } else {
        "tauri://localhost"
    }
    .parse()?;
    Ok(get_ipc_response(
        webview,
        InvokeRequest {
            cmd: cmd.to_string(),
            callback: CallbackFn(0),
            error: CallbackFn(1),
            url,
            body,
            headers: tauri::http::HeaderMap::default(),
            invoke_key: INVOKE_KEY.to_string(),
        },
    ))
}

#[test]
fn test_ipc_get_engine_endpoint_uninitialized_and_active() -> TestResult {
    let (app, webview) = build_mock_app()?;

    // 1. Uninitialized state returns SupervisorError::NotReady message over IPC.
    let uninit_resp = invoke_ipc(&webview, "get_engine_endpoint", InvokeBody::default())?;
    match uninit_resp {
        Err(serde_json::Value::String(msg)) => {
            assert!(
                msg.contains("not ready"),
                "Expected NotReady error string, got: {msg}"
            );
        }
        other => return Err(format!("Expected Err(String), got {other:?}").into()),
    }

    // 2. Populated state returns exact EngineEndpoint payload over IPC.
    let expected = EngineEndpoint {
        port: 54321,
        token: "a".repeat(64),
        pid: 4242,
        base_url: "http://127.0.0.1:54321/api/v1".to_string(),
        version: "0.1.0".to_string(),
    };
    {
        let state = app.state::<AppState>();
        let mut writer = state
            .endpoint
            .write()
            .map_err(|_| "endpoint lock poisoned")?;
        *writer = Some(expected.clone());
    }

    let ok_resp = invoke_ipc(&webview, "get_engine_endpoint", InvokeBody::default())?
        .map_err(|e| format!("Expected Ok IPC response, got Err({e})"))?;
    let actual: EngineEndpoint = ok_resp.deserialize()?;
    assert_eq!(actual, expected);
    Ok(())
}

fn write_mock_sidecar_wrapper(
    dir: &Path,
    real_py: &Path,
    stem: &str,
) -> Result<PathBuf, std::io::Error> {
    let script_path = dir.join(format!("{stem}.py"));
    let py_source = [
        "import http.server, json, os, socketserver, sys, threading",
        "class H(http.server.BaseHTTPRequestHandler):",
        "    def log_message(self, *a): pass",
        "    def do_POST(self):",
        "        self.send_response(200); self.end_headers()",
        "        threading.Thread(target=self.server.shutdown, daemon=True).start()",
        "    def do_GET(self):",
        "        self.send_response(200); self.end_headers(); self.wfile.write(b'{\"status\":\"ok\"}')",
        "srv = socketserver.TCPServer(('127.0.0.1', 0), H)",
        "port = srv.server_address[1]",
        "sys.stdout.write('FUSED_READY ' + json.dumps({'port': port, 'pid': os.getpid(), 'version': '0.1.0'}) + '\\n')",
        "sys.stdout.flush()",
        "srv.serve_forever()",
    ]
    .join("\n");
    fs::write(&script_path, py_source)?;
    let wrapper_path = dir.join(if cfg!(windows) {
        format!("{stem}.cmd")
    } else {
        format!("{stem}.sh")
    });
    let wrapper = if cfg!(windows) {
        format!(
            "@echo off\r\n\"{}\" \"{}\"\r\n",
            real_py.display(),
            script_path.display()
        )
    } else {
        format!(
            "#!/bin/sh\nexec \"{}\" \"{}\"\n",
            real_py.display(),
            script_path.display()
        )
    };
    fs::write(&wrapper_path, wrapper)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&wrapper_path, fs::Permissions::from_mode(0o755))?;
    }
    Ok(wrapper_path)
}

fn write_platform_script(
    dir: &Path,
    stem: &str,
    win_body: &str,
    unix_body: &str,
) -> Result<PathBuf, std::io::Error> {
    let path = dir.join(if cfg!(windows) {
        format!("{stem}.cmd")
    } else {
        format!("{stem}.sh")
    });
    let body = if cfg!(windows) { win_body } else { unix_body };
    fs::write(&path, body)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755))?;
    }
    Ok(path)
}

#[test]
fn test_ipc_restart_engine_rotates_token_pid_and_emits_event() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(real_py) = require_python_interpreter()? else {
        return Ok(());
    };

    let dir = unique_temp_dir("restart_engine")?;
    let logs_dir = dir.join("logs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&data_dir)?;

    let wrapper_path = write_mock_sidecar_wrapper(&dir, &real_py, "mock_sidecar")?;
    let failing_path = write_platform_script(
        &dir,
        "fail_py",
        "@echo sidecar_crash_on_boot 1>&2\r\n@exit /b 3\r\n",
        "#!/bin/sh\necho sidecar_crash_on_boot >&2\nexit 3\n",
    )?;

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &wrapper_path);

        let (app, webview) = build_mock_app()?;
        let events: Arc<Mutex<Vec<EngineEndpoint>>> = Arc::new(Mutex::new(Vec::new()));
        let events_sink = Arc::clone(&events);
        let listener_id = app.listen("engine-restarted", move |ev| {
            if let Ok(parsed) = serde_json::from_str::<EngineEndpoint>(ev.payload()) {
                if let Ok(mut guard) = events_sink.lock() {
                    guard.push(parsed);
                }
            }
        });

        let r1 = invoke_ipc(&webview, "restart_engine", InvokeBody::default())?
            .map_err(|e| format!("1st restart_engine failed: {e}"))?;
        let ep1: EngineEndpoint = r1.deserialize()?;
        assert!(ep1.port > 0 && ep1.pid > 0 && ep1.token.len() == 64);

        let get1: EngineEndpoint =
            invoke_ipc(&webview, "get_engine_endpoint", InvokeBody::default())?
                .map_err(|e| format!("get_engine_endpoint after r1 failed: {e}"))?
                .deserialize()?;
        assert_eq!(get1, ep1);

        let r2 = invoke_ipc(&webview, "restart_engine", InvokeBody::default())?
            .map_err(|e| format!("2nd restart_engine failed: {e}"))?;
        let ep2: EngineEndpoint = r2.deserialize()?;
        assert!(ep2.port > 0 && ep2.pid > 0);
        assert_ne!(ep2.pid, ep1.pid, "Restart must spawn a new OS process PID");
        assert_ne!(
            ep2.token, ep1.token,
            "Restart must rotate the 256-bit secret token"
        );
        assert_eq!(
            events.lock().map_err(|_| "events lock poisoned")?.clone(),
            vec![ep1, ep2]
        );

        {
            let _fail_py = EnvVarGuard::set("FUSED_PYTHON_PATH", &failing_path);
            let fail_resp = invoke_ipc(&webview, "restart_engine", InvokeBody::default())?;
            match fail_resp {
                Err(serde_json::Value::String(err_msg)) => {
                    assert!(
                        err_msg.contains("sidecar_crash_on_boot"),
                        "Expected stderr in IPC error, got: {err_msg}"
                    );
                }
                other => return Err(format!("Expected restart_engine Err, got {other:?}").into()),
            }
        }
        assert_eq!(events.lock().map_err(|_| "poisoned")?.len(), 2);

        app.unlisten(listener_id);
        let state = app.state::<AppState>();
        if let Ok(mut sup_guard) = state.supervisor.lock() {
            let _ = sup_guard.take();
        }
        Ok(())
    })();

    let _ = fs::remove_dir_all(&dir);
    res
}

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

        // Point sidecar at failing script and dead port so 5 consecutive restarts fail -> trips breaker.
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

        // Manual `restart_engine` recovers the sidecar AND re-arms the parked watchdog thread.
        let ep_manual: EngineEndpoint =
            invoke_ipc(&webview, "restart_engine", InvokeBody::default())?
                .map_err(|e| format!("manual restart_engine failed: {e}"))?
                .deserialize()?;
        let _ = restarted_rx.recv_timeout(Duration::from_secs(2))?;

        // Drop the manually started sidecar -> re-armed watchdog must auto-restart and emit engine-restarted!
        if let Ok(mut sup_guard) = state.supervisor.lock() {
            let _ = sup_guard.take();
        }
        if let Ok(mut ep_guard) = state.endpoint.write() {
            *ep_guard = None;
        }
        let ep_rearmed = restarted_rx.recv_timeout(Duration::from_secs(5))?;
        assert_ne!(ep_rearmed.pid, ep_manual.pid);

        // Shut down runtime -> subsequent `restart_engine` IPC must fail the shutdown barrier without spawning.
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
fn test_ipc_export_diagnostics_bundle_valid_zip_and_invalid_paths() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(real_py) = require_python_interpreter()? else {
        return Ok(());
    };

    let dir = unique_temp_dir("export_diag_ipc")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;
    fs::write(
        logs_dir.join("rust_panic.log"),
        "panic at C:\\Users\\IpcCanaryUser\\main.rs mail=ipc.canary@secret.org\n",
    )?;

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let (_app, webview) = build_mock_app()?;

        for bad_path in [
            String::new(),
            dir.to_string_lossy().into_owned(),
            dir.join("not_a_zip.txt").to_string_lossy().into_owned(),
            dir.join("   .zip").to_string_lossy().into_owned(),
            dir.join("CON.zip").to_string_lossy().into_owned(),
            "../traversal.zip".to_string(),
            r"..\traversal.zip".to_string(),
            format!("{}/../traversal.zip", dir.display()),
            r"\\server\share\unc_bundle.zip".to_string(),
            "//server/share/unc_bundle.zip".to_string(),
            r"\\?\UNC\server\share\unc_bundle.zip".to_string(),
        ] {
            let bad_resp = invoke_ipc(
                &webview,
                "export_diagnostics_bundle",
                InvokeBody::Json(serde_json::json!({ "outputPath": bad_path })),
            )?;
            match bad_resp {
                Err(serde_json::Value::String(msg)) => {
                    assert!(
                        msg.contains(".zip"),
                        "Expected .zip validation message for {bad_path:?}, got: {msg}"
                    );
                }
                other => return Err(format!("Expected Err for {bad_path:?}, got {other:?}").into()),
            }
        }

        let valid_zip = dir.join("out/ipc_bundle.zip");
        let ok_resp = invoke_ipc(
            &webview,
            "export_diagnostics_bundle",
            InvokeBody::Json(serde_json::json!({
                "outputPath": valid_zip.to_string_lossy(),
            })),
        )?
        .map_err(|e| format!("Expected valid export_diagnostics_bundle to succeed, got {e}"))?;

        let returned_path: String = ok_resp.deserialize()?;
        assert_eq!(Path::new(&returned_path), valid_zip);
        assert!(
            valid_zip.is_file(),
            "Diagnostics bundle .zip must exist on disk"
        );

        let entries = read_zip_entries_with_py(&real_py, &valid_zip)?;
        assert!(entries.contains_key("manifest.json"));
        let panic_entry = entries
            .get("rust_panic.log")
            .ok_or("missing rust_panic.log")?;
        assert!(!panic_entry.contains("IpcCanaryUser"));
        assert!(!panic_entry.contains("ipc.canary@secret.org"));
        Ok(())
    })();

    let _ = fs::remove_dir_all(&dir);
    res
}

fn assert_webview2_env_behavior(custom_wv2_data: &Path, custom_wv2_bin: &Path) -> TestResult {
    {
        let _wv2_data_unset = EnvVarGuard::remove("WEBVIEW2_USER_DATA_FOLDER");
        let _wv2_args_unset = EnvVarGuard::remove("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS");
        let _wv2_dir_unset = EnvVarGuard::remove("FUSE_WEBVIEW2_DIR");
        configure_webview2_env();
        assert!(std::env::var("WEBVIEW2_USER_DATA_FOLDER")?.contains("FUSE"));
        assert!(std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS")?
            .contains("--disable-background-networking"));
    }
    {
        let _wv2_data_g = EnvVarGuard::set("WEBVIEW2_USER_DATA_FOLDER", custom_wv2_data);
        let _wv2_args_g = EnvVarGuard::set(
            "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS",
            "--remote-debugging-port=9222",
        );
        let _wv2_dir_g = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", custom_wv2_bin);
        let _wv2_exe_g = EnvVarGuard::remove("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER");

        configure_webview2_env();
        configure_webview2_env();
        assert_eq!(
            PathBuf::from(std::env::var("WEBVIEW2_USER_DATA_FOLDER")?),
            custom_wv2_data
        );
        assert!(custom_wv2_data.is_dir());
        let merged = std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS")?;
        assert!(merged.contains("--remote-debugging-port=9222"));
        assert!(merged.contains("--disable-background-networking"));
        assert_eq!(
            PathBuf::from(std::env::var("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER")?),
            custom_wv2_bin
        );
    }
    Ok(())
}

#[test]
fn test_supervisor_timeout_malformed_handshake_and_webview2_env() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("shell_edges")?;
    let logs_dir = dir.join("logs");
    let custom_res = dir.join("custom_resources");
    let custom_wv2_data = dir.join("wv2_user_data");
    let custom_wv2_bin = dir.join("wv2_fixed_runtime");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&custom_res)?;
    fs::create_dir_all(&custom_wv2_bin)?;
    fs::write(custom_wv2_bin.join("msedgewebview2.exe"), b"MZ")?;

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _res_g = EnvVarGuard::set("FUSE_RESOURCES_DIR", &custom_res);
        assert_eq!(resolve_resources_dir(), custom_res);
        assert_webview2_env_behavior(&custom_wv2_data, &custom_wv2_bin)?;

        let malformed_py = write_platform_script(
            &dir,
            "malformed",
            "@echo FUSED_READY {not_json}\r\n@ping -n 3 127.0.0.1 >nul\r\n",
            "#!/bin/sh\necho 'FUSED_READY {not_json}'\nsleep 2\n",
        )?;
        {
            let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &malformed_py);
            match Supervisor::start_with_timeout(Duration::from_secs(2)) {
                Err(SupervisorError::MalformedHandshake { .. }) => {}
                Ok(_) => return Err("Expected MalformedHandshake, got Ok".into()),
                Err(other) => {
                    return Err(format!("Expected MalformedHandshake, got {other}").into())
                }
            }
        }

        let silent_py = write_platform_script(
            &dir,
            "silent",
            "@echo waiting_stderr 1>&2\r\n@ping -n 10 127.0.0.1 >nul\r\n",
            "#!/bin/sh\necho waiting_stderr >&2\nsleep 10\n",
        )?;
        {
            let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &silent_py);
            match Supervisor::start_with_timeout(Duration::from_millis(80)) {
                Err(SupervisorError::HandshakeTimeout(stderr)) => {
                    assert!(stderr.contains("waiting_stderr"));
                }
                Ok(_) => return Err("Expected HandshakeTimeout, got Ok".into()),
                Err(other) => return Err(format!("Expected HandshakeTimeout, got {other}").into()),
            }
        }

        // Verify native diagnostics bundle degrades gracefully to an offline .zip on snapshot timeout.
        fs::write(
            logs_dir.join("rust_panic.log"),
            "panic at C:\\Users\\TimeoutCanary\\lib.rs\n",
        )?;
        let zero_ep = EngineEndpoint {
            port: 9,
            token: "tok".to_string(),
            pid: 1,
            base_url: "http://127.0.0.1:9/api/v1".to_string(),
            version: "0.1.0".to_string(),
        };
        let timed_out_zip = dir.join("valid_name.zip");
        assert_eq!(
            build_diagnostics_bundle_with_timeout(
                &timed_out_zip,
                &logs_dir,
                Some(&zero_ep),
                Duration::ZERO,
            )?,
            timed_out_zip
        );
        assert!(timed_out_zip.is_file());
        if let Some(real_py) = require_python_interpreter()? {
            let entries = read_zip_entries_with_py(&real_py, &timed_out_zip)?;
            let mf: serde_json::Value = serde_json::from_str(&entries["manifest.json"])?;
            assert_eq!(mf["engine_reachable"], serde_json::Value::Bool(false));
            assert_eq!(mf["engine_error"], "timed out");
            assert!(!entries.contains_key("engine_diagnostics_snapshot.json"));
            assert!(!entries["rust_panic.log"].contains("TimeoutCanary"));
        }
        Ok(())
    })();

    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_supervisor_stdout_closed_and_fallback_resolvers() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(real_py) = require_python_interpreter()? else {
        return Ok(());
    };
    let dir = unique_temp_dir("stdout_closed")?;
    let logs_dir = dir.join("logs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&data_dir)?;

    let base_py_out = Command::new(&real_py)
        .args(["-c", "import pathlib,sys; print(pathlib.Path(sys.base_prefix)/('python.exe' if sys.platform=='win32' else 'bin/python3'))"])
        .output()?;
    let direct_py = PathBuf::from(String::from_utf8_lossy(&base_py_out.stdout).trim());
    let exec_py = if direct_py.is_file() {
        direct_py
    } else {
        real_py
    };

    let closed_mod = dir.join("fused_engine.py");
    let closed_code = [
        "import os, sys, threading",
        "for i in range(60): sys.stderr.write(f'err-line-{i}\\n')",
        "sys.stderr.flush()",
        "sys.stdout.close()",
        "try: os.close(1)",
        "except OSError: pass",
        "threading.Event().wait(5.0)",
    ]
    .join("\n");
    fs::write(&closed_mod, closed_code)?;

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);

        let orig_cwd = std::env::current_dir()?;
        std::env::set_current_dir(&dir)?;
        let (py_empty, res_empty) = {
            let _no_py = EnvVarGuard::remove("FUSED_PYTHON_PATH");
            let _no_res = EnvVarGuard::remove("FUSE_RESOURCES_DIR");
            (
                resolve_python_path().as_os_str().is_empty(),
                resolve_resources_dir().as_os_str().is_empty(),
            )
        };
        std::env::set_current_dir(orig_cwd)?;
        assert!(!py_empty && !res_empty);

        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &exec_py);
        let _pypath_g = EnvVarGuard::set("PYTHONPATH", &dir);
        match Supervisor::start_with_timeout(Duration::from_secs(3)) {
            Err(SupervisorError::StdoutClosed(stderr)) => {
                assert!(stderr.contains("err-line-59"));
                assert!(!stderr.contains("err-line-0\n"));
            }
            Ok(_) => return Err("Expected StdoutClosed, got Ok".into()),
            Err(other) => return Err(format!("Expected StdoutClosed, got {other}").into()),
        }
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

        let dead_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let dead_port = dead_listener.local_addr()?.port();
        let reject_handle = std::thread::spawn(move || {
            for _ in 0..4 {
                if let Ok((s, _)) = dead_listener.accept() {
                    drop(s);
                }
            }
            dead_listener
        });
        if let Some(ref mut ep) = *state.endpoint.write().map_err(|_| "poisoned")? {
            ep.port = dead_port;
        }

        let recovered_ep = restarted_rx.recv_timeout(Duration::from_secs(5))?;
        assert_ne!(recovered_ep.pid, initial_ep.pid);
        assert_ne!(recovered_ep.token, initial_ep.token);

        app.unlisten(listener_id);
        shutdown_shell_runtime(&watchdog_tx, &state);
        drop(stop_guard);
        for _ in 0..4 {
            let _ = std::net::TcpStream::connect(("127.0.0.1", dead_port));
        }
        let held = reject_handle.join().map_err(|_| "reject_handle panicked")?;
        drop(held);
        Ok(())
    })();

    let _ = fs::remove_dir_all(&dir);
    res
}

fn repo_resources_dir() -> PathBuf {
    let raw = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../resources");
    raw.canonicalize().map_or(raw, |canon| {
        let s = canon.to_string_lossy();
        s.strip_prefix(r"\\?\")
            .map_or_else(|| canon.clone(), PathBuf::from)
    })
}

fn ensure_test_exe_resources_linked() -> Result<(), Box<dyn std::error::Error>> {
    let exe_path = std::env::current_exe()?;
    let exe_dir = exe_path.parent().ok_or("missing current_exe parent")?;
    let target_res = exe_dir.join("resources");
    if target_res.join("duckdb_extensions").is_dir() {
        return Ok(());
    }
    let src_res = repo_resources_dir();
    #[cfg(windows)]
    {
        let status = Command::new("cmd.exe")
            .args([
                "/c",
                "mklink",
                "/J",
                &target_res.to_string_lossy(),
                &src_res.to_string_lossy(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()?;
        if !status.success() && !target_res.join("duckdb_extensions").is_dir() {
            return Err("Failed to link resources into test exe_dir".into());
        }
    }
    #[cfg(not(windows))]
    {
        std::os::unix::fs::symlink(&src_res, &target_res)?;
    }
    Ok(())
}

fn guard_real_sidecar_python() -> Option<EnvVarGuard> {
    let win_venv =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../engine/.venv/Scripts/python.exe");
    if win_venv.is_file() {
        return Some(EnvVarGuard::remove("FUSED_PYTHON_PATH"));
    }
    let unix_venv =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../engine/.venv/bin/python");
    if unix_venv.is_file() {
        return Some(EnvVarGuard::set("FUSED_PYTHON_PATH", unix_venv));
    }
    None
}

fn require_real_sidecar_python() -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    let py = resolve_python_path();
    let probe = Command::new(&py)
        .args(["-c", "import fused_engine, psutil"])
        .env("PYTHONUTF8", "1")
        .env("PYTHONNOUSERSITE", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();
    match probe {
        Ok(out) if out.status.success() => Ok(Some(py)),
        Ok(out) => {
            if std::env::var("CI").as_deref() == Ok("true") {
                return Err(format!(
                    "Real sidecar Python ({}) failed `import fused_engine, psutil`: {}",
                    py.display(),
                    String::from_utf8_lossy(&out.stderr)
                )
                .into());
            }
            Ok(None)
        }
        Err(e) => {
            if std::env::var("CI").as_deref() == Ok("true") {
                return Err(e.into());
            }
            Ok(None)
        }
    }
}

fn is_python_pid_alive(py: &Path, pid: u32) -> Result<bool, Box<dyn std::error::Error>> {
    let script = [
        "import psutil, sys",
        "pid = int(sys.argv[1])",
        "try:",
        "    proc = psutil.Process(pid)",
        "    alive = proc.status() != psutil.STATUS_ZOMBIE and 'python' in proc.name().lower()",
        "except psutil.Error:",
        "    alive = False",
        "sys.exit(0 if alive else 1)",
    ]
    .join("\n");
    let status = Command::new(py)
        .args(["-c", &script, &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    Ok(status.success())
}

fn kill_pid_and_wait(py: &Path, pid: u32) -> Result<(), Box<dyn std::error::Error>> {
    let script = [
        "import psutil, sys, time",
        "pid = int(sys.argv[1])",
        "try:",
        "    proc = psutil.Process(pid)",
        "    proc.kill()",
        "    deadline = time.monotonic() + 5.0",
        "    while time.monotonic() < deadline:",
        "        try:",
        "            if proc.status() == psutil.STATUS_ZOMBIE:",
        "                break",
        "            proc.wait(timeout=0.05)",
        "            break",
        "        except psutil.TimeoutExpired:",
        "            continue",
        "        except psutil.NoSuchProcess:",
        "            break",
        "    else:",
        "        if proc.status() != psutil.STATUS_ZOMBIE:",
        "            raise psutil.TimeoutExpired(5.0, pid)",
        "except psutil.NoSuchProcess:",
        "    pass",
    ]
    .join("\n");
    let out = Command::new(py)
        .args(["-c", &script, &pid.to_string()])
        .output()?;
    if !out.status.success() {
        return Err(format!(
            "Failed killing PID {pid}: {}",
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    assert!(
        !is_python_pid_alive(py, pid)?,
        "Killed python.exe PID {pid} must not remain alive"
    );
    Ok(())
}

fn wait_until_pid_gone(
    py: &Path,
    pid: u32,
    timeout: Duration,
) -> Result<(), Box<dyn std::error::Error>> {
    let script = [
        "import psutil, sys, time",
        "pid, secs = int(sys.argv[1]), float(sys.argv[2])",
        "deadline = time.monotonic() + secs",
        "try:",
        "    proc = psutil.Process(pid)",
        "    while time.monotonic() < deadline:",
        "        if proc.status() == psutil.STATUS_ZOMBIE:",
        "            break",
        "        try:",
        "            proc.wait(timeout=min(0.05, max(0.0, deadline - time.monotonic())))",
        "            break",
        "        except psutil.TimeoutExpired:",
        "            continue",
        "except psutil.NoSuchProcess:",
        "    pass",
    ]
    .join("\n");
    let _ = Command::new(py)
        .args([
            "-c",
            &script,
            &pid.to_string(),
            &timeout.as_secs_f64().to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    assert!(
        !is_python_pid_alive(py, pid)?,
        "Expected python.exe PID {pid} to exit within {timeout:?}"
    );
    Ok(())
}

fn assert_zero_pii_leaks(
    entries: &BTreeMap<String, String>,
    token: &str,
    canary_user: &str,
    canary_sql_literal: &str,
) {
    for (entry_name, content) in entries {
        assert!(
            !content.contains(token),
            "Leaked raw Bearer token in {entry_name}"
        );
        assert!(
            !content.contains(canary_user),
            "Leaked Windows username canary {canary_user} in {entry_name}"
        );
        assert!(
            !content.contains(canary_sql_literal),
            "Leaked raw SQL string literal {canary_sql_literal} in {entry_name}"
        );
        let lower = content.to_ascii_lowercase();
        for segment in lower.split("bearer ").skip(1) {
            let next_word = segment
                .split(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ';'))
                .next()
                .unwrap_or("");
            assert!(
                next_word.is_empty()
                    || next_word.starts_with("[redacted")
                    || next_word.starts_with("token"),
                "Leaked unredacted Bearer token '{next_word}' in {entry_name}"
            );
        }
        let stripped_users = lower
            .replace(r"c:\users\<redacted_user>", "")
            .replace(r"c:\\users\\<redacted_user>", "")
            .replace("c:/users/<redacted_user>", "");
        for pat in [r":\users\", r":\\users\\", ":/users/"] {
            assert!(
                !stripped_users.contains(pat),
                "Unredacted Users path pattern '{pat}' leaked in {entry_name}: {content}"
            );
        }
    }
}

fn open_preset_and_await_sqlite_jobs(
    ep: &EngineEndpoint,
    canary_sql_literal: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(30)))
        .build()
        .new_agent();
    let auth = format!("Bearer {}", ep.token);

    let mut load_http = agent
        .post(&format!(
            "{}/projects/datasets/fake_1000/load?create_or_switch=true",
            ep.base_url
        ))
        .header("Authorization", &auth)
        .send_empty()?;
    let load_code = load_http.status().as_u16();
    let load_text = load_http.body_mut().read_to_string()?;
    if load_code != 200 && load_code != 201 {
        return Err(format!("Preset load HTTP {load_code}: {load_text}").into());
    }
    let load_resp: serde_json::Value = serde_json::from_str(&load_text)?;
    assert_eq!(load_resp["status"], "loaded");

    let deadline = Instant::now() + Duration::from_secs(25);
    loop {
        let mut jobs_http = agent
            .get(&format!("{}/jobs", ep.base_url))
            .header("Authorization", &auth)
            .call()?;
        let jobs_code = jobs_http.status().as_u16();
        let jobs_text = jobs_http.body_mut().read_to_string()?;
        if jobs_code != 200 {
            return Err(format!("GET /jobs HTTP {jobs_code}: {jobs_text}").into());
        }
        let jobs_val: serde_json::Value = serde_json::from_str(&jobs_text)?;
        let rows = jobs_val
            .as_array()
            .or_else(|| jobs_val.get("rows").and_then(serde_json::Value::as_array));
        if let Some(list) = rows.filter(|l| !l.is_empty()) {
            let all_terminal = list.iter().all(|j| {
                j.get("status")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|st| matches!(st, "completed" | "done" | "failed" | "cancelled"))
            });
            if all_terminal {
                break;
            }
        }
        if Instant::now() >= deadline {
            return Err("Timed out waiting for fake_1000 profile SQLite jobs to finish".into());
        }
        std::thread::yield_now();
    }

    let sql_query = format!(
        "SELECT count(*) AS total_rows FROM src_fake_1000 WHERE COALESCE(first_name, '') <> '{canary_sql_literal}'"
    );
    let mut query_http = agent
        .post(&format!("{}/queries/execute", ep.base_url))
        .header("Authorization", &auth)
        .send_json(serde_json::json!({ "sql": sql_query }))?;
    let query_code = query_http.status().as_u16();
    let query_text = query_http.body_mut().read_to_string()?;
    if query_code != 200 {
        return Err(format!("POST /queries/execute HTTP {query_code}: {query_text}").into());
    }
    let query_resp: serde_json::Value = serde_json::from_str(&query_text)?;
    assert_eq!(query_resp["rows"][0]["total_rows"], 1000);
    Ok(())
}

#[test]
fn test_ipc_real_sidecar_export_diagnostics_bundle_with_open_project_and_jobs() -> TestResult {
    if !cfg!(windows) {
        // Bundled `resources/duckdb_extensions/v1.5.6/windows_amd64/*.duckdb_extension` binaries are Win64 PE DLLs.
        return Ok(());
    }
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("real_sidecar_diag_bundle")?;
    let logs_dir = dir.join("logs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&data_dir)?;

    let res = (|| -> TestResult {
        let _no_py_override = guard_real_sidecar_python();
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);
        let _res_g = EnvVarGuard::set("FUSE_RESOURCES_DIR", repo_resources_dir());
        ensure_test_exe_resources_linked()?;
        let Some(real_py) = require_real_sidecar_python()? else {
            return Ok(());
        };

        let (app, webview) = build_mock_app()?;
        let ep: EngineEndpoint = invoke_ipc(&webview, "restart_engine", InvokeBody::default())?
            .map_err(|e| format!("restart_engine failed on real sidecar: {e}"))?
            .deserialize()?;
        assert!(ep.port > 0 && ep.pid > 0);
        assert_eq!(ep.token.len(), 64);
        assert!(ep.token.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(check_health(ep.port), "Expected /api/v1/health 200 OK");

        let canary_user = "CanaryRealSidecarUser";
        let canary_sql = "CanaryRawSqlLiteralSecret99";
        open_preset_and_await_sqlite_jobs(&ep, canary_sql)?;

        fs::write(
            logs_dir.join("rust_panic.log"),
            format!(
                "panic at C:\\Users\\{canary_user}\\FUSE\\main.rs Authorization: Bearer {} sql='{}'\n",
                ep.token, canary_sql
            ),
        )?;
        fs::write(
            logs_dir.join("fused_engine.log"),
            format!(
                "{{\"timestamp\":\"2026-11-26T00:00:00.000Z\",\"level\":\"info\",\"message\":\"SELECT * FROM src_fake_1000 WHERE surname = '{canary_sql}' path=C:\\\\Users\\\\{canary_user}\\\\proj Authorization: Bearer {}\"}}\n",
                ep.token
            ),
        )?;

        let bundle_zip = dir.join("out/real_sidecar_support.zip");
        let ipc_out: String = invoke_ipc(
            &webview,
            "export_diagnostics_bundle",
            InvokeBody::Json(serde_json::json!({
                "outputPath": bundle_zip.to_string_lossy(),
            })),
        )?
        .map_err(|e| format!("export_diagnostics_bundle IPC failed: {e}"))?
        .deserialize()?;
        assert_eq!(Path::new(&ipc_out), bundle_zip);
        assert!(bundle_zip.is_file());

        let entries = read_zip_entries_with_py(&real_py, &bundle_zip)?;
        let mf_raw = entries
            .get("manifest.json")
            .ok_or("missing manifest.json")?;
        let snap_raw = entries
            .get("engine_diagnostics_snapshot.json")
            .ok_or("missing engine_diagnostics_snapshot.json")?;
        let mf: serde_json::Value = serde_json::from_str(mf_raw)?;
        let snap: serde_json::Value = serde_json::from_str(snap_raw)?;
        assert_eq!(mf["engine_reachable"], serde_json::Value::Bool(true));
        assert!(mf["engine_error"].is_null());
        assert_eq!(snap["project"]["is_open"], serde_json::Value::Bool(true));
        assert!(snap["project"]["source_count"].as_u64().unwrap_or(0) >= 1);
        let recent_jobs = snap["recent_jobs"]
            .as_array()
            .ok_or("expected recent_jobs array in snapshot")?;
        assert!(!recent_jobs.is_empty(), "Expected SQLite jobs in snapshot");

        assert_zero_pii_leaks(&entries, &ep.token, canary_user, canary_sql);

        let state = app.state::<AppState>();
        if let Ok(mut sup_guard) = state.supervisor.lock() {
            let _ = sup_guard.take();
        }
        wait_until_pid_gone(&real_py, ep.pid, Duration::from_secs(5))?;
        Ok(())
    })();

    let _ = fs::remove_dir_all(&dir);
    res
}

fn assert_bearer_token_rotation(ep1: &EngineEndpoint, ep2: &EngineEndpoint) -> TestResult {
    let agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(10)))
        .build()
        .new_agent();
    let stale_status = agent
        .get(&format!("{}/system/info", ep2.base_url))
        .header("Authorization", &format!("Bearer {}", ep1.token))
        .call()?
        .status()
        .as_u16();
    let fresh_status = agent
        .get(&format!("{}/system/info", ep2.base_url))
        .header("Authorization", &format!("Bearer {}", ep2.token))
        .call()?
        .status()
        .as_u16();
    assert_eq!(stale_status, 401);
    assert_eq!(fresh_status, 200);
    Ok(())
}

#[test]
fn test_ipc_real_sidecar_mid_session_kill_restart_and_watchdog_recovery() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("real_sidecar_crash_recovery")?;
    let logs_dir = dir.join("logs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&data_dir)?;

    let res = (|| -> TestResult {
        let _no_py_override = guard_real_sidecar_python();
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);
        let _res_g = EnvVarGuard::set("FUSE_RESOURCES_DIR", repo_resources_dir());
        ensure_test_exe_resources_linked()?;
        let Some(real_py) = require_real_sidecar_python()? else {
            return Ok(());
        };

        let (app, webview) = build_mock_app()?;
        let (restarted_tx, restarted_rx) = std::sync::mpsc::channel::<EngineEndpoint>();
        let listener_id = app.listen("engine-restarted", move |ev| {
            if let Ok(ep) = serde_json::from_str::<EngineEndpoint>(ev.payload()) {
                let _ = restarted_tx.send(ep);
            }
        });

        let ep1: EngineEndpoint = invoke_ipc(&webview, "restart_engine", InvokeBody::default())?
            .map_err(|e| format!("initial restart_engine failed: {e}"))?
            .deserialize()?;
        assert!(
            ep1.pid > 0
                && ep1.token.len() == 64
                && ep1.token.chars().all(|c| c.is_ascii_hexdigit())
        );
        assert!(check_health(ep1.port) && is_python_pid_alive(&real_py, ep1.pid)?);
        let _ = restarted_rx.recv_timeout(Duration::from_secs(2))?;

        // 1. Kill active child python.exe PID mid-session -> invoke restart_engine IPC.
        kill_pid_and_wait(&real_py, ep1.pid)?;
        assert!(!check_health(ep1.port));

        let ep2: EngineEndpoint = invoke_ipc(&webview, "restart_engine", InvokeBody::default())?
            .map_err(|e| format!("recovery restart_engine failed: {e}"))?
            .deserialize()?;
        let emitted_ep2 = restarted_rx.recv_timeout(Duration::from_secs(5))?;
        assert_eq!(emitted_ep2, ep2);
        assert_ne!(
            ep2.pid, ep1.pid,
            "Restart must spawn a fresh python.exe PID"
        );
        assert_ne!(
            ep2.token, ep1.token,
            "Restart must rotate the 64-hex Bearer token"
        );
        assert!(ep2.token.len() == 64 && ep2.token.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(check_health(ep2.port) && is_python_pid_alive(&real_py, ep2.pid)?);
        assert!(
            !is_python_pid_alive(&real_py, ep1.pid)?,
            "Zero orphan old python.exe PIDs"
        );
        assert_bearer_token_rotation(&ep1, &ep2)?;

        // 2. Kill ep2.pid mid-session under live health watchdog -> auto-restarts & emits engine-restarted.
        let (watchdog_tx, watchdog_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let stop_guard = WatchdogStopGuard(watchdog_tx.clone());
        let state = app.state::<AppState>();
        spawn_health_watchdog(
            app.handle().clone(),
            &state,
            watchdog_rx,
            Duration::from_millis(60),
        );

        kill_pid_and_wait(&real_py, ep2.pid)?;
        let ep3 = restarted_rx.recv_timeout(Duration::from_secs(20))?;
        assert!(ep3.pid != ep2.pid && ep3.pid != ep1.pid);
        assert!(
            ep3.token != ep2.token
                && ep3.token.len() == 64
                && ep3.token.chars().all(|c| c.is_ascii_hexdigit())
        );
        assert!(check_health(ep3.port) && is_python_pid_alive(&real_py, ep3.pid)?);
        assert!(
            !is_python_pid_alive(&real_py, ep1.pid)? && !is_python_pid_alive(&real_py, ep2.pid)?
        );

        app.unlisten(listener_id);
        shutdown_shell_runtime(&watchdog_tx, &state);
        drop(stop_guard);
        wait_until_pid_gone(&real_py, ep3.pid, Duration::from_secs(5))?;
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
    let wrapper = write_platform_script(
        &dir,
        "busy_sidecar",
        &format!(
            "@echo off\r\n\"{}\" \"{}\"\r\n",
            real_py.display(),
            py_script.display()
        ),
        &format!(
            "#!/bin/sh\nexec \"{}\" \"{}\"\n",
            real_py.display(),
            py_script.display()
        ),
    )?;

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

        // Even though /health returns 503 on every poll (> 6 polls in 350ms), the sidecar process
        // is alive (`child.try_wait() == Ok(None)`) so the watchdog must NOT kill/restart it.
        assert!(
            restarted_rx
                .recv_timeout(Duration::from_millis(350))
                .is_err(),
            "Watchdog must not kill a live sidecar during the live-hang grace window"
        );

        // Once the sidecar actually exits, the watchdog detects dead child and restarts promptly.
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

fn spawn_close_guard_mock_server(
    job_active: &Arc<AtomicBool>,
    stop_srv: &Arc<AtomicBool>,
) -> Result<(u16, std::thread::JoinHandle<()>), std::io::Error> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let srv_active = Arc::clone(job_active);
    let srv_stop = Arc::clone(stop_srv);
    let handle = std::thread::spawn(move || {
        while !srv_stop.load(Ordering::Acquire) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if srv_stop.load(Ordering::Acquire) {
                break;
            }
            let mut buf = [0u8; 2048];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let body = if req.starts_with("POST /api/v1/jobs/j_close/cancel") {
                srv_active.store(false, Ordering::Release);
                r#"{"status":"cancelled","cancelled":true}"#
            } else if req.starts_with("GET /api/v1/jobs?status=running")
                && srv_active.load(Ordering::Acquire)
            {
                r#"{"rows":[{"id":"j_close","kind":"score_full","status":"running"}],"total":1,"offset":0,"limit":50}"#
            } else {
                r#"{"rows":[],"total":0,"offset":0,"limit":50}"#
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    Ok((port, handle))
}

#[test]
fn test_ipc_handle_close_requested_guards_active_jobs_and_allows_retry() -> TestResult {
    let job_active = Arc::new(AtomicBool::new(true));
    let stop_srv = Arc::new(AtomicBool::new(false));
    let (port, srv) = spawn_close_guard_mock_server(&job_active, &stop_srv)?;

    let close_guard = Arc::new(CloseGuardState::default());
    let allow_close = Arc::new(AtomicBool::new(false));
    let (prompt_tx, prompt_rx) = std::sync::mpsc::channel::<bool>();

    let guard_hook = Arc::clone(&close_guard);
    let allow_hook = Arc::clone(&allow_close);
    let specta = specta_builder::<MockRuntime>();
    let app = mock_builder()
        .manage(AppState::default())
        .invoke_handler(specta.invoke_handler())
        .build(mock_context(noop_assets()))?;
    specta.mount_events(&app);
    let webview = WebviewWindowBuilder::new(&app, "main", WebviewUrl::default()).build()?;
    {
        let state = app.state::<AppState>();
        let mut ep_guard = state
            .endpoint
            .write()
            .map_err(|_| "endpoint lock poisoned")?;
        *ep_guard = Some(EngineEndpoint {
            port,
            token: "closetest".to_string(),
            pid: 55,
            base_url: format!("http://127.0.0.1:{port}/api/v1"),
            version: "0.2.0".to_string(),
        });
    }

    // Trigger CloseRequested from a background thread so MockRuntime routes through `RunEvent::WindowEvent`.
    let win_retry = webview.clone();
    let allow_driver = Arc::clone(&allow_close);
    let driver = std::thread::spawn(move || -> Vec<bool> {
        let mut seen = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        // MockRuntime::run processes 1 queued message per 1s tick, so pace triggers >1s.
        while Instant::now() < deadline {
            let _ = win_retry.close();
            match prompt_rx.recv_timeout(Duration::from_millis(1200)) {
                Ok(v) => {
                    seen.push(v);
                    if v {
                        break;
                    }
                    allow_driver.store(true, Ordering::Release);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        seen
    });

    app.run(move |app_handle, event| {
        if let tauri::RunEvent::WindowEvent {
            label,
            event: tauri::WindowEvent::CloseRequested { api, .. },
            ..
        } = event
        {
            if let Some(win) = app_handle.get_webview_window(&label) {
                let allow = Arc::clone(&allow_hook);
                let tx = prompt_tx.clone();
                handle_close_requested(&win.as_ref().window(), &api, &guard_hook, move |jobs| {
                    let decision = !jobs.is_empty() && allow.load(Ordering::Acquire);
                    let _ = tx.send(decision);
                    decision
                });
            }
        }
    });
    let decisions = driver
        .join()
        .map_err(|_| "close-guard driver thread panicked")?;
    assert_eq!(decisions, vec![false, true]);
    assert!(!job_active.load(Ordering::Acquire));

    stop_srv.store(true, Ordering::Release);
    let _ = TcpStream::connect(("127.0.0.1", port));
    let _ = srv.join();
    Ok(())
}
