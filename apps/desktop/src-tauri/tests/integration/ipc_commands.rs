//! End-to-end in-process Tauri IPC integration harness (`tauri::test::mock_builder`)
//! covering `get_engine_endpoint`, `restart_engine`, `export_diagnostics_bundle`,
//! and `handle_close_requested`.

use crate::common::{
    build_mock_app, invoke_ipc, read_zip_entries_with_py, require_python_interpreter,
    unique_temp_dir, write_mock_sidecar_wrapper, write_platform_script, EnvVarGuard,
    MockHttpResponse, MockHttpServer, TestResult, ENV_LOCK,
};
use fuse_desktop_lib::supervisor::{AppState, EngineEndpoint};
use fuse_desktop_lib::{handle_close_requested, CloseGuardState};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::ipc::InvokeBody;
use tauri::{Listener, Manager};

#[test]
fn test_ipc_get_engine_endpoint_uninitialized_and_active() -> TestResult {
    let (app, webview) = build_mock_app()?;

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
        let _exp_unset = EnvVarGuard::remove("FUSE_DIAGNOSTICS_EXPORT_DIR");
        let _ni_g = EnvVarGuard::set("FUSE_NONINTERACTIVE", "1");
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

        let returned_path: Option<String> = ok_resp.deserialize()?;
        assert_eq!(
            returned_path.as_deref().map(Path::new),
            Some(valid_zip.as_path())
        );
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

#[test]
fn test_ipc_export_diagnostics_bundle_rejects_unapproved_and_symlink_paths() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("export_diag_guard")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _exp_unset = EnvVarGuard::remove("FUSE_DIAGNOSTICS_EXPORT_DIR");
        let (_app, webview) = build_mock_app()?;

        // Interactive mode (even with ambient CI=1) must refuse webview-supplied outputPath.
        {
            let _ni_unset = EnvVarGuard::remove("FUSE_NONINTERACTIVE");
            let _ci_set = EnvVarGuard::set("CI", "1");
            let interactive_resp = invoke_ipc(
                &webview,
                "export_diagnostics_bundle",
                InvokeBody::Json(serde_json::json!({
                    "outputPath": dir.join("out/sneaky.zip").to_string_lossy(),
                })),
            )?;
            assert!(
                matches!(interactive_resp, Err(serde_json::Value::String(ref m)) if m.contains("FUSE_NONINTERACTIVE")),
                "Expected interactive refusal Err, got {interactive_resp:?}"
            );
            assert!(!dir.join("out/sneaky.zip").exists());
        }

        let _ni_g = EnvVarGuard::set("FUSE_NONINTERACTIVE", "1");

        // Headless mode requires an explicit outputPath rather than blocking on a native dialog.
        let missing_resp = invoke_ipc(
            &webview,
            "export_diagnostics_bundle",
            InvokeBody::Json(serde_json::json!({ "outputPath": null })),
        )?;
        assert!(
            matches!(missing_resp, Err(serde_json::Value::String(ref m)) if m.contains("outputPath")),
            "Expected missing outputPath Err, got {missing_resp:?}"
        );

        // Unapproved host path outside the approved diagnostics root must be rejected.
        let outside_dir = unique_temp_dir("export_diag_outside")?;
        let outside_zip = outside_dir.join("arbitrary_overwrite.zip");
        let outside_resp = invoke_ipc(
            &webview,
            "export_diagnostics_bundle",
            InvokeBody::Json(serde_json::json!({
                "outputPath": outside_zip.to_string_lossy(),
            })),
        )?;
        let _ = fs::remove_dir_all(&outside_dir);
        assert!(
            matches!(outside_resp, Err(serde_json::Value::String(ref m)) if m.contains("approved diagnostics export directory")),
            "Expected confinement Err, got {outside_resp:?}"
        );
        assert!(!outside_zip.exists());

        #[cfg(windows)]
        {
            let junction_dir = dir.join("junction_out");
            let target_dir = dir.join("real_target");
            fs::create_dir_all(&target_dir)?;
            let status = std::process::Command::new("cmd.exe")
                .args([
                    "/c",
                    "mklink",
                    "/J",
                    &junction_dir.to_string_lossy(),
                    &target_dir.to_string_lossy(),
                ])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()?;
            assert!(status.success(), "mklink /J should succeed");
            let junction_zip = junction_dir.join("via_junction.zip");
            let j_resp = invoke_ipc(
                &webview,
                "export_diagnostics_bundle",
                InvokeBody::Json(serde_json::json!({
                    "outputPath": junction_zip.to_string_lossy(),
                })),
            )?;
            let _ = fs::remove_dir(&junction_dir);
            assert!(
                matches!(j_resp, Err(serde_json::Value::String(_))),
                "Expected Err for junction output path, got {j_resp:?}"
            );
            assert!(!target_dir.join("via_junction.zip").exists());
        }
        Ok(())
    })();

    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_ipc_handle_close_requested_guards_active_jobs_and_allows_retry() -> TestResult {
    let job_active = Arc::new(AtomicBool::new(true));
    let srv_active = Arc::clone(&job_active);
    let srv = MockHttpServer::spawn(move |req| {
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
        Some(MockHttpResponse::ok_json(body))
    })?;

    let close_guard = Arc::new(CloseGuardState::default());
    let allow_close = Arc::new(AtomicBool::new(false));
    let (prompt_tx, prompt_rx) = std::sync::mpsc::channel::<bool>();

    let guard_hook = Arc::clone(&close_guard);
    let allow_hook = Arc::clone(&allow_close);
    let (app, webview) = build_mock_app()?;
    {
        let state = app.state::<AppState>();
        let mut ep_guard = state
            .endpoint
            .write()
            .map_err(|_| "endpoint lock poisoned")?;
        *ep_guard = Some(srv.endpoint("closetest", 55));
    }

    let win_retry = webview.clone();
    let allow_driver = Arc::clone(&allow_close);
    let driver = std::thread::spawn(move || -> Vec<bool> {
        let mut seen = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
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
    Ok(())
}
