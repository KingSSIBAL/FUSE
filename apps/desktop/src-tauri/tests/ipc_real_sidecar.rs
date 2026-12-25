//! End-to-end Tauri IPC integration tests against the real `fused_engine` Python sidecar:
//! preset loading, diagnostics bundle export + PII scrubbing, and mid-session crash recovery.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

mod common;

use common::{
    build_mock_app, ensure_test_exe_resources_linked, guard_real_sidecar_python, invoke_ipc,
    read_zip_entries_with_py, repo_resources_dir, require_real_sidecar_python, unique_temp_dir,
    EnvVarGuard, TestResult, ENV_LOCK,
};
use fuse_desktop_lib::supervisor::{check_health, AppState, EngineEndpoint};
use fuse_desktop_lib::{shutdown_shell_runtime, spawn_health_watchdog, WatchdogStopGuard};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tauri::ipc::InvokeBody;
use tauri::{Listener, Manager};

fn is_python_pid_alive(py: &Path, pid: u32) -> Result<bool, Box<dyn std::error::Error>> {
    let script = [
        "import os, psutil, sys",
        "pid = int(sys.argv[1])",
        "try:",
        "    proc = psutil.Process(pid)",
        "    alive = (",
        "        pid != os.getpid()",
        "        and proc.status() != psutil.STATUS_ZOMBIE",
        "        and 'python' in proc.name().lower()",
        "        and any('fused_engine' in a for a in proc.cmdline())",
        "    )",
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
        "            if proc.status() == psutil.STATUS_ZOMBIE: break",
        "            proc.wait(timeout=0.05); break",
        "        except psutil.TimeoutExpired: continue",
        "        except psutil.NoSuchProcess: break",
        "    else:",
        "        if proc.status() != psutil.STATUS_ZOMBIE:",
        "            raise psutil.TimeoutExpired(5.0, pid)",
        "except psutil.NoSuchProcess: pass",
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
        "        if proc.status() == psutil.STATUS_ZOMBIE: break",
        "        try:",
        "            proc.wait(timeout=min(0.05, max(0.0, deadline - time.monotonic()))); break",
        "        except psutil.TimeoutExpired: continue",
        "except psutil.NoSuchProcess: pass",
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
        let _ni_g = EnvVarGuard::set("FUSE_NONINTERACTIVE", "1");
        let _exp_unset = EnvVarGuard::remove("FUSE_DIAGNOSTICS_EXPORT_DIR");
        ensure_test_exe_resources_linked()?;
        let Some(real_py) = require_real_sidecar_python()? else {
            return Ok(());
        };

        let (app, webview) = build_mock_app()?;
        let ep: EngineEndpoint = invoke_ipc(&webview, "restart_engine", InvokeBody::default())?
            .map_err(|e| format!("restart_engine failed on real sidecar: {e}"))?
            .deserialize()?;
        assert!(ep.port > 0 && ep.pid > 0 && ep.token.len() == 64);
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
        let mf: serde_json::Value = serde_json::from_str(
            entries
                .get("manifest.json")
                .ok_or("missing manifest.json")?,
        )?;
        let snap: serde_json::Value = serde_json::from_str(
            entries
                .get("engine_diagnostics_snapshot.json")
                .ok_or("missing engine_diagnostics_snapshot.json")?,
        )?;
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
        let _ni_g = EnvVarGuard::set("FUSE_NONINTERACTIVE", "1");
        let _exp_unset = EnvVarGuard::remove("FUSE_DIAGNOSTICS_EXPORT_DIR");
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
