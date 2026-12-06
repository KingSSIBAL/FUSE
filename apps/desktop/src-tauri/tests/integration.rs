//! Consolidated integration tests for FUSE Rust shell: Job Object, sidecar handshake,
//! crash/restart lifecycle, PII redaction, `.zip` diagnostics bundles, and `Specta` bindings.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

mod common;

use common::{
    read_zip_entries, require_python_interpreter, unique_temp_dir, EnvVarGuard, TestResult,
    ENV_LOCK,
};
use fuse_desktop_lib::diagnostics::{scrub_json_log_line, scrub_sensitive_text};
#[cfg(feature = "ts-export")]
use fuse_desktop_lib::export_ts_bindings;
#[cfg(windows)]
use fuse_desktop_lib::supervisor::{assign_process_to_job, create_kill_on_close_job};
use fuse_desktop_lib::supervisor::{
    cancel_and_drain_jobs, check_health, drain_stderr_capped, fetch_active_jobs,
    generate_secret_token, parse_handshake_line, try_fetch_active_jobs, ActiveJobSummary, AppState,
    Supervisor, SupervisorError, GRACEFUL_SHUTDOWN_WAIT, MAX_HANDSHAKE_STDERR_LINES,
};
use fuse_desktop_lib::{
    build_diagnostics_bundle, build_diagnostics_bundle_with_timeout, evaluate_close_guard,
    evaluate_close_guard_with_provider, find_drop_in_webview2_dir, format_epoch_utc,
    install_panic_hook, record_startup_error, resolve_logs_dir, run_health_watchdog_with_liveness,
    CloseGuardOutcome, EngineEndpoint, WatchdogExitReason, ENGINE_LOG_TAIL_BYTES,
    WATCHDOG_LIVE_HANG_TIMEOUT,
};
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
#[cfg(windows)]
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(feature = "ts-export")]
#[test]
fn test_export_ts_bindings_exists_and_is_deterministic() -> TestResult {
    let bp = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../src/bindings.ts");
    assert!(bp.is_file(), "bindings.ts must exist on disk");
    let on_disk = fs::read_to_string(&bp)?;
    for sym in [
        "EngineEndpoint",
        "EngineRestarted",
        "EngineWatchdogTripped",
        "getEngineEndpoint",
        "restartEngine",
        "exportDiagnosticsBundle",
        "engineRestarted",
        "engineWatchdogTripped",
    ] {
        assert!(on_disk.contains(sym), "bindings.ts missing symbol {sym}");
    }
    let tmp1 = std::env::temp_dir().join(format!("fuse_specta_1_{}.ts", std::process::id()));
    let tmp2 = std::env::temp_dir().join(format!("fuse_specta_2_{}.ts", std::process::id()));
    export_ts_bindings(&tmp1)?;
    export_ts_bindings(&tmp2)?;
    let (first, second) = (fs::read_to_string(&tmp1)?, fs::read_to_string(&tmp2)?);
    let _ = (fs::remove_file(&tmp1), fs::remove_file(&tmp2));
    assert_eq!(
        on_disk, first,
        "src/bindings.ts drifted from specta_builder()"
    );
    assert_eq!(
        first, second,
        "tauri-specta bindings export must be deterministic"
    );
    Ok(())
}

#[test]
fn test_format_epoch_utc_known_timestamp() {
    assert_eq!(
        format_epoch_utc(1_793_476_020, 250),
        "2026-10-31T19:47:00.250Z"
    );
}

#[test]
fn test_tauri_bundle_icons_exist_and_multi_res_ico_is_valid() -> TestResult {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let conf: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(manifest_dir.join("tauri.conf.json"))?)?;
    let icons = conf["bundle"]["icon"]
        .as_array()
        .ok_or("tauri.conf.json bundle.icon array must be configured")?;
    let configured: HashSet<&str> = icons.iter().filter_map(serde_json::Value::as_str).collect();
    for required in [
        "icons/32x32.png",
        "icons/128x128.png",
        "icons/128x128@2x.png",
        "icons/icon.png",
        "icons/icon.ico",
    ] {
        assert!(
            configured.contains(required),
            "Missing {required} in bundle.icon"
        );
        let icon_path = manifest_dir.join(required);
        assert!(
            icon_path.is_file(),
            "Icon file missing on disk: {}",
            icon_path.display()
        );
    }
    let ico_bytes = fs::read(manifest_dir.join("icons/icon.ico"))?;
    assert!(
        ico_bytes.len() > 4286,
        "icon.ico must not be the 4286-byte placeholder stub"
    );
    assert_eq!(&ico_bytes[0..4], &[0, 0, 1, 0], "Invalid ICO magic header");
    let count = usize::from(u16::from_le_bytes([ico_bytes[4], ico_bytes[5]]));
    assert!(
        count >= 5,
        "Expected >= 5 multi-DPI ICO frames, got {count}"
    );
    let mut widths = HashSet::new();
    for idx in 0..count {
        let base = 6 + idx * 16;
        widths.insert(ico_bytes[base]);
    }
    for expected_w in [16_u8, 24, 32, 48, 0] {
        assert!(
            widths.contains(&expected_w),
            "Missing ICO frame width code {expected_w}"
        );
    }
    Ok(())
}

#[test]
fn test_build_diagnostics_bundle_rejects_invalid_output_paths() -> TestResult {
    let dir = unique_temp_dir("invalid_bundle_paths")?;
    let logs_dir = dir.join("logs");
    let existing_zip_dir = dir.join("folder.zip");
    let existing_txt = dir.join("important.txt");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&existing_zip_dir)?;
    fs::write(&existing_txt, "keep me")?;

    let res = (|| -> TestResult {
        let invalid_paths = [
            PathBuf::new(),
            dir.clone(),
            existing_zip_dir.clone(),
            PathBuf::from("trailing_slash.zip/"),
            dir.join(".zip"),
            dir.join("   .zip"),
            dir.join("CON.zip"),
            dir.join("nul.tar.zip"),
            PathBuf::from("../escape.zip"),
            PathBuf::from(r"..\escape.zip"),
            PathBuf::from(r"\\server\share\bundle.zip"),
            PathBuf::from("//server/share/bundle.zip"),
            existing_txt.clone(),
        ];
        for bad in &invalid_paths {
            match build_diagnostics_bundle(bad, &logs_dir, None) {
                Err(SupervisorError::DiagnosticsSubprocess(_)) => {}
                other => {
                    return Err(format!(
                        "Expected DiagnosticsSubprocess for {bad:?}, got {other:?}"
                    )
                    .into())
                }
            }
        }
        let upper_zip = dir.join("ValidUpper.ZIP");
        assert_eq!(
            build_diagnostics_bundle(&upper_zip, &logs_dir, None)?,
            upper_zip
        );
        assert!(upper_zip.is_file());
        Ok(())
    })();
    assert_eq!(fs::read_to_string(&existing_txt)?, "keep me");
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_offline_diagnostics_bundle_succeeds_and_leaks_zero_canaries() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("offline")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;
    let canary_token = "deadbeefcafebabe0123456789abcdefdeadbeefcafebabe0123456789abcdef";
    fs::write(
        logs_dir.join("rust_panic.log"),
        format!(
            "thread=main panic at C:\\Users\\CanaryPanic\\src\\lib.rs:42 token={canary_token}\n"
        ),
    )?;
    fs::write(
        logs_dir.join("sidecar_boot.log.2026-10-30"),
        "OLD_BOOT_LOG_SHOULD_NOT_BE_INCLUDED\n",
    )?;
    let pad = "b".repeat(300 * 1024);
    fs::write(logs_dir.join("sidecar_boot.log.2026-10-31"), format!("EARLY_BOOT_SENTINEL\n{pad}\nFUSED_TOKEN={canary_token} booting from C:/Users/CanaryBoot/FUSE customer='SecretBootName' ssn=999-88-7777\n"))?;
    fs::write(
        logs_dir.join("native_crash.log"),
        "SIGSEGV in C:\\Users\\CanaryNative\\duckdb.dll Authorization: Bearer feedface12345678\n",
    )?;
    let big_log = format!(
        "EARLY_TRUNCATED_SENTINEL_LINE\n{}\n{{\"timestamp\":\"2026-10-31T00:00:00.000Z\",\"level\":\"error\",\"message\":\"row 'SecretJsonCustomer' mail=leak@acme.org\",\"unapproved_ctx\":\"LeakedCtxValue\"}}\nFINAL_TAIL_LINE user=C:\\Users\\CanaryEngine\\proj auth={canary_token}\n",
        "x".repeat(300 * 1024)
    );
    fs::write(logs_dir.join("fused_engine.log"), big_log)?;

    // Keep loopback port bound for the entire bundle call and close immediately on accept
    // so no parallel test can steal an ephemeral port between bind/drop and HTTP connect.
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let closed_port = listener.local_addr()?.port();
    let reject_server = std::thread::spawn(move || {
        if let Ok((stream, _)) = listener.accept() {
            drop(stream);
        }
        listener
    });
    let ep = EngineEndpoint {
        port: closed_port,
        token: canary_token.to_string(),
        pid: 9999,
        base_url: format!("http://127.0.0.1:{closed_port}/api/v1"),
        version: "0.1.0".to_string(),
    };
    let bundle_path = dir.join("out/support_offline.zip");
    let bundle_res = build_diagnostics_bundle(&bundle_path, &logs_dir, Some(&ep));
    let _ = TcpStream::connect(("127.0.0.1", closed_port));
    let held_listener = reject_server.join().map_err(|_| "reject_server panicked")?;
    drop(held_listener);
    assert_eq!(bundle_res?, bundle_path);

    let entries = read_zip_entries(&bundle_path)?;
    for (name, body) in &entries {
        for c in [
            canary_token,
            "feedface12345678",
            "CanaryPanic",
            "CanaryBoot",
            "CanaryNative",
            "CanaryEngine",
            "SecretBootName",
            "999-88-7777",
            "SecretJsonCustomer",
            "leak@acme.org",
            "LeakedCtxValue",
            "EARLY_TRUNCATED_SENTINEL_LINE",
            "EARLY_BOOT_SENTINEL",
        ] {
            assert!(!body.contains(c), "Canary {c} leaked in {name}");
        }
    }
    let mf: serde_json::Value = serde_json::from_str(&entries["manifest.json"])?;
    assert_eq!(mf["engine_reachable"], serde_json::Value::Bool(false));
    assert!(mf["engine_error"].is_string() && mf["app_version"] == env!("CARGO_PKG_VERSION"));
    let elog = &entries["fused_engine.log"];
    assert!(elog.contains("FINAL_TAIL_LINE") && elog.len() <= ENGINE_LOG_TAIL_BYTES + 64);
    for req in [
        "manifest.json",
        "rust_panic.log",
        "sidecar_boot.log.2026-10-31",
        "native_crash.log",
        "fused_engine.log",
    ] {
        assert!(entries.contains_key(req), "missing {req}");
    }
    assert!(
        !entries.contains_key("sidecar_boot.log.2026-10-30")
            && !entries.contains_key("engine_diagnostics_snapshot.json")
    );
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn test_online_diagnostics_bundle_captures_and_scrubs_engine_snapshot() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("online")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;
    let canary_token = "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff";
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let server_tok = canary_token.to_string();
    let server = std::thread::spawn(move || {
        for _ in 0..2 {
            if let Ok((mut s, _)) = listener.accept() {
                let mut req_buf = [0u8; 1024];
                let n = s.read(&mut req_buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&req_buf[..n]);
                let body = if req.contains("/health") {
                    r#"{"status":"ok"}"#.to_string()
                } else {
                    format!(
                        r#"{{"status":"ok","project_dir":"C:\\Users\\CanarySnapshot\\FUSE\\proj","token":"{server_tok}"}}"#
                    )
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(resp.as_bytes());
            }
        }
    });
    // Point HTTP_PROXY / ALL_PROXY at a canary listener to prove loopback calls bypass env proxies
    // and never exfiltrate Authorization: Bearer <FUSED_TOKEN> off-box.
    let proxy_listener = TcpListener::bind("127.0.0.1:0")?;
    proxy_listener.set_nonblocking(true)?;
    let proxy_url = format!("http://127.0.0.1:{}", proxy_listener.local_addr()?.port());
    let proxy_hit = Arc::new(AtomicBool::new(false));
    let ep = EngineEndpoint {
        port,
        token: canary_token.to_string(),
        pid: 4242,
        base_url: format!("http://127.0.0.1:{port}/api/v1"),
        version: "0.1.0".to_string(),
    };
    let bundle_path = dir.join("support_online.zip");
    {
        let _http_proxy = EnvVarGuard::set("HTTP_PROXY", &proxy_url);
        let _all_proxy = EnvVarGuard::set("ALL_PROXY", &proxy_url);
        assert!(check_health(port));
        build_diagnostics_bundle(&bundle_path, &logs_dir, Some(&ep))?;
    }
    if proxy_listener.accept().is_ok() {
        proxy_hit.store(true, Ordering::SeqCst);
    }
    assert!(
        !proxy_hit.load(Ordering::SeqCst),
        "Loopback health/diagnostics calls must bypass HTTP_PROXY"
    );
    assert!(server.join().is_ok());

    let entries = read_zip_entries(&bundle_path)?;
    let mf: serde_json::Value = serde_json::from_str(&entries["manifest.json"])?;
    assert!(
        mf["engine_reachable"] == serde_json::Value::Bool(true) && mf["engine_error"].is_null()
    );
    let snap = &entries["engine_diagnostics_snapshot.json"];
    assert!(!snap.contains(canary_token) && !snap.contains("CanarySnapshot"));
    let sj: serde_json::Value = serde_json::from_str(snap)?;
    assert!(
        sj["token"] == "[REDACTED_TOKEN]"
            && sj["project_dir"] == r"C:\Users\<REDACTED_USER>\FUSE\proj"
    );
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn test_panic_hook_appends_rust_panic_log() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("panic_hook")?;
    let log_guard = EnvVarGuard::set("FUSE_LOG_DIR", &dir);
    assert_eq!(resolve_logs_dir(), dir);
    install_panic_hook();
    assert!(std::panic::catch_unwind(|| panic!("canary_panic_payload_42")).is_err());
    let log = fs::read_to_string(dir.join("rust_panic.log"))?;
    assert!(
        log.contains("canary_panic_payload_42")
            && log.contains("epoch=")
            && log.contains("location=")
    );
    drop(log_guard);
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn test_generate_secret_token_and_uniqueness() {
    let mut tokens = HashSet::with_capacity(1000);
    for _ in 0..1000 {
        let token = generate_secret_token();
        assert_eq!(token.len(), 64);
        assert!(token
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert!(tokens.insert(token), "Generated token collision detected");
    }
}

#[test]
fn test_parse_handshake_valid_and_hostile_inputs() -> TestResult {
    let pkg_ver = env!("CARGO_PKG_VERSION");
    let p1 =
        parse_handshake_line(r#"FUSED_READY {"port": 51234, "pid": 9876, "version": "0.1.0"}"#)
            .ok_or("Expected Some")??;
    assert_eq!(
        (p1.port, p1.pid, p1.version.as_str()),
        (51234, 9876, "0.1.0")
    );

    let p2 = parse_handshake_line(r#"FUSED_READY {"port": 8000, "pid": 1234}"#)
        .ok_or("Expected Some")??;
    assert_eq!(
        (p2.port, p2.pid, p2.version.as_str()),
        (8000, 1234, pkg_ver)
    );

    for input in [
        "", "   ", "\t\r\n", "FUSED_READY", "FUSED_READY ", "FUSED_READY {}",
        "FUSED_READY null", "FUSED_READY true", "FUSED_READY 12345", "FUSED_READY \"hello\"",
        "FUSED_READY [1, 2, 3]", "FUSED_READY {\"port\": \"not_a_number\", \"pid\": 123}",
        "FUSED_READY {\"port\": 99999999, \"pid\": 123}", "FUSED_READY {\"port\": -1, \"pid\": 123}",
        "FUSED_READY {\"port\": 8000, \"pid\": -5}", "FUSED_READY {\"port\": 8000.5, \"pid\": 123}",
        "FUSED_READY {\"port\": 8000}", "FUSED_READY {\"pid\": 123}", "FUSED_READY {unquoted_key: 123}",
        "FUSED_READY {\"port\": 8000, \"pid\": 123, \"unexpected\": [true, null, {\"nested\": 42}]}",
        "INFO: FUSED_READY {\"port\": 8000, \"pid\": 123}",
        "DEBUG: [engine] FUSED_READY {\"port\": 8000, \"pid\": 123}",
    ] {
        let result = parse_handshake_line(input);
        if input.trim().starts_with("FUSED_READY") {
            let parsed = result.ok_or("Expected Some for FUSED_READY prefix")?;
            if input.contains("\"unexpected\"") {
                let payload = parsed?;
                assert_eq!((payload.port, payload.pid, payload.version.as_str()), (8000, 123, pkg_ver));
            } else {
                assert!(parsed.is_err(), "Malformed FUSED_READY input should fail: {input}");
            }
        } else {
            assert!(result.is_none(), "Non-FUSED_READY lines should return None: {input}");
        }
    }
    Ok(())
}

#[test]
fn test_drain_stderr_capped_retains_most_recent_50_lines() -> TestResult {
    let (tx, rx) = channel();
    for idx in 0..120 {
        tx.send(format!("line-{idx}"))?;
    }
    let mut buf = VecDeque::with_capacity(MAX_HANDSHAKE_STDERR_LINES);
    drain_stderr_capped(&rx, &mut buf);
    assert_eq!(buf.len(), 50);
    assert_eq!(buf.front().map(String::as_str), Some("line-70"));
    assert_eq!(buf.back().map(String::as_str), Some("line-119"));
    Ok(())
}

#[cfg(windows)]
#[test]
fn test_job_object_lifecycle_and_kill_on_drop() -> TestResult {
    let job = create_kill_on_close_job()?;
    let mut child = Command::new("cmd.exe").args(["/c", "exit 0"]).spawn()?;
    assign_process_to_job(&job, &child)?;
    assert!(child.wait()?.success());

    let job_multi = create_kill_on_close_job()?;
    let start = Instant::now();
    let mut c1 = Command::new("ping")
        .args(["-n", "10", "127.0.0.1"])
        .spawn()?;
    let mut c2 = Command::new("ping")
        .args(["-n", "10", "127.0.0.1"])
        .spawn()?;
    assign_process_to_job(&job_multi, &c1)?;
    assign_process_to_job(&job_multi, &c2)?;
    drop(job_multi);
    let _ = (c1.wait()?, c2.wait()?);
    assert!(
        start.elapsed().as_secs() < 3,
        "Job Object did not kill processes swiftly on drop"
    );
    Ok(())
}

#[test]
fn test_supervisor_premature_exit_surfaces_stderr() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("premature_exit")?;
    let fake_py = dir.join(if cfg!(windows) {
        "fake_python.cmd"
    } else {
        "fake_python.sh"
    });
    let script = if cfg!(windows) {
        "@echo boom 1>&2\r\n@exit /b 2\r\n"
    } else {
        "#!/bin/sh\necho boom >&2\nexit 2\n"
    };
    fs::write(&fake_py, script)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&fake_py, fs::Permissions::from_mode(0o755))?;
    }
    let res = {
        let _log_guard = EnvVarGuard::set("FUSE_LOG_DIR", &dir);
        let _py_guard = EnvVarGuard::set("FUSED_PYTHON_PATH", &fake_py);
        Supervisor::start()
    };
    let _ = fs::remove_dir_all(&dir);
    match res {
        Err(SupervisorError::PrematureExit { status, stderr }) => {
            assert!(!status.success());
            assert!(
                stderr.contains("boom"),
                "expected 'boom' in stderr, got: {stderr:?}"
            );
        }
        Ok(_) => return Err("Expected Supervisor::start() to fail with PrematureExit".into()),
        Err(other) => return Err(format!("Expected PrematureExit, got: {other}").into()),
    }
    Ok(())
}

#[test]
fn test_supervisor_start_restart_and_drain_resilience() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(real_py) = require_python_interpreter()? else {
        return Ok(());
    };
    // Verify `import fused_engine` is available in this interpreter before running live engine boot.
    if !std::process::Command::new(&real_py)
        .args(["-c", "import fused_engine"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
    {
        if std::env::var("CI").as_deref() == Ok("true") {
            return Err("fused_engine missing in CI python".into());
        }
        return Ok(());
    }
    let dir = unique_temp_dir("live_supervisor")?;
    let res = (|| -> TestResult {
        let _log_guard = EnvVarGuard::set("FUSE_LOG_DIR", dir.join("logs"));
        let _data_guard = EnvVarGuard::set("FUSED_DATA_DIR", dir.join("data"));
        let state = AppState::default();
        let ep1 = state.restart_sidecar()?;
        assert!(
            ep1.port > 0
                && ep1.token.len() == 64
                && ep1.pid > 0
                && ep1.version == env!("CARGO_PKG_VERSION")
        );
        assert!(check_health(ep1.port));
        let ep2 = state.restart_sidecar()?;
        assert!(ep2.pid > 0 && ep2.pid != ep1.pid && check_health(ep2.port));
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_supervisor_survives_non_utf8_stdout_and_stderr() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(real_py) = require_python_interpreter()? else {
        return Ok(());
    };
    let dir = unique_temp_dir("non_utf8_pipes")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let ack_port = listener.local_addr()?.port();
    let py_script = dir.join("emit_non_utf8.py");
    let py_code = [
        "import json, os, socket, sys",
        "tok = os.environ['FUSED_TOKEN']",
        "sys.stdout.buffer.write(b'pre-stdout-\\xff\\xfe\\r\\n'); sys.stdout.buffer.flush()",
        "sys.stderr.buffer.write(f'pre-stderr-{tok}-'.encode() + b'\\x80\\xff\\r\\n'); sys.stderr.buffer.flush()",
        &format!("sys.stdout.buffer.write(('FUSED_READY ' + json.dumps(dict(port={ack_port}, pid=os.getpid(), version='0.1.0')) + '\\n').encode()); sys.stdout.buffer.flush()"),
        "blob = (b'post-\\xff\\xfe-' * 512 + b'\\n') * 64",
        "sys.stdout.buffer.write(blob); sys.stdout.buffer.flush()",
        "sys.stderr.buffer.write(blob); sys.stdout.buffer.flush()",
        &format!("s = socket.create_connection(('127.0.0.1', {ack_port}), timeout=5); s.sendall(b'ok'); s.recv(1); s.close()"),
    ]
    .join("\n");
    fs::write(&py_script, py_code)?;
    let fake_py = dir.join(if cfg!(windows) {
        "non_utf8_py.cmd"
    } else {
        "non_utf8_py.sh"
    });
    let wrapper = if cfg!(windows) {
        format!(
            "@echo off\r\n\"{}\" \"{}\"\r\n",
            real_py.display(),
            py_script.display()
        )
    } else {
        format!(
            "#!/bin/sh\nexec \"{}\" \"{}\"\n",
            real_py.display(),
            py_script.display()
        )
    };
    fs::write(&fake_py, wrapper)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&fake_py, fs::Permissions::from_mode(0o755))?;
    }

    let res = (|| -> TestResult {
        let _log_guard = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_guard = EnvVarGuard::set("FUSED_DATA_DIR", dir.join("data"));
        let _py_guard = EnvVarGuard::set("FUSED_PYTHON_PATH", &fake_py);
        let sup = Supervisor::start()?;
        let tok = sup.endpoint.token.clone();
        let (mut conn, _) = listener.accept()?;
        drop(listener);
        conn.set_read_timeout(Some(Duration::from_secs(5)))?;
        let mut ack = [0u8; 2];
        conn.read_exact(&mut ack)?;
        assert_eq!(&ack, b"ok");
        let _ = conn.write_all(b"x");
        drop(conn);
        drop(sup);

        let boot_log = fs::read_dir(&logs_dir)?
            .filter_map(Result::ok)
            .find(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("sidecar_boot.log.")
            })
            .ok_or("missing sidecar_boot.log.YYYY-MM-DD")?;
        let log_body = fs::read_to_string(boot_log.path())?;
        assert!(log_body.contains("pre-stderr-[REDACTED_TOKEN]-\u{FFFD}\u{FFFD}"));
        assert!(log_body.contains("post-\u{FFFD}\u{FFFD}-"));
        assert!(!log_body.contains(&tok));
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_build_diagnostics_bundle_timeout_degrades_gracefully_offline() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("bundle_timeout")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;
    fs::write(
        logs_dir.join("rust_panic.log"),
        "panic at C:\\Users\\StalledUser\\engine.rs\n",
    )?;

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let (done_tx, done_rx) = channel::<()>();
    let stall_server = std::thread::spawn(move || {
        if let Ok((stream, _)) = listener.accept() {
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
            drop(stream);
        }
    });

    let ep = EngineEndpoint {
        port,
        token: "deadbeef".to_string(),
        pid: 1234,
        base_url: format!("http://127.0.0.1:{port}/api/v1"),
        version: "0.1.0".to_string(),
    };
    let bundle_path = dir.join("out/timed_out.zip");
    let start = Instant::now();
    let res = build_diagnostics_bundle_with_timeout(
        &bundle_path,
        &logs_dir,
        Some(&ep),
        Duration::from_millis(200),
    );
    let elapsed = start.elapsed();
    let _ = done_tx.send(());
    let _ = TcpStream::connect(("127.0.0.1", port));
    let _ = stall_server.join();

    assert_eq!(res?, bundle_path);
    assert!(
        bundle_path.is_file(),
        "Timed-out snapshot must still write offline diagnostics .zip"
    );
    let entries = read_zip_entries(&bundle_path)?;
    let mf: serde_json::Value = serde_json::from_str(&entries["manifest.json"])?;
    assert_eq!(mf["engine_reachable"], serde_json::Value::Bool(false));
    assert_eq!(mf["engine_error"], "timed out");
    assert!(!entries.contains_key("engine_diagnostics_snapshot.json"));
    assert!(entries.contains_key("rust_panic.log"));
    assert!(!entries["rust_panic.log"].contains("StalledUser"));
    let _ = fs::remove_dir_all(&dir);
    assert!(
        elapsed >= Duration::from_millis(150) && elapsed < Duration::from_secs(5),
        "Expected bounded ~200ms timeout, took {elapsed:?}"
    );
    Ok(())
}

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
fn test_supervisor_propagates_trimmed_fuse_log_dir() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("log_dir_prop")?;
    let out_file = dir.join("captured_log_dir.txt");
    let custom_data_dir = dir.join("custom_data");
    let fake_py = dir.join(if cfg!(windows) {
        "capture_env.cmd"
    } else {
        "capture_env.sh"
    });
    let script = if cfg!(windows) {
        format!(
            "@echo off\r\n>\"{}\" echo(%FUSE_LOG_DIR%\r\n>>\"{}\" echo(%FUSED_DATA_DIR%\r\n>>\"{}\" echo(%FUSE_DEV_MODE%\r\necho boom 1>&2\r\nexit /b 2\r\n",
            out_file.display(),
            out_file.display(),
            out_file.display()
        )
    } else {
        format!(
            "#!/bin/sh\nprintf '%s\\n%s\\n%s\\n' \"$FUSE_LOG_DIR\" \"$FUSED_DATA_DIR\" \"$FUSE_DEV_MODE\" > \"{}\"\necho boom >&2\nexit 2\n",
            out_file.display()
        )
    };
    fs::write(&fake_py, script)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&fake_py, fs::Permissions::from_mode(0o755))?;
    }
    let _ws_guard = EnvVarGuard::set("FUSE_LOG_DIR", "   ");
    let _data_guard = EnvVarGuard::set("FUSED_DATA_DIR", &custom_data_dir);
    let expected_logs_dir = resolve_logs_dir();
    let res = {
        let _py_guard = EnvVarGuard::set("FUSED_PYTHON_PATH", &fake_py);
        Supervisor::start()
    };
    match res {
        Err(SupervisorError::PrematureExit { .. }) => {}
        Ok(_) => return Err("Expected PrematureExit".into()),
        Err(other) => return Err(format!("Expected PrematureExit, got: {other}").into()),
    }
    let captured = fs::read_to_string(&out_file)?;
    let mut lines = captured.lines().map(str::trim);
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(
        lines.next(),
        Some(expected_logs_dir.to_string_lossy().as_ref())
    );
    assert_eq!(
        lines.next(),
        Some(custom_data_dir.to_string_lossy().as_ref())
    );
    if cfg!(debug_assertions) {
        assert_eq!(lines.next(), Some("1"));
    }
    Ok(())
}

#[test]
fn test_watchdog_exponential_backoff_and_circuit_breaker() -> TestResult {
    // 1. Healthy probe resets consecutive_restarts; 5 consecutive restarts without recovery trips.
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

    // 2. Non-zero poll_interval applies exponential backoff AND still trips at 5 restarts.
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

    // 3. Stop signal during backoff exits immediately without waiting for the backoff window.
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
fn test_find_drop_in_webview2_dir_bounds_search_and_rejects_relative_or_unc_env() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("wv2_bounded")?;
    let parent_wv2 = dir.join("WebView2");
    let exe_dir = dir.join("nested").join("app");
    let exe_path = exe_dir.join("FUSE.exe");
    let env_wv2 = dir.join("airgapped_wv2");
    fs::create_dir_all(&parent_wv2)?;
    fs::create_dir_all(&exe_dir)?;
    fs::create_dir_all(&env_wv2)?;
    fs::write(parent_wv2.join("msedgewebview2.exe"), b"MZ")?;
    fs::write(env_wv2.join("msedgewebview2.exe"), b"MZ")?;
    fs::write(&exe_path, b"MZ")?;

    let res = (|| -> TestResult {
        {
            let _unset_env = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", "");
            // Parent ancestor WebView2/ must NEVER be picked up.
            assert_eq!(find_drop_in_webview2_dir(Some(&exe_path)), None);
        }

        // Relative FUSE_WEBVIEW2_DIR (even when valid relative to CWD) must be rejected.
        let orig_cwd = std::env::current_dir()?;
        std::env::set_current_dir(&dir)?;
        let rel_res = {
            let _rel_env = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", "airgapped_wv2");
            find_drop_in_webview2_dir(Some(&exe_path))
        };
        std::env::set_current_dir(orig_cwd)?;
        assert_eq!(rel_res, None);

        // UNC / double-slash prefixes must be rejected even if the underlying path exists.
        for unc_val in [
            r"\\server\share\WebView2".to_string(),
            "//server/share/WebView2".to_string(),
            r"\\?\UNC\server\share\WebView2".to_string(),
            format!("/{}", env_wv2.display()),
        ] {
            let _unc_env = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", &unc_val);
            assert_eq!(
                find_drop_in_webview2_dir(Some(&exe_path)),
                None,
                "Expected None for UNC FUSE_WEBVIEW2_DIR={unc_val}"
            );
        }

        // Local absolute FUSE_WEBVIEW2_DIR IS accepted when <exe_dir>/WebView2 is absent.
        {
            let _abs_env = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", &env_wv2);
            assert_eq!(
                find_drop_in_webview2_dir(Some(&exe_path)),
                Some(env_wv2.clone())
            );
        }

        // Executable's own directory WebView2/ takes precedence over FUSE_WEBVIEW2_DIR.
        let local_wv2 = exe_dir.join("WebView2");
        fs::create_dir_all(&local_wv2)?;
        fs::write(local_wv2.join("msedgewebview2.exe"), b"MZ")?;
        let _abs_env = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", &env_wv2);
        assert_eq!(find_drop_in_webview2_dir(Some(&exe_path)), Some(local_wv2));
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_record_startup_error_and_native_redaction_edge_cases() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("startup_err_and_scrub")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;

    record_startup_error(
        &logs_dir,
        "Failed to initialize FUSE engine",
        &r"boot failed at C:\Users\CanaryStartup\FUSE with E'Alice\'s Secret'",
    );
    let startup_log = fs::read_to_string(logs_dir.join("startup_error.log"))?;
    assert!(startup_log.contains("Failed to initialize FUSE engine"));
    assert!(startup_log.contains("epoch="));

    let zip_path = dir.join("startup_bundle.zip");
    build_diagnostics_bundle(&zip_path, &logs_dir, None)?;
    let entries = read_zip_entries(&zip_path)?;
    let bundled_err = entries
        .get("startup_error.log")
        .ok_or("missing startup_error.log in diagnostics bundle")?;
    assert!(!bundled_err.contains("CanaryStartup"));
    assert!(!bundled_err.contains("Alice"));
    assert!(bundled_err.contains("<REDACTED_USER>"));

    // SQL literals, truncated/multi-line quotes, contractions, multi-word Windows usernames, and Bearer preservation.
    for (raw, expected) in [
        (
            r"open 'C:\SecretDir\' next='BobSecret' nat=N'D:\NatDir\' esc=E'Alice\'s\\' Couldn't",
            "open '?' next='?' nat='?' esc='?' Couldn't",
        ),
        (
            "SQL $$DollarSecret$$ $tag$TagSecret$tag$ Bearer token Bearer SecTok123",
            "SQL '?' '?' Bearer token Bearer [REDACTED_TOKEN]",
        ),
        ("WHERE name = 'SecretTruncated", "WHERE name = '?'"),
        (
            "WHERE name = 'AliceSecret\nWHERE name = 'BobSecret'",
            "WHERE name = '?'\nWHERE name = '?'",
        ),
        (
            "WHERE name = 'AliceSecret\nINFO: don't fail",
            "WHERE name = '?'\nINFO: don't fail",
        ),
        ("WHERE bio = $$SecretDollarTruncated", "WHERE bio = '?'"),
        (
            r"C:\Users\Alice C:\Users\Bob\x.csv",
            r"C:\Users\<REDACTED_USER> C:\Users\<REDACTED_USER>\x.csv",
        ),
        (
            r"C:\Users\John Doe: denied",
            r"C:\Users\<REDACTED_USER>: denied",
        ),
        (
            r"C:\Users\<REDACTED_USER>ice\secret.csv",
            r"C:\Users\<REDACTED_USER>\secret.csv",
        ),
        (
            r#"{"p":"C:\\Users\\John Doe"}"#,
            r#"{"p":"C:\\Users\\<REDACTED_USER>"}"#,
        ),
    ] {
        assert_eq!(scrub_sensitive_text(raw, None), expected, "input={raw:?}");
    }
    {
        let _up_g = EnvVarGuard::set("USERPROFILE", r"C:\Users\al");
        let _un_g = EnvVarGuard::set("USERNAME", "al");
        let _hm_g = EnvVarGuard::set("HOME", "/home/al_home");
        assert_eq!(
            scrub_sensitive_text(
                r"C:\Users\al_admin\secret.csv /Users/al: denied /home/al_home/x",
                None
            ),
            r"C:\Users\<REDACTED_USER>\secret.csv /Users/<REDACTED_USER>: denied <REDACTED_USER_HOME>/x"
        );
        assert_eq!(
            scrub_sensitive_text("/Users/alice/secret.csv", None),
            "/Users/alice/secret.csv"
        );
        assert_eq!(scrub_sensitive_text("", None), "");
    }
    {
        let _utf8_home = EnvVarGuard::set("HOME", "é/home");
        assert_eq!(scrub_sensitive_text("é/home_extra", None), "é/home_extra");
        assert_eq!(
            scrub_sensitive_text("é/home/file", None),
            "<REDACTED_USER_HOME>/file"
        );
    }
    let scrubbed_json = scrub_json_log_line(
        r#"{"timestamp":"2026-11-14T00:00:00Z","message":"ok","secret_extra":"drop_me"}"#,
        None,
    );
    assert!(scrubbed_json.contains("\"timestamp\":\"2026-11-14T00:00:00Z\""));
    assert!(scrubbed_json.contains("\"message\":\"ok\""));
    assert!(!scrubbed_json.contains("secret_extra"));
    assert!(!scrubbed_json.contains("drop_me"));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn test_scrub_context_env_bounds_and_webview2_arg_preservation() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    {
        let _up_short = EnvVarGuard::set("USERPROFILE", "C:");
        let _hm_short = EnvVarGuard::set("HOME", "/ab");
        let _un_short = EnvVarGuard::set("USERNAME", "A");
        let _u_short = EnvVarGuard::set("USER", "a");
        let unchanged = r"C:\ok /ab/f /Users/A/f";
        assert_eq!(scrub_sensitive_text(unchanged, None), unchanged);
    }
    {
        let _up_min = EnvVarGuard::set("USERPROFILE", r"C:\X");
        let _hm_win = EnvVarGuard::set("HOME", r"D:\hm");
        let _un_mix = EnvVarGuard::set("USERNAME", "AliceTwo");
        let _u_dup = EnvVarGuard::set("USER", "alicetwo");
        let out = scrub_sensitive_text(
            r"C:\X\file.csv D:/hm/note.txt /Users/alicetwo/doc.txt",
            None,
        );
        assert!(
            !out.contains(r"C:\X")
                && out.contains("<REDACTED_USER>")
                && out.ends_with(
                    r"\file.csv <REDACTED_USER_HOME>/note.txt /Users/<REDACTED_USER>/doc.txt"
                ),
            "unexpected scrubbed output: {out}"
        );
    }
    let wv2_tmp = unique_temp_dir("wv2_keep")?;
    {
        let _wv2_data = EnvVarGuard::set("WEBVIEW2_USER_DATA_FOLDER", &wv2_tmp);
        let _wv2_args = EnvVarGuard::set(
            "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS",
            "--custom --disable-background-networking",
        );
        let _wv2_dir = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", "");
        fuse_desktop_lib::configure_webview2_env();
        assert_eq!(
            std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS")?,
            "--custom --disable-background-networking"
        );
    }
    let _ = fs::remove_dir_all(&wv2_tmp);
    Ok(())
}

#[test]
fn test_diagnostics_bundle_plain_text_and_http_error_snapshots() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("snap_variants")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;

    let ok_listener = TcpListener::bind("127.0.0.1:0")?;
    let ok_port = ok_listener.local_addr()?.port();
    let ok_srv = std::thread::spawn(move || {
        if let Ok((mut s, _)) = ok_listener.accept() {
            let _ = s.read(&mut [0u8; 1024]);
            let body = "plain text C:/Users/PlainCanary/file.csv";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });
    let ep_plain = EngineEndpoint {
        port: ok_port,
        token: "tok123".to_string(),
        pid: 1,
        base_url: format!("http://127.0.0.1:{ok_port}/api/v1"),
        version: "0.1.0".to_string(),
    };
    let plain_zip = dir.join("plain_snap.zip");
    build_diagnostics_bundle(&plain_zip, &logs_dir, Some(&ep_plain))?;
    let _ = ok_srv.join();
    let plain_entries = read_zip_entries(&plain_zip)?;
    assert!(!plain_entries["engine_diagnostics_snapshot.json"].contains("PlainCanary"));

    let err_listener = TcpListener::bind("127.0.0.1:0")?;
    let err_port = err_listener.local_addr()?.port();
    let err_srv = std::thread::spawn(move || {
        if let Ok((mut s, _)) = err_listener.accept() {
            let _ = s.read(&mut [0u8; 1024]);
            let _ = s.write_all(
                b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nboom",
            );
        }
    });
    let ep_err = EngineEndpoint {
        port: err_port,
        token: "tok500".to_string(),
        pid: 2,
        base_url: format!("http://127.0.0.1:{err_port}/api/v1"),
        version: "0.1.0".to_string(),
    };
    let err_zip = dir.join("err_snap.zip");
    build_diagnostics_bundle(&err_zip, &logs_dir, Some(&ep_err))?;
    let _ = err_srv.join();
    let err_entries = read_zip_entries(&err_zip)?;
    let err_mf: serde_json::Value = serde_json::from_str(&err_entries["manifest.json"])?;
    assert_eq!(err_mf["engine_reachable"], serde_json::Value::Bool(false));
    assert!(err_mf["engine_error"].is_string());
    assert!(!err_entries.contains_key("engine_diagnostics_snapshot.json"));

    let _ = fs::remove_dir_all(&dir);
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

    // 1. Live busy sidecar recovers before live_hang_timeout -> 0 restarts.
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

    // 2. Live sidecar crashes mid-window -> immediate restart without waiting 10s.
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

    // 3. Permanently hung live sidecar eventually restarts after live_hang_timeout.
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

fn handle_mock_jobs_request(
    req: &str,
    expected_token: &str,
    job_active: &AtomicBool,
    cancel_hits: &Mutex<u32>,
) -> (&'static str, String) {
    if !req.contains(&format!("Bearer {expected_token}")) {
        return ("HTTP/1.1 401 Unauthorized", "{}".to_string());
    }
    if req.starts_with("POST /api/v1/jobs/job_active_1/cancel") {
        if let Ok(mut c) = cancel_hits.lock() {
            *c += 1;
        }
        job_active.store(false, Ordering::Release);
        return (
            "HTTP/1.1 200 OK",
            r#"{"job_id":"job_active_1","status":"cancelled","message":"ok","cancelled":true}"#
                .to_string(),
        );
    }
    if req.starts_with("GET /api/v1/jobs?status=running") && job_active.load(Ordering::Acquire) {
        return (
            "HTTP/1.1 200 OK",
            r#"{"rows":[{"id":"job_active_1","kind":"score_full","status":"running"}],"total":1,"offset":0,"limit":50}"#.to_string(),
        );
    }
    (
        "HTTP/1.1 200 OK",
        r#"{"rows":[],"total":0,"offset":0,"limit":50}"#.to_string(),
    )
}

#[test]
fn test_close_guard_active_job_confirmation_and_cancel_drain() -> TestResult {
    assert_eq!(
        evaluate_close_guard(None, |_| unreachable!(), Duration::from_millis(200)),
        CloseGuardOutcome::AllowClose
    );

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let token = "closeguardtoken123".to_string();
    let job_active = Arc::new(AtomicBool::new(true));
    let cancel_hits = Arc::new(Mutex::new(0u32));
    let shutdown_srv = Arc::new(AtomicBool::new(false));

    let srv_active = Arc::clone(&job_active);
    let srv_cancels = Arc::clone(&cancel_hits);
    let srv_stop = Arc::clone(&shutdown_srv);
    let srv_token = token.clone();
    let srv = std::thread::spawn(move || {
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
            let (status_line, body) =
                handle_mock_jobs_request(&req, &srv_token, &srv_active, &srv_cancels);
            let resp = format!(
                "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    let ep = EngineEndpoint {
        port,
        token,
        pid: 1234,
        base_url: format!("http://127.0.0.1:{port}/api/v1"),
        version: "0.2.0".to_string(),
    };

    let active = fetch_active_jobs(&ep, Duration::from_secs(1));
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].id, "job_active_1");
    assert_eq!(active[0].kind, "score_full");

    // 1. User chooses "Keep Running" -> KeepOpen, job not cancelled.
    let keep = evaluate_close_guard(
        Some(&ep),
        |jobs| {
            assert_eq!(jobs.len(), 1);
            false
        },
        Duration::from_millis(500),
    );
    assert_eq!(keep, CloseGuardOutcome::KeepOpen);
    assert!(job_active.load(Ordering::Acquire));
    assert_eq!(*cancel_hits.lock().map_err(|_| "poisoned")?, 0);

    // 2. User chooses "Cancel Job & Exit" -> cancels, drains, AllowClose.
    let close = evaluate_close_guard(
        Some(&ep),
        |jobs| {
            assert_eq!(jobs.len(), 1);
            true
        },
        Duration::from_secs(1),
    );
    assert_eq!(close, CloseGuardOutcome::AllowClose);
    assert!(!job_active.load(Ordering::Acquire));
    assert_eq!(*cancel_hits.lock().map_err(|_| "poisoned")?, 1);

    // 3. No active jobs -> AllowClose without invoking confirmation callback.
    let idle = evaluate_close_guard(
        Some(&ep),
        |_| panic!("confirm_cancel must not run when no jobs are active"),
        Duration::from_millis(200),
    );
    assert_eq!(idle, CloseGuardOutcome::AllowClose);

    shutdown_srv.store(true, Ordering::Release);
    let _ = TcpStream::connect(("127.0.0.1", port));
    let _ = srv.join();
    Ok(())
}

fn handle_dedup_drain_request(
    req: &str,
    cancelled: &AtomicBool,
    polls_until_clear: &AtomicUsize,
    cancel_order: &Mutex<Vec<String>>,
) -> (&'static str, String) {
    if let Some(rest) = req.strip_prefix("POST /api/v1/jobs/") {
        if let Some(id) = rest.split('/').next() {
            if let Ok(mut order) = cancel_order.lock() {
                order.push(id.to_string());
            }
        }
        cancelled.store(true, Ordering::Release);
        return (
            "HTTP/1.1 200 OK",
            r#"{"status":"cancelled","cancelled":true}"#.to_string(),
        );
    }
    let still_active = if cancelled.load(Ordering::Acquire) {
        let prev = polls_until_clear.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
            Some(v.saturating_sub(1))
        });
        matches!(prev, Ok(v) if v > 1)
    } else {
        true
    };
    if !still_active {
        return (
            "HTTP/1.1 200 OK",
            r#"{"rows":[],"total":0,"offset":0,"limit":50}"#.to_string(),
        );
    }
    if req.starts_with("GET /api/v1/jobs?status=running") {
        return (
            "HTTP/1.1 200 OK",
            r#"{"rows":[{"id":"j_run","kind":"score_full","status":"running"}],"total":1,"offset":0,"limit":50}"#.to_string(),
        );
    }
    if req.starts_with("GET /api/v1/jobs?status=queued") {
        return (
            "HTTP/1.1 200 OK",
            r#"{"rows":[{"id":"j_run","kind":"score_full","status":"running"},{"id":"j_q","kind":"train_em","status":"queued"}],"total":2,"offset":0,"limit":50}"#.to_string(),
        );
    }
    (
        "HTTP/1.1 200 OK",
        r#"{"rows":[],"total":0,"offset":0,"limit":50}"#.to_string(),
    )
}

#[test]
fn test_fetch_active_jobs_deduplicates_and_cancel_waits_for_drain() -> TestResult {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let cancelled = Arc::new(AtomicBool::new(false));
    let polls_until_clear = Arc::new(AtomicUsize::new(2));
    let cancel_order = Arc::new(Mutex::new(Vec::<String>::new()));
    let stop_srv = Arc::new(AtomicBool::new(false));

    let s_cancelled = Arc::clone(&cancelled);
    let s_polls = Arc::clone(&polls_until_clear);
    let s_order = Arc::clone(&cancel_order);
    let s_stop = Arc::clone(&stop_srv);
    let srv = std::thread::spawn(move || {
        while !s_stop.load(Ordering::Acquire) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if s_stop.load(Ordering::Acquire) {
                break;
            }
            let mut buf = [0u8; 2048];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let (status_line, body) =
                handle_dedup_drain_request(&req, &s_cancelled, &s_polls, &s_order);
            let resp = format!(
                "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    let ep = EngineEndpoint {
        port,
        token: "dedupdrain".to_string(),
        pid: 99,
        base_url: format!("http://127.0.0.1:{port}/api/v1"),
        version: "0.2.0".to_string(),
    };

    let active: Vec<ActiveJobSummary> = fetch_active_jobs(&ep, Duration::from_secs(1));
    assert_eq!(
        active.len(),
        2,
        "must combine running+queued without duplicating j_run"
    );
    assert_eq!(active[0].id, "j_run");
    assert_eq!(active[1].id, "j_q");

    let drained = cancel_and_drain_jobs(&ep, &active, Duration::from_secs(2));
    assert!(
        drained,
        "cancel_and_drain_jobs must poll until drain_timeout when jobs clear asynchronously"
    );
    let order = cancel_order.lock().map_err(|_| "poisoned")?.clone();
    assert_eq!(order, vec!["j_q".to_string(), "j_run".to_string()]);

    stop_srv.store(true, Ordering::Release);
    let _ = TcpStream::connect(("127.0.0.1", port));
    let _ = srv.join();
    Ok(())
}

#[test]
fn test_cancel_and_drain_jobs_polls_past_transient_http_errors() -> TestResult {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let get_hits = Arc::new(AtomicUsize::new(0));
    let always_fail = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::new(AtomicBool::new(false));

    let s_hits = Arc::clone(&get_hits);
    let s_fail = Arc::clone(&always_fail);
    let s_stop = Arc::clone(&stop_srv);
    let srv = std::thread::spawn(move || {
        while !s_stop.load(Ordering::Acquire) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if s_stop.load(Ordering::Acquire) {
                break;
            }
            let mut buf = [0u8; 2048];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let (status_line, body) = if req.starts_with("POST ") {
                ("HTTP/1.1 200 OK", r#"{"cancelled":true}"#)
            } else {
                let hit = s_hits.fetch_add(1, Ordering::AcqRel);
                if s_fail.load(Ordering::Acquire) || hit < 2 {
                    ("HTTP/1.1 503 Service Unavailable", r#"{"title":"busy"}"#)
                } else {
                    (
                        "HTTP/1.1 200 OK",
                        r#"{"rows":[],"total":0,"offset":0,"limit":50}"#,
                    )
                }
            };
            let resp = format!(
                "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    let ep = EngineEndpoint {
        port,
        token: "stall_drain_tok".to_string(),
        pid: 77,
        base_url: format!("http://127.0.0.1:{port}/api/v1"),
        version: env!("CARGO_PKG_VERSION").to_string(),
    };
    let jobs = vec![ActiveJobSummary {
        id: "j_stall".to_string(),
        kind: "score_full".to_string(),
        status: "running".to_string(),
    }];

    // First 2 GETs return 503 (`None`), followed by 200 OK empty (`Some([])`).
    assert!(try_fetch_active_jobs(&ep, Duration::from_millis(200)).is_none());
    get_hits.store(0, Ordering::Release);
    assert!(cancel_and_drain_jobs(&ep, &jobs, Duration::from_secs(2)));
    assert!(
        get_hits.load(Ordering::Acquire) >= 4,
        "must keep polling past transient 503 errors until both running+queued succeed empty"
    );

    // Persistent 503 errors until drain_timeout must return false (never falsely report drained).
    always_fail.store(true, Ordering::Release);
    assert!(!cancel_and_drain_jobs(
        &ep,
        &jobs,
        Duration::from_millis(220)
    ));

    stop_srv.store(true, Ordering::Release);
    let _ = TcpStream::connect(("127.0.0.1", port));
    let _ = srv.join();
    Ok(())
}

#[test]
fn test_supervisor_drop_waits_for_slow_graceful_shutdown() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(real_py) = require_python_interpreter()? else {
        return Ok(());
    };
    let dir = unique_temp_dir("slow_graceful_drop")?;
    let logs_dir = dir.join("logs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&data_dir)?;
    let sentinel = dir.join("graceful_exit_ok.txt");
    let py_script = dir.join("slow_shutdown_sidecar.py");
    let script_src = [
        "import http.server, json, os, pathlib, socketserver, sys, threading, time".to_string(),
        format!("SENTINEL = pathlib.Path(r'{}')", sentinel.display()),
        "class H(http.server.BaseHTTPRequestHandler):".to_string(),
        "    def log_message(self, *a): pass".to_string(),
        "    def do_POST(self):".to_string(),
        "        self.send_response(200); self.end_headers()".to_string(),
        "        def _slow_exit():".to_string(),
        "            time.sleep(1.3)".to_string(),
        "            SENTINEL.write_text('ok', encoding='utf-8')".to_string(),
        "            srv.shutdown()".to_string(),
        "        threading.Thread(target=_slow_exit, daemon=True).start()".to_string(),
        "    def do_GET(self):".to_string(),
        "        self.send_response(200); self.end_headers(); self.wfile.write(b'{\"status\":\"ok\"}')".to_string(),
        "srv = socketserver.TCPServer(('127.0.0.1', 0), H)".to_string(),
        "port = srv.server_address[1]".to_string(),
        "sys.stdout.write('FUSED_READY ' + json.dumps({'port': port, 'pid': os.getpid(), 'version': '0.2.0'}) + '\\n')".to_string(),
        "sys.stdout.flush()".to_string(),
        "srv.serve_forever()".to_string(),
    ]
    .join("\n");
    fs::write(&py_script, script_src)?;
    let wrapper = dir.join(if cfg!(windows) {
        "slow_sidecar.cmd"
    } else {
        "slow_sidecar.sh"
    });
    let wrapper_body = if cfg!(windows) {
        format!(
            "@echo off\r\n\"{}\" \"{}\"\r\n",
            real_py.display(),
            py_script.display()
        )
    } else {
        format!(
            "#!/bin/sh\nexec \"{}\" \"{}\"\n",
            real_py.display(),
            py_script.display()
        )
    };
    fs::write(&wrapper, wrapper_body)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755))?;
    }

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &wrapper);
        let mut sup = Supervisor::start()?;
        assert!(sup.is_child_alive(), "Running sidecar must report alive");
        drop(sup);
        assert!(
            sentinel.is_file(),
            "Supervisor::drop must wait >1.3s (3s cap) for graceful shutdown before kill"
        );
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_supervisor_drop_skips_http_shutdown_when_child_already_exited() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("exited_child_drop")?;
    let logs_dir = dir.join("logs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&data_dir)?;

    let canary_listener = TcpListener::bind("127.0.0.1:0")?;
    canary_listener.set_nonblocking(true)?;
    let canary_port = canary_listener.local_addr()?.port();

    let fast_exit = dir.join(if cfg!(windows) {
        "fast_exit.cmd"
    } else {
        "fast_exit.sh"
    });
    let script = if cfg!(windows) {
        format!(
            "@echo off\r\necho FUSED_READY {{\"port\": {canary_port}, \"pid\": 1234}}\r\nexit /b 0\r\n"
        )
    } else {
        format!(
            "#!/bin/sh\necho 'FUSED_READY {{\"port\": {canary_port}, \"pid\": 1234}}'\nexit 0\n"
        )
    };
    fs::write(&fast_exit, script)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&fast_exit, fs::Permissions::from_mode(0o755))?;
    }

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &fast_exit);
        let mut sup = Supervisor::start()?;
        let deadline = Instant::now() + Duration::from_secs(2);
        while sup.is_child_alive() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            !sup.is_child_alive(),
            "fast_exit sidecar should have exited"
        );
        drop(sup);
        assert!(
            canary_listener.accept().is_err(),
            "Supervisor::drop must not POST bearer token to port after child exited"
        );
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_f020_await_handshake_aborts_promptly_when_shutting_down() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(real_py) = require_python_interpreter()? else {
        return Ok(());
    };
    let dir = unique_temp_dir("f020_shutdown_handshake")?;
    let logs_dir = dir.join("logs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&data_dir)?;

    let hang_script = dir.join(if cfg!(windows) {
        "hang_boot.cmd"
    } else {
        "hang_boot.sh"
    });
    let body = if cfg!(windows) {
        format!(
            "@echo off\r\n\"{}\" -c \"import time; time.sleep(15)\"\r\n",
            real_py.display()
        )
    } else {
        format!(
            "#!/bin/sh\nexec \"{}\" -c \"import time; time.sleep(15)\"\n",
            real_py.display()
        )
    };
    fs::write(&hang_script, body)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&hang_script, fs::Permissions::from_mode(0o755))?;
    }

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &hang_script);

        let shutting_down = Arc::new(AtomicBool::new(false));
        let flag_bg = Arc::clone(&shutting_down);
        let flip = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            flag_bg.store(true, Ordering::SeqCst);
        });
        let started = Instant::now();
        let err = Supervisor::start_with_timeout_and_shutdown(
            Duration::from_secs(10),
            Some(&shutting_down),
        )
        .err()
        .ok_or("expected ShuttingDown error")?;
        let elapsed = started.elapsed();
        let _ = flip.join();
        assert!(
            matches!(err, SupervisorError::ShuttingDown),
            "expected SupervisorError::ShuttingDown, got: {err:?}"
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "await_handshake must abort promptly on shutdown, took {elapsed:?}"
        );
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_f050_try_fetch_active_jobs_queries_concurrently_with_high_limit() -> TestResult {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let stop_srv = Arc::new(AtomicBool::new(false));
    let seen_limit_1000 = Arc::new(AtomicBool::new(false));
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_concurrent = Arc::new(AtomicUsize::new(0));

    let s_stop = Arc::clone(&stop_srv);
    let s_limit = Arc::clone(&seen_limit_1000);
    let s_flight = Arc::clone(&in_flight);
    let s_max = Arc::clone(&max_concurrent);
    let srv = std::thread::spawn(move || {
        while !s_stop.load(Ordering::Acquire) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if s_stop.load(Ordering::Acquire) {
                break;
            }
            let c_limit = Arc::clone(&s_limit);
            let c_flight = Arc::clone(&s_flight);
            let c_max = Arc::clone(&s_max);
            std::thread::spawn(move || {
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                if req.contains("limit=1000") {
                    c_limit.store(true, Ordering::Release);
                }
                let cur = c_flight.fetch_add(1, Ordering::AcqRel) + 1;
                let _ = c_max.fetch_max(cur, Ordering::AcqRel);
                std::thread::sleep(Duration::from_millis(80));
                c_flight.fetch_sub(1, Ordering::AcqRel);
                let body = if req.starts_with("GET /api/v1/jobs?status=running") {
                    r#"{"rows":[{"id":"j_r","kind":"predict","status":"running"}],"total":1}"#
                } else {
                    r#"{"rows":[{"id":"j_q","kind":"cluster","status":"queued"}],"total":1}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            });
        }
    });

    let ep = EngineEndpoint {
        port,
        token: "f050_tok".to_string(),
        pid: 42,
        base_url: format!("http://127.0.0.1:{port}/api/v1"),
        version: env!("CARGO_PKG_VERSION").to_string(),
    };
    let jobs = try_fetch_active_jobs(&ep, Duration::from_secs(2)).ok_or("expected Some(jobs)")?;
    assert_eq!(jobs.len(), 2);
    assert!(
        seen_limit_1000.load(Ordering::Acquire),
        "must request limit=1000 instead of truncating at 50"
    );
    assert!(
        max_concurrent.load(Ordering::Acquire) >= 2,
        "running and queued queries must execute concurrently"
    );

    stop_srv.store(true, Ordering::Release);
    let _ = TcpStream::connect(("127.0.0.1", port));
    let _ = srv.join();
    Ok(())
}

fn spawn_single_job_mock_server(
    job_id: &'static str,
    kind: &'static str,
    stop_srv: &Arc<AtomicBool>,
    cancels: &Arc<AtomicUsize>,
) -> Result<(u16, std::thread::JoinHandle<()>), std::io::Error> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let s_stop = Arc::clone(stop_srv);
    let s_canc = Arc::clone(cancels);
    let active = Arc::new(AtomicBool::new(true));
    let cancel_prefix = format!("POST /api/v1/jobs/{job_id}/cancel");
    let running_body =
        format!(r#"{{"rows":[{{"id":"{job_id}","kind":"{kind}","status":"running"}}],"total":1}}"#);
    let handle = std::thread::spawn(move || {
        while !s_stop.load(Ordering::Acquire) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if s_stop.load(Ordering::Acquire) {
                break;
            }
            let mut buf = [0u8; 2048];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let body: &str = if req.starts_with(&cancel_prefix) {
                s_canc.fetch_add(1, Ordering::AcqRel);
                active.store(false, Ordering::Release);
                r#"{"cancelled":true}"#
            } else if req.starts_with("POST ") {
                s_canc.fetch_add(1, Ordering::AcqRel);
                r#"{"cancelled":true}"#
            } else if req.starts_with("GET /api/v1/jobs?status=running")
                && active.load(Ordering::Acquire)
            {
                &running_body
            } else {
                r#"{"rows":[],"total":0}"#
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
fn test_f068_close_guard_rereads_endpoint_after_dialog_restart() -> TestResult {
    let stop_srv = Arc::new(AtomicBool::new(false));
    let old_cancels = Arc::new(AtomicUsize::new(0));
    let new_cancels = Arc::new(AtomicUsize::new(0));
    let (old_port, old_srv) =
        spawn_single_job_mock_server("j_old", "predict", &stop_srv, &old_cancels)?;
    let (new_port, new_srv) =
        spawn_single_job_mock_server("j_new", "cluster", &stop_srv, &new_cancels)?;

    let current_ep = Arc::new(Mutex::new(Some(EngineEndpoint {
        port: old_port,
        token: "old_tok".to_string(),
        pid: 100,
        base_url: format!("http://127.0.0.1:{old_port}/api/v1"),
        version: env!("CARGO_PKG_VERSION").to_string(),
    })));
    let ep_for_dialog = Arc::clone(&current_ep);
    let outcome = evaluate_close_guard_with_provider(
        || current_ep.lock().ok().and_then(|g| g.clone()),
        move |jobs| {
            assert_eq!(jobs.len(), 1);
            assert_eq!(jobs[0].id, "j_old");
            if let Ok(mut g) = ep_for_dialog.lock() {
                *g = Some(EngineEndpoint {
                    port: new_port,
                    token: "new_tok".to_string(),
                    pid: 200,
                    base_url: format!("http://127.0.0.1:{new_port}/api/v1"),
                    version: env!("CARGO_PKG_VERSION").to_string(),
                });
            }
            true
        },
        Duration::from_secs(2),
    );
    assert_eq!(outcome, CloseGuardOutcome::AllowClose);
    assert_eq!(
        old_cancels.load(Ordering::Acquire),
        0,
        "must not cancel against stale pre-dialog endpoint"
    );
    assert_eq!(
        new_cancels.load(Ordering::Acquire),
        1,
        "must re-read live endpoint and cancel active job on restarted sidecar"
    );

    stop_srv.store(true, Ordering::Release);
    let _ = TcpStream::connect(("127.0.0.1", old_port));
    let _ = TcpStream::connect(("127.0.0.1", new_port));
    let _ = old_srv.join();
    let _ = new_srv.join();
    Ok(())
}
