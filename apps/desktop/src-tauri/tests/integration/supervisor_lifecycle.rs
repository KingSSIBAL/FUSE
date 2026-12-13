//! Integration tests for sidecar supervisor lifecycle: token generation, handshake parsing,
//! stderr capping, Windows Job Object teardown, non-UTF-8 pipes, and environment propagation.

use crate::common::{
    require_python_interpreter, require_real_sidecar_python, unique_temp_dir,
    write_platform_script, write_python_wrapper, EnvVarGuard, MockHttpServer, TestResult, ENV_LOCK,
};
use fuse_desktop_lib::resolve_logs_dir;
#[cfg(windows)]
use fuse_desktop_lib::supervisor::{assign_process_to_job, create_kill_on_close_job};
use fuse_desktop_lib::supervisor::{
    check_health, drain_stderr_capped, generate_secret_token, parse_handshake_line, AppState,
    Supervisor, SupervisorError, MAX_HANDSHAKE_STDERR_LINES,
};
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::io::{Read, Write};
#[cfg(windows)]
use std::process::Command;
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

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
        "",
        "   ",
        "\t\r\n",
        "FUSED_READY",
        "FUSED_READY ",
        "FUSED_READY {}",
        "FUSED_READY null",
        "FUSED_READY true",
        "FUSED_READY 12345",
        "FUSED_READY \"hello\"",
        "FUSED_READY [1, 2, 3]",
        "FUSED_READY {\"port\": \"not_a_number\", \"pid\": 123}",
        "FUSED_READY {\"port\": 99999999, \"pid\": 123}",
        "FUSED_READY {\"port\": -1, \"pid\": 123}",
        "FUSED_READY {\"port\": 8000, \"pid\": -5}",
        "FUSED_READY {\"port\": 8000.5, \"pid\": 123}",
        "FUSED_READY {\"port\": 8000}",
        "FUSED_READY {\"pid\": 123}",
        "FUSED_READY {unquoted_key: 123}",
        "FUSED_READY {\"port\": 8000, \"pid\": 123, \"unexpected\": [true, null, {\"nested\": 42}]}",
        "INFO: FUSED_READY {\"port\": 8000, \"pid\": 123}",
        "DEBUG: [engine] FUSED_READY {\"port\": 8000, \"pid\": 123}",
    ] {
        let result = parse_handshake_line(input);
        if input.trim().starts_with("FUSED_READY") {
            let parsed = result.ok_or("Expected Some for FUSED_READY prefix")?;
            if input.contains("\"unexpected\"") {
                let payload = parsed?;
                assert_eq!(
                    (payload.port, payload.pid, payload.version.as_str()),
                    (8000, 123, pkg_ver)
                );
            } else {
                assert!(
                    parsed.is_err(),
                    "Malformed FUSED_READY input should fail: {input}"
                );
            }
        } else {
            assert!(
                result.is_none(),
                "Non-FUSED_READY lines should return None: {input}"
            );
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
    let fake_py = write_platform_script(
        &dir,
        "fake_python",
        "@echo boom 1>&2\r\n@exit /b 2\r\n",
        "#!/bin/sh\necho boom >&2\nexit 2\n",
    )?;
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
    if require_real_sidecar_python()?.is_none() {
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
    let (ack_tx, ack_rx) = channel::<[u8; 2]>();
    let ack_srv = MockHttpServer::spawn_stream(move |mut conn, _stop| {
        let _ = conn.set_read_timeout(Some(Duration::from_secs(5)));
        let mut ack = [0u8; 2];
        if conn.read_exact(&mut ack).is_ok() {
            let _ = ack_tx.send(ack);
            let _ = conn.write_all(b"x");
        }
    })?;
    let ack_port = ack_srv.port();
    let py_script = dir.join("emit_non_utf8.py");
    let py_code = [
        "import json, os, socket, sys",
        "tok = os.environ['FUSED_TOKEN']",
        "sys.stdout.buffer.write(b'pre-stdout-\\xff\\xfe\\r\\n'); sys.stdout.buffer.flush()",
        "sys.stderr.buffer.write(f'pre-stderr-{tok}-'.encode() + b'\\x80\\xff\\r\\n'); sys.stderr.buffer.flush()",
        &format!("sys.stdout.buffer.write(('FUSED_READY ' + json.dumps(dict(port={ack_port}, pid=os.getpid(), version='0.1.0')) + '\\n').encode()); sys.stdout.buffer.flush()"),
        "blob = (b'post-\\xff\\xfe-' * 512 + b'\\n') * 64",
        "sys.stdout.buffer.write(blob); sys.stdout.buffer.flush()",
        "sys.stderr.buffer.write(blob); sys.stderr.buffer.flush()",
        &format!("s = socket.create_connection(('127.0.0.1', {ack_port}), timeout=5); s.sendall(b'ok'); s.recv(1); s.close()"),
    ]
    .join("\n");
    fs::write(&py_script, py_code)?;
    let fake_py = write_python_wrapper(&dir, &real_py, "non_utf8_py", &py_script)?;

    let res = (|| -> TestResult {
        let _log_guard = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_guard = EnvVarGuard::set("FUSED_DATA_DIR", dir.join("data"));
        let _py_guard = EnvVarGuard::set("FUSED_PYTHON_PATH", &fake_py);
        let sup = Supervisor::start()?;
        let tok = sup.endpoint.token.clone();
        let ack = ack_rx.recv_timeout(Duration::from_secs(5))?;
        assert_eq!(&ack, b"ok");
        drop(ack_srv);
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
fn test_supervisor_propagates_trimmed_fuse_log_dir() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("log_dir_prop")?;
    let out_file = dir.join("captured_log_dir.txt");
    let custom_data_dir = dir.join("custom_data");
    let fake_py = write_platform_script(
        &dir,
        "capture_env",
        &format!(
            "@echo off\r\n>\"{}\" echo(%FUSE_LOG_DIR%\r\n>>\"{}\" echo(%FUSED_DATA_DIR%\r\n>>\"{}\" echo(%FUSE_DEV_MODE%\r\necho boom 1>&2\r\nexit /b 2\r\n",
            out_file.display(),
            out_file.display(),
            out_file.display()
        ),
        &format!(
            "#!/bin/sh\nprintf '%s\\n%s\\n%s\\n' \"$FUSE_LOG_DIR\" \"$FUSED_DATA_DIR\" \"$FUSE_DEV_MODE\" > \"{}\"\necho boom >&2\nexit 2\n",
            out_file.display()
        ),
    )?;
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
fn test_supervisor_rejects_pre_shutdown_and_missing_python_binary() -> TestResult {
    use std::sync::atomic::AtomicBool;

    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("sup_spawn_errors")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;

    let res: TestResult = {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let shutting_down = AtomicBool::new(true);
        let pre_shut = Supervisor::start_with_timeout_and_shutdown(
            Duration::from_secs(1),
            Some(&shutting_down),
        );
        assert!(matches!(pre_shut, Err(SupervisorError::ShuttingDown)));

        let bad_bin = dir.join("not_an_executable.txt");
        fs::write(&bad_bin, b"not a valid win32 executable")?;
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &bad_bin);
        let spawn_err = Supervisor::start_with_timeout(Duration::from_secs(1));
        assert!(matches!(spawn_err, Err(SupervisorError::Spawn { .. })));

        // AppState::restart_sidecar rejects when shutting_down is set.
        let state = AppState::default();
        state
            .shutting_down
            .store(true, std::sync::atomic::Ordering::Release);
        let restart_err = state.restart_sidecar();
        assert!(matches!(restart_err, Err(SupervisorError::ShuttingDown)));
        Ok(())
    };
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_supervisor_enforces_pythondontwritebytecode_env() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("py_no_bytecode")?;
    let out_file = dir.join("captured_bytecode.txt");
    let fake_py = write_platform_script(
        &dir,
        "capture_bytecode",
        &format!(
            "@echo off\r\n>\"{}\" echo(%PYTHONDONTWRITEBYTECODE%\r\necho boom 1>&2\r\nexit /b 2\r\n",
            out_file.display()
        ),
        &format!(
            "#!/bin/sh\nprintf '%s\\n' \"$PYTHONDONTWRITEBYTECODE\" > \"{}\"\necho boom >&2\nexit 2\n",
            out_file.display()
        ),
    )?;
    let _log_guard = EnvVarGuard::set("FUSE_LOG_DIR", dir.join("logs"));
    let _data_guard = EnvVarGuard::set("FUSED_DATA_DIR", dir.join("data"));
    let _parent_override = EnvVarGuard::set("PYTHONDONTWRITEBYTECODE", "0");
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
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(captured.trim(), "1");
    Ok(())
}
