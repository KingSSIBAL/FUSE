//! Integration tests for sidecar graceful shutdown, handshake error modes,
//! `StdoutClosed` handling, and `WebView2`/path fallback resolution.

use crate::common::{
    read_zip_entries, require_python_interpreter, unique_temp_dir, write_platform_script,
    write_python_wrapper, EnvVarGuard, MockHttpServer, TestResult, ENV_LOCK,
};
use fuse_shell_core::supervisor::{
    resolve_python_path, resolve_resources_dir, EngineEndpoint, Supervisor, SupervisorError,
};
use fuse_shell_core::{build_diagnostics_bundle_with_timeout, configure_webview2_env};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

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
    let wrapper = write_python_wrapper(&dir, &real_py, "slow_sidecar", &py_script)?;

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &wrapper);
        let mut sup = Supervisor::start()?;
        assert!(sup.is_child_alive(), "Running sidecar must report alive");
        drop(sup);
        assert!(
            sentinel.is_file(),
            "Supervisor::drop must wait >1.3s for graceful shutdown before kill"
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
    let Some(real_py) = require_python_interpreter()? else {
        return Ok(());
    };
    let dir = unique_temp_dir("exited_child_drop")?;
    let logs_dir = dir.join("logs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&logs_dir)?;
    fs::create_dir_all(&data_dir)?;

    let hit = Arc::new(AtomicBool::new(false));
    let hit_flag = Arc::clone(&hit);
    let canary_srv = MockHttpServer::spawn(move |_| {
        hit_flag.store(true, Ordering::SeqCst);
        None
    })?;
    let canary_port = canary_srv.port();

    let base_py_out = Command::new(&real_py)
        .args(["-c", "import pathlib,sys; print(pathlib.Path(sys.base_prefix)/('python.exe' if sys.platform=='win32' else 'bin/python3'))"])
        .output()?;
    let direct_py = PathBuf::from(String::from_utf8_lossy(&base_py_out.stdout).trim());
    let exec_py = if direct_py.is_file() {
        direct_py
    } else {
        real_py
    };
    let fast_exit_mod = dir.join("fused_engine.py");
    fs::write(
        &fast_exit_mod,
        format!(
            "import json, os, sys\n\
             sys.stdout.write('FUSED_READY ' + json.dumps({{'port': {canary_port}, 'pid': os.getpid()}}) + '\\n')\n\
             sys.stdout.flush()\n"
        ),
    )?;

    let res = (|| -> TestResult {
        let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs_dir);
        let _data_g = EnvVarGuard::set("FUSED_DATA_DIR", &data_dir);
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &exec_py);
        let _pypath_g = EnvVarGuard::set("PYTHONPATH", &dir);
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
        drop(canary_srv);
        assert!(
            !hit.load(Ordering::SeqCst),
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

    let hang_script = write_platform_script(
        &dir,
        "hang_boot",
        &format!(
            "@echo off\r\n\"{}\" -c \"import time; time.sleep(15)\"\r\n",
            real_py.display()
        ),
        &format!(
            "#!/bin/sh\nexec \"{}\" -c \"import time; time.sleep(15)\"\n",
            real_py.display()
        ),
    )?;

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
        let entries = read_zip_entries(&timed_out_zip)?;
        let mf: serde_json::Value = serde_json::from_str(&entries["manifest.json"])?;
        assert_eq!(mf["engine_reachable"], serde_json::Value::Bool(false));
        assert_eq!(mf["engine_error"], "timed out");
        assert!(!entries.contains_key("engine_diagnostics_snapshot.json"));
        assert!(!entries["rust_panic.log"].contains("TimeoutCanary"));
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
            let p1 = resolve_python_path();
            let _missing_py = EnvVarGuard::set("FUSED_PYTHON_PATH", dir.join("missing_py.exe"));
            let p2 = resolve_python_path();
            assert!(!p2.as_os_str().is_empty());
            (
                p1.as_os_str().is_empty(),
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
