//! Integration tests for native diagnostics `.zip` bundle creation,
//! PII/token redaction edge cases, offline degradation, and loopback proxy bypass.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

mod common;

use common::{
    read_zip_entries, unique_temp_dir, EnvVarGuard, MockHttpResponse, MockHttpServer, TestResult,
    ENV_LOCK,
};
use fuse_desktop_lib::diagnostics::{scrub_json_log_line, scrub_sensitive_text};
use fuse_desktop_lib::supervisor::{check_health, SupervisorError};
use fuse_desktop_lib::{
    build_diagnostics_bundle, build_diagnostics_bundle_with_timeout, record_startup_error,
    ENGINE_LOG_TAIL_BYTES,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::sync::Arc;
use std::time::{Duration, Instant};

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
    fs::write(
        logs_dir.join("sidecar_boot.log.2026-10-31"),
        format!(
            "EARLY_BOOT_SENTINEL\n{pad}\nFUSED_TOKEN={canary_token} booting from C:/Users/CanaryBoot/FUSE customer='SecretBootName' ssn=999-88-7777\n"
        ),
    )?;
    fs::write(
        logs_dir.join("native_crash.log"),
        "SIGSEGV in C:\\Users\\CanaryNative\\duckdb.dll Authorization: Bearer feedface12345678\n",
    )?;
    let big_log = format!(
        "EARLY_TRUNCATED_SENTINEL_LINE\n{}\n{{\"timestamp\":\"2026-10-31T00:00:00.000Z\",\"level\":\"error\",\"message\":\"row 'SecretJsonCustomer' mail=leak@acme.org\",\"unapproved_ctx\":\"LeakedCtxValue\"}}\nFINAL_TAIL_LINE user=C:\\Users\\CanaryEngine\\proj auth={canary_token}\n",
        "x".repeat(300 * 1024)
    );
    fs::write(logs_dir.join("fused_engine.log"), big_log)?;

    let reject_srv = MockHttpServer::spawn_drop_all()?;
    let ep = reject_srv.endpoint(canary_token, 9999);
    let bundle_path = dir.join("out/support_offline.zip");
    assert_eq!(
        build_diagnostics_bundle(&bundle_path, &logs_dir, Some(&ep))?,
        bundle_path
    );
    drop(reject_srv);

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
    let server_tok = canary_token.to_string();
    let srv = MockHttpServer::spawn(move |req| {
        let body = if req.contains("/health") {
            r#"{"status":"ok"}"#.to_string()
        } else {
            format!(
                r#"{{"status":"ok","project_dir":"C:\\Users\\CanarySnapshot\\FUSE\\proj","token":"{server_tok}"}}"#
            )
        };
        Some(MockHttpResponse::ok_json(body))
    })?;

    // Point HTTP_PROXY / ALL_PROXY at a canary listener to prove loopback calls bypass env proxies.
    let proxy_hit = Arc::new(AtomicBool::new(false));
    let proxy_flag = Arc::clone(&proxy_hit);
    let proxy_srv = MockHttpServer::spawn(move |_| {
        proxy_flag.store(true, Ordering::SeqCst);
        None
    })?;
    let proxy_url = format!("http://127.0.0.1:{}", proxy_srv.port());
    let ep = srv.endpoint(canary_token, 4242);
    let bundle_path = dir.join("support_online.zip");
    {
        let _http_proxy = EnvVarGuard::set("HTTP_PROXY", &proxy_url);
        let _all_proxy = EnvVarGuard::set("ALL_PROXY", &proxy_url);
        assert!(check_health(srv.port()));
        build_diagnostics_bundle(&bundle_path, &logs_dir, Some(&ep))?;
    }
    drop(proxy_srv);
    drop(srv);
    assert!(
        !proxy_hit.load(Ordering::SeqCst),
        "Loopback health/diagnostics calls must bypass HTTP_PROXY"
    );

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

    let (done_tx, done_rx) = channel::<()>();
    let done_rx = Arc::new(std::sync::Mutex::new(done_rx));
    let stall_srv = MockHttpServer::spawn_stream(move |stream, _stop| {
        if let Ok(rx) = done_rx.lock() {
            let _ = rx.recv_timeout(Duration::from_secs(5));
        }
        drop(stream);
    })?;

    let ep = stall_srv.endpoint("deadbeef", 1234);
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
    drop(stall_srv);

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
fn test_diagnostics_bundle_plain_text_and_http_error_snapshots() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("snap_variants")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;

    let ok_srv = MockHttpServer::spawn(|_| {
        Some(MockHttpResponse::text(
            "HTTP/1.1 200 OK",
            "plain text C:/Users/PlainCanary/file.csv",
        ))
    })?;
    let plain_zip = dir.join("plain_snap.zip");
    build_diagnostics_bundle(&plain_zip, &logs_dir, Some(&ok_srv.endpoint("tok123", 1)))?;
    drop(ok_srv);
    let plain_entries = read_zip_entries(&plain_zip)?;
    assert!(!plain_entries["engine_diagnostics_snapshot.json"].contains("PlainCanary"));

    let err_srv = MockHttpServer::spawn(|_| {
        Some(MockHttpResponse::text(
            "HTTP/1.1 500 Internal Server Error",
            "boom",
        ))
    })?;
    let err_zip = dir.join("err_snap.zip");
    build_diagnostics_bundle(&err_zip, &logs_dir, Some(&err_srv.endpoint("tok500", 2)))?;
    drop(err_srv);
    let err_entries = read_zip_entries(&err_zip)?;
    let err_mf: serde_json::Value = serde_json::from_str(&err_entries["manifest.json"])?;
    assert_eq!(err_mf["engine_reachable"], serde_json::Value::Bool(false));
    assert!(err_mf["engine_error"].is_string());
    assert!(!err_entries.contains_key("engine_diagnostics_snapshot.json"));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn test_diagnostics_bundle_handles_snapshot_body_read_timeout_and_eof() -> TestResult {
    use std::io::Write as _;

    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("snap_body_errs")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;

    // Server sends 200 OK header with Content-Length > sent bytes and stalls -> body read timeout.
    let (done_tx, done_rx) = channel::<()>();
    let done_rx = Arc::new(std::sync::Mutex::new(done_rx));
    let stall_body_srv = MockHttpServer::spawn_stream(move |mut stream, _stop| {
        let _ = stream.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n{\"partial\":",
        );
        let _ = stream.flush();
        if let Ok(rx) = done_rx.lock() {
            let _ = rx.recv_timeout(Duration::from_secs(5));
        }
    })?;
    let timeout_zip = dir.join("body_timeout.zip");
    build_diagnostics_bundle_with_timeout(
        &timeout_zip,
        &logs_dir,
        Some(&stall_body_srv.endpoint("tok_body_to", 3)),
        Duration::from_millis(200),
    )?;
    let _ = done_tx.send(());
    drop(stall_body_srv);
    let to_entries = read_zip_entries(&timeout_zip)?;
    let to_mf: serde_json::Value = serde_json::from_str(&to_entries["manifest.json"])?;
    assert_eq!(to_mf["engine_reachable"], serde_json::Value::Bool(false));
    assert_eq!(to_mf["engine_error"], "timed out");

    // Server sends 200 OK header with invalid chunked body and closes -> non-timeout body error.
    let eof_body_srv = MockHttpServer::spawn_stream(move |mut stream, _stop| {
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nZZZZ\r\n");
        let _ = stream.flush();
    })?;
    let eof_zip = dir.join("body_eof.zip");
    build_diagnostics_bundle_with_timeout(
        &eof_zip,
        &logs_dir,
        Some(&eof_body_srv.endpoint("tok_body_eof", 4)),
        Duration::from_secs(1),
    )?;
    drop(eof_body_srv);
    let eof_entries = read_zip_entries(&eof_zip)?;
    let eof_mf: serde_json::Value = serde_json::from_str(&eof_entries["manifest.json"])?;
    assert_eq!(eof_mf["engine_reachable"], serde_json::Value::Bool(false));
    assert!(eof_mf["engine_error"].is_string());

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
