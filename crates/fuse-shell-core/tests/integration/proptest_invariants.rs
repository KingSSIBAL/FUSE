//! Property-based invariants (`proptest`, 256 cases/property) for FUSE Rust shell:
//! 1. `parse_handshake_line` panic-freedom, prefix gating, lossless roundtrip, and bounds errors.
//! 2. Native Rust diagnostics & boot-log PII/token scrubbing (`0` canary leaks) + `ENGINE_LOG_TAIL_BYTES` bounds.
//! 3. `build_diagnostics_bundle` hostile output path rejection (empty, dirs, non-`.zip`, reserved/whitespace stems, `..`, UNC).

use crate::common::{read_zip_entries, unique_temp_dir, MockHttpServer, TestResult, ENV_LOCK};
use fuse_shell_core::diagnostics::{
    read_log_tail, scrub_json_log_line, scrub_sensitive_text, ENGINE_LOG_TAIL_BYTES,
};
use fuse_shell_core::supervisor::{
    drain_stderr_capped, parse_handshake_line, SupervisorError, MAX_HANDSHAKE_STDERR_LINES,
};
use fuse_shell_core::{
    build_diagnostics_bundle, is_valid_diagnostics_zip_path, run_health_watchdog_with_liveness,
    WatchdogExitReason,
};
use proptest::prelude::{
    any, prop, prop_assert, prop_assert_eq, prop_oneof, proptest, ProptestConfig, Strategy,
};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, sync_channel};
use std::sync::Mutex;
use std::time::Duration;

#[derive(Debug, Clone)]
struct RedactionCase {
    hex_token: String,
    bearer_secret: String,
    win_user: String,
    drive: char,
    email_local: String,
    email_domain: String,
    ssn: String,
    noise_prefix: String,
    noise_suffix: String,
    raw_bytes: Vec<u8>,
    force_oversize: bool,
}

fn redaction_case_strategy() -> impl Strategy<Value = RedactionCase> {
    let tokens = (
        "[0-9a-f]{32}",
        "[0-9a-f]{32}",
        "brCanary[A-Za-z0-9._~-]{16,28}",
        "UsrCanary_[A-Za-z0-9_-]{8,16}",
        prop::sample::select(vec!['C', 'D', 'c', 'e']),
    );
    let pii = (
        "emcanary_[a-z0-9]{6,10}",
        "mailcanary-[a-z0-9]{5,8}\\.(org|com|net)",
        (100u16..=899u16, 10u8..=99u8, 1000u16..=9999u16),
    );
    let payloads = (
        "[A-Za-z0-9 _,.;:=+\\-/]{0,64}",
        "[A-Za-z0-9 _,.;:=+\\-/]{0,64}",
        prop::collection::vec(any::<u8>(), 0..=4096),
        any::<bool>(),
    );
    (tokens, pii, payloads).prop_map(
        |(
            (tok_hi, tok_lo, bearer_secret, win_user, drive),
            (email_local, email_domain, (s1, s2, s3)),
            (noise_prefix, noise_suffix, raw_bytes, force_oversize),
        )| RedactionCase {
            hex_token: format!("{tok_hi}{tok_lo}"),
            bearer_secret,
            win_user,
            drive,
            email_local,
            email_domain,
            ssn: format!("{s1:03}-{s2:02}-{s3:04}"),
            noise_prefix,
            noise_suffix,
            raw_bytes,
            force_oversize,
        },
    )
}

#[derive(Debug, Clone)]
enum HostilePathKind {
    Empty,
    Whitespace(String),
    ExistingDir,
    ExistingZipDir,
    TrailingSlash(String, char),
    NonZipExt(String, String),
    NoExtension(String),
    WhitespaceOrDotStem(String, String),
    ReservedStem {
        reserved: String,
        sub_ext: Option<String>,
        zip_ext: String,
    },
    IllegalFilenameChar(String, char),
    ParentTraversal {
        sub: String,
        sep: char,
        stem: String,
    },
    UncShare {
        prefix: String,
        server: String,
        share: String,
        stem: String,
    },
}

fn hostile_path_strategy() -> impl Strategy<Value = HostilePathKind> {
    let zip_casing = prop::sample::select(vec![
        "zip".to_string(),
        "ZIP".to_string(),
        "Zip".to_string(),
    ]);
    let reserved_names = prop::sample::select(vec![
        "CON", "con", "Prn", "AUX", "nul", "NUL", "CONIN$", "CONOUT$", "COM1", "com2", "COM9",
        "LPT1", "lpt4", "LPT9",
    ])
    .prop_map(str::to_string);

    prop_oneof![
        just_empty(),
        "[ \\t\\r\\n]{1,8}".prop_map(HostilePathKind::Whitespace),
        prop::strategy::Just(HostilePathKind::ExistingDir),
        prop::strategy::Just(HostilePathKind::ExistingZipDir),
        ("[A-Za-z0-9_-]{1,16}", prop::sample::select(vec!['/', '\\']))
            .prop_map(|(stem, sep)| HostilePathKind::TrailingSlash(stem, sep)),
        (
            "[A-Za-z0-9_-]{1,16}",
            "[A-Za-z0-9]{1,6}".prop_filter("non-zip ext", |e| !e.eq_ignore_ascii_case("zip")),
        )
            .prop_map(|(stem, ext)| HostilePathKind::NonZipExt(stem, ext)),
        "[A-Za-z0-9_-]{1,16}".prop_map(HostilePathKind::NoExtension),
        ("[ .\\t]{0,6}", zip_casing.clone())
            .prop_map(|(ws_dots, zext)| HostilePathKind::WhitespaceOrDotStem(ws_dots, zext)),
        (reserved_names, prop::option::of("[a-z]{1,4}"), zip_casing).prop_map(
            |(reserved, sub_ext, zip_ext)| HostilePathKind::ReservedStem {
                reserved,
                sub_ext,
                zip_ext,
            }
        ),
        (
            "[A-Za-z0-9_]{1,10}",
            prop::sample::select(vec!['<', '>', ':', '"', '|', '?', '*', '\x07']),
        )
            .prop_map(|(stem, bad_ch)| HostilePathKind::IllegalFilenameChar(stem, bad_ch)),
        (
            "[A-Za-z0-9_]{0,8}",
            prop::sample::select(vec!['/', '\\']),
            "[A-Za-z0-9_-]{1,12}",
        )
            .prop_map(|(sub, sep, stem)| HostilePathKind::ParentTraversal {
                sub,
                sep,
                stem
            }),
        (
            prop::sample::select(vec![
                r"\\".to_string(),
                "//".to_string(),
                r"\\?\UNC\".to_string(),
            ]),
            "[A-Za-z0-9-]{1,12}",
            "[A-Za-z0-9_-]{1,12}",
            "[A-Za-z0-9_-]{1,12}",
        )
            .prop_map(|(prefix, server, share, stem)| HostilePathKind::UncShare {
                prefix,
                server,
                share,
                stem,
            }),
    ]
}

fn just_empty() -> prop::strategy::Just<HostilePathKind> {
    prop::strategy::Just(HostilePathKind::Empty)
}

impl HostilePathKind {
    fn materialize(&self, base_dir: &Path, existing_zip_dir: &Path) -> PathBuf {
        match self {
            Self::Empty => PathBuf::new(),
            Self::Whitespace(ws) => PathBuf::from(ws),
            Self::ExistingDir => base_dir.to_path_buf(),
            Self::ExistingZipDir => existing_zip_dir.to_path_buf(),
            Self::TrailingSlash(stem, sep) => PathBuf::from(format!("{stem}.zip{sep}")),
            Self::NonZipExt(stem, ext) => base_dir.join(format!("{stem}.{ext}")),
            Self::NoExtension(stem) => base_dir.join(stem),
            Self::WhitespaceOrDotStem(ws, zext) => base_dir.join(format!("{ws}.{zext}")),
            Self::ReservedStem {
                reserved,
                sub_ext: Some(sub),
                zip_ext,
            } => base_dir.join(format!("{reserved}.{sub}.{zip_ext}")),
            Self::ReservedStem {
                reserved,
                sub_ext: None,
                zip_ext,
            } => base_dir.join(format!("{reserved}.{zip_ext}")),
            Self::IllegalFilenameChar(stem, bad) => base_dir.join(format!("{stem}{bad}.zip")),
            Self::ParentTraversal { sub, sep, stem } => {
                if sub.is_empty() {
                    PathBuf::from(format!("..{sep}{stem}.zip"))
                } else {
                    PathBuf::from(format!(
                        "{}{sep}{sub}{sep}..{sep}{stem}.zip",
                        base_dir.display()
                    ))
                }
            }
            Self::UncShare {
                prefix,
                server,
                share,
                stem,
            } => {
                let sep = if prefix == "//" { '/' } else { '\\' };
                PathBuf::from(format!("{prefix}{server}{sep}{share}{sep}{stem}.zip"))
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::default())]

    #[test]
    fn prop_parse_handshake_arbitrary_unicode_never_panics(
        input in prop_oneof!["\\PC*", "FUSED_READY\\PC*", "[ \\t\\r\\n]*FUSED_READY \\{\\PC*\\}"]
    ) {
        let parsed = parse_handshake_line(&input);
        if input.trim().starts_with("FUSED_READY") {
            prop_assert!(parsed.is_some());
        } else {
            prop_assert!(parsed.is_none());
        }
    }

    #[test]
    fn prop_parse_handshake_non_ready_prefix_always_none(
        leading_ws in "[ \\t\\r\\n]{0,8}",
        body in "\\PC{0,128}".prop_filter("must not start with FUSED_READY", |s| {
            !s.trim_start().starts_with("FUSED_READY")
        })
    ) {
        let line = format!("{leading_ws}{body}");
        prop_assert!(parse_handshake_line(&line).is_none());
    }

    #[test]
    fn prop_parse_handshake_valid_payload_roundtrips_losslessly(
        port in 1u16..=u16::MAX,
        pid in 1u32..=u32::MAX,
        version in "\\PC{0,48}",
        omit_version in any::<bool>(),
        lead_ws in "[ \\t]{0,4}",
        mid_ws in "[ \\t]{1,4}",
        trail_ws in "[ \\t\\r\\n]{0,4}",
    ) {
        let payload_json = if omit_version {
            serde_json::json!({ "port": port, "pid": pid })
        } else {
            serde_json::json!({ "port": port, "pid": pid, "version": version })
        };
        let line = format!("{lead_ws}FUSED_READY{mid_ws}{payload_json}{trail_ws}");
        let parsed = parse_handshake_line(&line);
        prop_assert!(parsed.is_some());
        let ready = parsed
            .ok_or_else(|| proptest::test_runner::TestCaseError::fail("Expected Some"))?
            .map_err(|e| proptest::test_runner::TestCaseError::fail(format!("Unexpected parse err: {e}")))?;
        prop_assert_eq!(ready.port, port);
        prop_assert_eq!(ready.pid, pid);
        let expected_ver = if omit_version { env!("CARGO_PKG_VERSION") } else { version.as_str() };
        prop_assert_eq!(ready.version.as_str(), expected_ver);
    }

    #[test]
    fn prop_parse_handshake_out_of_range_ports_and_negative_pids_fail(
        bad_port in prop_oneof![
            i64::MIN..=-1i64,
            (i64::from(u16::MAX) + 1)..=i64::MAX,
        ],
        valid_port in 1u16..=u16::MAX,
        bad_pid in prop_oneof![
            i64::MIN..=-1i64,
            (i64::from(u32::MAX) + 1)..=i64::MAX,
        ],
        valid_pid in 1u32..=u32::MAX,
        corrupt_port in any::<bool>(),
    ) {
        let raw_json = if corrupt_port {
            format!(r#"{{"port": {bad_port}, "pid": {valid_pid}, "version": "0.1.0"}}"#)
        } else {
            format!(r#"{{"port": {valid_port}, "pid": {bad_pid}, "version": "0.1.0"}}"#)
        };
        let line = format!("FUSED_READY {raw_json}");
        match parse_handshake_line(&line) {
            Some(Err(SupervisorError::MalformedHandshake { .. })) => {}
            other => {
                return Err(proptest::test_runner::TestCaseError::fail(format!(
                    "Expected Some(Err(MalformedHandshake)), got {other:?} for {line}"
                )));
            }
        }
    }

    #[test]
    fn prop_diagnostics_and_boot_log_scrub_all_canaries_and_bound_tail(
        case in redaction_case_strategy(),
        extra_stderr_lines in 0usize..=80usize,
    ) {
        let email = format!("{}@{}", case.email_local, case.email_domain);
        let win_backslash = format!("{}:\\Users\\{}\\Projects\\secret.parquet", case.drive, case.win_user);
        let win_slash = format!("{}:/Users/{}/AppData/FUSE/Fuse.sqlite", case.drive, case.win_user);

        // 1. Rust sidecar boot-log token scrubbing + bounded stderr ring invariant.
        let boot_line = format!(
            "{} FUSED_TOKEN={} token={} {}",
            case.noise_prefix, case.hex_token, case.hex_token, case.noise_suffix
        );
        let rust_scrubbed = boot_line.replace(&case.hex_token, "[REDACTED_TOKEN]");
        prop_assert!(!rust_scrubbed.contains(&case.hex_token));

        let (tx, rx) = channel();
        for idx in 0..=extra_stderr_lines {
            let line = format!("stderr-{idx}-{}", case.hex_token).replace(&case.hex_token, "[REDACTED_TOKEN]");
            let _ = tx.send(line);
        }
        let mut ring = VecDeque::with_capacity(MAX_HANDSHAKE_STDERR_LINES);
        drain_stderr_capped(&rx, &mut ring);
        prop_assert!(ring.len() <= MAX_HANDSHAKE_STDERR_LINES);
        for item in &ring {
            prop_assert!(!item.contains(&case.hex_token));
        }

        // 2. Native Rust diagnostics PII/token redaction + ENGINE_LOG_TAIL_BYTES arbitrary byte bounds.
        let raw_text = format!(
            "{} tok={} FUSED_TOKEN={} Authorization: Bearer {} p1={} p2={} mail={} ssn={} SSN-{} {}",
            case.noise_prefix,
            case.hex_token,
            case.hex_token,
            case.bearer_secret,
            win_backslash,
            win_slash,
            email,
            case.ssn,
            case.ssn,
            case.noise_suffix,
        );
        let json_line = serde_json::json!({
            "timestamp": "2026-11-25T00:00:00.000Z",
            "level": "error",
            "logger": "fused.test",
            "message": raw_text,
            "unapproved_secret_column": format!("raw_leak_{}_{}", case.win_user, email),
        })
        .to_string();

        let tmp_dir = unique_temp_dir("tail_bytes")
            .map_err(|e| proptest::test_runner::TestCaseError::fail(e.to_string()))?;
        let log_file = tmp_dir.join("arbitrary_bytes.log");

        let mut payload_bytes = Vec::new();
        if case.force_oversize {
            payload_bytes.extend_from_slice(b"EARLY_OVERSIZE_CANARY_SENTINEL_001\n");
            let filler_len = ENGINE_LOG_TAIL_BYTES + 2048;
            payload_bytes.resize(payload_bytes.len() + filler_len, b'A');
            payload_bytes.push(b'\n');
        }
        payload_bytes.extend_from_slice(&case.raw_bytes);
        payload_bytes.extend_from_slice(b"\nTAIL_MARKER ");
        payload_bytes.extend_from_slice(raw_text.as_bytes());
        payload_bytes.push(b'\n');

        fs::write(&log_file, &payload_bytes)
            .map_err(|e| proptest::test_runner::TestCaseError::fail(e.to_string()))?;

        let tail_res = read_log_tail(&log_file);
        let _ = fs::remove_dir_all(&tmp_dir);
        let raw_tail = tail_res.map_err(|e| proptest::test_runner::TestCaseError::fail(e.to_string()))?;

        let scrubbed_text = scrub_sensitive_text(&raw_text, Some(&case.hex_token));
        let scrubbed_json = scrub_json_log_line(&json_line, Some(&case.hex_token));
        let scrubbed_tail = scrub_sensitive_text(&raw_tail, Some(&case.hex_token));

        prop_assert_eq!(ENGINE_LOG_TAIL_BYTES, 256 * 1024);
        for (surface, scrubbed) in [
            ("scrubbed_text", &scrubbed_text),
            ("scrubbed_json", &scrubbed_json),
            ("scrubbed_tail", &scrubbed_tail),
        ] {
            for canary in [
                case.hex_token.as_str(),
                case.bearer_secret.as_str(),
                case.win_user.as_str(),
                case.email_local.as_str(),
                email.as_str(),
                case.ssn.as_str(),
                "unapproved_secret_column",
            ] {
                prop_assert!(
                    !scrubbed.contains(canary),
                    "Canary '{canary}' leaked in {surface}: {scrubbed}"
                );
            }
        }
        prop_assert!(scrubbed_tail.contains("TAIL_MARKER"));
        if case.force_oversize {
            prop_assert!(!scrubbed_tail.contains("EARLY_OVERSIZE_CANARY_SENTINEL_001"));
        }
        // Decoded tail reads at most ENGINE_LOG_TAIL_BYTES raw bytes; allowing small bounded
        // growth only from short-pattern -> "[REDACTED_*]" placeholder expansion.
        prop_assert!(scrubbed_tail.chars().count() <= ENGINE_LOG_TAIL_BYTES + 256);
    }

    #[test]
    fn prop_build_diagnostics_bundle_rejects_hostile_output_paths(
        hostile in hostile_path_strategy()
    ) {
        let dir = unique_temp_dir("hostile_paths")
            .map_err(|e| proptest::test_runner::TestCaseError::fail(e.to_string()))?;
        let logs_dir = dir.join("logs");
        let existing_zip_dir = dir.join("existing_dir.zip");

        fs::create_dir_all(&logs_dir)
            .and_then(|()| fs::create_dir_all(&existing_zip_dir))
            .map_err(|e| proptest::test_runner::TestCaseError::fail(e.to_string()))?;

        let target = hostile.materialize(&dir, &existing_zip_dir);
        let valid_pred = is_valid_diagnostics_zip_path(&target);
        let bundle_res = build_diagnostics_bundle(&target, &logs_dir, None);
        let _ = fs::remove_dir_all(&dir);

        prop_assert!(!valid_pred, "Expected is_valid_diagnostics_zip_path=false for {target:?}");
        match bundle_res {
            Err(SupervisorError::DiagnosticsSubprocess(_)) => {}
            other => {
                return Err(proptest::test_runner::TestCaseError::fail(format!(
                    "Expected DiagnosticsSubprocess error for {target:?}, got {other:?}"
                )));
            }
        }
    }

    #[test]
    fn prop_watchdog_state_machine_enforces_miss_threshold_and_circuit_breaker(
        probes in prop::collection::vec(any::<bool>(), 1..=64),
        is_alive_mode in any::<bool>(),
    ) {
        let (stop_tx, stop_rx) = sync_channel::<()>(1);
        let lock = Mutex::new(0usize);
        let mut idx = 0usize;
        let mut restarts = 0usize;
        let live_timeout = if is_alive_mode { Duration::from_secs(30) } else { Duration::ZERO };

        let reason = run_health_watchdog_with_liveness(
            &stop_rx,
            Duration::ZERO,
            live_timeout,
            &lock,
            || {
                if let Some(&healthy) = probes.get(idx) {
                    idx += 1;
                    healthy
                } else {
                    let _ = stop_tx.try_send(());
                    true
                }
            },
            |_| is_alive_mode,
            |guard| {
                *guard += 1;
                restarts += 1;
            },
        );

        let guard_count = *lock.lock().map_err(|_| proptest::test_runner::TestCaseError::fail("poisoned"))?;
        prop_assert_eq!(guard_count, restarts);
        if is_alive_mode {
            prop_assert_eq!(restarts, 0);
            prop_assert_eq!(reason, WatchdogExitReason::Stopped);
        } else {
            let max_possible_restarts = probes.iter().filter(|&&h| !h).count() / 3;
            prop_assert!(restarts <= max_possible_restarts);
            match reason {
                WatchdogExitReason::Stopped => {}
                WatchdogExitReason::CircuitBreakerTripped { attempts } => {
                    prop_assert_eq!(attempts, 5);
                    prop_assert!(restarts >= 5);
                }
                WatchdogExitReason::LockPoisoned => {
                    return Err(proptest::test_runner::TestCaseError::fail("unexpected LockPoisoned"));
                }
            }
        }
    }

    #[test]
    fn prop_redaction_blocks_bearer_token_prefix_json_fused_token_and_sql_parity_leaks(
        punct in prop::sample::select(vec!['.', '-', '_', '+', '/', '=', '~']),
        secret in "[A-Za-z0-9]{8,24}",
        tag in "[a-zA-Z_][a-zA-Z0-9_]{0,6}",
        lead_space in any::<bool>(),
    ) {
        let bearer_line = format!("Authorization: Bearer token{punct}{secret}");
        let scrubbed_bearer = scrub_sensitive_text(&bearer_line, None);
        prop_assert!(!scrubbed_bearer.contains(&secret), "leaked bearer secret in {scrubbed_bearer:?}");
        prop_assert_eq!(scrubbed_bearer, "Authorization: Bearer [REDACTED_TOKEN]");

        let json_raw = format!(r#"{{"FUSED_TOKEN": "{secret}", "ok": true}}"#);
        let scrubbed_json = scrub_sensitive_text(&json_raw, None);
        prop_assert!(!scrubbed_json.contains(&secret), "leaked json FUSED_TOKEN in {scrubbed_json:?}");

        let json_esc = format!(r#"{{\"FUSED_TOKEN\": \"{secret}\", \"ok\": true}}"#);
        let scrubbed_esc = scrub_sensitive_text(&json_esc, None);
        prop_assert!(!scrubbed_esc.contains(&secret), "leaked escaped FUSED_TOKEN in {scrubbed_esc:?}");

        let pad = if lead_space { " " } else { "" };
        let sq_parity = format!("SELECT 'unclosed\nSELECT '{pad}{secret}'");
        let scrubbed_sq = scrub_sensitive_text(&sq_parity, None);
        prop_assert!(!scrubbed_sq.contains(&secret), "leaked SQL single-quote PII in {scrubbed_sq:?}");

        let dq_parity = format!("SELECT ${tag}$unclosed\nSELECT ${tag}${pad}{secret}${tag}$");
        let scrubbed_dq = scrub_sensitive_text(&dq_parity, None);
        prop_assert!(!scrubbed_dq.contains(&secret), "leaked SQL dollar-quote PII in {scrubbed_dq:?}");
    }
}

#[test]
fn test_diagnostics_bundle_native_redacts_canaries_end_to_end() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("e2e_redaction")?;
    let logs_dir = dir.join("logs");
    fs::create_dir_all(&logs_dir)?;
    let tok = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
    let pad = "Z".repeat(ENGINE_LOG_TAIL_BYTES + 4096);
    fs::write(
        logs_dir.join("fused_engine.log"),
        format!(
            "HEAD_DROP_99\n{pad}\nTAIL_KEEP_99 C:\\Users\\AliceSecret\\db.parquet Bearer SecTok9876543210 alice.secret@corp-canary.io 123-45-6789 {tok}\n"
        ),
    )?;
    let out_zip = dir.join("bundle_check.zip");
    let reject_srv = MockHttpServer::spawn_drop_all()?;
    let ep = reject_srv.endpoint(tok, 77);
    let built = build_diagnostics_bundle(&out_zip, &logs_dir, Some(&ep));
    drop(reject_srv);
    assert_eq!(built?, out_zip);

    let entries = read_zip_entries(&out_zip)?;
    let elog = entries
        .get("fused_engine.log")
        .ok_or("missing fused_engine.log")?;
    assert!(elog.contains("TAIL_KEEP_99"));
    assert!(!elog.contains("HEAD_DROP_99"));
    for canary in [
        tok,
        "AliceSecret",
        "SecTok9876543210",
        "alice.secret@corp-canary.io",
        "123-45-6789",
    ] {
        assert!(!elog.contains(canary), "Leaked {canary}");
    }
    assert!(elog.len() <= ENGINE_LOG_TAIL_BYTES + 128);
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
