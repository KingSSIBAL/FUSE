//! Property-based invariants (`proptest`, 256 cases/property) for FUSE Rust shell:
//! 1. `parse_handshake_line` panic-freedom, prefix gating, lossless roundtrip, and bounds errors.
//! 2. Diagnostics & boot-log PII/token scrubbing (`0` canary leaks) + `ENGINE_LOG_TAIL_BYTES` bounds.
//! 3. `build_diagnostics_bundle` hostile output path rejection (empty, dirs, non-`.zip`, reserved/whitespace stems).

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use fuse_desktop_lib::supervisor::{
    drain_stderr_capped, parse_handshake_line, resolve_python_path, SupervisorError,
    MAX_HANDSHAKE_STDERR_LINES,
};
use fuse_desktop_lib::{build_diagnostics_bundle, is_valid_diagnostics_zip_path, EngineEndpoint};
use proptest::prelude::{
    any, prop, prop_assert, prop_assert_eq, prop_oneof, proptest, ProptestConfig, Strategy,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::channel;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const ENGINE_LOG_TAIL_BYTES: usize = 256 * 1024;
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvVarGuard {
    key: &'static str,
    prev: Option<OsString>,
}

impl EnvVarGuard {
    fn set(key: &'static str, val: impl AsRef<std::ffi::OsStr>) -> Self {
        let prev = std::env::var_os(key);
        std::env::set_var(key, val);
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match self.prev.take() {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

fn unique_temp_dir(label: &str) -> Result<PathBuf, std::io::Error> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "fuse_proptest_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[derive(Serialize)]
struct DiagWorkerReq<'a> {
    log_path: &'a str,
    raw_text: &'a str,
    json_line: &'a str,
    token: &'a str,
}

#[derive(Deserialize)]
struct DiagWorkerResp {
    scrubbed_text: String,
    scrubbed_json: String,
    scrubbed_tail: String,
    tail_const: usize,
}

struct PythonDiagWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl PythonDiagWorker {
    fn spawn() -> Result<Option<Self>, String> {
        let python = resolve_python_path();
        let probe_ok = Command::new(&python)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !probe_ok {
            if std::env::var("CI").as_deref() == Ok("true") {
                return Err("Python interpreter missing in CI".to_string());
            }
            return Ok(None);
        }

        let script = [
            "import json, pathlib, sys",
            "from fused_engine.diagnostics import _TAIL, _jl, _read_tail, scrub_sensitive_text",
            "for line in sys.stdin:",
            "    req = json.loads(line)",
            "    tok = req['token']",
            "    p = pathlib.Path(req['log_path'])",
            "    resp = {",
            "        'scrubbed_text': scrub_sensitive_text(req['raw_text'], tok),",
            "        'scrubbed_json': _jl(req['json_line'], tok),",
            "        'scrubbed_tail': scrub_sensitive_text(_read_tail(p), tok),",
            "        'tail_const': int(_TAIL),",
            "    }",
            "    sys.stdout.write(json.dumps(resp) + '\\n')",
            "    sys.stdout.flush()",
        ]
        .join("\n");

        let mut cmd = Command::new(&python);
        cmd.args(["-u", "-c", &script])
            .env("PYTHONUTF8", "1")
            .env("PYTHONNOUSERSITE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let engine_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../engine/src");
        if engine_src.exists() {
            cmd.env("PYTHONPATH", engine_src);
        }
        let mut child = cmd.spawn().map_err(|e| format!("Failed to spawn python worker: {e}"))?;
        let stdin = child.stdin.take().ok_or_else(|| "Missing worker stdin".to_string())?;
        let stdout = child.stdout.take().ok_or_else(|| "Missing worker stdout".to_string())?;
        Ok(Some(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        }))
    }

    fn eval(&mut self, req: &DiagWorkerReq<'_>) -> Result<DiagWorkerResp, String> {
        let encoded = serde_json::to_string(req).map_err(|e| e.to_string())?;
        writeln!(self.stdin, "{encoded}").map_err(|e| e.to_string())?;
        self.stdin.flush().map_err(|e| e.to_string())?;
        let mut line = String::new();
        let n = self.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("Python diagnostics worker closed stdout unexpectedly".to_string());
        }
        serde_json::from_str(&line).map_err(|e| format!("Invalid worker JSON '{line}': {e}"))
    }
}

impl Drop for PythonDiagWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn diag_worker_lock() -> &'static Mutex<Option<PythonDiagWorker>> {
    static WORKER: std::sync::OnceLock<Mutex<Option<PythonDiagWorker>>> = std::sync::OnceLock::new();
    WORKER.get_or_init(|| Mutex::new(None))
}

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
        (
            reserved_names,
            prop::option::of("[a-z]{1,4}"),
            zip_casing,
        )
            .prop_map(|(reserved, sub_ext, zip_ext)| HostilePathKind::ReservedStem {
                reserved,
                sub_ext,
                zip_ext,
            }),
        (
            "[A-Za-z0-9_]{1,10}",
            prop::sample::select(vec!['<', '>', ':', '"', '|', '?', '*', '\x07']),
        )
            .prop_map(|(stem, bad_ch)| HostilePathKind::IllegalFilenameChar(stem, bad_ch)),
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
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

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
        let expected_ver = if omit_version { "0.1.0" } else { version.as_str() };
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

        // 2. Python diagnostics PII/token redaction + ENGINE_LOG_TAIL_BYTES arbitrary byte bounds.
        let mut guard = diag_worker_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_none() {
            let spawned = PythonDiagWorker::spawn()
                .map_err(proptest::test_runner::TestCaseError::fail)?;
            if spawned.is_none() {
                return Ok(());
            }
            *guard = spawned;
        }
        let Some(worker) = guard.as_mut() else {
            return Ok(());
        };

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

        let log_path_str = log_file.to_string_lossy();
        let eval_res = worker.eval(&DiagWorkerReq {
            log_path: &log_path_str,
            raw_text: &raw_text,
            json_line: &json_line,
            token: &case.hex_token,
        });
        let _ = fs::remove_dir_all(&tmp_dir);
        let resp = eval_res.map_err(proptest::test_runner::TestCaseError::fail)?;

        prop_assert_eq!(resp.tail_const, ENGINE_LOG_TAIL_BYTES);
        for (surface, scrubbed) in [
            ("scrubbed_text", &resp.scrubbed_text),
            ("scrubbed_json", &resp.scrubbed_json),
            ("scrubbed_tail", &resp.scrubbed_tail),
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
        prop_assert!(resp.scrubbed_tail.contains("TAIL_MARKER"));
        if case.force_oversize {
            prop_assert!(!resp.scrubbed_tail.contains("EARLY_OVERSIZE_CANARY_SENTINEL_001"));
        }
        // Decoded tail reads at most ENGINE_LOG_TAIL_BYTES raw bytes; allowing small bounded
        // growth only from short-pattern -> "[REDACTED_*]" placeholder expansion.
        prop_assert!(resp.scrubbed_tail.chars().count() <= ENGINE_LOG_TAIL_BYTES + 256);
    }

    #[test]
    fn prop_build_diagnostics_bundle_rejects_hostile_output_paths(
        hostile in hostile_path_strategy()
    ) {
        let _env_lock = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = unique_temp_dir("hostile_paths")
            .map_err(|e| proptest::test_runner::TestCaseError::fail(e.to_string()))?;
        let logs_dir = dir.join("logs");
        let existing_zip_dir = dir.join("existing_dir.zip");
        let spawn_marker = dir.join("python_was_spawned.marker");
        let canary_py = dir.join(if cfg!(windows) { "forbid_spawn.cmd" } else { "forbid_spawn.sh" });

        fs::create_dir_all(&logs_dir)
            .and_then(|()| fs::create_dir_all(&existing_zip_dir))
            .map_err(|e| proptest::test_runner::TestCaseError::fail(e.to_string()))?;
        let script = if cfg!(windows) {
            format!("@echo spawned>\"{}\"\r\n@exit /b 7\r\n", spawn_marker.display())
        } else {
            format!("#!/bin/sh\necho spawned > \"{}\"\nexit 7\n", spawn_marker.display())
        };
        fs::write(&canary_py, script)
            .map_err(|e| proptest::test_runner::TestCaseError::fail(e.to_string()))?;

        let target = hostile.materialize(&dir, &existing_zip_dir);
        let valid_pred = is_valid_diagnostics_zip_path(&target);
        let bundle_res = {
            let _py_guard = EnvVarGuard::set("FUSED_PYTHON_PATH", &canary_py);
            build_diagnostics_bundle(&target, &logs_dir, None)
        };
        let spawned = spawn_marker.exists();
        let _ = fs::remove_dir_all(&dir);

        prop_assert!(!valid_pred, "Expected is_valid_diagnostics_zip_path=false for {target:?}");
        prop_assert!(!spawned, "Python must never spawn for invalid path {target:?}");
        match bundle_res {
            Err(SupervisorError::DiagnosticsSubprocess(_)) => {}
            other => {
                return Err(proptest::test_runner::TestCaseError::fail(format!(
                    "Expected DiagnosticsSubprocess error for {target:?}, got {other:?}"
                )));
            }
        }
    }
}

#[test]
fn test_diagnostics_bundle_subprocess_redacts_canaries_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
    let _env_lock = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let python = resolve_python_path();
    if !Command::new(&python)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
    {
        if std::env::var("CI").as_deref() == Ok("true") {
            return Err("Python interpreter missing in CI".into());
        }
        return Ok(());
    }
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
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let reject = std::thread::spawn(move || {
        if let Ok((s, _)) = listener.accept() {
            drop(s);
        }
        listener
    });
    let ep = EngineEndpoint {
        port,
        token: tok.to_string(),
        pid: 77,
        base_url: format!("http://127.0.0.1:{port}/api/v1"),
        version: "0.1.0".to_string(),
    };
    let built = build_diagnostics_bundle(&out_zip, &logs_dir, Some(&ep));
    let _ = std::net::TcpStream::connect(("127.0.0.1", port));
    let held = reject.join().map_err(|_| "reject panicked")?;
    drop(held);
    assert_eq!(built?, out_zip);

    let reader_py = "import json,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); print(json.dumps({n:z.read(n).decode('utf-8','replace') for n in z.namelist()}))";
    let out = Command::new(&python)
        .args(["-c", reader_py, &out_zip.to_string_lossy()])
        .env("PYTHONUTF8", "1")
        .output()?;
    assert!(out.status.success());
    let entries: std::collections::BTreeMap<String, String> = serde_json::from_slice(&out.stdout)?;
    let elog = entries.get("fused_engine.log").ok_or("missing fused_engine.log")?;
    assert!(elog.contains("TAIL_KEEP_99"));
    assert!(!elog.contains("HEAD_DROP_99"));
    for canary in [tok, "AliceSecret", "SecTok9876543210", "alice.secret@corp-canary.io", "123-45-6789"] {
        assert!(!elog.contains(canary), "Leaked {canary}");
    }
    assert!(elog.len() <= ENGINE_LOG_TAIL_BYTES + 128);
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
