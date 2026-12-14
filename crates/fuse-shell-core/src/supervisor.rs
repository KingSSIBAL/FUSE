//! Python Sidecar Supervisor and Windows Job Object Kernel Management.
//!
//! Spawns the FUSE Python engine in a Windows Job Object configured with
//! `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` to guarantee 0 orphaned processes.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub use crate::paths::{resolve_python_path, resolve_resources_dir};
pub(crate) use crate::sidecar_http::loopback_agent;
pub use crate::sidecar_http::{
    cancel_and_drain_jobs, check_health, fetch_active_jobs, try_fetch_active_jobs, ActiveJobSummary,
};
pub use crate::state::{AppState, EngineEndpoint, SupervisorError};

use crate::boot_log::DailyBootLogWriter;
use crate::paths::{resolve_data_dir, resolve_logs_dir, resolve_portable_temp_dir};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};
use wait_timeout::ChildExt;

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

pub const MAX_HANDSHAKE_STDERR_LINES: usize = 50;
/// Graceful shutdown wait on `Supervisor::drop` (exceeds Python `JobManager` 2s cancel window
/// with 4s headroom for `SQLite` `PRAGMA wal_checkpoint(TRUNCATE)` and `DuckDB` teardown).
pub const GRACEFUL_SHUTDOWN_WAIT: Duration = Duration::from_secs(6);

/// Create an anonymous Windows Job Object configured with `KILL_ON_JOB_CLOSE` (`C-13`).
///
/// # Errors
///
/// Returns an error if the Win32 Job Object cannot be created or configured.
#[cfg(windows)]
pub fn create_kill_on_close_job() -> Result<win32job::Job, SupervisorError> {
    let job = win32job::Job::create()?;
    let mut info = win32job::ExtendedLimitInfo::new();
    info.limit_kill_on_job_close();
    job.set_extended_limit_info(&info)?;
    Ok(job)
}

/// Assign a spawned child process into a Windows Job Object.
///
/// # Errors
///
/// Returns an error if `AssignProcessToJobObject` fails.
#[cfg(windows)]
pub fn assign_process_to_job(job: &win32job::Job, child: &Child) -> Result<(), SupervisorError> {
    job.assign_process(child.as_raw_handle() as isize)?;
    Ok(())
}

/// Handshake JSON payload emitted by Python sidecar on stdout.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReadyPayload {
    pub port: u16,
    pub pid: u32,
    #[serde(default = "default_version")]
    pub version: String,
}

fn default_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Generate a cryptographically random 256-bit hex token (64 characters).
#[must_use]
pub fn generate_secret_token() -> String {
    use std::fmt::Write;
    let mut bytes = [0u8; 32];
    rand::rng().fill_bytes(&mut bytes);
    bytes.iter().fold(String::with_capacity(64), |mut acc, b| {
        let _ = write!(acc, "{b:02x}");
        acc
    })
}

/// Parse a single line from stdout for the `FUSED_READY` handshake.
#[must_use]
pub fn parse_handshake_line(line: &str) -> Option<Result<ReadyPayload, SupervisorError>> {
    line.trim().strip_prefix("FUSED_READY").map(|rest| {
        let json_str = rest.trim();
        serde_json::from_str::<ReadyPayload>(json_str).map_err(|source| {
            SupervisorError::MalformedHandshake {
                raw: json_str.to_owned(),
                source,
            }
        })
    })
}

/// Validate a parsed `FUSED_READY` handshake against the spawned child PID (and, in Windows
/// debug builds where `.venv` launchers trampoline `python.exe`, the sidecar's Job Object PIDs).
fn validate_handshake_payload(
    payload: &ReadyPayload,
    expected_pid: u32,
    job_pids: Option<&[u32]>,
) -> Result<(), SupervisorError> {
    if payload.port == 0 {
        return Err(SupervisorError::InvalidHandshake(
            "sidecar reported port 0".to_string(),
        ));
    }
    if payload.pid == 0 {
        return Err(SupervisorError::InvalidHandshake(
            "sidecar reported pid 0".to_string(),
        ));
    }
    let pid_matches =
        payload.pid == expected_pid || job_pids.is_some_and(|pids| pids.contains(&payload.pid));
    if !pid_matches {
        return Err(SupervisorError::InvalidHandshake(format!(
            "sidecar reported pid {} which does not match spawned child pid {expected_pid}",
            payload.pid
        )));
    }
    Ok(())
}

#[cfg(all(windows, debug_assertions))]
fn query_debug_job_pids(job: Option<&win32job::Job>) -> Option<Vec<u32>> {
    job.and_then(|j| j.query_process_id_list().ok())
        .map(|pids| {
            pids.into_iter()
                .filter_map(|p| u32::try_from(p).ok())
                .collect()
        })
}

/// Sidecar supervisor managing child process lifecycle and RAII `win32job::Job` (`C-13`).
pub struct Supervisor {
    pub endpoint: EngineEndpoint,
    #[cfg(windows)]
    pub job: Option<win32job::Job>,
    child: Option<Child>,
}

fn kill_and_wait(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn read_lossy_line(reader: &mut impl BufRead, buf: &mut Vec<u8>) -> Option<String> {
    buf.clear();
    if !matches!(reader.read_until(b'\n', buf), Ok(n) if n > 0) {
        return None;
    }
    if buf.ends_with(b"\n") {
        buf.pop();
        if buf.ends_with(b"\r") {
            buf.pop();
        }
    }
    Some(String::from_utf8_lossy(buf).into_owned())
}

fn drain_join(stderr_rx: &Receiver<String>, buf: &mut VecDeque<String>) -> String {
    let deadline = Instant::now() + Duration::from_millis(200);
    while let Some(rem) = deadline.checked_duration_since(Instant::now()) {
        match stderr_rx.recv_timeout(rem) {
            Ok(err_line) => {
                if buf.len() == MAX_HANDSHAKE_STDERR_LINES {
                    buf.pop_front();
                }
                buf.push_back(err_line);
            }
            Err(_) => break,
        }
    }
    Vec::from(std::mem::take(buf)).join("\n")
}

fn spawn_pipe_readers(
    stdout: ChildStdout,
    stderr: ChildStderr,
    logs_dir: PathBuf,
    stderr_token: String,
) -> (Receiver<String>, Receiver<String>) {
    let (stdout_tx, stdout_rx) = channel();
    let (stderr_tx, stderr_rx) = channel();

    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut buf = Vec::new();
        while let Some(line) = read_lossy_line(&mut reader, &mut buf) {
            if stdout_tx.send(line).is_err() {
                let _ = std::io::copy(&mut reader, &mut std::io::sink());
                break;
            }
        }
    });

    std::thread::spawn(move || {
        let mut boot_log = DailyBootLogWriter::new(logs_dir);
        let mut reader = BufReader::new(stderr);
        let mut buf = Vec::new();
        while let Some(line) = read_lossy_line(&mut reader, &mut buf) {
            let scrubbed = line.replace(&stderr_token, "[REDACTED_TOKEN]");
            boot_log.write_line(&scrubbed);
            eprintln!("[engine:stderr] {scrubbed}");
            let _ = stderr_tx.send(scrubbed);
        }
    });

    (stdout_rx, stderr_rx)
}

impl Supervisor {
    /// Spawn sidecar in Windows Job Object, wait for handshake, and return `Supervisor`.
    ///
    /// # Errors
    ///
    /// Returns an error if the Job Object cannot be created, the Python sidecar fails
    /// to spawn, or the `FUSED_READY` handshake does not arrive within 20 seconds.
    pub fn start() -> Result<Self, SupervisorError> {
        Self::start_with_timeout(Duration::from_secs(20))
    }

    /// Spawn sidecar in Windows Job Object with a custom handshake `timeout`.
    ///
    /// # Errors
    ///
    /// Returns an error if the Job Object cannot be created, the Python sidecar fails
    /// to spawn, or the `FUSED_READY` handshake does not arrive within `timeout`.
    pub fn start_with_timeout(timeout: Duration) -> Result<Self, SupervisorError> {
        Self::start_with_timeout_and_shutdown(timeout, None)
    }

    /// Spawn sidecar in Windows Job Object with a custom handshake `timeout` and optional
    /// shutdown barrier polled during the handshake wait so `RunEvent::Exit` aborts promptly.
    ///
    /// # Errors
    ///
    /// Returns an error if `shutting_down` is set, the Job Object cannot be created, the Python
    /// sidecar fails to spawn, or the `FUSED_READY` handshake does not arrive within `timeout`.
    pub fn start_with_timeout_and_shutdown(
        timeout: Duration,
        shutting_down: Option<&AtomicBool>,
    ) -> Result<Self, SupervisorError> {
        if shutting_down.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(SupervisorError::ShuttingDown);
        }

        #[cfg(windows)]
        let job = create_kill_on_close_job()?;

        let token = generate_secret_token();
        let python_path = resolve_python_path();
        let logs_dir = resolve_logs_dir();
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| PathBuf::from("."));
        let app_data_dir = resolve_data_dir();
        let portable_temp_dir = resolve_portable_temp_dir();

        let mut cmd = Command::new(&python_path);
        cmd.args(["-m", "fused_engine", "--port", "0"])
            .env("FUSED_TOKEN", &token)
            .env("FUSED_APPDIR", &exe_dir)
            .env("FUSED_DATA_DIR", &app_data_dir)
            .env("FUSE_LOG_DIR", &logs_dir)
            .env("FUSE_RESOURCES_DIR", resolve_resources_dir())
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONUTF8", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(ref tmp) = portable_temp_dir {
            cmd.env("TEMP", tmp).env("TMP", tmp);
        }
        #[cfg(debug_assertions)]
        cmd.env("FUSE_DEV_MODE", "1");
        #[cfg(not(debug_assertions))]
        cmd.env_remove("FUSE_DEV_MODE");
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW (C-18)

        if shutting_down.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(SupervisorError::ShuttingDown);
        }

        // ponytail: microsecond spawn-before-assign window under `#![forbid(unsafe_code)]` because `win32job` lacks a safe `PROC_THREAD_ATTRIBUTE_JOB_LIST` / `CREATE_SUSPENDED` wrapper; upgrade if a vetted safe spawn crate is added to Cargo.lock.
        let mut child = cmd.spawn().map_err(|source| SupervisorError::Spawn {
            path: python_path,
            source,
        })?;

        #[cfg(windows)]
        assign_process_to_job(&job, &child).inspect_err(|_| kill_and_wait(&mut child))?;

        let stdout = child
            .stdout
            .take()
            .ok_or(SupervisorError::MissingPipe("stdout"))
            .inspect_err(|_| kill_and_wait(&mut child))?;
        let stderr = child
            .stderr
            .take()
            .ok_or(SupervisorError::MissingPipe("stderr"))
            .inspect_err(|_| kill_and_wait(&mut child))?;
        let (stdout_rx, stderr_rx) = spawn_pipe_readers(stdout, stderr, logs_dir, token.clone());

        let endpoint = Self::await_handshake(
            &mut child,
            #[cfg(all(windows, debug_assertions))]
            Some(&job),
            &stdout_rx,
            &stderr_rx,
            &token,
            timeout,
            shutting_down,
        )
        .inspect_err(|_| kill_and_wait(&mut child))?;

        Ok(Self {
            endpoint,
            #[cfg(windows)]
            job: Some(job),
            child: Some(child),
        })
    }

    /// Returns `true` if the managed sidecar child process is still running (`try_wait() == Ok(None)`).
    pub fn is_child_alive(&mut self) -> bool {
        self.child
            .as_mut()
            .is_some_and(|c| matches!(c.try_wait(), Ok(None)))
    }

    fn await_handshake(
        child: &mut Child,
        #[cfg(all(windows, debug_assertions))] job: Option<&win32job::Job>,
        stdout_rx: &Receiver<String>,
        stderr_rx: &Receiver<String>,
        token: &str,
        timeout: Duration,
        shutting_down: Option<&AtomicBool>,
    ) -> Result<EngineEndpoint, SupervisorError> {
        let start_time = Instant::now();
        let mut stderr_lines = VecDeque::with_capacity(MAX_HANDSHAKE_STDERR_LINES);
        let poll_step = timeout
            .min(Duration::from_millis(100))
            .max(Duration::from_millis(10));

        while start_time.elapsed() < timeout {
            if shutting_down.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(SupervisorError::ShuttingDown);
            }
            drain_stderr_capped(stderr_rx, &mut stderr_lines);
            match stdout_rx.recv_timeout(poll_step) {
                Ok(line) => {
                    if let Some(parsed) = parse_handshake_line(&line) {
                        let payload = parsed?;
                        #[cfg(all(windows, debug_assertions))]
                        let job_pids = query_debug_job_pids(job);
                        #[cfg(not(all(windows, debug_assertions)))]
                        let job_pids: Option<Vec<u32>> = None;
                        validate_handshake_payload(&payload, child.id(), job_pids.as_deref())?;
                        return Ok(EngineEndpoint {
                            port: payload.port,
                            token: token.to_owned(),
                            pid: payload.pid,
                            base_url: format!("http://127.0.0.1:{}/api/v1", payload.port),
                            version: payload.version,
                        });
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    if shutting_down.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                        return Err(SupervisorError::ShuttingDown);
                    }
                    if let Ok(Some(status)) = child.try_wait() {
                        return Err(SupervisorError::PrematureExit {
                            status,
                            stderr: drain_join(stderr_rx, &mut stderr_lines),
                        });
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    let stderr = drain_join(stderr_rx, &mut stderr_lines);
                    if let Ok(Some(status)) = child.wait_timeout(Duration::from_millis(200)) {
                        return Err(SupervisorError::PrematureExit { status, stderr });
                    }
                    return Err(SupervisorError::StdoutClosed(stderr));
                }
            }
        }

        Err(SupervisorError::HandshakeTimeout(drain_join(
            stderr_rx,
            &mut stderr_lines,
        )))
    }
}

/// Drain queued stderr lines into a bounded `VecDeque` capped at `MAX_HANDSHAKE_STDERR_LINES`.
pub fn drain_stderr_capped(stderr_rx: &Receiver<String>, buf: &mut VecDeque<String>) {
    while let Ok(err_line) = stderr_rx.try_recv() {
        if buf.len() == MAX_HANDSHAKE_STDERR_LINES {
            buf.pop_front();
        }
        buf.push_back(err_line);
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            if matches!(child.try_wait(), Ok(None)) {
                let _ = loopback_agent(Duration::from_millis(500))
                    .post(&format!(
                        "http://127.0.0.1:{}/api/v1/system/shutdown",
                        self.endpoint.port
                    ))
                    .header("Authorization", &format!("Bearer {}", self.endpoint.token))
                    .send_empty();

                if child
                    .wait_timeout(GRACEFUL_SHUTDOWN_WAIT)
                    .ok()
                    .flatten()
                    .is_none()
                {
                    #[cfg(windows)]
                    {
                        let _ = self.job.take();
                    }
                    let _ = child.kill();
                }
            }
            let _ = child.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_join_caps_lines_and_joins_with_newlines() {
        let (tx, rx) = channel();
        for i in 0..(MAX_HANDSHAKE_STDERR_LINES + 5) {
            assert!(tx.send(format!("err-{i}")).is_ok());
        }
        drop(tx);
        let mut buf = VecDeque::with_capacity(MAX_HANDSHAKE_STDERR_LINES);
        let joined = drain_join(&rx, &mut buf);
        let lines: Vec<&str> = joined.lines().collect();
        assert_eq!(lines.len(), MAX_HANDSHAKE_STDERR_LINES);
        assert_eq!(lines.first().copied(), Some("err-5"));
        assert_eq!(
            lines.last().copied(),
            Some(format!("err-{}", MAX_HANDSHAKE_STDERR_LINES + 4).as_str())
        );
    }

    #[test]
    fn kill_and_wait_terminates_running_child() -> Result<(), std::io::Error> {
        #[cfg(windows)]
        let mut child = Command::new("ping")
            .args(["-n", "10", "127.0.0.1"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        #[cfg(not(windows))]
        let mut child = Command::new("sleep")
            .arg("10")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        kill_and_wait(&mut child);
        assert!(matches!(child.try_wait(), Ok(Some(_))));
        Ok(())
    }

    #[test]
    fn validate_handshake_payload_rejects_zero_port_zero_pid_and_mismatched_pid() {
        let zero_port = ReadyPayload {
            port: 0,
            pid: 4242,
            version: "0.9.0".to_string(),
        };
        assert!(matches!(
            validate_handshake_payload(&zero_port, 4242, None),
            Err(SupervisorError::InvalidHandshake(msg)) if msg.contains("port 0")
        ));

        let zero_pid = ReadyPayload {
            port: 8123,
            pid: 0,
            version: "0.9.0".to_string(),
        };
        assert!(matches!(
            validate_handshake_payload(&zero_pid, 0, Some(&[0])),
            Err(SupervisorError::InvalidHandshake(msg)) if msg.contains("pid 0")
        ));

        let mismatched = ReadyPayload {
            port: 8123,
            pid: 9999,
            version: "0.9.0".to_string(),
        };
        assert!(matches!(
            validate_handshake_payload(&mismatched, 4242, None),
            Err(SupervisorError::InvalidHandshake(msg)) if msg.contains("9999") && msg.contains("4242")
        ));
        assert!(matches!(
            validate_handshake_payload(&mismatched, 4242, Some(&[4242, 4243])),
            Err(SupervisorError::InvalidHandshake(_))
        ));

        let matching = ReadyPayload {
            port: 8123,
            pid: 4242,
            version: "0.9.0".to_string(),
        };
        assert!(validate_handshake_payload(&matching, 4242, None).is_ok());

        let job_member = ReadyPayload {
            port: 8123,
            pid: 4243,
            version: "0.9.0".to_string(),
        };
        assert!(validate_handshake_payload(&job_member, 4242, Some(&[4242, 4243])).is_ok());
    }

    #[test]
    fn await_handshake_rejects_port_zero_and_mismatched_pid_and_accepts_child_pid(
    ) -> Result<(), std::io::Error> {
        #[cfg(windows)]
        let mut child = Command::new("ping")
            .args(["-n", "10", "127.0.0.1"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        #[cfg(not(windows))]
        let mut child = Command::new("sleep")
            .arg("10")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;

        let child_pid = child.id();
        let (_err_tx, err_rx) = channel::<String>();

        let (tx_zero, rx_zero) = channel::<String>();
        let _ = tx_zero.send(format!(
            r#"FUSED_READY {{"port": 0, "pid": {child_pid}, "version": "0.9.0"}}"#
        ));
        let res_zero = Supervisor::await_handshake(
            &mut child,
            #[cfg(all(windows, debug_assertions))]
            None,
            &rx_zero,
            &err_rx,
            "tok",
            Duration::from_secs(1),
            None,
        );
        assert!(matches!(
            res_zero,
            Err(SupervisorError::InvalidHandshake(ref msg)) if msg.contains("port 0")
        ));

        let wrong_pid = child_pid.saturating_add(1).max(1);
        let (tx_bad_pid, rx_bad_pid) = channel::<String>();
        let _ = tx_bad_pid.send(format!(
            r#"FUSED_READY {{"port": 51234, "pid": {wrong_pid}, "version": "0.9.0"}}"#
        ));
        let res_bad_pid = Supervisor::await_handshake(
            &mut child,
            #[cfg(all(windows, debug_assertions))]
            None,
            &rx_bad_pid,
            &err_rx,
            "tok",
            Duration::from_secs(1),
            None,
        );
        assert!(matches!(
            res_bad_pid,
            Err(SupervisorError::InvalidHandshake(ref msg)) if msg.contains(&wrong_pid.to_string())
        ));

        let (tx_ok, rx_ok) = channel::<String>();
        let _ = tx_ok.send(format!(
            r#"FUSED_READY {{"port": 51234, "pid": {child_pid}, "version": "0.9.0"}}"#
        ));
        let res_ok = Supervisor::await_handshake(
            &mut child,
            #[cfg(all(windows, debug_assertions))]
            None,
            &rx_ok,
            &err_rx,
            "tok",
            Duration::from_secs(1),
            None,
        );
        kill_and_wait(&mut child);
        let ep = res_ok.expect("matching child pid and nonzero port must succeed");
        assert_eq!(ep.port, 51234);
        assert_eq!(ep.pid, child_pid);
        assert_eq!(ep.base_url, "http://127.0.0.1:51234/api/v1");
        Ok(())
    }
}
