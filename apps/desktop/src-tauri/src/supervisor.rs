//! Python Sidecar Supervisor and Windows Job Object Kernel Management.
//!
//! Spawns the FUSE Python engine in a Windows Job Object configured with
//! `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` to guarantee 0 orphaned processes.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::resolve_logs_dir;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write as _};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tracing_appender::rolling::{RollingFileAppender, Rotation};
use wait_timeout::ChildExt;

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

pub const MAX_HANDSHAKE_STDERR_LINES: usize = 50;
/// Graceful shutdown wait on `Supervisor::drop` (exceeds Python `JobManager` 2s cancel window).
pub const GRACEFUL_SHUTDOWN_WAIT: Duration = Duration::from_secs(3);

/// Lightweight summary of an active (`running` or `queued`) Python engine job.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct ActiveJobSummary {
    pub id: String,
    pub kind: String,
    pub status: String,
}

#[derive(Debug, Deserialize)]
struct ActiveJobsPage {
    #[serde(default)]
    items: Vec<ActiveJobSummary>,
}

/// Typed errors emitted by the sidecar supervisor and diagnostics subsystem.
#[derive(Debug, thiserror::Error)]
pub enum SupervisorError {
    #[cfg(windows)]
    #[error("Windows Job Object error: {0}")]
    JobObject(#[from] win32job::JobError),
    #[error("Failed to spawn Python sidecar ({path}): {source}")]
    Spawn {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Failed to capture sidecar {0}")]
    MissingPipe(&'static str),
    #[error("Malformed FUSED_READY JSON: {source}: '{raw}'")]
    MalformedHandshake {
        raw: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("Python sidecar exited prematurely with status {status}. Stderr: {stderr}")]
    PrematureExit { status: ExitStatus, stderr: String },
    #[error("Python sidecar closed stdout pipe unexpectedly. Stderr: {0}")]
    StdoutClosed(String),
    #[error("Timed out waiting for FUSED_READY handshake after 20s. Stderr: {0}")]
    HandshakeTimeout(String),
    #[error("Application state lock poisoned")]
    LockPoisoned,
    #[error("Python engine is not ready yet")]
    NotReady,
    #[error("Diagnostics I/O error: {0}")]
    DiagnosticsIo(#[from] std::io::Error),
    #[error("Diagnostics bundle error: {0}")]
    DiagnosticsSubprocess(String),
}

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
    "0.2.0".to_string()
}

/// Endpoint metadata exposed to Tauri IPC and frontend webview.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, specta::Type)]
pub struct EngineEndpoint {
    pub port: u16,
    pub token: String,
    pub pid: u32,
    pub base_url: String,
    pub version: String,
}

/// Managed application state for the desktop shell.
#[derive(Default)]
pub struct AppState {
    pub endpoint: Arc<RwLock<Option<EngineEndpoint>>>,
    pub supervisor: Arc<Mutex<Option<Supervisor>>>,
}

impl AppState {
    /// Restart the Python engine sidecar under the supervisor mutex.
    ///
    /// # Errors
    ///
    /// Returns an error if the supervisor lock is poisoned or starting the new sidecar fails.
    pub fn restart_sidecar(&self) -> Result<EngineEndpoint, SupervisorError> {
        let mut sup_guard = self
            .supervisor
            .lock()
            .map_err(|_| SupervisorError::LockPoisoned)?;
        Self::restart_with_guard(&mut sup_guard, &self.endpoint)
    }

    /// Restart the sidecar given an already-acquired supervisor guard.
    ///
    /// # Errors
    ///
    /// Returns an error if starting the new sidecar fails.
    pub fn restart_with_guard(
        sup_guard: &mut Option<Supervisor>,
        endpoint: &RwLock<Option<EngineEndpoint>>,
    ) -> Result<EngineEndpoint, SupervisorError> {
        if let Ok(mut g) = endpoint.write() {
            *g = None;
        }
        *sup_guard = None;
        let new_sup = Supervisor::start()?;
        let ep = new_sup.endpoint.clone();
        if let Ok(mut g) = endpoint.write() {
            *g = Some(ep.clone());
        }
        *sup_guard = Some(new_sup);
        Ok(ep)
    }
}

/// Tauri IPC command to retrieve the active Python engine endpoint.
///
/// # Errors
///
/// Returns an error if the lock is poisoned or the engine is not ready yet.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn get_engine_endpoint(state: tauri::State<'_, AppState>) -> Result<EngineEndpoint, String> {
    state
        .endpoint
        .read()
        .map_err(|_| SupervisorError::LockPoisoned.to_string())?
        .clone()
        .ok_or_else(|| SupervisorError::NotReady.to_string())
}

/// Tauri IPC command to safely restart the Python engine sidecar (BUG-42).
///
/// # Errors
///
/// Returns an error if the supervisor lock is poisoned or restarting fails.
#[tauri::command]
#[specta::specta]
pub async fn restart_engine<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    state: tauri::State<'_, AppState>,
) -> Result<EngineEndpoint, String> {
    let (sup, ep_lock) = (Arc::clone(&state.supervisor), Arc::clone(&state.endpoint));
    let ep = tauri::async_runtime::spawn_blocking(move || {
        let mut guard = sup.lock().map_err(|_| SupervisorError::LockPoisoned)?;
        AppState::restart_with_guard(&mut guard, &ep_lock)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    let _ = tauri::Emitter::emit(&app, "engine-restarted", &ep);
    Ok(ep)
}

/// Tauri IPC command to export a PII-redacted `.zip` diagnostic bundle.
///
/// # Errors
/// Returns an error string if the state lock is poisoned or writing the `.zip` archive fails.
#[tauri::command]
#[specta::specta]
pub async fn export_diagnostics_bundle(
    output_path: String,
    state: tauri::State<'_, AppState>,
) -> Result<String, String> {
    let ep = state
        .endpoint
        .read()
        .map_err(|_| SupervisorError::LockPoisoned.to_string())?
        .clone();
    tauri::async_runtime::spawn_blocking(move || {
        crate::build_diagnostics_bundle(
            std::path::Path::new(&output_path),
            &resolve_logs_dir(),
            ep.as_ref(),
        )
        .map(|p| p.to_string_lossy().into_owned())
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Generate a cryptographically random 256-bit hex token (64 characters).
#[must_use]
pub fn generate_secret_token() -> String {
    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    hex::encode(bytes)
}

/// Resolve the Python executable path across environments.
#[must_use]
pub fn resolve_python_path() -> PathBuf {
    if let Some(p) = std::env::var("FUSED_PYTHON_PATH")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.exists())
    {
        return p;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(b) = exe
            .parent()
            .map(|p| p.join("python/python.exe"))
            .filter(|p| p.exists())
        {
            return b;
        }
        #[cfg(debug_assertions)]
        if let Some(v) = exe
            .ancestors()
            .skip(1)
            .map(|a| a.join("engine/.venv/Scripts/python.exe"))
            .find(|p| p.exists())
        {
            return v;
        }
    }
    for rel in [
        "engine/.venv/Scripts/python.exe",
        "../engine/.venv/Scripts/python.exe",
        "../../engine/.venv/Scripts/python.exe",
        "../../../engine/.venv/Scripts/python.exe",
    ] {
        let p = PathBuf::from(rel);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(if cfg!(windows) {
        "python.exe"
    } else {
        "python3"
    })
}

/// Resolve the bundled resources directory across portable and dev layouts.
#[must_use]
pub fn resolve_resources_dir() -> PathBuf {
    if let Some(p) = std::env::var("FUSE_RESOURCES_DIR")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.exists())
    {
        return p;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(c) = exe
            .ancestors()
            .skip(1)
            .map(|a| a.join("resources"))
            .find(|p| p.exists())
        {
            return c;
        }
    }
    [
        "resources",
        "../resources",
        "../../resources",
        "../../../resources",
    ]
    .into_iter()
    .map(PathBuf::from)
    .find(|p| p.exists())
    .unwrap_or_else(|| PathBuf::from("resources"))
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

/// Sidecar supervisor managing child process lifecycle and RAII `win32job::Job` (`C-13`).
pub struct Supervisor {
    pub endpoint: EngineEndpoint,
    #[cfg(windows)]
    pub job: Option<win32job::Job>,
    child: Option<Child>,
}

/// Build a `ureq::Agent` for loopback `127.0.0.1` calls with env proxy resolution disabled so
/// `HTTP_PROXY`/`ALL_PROXY` never leaks `Bearer <FUSED_TOKEN>` off-box or breaks loopback probes.
#[must_use]
pub(crate) fn loopback_agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .proxy(None)
        .build()
        .new_agent()
}

/// Probe `GET /api/v1/health` on the local sidecar port via `ureq` with a 2-second timeout.
#[must_use]
pub fn check_health(port: u16) -> bool {
    loopback_agent(Duration::from_secs(2))
        .get(&format!("http://127.0.0.1:{port}/api/v1/health"))
        .call()
        .is_ok_and(|resp| resp.status().as_u16() == 200)
}

fn fetch_jobs_by_status(
    agent: &ureq::Agent,
    endpoint: &EngineEndpoint,
    status_filter: &str,
) -> Option<Vec<ActiveJobSummary>> {
    let mut resp = agent
        .get(&format!(
            "{}/jobs?status={status_filter}&limit=50",
            endpoint.base_url
        ))
        .header("Authorization", &format!("Bearer {}", endpoint.token))
        .call()
        .ok()?;
    if resp.status().as_u16() != 200 {
        return None;
    }
    resp.body_mut()
        .read_json::<ActiveJobsPage>()
        .ok()
        .map(|page| page.items)
}

/// Query active (`running` and `queued`) jobs from the local Python sidecar.
/// Returns an empty list if no project is open or the sidecar is unreachable.
#[must_use]
pub fn fetch_active_jobs(endpoint: &EngineEndpoint, timeout: Duration) -> Vec<ActiveJobSummary> {
    let agent = loopback_agent(timeout);
    let Some(mut jobs) = fetch_jobs_by_status(&agent, endpoint, "running") else {
        return Vec::new();
    };
    if let Some(queued) = fetch_jobs_by_status(&agent, endpoint, "queued") {
        for job in queued {
            if !jobs.iter().any(|existing| existing.id == job.id) {
                jobs.push(job);
            }
        }
    }
    jobs
}

/// Request cancellation for all `jobs` and wait up to `drain_timeout` for them to finish cleanly.
/// Returns `true` when no active jobs remain before the deadline.
#[must_use]
pub fn cancel_and_drain_jobs(
    endpoint: &EngineEndpoint,
    jobs: &[ActiveJobSummary],
    drain_timeout: Duration,
) -> bool {
    if jobs.is_empty() {
        return true;
    }
    let cancel_agent = loopback_agent(Duration::from_millis(500));
    // Cancel queued jobs before running jobs so the FIFO worker cannot dequeue another job mid-drain.
    for job in jobs
        .iter()
        .filter(|j| j.status != "running")
        .chain(jobs.iter().filter(|j| j.status == "running"))
    {
        let _ = cancel_agent
            .post(&format!("{}/jobs/{}/cancel", endpoint.base_url, job.id))
            .header("Authorization", &format!("Bearer {}", endpoint.token))
            .send_empty();
    }
    let deadline = Instant::now() + drain_timeout;
    loop {
        if fetch_active_jobs(endpoint, Duration::from_millis(500)).is_empty() {
            return true;
        }
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return false;
        };
        std::thread::sleep(rem.min(Duration::from_millis(100)));
    }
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
        #[cfg(windows)]
        let job = create_kill_on_close_job()?;

        let token = generate_secret_token();
        let python_path = resolve_python_path();
        let logs_dir = resolve_logs_dir();
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(std::path::Path::to_path_buf))
            .unwrap_or_else(|| PathBuf::from("."));
        let app_data_dir = std::env::var("FUSED_DATA_DIR")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map_or_else(
                || {
                    dirs::config_dir()
                        .unwrap_or_else(std::env::temp_dir)
                        .join("FUSE")
                },
                PathBuf::from,
            );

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
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW (C-18)

        let mut child = cmd.spawn().map_err(|source| SupervisorError::Spawn {
            path: python_path,
            source,
        })?;

        #[cfg(windows)]
        assign_process_to_job(&job, &child).inspect_err(|_| kill_and_wait(&mut child))?;

        let stdout = child
            .stdout
            .take()
            .ok_or(SupervisorError::MissingPipe("stdout"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or(SupervisorError::MissingPipe("stderr"))?;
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

        let stderr_token = token.clone();
        std::thread::spawn(move || {
            let mut boot_log = RollingFileAppender::builder()
                .rotation(Rotation::DAILY)
                .filename_prefix("sidecar_boot.log")
                .max_log_files(7)
                .build(&logs_dir)
                .ok();
            let mut reader = BufReader::new(stderr);
            let mut buf = Vec::new();
            while let Some(line) = read_lossy_line(&mut reader, &mut buf) {
                let scrubbed = line.replace(&stderr_token, "[REDACTED_TOKEN]");
                if let Some(ref mut appender) = boot_log {
                    let _ = writeln!(appender, "{scrubbed}");
                    let _ = appender.flush();
                }
                eprintln!("[engine:stderr] {scrubbed}");
                let _ = stderr_tx.send(scrubbed);
            }
        });

        let endpoint = Self::await_handshake(&mut child, &stdout_rx, &stderr_rx, &token, timeout)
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
        stdout_rx: &Receiver<String>,
        stderr_rx: &Receiver<String>,
        token: &str,
        timeout: Duration,
    ) -> Result<EngineEndpoint, SupervisorError> {
        let start_time = Instant::now();
        let mut stderr_lines = VecDeque::with_capacity(MAX_HANDSHAKE_STDERR_LINES);
        let poll_step = timeout
            .min(Duration::from_millis(100))
            .max(Duration::from_millis(10));

        while start_time.elapsed() < timeout {
            drain_stderr_capped(stderr_rx, &mut stderr_lines);
            match stdout_rx.recv_timeout(poll_step) {
                Ok(line) => {
                    if let Some(parsed) = parse_handshake_line(&line) {
                        let payload = parsed?;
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
}
