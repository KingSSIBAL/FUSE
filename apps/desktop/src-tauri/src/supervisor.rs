//! Python Sidecar Supervisor and Windows Job Object Kernel Management.
//!
//! Spawns the FUSE Python engine in a Windows Job Object configured with
//! `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` to guarantee 0 orphaned processes.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::{format_utc_now, resolve_logs_dir};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, RwLock};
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
const ACTIVE_JOBS_PAGE_LIMIT: usize = 1000;

const BOOT_LOG_PREFIX: &str = "sidecar_boot.log";
const MAX_BOOT_LOG_FILES: usize = 7;

/// Lightweight summary of an active (`running` or `queued`) Python engine job.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct ActiveJobSummary {
    pub id: String,
    pub kind: String,
    pub status: String,
}

#[derive(Debug, Deserialize)]
struct ActiveJobsPage {
    #[serde(default, alias = "items")]
    rows: Vec<ActiveJobSummary>,
    #[serde(default)]
    total: usize,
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
    #[error("Application is shutting down")]
    ShuttingDown,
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
    env!("CARGO_PKG_VERSION").to_string()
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

/// Typed Tauri event emitted whenever the Python engine sidecar restarts.
#[derive(
    Debug, Clone, Serialize, Deserialize, PartialEq, Eq, specta::Type, tauri_specta::Event,
)]
pub struct EngineRestarted(pub EngineEndpoint);

/// Typed Tauri event emitted when the health watchdog circuit breaker trips.
#[derive(
    Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, specta::Type, tauri_specta::Event,
)]
pub struct EngineWatchdogTripped(pub u32);

/// Managed application state for the desktop shell.
#[derive(Default)]
pub struct AppState {
    pub endpoint: Arc<RwLock<Option<EngineEndpoint>>>,
    pub supervisor: Arc<Mutex<Option<Supervisor>>>,
    pub shutting_down: Arc<AtomicBool>,
    pub manual_restart_gen: Arc<AtomicU64>,
}

impl AppState {
    /// Restart the Python engine sidecar under the supervisor mutex and advance `manual_restart_gen`.
    ///
    /// # Errors
    ///
    /// Returns an error if the supervisor lock is poisoned, shutdown is in progress, or starting
    /// the new sidecar fails.
    pub fn restart_sidecar(&self) -> Result<EngineEndpoint, SupervisorError> {
        let mut sup_guard = self
            .supervisor
            .lock()
            .map_err(|_| SupervisorError::LockPoisoned)?;
        let ep = Self::restart_with_guard(&mut sup_guard, &self.endpoint, &self.shutting_down)?;
        self.manual_restart_gen.fetch_add(1, Ordering::Release);
        Ok(ep)
    }

    /// Restart the sidecar given an already-acquired supervisor guard while respecting `shutting_down`.
    ///
    /// # Errors
    ///
    /// Returns an error if `shutting_down` is set or starting the new sidecar fails.
    pub fn restart_with_guard(
        sup_guard: &mut Option<Supervisor>,
        endpoint: &RwLock<Option<EngineEndpoint>>,
        shutting_down: &AtomicBool,
    ) -> Result<EngineEndpoint, SupervisorError> {
        if shutting_down.load(Ordering::Acquire) {
            return Err(SupervisorError::ShuttingDown);
        }
        if let Ok(mut g) = endpoint.write() {
            *g = None;
        }
        *sup_guard = None;
        if shutting_down.load(Ordering::Acquire) {
            return Err(SupervisorError::ShuttingDown);
        }
        let new_sup = Supervisor::start_with_timeout_and_shutdown(
            Duration::from_secs(20),
            Some(shutting_down),
        )?;
        if shutting_down.load(Ordering::Acquire) {
            drop(new_sup);
            return Err(SupervisorError::ShuttingDown);
        }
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
    let (sup, ep_lock, shutting_down, restart_gen) = (
        Arc::clone(&state.supervisor),
        Arc::clone(&state.endpoint),
        Arc::clone(&state.shutting_down),
        Arc::clone(&state.manual_restart_gen),
    );
    tauri::async_runtime::spawn_blocking(move || {
        let mut guard = sup.lock().map_err(|_| SupervisorError::LockPoisoned)?;
        let ep = AppState::restart_with_guard(&mut guard, &ep_lock, &shutting_down)?;
        restart_gen.fetch_add(1, Ordering::Release);
        let _ = tauri_specta::Event::emit(&EngineRestarted(ep.clone()), &app);
        Ok::<EngineEndpoint, SupervisorError>(ep)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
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
        crate::build_diagnostics_bundle(Path::new(&output_path), &resolve_logs_dir(), ep.as_ref())
            .map(|p| p.to_string_lossy().into_owned())
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Generate a cryptographically random 256-bit hex token (64 characters).
#[must_use]
pub fn generate_secret_token() -> String {
    use std::fmt::Write;
    let mut bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut bytes);
    bytes.iter().fold(String::with_capacity(64), |mut acc, b| {
        let _ = write!(acc, "{b:02x}");
        acc
    })
}

fn resolve_release_python_path(exe: Option<&Path>) -> PathBuf {
    exe.and_then(Path::parent)
        .map_or_else(PathBuf::new, |p| p.join("python").join("python.exe"))
}

fn resolve_release_resources_dir(exe: Option<&Path>) -> PathBuf {
    exe.and_then(Path::parent)
        .map_or_else(|| PathBuf::from("resources"), |p| p.join("resources"))
}

/// Resolve the Python executable path across portable release and dev environments.
#[must_use]
pub fn resolve_python_path() -> PathBuf {
    #[cfg(debug_assertions)]
    {
        if let Some(p) = std::env::var("FUSED_PYTHON_PATH")
            .ok()
            .map(PathBuf::from)
            .filter(|p| p.exists())
        {
            return p;
        }
        let exe = std::env::current_exe().ok();
        let bundled = resolve_release_python_path(exe.as_deref());
        if !bundled.as_os_str().is_empty() && bundled.exists() {
            return bundled;
        }
        if let Some(v) = exe
            .as_deref()
            .into_iter()
            .flat_map(|e| e.ancestors().skip(1))
            .map(|a| {
                a.join("engine")
                    .join(".venv")
                    .join("Scripts")
                    .join("python.exe")
            })
            .find(|p| p.exists())
        {
            return v;
        }
        for depth in 0..=3 {
            let mut p = PathBuf::new();
            for _ in 0..depth {
                p.push("..");
            }
            p.push("engine");
            p.push(".venv");
            p.push("Scripts");
            p.push("python.exe");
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
    #[cfg(not(debug_assertions))]
    {
        let exe = std::env::current_exe().ok();
        resolve_release_python_path(exe.as_deref())
    }
}

/// Resolve the bundled resources directory across portable release and dev layouts.
#[must_use]
pub fn resolve_resources_dir() -> PathBuf {
    #[cfg(debug_assertions)]
    {
        if let Some(p) = std::env::var("FUSE_RESOURCES_DIR")
            .ok()
            .map(PathBuf::from)
            .filter(|p| p.exists())
        {
            return p;
        }
        let exe = std::env::current_exe().ok();
        let portable = resolve_release_resources_dir(exe.as_deref());
        if portable.exists() {
            return portable;
        }
        if let Some(anc) = exe
            .as_deref()
            .into_iter()
            .flat_map(|e| e.ancestors().skip(2))
            .map(|a| a.join("resources"))
            .find(|p| p.exists())
        {
            return anc;
        }
        if let Some(rel) = [
            "resources",
            "../resources",
            "../../resources",
            "../../../resources",
        ]
        .into_iter()
        .map(PathBuf::from)
        .find(|p| p.exists())
        {
            return rel;
        }
        portable
    }
    #[cfg(not(debug_assertions))]
    {
        let exe = std::env::current_exe().ok();
        resolve_release_resources_dir(exe.as_deref())
    }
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

struct DailyBootLogWriter {
    logs_dir: PathBuf,
    current_date: String,
    file: Option<File>,
}

impl DailyBootLogWriter {
    fn new(logs_dir: PathBuf) -> Self {
        let mut writer = Self {
            logs_dir,
            current_date: String::new(),
            file: None,
        };
        let (_, iso) = format_utc_now();
        writer.rotate_if_needed(&iso[..10]);
        writer
    }

    fn rotate_if_needed(&mut self, date: &str) {
        if self.current_date == date && self.file.is_some() {
            return;
        }
        let _ = fs::create_dir_all(&self.logs_dir);
        let path = self.logs_dir.join(format!("{BOOT_LOG_PREFIX}.{date}"));
        self.file = OpenOptions::new().create(true).append(true).open(path).ok();
        self.current_date.clear();
        self.current_date.push_str(date);
        prune_old_boot_logs(&self.logs_dir, MAX_BOOT_LOG_FILES);
    }

    fn write_line(&mut self, line: &str) {
        let (_, iso) = format_utc_now();
        self.rotate_if_needed(&iso[..10]);
        if let Some(ref mut f) = self.file {
            let _ = writeln!(f, "{line}");
            let _ = f.flush();
        }
    }
}

fn is_dated_boot_log(name: &str) -> bool {
    let Some(date) = name.strip_prefix("sidecar_boot.log.") else {
        return false;
    };
    date.len() == 10
        && date.as_bytes()[4] == b'-'
        && date.as_bytes()[7] == b'-'
        && date
            .bytes()
            .enumerate()
            .all(|(i, b)| matches!(i, 4 | 7) || b.is_ascii_digit())
}

fn prune_old_boot_logs(logs_dir: &Path, keep: usize) {
    let Ok(entries) = fs::read_dir(logs_dir) else {
        return;
    };
    let mut logs: Vec<(String, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter(|e| e.path().is_file())
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            is_dated_boot_log(&name).then(|| (name, e.path()))
        })
        .collect();
    if logs.len() <= keep {
        return;
    }
    logs.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, old_path) in logs.iter().take(logs.len() - keep) {
        let _ = fs::remove_file(old_path);
    }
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
    endpoint: &EngineEndpoint,
    status_filter: &str,
    timeout: Duration,
) -> Option<Vec<ActiveJobSummary>> {
    let deadline = Instant::now() + timeout;
    let mut offset = 0usize;
    let mut all_rows = Vec::new();
    loop {
        let remaining = deadline.checked_duration_since(Instant::now())?;
        if remaining.is_zero() {
            return None;
        }
        let agent = loopback_agent(remaining);
        let url = if offset == 0 {
            format!(
                "{}/jobs?status={status_filter}&limit={ACTIVE_JOBS_PAGE_LIMIT}",
                endpoint.base_url
            )
        } else {
            format!(
                "{}/jobs?status={status_filter}&offset={offset}&limit={ACTIVE_JOBS_PAGE_LIMIT}",
                endpoint.base_url
            )
        };
        let mut resp = agent
            .get(&url)
            .header("Authorization", &format!("Bearer {}", endpoint.token))
            .call()
            .ok()?;
        if resp.status().as_u16() != 200 {
            return None;
        }
        let page = resp.body_mut().read_json::<ActiveJobsPage>().ok()?;
        let fetched = page.rows.len();
        all_rows.extend(page.rows);
        if fetched < ACTIVE_JOBS_PAGE_LIMIT || offset + fetched >= page.total {
            return Some(all_rows);
        }
        offset += fetched;
    }
}

/// Try querying active (`running` and `queued`) jobs concurrently from the local Python sidecar.
/// Returns `None` if either status query fails or times out.
#[must_use]
pub fn try_fetch_active_jobs(
    endpoint: &EngineEndpoint,
    timeout: Duration,
) -> Option<Vec<ActiveJobSummary>> {
    let (running, queued) = std::thread::scope(|s| {
        let running_h = s.spawn(|| fetch_jobs_by_status(endpoint, "running", timeout));
        let queued_h = s.spawn(|| fetch_jobs_by_status(endpoint, "queued", timeout));
        (
            running_h.join().ok().flatten(),
            queued_h.join().ok().flatten(),
        )
    });
    let mut jobs = running?;
    for job in queued? {
        if !jobs.iter().any(|existing| existing.id == job.id) {
            jobs.push(job);
        }
    }
    Some(jobs)
}

/// Query active (`running` and `queued`) jobs from the local Python sidecar.
/// Returns an empty list if no project is open or the sidecar is unreachable.
#[must_use]
pub fn fetch_active_jobs(endpoint: &EngineEndpoint, timeout: Duration) -> Vec<ActiveJobSummary> {
    try_fetch_active_jobs(endpoint, timeout).unwrap_or_default()
}

/// Request cancellation for all `jobs` and wait up to `drain_timeout` for them to finish cleanly.
/// Returns `true` when both `running` and `queued` queries succeed with zero active jobs before
/// `drain_timeout`; keeps polling across transient HTTP errors or timeouts.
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
        if matches!(
            try_fetch_active_jobs(endpoint, Duration::from_millis(500)),
            Some(ref active) if active.is_empty()
        ) {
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
    use std::time::{SystemTime, UNIX_EPOCH};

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
    fn daily_boot_log_writer_rotates_by_date_and_retains_seven_files() -> Result<(), std::io::Error>
    {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("fuse_boot_log_unit_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let res = (|| -> Result<(), std::io::Error> {
            // Unrelated files and non-dated directories must never be deleted by retention pruning.
            fs::create_dir_all(dir.join("sidecar_boot.log.dir"))?;
            fs::write(dir.join("startup_error.log"), "keep")?;

            let mut writer = DailyBootLogWriter {
                logs_dir: dir.clone(),
                current_date: String::new(),
                file: None,
            };
            for day in 1..=9 {
                let date = format!("2026-10-{day:02}");
                writer.rotate_if_needed(&date);
                if let Some(ref mut f) = writer.file {
                    writeln!(f, "entry-{day}")?;
                }
            }
            drop(writer);

            let mut dated: Vec<String> = fs::read_dir(&dir)?
                .filter_map(Result::ok)
                .filter(|e| e.path().is_file())
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| is_dated_boot_log(n))
                .collect();
            dated.sort();
            assert_eq!(dated.len(), 7);
            assert_eq!(
                dated.first().map(String::as_str),
                Some("sidecar_boot.log.2026-10-03")
            );
            assert_eq!(
                dated.last().map(String::as_str),
                Some("sidecar_boot.log.2026-10-09")
            );
            assert!(dir.join("startup_error.log").is_file());
            assert!(dir.join("sidecar_boot.log.dir").is_dir());
            Ok(())
        })();
        let _ = fs::remove_dir_all(&dir);
        res
    }

    #[test]
    fn restart_with_guard_rejects_when_shutting_down() {
        let state = AppState::default();
        state.shutting_down.store(true, Ordering::SeqCst);
        let err = state
            .restart_sidecar()
            .expect_err("must reject during shutdown");
        assert!(matches!(err, SupervisorError::ShuttingDown));
    }

    #[test]
    fn release_resolvers_bind_strictly_to_exe_dir_and_fail_closed_when_missing() {
        let exe_dir = std::env::temp_dir().join("fuse_release_resolver_nonexistent");
        let exe = exe_dir.join("FUSE.exe");
        let py = resolve_release_python_path(Some(&exe));
        let res = resolve_release_resources_dir(Some(&exe));
        assert_eq!(py, exe_dir.join("python").join("python.exe"));
        #[cfg(windows)]
        assert!(
            !py.to_string_lossy().contains('/'),
            "Windows release python path must not contain forward slashes: {}",
            py.display()
        );
        assert_eq!(res, exe_dir.join("resources"));
        assert_eq!(resolve_release_python_path(None), PathBuf::new());
        assert_eq!(
            resolve_release_resources_dir(None),
            PathBuf::from("resources")
        );
        let spawn_err = Command::new(&py)
            .spawn()
            .map_err(|source| SupervisorError::Spawn {
                path: py.clone(),
                source,
            })
            .expect_err("missing bundled python must fail closed with SupervisorError::Spawn");
        assert!(matches!(spawn_err, SupervisorError::Spawn { path, .. } if path == py));
    }
}
