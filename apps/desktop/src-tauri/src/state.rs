//! Shared desktop shell state, typed errors, endpoint metadata, and `tauri-specta` events.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::supervisor::Supervisor;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::ExitStatus;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restart_with_guard_rejects_when_shutting_down() {
        let state = AppState::default();
        state.shutting_down.store(true, Ordering::SeqCst);
        let err = state
            .restart_sidecar()
            .expect_err("must reject during shutdown");
        assert!(matches!(err, SupervisorError::ShuttingDown));
    }
}
