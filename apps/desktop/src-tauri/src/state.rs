//! Shared desktop shell state and `tauri-specta` typed events.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub use fuse_shell_core::state::{AppState, EngineEndpoint, SupervisorError};

use serde::{Deserialize, Serialize};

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
