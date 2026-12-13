//! Sidecar supervisor compatibility facade re-exporting `fuse_shell_core::supervisor`
//! alongside Tauri IPC commands and typed `tauri-specta` events.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub use crate::ipc::{export_diagnostics_bundle, get_engine_endpoint, restart_engine};
pub use crate::state::{EngineRestarted, EngineWatchdogTripped};
pub use fuse_shell_core::supervisor::*;
