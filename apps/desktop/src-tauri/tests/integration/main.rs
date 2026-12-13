//! Consolidated Tauri/IPC integration test binary for the FUSE Rust desktop shell.
//! Keeps `tests/ipc_real_sidecar.rs` as a separate binary so mock tests link once.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

#[path = "../common/mod.rs"]
mod common;

mod ipc_commands;
mod ipc_watchdog;
mod shell_config;
mod supervisor_lifecycle;
