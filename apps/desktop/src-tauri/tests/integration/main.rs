//! Consolidated mock/unit-style integration test binary for the FUSE Rust desktop shell.
//! Keeps `tests/ipc_real_sidecar.rs` as a separate binary so mock tests link once.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

#[path = "../common/mod.rs"]
mod common;

mod close_guard_jobs;
mod diagnostics_bundle;
mod ipc_commands;
mod ipc_watchdog;
mod proptest_invariants;
mod shell_config;
mod supervisor_lifecycle;
mod supervisor_shutdown;
mod watchdog_lifecycle;
mod webview2_ltsc;
