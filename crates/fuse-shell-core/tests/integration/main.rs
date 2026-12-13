//! Consolidated Tauri-free integration test binary for `fuse-shell-core`.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

#[path = "../common/mod.rs"]
mod common;

mod close_guard_jobs;
mod diagnostics_bundle;
mod proptest_invariants;
mod shell_paths;
mod supervisor_lifecycle;
mod supervisor_shutdown;
mod watchdog_lifecycle;
mod webview2_ltsc;
