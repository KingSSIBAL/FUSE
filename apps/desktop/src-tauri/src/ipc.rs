//! Tauri IPC command handlers and `tauri-specta` TypeScript binding builder.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::boot_log::format_utc_now;
use crate::diagnostics::{build_diagnostics_bundle, resolve_confined_diagnostics_output_path};
use crate::paths::{is_noninteractive, resolve_diagnostics_export_dir, resolve_logs_dir};
use crate::supervisor::{
    AppState, EngineEndpoint, EngineRestarted, EngineWatchdogTripped, SupervisorError,
};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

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
/// In interactive desktop sessions, the destination `.zip` path is always chosen through a native
/// Rust Save File dialog (`output_path` must be `None`; returns `Ok(None)` if cancelled).
/// In explicit headless test mode (`FUSE_NONINTERACTIVE=1`), `output_path` is required and must
/// resolve strictly inside the approved diagnostics export directory (`FUSE_DIAGNOSTICS_EXPORT_DIR`
/// or the parent of `FUSE_LOG_DIR`) with no symlink/reparse traversal.
///
/// # Errors
/// Returns an error string if the state lock is poisoned, the requested path is unapproved,
/// or writing the `.zip` archive fails.
#[tauri::command]
#[specta::specta]
pub async fn export_diagnostics_bundle<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    output_path: Option<String>,
    state: tauri::State<'_, AppState>,
) -> Result<Option<String>, String> {
    let ep = state
        .endpoint
        .read()
        .map_err(|_| SupervisorError::LockPoisoned.to_string())?
        .clone();
    let noninteractive = is_noninteractive();
    tauri::async_runtime::spawn_blocking(move || {
        let target = if noninteractive {
            let raw = output_path.ok_or_else(|| {
                "outputPath is required in FUSE_NONINTERACTIVE=1 mode".to_string()
            })?;
            let allowed_root = resolve_diagnostics_export_dir();
            resolve_confined_diagnostics_output_path(Path::new(&raw), &allowed_root)
                .map_err(|e| e.to_string())?
        } else {
            if output_path.is_some() {
                return Err(
                    "Explicit outputPath is only permitted in FUSE_NONINTERACTIVE=1 mode"
                        .to_string(),
                );
            }
            let (_, timestamp_utc) = format_utc_now();
            let date_prefix = timestamp_utc.get(..10).unwrap_or("bundle");
            let default_name = format!("fuse-diagnostics-{date_prefix}.zip");
            let Some(picked) = tauri_plugin_dialog::DialogExt::dialog(&app)
                .file()
                .set_title("Export PII-Redacted Support Bundle")
                .set_file_name(&default_name)
                .add_filter("ZIP Archive", &["zip"])
                .blocking_save_file()
            else {
                return Ok(None);
            };
            picked.into_path().map_err(|e| e.to_string())?
        };
        build_diagnostics_bundle(&target, &resolve_logs_dir(), ep.as_ref())
            .map(|p| Some(p.to_string_lossy().into_owned()))
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Construct the typed `tauri-specta` IPC builder registering all desktop shell commands and events.
#[must_use]
pub fn specta_builder<R: tauri::Runtime>() -> tauri_specta::Builder<R> {
    tauri_specta::Builder::<R>::new()
        .commands(tauri_specta::collect_commands![
            get_engine_endpoint,
            restart_engine::<tauri::Wry>,
            export_diagnostics_bundle::<tauri::Wry>,
        ])
        .events(tauri_specta::collect_events![
            EngineRestarted,
            EngineWatchdogTripped,
        ])
}

/// Export auto-generated TypeScript IPC bindings to `output`.
///
/// # Errors
///
/// Returns an error string if TypeScript generation or writing to `output` fails.
#[cfg(feature = "ts-export")]
pub fn export_ts_bindings(output: &Path) -> Result<(), String> {
    specta_builder::<tauri::Wry>()
        .export(specta_typescript::Typescript::default(), output)
        .map_err(|e| e.to_string())
}
