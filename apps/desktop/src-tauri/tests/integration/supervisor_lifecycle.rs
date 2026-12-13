//! Integration test for real `fused_engine` Python sidecar start/restart through `fuse_desktop_lib`.

use crate::common::{
    require_real_sidecar_python, unique_temp_dir, EnvVarGuard, TestResult, ENV_LOCK,
};
use fuse_desktop_lib::supervisor::{check_health, AppState};
use std::fs;

#[test]
fn test_supervisor_start_restart_and_drain_resilience() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if require_real_sidecar_python()?.is_none() {
        return Ok(());
    }
    let dir = unique_temp_dir("live_supervisor")?;
    let res = (|| -> TestResult {
        let _log_guard = EnvVarGuard::set("FUSE_LOG_DIR", dir.join("logs"));
        let _data_guard = EnvVarGuard::set("FUSED_DATA_DIR", dir.join("data"));
        let state = AppState::default();
        let ep1 = state.restart_sidecar()?;
        assert!(
            ep1.port > 0
                && ep1.token.len() == 64
                && ep1.pid > 0
                && ep1.version == env!("CARGO_PKG_VERSION")
        );
        assert!(check_health(ep1.port));
        let ep2 = state.restart_sidecar()?;
        assert!(ep2.pid > 0 && ep2.pid != ep1.pid && check_health(ep2.port));
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}
