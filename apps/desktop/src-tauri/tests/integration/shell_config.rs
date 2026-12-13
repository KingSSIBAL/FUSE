//! Integration tests for Tauri shell configuration, `tauri-specta` bindings, icons,
//! and Python probe fail-fast policy.

use crate::common::{
    require_python_interpreter, unique_temp_dir, EnvVarGuard, TestResult, ENV_LOCK,
};
#[cfg(feature = "ts-export")]
use fuse_desktop_lib::export_ts_bindings;
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

#[cfg(feature = "ts-export")]
#[test]
fn test_export_ts_bindings_exists_and_is_deterministic() -> TestResult {
    let bp = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../src/bindings.ts");
    assert!(bp.is_file(), "bindings.ts must exist on disk");
    let on_disk = fs::read_to_string(&bp)?;
    for sym in [
        "EngineEndpoint",
        "EngineRestarted",
        "EngineWatchdogTripped",
        "getEngineEndpoint",
        "restartEngine",
        "exportDiagnosticsBundle",
        "engineRestarted",
        "engineWatchdogTripped",
    ] {
        assert!(on_disk.contains(sym), "bindings.ts missing symbol {sym}");
    }
    let tmp1 = std::env::temp_dir().join(format!("fuse_specta_1_{}.ts", std::process::id()));
    let tmp2 = std::env::temp_dir().join(format!("fuse_specta_2_{}.ts", std::process::id()));
    export_ts_bindings(&tmp1)?;
    export_ts_bindings(&tmp2)?;
    let (first, second) = (fs::read_to_string(&tmp1)?, fs::read_to_string(&tmp2)?);
    let _ = (fs::remove_file(&tmp1), fs::remove_file(&tmp2));
    assert_eq!(
        on_disk, first,
        "src/bindings.ts drifted from specta_builder()"
    );
    assert_eq!(
        first, second,
        "tauri-specta bindings export must be deterministic"
    );
    Ok(())
}

#[test]
fn test_tauri_bundle_icons_exist_and_multi_res_ico_is_valid() -> TestResult {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let conf: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(manifest_dir.join("tauri.conf.json"))?)?;
    let icons = conf["bundle"]["icon"]
        .as_array()
        .ok_or("tauri.conf.json bundle.icon array must be configured")?;
    let configured: HashSet<&str> = icons.iter().filter_map(serde_json::Value::as_str).collect();
    for required in [
        "icons/32x32.png",
        "icons/128x128.png",
        "icons/128x128@2x.png",
        "icons/icon.png",
        "icons/icon.ico",
    ] {
        assert!(
            configured.contains(required),
            "Missing {required} in bundle.icon"
        );
        let icon_path = manifest_dir.join(required);
        assert!(
            icon_path.is_file(),
            "Icon file missing on disk: {}",
            icon_path.display()
        );
    }
    let ico_bytes = fs::read(manifest_dir.join("icons/icon.ico"))?;
    assert!(
        ico_bytes.len() > 4286,
        "icon.ico must not be the 4286-byte placeholder stub"
    );
    assert_eq!(&ico_bytes[0..4], &[0, 0, 1, 0], "Invalid ICO magic header");
    let count = usize::from(u16::from_le_bytes([ico_bytes[4], ico_bytes[5]]));
    assert!(
        count >= 5,
        "Expected >= 5 multi-DPI ICO frames, got {count}"
    );
    let mut widths = HashSet::new();
    for idx in 0..count {
        let base = 6 + idx * 16;
        widths.insert(ico_bytes[base]);
    }
    for expected_w in [16_u8, 24, 32, 48, 0] {
        assert!(
            widths.contains(&expected_w),
            "Missing ICO frame width code {expected_w}"
        );
    }
    Ok(())
}

#[test]
fn test_f040_require_python_interpreter_fails_fast_without_explicit_opt_out() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("py_fail_fast")?;
    let bad_py = dir.join("not_a_python.txt");
    fs::write(&bad_py, "not executable")?;
    let res = (|| -> TestResult {
        let _py_g = EnvVarGuard::set("FUSED_PYTHON_PATH", &bad_py);
        let _ci_g = EnvVarGuard::remove("CI");
        {
            let _skip_g = EnvVarGuard::remove("FUSE_ALLOW_SKIP_PYTHON_INTEGRATION");
            let err =
                require_python_interpreter().expect_err("missing python must fail fast by default");
            assert!(
                err.to_string()
                    .contains("FUSE_ALLOW_SKIP_PYTHON_INTEGRATION=1"),
                "error should document opt-out env var: {err}"
            );
        }
        {
            let _skip_g = EnvVarGuard::set("FUSE_ALLOW_SKIP_PYTHON_INTEGRATION", "1");
            assert_eq!(require_python_interpreter()?, None);
        }
        {
            let _ci_true = EnvVarGuard::set("CI", "true");
            let _skip_g = EnvVarGuard::set("FUSE_ALLOW_SKIP_PYTHON_INTEGRATION", "1");
            assert!(
                require_python_interpreter().is_err(),
                "CI=true must ignore FUSE_ALLOW_SKIP_PYTHON_INTEGRATION"
            );
        }
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}
