//! Integration tests for shell configuration, `tauri-specta` bindings, icons,
//! panic hooks, `WebView2` env resolution, and Python probe fail-fast policy.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

mod common;

use common::{require_python_interpreter, unique_temp_dir, EnvVarGuard, TestResult, ENV_LOCK};
use fuse_desktop_lib::diagnostics::scrub_sensitive_text;
#[cfg(feature = "ts-export")]
use fuse_desktop_lib::export_ts_bindings;
use fuse_desktop_lib::{
    configure_webview2_env, detect_portable_root, find_drop_in_webview2_dir, format_epoch_utc,
    install_panic_hook, resolve_data_dir, resolve_logs_dir, resolve_portable_data_dir,
    resolve_portable_temp_dir, PORTABLE_FLAG_FILE,
};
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
fn test_format_epoch_utc_known_timestamp() {
    assert_eq!(
        format_epoch_utc(1_793_476_020, 250),
        "2026-10-31T19:47:00.250Z"
    );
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
fn test_panic_hook_appends_rust_panic_log() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("panic_hook")?;
    let log_guard = EnvVarGuard::set("FUSE_LOG_DIR", &dir);
    assert_eq!(resolve_logs_dir(), dir);
    install_panic_hook();
    assert!(std::panic::catch_unwind(|| panic!("canary_panic_payload_42")).is_err());
    let log = fs::read_to_string(dir.join("rust_panic.log"))?;
    assert!(
        log.contains("canary_panic_payload_42")
            && log.contains("epoch=")
            && log.contains("location=")
    );
    drop(log_guard);
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn test_find_drop_in_webview2_dir_bounds_search_and_rejects_relative_or_unc_env() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("wv2_bounded")?;
    let parent_wv2 = dir.join("WebView2");
    let exe_dir = dir.join("nested").join("app");
    let exe_path = exe_dir.join("FUSE.exe");
    let env_wv2 = dir.join("airgapped_wv2");
    fs::create_dir_all(&parent_wv2)?;
    fs::create_dir_all(&exe_dir)?;
    fs::create_dir_all(&env_wv2)?;
    fs::write(parent_wv2.join("msedgewebview2.exe"), b"MZ")?;
    fs::write(env_wv2.join("msedgewebview2.exe"), b"MZ")?;
    fs::write(&exe_path, b"MZ")?;

    let res = (|| -> TestResult {
        {
            let _unset_env = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", "");
            assert_eq!(find_drop_in_webview2_dir(Some(&exe_path)), None);
        }

        let orig_cwd = std::env::current_dir()?;
        std::env::set_current_dir(&dir)?;
        let rel_res = {
            let _rel_env = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", "airgapped_wv2");
            find_drop_in_webview2_dir(Some(&exe_path))
        };
        std::env::set_current_dir(orig_cwd)?;
        assert_eq!(rel_res, None);

        for unc_val in [
            r"\\server\share\WebView2".to_string(),
            "//server/share/WebView2".to_string(),
            r"\\?\UNC\server\share\WebView2".to_string(),
            format!("/{}", env_wv2.display()),
        ] {
            let _unc_env = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", &unc_val);
            assert_eq!(
                find_drop_in_webview2_dir(Some(&exe_path)),
                None,
                "Expected None for UNC FUSE_WEBVIEW2_DIR={unc_val}"
            );
        }

        {
            let _abs_env = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", &env_wv2);
            assert_eq!(
                find_drop_in_webview2_dir(Some(&exe_path)),
                Some(env_wv2.clone())
            );
        }

        let local_wv2 = exe_dir.join("WebView2");
        fs::create_dir_all(&local_wv2)?;
        fs::write(local_wv2.join("msedgewebview2.exe"), b"MZ")?;
        let _abs_env = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", &env_wv2);
        assert_eq!(find_drop_in_webview2_dir(Some(&exe_path)), Some(local_wv2));
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_scrub_context_env_bounds_and_webview2_arg_preservation() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    {
        let _up_short = EnvVarGuard::set("USERPROFILE", "C:");
        let _hm_short = EnvVarGuard::set("HOME", "/ab");
        let _un_short = EnvVarGuard::set("USERNAME", "A");
        let _u_short = EnvVarGuard::set("USER", "a");
        let unchanged = r"C:\ok /ab/f /Users/A/f";
        assert_eq!(scrub_sensitive_text(unchanged, None), unchanged);
    }
    {
        let _up_min = EnvVarGuard::set("USERPROFILE", r"C:\X");
        let _hm_win = EnvVarGuard::set("HOME", r"D:\hm");
        let _un_mix = EnvVarGuard::set("USERNAME", "AliceTwo");
        let _u_dup = EnvVarGuard::set("USER", "alicetwo");
        let out = scrub_sensitive_text(
            r"C:\X\file.csv D:/hm/note.txt /Users/alicetwo/doc.txt",
            None,
        );
        assert!(
            !out.contains(r"C:\X")
                && out.contains("<REDACTED_USER>")
                && out.ends_with(
                    r"\file.csv <REDACTED_USER_HOME>/note.txt /Users/<REDACTED_USER>/doc.txt"
                ),
            "unexpected scrubbed output: {out}"
        );
    }
    let wv2_tmp = unique_temp_dir("wv2_keep")?;
    {
        let _wv2_data = EnvVarGuard::set("WEBVIEW2_USER_DATA_FOLDER", &wv2_tmp);
        let _wv2_args = EnvVarGuard::set(
            "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS",
            "--custom --disable-background-networking",
        );
        let _wv2_dir = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", "");
        fuse_desktop_lib::configure_webview2_env();
        assert_eq!(
            std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS")?,
            "--custom --disable-background-networking"
        );
    }
    let _ = fs::remove_dir_all(&wv2_tmp);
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

#[test]
fn test_detect_portable_root_requires_sibling_flag_file() -> TestResult {
    let dir = unique_temp_dir("portable_detect")?;
    let exe_path = dir.join("FUSE.exe");
    let flag_path = dir.join(PORTABLE_FLAG_FILE);
    let res = (|| -> TestResult {
        fs::write(&exe_path, b"MZ")?;
        assert_eq!(detect_portable_root(&exe_path), None);

        // A directory named portable.flag must not count as a regular flag file.
        fs::create_dir(&flag_path)?;
        assert_eq!(detect_portable_root(&exe_path), None);
        fs::remove_dir(&flag_path)?;

        fs::write(&flag_path, b"")?;
        assert_eq!(detect_portable_root(&exe_path), Some(dir.clone()));
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn test_portable_mode_redirects_data_logs_and_webview2_inside_data_dir() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("portable_mode")?;
    let expected_data = dir.join("data");
    let expected_logs = expected_data.join("logs");
    let expected_wv2 = expected_data.join("WebView2Data");
    let override_data = dir.join("explicit_data");
    let res = (|| -> TestResult {
        let _p_guard = EnvVarGuard::set("FUSE_PORTABLE_DIR", &dir);
        let _d_unset = EnvVarGuard::remove("FUSED_DATA_DIR");
        let _l_unset = EnvVarGuard::remove("FUSE_LOG_DIR");
        let _w_unset = EnvVarGuard::remove("WEBVIEW2_USER_DATA_FOLDER");
        let _w_args = EnvVarGuard::remove("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS");
        let _w_dir = EnvVarGuard::remove("FUSE_WEBVIEW2_DIR");

        assert_eq!(resolve_portable_data_dir(), Some(expected_data.clone()));
        assert_eq!(resolve_data_dir(), expected_data);
        assert_eq!(resolve_logs_dir(), expected_logs);
        assert!(expected_data.is_dir());
        assert!(expected_logs.is_dir());

        configure_webview2_env();
        let wv2_resolved = PathBuf::from(std::env::var("WEBVIEW2_USER_DATA_FOLDER")?);
        assert_eq!(wv2_resolved, expected_wv2);
        assert!(expected_wv2.is_dir());

        assert_eq!(
            resolve_portable_temp_dir(),
            Some(expected_data.join("temp"))
        );
        assert!(expected_data.join("temp").is_dir());

        // Explicit FUSED_DATA_DIR override wins for both data dir and portable temp dir.
        let fresh_portable = unique_temp_dir("portable_override_isolation")?;
        {
            let _p_fresh = EnvVarGuard::set("FUSE_PORTABLE_DIR", &fresh_portable);
            let _d_override = EnvVarGuard::set("FUSED_DATA_DIR", &override_data);
            assert_eq!(resolve_data_dir(), override_data);
            assert_eq!(
                resolve_portable_temp_dir(),
                Some(override_data.join("temp"))
            );
            assert!(override_data.join("temp").is_dir());
            assert!(
                !fresh_portable.join("data").join("temp").exists(),
                "FUSED_DATA_DIR override must never create <exe_dir>/data/temp"
            );
        }
        let _ = fs::remove_dir_all(&fresh_portable);
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}
