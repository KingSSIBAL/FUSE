//! Integration tests for Tauri-free UTC formatting, panic hook logging,
//! `WebView2` path resolution, scrub context bounds, and portable mode directory redirection.

use crate::common::{unique_temp_dir, EnvVarGuard, TestResult, ENV_LOCK};
use fuse_shell_core::diagnostics::scrub_sensitive_text;
use fuse_shell_core::{
    configure_webview2_env, detect_portable_root, find_drop_in_webview2_dir, format_epoch_utc,
    install_panic_hook, is_noninteractive, resolve_data_dir, resolve_diagnostics_export_dir,
    resolve_logs_dir, resolve_portable_data_dir, resolve_portable_temp_dir,
    DIAGNOSTICS_EXPORT_DIR_ENV, NONINTERACTIVE_ENV, PORTABLE_FLAG_FILE,
};
use std::fs;
use std::path::PathBuf;

#[test]
fn test_format_epoch_utc_known_timestamp() {
    assert_eq!(
        format_epoch_utc(1_793_476_020, 250),
        "2026-10-31T19:47:00.250Z"
    );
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
        configure_webview2_env();
        assert_eq!(
            std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS")?,
            "--custom --disable-background-networking"
        );
    }
    let _ = fs::remove_dir_all(&wv2_tmp);
    Ok(())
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

#[test]
fn test_noninteractive_ignores_ambient_ci_and_resolves_diagnostics_export_dir() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("noninteractive_env")?;
    let logs = dir.join("logs");
    let custom_export = dir.join("exports");
    fs::create_dir_all(&logs)?;
    fs::create_dir_all(&custom_export)?;

    let res: TestResult = {
        {
            let _ni = EnvVarGuard::remove(NONINTERACTIVE_ENV);
            let _ci = EnvVarGuard::set("CI", "1");
            assert!(
                !is_noninteractive(),
                "Ambient CI=1 must never suppress dialogs without FUSE_NONINTERACTIVE"
            );
        }
        {
            let _ni = EnvVarGuard::set(NONINTERACTIVE_ENV, "1");
            assert!(is_noninteractive());
        }
        {
            let _ni = EnvVarGuard::set(NONINTERACTIVE_ENV, "true");
            assert!(is_noninteractive());
        }
        {
            let _ni = EnvVarGuard::set(NONINTERACTIVE_ENV, "0");
            assert!(!is_noninteractive());
        }
        {
            let _log_g = EnvVarGuard::set("FUSE_LOG_DIR", &logs);
            let _exp_unset = EnvVarGuard::remove(DIAGNOSTICS_EXPORT_DIR_ENV);
            assert_eq!(resolve_diagnostics_export_dir(), dir);
            let _exp_blank = EnvVarGuard::set(DIAGNOSTICS_EXPORT_DIR_ENV, "   ");
            assert_eq!(resolve_diagnostics_export_dir(), dir);
            let _exp_set = EnvVarGuard::set(DIAGNOSTICS_EXPORT_DIR_ENV, &custom_export);
            assert_eq!(resolve_diagnostics_export_dir(), custom_export);
        }
        Ok(())
    };
    let _ = fs::remove_dir_all(&dir);
    res
}
