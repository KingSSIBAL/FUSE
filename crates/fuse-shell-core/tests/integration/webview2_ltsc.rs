//! Integration tests for Windows 10 LTSC / air-gapped `WebView2` pre-launch detection.

use crate::common::{unique_temp_dir, EnvVarGuard, TestResult, ENV_LOCK};
use fuse_shell_core::{
    build_missing_webview2_dialog_command, default_evergreen_install_dirs,
    detect_webview2_runtime_with, ensure_webview2_available, ensure_webview2_available_with,
    find_webview2_exe_in_dir, format_missing_webview2_message, is_valid_webview2_version,
    parse_reg_query_pv, query_registry_pv, WebView2Runtime, EVERGREEN_REGISTRY_KEYS,
    SIMULATE_MISSING_WEBVIEW2_ENV, WEBVIEW2_MISSING_TITLE,
};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

#[test]
fn version_validation_accepts_nonzero_dotted_versions_and_rejects_zeros_or_junk() {
    for valid in [
        "1.0.0.0",
        "130.0.2849.68",
        "0.0.0.1",
        "158.0.4370.61",
        " 2 ",
    ] {
        assert!(
            is_valid_webview2_version(valid),
            "expected valid version: {valid:?}"
        );
    }
    for invalid in [
        "", "   ", "0", "0.0.0.0", "00.000.0", "1.2.a", "1..2", ".1.0", "1.0.", "v1.0.0",
    ] {
        assert!(
            !is_valid_webview2_version(invalid),
            "expected invalid version: {invalid:?}"
        );
    }
}

#[test]
fn parse_reg_query_pv_extracts_valid_version_and_rejects_zero_or_malformed() {
    let valid_stdout = "\r\nHKEY_LOCAL_MACHINE\\SOFTWARE\\WOW6432Node\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}\r\n    pv    REG_SZ    132.0.2957.115\r\n";
    assert_eq!(
        parse_reg_query_pv(valid_stdout),
        Some("132.0.2957.115".to_string())
    );

    let uppercase_pv = "    PV    reg_expand_sz    131.0.1.2\n";
    assert_eq!(
        parse_reg_query_pv(uppercase_pv),
        Some("131.0.1.2".to_string())
    );

    let zero_stdout = "    pv    REG_SZ    0.0.0.0\n";
    assert_eq!(parse_reg_query_pv(zero_stdout), None);

    let wrong_name = "    version    REG_SZ    132.0.2957.115\n";
    assert_eq!(parse_reg_query_pv(wrong_name), None);

    let bad_type = "    pv    NOTREG    132.0.2957.115\n";
    assert_eq!(parse_reg_query_pv(bad_type), None);

    assert_eq!(parse_reg_query_pv("incomplete line\n"), None);
}

#[test]
fn find_webview2_exe_in_dir_handles_flat_nested_and_missing_dirs() -> TestResult {
    let dir = unique_temp_dir("wv2_find_exe")?;
    let res = (|| -> TestResult {
        let missing = dir.join("does_not_exist");
        assert_eq!(find_webview2_exe_in_dir(&missing), None);

        let empty = dir.join("empty");
        fs::create_dir_all(&empty)?;
        assert_eq!(find_webview2_exe_in_dir(&empty), None);

        let nested_root = dir.join("evergreen_app");
        let setup_dir = nested_root.join("SetupMetrics");
        let ver_dir = nested_root.join("132.0.2957.115");
        fs::create_dir_all(&setup_dir)?;
        fs::create_dir_all(&ver_dir)?;
        fs::write(ver_dir.join("msedgewebview2.exe"), b"MZ")?;
        assert_eq!(find_webview2_exe_in_dir(&nested_root), Some(ver_dir));

        let flat_dir = dir.join("flat_wv2");
        fs::create_dir_all(&flat_dir)?;
        fs::write(flat_dir.join("msedgewebview2.exe"), b"MZ")?;
        assert_eq!(find_webview2_exe_in_dir(&flat_dir), Some(flat_dir));
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn detect_webview2_runtime_enforces_priority_and_simulation_override() -> TestResult {
    let dir = unique_temp_dir("wv2_detect")?;
    let res = (|| -> TestResult {
        let drop_in = dir.join("drop_in");
        let evergreen = dir.join("evergreen");
        let evergreen_ver = evergreen.join("130.0.1.0");
        fs::create_dir_all(&drop_in)?;
        fs::create_dir_all(&evergreen_ver)?;
        fs::write(evergreen_ver.join("msedgewebview2.exe"), b"MZ")?;

        // Simulation flag overrides every available runtime.
        assert_eq!(
            detect_webview2_runtime_with(
                true,
                Some(drop_in.clone()),
                &EVERGREEN_REGISTRY_KEYS,
                |_| Some("130.0.1.0".to_string()),
                std::slice::from_ref(&evergreen),
            ),
            None
        );

        // Drop-in takes precedence and short-circuits registry queries.
        let mut reg_called = false;
        let found_drop_in = detect_webview2_runtime_with(
            false,
            Some(drop_in.clone()),
            &EVERGREEN_REGISTRY_KEYS,
            |_| {
                reg_called = true;
                Some("130.0.1.0".to_string())
            },
            std::slice::from_ref(&evergreen),
        );
        assert_eq!(found_drop_in, Some(WebView2Runtime::DropIn(drop_in)));
        assert!(
            !reg_called,
            "drop-in runtime must short-circuit registry lookup"
        );

        // Registry skips invalid 0.0.0.0 and returns the first valid key.
        let mut queried = Vec::new();
        let found_reg = detect_webview2_runtime_with(
            false,
            None,
            &EVERGREEN_REGISTRY_KEYS,
            |key| {
                queried.push(key.to_string());
                if key == EVERGREEN_REGISTRY_KEYS[0] {
                    Some("0.0.0.0".to_string())
                } else if key == EVERGREEN_REGISTRY_KEYS[1] {
                    Some("131.0.2903.51".to_string())
                } else {
                    None
                }
            },
            std::slice::from_ref(&evergreen),
        );
        assert_eq!(
            found_reg,
            Some(WebView2Runtime::EvergreenRegistry {
                key: EVERGREEN_REGISTRY_KEYS[1].to_string(),
                version: "131.0.2903.51".to_string(),
            })
        );
        assert_eq!(queried.len(), 2);

        // Standard Evergreen path fallback when drop-in and registry both miss.
        let found_path = detect_webview2_runtime_with(
            false,
            None,
            &EVERGREEN_REGISTRY_KEYS,
            |_| None,
            std::slice::from_ref(&evergreen),
        );
        assert_eq!(
            found_path,
            Some(WebView2Runtime::EvergreenPath(evergreen_ver))
        );

        // Missing everywhere returns None.
        let missing = detect_webview2_runtime_with(
            false,
            None,
            &EVERGREEN_REGISTRY_KEYS,
            |_| None,
            &[dir.join("absent")],
        );
        assert_eq!(missing, None);
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn format_missing_webview2_message_gives_offline_ltsc_guidance() {
    let exe_dir = Path::new(r"C:\Program Files\FUSE");
    let msg = format_missing_webview2_message(Some(exe_dir));
    assert!(msg.contains("Windows 10 LTSC"));
    assert!(msg.contains(&format!(
        "{}\\msedgewebview2.exe",
        exe_dir.join("WebView2").display()
    )));
    assert!(msg.contains("FUSE_WEBVIEW2_DIR"));
    assert!(msg.contains("Fixed Version"));

    let fallback = format_missing_webview2_message(None);
    assert!(fallback.contains(r"<FUSE_install_dir>\WebView2\msedgewebview2.exe"));
}

#[test]
fn dialog_command_passes_untrusted_text_strictly_via_env_vars() {
    let payload = "bad'\"$(whoami);calc.exe";
    let cmd = build_missing_webview2_dialog_command(WEBVIEW2_MISSING_TITLE, payload);
    assert_eq!(
        cmd.get_program(),
        fuse_shell_core::webview2_check::resolve_powershell_exe_path().as_os_str()
    );

    let args: Vec<String> = cmd
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert!(args.contains(&"-NoProfile".to_string()));
    assert!(args.contains(&"-NonInteractive".to_string()));
    assert!(args.contains(&"-WindowStyle".to_string()));
    assert!(args.contains(&"Hidden".to_string()));
    for arg in &args {
        assert!(
            !arg.contains("whoami") && !arg.contains("calc.exe"),
            "dialog message must never be interpolated into command args: {arg}"
        );
    }

    let envs: HashMap<String, Option<String>> = cmd
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.map(|val| val.to_string_lossy().into_owned()),
            )
        })
        .collect();
    assert_eq!(
        envs.get("FUSE_DIALOG_TITLE").and_then(Option::as_deref),
        Some(WEBVIEW2_MISSING_TITLE)
    );
    assert_eq!(
        envs.get("FUSE_DIALOG_MESSAGE").and_then(Option::as_deref),
        Some(payload)
    );
}

#[test]
fn ensure_webview2_available_with_logs_and_gates_dialog_on_ci() -> TestResult {
    let dir = unique_temp_dir("wv2_ensure")?;
    let res = (|| -> TestResult {
        // Success path skips logging and dialog.
        let mut dialog_shown = false;
        let ok = ensure_webview2_available_with(
            Some(&dir),
            &dir,
            false,
            || Some(WebView2Runtime::DropIn(dir.join("WebView2"))),
            |_, _| {
                dialog_shown = true;
            },
        );
        assert!(ok.is_ok());
        assert!(!dialog_shown);
        assert!(!dir.join("startup_error.log").exists());

        // Missing under CI logs error and suppresses blocking dialog.
        let ci_logs = dir.join("ci_logs");
        let mut ci_dialog = false;
        let ci_err = ensure_webview2_available_with(
            Some(&dir),
            &ci_logs,
            true,
            || None,
            |_, _| {
                ci_dialog = true;
            },
        );
        assert!(ci_err.is_err());
        assert!(!ci_dialog, "CI mode must suppress native dialog");
        let ci_log = fs::read_to_string(ci_logs.join("startup_error.log"))?;
        assert!(ci_log.contains("Microsoft Edge WebView2 Runtime not found"));

        // Missing outside CI logs error and invokes dialog with exact title/message.
        let ui_logs = dir.join("ui_logs");
        let mut captured: Option<(String, String)> = None;
        let ui_err = ensure_webview2_available_with(
            Some(&dir),
            &ui_logs,
            false,
            || None,
            |title, msg| {
                captured = Some((title.to_string(), msg.to_string()));
            },
        );
        assert!(ui_err.is_err());
        let (title, msg) = captured.ok_or("expected dialog callback outside CI")?;
        assert_eq!(title, WEBVIEW2_MISSING_TITLE);
        assert!(msg.contains("FUSE_WEBVIEW2_DIR"));
        assert!(ui_logs.join("startup_error.log").is_file());
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}

#[test]
fn ensure_webview2_available_respects_simulation_env_and_drop_in_env() -> TestResult {
    let _env_lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = unique_temp_dir("wv2_live_env")?;
    let res = (|| -> TestResult {
        let logs = dir.join("logs");
        let drop_in = dir.join("custom_wv2");
        fs::create_dir_all(&drop_in)?;
        fs::write(drop_in.join("msedgewebview2.exe"), b"MZ")?;

        let _log_guard = EnvVarGuard::set("FUSE_LOG_DIR", &logs);
        let _ni_guard = EnvVarGuard::set("FUSE_NONINTERACTIVE", "1");
        let _wv2_guard = EnvVarGuard::set("FUSE_WEBVIEW2_DIR", &drop_in);

        {
            let _sim = EnvVarGuard::set(SIMULATE_MISSING_WEBVIEW2_ENV, "1");
            let err = ensure_webview2_available()
                .expect_err("FUSE_SIMULATE_MISSING_WEBVIEW2=1 must fail detection");
            assert!(err.contains("FUSE_WEBVIEW2_DIR"));
            assert!(logs.join("startup_error.log").is_file());
        }

        {
            let _sim = EnvVarGuard::remove(SIMULATE_MISSING_WEBVIEW2_ENV);
            let rt = ensure_webview2_available()?;
            assert_eq!(rt, WebView2Runtime::DropIn(drop_in));
        }

        // Exercise default_evergreen_install_dirs filtering blank env vars and building expected paths.
        {
            let _pf86 = EnvVarGuard::set("ProgramFiles(x86)", r"C:\PF86");
            let _pf = EnvVarGuard::set("ProgramFiles", "   ");
            let _local = EnvVarGuard::set("LOCALAPPDATA", r"C:\LocalApp");
            let dirs = default_evergreen_install_dirs();
            assert_eq!(
                dirs,
                vec![
                    PathBuf::from(r"C:\PF86")
                        .join("Microsoft")
                        .join("EdgeWebView")
                        .join("Application"),
                    PathBuf::from(r"C:\LocalApp")
                        .join("Microsoft")
                        .join("EdgeWebView")
                        .join("Application"),
                ],
                "default_evergreen_install_dirs must skip blank vars and preserve order"
            );
        }
        assert_eq!(
            query_registry_pv(r"HKCU\Software\FUSE_NONEXISTENT_WEBVIEW2_KEY_9F3A"),
            None
        );
        // Exercise registry query success path on Windows hosts with Evergreen installed.
        let found_pv = EVERGREEN_REGISTRY_KEYS
            .iter()
            .find_map(|key| query_registry_pv(key));
        #[cfg(windows)]
        {
            let pv =
                found_pv.ok_or("expected Evergreen WebView2 pv version in Windows registry")?;
            assert!(
                is_valid_webview2_version(&pv),
                "expected valid registry pv version, got: {pv:?}"
            );
        }
        #[cfg(not(windows))]
        let _ = found_pv;
        Ok(())
    })();
    let _ = fs::remove_dir_all(&dir);
    res
}
