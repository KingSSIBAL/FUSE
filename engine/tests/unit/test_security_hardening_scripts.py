"""Unit tests for Wave 2 (0.9-01 / 0.9-03) Rust/signing/zero-egress hardening scripts, release.yml, deny.toml, and SECURITY.md."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SIGNING_ENV_KEYS: tuple[str, ...] = (
    "AZURE_SIGNING_ENDPOINT",
    "AZURE_SIGNING_ACCOUNT",
    "AZURE_SIGNING_PROFILE",
    "AZURE_SIGNING_DLIB_PATH",
    "FUSE_SIGNING_PFX_PATH",
    "FUSE_SIGNING_PFX_PASSWORD",
    "FUSE_SIGNING_CERT_THUMBPRINT",
    "FUSE_SIGNING_CERT_STORE",
    "FUSE_SIGNING_MACHINE_STORE",
)


def _ps51_cmd(*extra_args: str) -> list[str]:
    if sys.platform == "win32":
        sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        win_ps = Path(sys_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        exe = str(win_ps) if win_ps.is_file() else (shutil.which("powershell.exe") or "powershell.exe")
        return [exe, "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", *extra_args]
    exe = shutil.which("pwsh") or "pwsh"
    return [exe, "-NoLogo", "-NoProfile", *extra_args]


def _clean_signing_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _SIGNING_ENV_KEYS}
    if extra:
        env.update(extra)
    return env


@pytest.mark.parametrize(
    "script_rel",
    [
        "tools/sign_artifacts.ps1",
        "tools/build_installers.ps1",
        "tools/smoke_readonly_ntfs.ps1",
        "tools/smoke_zero_egress.ps1",
    ],
)
def test_powershell_51_ast_syntax_valid(script_rel: str) -> None:
    """All hardened PowerShell scripts parse cleanly with zero AST errors under PowerShell 5.1."""
    script = _REPO_ROOT / script_rel
    assert script.is_file(), f"Missing script: {script_rel}"
    parse_cmd = (
        "$errs = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$null, [ref]$errs); "
        "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }"
    )
    proc = subprocess.run(_ps51_cmd("-Command", parse_cmd), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"AST parse failed for {script_rel}: {proc.stderr}"


def test_sign_artifacts_ps1_transient_pfx_https_tsa_and_store_validation(tmp_path: Path) -> None:
    """sign_artifacts.ps1 uses transient Cert:\\CurrentUser\\My PFX import, /sha1, finally cleanup, no /p, HTTPS TSA, and strict store regex."""
    script = _REPO_ROOT / "tools/sign_artifacts.ps1"
    src = script.read_text(encoding="utf-8")

    assert re.search(r'\[string\]\$TimestampUrl\s*=\s*"https://[^"]+"', src) is not None
    assert "Import-PfxCertificate" in src
    assert r"Cert:\CurrentUser\My" in src
    assert "ConvertTo-SecureString" in src
    assert '"/sha1"' in src
    assert "finally {" in src
    assert "Remove-Item -LiteralPath $certItemPath" in src
    assert '"/p"' not in src
    assert 'Add("/p")' not in src
    assert "^[A-Za-z0-9_\\\\.-]{1,64}$" in src

    dummy_exe = tmp_path / "FUSE.exe"
    dummy_exe.write_bytes(b"MZ" + b"\x00" * 64)
    valid_thumb = "a" * 40
    for bad_store in ("My; calc.exe", "../bad", "a" * 65, "My Store"):
        proc = subprocess.run(
            _ps51_cmd("-File", str(script), "-Paths", str(dummy_exe)),
            capture_output=True,
            text=True,
            env=_clean_signing_env({"FUSE_SIGNING_CERT_THUMBPRINT": valid_thumb, "FUSE_SIGNING_CERT_STORE": bad_store}),
            check=False,
        )
        assert proc.returncode != 0
        assert "Invalid FUSE_SIGNING_CERT_STORE" in proc.stderr


def test_smoke_readonly_ntfs_does_not_inject_pythondontwritebytecode_for_desktop_exe() -> None:
    """smoke_readonly_ntfs.ps1 removes external PYTHONDONTWRITEBYTECODE injection before launching FUSE.exe."""
    src = (_REPO_ROOT / "tools/smoke_readonly_ntfs.ps1").read_text(encoding="utf-8")
    assert '$AppPsi.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"]' not in src
    assert '$AppPsi.EnvironmentVariables.Remove("PYTHONDONTWRITEBYTECODE")' in src


def test_smoke_readonly_ntfs_applies_explicit_write_deny_ace_without_synchronize() -> None:
    """smoke_readonly_ntfs.ps1 denies write/delete-child ACEs without SYNCHRONIZE and removes deny ACE first in finally."""
    src = (_REPO_ROOT / "tools/smoke_readonly_ntfs.ps1").read_text(encoding="utf-8")
    assert '/deny "*${UserSid}:(OI)(CI)(WD,AD,WEA,WA,DC)"' in src
    assert '/deny "*${UserSid}:(OI)(CI)(W)"' not in src
    assert "(& icacls.exe $InstallDir | Out-String).Trim()" in src
    finally_block = src.split("finally {", 1)[1]
    remove_idx = finally_block.index('/remove:d "*$UserSid" /T /C /Q')
    inherit_idx = finally_block.index("/inheritance:e /C /Q")
    reset_idx = finally_block.index("/reset /T /C /Q")
    assert remove_idx < inherit_idx < reset_idx


def test_build_installers_ps1_hardens_msiexec_invocation() -> None:
    """build_installers.ps1 resolves msiexec.exe from SystemDirectory and avoids fragile backtick-quoted array args."""
    src = (_REPO_ROOT / "tools/build_installers.ps1").read_text(encoding="utf-8")
    assert 'Join-Path ([Environment]::SystemDirectory) "msiexec.exe"' in src
    assert 'TARGETDIR="{1}"' in src
    assert 'Start-Process -FilePath "msiexec.exe"' not in src
    assert '`"$MsiPath`"' not in src


def test_build_installers_ps1_adds_wix_rc_version_overlay_and_cleans_up() -> None:
    """build_installers.ps1 maps X.Y.Z-rcN to a numeric 4-part WiX version overlay and removes the temp overlay in finally."""
    src = (_REPO_ROOT / "tools/build_installers.ps1").read_text(encoding="utf-8")
    m = re.search(r"\$Version\s+-match\s+'([^']+)'", src)
    assert m is not None
    rc_re = re.compile(m.group(1))
    hit = rc_re.fullmatch("1.0.0-rc1")
    assert hit is not None
    assert f"{hit.group(1)}.{hit.group(2)}" == "1.0.0.1"
    assert rc_re.fullmatch("1.0.0") is None
    assert rc_re.fullmatch("1.0.0-rc0") is None
    assert 'bundle`":{`"windows`":{`"wix`":{`"version`":`"$wixVersion`"' in src
    assert "Remove-Item -LiteralPath $WixOverlayPath -Force -ErrorAction SilentlyContinue" in src


def test_smoke_zero_egress_ps1_coverage_and_dry_run() -> None:
    """smoke_zero_egress.ps1 scopes FUSE/python/WebView2, covers all 12 offline stages, cleans up in finally, and dry-runs."""
    script = _REPO_ROOT / "tools/smoke_zero_egress.ps1"
    src = script.read_text(encoding="utf-8")

    for required_token in (
        "FUSE.exe",
        "msedgewebview2.exe",
        "New-NetFirewallRule",
        "Remove-NetFirewallRule",
        "Microsoft-Windows-TCPIP",
        "/projects/datasets/fake_1000/load",
        "/profile",
        "/normalize",
        "/blocking/metablocking",
        "/training/run",
        "/predict",
        "/predict/cluster",
        "/review/tool-ticket",
        "/outputs/incremental",
        "/outputs/export",
        "/queries/execute",
        "/charts/",
        "Assert-ZeroEgressAuditLogs",
        "Get-WinEvent -Path $EtwEtlPath",
        "logman.exe not found",
        "Staged FUSE.exe exited prematurely",
        "Staged FUSE.exe did not spawn child python.exe",
        "finally {",
    ):
        assert required_token in src, f"Missing expected zero-egress token: {required_token}"

    # Firewall cleanup flag must be set BEFORE the first New-NetFirewallRule call to prevent leaks on partial error.
    assert src.index("$FirewallRulesInstalled = $true") < src.index("New-NetFirewallRule `")
    # ETW session must be stopped BEFORE Assert-ZeroEgressAuditLogs inspects $EtwEtlPath.
    assert src.index("& $LogmanPath stop $EtwSession -ets") < src.index("Assert-ZeroEgressAuditLogs `")

    proc = subprocess.run(
        _ps51_cmd("-File", str(script), "-UseEngineVenv", "-DryRun"), capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "[DRY-RUN] Zero-egress smoke configuration valid." in proc.stdout


def test_release_yml_fails_closed_on_v1_ga_tags_and_stays_hardened() -> None:
    """release.yml fails closed on v1.* GA tags without signing credentials while preserving SHA pins and zero run injection."""
    rel_path = _REPO_ROOT / ".github/workflows/release.yml"
    raw = rel_path.read_text(encoding="utf-8")
    wf = yaml.safe_load(raw)
    assert isinstance(wf, dict)

    sha_pin_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    for job_name, job in wf["jobs"].items():
        for step in job.get("steps", []):
            uses = step.get("uses")
            if uses is not None:
                assert sha_pin_re.fullmatch(uses), f"release.yml:{job_name} unpinned action: {uses}"
            run_body = step.get("run")
            if run_body is not None:
                assert "${{" not in str(run_body), f"release.yml:{job_name} expression in run:"

    ga_guard_pattern = r"\$isGaReleaseTag\s*=\s*\$env:RELEASE_REF\s*-match\s*'\^refs/tags/v\[1-9\]\\d\*\\.'"
    assert len(re.findall(ga_guard_pattern, raw)) == 2
    assert raw.count("if ($isGaReleaseTag -and -not $hasSigningCreds)") == 2
    assert 'if ($isGaReleaseTag -or ($hasSigningCreds -and $env:RELEASE_REF.StartsWith("refs/tags/v")))' in raw
    assert "-RequireSignature" in raw

    ga_re = re.compile(r"^refs/tags/v[1-9]\d*\.")
    assert ga_re.search("refs/tags/v1.0.0-rc1") is not None
    assert ga_re.search("refs/tags/v1.0.0") is not None
    assert ga_re.search("refs/tags/v0.9.0") is None


def test_release_yml_supports_rc_semver_prerelease_and_release_branch_ancestry() -> None:
    """release.yml accepts strict X.Y.Z-rcN, sets --prerelease on -rc tags, and accepts origin/release/<major>.<minor> ancestry."""
    raw = (_REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")

    ver_match = re.search(r"\$pkgVersion\s+-notmatch\s+'([^']+)'", raw)
    assert ver_match is not None
    ver_re = re.compile(ver_match.group(1))
    for valid in ("0.9.0", "1.0.0", "1.0.0-rc1", "1.0.0-rc12"):
        assert ver_re.fullmatch(valid) is not None, f"Expected valid version: {valid}"
    for invalid in ("1.0.0-rc0", "1.0.0-rc01", "1.0.0-beta", "01.0.0", "v1.0.0", "1.0"):
        assert ver_re.fullmatch(invalid) is None, f"Expected invalid version: {invalid}"

    assert '$releaseBranch = "origin/release/$($coreParts[0]).$($coreParts[1])"' in raw
    assert '$allowedRefs = @("origin/main", $releaseBranch)' in raw
    assert 'git show-ref --verify --quiet "refs/remotes/$ref"' in raw
    assert 'git merge-base --is-ancestor HEAD "refs/remotes/$ref"' in raw
    assert 'if [[ "${RELEASE_TAG}" =~ -rc[1-9][0-9]*$ ]]; then' in raw
    assert "release_args+=(--prerelease)" in raw


def test_release_yml_enforces_zero_egress_firewall_audit() -> None:
    """release.yml audits zero-egress via mpssvc, auditpol WFP failure logs, and -RequireFirewallAudit between build and verify."""
    wf = yaml.safe_load((_REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"))
    steps: list[dict[str, object]] = wf["jobs"]["build-portable"]["steps"]
    names = [str(step.get("name", "")) for step in steps]

    build_idx = names.index("Build portable Windows x64 distribution, installers, and smoke/E2E gates")
    audit_idx = names.index("Audit zero-egress via Windows Firewall and ETW (NFR-S1)")
    verify_idx = names.index("Verify release artifacts, GPL-3.0 compliance, checksums, and signatures")
    assert build_idx < audit_idx < verify_idx

    assert "tools/build_portable.ps1" in str(steps[build_idx]["run"])
    audit_run = str(steps[audit_idx]["run"])
    assert "mpssvc" in audit_run
    assert "Running" in audit_run
    assert "throw" in audit_run
    assert 'auditpol /set /subcategory:"Filtering Platform Packet Drop" /failure:enable' in audit_run
    assert 'auditpol /set /subcategory:"Filtering Platform Connection" /failure:enable' in audit_run
    assert "tools/smoke_zero_egress.ps1 -StageDir dist\\FUSE -RequireFirewallAudit" in audit_run
    assert "$LASTEXITCODE" in audit_run


def test_deny_toml_advisories_and_security_md_10x_policy() -> None:
    """deny.toml enforces workspace unmaintained + all unsound advisories; SECURITY.md keeps 0.8.x parity and adds 1.0.x sections."""
    deny = tomllib.loads((_REPO_ROOT / "apps/desktop/src-tauri/deny.toml").read_text(encoding="utf-8"))
    advisories = deny["advisories"]
    assert advisories["version"] == 2
    assert advisories["yanked"] == "deny"
    assert advisories["unmaintained"] == "workspace"
    assert advisories["unsound"] == "all"

    live_ver = str(json.loads((_REPO_ROOT / "package.json").read_text(encoding="utf-8"))["version"])
    live_mm = ".".join(live_ver.split("-", 1)[0].split(".")[:2])
    sec = (_REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert f"| `{live_mm}.x` | :white_check_mark:" in sec
    assert f"| `< {live_mm}.0` | :x:" in sec
    assert f"affected version (`{live_mm}.x`)" in sec
    for section_token in (
        "1.0.x",
        "release/1.0",
        "## Offline Threat Model",
        "In-Scope Threats",
        "Out-of-Scope Threats",
        "PYTHONDONTWRITEBYTECODE=1",
        "SystemRoot",
        "SHA-256",
        "## Verifying Releases",
        "Get-AuthenticodeSignature",
        "CHECKSUMS.txt",
        "gh attestation verify",
        "cyclonedx.org/bom",
        "72 hours",
        "7 days",
        "Coordinated Disclosure",
    ):
        assert section_token in sec, f"Missing expected SECURITY.md token: {section_token}"
