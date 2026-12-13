"""Unit tests for WinGet manifest generator, Tauri installer overlay, and installer PowerShell scripts."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GENERATOR_PATH = _REPO_ROOT / "packaging" / "winget" / "generate_manifests.py"
_TAURI_BASE_CONF = _REPO_ROOT / "apps" / "desktop" / "src-tauri" / "tauri.conf.json"
_TAURI_INSTALLER_CONF = _REPO_ROOT / "apps" / "desktop" / "src-tauri" / "tauri.installer.conf.json"
_BUILD_INSTALLERS_PS1 = _REPO_ROOT / "tools" / "build_installers.ps1"
_SMOKE_RO_PS1 = _REPO_ROOT / "tools" / "smoke_readonly_ntfs.ps1"


def _load_generator() -> Any:
    spec = importlib.util.spec_from_file_location("fuse_winget_generator", _GENERATOR_PATH)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fuse_winget_generator"] = mod
    spec.loader.exec_module(mod)
    return mod


def _rfc7396_merge(target: Any, patch: Any) -> Any:
    if not isinstance(patch, dict):
        return patch
    result: dict[str, Any] = dict(target) if isinstance(target, dict) else {}
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = _rfc7396_merge(result.get(key), value)
    return result


def test_generate_manifests_writes_valid_winget_1_6_0_files(tmp_path: Path) -> None:
    gen = _load_generator()
    exe_sha = "a" * 64
    msi_sha = "b" * 64

    rendered = gen.generate_manifests("0.7.0", exe_sha, msi_sha, output_dir=tmp_path)
    out_dir = tmp_path / "0.7.0"
    expected_names = {"KingSSIBAL.FUSE.yaml", "KingSSIBAL.FUSE.locale.en-US.yaml", "KingSSIBAL.FUSE.installer.yaml"}
    assert set(rendered) == expected_names
    assert {p.name for p in out_dir.iterdir()} == expected_names

    version_doc = yaml.safe_load((out_dir / "KingSSIBAL.FUSE.yaml").read_text(encoding="utf-8"))
    assert version_doc == {
        "PackageIdentifier": "KingSSIBAL.FUSE",
        "PackageVersion": "0.7.0",
        "DefaultLocale": "en-US",
        "ManifestType": "version",
        "ManifestVersion": "1.6.0",
    }

    locale_doc = yaml.safe_load((out_dir / "KingSSIBAL.FUSE.locale.en-US.yaml").read_text(encoding="utf-8"))
    assert locale_doc["PackageIdentifier"] == "KingSSIBAL.FUSE"
    assert locale_doc["PackageVersion"] == "0.7.0"
    assert locale_doc["Publisher"] == "Reijel C. Agub"
    assert locale_doc["License"] == "GPL-3.0-or-later"
    assert locale_doc["LicenseUrl"] == "https://github.com/KingSSIBAL/FUSE/blob/main/LICENSE"
    assert locale_doc["ReleaseNotesUrl"] == "https://github.com/KingSSIBAL/FUSE/releases/tag/v0.7.0"
    assert locale_doc["ManifestType"] == "defaultLocale"
    assert locale_doc["ManifestVersion"] == "1.6.0"

    installer_doc = yaml.safe_load((out_dir / "KingSSIBAL.FUSE.installer.yaml").read_text(encoding="utf-8"))
    assert installer_doc["ManifestType"] == "installer"
    assert installer_doc["ManifestVersion"] == "1.6.0"
    assert installer_doc["Platform"] == ["Windows.Desktop"]
    installers = installer_doc["Installers"]
    assert len(installers) == 2

    nsis = installers[0]
    assert nsis["Architecture"] == "x64"
    assert nsis["InstallerType"] == "nullsoft"
    assert nsis["Scope"] == "user"
    assert (
        nsis["InstallerUrl"]
        == "https://github.com/KingSSIBAL/FUSE/releases/download/v0.7.0/FUSE-0.7.0-win-x64-setup.exe"
    )
    assert nsis["InstallerSha256"] == "A" * 64

    wix = installers[1]
    assert wix["Architecture"] == "x64"
    assert wix["InstallerType"] == "wix"
    assert wix["Scope"] == "machine"
    assert wix["InstallerUrl"] == "https://github.com/KingSSIBAL/FUSE/releases/download/v0.7.0/FUSE-0.7.0-win-x64.msi"
    assert wix["InstallerSha256"] == "B" * 64

    # Determinism check: regenerating into a second directory yields identical bytes.
    second_dir = tmp_path / "second"
    gen.generate_manifests("v0.7.0", exe_sha.upper(), msi_sha.lower(), output_dir=second_dir)
    for name in expected_names:
        assert (out_dir / name).read_bytes() == (second_dir / "0.7.0" / name).read_bytes()


def test_winget_cli_dry_run_and_file_hashing(tmp_path: Path, capsys: CaptureFixture[str]) -> None:
    gen = _load_generator()
    fake_exe = tmp_path / "FUSE-0.7.0-win-x64-setup.exe"
    fake_msi = tmp_path / "FUSE-0.7.0-win-x64.msi"
    fake_exe.write_bytes(b"MZ-fake-nsis-payload")
    fake_msi.write_bytes(b"MSI-fake-wix-payload")

    expected_exe_sha = hashlib.sha256(fake_exe.read_bytes()).hexdigest().upper()
    expected_msi_sha = hashlib.sha256(fake_msi.read_bytes()).hexdigest().upper()
    out_dir = tmp_path / "manifests"

    rc = gen.main(
        [
            "--version",
            "0.7.0",
            "--exe-path",
            str(fake_exe),
            "--msi-path",
            str(fake_msi),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not out_dir.exists(), "--dry-run must not write files to disk"

    captured = capsys.readouterr().out
    assert expected_exe_sha in captured
    assert expected_msi_sha in captured
    assert "winget-manifest.installer.1.6.0.schema.json" in captured


def test_winget_generator_rejects_invalid_inputs() -> None:
    gen = _load_generator()
    with pytest.raises(ValueError, match="Invalid semantic version"):
        gen.normalize_version("not-a-version")
    with pytest.raises(ValueError, match="Invalid SHA-256"):
        gen.normalize_sha256("deadbeef")
    with pytest.raises(ValueError, match="Invalid SHA-256"):
        gen.normalize_sha256("z" * 64)
    with pytest.raises(FileNotFoundError, match="Installer file not found"):
        gen.compute_file_sha256(Path("nonexistent_installer_9f3a.exe"))


def test_tauri_installer_overlay_merges_cleanly_with_base_config() -> None:
    base = json.loads(_TAURI_BASE_CONF.read_text(encoding="utf-8"))
    overlay = json.loads(_TAURI_INSTALLER_CONF.read_text(encoding="utf-8"))
    merged = _rfc7396_merge(base, overlay)

    assert base["bundle"]["active"] is False, "Base tauri.conf.json must remain inactive for dev/portable"
    assert merged["mainBinaryName"] == "FUSE"
    bundle = merged["bundle"]
    assert bundle["active"] is True
    assert bundle["targets"] == ["nsis", "msi"]
    assert bundle["publisher"] == "Reijel C. Agub"
    assert bundle["license"] == "GPL-3.0-or-later"
    assert bundle["licenseFile"] == "../../../LICENSE"
    assert bundle["shortDescription"]
    assert bundle["longDescription"]

    resources = bundle["resources"]
    assert "../../../resources/" not in resources, (
        "Overlay must clear base resources mapping to avoid duplicate targets"
    )
    assert resources == {
        "installer-stage/python/": "python/",
        "installer-stage/resources/": "resources/",
        "installer-stage/sbom.cdx.json": "sbom.cdx.json",
        "installer-stage/LICENSE": "LICENSE",
        "installer-stage/THIRD_PARTY_NOTICES.txt": "THIRD_PARTY_NOTICES.txt",
        "installer-stage/docs/licenses.md": "docs/licenses.md",
    }

    windows = bundle["windows"]
    assert windows["webviewInstallMode"] == {"type": "skip"}
    assert windows["nsis"] == {
        "installMode": "currentUser",
        "displayLanguageSelector": False,
        "compression": "lzma",
        "startMenuFolder": "FUSE",
    }
    assert windows["wix"]["language"] == "en-US"
    parsed_uuid = uuid.UUID(windows["wix"]["upgradeCode"])
    assert str(parsed_uuid) == windows["wix"]["upgradeCode"]


def _pwsh_cmd(*extra_args: str) -> list[str]:
    exe = shutil.which("pwsh") or "powershell.exe"
    cmd = [exe, "-NoLogo", "-NoProfile"]
    if sys.platform == "win32":
        cmd.extend(["-ExecutionPolicy", "Bypass"])
    cmd.extend(extra_args)
    return cmd


@pytest.mark.parametrize("script_path", [_BUILD_INSTALLERS_PS1, _SMOKE_RO_PS1])
def test_powershell_scripts_pass_ast_syntax_check(script_path: Path) -> None:
    assert script_path.is_file(), f"Missing PowerShell script: {script_path}"
    ps_check = (
        "$tokens = $null; $errors = $null; "
        "$null = [System.Management.Automation.Language.Parser]::ParseFile("
        "$env:TARGET_PS1, [ref]$tokens, [ref]$errors); "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { [Console]::Error.WriteLine($_.Message) }; exit 1 "
        "}"
    )
    proc = subprocess.run(
        _pwsh_cmd("-NonInteractive", "-Command", ps_check),
        env={**os.environ, "TARGET_PS1": str(script_path)},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"PowerShell AST syntax errors in {script_path.name}: {proc.stderr}"


def test_build_installers_skip_build_stages_verifies_and_cleans_up(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    (stage / "python").mkdir(parents=True)
    (stage / "resources").mkdir(parents=True)
    (stage / "docs").mkdir(parents=True)
    (stage / "python" / "python.exe").write_bytes(b"MZ")
    (stage / "resources" / "placeholder.txt").write_text("ok", encoding="utf-8")
    (stage / "sbom.cdx.json").write_text('{"bomFormat":"CycloneDX"}', encoding="utf-8")
    (stage / "LICENSE").write_text("GPL-3.0-or-later", encoding="utf-8")
    (stage / "THIRD_PARTY_NOTICES.txt").write_text("Notices", encoding="utf-8")
    (stage / "docs" / "licenses.md").write_text("# Licenses", encoding="utf-8")

    proc = subprocess.run(
        _pwsh_cmd(
            "-File",
            str(_BUILD_INSTALLERS_PS1),
            "-StageDir",
            str(stage),
            "-DistDir",
            str(tmp_path / "dist"),
            "-Version",
            "0.7.0",
            "-SkipBuild",
        ),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"build_installers.ps1 -SkipBuild failed: {proc.stdout}\n{proc.stderr}"
    assert "Staging compliance passed" in proc.stdout
    installer_stage = _REPO_ROOT / "apps" / "desktop" / "src-tauri" / "installer-stage"
    assert not installer_stage.exists(), "installer-stage must be cleaned up in finally block"

    script_text = _BUILD_INSTALLERS_PS1.read_text(encoding="utf-8")
    assert "tauri bundle @tauriBundleArgs" in script_text
    assert '"--config", "src-tauri/tauri.installer.conf.json"' in script_text
    assert '"--bundles", "nsis,msi", "--no-binary-patching"' in script_text
    assert 'Join-Path $workspaceReleaseDir "FUSE.exe"' in script_text


def test_smoke_readonly_ntfs_script_enforces_icacls_and_external_user_dirs() -> None:
    text = _SMOKE_RO_PS1.read_text(encoding="utf-8")
    assert "icacls.exe" in text
    assert "/remove:d" in text
    assert "/reset" in text
    assert "PYTHONDONTWRITEBYTECODE" in text
    assert "FUSE_LOG_DIR" in text
    assert "FUSED_DATA_DIR" in text
    assert "WEBVIEW2_USER_DATA_FOLDER" in text
    assert "portable.flag" in text
    assert re.search(r"/api/v1/projects/datasets", text)
