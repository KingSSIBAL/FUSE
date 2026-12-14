"""Unit tests for tools/bump_version.py, tools/release_notes.py, tools/sign_artifacts.ps1, and check_drift parity."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.monkeypatch import MonkeyPatch

_REPO_ROOT = Path(__file__).resolve().parents[3]
_AUX_PARITY_FILES: tuple[str, ...] = (
    "apps/desktop/src-tauri/src/supervisor.rs",
    "apps/desktop/src/context/EngineContext.tsx",
    "CHANGELOG.md",
)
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


def _load_tool(module_name: str, filename: str) -> Any:
    path = _REPO_ROOT / "tools" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _copy_real_version_tree(dst: Path, tracked_files: tuple[str, ...]) -> None:
    for rel in (*tracked_files, *_AUX_PARITY_FILES):
        src = _REPO_ROOT / rel
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)


def _snapshot_bytes(root: Path, rel_paths: tuple[str, ...]) -> dict[str, bytes]:
    return {rel: (root / rel).read_bytes() for rel in rel_paths}


def _pwsh_cmd(*extra_args: str) -> list[str]:
    exe = shutil.which("pwsh") or "powershell.exe"
    cmd = [exe, "-NoLogo", "-NoProfile"]
    if sys.platform == "win32":
        cmd.extend(["-ExecutionPolicy", "Bypass"])
    cmd.extend(extra_args)
    return cmd


def _clean_signing_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _SIGNING_ENV_KEYS}
    if extra:
        env.update(extra)
    return env


def _live_repo_version() -> tuple[str, str]:
    semver = str(json.loads((_REPO_ROOT / "package.json").read_text(encoding="utf-8"))["version"])
    return semver, semver.replace("-rc", "rc")


def test_bump_version_updates_all_real_tracked_files_and_passes_check_drift(tmp_path: Path) -> None:
    """Bumping a copy of all real tracked version files to 9.9.0 passes check_version_parity."""
    bumper = _load_tool("fuse_test_bump_version_full", "bump_version.py")
    drift = _load_tool("fuse_test_check_drift_bump", "check_drift.py")
    live_semver, live_pep440 = _live_repo_version()
    _copy_real_version_tree(tmp_path, bumper.TRACKED_VERSION_FILES)

    rc = bumper.main(["9.9.0", "--date", "2027-01-15", "--skip-client-gen", "--repo-root", str(tmp_path)])
    assert rc == 0
    with pytest.raises(RuntimeError, match=r"CHANGELOG\.md"):
        drift.check_version_parity(tmp_path)
    cl_path = tmp_path / "CHANGELOG.md"
    cl_path.write_text("# Changelog\n\n## [9.9.0] - 2027-01-15\n\n- Release.\n", encoding="utf-8")
    assert drift.check_version_parity(tmp_path) == "9.9.0"

    for rel in bumper.TRACKED_VERSION_FILES:
        if rel in ("Cargo.lock", "engine/uv.lock", "engine/pyproject.toml"):
            continue
        text = (tmp_path / rel).read_text(encoding="utf-8")
        assert re.search(rf"(?<![0-9.]){re.escape(live_semver)}(?![0-9.])", text) is None, (
            f"Stale {live_semver} found in {rel}"
        )
        assert re.search(rf"(?<![0-9.]){re.escape(live_pep440)}(?![0-9.])", text) is None, (
            f"Stale {live_pep440} found in {rel}"
        )

    assert (
        tomllib.loads((tmp_path / "engine/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"] == "9.9.0"
    )
    cargo_lock = tomllib.loads((tmp_path / "Cargo.lock").read_text(encoding="utf-8"))
    assert [p["version"] for p in cargo_lock["package"] if p.get("name") == "fuse-desktop"] == ["9.9.0"]
    uv_lock = tomllib.loads((tmp_path / "engine/uv.lock").read_text(encoding="utf-8"))
    assert [p["version"] for p in uv_lock["package"] if p.get("name") == "fused-engine"] == ["9.9.0"]

    manifest = (tmp_path / "apps/desktop/src-tauri/windows-app-manifest.xml").read_text(encoding="utf-8")
    assert 'version="9.9.0.0"' in manifest
    assert 'version="6.0.0.0"' in manifest

    studio = (tmp_path / "site/assets/citation-studio.js").read_text(encoding="utf-8")
    assert "version = {9.9.0}" in studio
    assert "year    = {2027}" in studio
    assert "agub2027fuse" in studio
    assert "(Version 9.9.0)" in studio
    assert "Version 9.9.0, 2027." in studio
    assert "(v9.9.0)." in studio
    assert "Version 9.9.0, GitHub, 2027," in studio
    assert 'version: "9.9.0"' in studio
    assert 'date-released: "2027-01-15"' in studio

    cite_html = (tmp_path / "site/cite.html").read_text(encoding="utf-8")
    assert "Splink 5.0.0" in cite_html
    assert "10.23889/ijpds.v7i3.1794" in cite_html
    assert "(2022)" in cite_html

    sec = (tmp_path / "SECURITY.md").read_text(encoding="utf-8")
    assert "`9.9.x`" in sec
    assert "`< 9.9.0`" in sec
    assert "affected version (`9.9.x`)" in sec

    notices = (tmp_path / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
    assert "Version 9.9.0" in notices
    assert "releases/tag/v9.9.0" in notices

    bug_tpl = (tmp_path / ".github/ISSUE_TEMPLATE/bug_report.yml").read_text(encoding="utf-8")
    assert "e.g., v9.9.0 portable .zip" in bug_tpl
    assert 'placeholder: "v9.9.0 (portable .zip)"' in bug_tpl


def test_bump_version_dry_run_prints_diffs_and_leaves_disk_unchanged(
    tmp_path: Path, capsys: CaptureFixture[str]
) -> None:
    """--dry-run outputs planned unified diffs and writes zero bytes to disk."""
    bumper = _load_tool("fuse_test_bump_version_dry", "bump_version.py")
    _copy_real_version_tree(tmp_path, bumper.TRACKED_VERSION_FILES)
    before = _snapshot_bytes(tmp_path, bumper.TRACKED_VERSION_FILES)

    rc = bumper.main(["0.7.0", "--date", "2026-12-08", "--dry-run", "--repo-root", str(tmp_path)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "--- a/package.json" in captured.out
    assert "+++ b/package.json" in captured.out
    assert "--- a/.github/ISSUE_TEMPLATE/bug_report.yml" in captured.out
    assert "[DRY-RUN]" in captured.out
    assert _snapshot_bytes(tmp_path, bumper.TRACKED_VERSION_FILES) == before


def test_bump_version_resolves_explicit_powershell_path(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """run_client_generation resolves explicit SystemRoot powershell.exe on Windows and falls back cleanly."""
    bumper = _load_tool("fuse_test_bump_ps_path", "bump_version.py")
    script = tmp_path / "scripts/generate_client.ps1"
    script.parent.mkdir(parents=True)
    script.write_text("Write-Output 'ok'\n", encoding="utf-8")

    fake_sysroot = tmp_path / "WinRoot"
    fake_ps = fake_sysroot / "System32/WindowsPowerShell/v1.0/powershell.exe"
    fake_ps.parent.mkdir(parents=True)
    fake_ps.write_bytes(b"MZ")

    recorded: list[tuple[list[str], Path]] = []

    def _fake_run(cmd: list[str], *, cwd: Path, check: bool) -> None:
        assert check is True
        recorded.append((cmd, cwd))

    monkeypatch.setattr(bumper.subprocess, "run", _fake_run)
    monkeypatch.setattr(bumper.sys, "platform", "win32")
    monkeypatch.setenv("SYSTEMROOT", str(fake_sysroot))
    bumper.run_client_generation(tmp_path)
    assert len(recorded) == 1
    assert recorded[0][0][0] == str(fake_ps)
    assert "-ExecutionPolicy" in recorded[0][0]
    assert recorded[0][1] == tmp_path

    # When SystemRoot powershell.exe is absent, fall back to shutil.which("pwsh") or shutil.which("powershell.exe").
    recorded.clear()
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path / "MissingWinRoot"))
    monkeypatch.setattr(bumper.shutil, "which", lambda name: "/usr/bin/pwsh" if name == "pwsh" else None)
    bumper.run_client_generation(tmp_path)
    assert recorded[0][0][0] == "/usr/bin/pwsh"
    assert "-ExecutionPolicy" not in recorded[0][0]

    monkeypatch.setattr(bumper.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="PowerShell executable"):
        bumper.run_client_generation(tmp_path)


def test_bump_version_rc_prerelease_mapping_roundtrip_and_check_drift(tmp_path: Path) -> None:
    """Bumping 0.8.0 -> 1.0.0-rc1 maps PEP-440/Win32/SemVer cleanly, passes check_drift, and promotes to 1.0.0."""
    bumper = _load_tool("fuse_test_bump_version_rc", "bump_version.py")
    drift = _load_tool("fuse_test_check_drift_rc", "check_drift.py")
    _copy_real_version_tree(tmp_path, bumper.TRACKED_VERSION_FILES)

    rc = bumper.main(["1.0.0-rc1", "--date", "2027-02-01", "--skip-client-gen", "--repo-root", str(tmp_path)])
    assert rc == 0
    cl_path = tmp_path / "CHANGELOG.md"
    cl_path.write_text("# Changelog\n\n## [1.0.0-rc1] - 2027-02-01\n\n- Release candidate.\n", encoding="utf-8")
    assert drift.check_version_parity(tmp_path) == "1.0.0-rc1"

    assert '"version": "1.0.0-rc1"' in (tmp_path / "package.json").read_text(encoding="utf-8")
    assert '"version": "1.0.0-rc1"' in (tmp_path / "apps/desktop/package.json").read_text(encoding="utf-8")
    assert '"version": "1.0.0-rc1"' in (tmp_path / "apps/desktop/src-tauri/tauri.conf.json").read_text(encoding="utf-8")
    cargo_toml = tomllib.loads((tmp_path / "apps/desktop/src-tauri/Cargo.toml").read_text(encoding="utf-8"))
    assert cargo_toml["package"]["version"] == "1.0.0-rc1"
    cargo_lock = tomllib.loads((tmp_path / "Cargo.lock").read_text(encoding="utf-8"))
    assert [p["version"] for p in cargo_lock["package"] if p.get("name") == "fuse-desktop"] == ["1.0.0-rc1"]

    pyproject = tomllib.loads((tmp_path / "engine/pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "1.0.0rc1"
    uv_lock = tomllib.loads((tmp_path / "engine/uv.lock").read_text(encoding="utf-8"))
    assert [p["version"] for p in uv_lock["package"] if p.get("name") == "fused-engine"] == ["1.0.0rc1"]
    assert '__version__ = "1.0.0rc1"' in (tmp_path / "engine/src/fused_engine/__init__.py").read_text(encoding="utf-8")

    manifest = (tmp_path / "apps/desktop/src-tauri/windows-app-manifest.xml").read_text(encoding="utf-8")
    assert 'version="1.0.0.0"' in manifest
    assert "1.0.0-rc1" not in manifest

    sec = (tmp_path / "SECURITY.md").read_text(encoding="utf-8")
    assert "`1.0.x`" in sec
    assert "`< 1.0.0`" in sec
    assert 'version: "1.0.0-rc1"' in (tmp_path / "CITATION.cff").read_text(encoding="utf-8")
    assert "Version 1.0.0-rc1" in (tmp_path / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
    assert "v1.0.0-rc1" in (tmp_path / ".github/ISSUE_TEMPLATE/bug_report.yml").read_text(encoding="utf-8")
    assert 'class="version-pill">v1.0.0-rc1<' in (tmp_path / "site/index.html").read_text(encoding="utf-8")
    assert "version = {1.0.0-rc1}" in (tmp_path / "site/assets/citation-studio.js").read_text(encoding="utf-8")

    # Promote 1.0.0-rc1 -> 1.0.0 GA cleanly without leaving stale -rc1 tokens behind.
    assert bumper.main(["1.0.0", "--date", "2027-02-15", "--skip-client-gen", "--repo-root", str(tmp_path)]) == 0
    cl_path.write_text("# Changelog\n\n## [1.0.0] - 2027-02-15\n\n- GA release.\n", encoding="utf-8")
    assert drift.check_version_parity(tmp_path) == "1.0.0"
    for rel in bumper.TRACKED_VERSION_FILES:
        text = (tmp_path / rel).read_text(encoding="utf-8")
        assert "1.0.0-rc1" not in text, f"Stale 1.0.0-rc1 token left in {rel}"
        assert "1.0.0rc1" not in text, f"Stale 1.0.0rc1 token left in {rel}"


@pytest.mark.parametrize(
    "bad_version", ["0.3", "0.7", "v1.0.0", "01.2.3", "1.0.0-beta", "1.0.0-rc0", "1.0.0-rc01", "0.7.0.0", "abc"]
)
def test_bump_version_rejects_invalid_semver(tmp_path: Path, bad_version: str, capsys: CaptureFixture[str]) -> None:
    """Strict X.Y.Z / X.Y.Z-rcN semver validation rejects malformed version strings before touching disk."""
    bumper = _load_tool("fuse_test_bump_bad_semver", "bump_version.py")
    _copy_real_version_tree(tmp_path, bumper.TRACKED_VERSION_FILES)
    before = _snapshot_bytes(tmp_path, bumper.TRACKED_VERSION_FILES)

    rc = bumper.main([bad_version, "--date", "2026-12-08", "--skip-client-gen", "--repo-root", str(tmp_path)])
    assert rc == 1
    assert "Invalid semver" in capsys.readouterr().err
    assert _snapshot_bytes(tmp_path, bumper.TRACKED_VERSION_FILES) == before


@pytest.mark.parametrize("bad_date", ["2026-02-30", "2026-13-01", "2026-1-5", "12/08/2026", "not-a-date"])
def test_bump_version_rejects_invalid_date(tmp_path: Path, bad_date: str, capsys: CaptureFixture[str]) -> None:
    """Strict YYYY-MM-DD calendar date validation rejects malformed dates before touching disk."""
    bumper = _load_tool("fuse_test_bump_bad_date", "bump_version.py")
    _copy_real_version_tree(tmp_path, bumper.TRACKED_VERSION_FILES)
    before = _snapshot_bytes(tmp_path, bumper.TRACKED_VERSION_FILES)

    rc = bumper.main(["0.7.0", "--date", bad_date, "--skip-client-gen", "--repo-root", str(tmp_path)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "ERROR:" in err
    assert _snapshot_bytes(tmp_path, bumper.TRACKED_VERSION_FILES) == before


def test_bump_version_rolls_back_atomically_on_write_failure(
    tmp_path: Path, monkeypatch: MonkeyPatch, capsys: CaptureFixture[str]
) -> None:
    """If replacing the 5th file fails, all earlier edits roll back and no temp files remain."""
    bumper = _load_tool("fuse_test_bump_rollback", "bump_version.py")
    _copy_real_version_tree(tmp_path, bumper.TRACKED_VERSION_FILES)
    before = _snapshot_bytes(tmp_path, bumper.TRACKED_VERSION_FILES)

    real_replace = Path.replace
    calls = 0

    def _flaky_replace(self: Path, target: os.PathLike[str] | str) -> Path:
        nonlocal calls
        calls += 1
        if calls == 5:
            raise OSError("simulated mid-bump write failure")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", _flaky_replace)

    rc = bumper.main(["0.7.0", "--date", "2026-12-08", "--skip-client-gen", "--repo-root", str(tmp_path)])
    assert rc == 1
    assert "simulated mid-bump write failure" in capsys.readouterr().err
    assert _snapshot_bytes(tmp_path, bumper.TRACKED_VERSION_FILES) == before
    assert list(tmp_path.rglob("*.tmp")) == []


@pytest.mark.parametrize(
    ("rel_path", "old_tmpl", "new_token", "expected_msg"),
    [
        (
            "site/methodology.html",
            'class="version-pill">v{semver}<',
            'class="version-pill">v0.5.0<',
            "methodology.html",
        ),
        ("site/systems.html", 'class="version-pill">v{semver}<', 'class="version-pill">v0.5.0<', "systems.html"),
        ("site/cite.html", 'class="version-pill">v{semver}<', 'class="version-pill">v0.5.0<', "cite.html"),
        (
            "Cargo.lock",
            'name = "fuse-desktop"\nversion = "{semver}"',
            'name = "fuse-desktop"\nversion = "0.5.0"',
            "Cargo.lock",
        ),
        (
            "engine/uv.lock",
            'name = "fused-engine"\nversion = "{pep440}"',
            'name = "fused-engine"\nversion = "0.5.0"',
            "uv.lock",
        ),
        ("CHANGELOG.md", "## [{semver}]", "## [0.5.0]", r"CHANGELOG\.md"),
    ],
)
def test_check_drift_catches_expanded_site_pills_and_lockfile_drift(
    tmp_path: Path, rel_path: str, old_tmpl: str, new_token: str, expected_msg: str
) -> None:
    """Expanded _check_docs_version_parity detects drift in methodology/systems/cite pills and Cargo/uv locks."""
    bumper = _load_tool("fuse_test_bump_for_drift", "bump_version.py")
    drift = _load_tool("fuse_test_drift_expanded", "check_drift.py")
    live_semver, live_pep440 = _live_repo_version()
    _copy_real_version_tree(tmp_path, bumper.TRACKED_VERSION_FILES)

    old_token = old_tmpl.format(semver=live_semver, pep440=live_pep440)
    target = tmp_path / rel_path
    content = target.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert old_token in content
    target.write_text(content.replace(old_token, new_token, 1), encoding="utf-8")

    with pytest.raises(RuntimeError, match=expected_msg):
        drift.check_version_parity(tmp_path)


def test_release_notes_extract_changelog_and_error_cases(tmp_path: Path, capsys: CaptureFixture[str]) -> None:
    """extract-changelog extracts exact version section and fails non-zero on missing/empty sections."""
    rn = _load_tool("fuse_test_release_notes_cl", "release_notes.py")
    out_file = tmp_path / "out/release_notes.md"

    rc = rn.main(
        [
            "extract-changelog",
            "--version",
            "0.6.0",
            "--changelog",
            str(_REPO_ROOT / "CHANGELOG.md"),
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    raw = out_file.read_bytes()
    assert b"\r\n" not in raw
    extracted = raw.decode("utf-8")
    assert extracted.startswith("## [0.6.0] - 2026-12-07\n")
    assert "0.6-01" in extracted
    assert "## [0.5.0]" not in extracted

    rc_missing = rn.main(
        [
            "extract-changelog",
            "--version",
            "9.9.9",
            "--changelog",
            str(_REPO_ROOT / "CHANGELOG.md"),
            "--output",
            str(out_file),
        ]
    )
    assert rc_missing == 1
    assert "not found" in capsys.readouterr().err

    empty_cl = tmp_path / "EMPTY_CHANGELOG.md"
    empty_cl.write_text(
        "# Changelog\n\n## [0.7.0] - 2026-12-08\n\n   \n## [0.6.0] - 2026-12-07\n- item\n", encoding="utf-8"
    )
    rc_empty = rn.main(
        ["extract-changelog", "--version", "0.7.0", "--changelog", str(empty_cl), "--output", str(out_file)]
    )
    assert rc_empty == 1
    assert "is empty" in capsys.readouterr().err


def test_release_notes_write_checksums_format_sorting_and_empty_error(
    tmp_path: Path, capsys: CaptureFixture[str]
) -> None:
    """write-checksums emits LF <sha256>  <filename> sidecars and sorted CHECKSUMS.txt, failing if none exist."""
    rn = _load_tool("fuse_test_release_notes_sums", "release_notes.py")
    empty_dist = tmp_path / "empty_dist"
    empty_dist.mkdir()
    assert rn.main(["write-checksums", "--dist-dir", str(empty_dist), "--version", "0.7.0"]) == 1
    assert "No versioned release artifacts" in capsys.readouterr().err

    dist = tmp_path / "dist"
    dist.mkdir()
    artifacts = {
        "FUSE-0.7.0-win-x64.zip": b"zip-payload-v070",
        "FUSE-0.7.0-win-x64-setup.exe": b"nsis-installer-v070",
        "FUSE-0.7.0-sbom.cdx.json": b'{"bomFormat":"CycloneDX"}',
    }
    for name, payload in artifacts.items():
        (dist / name).write_bytes(payload)
    (dist / "unrelated.txt").write_text("ignore me\n", encoding="utf-8")

    assert rn.main(["write-checksums", "--dist-dir", str(dist), "--version", "0.7.0"]) == 0

    expected_lines: list[str] = []
    for name in sorted(artifacts):
        digest = hashlib.sha256(artifacts[name]).hexdigest()
        line = f"{digest}  {name}\n"
        expected_lines.append(line)
        sidecar = (dist / f"{name}.sha256").read_bytes()
        assert b"\r\n" not in sidecar
        assert sidecar.decode("utf-8") == line

    assert not (dist / "FUSE-0.7.0-win-x64.msi.sha256").exists()
    assert not (dist / "unrelated.txt.sha256").exists()
    checksums_raw = (dist / "CHECKSUMS.txt").read_bytes()
    assert b"\r\n" not in checksums_raw
    assert checksums_raw.decode("utf-8") == "".join(expected_lines)


def test_release_notes_accepts_rc_versions_and_rejects_invalid_semver(
    tmp_path: Path, capsys: CaptureFixture[str]
) -> None:
    """release_notes.py supports strict X.Y.Z-rcN for changelogs and checksums while rejecting invalid prereleases."""
    rn = _load_tool("fuse_test_release_notes_rc", "release_notes.py")
    cl = tmp_path / "CHANGELOG.md"
    cl.write_text("# Changelog\n\n## [1.0.0-rc1] - 2027-02-01\n\n- RC1 candidate.\n", encoding="utf-8")
    out_file = tmp_path / "release_notes.md"

    assert (
        rn.main(["extract-changelog", "--version", "1.0.0-rc1", "--changelog", str(cl), "--output", str(out_file)]) == 0
    )
    assert out_file.read_text(encoding="utf-8").startswith("## [1.0.0-rc1] - 2027-02-01\n\n- RC1 candidate.\n")

    dist = tmp_path / "dist"
    dist.mkdir()
    zip_name = "FUSE-1.0.0-rc1-win-x64.zip"
    (dist / zip_name).write_bytes(b"rc1-zip")
    assert rn.main(["write-checksums", "--dist-dir", str(dist), "--version", "1.0.0-rc1"]) == 0
    expected_digest = hashlib.sha256(b"rc1-zip").hexdigest()
    assert (dist / "CHECKSUMS.txt").read_text(encoding="utf-8") == f"{expected_digest}  {zip_name}\n"

    for bad_ver in ("1.0.0-rc0", "1.0.0-rc01", "1.0.0-beta", "01.0.0", "v1.0.0", "1.0"):
        assert (
            rn.main(["extract-changelog", "--version", bad_ver, "--changelog", str(cl), "--output", str(out_file)]) == 1
        )
        assert "Invalid semver" in capsys.readouterr().err


def test_sign_artifacts_ps1_ast_parse_dry_run_and_require_signature_guard(tmp_path: Path) -> None:
    """sign_artifacts.ps1 parses cleanly in PowerShell AST, dry-runs without creds, and fails on unsigned -RequireSignature."""
    script = _REPO_ROOT / "tools/sign_artifacts.ps1"
    parse_cmd = (
        f"$errs = $null; [void][System.Management.Automation.Language.Parser]::ParseFile("
        f"'{script}', [ref]$null, [ref]$errs); "
        f"if ($errs.Count -gt 0) {{ $errs | ForEach-Object {{ Write-Error $_.Message }}; exit 1 }}"
    )
    ast_proc = subprocess.run(_pwsh_cmd("-Command", parse_cmd), capture_output=True, text=True, check=False)
    assert ast_proc.returncode == 0, ast_proc.stderr

    dummy_exe = tmp_path / "FUSE-0.7.0-win-x64-setup.exe"
    dummy_exe.write_bytes(b"MZ" + b"\x00" * 128)

    dry_proc = subprocess.run(
        _pwsh_cmd("-File", str(script), "-Paths", str(dummy_exe)),
        capture_output=True,
        text=True,
        env=_clean_signing_env(),
        check=False,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    assert "[DRY-RUN]" in dry_proc.stdout

    dummy_msi = tmp_path / "FUSE-0.7.0-win-x64.msi"
    dummy_msi.write_bytes(b"MSI" + b"\x00" * 128)
    multi_dry_cmd = f"& '{script}' -Paths @('{dummy_exe}', '{dummy_msi}'); exit $LASTEXITCODE"
    multi_dry = subprocess.run(
        _pwsh_cmd("-Command", multi_dry_cmd), capture_output=True, text=True, env=_clean_signing_env(), check=False
    )
    assert multi_dry.returncode == 0, multi_dry.stderr
    assert "skipping signing for 2 file(s):" in multi_dry.stdout

    partial_azure = subprocess.run(
        _pwsh_cmd("-File", str(script), "-Paths", str(dummy_exe)),
        capture_output=True,
        text=True,
        env=_clean_signing_env({"AZURE_SIGNING_ENDPOINT": "https://eus.codesigning.azure.net/"}),
        check=False,
    )
    assert partial_azure.returncode != 0
    assert "Incomplete Azure Trusted Signing configuration" in partial_azure.stderr

    if sys.platform == "win32":
        req_proc = subprocess.run(
            _pwsh_cmd("-File", str(script), "-Paths", str(dummy_exe), "-RequireSignature"),
            capture_output=True,
            text=True,
            env=_clean_signing_env(),
            check=False,
        )
        assert req_proc.returncode != 0
        assert "Authenticode verification failed" in req_proc.stderr

        verify_proc = subprocess.run(
            _pwsh_cmd("-File", str(script), "-Paths", str(dummy_exe), "-VerifyOnly"),
            capture_output=True,
            text=True,
            env=_clean_signing_env(),
            check=False,
        )
        assert verify_proc.returncode != 0
        assert "Authenticode verification failed" in verify_proc.stderr

        multi_verify_cmd = f"& '{script}' -Paths @('{dummy_exe}', '{dummy_msi}') -VerifyOnly; exit $LASTEXITCODE"
        multi_verify = subprocess.run(
            _pwsh_cmd("-Command", multi_verify_cmd),
            capture_output=True,
            text=True,
            env=_clean_signing_env(),
            check=False,
        )
        assert multi_verify.returncode != 0
        assert dummy_exe.name in multi_verify.stderr
        assert dummy_msi.name in multi_verify.stderr
        assert "was not found" not in multi_verify.stderr


@pytest.mark.skipif(sys.platform != "win32", reason="Authenticode Security module check is Windows-only")
def test_sign_artifacts_ps1_survives_poisoned_psmodulepath(tmp_path: Path) -> None:
    """sign_artifacts.ps1 loads $PSHOME's Security module even when PSModulePath shadows it (pwsh -> powershell.exe)."""
    script = _REPO_ROOT / "tools/sign_artifacts.ps1"
    dummy_exe = tmp_path / "FUSE-0.7.0-win-x64-setup.exe"
    dummy_exe.write_bytes(b"MZ" + b"\x00" * 128)

    fake_mod_root = tmp_path / "pwsh7_modules"
    fake_sec = fake_mod_root / "Microsoft.PowerShell.Security"
    fake_sec.mkdir(parents=True)
    (fake_sec / "Microsoft.PowerShell.Security.psd1").write_text(
        "@{ RootModule = 'IncompatiblePwsh7.dll'; ModuleVersion = '7.0.0.0'; "
        "CmdletsToExport = @('Get-AuthenticodeSignature') }\n",
        encoding="utf-8",
    )

    base_env = _clean_signing_env()
    existing_mp = base_env.get("PSModulePath", "")
    poisoned_env = {k: v for k, v in base_env.items() if k.lower() != "psmodulepath"}
    poisoned_env["PSModulePath"] = f"{fake_mod_root};{existing_mp}" if existing_mp else str(fake_mod_root)

    proc = subprocess.run(
        _pwsh_cmd("-File", str(script), "-Paths", str(dummy_exe), "-VerifyOnly"),
        capture_output=True,
        text=True,
        env=poisoned_env,
        check=False,
    )
    assert proc.returncode != 0
    assert "Authenticode verification failed" in proc.stderr


def _assert_workflow_hardened(rel_wf: str) -> dict[Any, Any]:
    sha_pin_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    wf: dict[Any, Any] = yaml.safe_load((_REPO_ROOT / rel_wf).read_text(encoding="utf-8"))
    assert isinstance(wf, dict)
    assert "jobs" in wf
    for jname, job in wf["jobs"].items():
        for step in job.get("steps", []):
            uses = step.get("uses")
            if uses is not None:
                assert sha_pin_re.fullmatch(uses), f"{rel_wf}:{jname} unpinned: {uses}"
            run_body = step.get("run")
            if run_body is not None:
                assert "${{" not in str(run_body), f"{rel_wf}:{jname} interpolation in run"
    return wf


def test_wave3_release_and_ci_workflows_hardening_and_topology() -> None:
    """Verify release.yml/ci.yml SHA pinning, zero run interpolation, publish-release gate, and run_e2e_tauri."""
    rel_wf = _assert_workflow_hardened(".github/workflows/release.yml")
    assert set(rel_wf["jobs"]) == {"verify-e2e", "build-portable", "publish-release"}
    assert rel_wf["jobs"]["publish-release"]["needs"] == ["verify-e2e", "build-portable"]
    assert rel_wf["jobs"]["publish-release"]["permissions"] == {"contents": "write"}
    rel_text = (_REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    assert "GH_REPO: ${{ github.repository }}" in rel_text
    assert '--repo "${GH_REPO}"' in rel_text
    assert '& ./tools/sign_artifacts.ps1 -Paths @("dist/FUSE/FUSE.exe", $exePath, $msiPath) -VerifyOnly' in rel_text
    assert "-File tools/sign_artifacts.ps1 -Paths @(" not in rel_text

    ci_wf = _assert_workflow_hardened(".github/workflows/ci.yml")
    assert ci_wf[True]["workflow_dispatch"]["inputs"]["run_e2e_tauri"]["type"] == "boolean"
    assert "verify-e2e-tauri" in ci_wf["jobs"]


def test_wave3_build_portable_versioned_wiring_and_ast() -> None:
    """Verify build_portable.ps1 versioned artifacts/switches and PowerShell AST validity."""
    build_ps1 = (_REPO_ROOT / "tools/build_portable.ps1").read_text(encoding="utf-8")
    for token in (
        "FUSE-$Version-win-x64.zip",
        "FUSE-$Version-sbom.cdx.json",
        "FUSE-$Version-win-x64-setup.exe",
        "FUSE-$Version-win-x64.msi",
        "sign_artifacts.ps1",
        "build_installers.ps1",
        "smoke_readonly_ntfs.ps1",
        "run_e2e_tauri.ps1",
        "write-checksums",
    ):
        assert token in build_ps1

    ver_match = re.search(r"\$Version\s+-notmatch\s+'([^']+)'", build_ps1)
    assert ver_match is not None
    ver_re = re.compile(ver_match.group(1))
    assert ver_re.fullmatch("1.0.0") is not None
    assert ver_re.fullmatch("1.0.0-rc1") is not None
    assert ver_re.fullmatch("1.0.0-rc0") is None
    assert ver_re.fullmatch("1.0.0-beta") is None
    assert ver_re.fullmatch("01.0.0") is None

    for script_rel in ("tools/build_portable.ps1", "tools/portable_helpers.ps1"):
        script = _REPO_ROOT / script_rel
        parse_cmd = (
            f"$errs = $null; [void][System.Management.Automation.Language.Parser]::ParseFile("
            f"'{script}', [ref]$null, [ref]$errs); "
            f"if ($errs.Count -gt 0) {{ $errs | ForEach-Object {{ Write-Error $_.Message }}; exit 1 }}"
        )
        proc = subprocess.run(_pwsh_cmd("-Command", parse_cmd), capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
