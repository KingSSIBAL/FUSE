"""Unit tests for tools/check_drift.py, tools/check_academic_site.py, and Wave 1-3 tooling/release regressions."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tomllib
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

import coverage
import pytest
import yaml
from hypothesis import settings as hyp_settings

from fused_engine import __version__
from fused_engine.schemas import HealthResponse
from fused_engine.storage.models import Meta
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.monkeypatch import MonkeyPatch

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_tool(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / "tools" / filename)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pwsh_cmd(*extra_args: str) -> list[str]:
    exe = shutil.which("pwsh") or "powershell.exe"
    cmd = [exe, "-NoLogo", "-NoProfile"]
    if sys.platform == "win32":
        cmd.extend(["-ExecutionPolicy", "Bypass"])
    cmd.extend(extra_args)
    return cmd


def _load_ps1_modmap() -> dict[str, list[str]]:
    proc = subprocess.run(
        _pwsh_cmd("-File", str(_REPO_ROOT / "tools/run_mutation.ps1"), "-DumpModuleMap"),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    raw: dict[str, str] = json.loads(proc.stdout)
    assert raw
    return {mod: tests.split() for mod, tests in raw.items()}


def _write_synthetic_version_tree(root: Path, version: str = "0.3.0", rel_date: str = "2026-12-03") -> None:
    core = version.split("-", 1)[0]
    pep440 = version.replace("-rc", "rc")
    (root / "apps/desktop/src-tauri/src").mkdir(parents=True, exist_ok=True)
    (root / "engine/src/fused_engine").mkdir(parents=True, exist_ok=True)
    (root / "site/assets").mkdir(parents=True, exist_ok=True)
    (root / "package.json").write_text(json.dumps({"version": version}), encoding="utf-8")
    (root / "apps/desktop/package.json").write_text(json.dumps({"version": version}), encoding="utf-8")
    (root / "apps/desktop/src-tauri/Cargo.toml").write_text(
        f'[package]\nname = "fuse-desktop"\nversion = "{version}"\n', encoding="utf-8"
    )
    (root / "apps/desktop/src-tauri/tauri.conf.json").write_text(json.dumps({"version": version}), encoding="utf-8")
    (root / "apps/desktop/src-tauri/windows-app-manifest.xml").write_text(
        f'<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0"><assemblyIdentity version="{core}.0" name="FUSE"/></assembly>',
        encoding="utf-8",
    )
    (root / "apps/desktop/src-tauri/src/supervisor.rs").write_text(
        f'fn default_version() -> String {{ "{version}".to_string() }}\n', encoding="utf-8"
    )
    (root / "engine/pyproject.toml").write_text(
        f'[project]\nname = "fused-engine"\nversion = "{pep440}"\n', encoding="utf-8"
    )
    (root / "engine/src/fused_engine/__init__.py").write_text(f'__version__ = "{pep440}"\n', encoding="utf-8")
    (root / "CITATION.cff").write_text(
        f'cff-version: 1.2.0\ntitle: "FUSE"\nauthors:\n  - family-names: "Agub"\nversion: "{version}"\ndate-released: "{rel_date}"\nlicense: "GPL-3.0-or-later"\n',
        encoding="utf-8",
    )
    (root / "site/cite.html").write_text(
        f'<span class="version-pill">v{version}</span>\n'
        f'<pre id="cff-download-source">\nversion: "{version}"\ndate-released: "{rel_date}"\n</pre>\n',
        encoding="utf-8",
    )
    (root / "site/assets/citation-studio.js").write_text(
        f'const CFF = `\nversion: "{version}"\ndate-released: "{rel_date}"\n`;\n', encoding="utf-8"
    )
    major_minor = ".".join(core.split(".")[:2])
    (root / "site/index.html").write_text(
        f'<span class="version-pill">v{version}</span><span>Published {rel_date}</span>\n', encoding="utf-8"
    )
    (root / "site/methodology.html").write_text(f'<span class="version-pill">v{version}</span>\n', encoding="utf-8")
    (root / "site/systems.html").write_text(f'<span class="version-pill">v{version}</span>\n', encoding="utf-8")
    (root / "site/benchmarks.html").write_text(f'<span class="version-pill">v{version}</span>\n', encoding="utf-8")
    (root / "Cargo.lock").write_text(
        f'version = 4\n\n[[package]]\nname = "fuse-desktop"\nversion = "{version}"\n', encoding="utf-8"
    )
    (root / "engine/uv.lock").write_text(
        f'version = 1\n\n[[package]]\nname = "fused-engine"\nversion = "{pep440}"\n', encoding="utf-8"
    )
    (root / "SECURITY.md").write_text(
        f"| `{major_minor}.x` | :white_check_mark: Yes |\n| `< {major_minor}.0` | :x: No |\n", encoding="utf-8"
    )
    (root / "THIRD_PARTY_NOTICES.txt").write_text(f"FUSE — Version {version}\n", encoding="utf-8")
    (root / "CHANGELOG.md").write_text(f"# Changelog\n\n## [{version}] - {rel_date}\n\n- Release.\n", encoding="utf-8")


def _html_page(
    filename: str, title: str, h1: str, *, lab_id: str | None = None, extra_body: str = "", extra_head: str = ""
) -> str:
    lab_div = f'<div id="{lab_id}">lab</div>' if lab_id else ""
    nav_items = ("index.html", "methodology.html", "systems.html", "benchmarks.html", "cite.html")
    nav_links = "".join(f'<a href="{n}"{' aria-current="page"' if n == filename else ""}>{n}</a>' for n in nav_items)
    return (
        f"<!doctype html><html><head><title>{title}</title>"
        f'<link rel="stylesheet" href="assets/styles.css">{extra_head}</head>'
        f'<body><nav>{nav_links}</nav><main id="main-content"><h1 id="top">{h1}</h1>'
        f"{lab_div}{extra_body}</main></body></html>"
    )


def _write_synthetic_site(root: Path) -> None:
    (root / "site/assets").mkdir(parents=True, exist_ok=True)
    (root / ".github/workflows").mkdir(parents=True, exist_ok=True)
    for asset in ("styles.css", "site.js", "b3-lab.js", "benchmark-explorer.js", "citation-studio.js"):
        (root / "site/assets" / asset).write_text("/* valid offline asset */\n", encoding="utf-8")
    pages: list[tuple[str, str, str, str | None]] = [
        ("index.html", "FUSE Overview", "Overview Heading", None),
        ("methodology.html", "FUSE Methodology", "Methodology Heading", "fs-lab"),
        ("systems.html", "FUSE Systems", "Systems Heading", "b3-lab"),
        ("benchmarks.html", "FUSE Benchmarks", "Benchmarks Heading", "benchmark-explorer"),
        ("cite.html", "FUSE Citation", "Citation Heading", "citation-studio"),
    ]
    for fname, title, h1, lab in pages:
        (root / "site" / fname).write_text(_html_page(fname, title, h1, lab_id=lab), encoding="utf-8")
    (root / "CITATION.cff").write_text(
        'cff-version: 1.2.0\ntitle: "FUSE"\nauthors:\n  - family-names: "Agub"\nlicense: "GPL-3.0-or-later"\n',
        encoding="utf-8",
    )
    (root / ".github/workflows/pages.yml").write_text(
        "permissions: {}\njobs:\n  deploy:\n    runs-on: ubuntu-latest\n", encoding="utf-8"
    )


def _live_repo_version() -> tuple[str, str, str]:
    semver = str(json.loads((_REPO_ROOT / "package.json").read_text(encoding="utf-8"))["version"])
    pep440 = semver.replace("-rc", "rc")
    major_minor = ".".join(semver.split("-", 1)[0].split(".")[:2])
    return semver, pep440, major_minor


def test_check_drift_real_repo_and_synthetic_happy_path(tmp_path: Path) -> None:
    """Verify check_version_parity succeeds on the live repo and with both literal and env!(CARGO_PKG_VERSION) supervisor.rs."""
    drift = _load_tool("fuse_test_check_drift", "check_drift.py")
    live_semver, _, _ = _live_repo_version()
    assert drift.check_version_parity(_REPO_ROOT) == live_semver

    _write_synthetic_version_tree(tmp_path, version="0.5.1", rel_date="2026-12-06")
    assert drift.check_version_parity(tmp_path) == "0.5.1"

    _write_synthetic_version_tree(tmp_path, version="1.2.3", rel_date="2026-12-03")
    assert drift.check_version_parity(tmp_path) == "1.2.3"

    (tmp_path / "apps/desktop/src-tauri/src/supervisor.rs").write_text(
        'fn default_version() -> String {\n    env!("CARGO_PKG_VERSION").to_string()\n}\n', encoding="utf-8"
    )
    assert drift.check_version_parity(tmp_path) == "1.2.3"

    _write_synthetic_version_tree(tmp_path, version="1.0.0-rc1", rel_date="2027-02-01")
    assert drift.check_version_parity(tmp_path) == "1.0.0-rc1"


def test_check_drift_rc_prerelease_strict_pep440_and_manifest_guards(tmp_path: Path) -> None:
    """Verify check_version_parity enforces PEP-440 on Python files, core.0 on Win32 manifest, and rejects non-rc prereleases."""
    drift = _load_tool("fuse_test_check_drift_rc_guards", "check_drift.py")

    for bad_ver in ("1.0.0-beta", "1.0.0-rc0"):
        _write_synthetic_version_tree(tmp_path, version=bad_ver)
        with pytest.raises(RuntimeError, match=r"not X\.Y\.Z semver"):
            drift.check_version_parity(tmp_path)

    _write_synthetic_version_tree(tmp_path, version="1.0.0-rc1")
    (tmp_path / "engine/pyproject.toml").write_text(
        '[project]\nname = "fused-engine"\nversion = "1.0.0-rc1"\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match=r"Version parity drift.*pyproject\.toml"):
        drift.check_version_parity(tmp_path)

    _write_synthetic_version_tree(tmp_path, version="1.0.0-rc1")
    (tmp_path / "engine/uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "fused-engine"\nversion = "1.0.0-rc1"\n', encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match=r"Docs/site version parity drift.*uv\.lock"):
        drift.check_version_parity(tmp_path)

    _write_synthetic_version_tree(tmp_path, version="1.0.0-rc1")
    (tmp_path / "apps/desktop/src-tauri/windows-app-manifest.xml").write_text(
        '<assembly xmlns="urn:schemas-microsoft-com:asm.v1"><assemblyIdentity version="1.0.0.1" name="FUSE"/></assembly>',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="windows-app-manifest"):
        drift.check_version_parity(tmp_path)


def test_check_drift_version_and_citation_failure_modes(tmp_path: Path) -> None:
    """Verify check_version_parity catches version drift, CFF drift, invalid semver, and site date drift."""
    drift = _load_tool("fuse_test_check_drift_fail", "check_drift.py")
    _write_synthetic_version_tree(tmp_path)

    (tmp_path / "CITATION.cff").write_text(
        'cff-version: 1.2.0\ntitle: "FUSE"\nauthors:\n  - family-names: "Agub"\nversion: "0.2.9"\ndate-released: "2026-12-03"\nlicense: "GPL-3.0-or-later"\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=r"Version parity drift.*CITATION\.cff"):
        drift.check_version_parity(tmp_path)

    _write_synthetic_version_tree(tmp_path)
    (tmp_path / "site/cite.html").write_text('version: "0.3.0"\ndate-released: "2026-12-02"\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"Citation metadata drift.*site/cite\.html"):
        drift.check_version_parity(tmp_path)

    _write_synthetic_version_tree(tmp_path)
    (tmp_path / "site/index.html").write_text("<span>Published 2026-12-01</span>\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"Citation metadata drift.*site/index\.html"):
        drift.check_version_parity(tmp_path)

    _write_synthetic_version_tree(tmp_path)
    (tmp_path / "apps/desktop/src-tauri/windows-app-manifest.xml").write_text(
        '<assembly xmlns="urn:schemas-microsoft-com:asm.v1"><assemblyIdentity version="0.3.1.0" name="FUSE"/></assembly>',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="windows-app-manifest"):
        drift.check_version_parity(tmp_path)

    _write_synthetic_version_tree(tmp_path)
    (tmp_path / "site/benchmarks.html").write_text('<span class="version-pill">v0.2.0</span>\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"Docs/site version parity drift.*site/benchmarks\.html"):
        drift.check_version_parity(tmp_path)

    _write_synthetic_version_tree(tmp_path)
    (tmp_path / "SECURITY.md").write_text(
        "| `0.2.x` | :white_check_mark: Yes |\n| `< 0.2.0` | :x: No |\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match=r"Docs/site version parity drift.*SECURITY\.md"):
        drift.check_version_parity(tmp_path)

    _write_synthetic_version_tree(tmp_path)
    (tmp_path / "THIRD_PARTY_NOTICES.txt").write_text("FUSE — Version 0.2.0\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"Docs/site version parity drift.*THIRD_PARTY_NOTICES\.txt"):
        drift.check_version_parity(tmp_path)

    _write_synthetic_version_tree(tmp_path)
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## [0.2.0] - 2026-12-01\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"Docs/site version parity drift.*CHANGELOG\.md"):
        drift.check_version_parity(tmp_path)

    _write_synthetic_version_tree(tmp_path, version="0.3")
    with pytest.raises(RuntimeError, match=r"not X\.Y\.Z semver"):
        drift.check_version_parity(tmp_path)


def test_check_drift_duckdb_extension_pin_parity(tmp_path: Path) -> None:
    """Verify check_duckdb_extension_pin_parity passes on live repo and catches missing, extra, or mismatched digests."""
    drift = _load_tool("fuse_test_check_drift_ext_pins", "check_drift.py")
    live_pins = drift.check_duckdb_extension_pin_parity(_REPO_ROOT)
    assert ("1.5.6", "windows_amd64", "excel.duckdb_extension") in live_pins
    assert ("1.5.6", "windows_amd64", "splink_udfs.duckdb_extension") in live_pins

    (tmp_path / "tools").mkdir(parents=True)
    (tmp_path / "engine/src/fused_engine/storage").mkdir(parents=True)
    h1 = "a" * 64
    h2 = "b" * 64
    pins_file = tmp_path / "tools/pins.toml"
    rt_file = tmp_path / "engine/src/fused_engine/storage/duckdb_runtime.py"
    pins_file.write_text(
        "[duckdb_extensions]\n"
        'version = "1.5.6"\n'
        'platform = "windows_amd64"\n'
        f'"resources/duckdb_extensions/v1.5.6/windows_amd64/splink_udfs.duckdb_extension" = "{h1}"\n'
        f'"resources/duckdb_extensions/v1.5.6/windows_amd64/excel.duckdb_extension" = "{h2}"\n',
        encoding="utf-8",
    )
    rt_file.write_text(
        "BUNDLED_EXTENSION_SHA256: dict[tuple[str, str, str], str] = {\n"
        f'    ("1.5.6", "windows_amd64", "splink_udfs.duckdb_extension"): "{h1}",\n'
        f'    ("1.5.6", "windows_amd64", "excel.duckdb_extension"): "{h2}",\n'
        "}\n",
        encoding="utf-8",
    )
    assert drift.check_duckdb_extension_pin_parity(tmp_path) == {
        ("1.5.6", "windows_amd64", "splink_udfs.duckdb_extension"): h1,
        ("1.5.6", "windows_amd64", "excel.duckdb_extension"): h2,
    }

    # Mismatched digest
    rt_file.write_text(
        "BUNDLED_EXTENSION_SHA256 = {\n"
        f'    ("1.5.6", "windows_amd64", "splink_udfs.duckdb_extension"): "{"c" * 64}",\n'
        f'    ("1.5.6", "windows_amd64", "excel.duckdb_extension"): "{h2}",\n'
        "}\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=r"DuckDB extension SHA-256 drift.*mismatched=.*splink_udfs"):
        drift.check_duckdb_extension_pin_parity(tmp_path)

    # Missing digest
    rt_file.write_text(
        f'BUNDLED_EXTENSION_SHA256 = {{("1.5.6", "windows_amd64", "splink_udfs.duckdb_extension"): "{h1}"}}\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=r"DuckDB extension SHA-256 drift.*missing=.*excel"):
        drift.check_duckdb_extension_pin_parity(tmp_path)

    # Extra digest
    rt_file.write_text(
        "BUNDLED_EXTENSION_SHA256 = {\n"
        f'    ("1.5.6", "windows_amd64", "splink_udfs.duckdb_extension"): "{h1}",\n'
        f'    ("1.5.6", "windows_amd64", "excel.duckdb_extension"): "{h2}",\n'
        f'    ("1.5.6", "windows_amd64", "extra.duckdb_extension"): "{"d" * 64}",\n'
        "}\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=r"DuckDB extension SHA-256 drift.*extra=.*extra\.duckdb_extension"):
        drift.check_duckdb_extension_pin_parity(tmp_path)


def test_check_drift_bundle_budget_ceiling_and_missing_chunk(tmp_path: Path) -> None:
    """Verify check_bundle_budget enforces the 300 KB Vite entry ceiling and rejects missing builds."""
    drift = _load_tool("fuse_test_check_drift_bundle", "check_drift.py")
    assets = tmp_path / "apps/desktop/dist/assets"
    assets.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="No dist/assets/index-"):
        drift.check_bundle_budget(tmp_path)

    chunk = assets / "index-abc123.js"
    chunk.write_bytes(b"x" * (drift.BUNDLE_CEILING_BYTES - 1))
    drift.check_bundle_budget(tmp_path)

    chunk.write_bytes(b"x" * drift.BUNDLE_CEILING_BYTES)
    with pytest.raises(RuntimeError, match=">= 300 KB"):
        drift.check_bundle_budget(tmp_path)


def test_check_academic_site_real_repo_and_case_insensitive_schemes(tmp_path: Path) -> None:
    """Verify check_academic_site passes on live repo, allows HTTP(S)://, MAILTO:, DATA:, and drops --subset."""
    site_mod = _load_tool("fuse_test_site_ok", "check_academic_site.py")
    assert site_mod.check_academic_site(_REPO_ROOT) == []
    assert site_mod.main(["--root", str(_REPO_ROOT)]) == 0

    with pytest.raises(SystemExit):
        site_mod.main(["--subset", "deep"])

    _write_synthetic_site(tmp_path)
    (tmp_path / "site/assets/styles.css").write_text(
        ".a{background:url('DATA:image/gif;base64,R0lGODlhAQABAAAAACw=');clip-path:url(#top);}\n", encoding="utf-8"
    )
    links = (
        '<a href="HTTPS://github.com/KingSSIBAL/FUSE">Repo</a>'
        '<a href="HTTP://example.org/doc">Http</a>'
        '<a href="MAILTO:test@example.edu">Mail</a>'
        '<a href="methodology.html#fs-lab">Lab</a>'
        '<img src="DATA:image/gif;base64,R0lGODlhAQABAAAAACw=" alt="px">'
        '<img src="" alt="empty">'
    )
    (tmp_path / "site/index.html").write_text(
        _html_page("index.html", "FUSE Overview", "Overview Heading", extra_body=links), encoding="utf-8"
    )
    assert site_mod.check_academic_site(tmp_path) == []


def test_check_academic_site_blocks_javascript_traversal_and_broken_anchors(tmp_path: Path) -> None:
    """Verify mixed-case JavaScript:, hostless http:, protocol-relative URLs, path traversal, and missing fragments fail."""
    site_mod = _load_tool("fuse_test_site_links", "check_academic_site.py")
    _write_synthetic_site(tmp_path)
    (tmp_path / "outside.css").write_text("body{}", encoding="utf-8")
    (tmp_path / "site/assets/styles.css").write_text(
        ".x{background:url('../../outside.css');}.y{background:url('JavaScript:void');}\n", encoding="utf-8"
    )
    bad_body = (
        '<a href="JavaScript:index.html">Bypass1</a>'
        '<a href="jAvAsCrIpT:alert(1)">Bypass2</a>'
        '<a href="http:index.html">HostlessHttp</a>'
        '<a href="//evil.example.org/p">ProtoRel</a>'
        '<a href="../CITATION.cff">Escape</a>'
        '<a href="cite.html#missing-frag">BrokenFrag</a>'
    )
    bad_head = '<script src="https://cdn.example.com/x.js"></script><script src="JavaScript:void"></script>'
    (tmp_path / "site/index.html").write_text(
        _html_page("index.html", "FUSE Overview", "Overview Heading", extra_body=bad_body, extra_head=bad_head),
        encoding="utf-8",
    )

    errors = site_mod.check_academic_site(tmp_path)
    assert any("disallowed anchor href 'JavaScript:index.html'" in e for e in errors)
    assert any("disallowed anchor href 'jAvAsCrIpT:alert(1)'" in e for e in errors)
    assert any("disallowed anchor href 'http:index.html'" in e for e in errors)
    assert any("disallowed anchor href '//evil.example.org/p'" in e for e in errors)
    assert any("path escapes site/ directory" in e for e in errors)
    assert any("anchor fragment '#missing-frag' not found" in e for e in errors)
    assert sum("external network URL in <script src> is forbidden" in e for e in errors) == 2
    assert any("missing local CSS asset '../../outside.css'" in e for e in errors)
    assert any("external CSS URL is forbidden (JavaScript:void)" in e for e in errors)


def test_check_academic_site_catches_malformed_yaml_banned_tokens_and_css(
    tmp_path: Path, capsys: CaptureFixture[str]
) -> None:
    """Verify malformed YAML, missing YAML keys, banned tokens, and external CSS URLs append structured errors."""
    site_mod = _load_tool("fuse_test_site_yaml", "check_academic_site.py")
    _write_synthetic_site(tmp_path)
    (tmp_path / "CITATION.cff").write_text("title: [unterminated\n", encoding="utf-8")
    (tmp_path / ".github/workflows/pages.yml").write_text("jobs: [\n", encoding="utf-8")
    (tmp_path / "site/assets/styles.css").write_text(
        f"@import url('https://fonts.example.com/x.css'); /* {site_mod.BANNED_TOKENS[0]} */\n", encoding="utf-8"
    )

    rc = site_mod.main(["--root", str(tmp_path)])
    stderr = capsys.readouterr().err
    assert rc == 1
    assert "CITATION.cff: malformed YAML" in stderr
    assert ".github/workflows/pages.yml: malformed YAML" in stderr
    assert "external CSS URL is forbidden" in stderr
    assert "prohibited attribution/identifier token" in stderr

    _write_synthetic_site(tmp_path)
    (tmp_path / "CITATION.cff").write_text('cff-version: 1.2.0\ntitle: "FUSE"\n', encoding="utf-8")
    (tmp_path / ".github/workflows/pages.yml").write_text("jobs:\n  deploy: {}\n", encoding="utf-8")
    key_errors = site_mod.check_academic_site(tmp_path)
    assert any("missing required CFF keys" in e for e in key_errors)
    assert any("invalid GitHub Actions workflow structure" in e for e in key_errors)


def test_cr_filter_preserves_runtime_fastapi_pydantic_sqlalchemy_and_dataclass_annotations(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Verify multi-hop indirect Pydantic subclasses, multi-arg FastAPI DI, non-route @pkg.dec, and AST cache."""
    cr = _load_tool("fuse_test_cr_filter_w1", "cr_filter_annotations.py")
    src = (
        "from __future__ import annotations\n"
        "import dataclasses, fastapi\n"
        "from typing import *\n"
        "from pydantic import RootModel\n"
        "from fused_engine.schemas.ingest import SourceConfigEntry\n"
        "class GrandLeaf(ChildEntry):\n"
        "    grand_flag: bool = True\n"
        "class ChildEntry(MidEntry):\n"
        "    child_id: int = 0\n"
        "class MidEntry(SourceConfigEntry):\n"
        "    mid_mode: str = 'a'\n"
        "class RootCfg(RootModel[int]):\n"
        "    tag: str = 'r'\n"
        "@dataclasses.dataclass\n"
        "class Box:\n"
        "    count: int = 1\n"
        "class PlainHelper:\n"
        "    plain_attr: int = 2\n"
        "def dep_default(item_id: int, store: object = fastapi.Depends()) -> bool:\n"
        "    return item_id > 0\n"
        "@pkg.dec\n"
        "def decorated_plain(a: int) -> str:\n"
        "    return str(a)\n"
        "@router.post('/items')\n"
        "async def create_item(body: GrandLeaf, flag: bool = True) -> dict[str, int]:\n"
        "    local_val: int | str = 1 + 2\n"
        "    return {'ok': int(local_val)}\n"
    )
    mod_file = tmp_path / "router_mod.py"
    mod_file.write_text(src, encoding="utf-8")
    uneval_rows = {sp[0][0] for sp in cr.collect_unevaluated_spans(mod_file)}
    assert not ({7, 9, 11, 13, 16, 25} & uneval_rows)
    assert {18, 19, 22, 26}.issubset(uneval_rows)
    spans_line19 = [sp for sp in cr.collect_unevaluated_spans(mod_file) if sp[0][0] == 19]
    assert len(spans_line19) == 1
    assert spans_line19[0][0][1] > 60
    spans_line22 = [sp for sp in cr.collect_unevaluated_spans(mod_file) if sp[0][0] == 22]
    assert len(spans_line22) == 2

    # P5-A10-01: exact new_rem hunk countdown across multi-file diff without 'diff --git' headers
    multi_diff = (
        "--- a/pkg/m.py\n"
        "+++ b/pkg/m.py\n"
        "@@ -1,2 +1,2 @@\n"
        " x = 1\n"
        "--- old_triple_minus\n"
        "+++ fake_header_inside_hunk\n"
        "@@ -10 +11,2 @@\n"
        "-old = 1\n"
        "\\ No newline at end of file\n"
        "+++ first_added_plus\n"
        "+++ second_added_plus\n"
        "--- a/pkg/next.py\n"
        "+++ b/pkg/next.py\n"
        "@@ -4 +4 @@\n"
        "-a\n"
        "+b\n"
    )
    assert cr.parse_unified_diff(multi_diff) == {"pkg/m.py": [(1, 2), (11, 12)], "pkg/next.py": [(4, 4)]}

    # PA2-A10-01: collect_unevaluated_spans called once per module across many mutants
    db = tmp_path / "cache.sqlite"
    with closing(sqlite3.connect(db)) as con:
        con.execute("CREATE TABLE work_items (job_id TEXT PRIMARY KEY)")
        con.execute(
            "CREATE TABLE mutation_specs (job_id TEXT, module_path TEXT, operator_name TEXT, operator_args TEXT, occurrence INTEGER, start_pos_row INTEGER, start_pos_col INTEGER, end_pos_row INTEGER, end_pos_col INTEGER, definition_name TEXT)"
        )
        con.execute(
            "CREATE TABLE work_results (job_id TEXT PRIMARY KEY, worker_outcome TEXT, output TEXT, test_outcome TEXT, diff TEXT)"
        )
        for idx in range(5):
            con.execute("INSERT INTO work_items VALUES (?)", (f"j{idx}",))
            con.execute(
                "INSERT INTO mutation_specs VALUES (?, ?, 'core/Add', '{}', 0, 26, 20, 26, 25, NULL)",
                (f"j{idx}", str(mod_file)),
            )
        con.commit()
    parse_calls = 0
    orig_collect = cr.collect_unevaluated_spans

    def counted_collect(p: Path) -> Any:
        nonlocal parse_calls
        parse_calls += 1
        return orig_collect(p)

    monkeypatch.setattr(cr, "collect_unevaluated_spans", counted_collect)
    cr.filter_session_db(db)
    assert parse_calls == 1


def test_sbom_strict_pins_and_frontend_cycle_guard(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Verify PA1-A10-01 strict pins.toml (pinned & unpinned_python) and PA3-A10-01 frontend cycle/diamond guard."""
    sbom = _load_tool("fuse_test_sbom_w1", "generate_sbom.py")
    real_pins_path = _REPO_ROOT / "tools/pins.toml"
    real_pins = real_pins_path.read_text(encoding="utf-8")

    pinned_by_name = {c["name"]: c for c in sbom._collect_pinned(real_pins_path, unpinned_python=False)}
    unpinned_by_name = {c["name"]: c for c in sbom._collect_pinned(real_pins_path, unpinned_python=True)}
    assert pinned_by_name["python-embed-amd64"]["hashes"] == [
        {"alg": "SHA-256", "content": "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"}
    ]
    assert "hashes" not in unpinned_by_name["python-embed-amd64"]
    assert (
        pinned_by_name["resources/duckdb_extensions/v1.5.6/windows_amd64/excel.duckdb_extension"]["version"] == "1.5.6"
    )

    bad_sha_pins = tmp_path / "bad_sha_pins.toml"
    company_seed_sha = tomllib.loads(real_pins)["libraries"]["resources/libraries/seed/company_legal_forms.csv"]
    bad_sha_pins.write_text(real_pins.replace(company_seed_sha, "not_a_sha256"), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid SHA-256 digest"):
        sbom._collect_pinned(bad_sha_pins)

    commented_pins = tmp_path / "commented_pins.toml"
    commented_pins.write_text(
        real_pins.replace('"resources/datasets/fake_1000.parquet"', '# "resources/datasets/fake_1000.parquet"'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing required resource pin"):
        sbom._collect_pinned(commented_pins)

    # Cyclic & pruned-diamond npm graph: root -> B (pruned first on LIFO pop) & root -> A <-> B (deep cycle) -> C
    pkg_a = tmp_path / "node_a"
    pkg_b = tmp_path / "node_b"
    pkg_c = tmp_path / "node_c"
    for d, n, lic in ((pkg_a, "pkg-a", "MIT"), (pkg_b, "pkg-b", "ISC"), (pkg_c, "pkg-c", "0BSD")):
        d.mkdir()
        (d / "package.json").write_text(json.dumps({"name": n, "version": "1.0.0", "license": lic}), encoding="utf-8")
    node_a_inner = {
        "version": "1.0.0",
        "path": str(pkg_a),
        "dependencies": {"pkg-b": {"version": "1.0.0", "path": str(pkg_b)}},
    }
    cyclic_tree = [
        {
            "dependencies": {
                "pkg-b": {"version": "1.0.0", "path": str(pkg_b)},
                "pkg-a": {
                    "version": "1.0.0",
                    "path": str(pkg_a),
                    "dependencies": {
                        "pkg-b": {
                            "version": "1.0.0",
                            "path": str(pkg_b),
                            "dependencies": {"pkg-c": {"version": "1.0.0", "path": str(pkg_c)}, "pkg-a": node_a_inner},
                        }
                    },
                },
            }
        }
    ]
    lic_calls = 0
    orig_res = sbom._resolve_npm_package_license

    def counted_lic(p: Path | None, root: Path, name: str) -> Any:
        nonlocal lic_calls
        lic_calls += 1
        return orig_res(p, root, name)

    monkeypatch.setattr(sbom, "_run", lambda *_a, **_kw: json.dumps(cyclic_tree))
    monkeypatch.setattr(sbom, "_resolve_npm_package_license", counted_lic)
    comps = sbom._collect_frontend_components(tmp_path)
    assert [c["name"] for c in comps] == ["pkg-a", "pkg-b", "pkg-c"]
    assert lic_calls == 3


def test_build_datasets_lf_seed_hashes_and_bench_poll_interval(tmp_path: Path) -> None:
    """Verify PA5-A10-01 LF seed CSV SHA-256 parity with pins.toml, PA1-A10-09 dead alias removal, and PA1-A10-10 poll interval."""
    bd = _load_tool("fuse_test_build_datasets", "build_datasets.py")
    assert not hasattr(bd, "build_all")

    pins = tomllib.loads((_REPO_ROOT / "tools/pins.toml").read_text(encoding="utf-8"))["libraries"]
    seeds = [
        (bd._COMPANY_SEED, "company_legal_forms.csv", "resources/libraries/seed/company_legal_forms.csv"),
        (bd._PERSON_SEED, "person_given_names.csv", "resources/libraries/seed/person_given_names.csv"),
        (bd._ADDRESS_SEED, "address_terms.csv", "resources/libraries/seed/address_terms.csv"),
    ]
    for spec, fname, pin_key in seeds:
        out = tmp_path / fname
        bd._write_seed(spec, out)
        raw = out.read_bytes()
        assert b"\r\n" not in raw
        assert hashlib.sha256(raw).hexdigest() == pins[pin_key]

    bench = _load_tool("fuse_test_bench_poll", "bench_10m_scale.py")
    mon = bench._ResourceMonitor(tmp_path)
    assert mon._interval_s == pytest.approx(0.5)


def test_w3_s2_01_run_mutation_modmap_paths_and_wave2_coverage() -> None:
    """Verify dynamically derived tools/run_mutation.ps1 module map exists on disk and includes PR #34 + Wave 2 files."""
    modmap = _load_ps1_modmap()
    src_root = _REPO_ROOT / "engine/src/fused_engine"
    eng_root = _REPO_ROOT / "engine"

    for mod, test_paths in modmap.items():
        assert (src_root / mod).is_dir() or (src_root / f"{mod}.py").is_file(), f"Missing module on disk: {mod}"
        assert test_paths, f"Empty test list for module: {mod}"
        for tok in test_paths:
            assert (eng_root / tok).is_file(), f"Missing unit test file on disk for {mod}: {tok}"

    all_mapped_tests = {tok for paths in modmap.values() for tok in paths}
    required_tests = {
        "tests/unit/test_blocking_metablocking.py",
        "tests/unit/test_cluster_ktruss_confidence.py",
        "tests/unit/test_incremental_drift_online_em.py",
        "tests/unit/test_review_active_cleanlab.py",
        "tests/unit/test_export_fd_survivorship_mi.py",
        "tests/unit/test_export_security.py",
        "tests/unit/test_comparisons.py",
        "tests/unit/test_cluster_sbl.py",
        "tests/unit/test_training_retrain.py",
    }
    assert required_tests.issubset(all_mapped_tests)

    required_split_modules = {
        "cluster/incremental_common",
        "cluster/incremental_drift",
        "cluster/incremental_persist",
        "cluster/incremental_scoring",
        "cluster/incremental_subgraph",
        "api/routers/dashboard_curves",
        "api/routers/dashboard_holdout",
        "api/routers/dashboard_holdout_context",
        "api/routers/dashboard_holdout_errors",
        "api/routers/dashboard_holdout_eval",
        "api/routers/dashboard_report",
        "api/routers/outputs_bridges",
        "api/routers/outputs_clusters",
        "api/routers/outputs_export",
        "api/routers/projects_crud",
        "api/routers/projects_query",
        "api/routers/dashboard_stats",
        "api/routers/review_common",
        "api/routers/review_labels",
        "api/routers/review_oracle",
        "api/routers/review_rounds",
        "api/routers/review_tickets",
        "splink_layer/charts",
        "splink_layer/em",
        "splink_layer/evaluation",
        "splink_layer/type_align",
        "training/model_registry",
        "training/retrain",
        "training/training_runner",
    }
    assert required_split_modules.issubset(modmap.keys())


def _run_nightly_plan_matrix(
    tmp_path: Path, *, event_name: str = "schedule", scope: str = "all", shard_filter: str = "", expect_rc: int = 0
) -> dict[str, str]:
    wf = yaml.safe_load((_REPO_ROOT / ".github/workflows/nightly-assurance.yml").read_text(encoding="utf-8"))
    step = wf["jobs"]["plan-matrix"]["steps"][0]
    match = re.search(r"python3 - <<'PY'\n(.*?)\nPY(?:\n|$)", str(step["run"]), flags=re.DOTALL)
    assert match is not None
    raw_lines = match.group(1).splitlines()
    non_empty = [len(line) - len(line.lstrip(" ")) for line in raw_lines if line.strip()]
    indent = min(non_empty) if non_empty else 0
    script = "\n".join(line[indent:] if len(line) >= indent else line for line in raw_lines)
    gh_out = tmp_path / "github_output.txt"
    gh_out.write_text("", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={"EVENT_NAME": event_name, "SCOPE": scope, "SHARD_FILTER": shard_filter, "GITHUB_OUTPUT": str(gh_out)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == expect_rc, f"rc={proc.returncode} stderr={proc.stderr}"
    if expect_rc != 0:
        return {}
    return dict(line.split("=", 1) for line in gh_out.read_text(encoding="utf-8").splitlines() if "=" in line)


def test_w3_s2_02_nightly_assurance_review_shards_and_module_parity(tmp_path: Path) -> None:
    """Verify nightly-assurance.yml stays within <= 130 mutate-py shards, <= 160 total jobs, 1 Windows runner, and covers all runtime modules."""
    modmap = _load_ps1_modmap()
    wf = yaml.safe_load((_REPO_ROOT / ".github/workflows/nightly-assurance.yml").read_text(encoding="utf-8"))
    plan = _run_nightly_plan_matrix(tmp_path, event_name="schedule")
    matrix_items: list[dict[str, str]] = json.loads(plan["py_matrix"])
    ui_items: list[dict[str, str]] = json.loads(plan["ui_matrix"])
    rust_core_items: list[str] = json.loads(plan["rust_core_shards"])
    assert 0 < len(matrix_items) <= 130
    py_labels = [str(it["label"]) for it in matrix_items]
    assert len(py_labels) == len(set(py_labels)), "Duplicate mutate-py matrix labels"
    total_jobs = (
        1  # plan-matrix
        + 1  # nightly-hypothesis
        + 1  # verify-formal
        + len(matrix_items)
        + len(ui_items)
        + len(rust_core_items)
        + (1 if plan["run_rust_win"] == "true" else 0)
        + 1  # notify-failure
    )
    assert total_jobs <= 160
    win_jobs = sum(1 for job in wf["jobs"].values() if "windows" in str(job.get("runs-on", "")).lower())
    assert win_jobs == 1

    review_shards = {str(it["shard"]) for it in matrix_items if it["module"] == "review"}
    assert review_shards == {f"{i}/12" for i in range(12)}

    notify = wf["jobs"]["notify-failure"]
    assert notify["permissions"] == {"issues": "write"}
    assert "failure()" in str(notify["if"])
    assert set(notify["needs"]) == {
        "plan-matrix",
        "nightly-hypothesis",
        "verify-formal",
        "mutate-py",
        "mutate-ui",
        "mutate-rust-core",
        "mutate-rust",
    }

    nightly_mods = {tok.strip() for it in matrix_items for tok in str(it["module"]).split(",") if tok.strip()}
    assert nightly_mods.issubset(modmap.keys())

    leaf_siblings = {
        "cluster/incremental_common",
        "cluster/incremental_drift",
        "cluster/incremental_persist",
        "cluster/incremental_scoring",
        "cluster/incremental_subgraph",
        "api/routers/dashboard_curves",
        "api/routers/dashboard_holdout",
        "api/routers/dashboard_holdout_context",
        "api/routers/dashboard_holdout_errors",
        "api/routers/dashboard_holdout_eval",
        "api/routers/dashboard_report",
        "api/routers/dashboard_stats",
        "api/routers/outputs_bridges",
        "api/routers/outputs_clusters",
        "api/routers/outputs_export",
        "api/routers/projects_crud",
        "api/routers/projects_query",
        "api/routers/review_common",
        "api/routers/review_labels",
        "api/routers/review_oracle",
        "api/routers/review_rounds",
        "api/routers/review_tickets",
        "splink_layer/charts",
        "splink_layer/em",
        "splink_layer/evaluation",
        "splink_layer/type_align",
    }
    assert leaf_siblings.issubset(nightly_mods)

    # F-043 completeness check: every runtime module under engine/src/fused_engine/ must be covered.
    src_root = _REPO_ROOT / "engine/src/fused_engine"
    covered_leaf: set[str] = set()
    for mod in nightly_mods:
        if (src_root / mod).is_dir():
            covered_leaf |= {
                p.relative_to(src_root).with_suffix("").as_posix()
                for p in (src_root / mod).rglob("*.py")
                if p.name not in ("__init__.py", "__main__.py")
            }
        else:
            covered_leaf.add(mod)
    exempt_non_runtime = {"api/export_openapi"}
    all_runtime_leaf = {
        p.relative_to(src_root).with_suffix("").as_posix()
        for p in src_root.rglob("*.py")
        if p.name not in ("__init__.py", "__main__.py") and p.relative_to(src_root).parts[0] != "schemas"
    } - exempt_non_runtime
    missing_from_nightly = sorted(all_runtime_leaf - covered_leaf)
    assert not missing_from_nightly, f"Runtime modules missing from nightly-assurance.yml: {missing_from_nightly}"


def test_w3_s5_07_third_party_notices_portable_staging_and_release_gate() -> None:
    """Verify THIRD_PARTY_NOTICES.txt, unconditional staging in build_portable.ps1, FUSED_APPDIR, and release.yml checks."""
    notices = (_REPO_ROOT / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
    for required_token in (
        "GPL-3.0-or-later",
        "GPL-2.0-or-later",
        "3.12.8",
        "PSF-2.0",
        "MIT",
        "Apache-2.0",
        "ISC",
        "BSD-3-Clause",
        "OFL-1.1",
        "Corresponding Source",
        "https://github.com/KingSSIBAL/FUSE",
        f"v{_live_repo_version()[0]}",
        "sbom.cdx.json",
    ):
        assert required_token in notices

    build_ps1 = (_REPO_ROOT / "tools/build_portable.ps1").read_text(encoding="utf-8")
    skip_idx = build_ps1.index("if (-not $SkipWheelhouse)")
    unconditional_prefix = build_ps1[:skip_idx]
    assert 'Join-Path $StageDir "LICENSE"' in unconditional_prefix
    assert 'Join-Path $StageDir "THIRD_PARTY_NOTICES.txt"' in unconditional_prefix
    assert 'Join-Path $StageDir "docs\\licenses.md"' in unconditional_prefix
    assert "GPL-3.0-or-later" in unconditional_prefix
    assert "Corresponding Source" in unconditional_prefix

    helpers_ps1 = (_REPO_ROOT / "tools/portable_helpers.ps1").read_text(encoding="utf-8")
    smoke_match = re.search(r"function Invoke-SidecarSmokeTest.*?^\}", helpers_ps1, flags=re.DOTALL | re.MULTILINE)
    assert smoke_match is not None
    assert '$Psi.EnvironmentVariables["FUSED_APPDIR"] = $StageDir' in smoke_match.group(0)

    release_yml = (_REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    for rel_artifact in ("dist/FUSE/LICENSE", "dist/FUSE/THIRD_PARTY_NOTICES.txt", "dist/FUSE/docs/licenses.md"):
        assert rel_artifact in release_yml


def test_w3_s5_08_sbom_cargo_toml_fallback_and_050_version_defaults(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Verify generate_sbom.py reads Cargo.toml via tomllib when fuse-desktop is absent and canonical version defaults hold."""
    live_semver, live_pep440, live_mm = _live_repo_version()
    assert __version__ == live_pep440
    assert HealthResponse().version == live_pep440
    col_default = Meta.__table__.c.fused_version.default
    assert col_default is not None
    assert col_default.arg == live_pep440

    sbom_src = (_REPO_ROOT / "tools/generate_sbom.py").read_text(encoding="utf-8")
    assert '"0.3.0"' not in sbom_src

    sbom = _load_tool("fuse_test_sbom_w3", "generate_sbom.py")
    (tmp_path / "apps/desktop/src-tauri").mkdir(parents=True)
    (tmp_path / "apps/desktop/src-tauri/Cargo.toml").write_text(
        '[package]\nname = "fuse-desktop"\nversion = "9.8.7"\n', encoding="utf-8"
    )
    monkeypatch.setattr(sbom, "_run", lambda *_a, **_kw: json.dumps({"packages": []}))
    rust_comps, app_ver = sbom._collect_rust_components(tmp_path)
    assert rust_comps == []
    assert app_ver == "9.8.7"

    cargo_lock = tomllib.loads((_REPO_ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    fuse_lock_vers = [p["version"] for p in cargo_lock["package"] if p.get("name") == "fuse-desktop"]
    assert fuse_lock_vers == [live_semver]

    uv_lock = tomllib.loads((_REPO_ROOT / "engine/uv.lock").read_text(encoding="utf-8"))
    eng_lock_vers = [p["version"] for p in uv_lock["package"] if p.get("name") == "fused-engine"]
    assert eng_lock_vers == [live_pep440]

    changelog = (_REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{live_semver}] - " in changelog
    security = (_REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert f"`{live_mm}.x`" in security
    assert f"`< {live_mm}.0`" in security


def test_check_drift_bundle_only_runs_without_third_party_packages(tmp_path: Path) -> None:
    """Verify tools/check_drift.py --bundle-only stays stdlib-only for bare-Python verify-ui CI."""
    assets = tmp_path / "apps/desktop/dist/assets"
    assets.mkdir(parents=True)
    (assets / "index-abc123.js").write_bytes(b"x" * 1024)
    tools_dir = (Path(__file__).resolve().parents[3] / "tools").resolve()
    script = f"import sys; sys.path.insert(0, {str(tools_dir)!r}); import check_drift; from pathlib import Path; check_drift.check_bundle_budget(Path({str(tmp_path)!r}))"
    proc = subprocess.run([sys.executable, "-S", "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_check_splink_compat_catches_aliased_settings_dict_setattr_and_private_containers(tmp_path: Path) -> None:
    """Verify check_splink_compat.py catches aliased _settings_obj, .__dict__[...]=, setattr/delattr, and private container writes."""
    mod = _load_tool("fuse_test_splink_compat_v05", "check_splink_compat.py")
    assert mod.scan_splink_compat(_REPO_ROOT / "engine" / "src" / "fused_engine") == []

    pkg = tmp_path / "pkg"
    (pkg / "splink_layer").mkdir(parents=True)
    (pkg / "splink_layer" / "_compat.py").write_text(
        "def bad_compat(lnk, other):\n"
        "    so = get_settings_obj(lnk)\n"
        "    cms = getattr(so, 'core_model_settings', None)\n"
        "    cms.probability_two_random_records_match = 0.5\n"
        "    ns = getattr(so, '__dict__', None)\n"
        "    ns['_probability_two_random_records_match'] = 0.5\n"
        "    other.__dict__['x'] = 1\n"
        "    other.__dict__.update({'y': 2})\n"
        "    for cmp in so.comparisons:\n"
        "        for lv in cmp.comparison_levels:\n"
        "            setattr(lv, '_m_probability', 0.9)\n"
        "            delattr(lv, '_u_probability')\n"
        "    c = getattr(lnk, '_intermediate_table_cache', None)\n"
        "    c['__splink__df_tf_a'] = 1\n"
        "    del c['__splink__df_tf_a']\n"
        "    c.clear()\n"
        "    s = lnk._em_training_sessions\n"
        "    s.extend([1])\n"
        "    s += [2]\n"
        "    lnk._em_training_sessions = []\n"
        "    setattr(lnk, '_intermediate_table_cache', {})\n"
        "    delattr(s, 'x')\n"
        "    v = vars(other)\n"
        "    v['z'] = 3\n"
        "    c2 = getattr(lnk, '_intermediate_table_cache', None) or {}\n"
        "    c2['k'] = 9\n"
        "    so += 1\n"
        "    _ = [setattr(lv2, '_m_probability', 0.5) for cmp2 in so.comparisons for lv2 in cmp2.comparison_levels]\n"
        "async def bad_async(lnk):\n"
        "    so = get_settings_obj(lnk)\n"
        "    async for cmp3 in so.comparisons:\n"
        "        cmp3.bad = 1\n",
        encoding="utf-8",
    )
    issues = mod.scan_splink_compat(pkg)
    assert any(
        "forbidden mutation of '_settings_obj' attribute 'probability_two_random_records_match'" in i for i in issues
    )
    assert any("forbidden mutation of '_settings_obj' item" in i for i in issues)
    assert any("forbidden mutation of '__dict__'" in i for i in issues)
    assert any("forbidden mutation of '__dict__' via '.update()'" in i for i in issues)
    assert any("forbidden setattr on '_settings_obj'" in i for i in issues)
    assert any("forbidden delattr on '_settings_obj'" in i for i in issues)
    assert any("forbidden mutation of '_intermediate_table_cache'" in i for i in issues)
    assert any("forbidden mutation of '_intermediate_table_cache' via '.clear()'" in i for i in issues)
    assert any("forbidden mutation of '_em_training_sessions' via '.extend()'" in i for i in issues)
    assert any("forbidden mutation of '_em_training_sessions'" in i for i in issues)
    assert any("forbidden setattr on '_intermediate_table_cache'" in i for i in issues)
    assert any("forbidden delattr on '_em_training_sessions'" in i for i in issues)
    assert sum("forbidden mutation of '__dict__'" in i for i in issues) >= 3
    assert sum("forbidden mutation of '_intermediate_table_cache'" in i for i in issues) >= 4
    assert any(i.endswith("forbidden mutation of '_settings_obj'") for i in issues)
    assert sum("forbidden setattr on '_settings_obj'" in i for i in issues) >= 2
    assert any("forbidden mutation of '_settings_obj' attribute 'bad'" in i for i in issues)


def test_f010_check_splink_compat_scans_decorators_defaults_and_class_bases(tmp_path: Path) -> None:
    """Verify F-010: check_splink_compat inspects decorators, default args, kw-defaults, class bases, and class keywords."""
    mod = _load_tool("fuse_test_splink_compat_f010", "check_splink_compat.py")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "scope_headers.py").write_text(
        "import splink\n"
        "from splink import SettingsCreator\n"
        "@splink.NonExistentDecorator99\n"
        "def f_dec(x=SettingsCreator(bad_default_kw=1), *, y=splink.internals.misc):\n"
        "    return (x, y)\n"
        "async def f_async(z=splink.NonExistentAsyncDefault99):\n"
        "    return z\n"
        "class BadChild(splink.NonExistentBase99, metaclass=splink.NonExistentMeta99):\n"
        "    pass\n",
        encoding="utf-8",
    )
    issues = mod.scan_splink_compat(pkg)
    assert any("NonExistentDecorator99" in i for i in issues)
    assert any("bad_default_kw" in i for i in issues)
    assert any("splink.internals.misc" in i for i in issues)
    assert any("NonExistentAsyncDefault99" in i for i in issues)
    assert any("NonExistentBase99" in i for i in issues)
    assert any("NonExistentMeta99" in i for i in issues)


def test_f011_f012_f022_f045_f105_tooling_and_sbom_regressions(tmp_path: Path) -> None:
    """Verify F-011 pins/build_portable, F-012 Windows diff path order, F-022 dependabot, F-045 EngineContext parity, and F-105 SBOM."""
    build_ps1 = (_REPO_ROOT / "tools/build_portable.ps1").read_text(encoding="utf-8")
    assert "python-3.12.8-embed-amd64.zip" not in build_ps1
    assert "[uri]$PythonEmbedUrl" in build_ps1

    helpers_ps1 = (_REPO_ROOT / "tools/portable_helpers.ps1").read_text(encoding="utf-8")
    assert "RequiredPinnedResourcePaths" not in helpers_ps1
    assert "import json, re, sys, tomllib" in helpers_ps1

    for rel in ("tools/run_mutation.ps1", "Justfile"):
        txt = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        tp_idx = txt.index("Test-Path -LiteralPath $rawDiff -PathType Leaf")
        rx_idx = txt.index("Invalid diff ref or path")
        assert tp_idx < rx_idx, f"{rel} must check Test-Path before git-ref regex"

    dep_yml = yaml.safe_load((_REPO_ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))
    cargo_entries = [u for u in dep_yml["updates"] if u.get("package-ecosystem") == "cargo"]
    assert cargo_entries
    assert cargo_entries[0]["directory"] == "/"

    drift = _load_tool("fuse_test_check_drift_f045", "check_drift.py")
    _write_synthetic_version_tree(tmp_path, version="0.5.0", rel_date="2026-12-06")
    ctx_file = tmp_path / "apps/desktop/src/context/EngineContext.tsx"
    ctx_file.parent.mkdir(parents=True, exist_ok=True)
    ctx_file.write_text("const v = '0.4.0-dev';\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"Version parity drift.*EngineContext\.tsx"):
        drift.check_version_parity(tmp_path)
    ctx_file.write_text("import pkg from '../../package.json';\nconst v = `${pkg.version}-dev`;\n", encoding="utf-8")
    assert drift.check_version_parity(tmp_path) == "0.5.0"

    sbom_mod = _load_tool("fuse_test_sbom_f105", "generate_sbom.py")
    rust_comps, _ = sbom_mod._collect_rust_components(_REPO_ROOT)
    rust_names = {c["name"] for c in rust_comps}
    assert "specta-typescript" not in rust_names


def test_w4_f042_f043_f044_f049_f081_infra_and_lint_regressions() -> None:
    """Verify F-042 SBOM pins SSoT, F-043 hook env & mutation script, F-044 splink.datasets ban, F-049 CSS split, F-081 TEMP sandbox."""
    sbom_src = (_REPO_ROOT / "tools/generate_sbom.py").read_text(encoding="utf-8")
    assert "_PINNED_RESOURCE_LICENSES" not in sbom_src
    assert "v1.5.6" not in sbom_src

    mut_ps1 = (_REPO_ROOT / "tools/run_mutation.ps1").read_text(encoding="utf-8")
    assert "Resolve-DynamicModuleMap" in mut_ps1
    assert "Start-HttpWorkerWithRetry" in mut_ps1
    assert "[System.IO.Path]::GetTempPath()" in mut_ps1
    assert 'Join-Path $repoRoot ".cr-tmp-' not in mut_ps1

    hook_env = (_REPO_ROOT / "scripts/_hook_env.sh").read_text(encoding="utf-8")
    assert "_add_path_dir()" in hook_env
    assert "_ensure_dist_stub()" in hook_env
    for hook in ("scripts/pre-commit", "scripts/pre-push"):
        txt = (_REPO_ROOT / hook).read_text(encoding="utf-8")
        assert "_hook_env.sh" in txt
        assert "_add_path_dir()" not in txt

    pyproject = tomllib.loads((_REPO_ROOT / "engine/pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["tool"]["ruff"]["line-length"] == 120
    banned_api = pyproject["tool"]["ruff"]["lint"]["flake8-tidy-imports"]["banned-api"]
    assert "splink.datasets" in banned_api

    for css_name in ("styles.css", "article.css", "labs.css", "responsive.css"):
        css_lines = (_REPO_ROOT / "site/assets" / css_name).read_text(encoding="utf-8").splitlines()
        assert 0 < len(css_lines) <= 550, f"site/assets/{css_name} has {len(css_lines)} lines"


def test_f080_eager_bundle_budget_runtime_footprint_and_ci_pr_gates(tmp_path: Path) -> None:
    """Verify F-080 eager JS modulepreload ceiling, runtime footprint gate, and verify-py PR budget gates."""
    drift = _load_tool("fuse_test_check_drift_f080", "check_drift.py")
    dist = tmp_path / "apps/desktop/dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    (assets / "index-main.js").write_bytes(b"a" * (150 * 1024))
    (assets / "vendor-ui.js").write_bytes(b"b" * (400 * 1024))
    (dist / "index.html").write_text(
        "<!doctype html><html><head>"
        '<script type="module" src="/assets/index-main.js"></script>'
        '<link rel="modulepreload" href="/assets/vendor-ui.js">'
        '<link rel="stylesheet" href="/assets/index.css">'
        "</head><body></body></html>",
        encoding="utf-8",
    )
    drift.check_bundle_budget(tmp_path)

    # Eager preload bloat (>= 900 KB) must fail even when index-*.js stays < 300 KB
    (assets / "vendor-bloat.js").write_bytes(b"c" * (400 * 1024))
    (dist / "index.html").write_text(
        '<script type="module" src="/assets/index-main.js"></script>'
        '<link rel="modulepreload" href="/assets/vendor-ui.js">'
        '<link rel="modulepreload" href="/assets/vendor-bloat.js">',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=r"Total eager JS bundle.*>= 900 KB"):
        drift.check_bundle_budget(tmp_path)

    # Missing referenced eager JS asset must fail closed
    (dist / "index.html").write_text('<link rel="modulepreload" href="/assets/missing.js">', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing or invalid eager JS asset"):
        drift.check_bundle_budget(tmp_path)

    # Runtime dependency footprint gate passes on live repo and enforces ceiling
    live_bytes = drift.check_runtime_footprint(_REPO_ROOT)
    assert 0 < live_bytes <= drift.RUNTIME_FOOTPRINT_CEILING_BYTES
    with pytest.raises(RuntimeError, match="Runtime dependency footprint"):
        drift.check_runtime_footprint(_REPO_ROOT, ceiling_bytes=1024)

    # Sharded verify-py* PR workflow runs lint, runtime-footprint, cold-start, and >= 90% branch coverage gate
    ci_wf = yaml.safe_load((_REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    assert "verify-py" not in ci_wf["jobs"]
    py_lint_runs = "\n".join(str(s.get("run", "")) for s in ci_wf["jobs"]["verify-py-lint"]["steps"])
    assert "py-lint" in py_lint_runs
    assert "check_drift.py --openapi-only" in py_lint_runs
    assert "check_drift.py --runtime-footprint" in py_lint_runs
    assert drift.RUNTIME_FOOTPRINT_WINDOWS_CEILING_BYTES == 200 * 1024 * 1024

    py_tests_job = ci_wf["jobs"]["verify-py-tests"]
    assert py_tests_job["strategy"]["matrix"]["shard"] == [1, 2, 3, 4]
    py_tests_runs = "\n".join(str(s.get("run", "")) for s in py_tests_job["steps"])
    assert "tools/shard_py_tests.py" in py_tests_runs
    assert '-m "cold_start"' in py_tests_runs
    assert "--dist=worksteal" in py_tests_runs
    upload_cov_step = next(s for s in py_tests_job["steps"] if "Upload Python coverage" in str(s.get("name", "")))
    assert upload_cov_step["with"]["include-hidden-files"] is True

    py_cov_job = ci_wf["jobs"]["verify-py-cov"]
    assert py_cov_job["needs"] == ["changes", "verify-py-tests"]
    py_cov_runs = "\n".join(str(s.get("run", "")) for s in py_cov_job["steps"])
    assert 'shards=("$PWD"/coverage-shards/py-cov-shard-*/.coverage)' in py_cov_runs
    assert 'coverage combine --keep "${shards[@]}"' in py_cov_runs
    assert "coverage report --fail-under=90" in py_cov_runs

    assert set(ci_wf["jobs"]["verify"]["needs"]) == {
        "changes",
        "workflow-security",
        "verify-py-lint",
        "verify-py-contract",
        "verify-py-tests",
        "verify-py-cov",
        "verify-py-accuracy",
        "verify-py-lowmem",
        "verify-formal",
        "verify-ui",
        "verify-rust",
        "verify-e2e",
        "audit",
    }
    rust_runs = "\n".join(str(s.get("run", "")) for s in ci_wf["jobs"]["verify-rust"]["steps"])
    assert "check_drift.py --runtime-footprint" in rust_runs


def test_check_drift_split_flags_and_orval_stdlib_only(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Verify --openapi-only, --orval-only (stdlib-only under python -S), and --sbom-only CLI flags."""
    drift = _load_tool("fuse_test_check_drift_split", "check_drift.py")
    calls: list[str] = []
    monkeypatch.setattr(drift, "check_openapi_freshness", lambda: calls.append("openapi"))
    monkeypatch.setattr(drift, "check_orval_drift", lambda: calls.append("orval"))
    monkeypatch.setattr(drift, "check_sbom_smoke", lambda: calls.append("sbom"))
    monkeypatch.setattr(drift, "check_contracts_and_sbom", lambda: calls.append("full"))

    drift._main(["--openapi-only"])
    drift._main(["--orval-only"])
    drift._main(["--sbom-only"])
    drift._main([])
    assert calls == ["openapi", "orval", "sbom", "full"]

    # Verify --orval-only runs cleanly with `python -S` (stdlib-only, no third-party site-packages).
    desktop = tmp_path / "apps/desktop"
    (desktop / "src/api/generated").mkdir(parents=True)
    (desktop / "src/api/client.ts").write_text("export const client = {};\n", encoding="utf-8")
    (desktop / "orval.config.ts").write_text("export default { fused: { output: {} } };\n", encoding="utf-8")
    (desktop / "src/api/generated/endpoints.msw.ts").write_text("// msw\n", encoding="utf-8")
    (tmp_path / "openapi.json").write_text("{}\n", encoding="utf-8")
    tools_dir = (_REPO_ROOT / "tools").resolve()
    script = (
        "import pathlib, sys\n"
        f"sys.path.insert(0, {str(tools_dir)!r})\n"
        "import check_drift\n"
        "def fake_run(cmd, check=False):\n"
        "    out = pathlib.Path(cmd[-1]).parent / 'generated'\n"
        "    out.mkdir(parents=True, exist_ok=True)\n"
        "    (out / 'endpoints.msw.ts').write_text('// msw\\n', encoding='utf-8')\n"
        "check_drift.subprocess.run = fake_run\n"
        f"check_drift.check_orval_drift(pathlib.Path({str(tmp_path)!r}))\n"
    )
    proc = subprocess.run([sys.executable, "-S", "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_capped_examples_respects_active_hypothesis_profile() -> None:
    """Verify capped_examples scales down under mutate/dev profiles and preserves caps under ci/nightly."""
    prev_default = hyp_settings.default
    try:
        hyp_settings.load_profile("mutate")
        assert capped_examples(80) == 5
        assert capped_examples(3) == 3

        hyp_settings.load_profile("dev")
        assert capped_examples(80) == 50
        assert capped_examples(20) == 20

        hyp_settings.load_profile("ci")
        assert capped_examples(80) == 80

        hyp_settings.load_profile("nightly")
        assert capped_examples(80) == 80
    finally:
        if prev_default is not None:
            hyp_settings.register_profile("_restore_prev", parent=prev_default)
            hyp_settings.load_profile("_restore_prev")


def test_cr_cov_select_uncovered_survived_and_test_selection(tmp_path: Path) -> None:
    """Verify PR 3.1a marks uncovered mutants SURVIVED and orders covering tests fastest-first."""
    sel = _load_tool("fuse_test_cr_cov_select", "cr_cov_select.py")
    eng = tmp_path / "engine"
    mod_file = eng / "src/fused_engine/sample_mod.py"
    mod_file.parent.mkdir(parents=True)
    mod_file.write_text(
        "CONST_VAL = 42\n"
        "def compute(x: int) -> int:\n"
        "    if x > 0:\n"
        "        return (\n"
        "            x + CONST_VAL\n"
        "        )\n"
        "    return -1\n",
        encoding="utf-8",
    )

    cov_file = tmp_path / ".coverage"
    cd = coverage.CoverageData(basename=str(cov_file))
    cd.set_context("")
    cd.add_lines({str(mod_file.resolve()): [1, 2]})
    cd.set_context("tests/unit/test_sample_mod.py::test_slow|run")
    cd.add_lines({str(mod_file.resolve()): [3, 4]})
    cd.set_context("tests/unit/test_sample_mod.py::test_fast|run")
    cd.add_lines({str(mod_file.resolve()): [3, 4]})
    cd.write()

    junit_file = tmp_path / "junit.xml"
    junit_file.write_text(
        '<testsuite><testcase classname="tests.unit.test_sample_mod" name="test_slow" time="0.90"/>'
        '<testcase classname="tests.unit.test_sample_mod" name="test_fast" time="0.05"/></testsuite>',
        encoding="utf-8",
    )

    db = tmp_path / "cr.sqlite"
    with closing(sqlite3.connect(db)) as con:
        con.execute("CREATE TABLE work_items (job_id TEXT PRIMARY KEY)")
        con.execute(
            "CREATE TABLE mutation_specs (job_id TEXT, module_path TEXT, operator_name TEXT, "
            "operator_args TEXT, occurrence INTEGER, start_pos_row INTEGER, start_pos_col INTEGER, "
            "end_pos_row INTEGER, end_pos_col INTEGER, definition_name TEXT)"
        )
        con.execute(
            "CREATE TABLE work_results (job_id TEXT PRIMARY KEY, worker_outcome TEXT, "
            "output TEXT, test_outcome TEXT, diff TEXT)"
        )
        for jid, sr in (("j_const", 1), ("j_covered", 3), ("j_multiline", 5), ("j_uncovered", 7)):
            con.execute("INSERT INTO work_items VALUES (?)", (jid,))
            con.execute(
                "INSERT INTO mutation_specs VALUES (?, 'src/fused_engine/sample_mod.py', 'core/Add', '{}', 0, ?, 0, ?, 1, NULL)",
                (jid, sr, sr),
            )
        con.commit()

    cov_map = sel.load_coverage_contexts(cov_file, eng)
    durations = sel.load_junit_durations(junit_file)
    uncovered_cnt, plan = sel.mark_uncovered_survived(db, cov_map, engine_root=eng, durations=durations)
    expected_nodes = ["tests/unit/test_sample_mod.py::test_fast", "tests/unit/test_sample_mod.py::test_slow"]
    assert uncovered_cnt == 1
    assert plan["j_const"] is None
    assert plan["j_covered"] == expected_nodes
    assert plan["j_multiline"] == expected_nodes
    assert "j_uncovered" not in plan

    with closing(sqlite3.connect(db)) as con:
        row = con.execute(
            "SELECT worker_outcome, test_outcome FROM work_results WHERE job_id = 'j_uncovered'"
        ).fetchone()
    assert row == ("NORMAL", "SURVIVED")


def test_cr_cov_select_lazy_import_setup_fallback_and_multiline_headers(tmp_path: Path) -> None:
    """Verify lazy-import definitions, |setup fixture helpers, and multi-line decorator/with/except spans."""
    sel = _load_tool("fuse_test_cr_cov_select_lazy", "cr_cov_select.py")
    eng = tmp_path / "engine"
    mod_file = eng / "src/fused_engine/lazy_router.py"
    mod_file.parent.mkdir(parents=True)
    mod_file.write_text(
        "DEFAULT_LIMIT = 10\n"  # L1: module-level const (lazy |run ctx)
        "if False:\n"  # L2: module-level dead branch
        "    DEAD_CONST = 99\n"  # L3: uncovered top-level line -> still SURVIVED
        "def fixture_helper() -> int:\n"  # L4: def header
        "    return 1\n"  # L5: function body run in |setup -> full fallback
        "@router.post(\n"  # L6: multi-line decorator start (covered under |setup only)
        "    '/items',\n"  # L7: multi-line decorator continuation (unmarked by cov)
        "    status_code=201,\n"  # L8: multi-line decorator continuation
        ")\n"  # L9
        "def create_item(limit: int = DEFAULT_LIMIT) -> int:\n"  # L10: def header + default arg
        "    try:\n"  # L11
        "        with (\n"  # L12: multi-line with header start (covered under |run)
        "            open_a(),\n"  # L13: multi-line with continuation (unmarked)
        "        ):\n"  # L14
        "            return limit + 1\n"  # L15: normal |run body -> targeted
        "    except (\n"  # L16: multi-line except header start (covered under |run)
        "        ValueError,\n"  # L17: multi-line except continuation (unmarked)
        "    ):\n"  # L18
        "        return 0\n",  # L19
        encoding="utf-8",
    )

    cov_file = tmp_path / ".coverage"
    cd = coverage.CoverageData(basename=str(cov_file))
    # Module lazily imported during test_first|setup (NO '' context anywhere!)
    cd.set_context("tests/unit/test_lazy_router.py::test_first|setup")
    cd.add_lines({str(mod_file.resolve()): [4, 5, 6, 10]})
    cd.set_context("tests/unit/test_lazy_router.py::test_first|run")
    cd.add_lines({str(mod_file.resolve()): [1]})
    cd.set_context("tests/unit/test_lazy_router.py::test_create|run")
    cd.add_lines({str(mod_file.resolve()): [11, 12, 15, 16, 19]})
    cd.write()

    db = tmp_path / "cr_lazy.sqlite"
    jobs = (
        ("j_const_lazy_run", 1, 1),
        ("j_dead_top", 3, 3),
        ("j_setup_helper", 5, 5),
        ("j_dec_start", 6, 10),
        ("j_dec_cont", 8, 8),
        ("j_with_cont", 13, 13),
        ("j_body_run", 15, 15),
        ("j_except_cont", 17, 17),
    )
    with closing(sqlite3.connect(db)) as con:
        con.execute("CREATE TABLE work_items (job_id TEXT PRIMARY KEY)")
        con.execute(
            "CREATE TABLE mutation_specs (job_id TEXT, module_path TEXT, operator_name TEXT, "
            "operator_args TEXT, occurrence INTEGER, start_pos_row INTEGER, start_pos_col INTEGER, "
            "end_pos_row INTEGER, end_pos_col INTEGER, definition_name TEXT)"
        )
        con.execute(
            "CREATE TABLE work_results (job_id TEXT PRIMARY KEY, worker_outcome TEXT, "
            "output TEXT, test_outcome TEXT, diff TEXT)"
        )
        for jid, sr, er in jobs:
            con.execute("INSERT INTO work_items VALUES (?)", (jid,))
            con.execute(
                "INSERT INTO mutation_specs VALUES (?, 'src/fused_engine/lazy_router.py', 'core/Add', '{}', 0, ?, 0, ?, 1, NULL)",
                (jid, sr, er),
            )
        con.commit()

    cov_map = sel.load_coverage_contexts(cov_file, eng)
    uncovered_cnt, plan = sel.mark_uncovered_survived(db, cov_map, engine_root=eng)
    assert uncovered_cnt == 1
    assert "j_dead_top" not in plan
    # Lazy import definitions (both |run and |setup) and |setup fixture helpers fall back to full suite
    assert plan["j_const_lazy_run"] is None
    assert plan["j_setup_helper"] is None
    assert plan["j_dec_start"] is None
    assert plan["j_dec_cont"] is None
    # Multi-line with/except continuations and normal body lines stay accurately targeted
    expected_create = ["tests/unit/test_lazy_router.py::test_create"]
    assert plan["j_with_cont"] == expected_create
    assert plan["j_body_run"] == expected_create
    assert plan["j_except_cont"] == expected_create


def test_cr_cov_select_module_cache_key_sensitivity(tmp_path: Path) -> None:
    """Verify per-module mutation cache key changes on source, test, or shard changes."""
    sel = _load_tool("fuse_test_cr_cov_select_hash", "cr_cov_select.py")
    eng = tmp_path / "engine"
    mod_file = eng / "src/fused_engine/sample_mod.py"
    mod_file.parent.mkdir(parents=True)
    mod_file.write_text("X = 1\n", encoding="utf-8")
    test_file = eng / "tests/unit/test_sample_mod.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("def test_ok(): pass\n", encoding="utf-8")
    (eng / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (tmp_path / "tools").mkdir(parents=True)
    (tmp_path / "tools/cr_filter_annotations.py").write_text("# f\n", encoding="utf-8")
    (tmp_path / "tools/cr_cov_select.py").write_text("# c\n", encoding="utf-8")
    (tmp_path / "tools/cr_schemata.py").write_text("# s\n", encoding="utf-8")

    (eng / "tests/conftest.py").write_text("# shared fixtures\n", encoding="utf-8")
    k1 = sel.compute_module_cache_key(tmp_path, "src/fused_engine/sample_mod.py", ["tests/unit/test_sample_mod.py"])
    k2 = sel.compute_module_cache_key(tmp_path, "src/fused_engine/sample_mod.py", ["tests/unit/test_sample_mod.py"])
    k_shard = sel.compute_module_cache_key(
        tmp_path, "src/fused_engine/sample_mod.py", ["tests/unit/test_sample_mod.py"], shard="0/2"
    )
    assert k1 == k2
    assert k1 != k_shard
    (eng / "tests/conftest.py").write_text("# shared fixtures updated\n", encoding="utf-8")
    k_conf = sel.compute_module_cache_key(tmp_path, "src/fused_engine/sample_mod.py", ["tests/unit/test_sample_mod.py"])
    assert k_conf != k1
    mod_file.write_text("X = 2\n", encoding="utf-8")
    k3 = sel.compute_module_cache_key(tmp_path, "src/fused_engine/sample_mod.py", ["tests/unit/test_sample_mod.py"])
    assert k3 != k_conf
    (tmp_path / "tools/cr_schemata.py").write_text("# s2\n", encoding="utf-8")
    k4 = sel.compute_module_cache_key(tmp_path, "src/fused_engine/sample_mod.py", ["tests/unit/test_sample_mod.py"])
    assert k4 != k3


def test_justfile_mutate_rust_omits_jobs_flag_with_in_place() -> None:
    """Verify Justfile mutate-rust splits $rawExtra before adding -j and omits -j when --in-place is passed."""
    just_src = (_REPO_ROOT / "Justfile").read_text(encoding="utf-8")
    assert 'if ($extraTokens -notcontains "--in-place") { $argsList += @("-j", "$wJobs") }' in just_src
    assert "if ($extraTokens.Count -gt 0) { $argsList += $extraTokens }" in just_src
    assert '"apps/desktop/src-tauri/Cargo.toml", "-j", "$wJobs"' not in just_src


def test_ci_playwright_cache_key_and_setup_uv_consolidation() -> None:
    """Verify ci.yml keys Playwright cache on @playwright/test version and consolidates setup-python into setup-uv."""
    ci_raw = (_REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    ci_wf = yaml.safe_load(ci_raw)
    e2e_steps = ci_wf["jobs"]["verify-e2e"]["steps"]
    pw_ver_step = next(s for s in e2e_steps if s.get("id") == "pw-ver")
    assert "@playwright\\/test@([0-9][0-9A-Za-z._-]*)" in str(pw_ver_step["run"])
    assert "process.exit(1)" in str(pw_ver_step["run"])
    pw_cache_step = next(s for s in e2e_steps if s.get("id") == "playwright-cache")
    assert pw_cache_step["with"]["key"] == "playwright-${{ runner.os }}-${{ steps.pw-ver.outputs.version }}"

    for wf_rel in (
        ".github/workflows/ci.yml",
        ".github/workflows/nightly-assurance.yml",
        ".github/workflows/release.yml",
    ):
        raw = (_REPO_ROOT / wf_rel).read_text(encoding="utf-8")
        assert "actions/setup-python" not in raw, f"{wf_rel} should consolidate setup-python into setup-uv"
        wf = yaml.safe_load(raw)
        for job_name, job in wf["jobs"].items():
            for step in job.get("steps", []):
                uses = str(step.get("uses", ""))
                if uses.startswith("astral-sh/setup-uv@"):
                    assert step["with"].get("python-version") == "3.12", f"{wf_rel}:{job_name} missing python-version"
                    if wf_rel == ".github/workflows/release.yml":
                        assert step["with"].get("enable-cache") is False


def test_nightly_assurance_wave_bc_mutation_wiring() -> None:
    """Verify nightly-assurance.yml wires mutate-ui diff_ref, mutate-py cache keys, and mutate-rust-core/win split."""
    raw = (_REPO_ROOT / ".github/workflows/nightly-assurance.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(raw)
    sha_pin_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    for job_name, job in wf["jobs"].items():
        for step in job.get("steps", []):
            uses = step.get("uses")
            if uses is not None:
                assert sha_pin_re.fullmatch(uses), f"nightly-assurance.yml:{job_name} unpinned: {uses}"
            run_body = step.get("run")
            if run_body is not None:
                assert "${{" not in str(run_body), f"nightly-assurance.yml:{job_name} interpolation in run"
    assert "--dist=worksteal" in "\n".join(str(s.get("run", "")) for s in wf["jobs"]["nightly-hypothesis"]["steps"])

    mut_py_cache = next(s for s in wf["jobs"]["mutate-py"]["steps"] if "Cache per-module" in str(s.get("name", "")))
    assert "tools/cr_cov_select.py" in mut_py_cache["with"]["key"]
    assert "tools/run_mutation_fork.py" in mut_py_cache["with"]["key"]
    assert "tools/cr_schemata.py" in mut_py_cache["with"]["key"]

    mut_ui = wf["jobs"]["mutate-ui"]
    co_step = mut_ui["steps"][0]
    assert co_step["with"]["fetch-depth"] == "${{ inputs.diff_ref == '' && 1 || 0 }}"
    stryker_step = next(s for s in mut_ui["steps"] if "Run frontend mutation testing" in str(s.get("name", "")))
    assert stryker_step["env"]["DIFF_REF"] == "${{ inputs.diff_ref }}"
    assert "git" in str(stryker_step["run"])
    assert "diff" in str(stryker_step["run"])

    mut_core = wf["jobs"]["mutate-rust-core"]
    assert mut_core["runs-on"] == "ubuntu-latest"
    assert mut_core["strategy"]["matrix"]["shard"] == "${{ fromJson(needs.plan-matrix.outputs.rust_core_shards) }}"
    assert "fuse-ld=lld" in str(mut_core["env"]["RUSTFLAGS"])
    assert "just mutate-rust-core" in "\n".join(str(s.get("run", "")) for s in mut_core["steps"])

    mut_win = wf["jobs"]["mutate-rust"]
    assert mut_win["runs-on"] == "windows-latest"
    assert "strategy" not in mut_win
    assert "just mutate-rust-win" in "\n".join(str(s.get("run", "")) for s in mut_win["steps"])


def test_nightly_assurance_cache_filters_and_scoped_ui_tests(tmp_path: Path) -> None:
    """Verify failure-resilient mutation caches, dynamic plan-matrix filters, verify-formal, and failure-issue dedup."""
    wf = yaml.safe_load((_REPO_ROOT / ".github/workflows/nightly-assurance.yml").read_text(encoding="utf-8"))
    cache_sha = "55cc8345863c7cc4c66a329aec7e433d2d1c52a9"

    mut_py_steps = wf["jobs"]["mutate-py"]["steps"]
    mut_py_restore = next(s for s in mut_py_steps if "Cache per-module" in str(s.get("name", "")))
    mut_py_save = next(s for s in mut_py_steps if "Save per-module" in str(s.get("name", "")))
    assert mut_py_restore["uses"] == f"actions/cache/restore@{cache_sha}"
    assert mut_py_save["uses"] == f"actions/cache/save@{cache_sha}"
    assert "always()" in str(mut_py_save["if"])
    assert mut_py_save["with"]["path"] == "~/.cache/fuse-mutation"
    assert mut_py_save["with"]["key"] == "${{ steps.mut-py-cache.outputs.cache-primary-key }}"

    mut_ui = wf["jobs"]["mutate-ui"]
    stryker_restore = next(s for s in mut_ui["steps"] if "Cache Stryker" in str(s.get("name", "")))
    stryker_save = next(s for s in mut_ui["steps"] if "Save Stryker" in str(s.get("name", "")))
    assert stryker_restore["uses"] == f"actions/cache/restore@{cache_sha}"
    assert stryker_save["uses"] == f"actions/cache/save@{cache_sha}"
    assert "always()" in str(stryker_save["if"])
    assert stryker_save["with"]["path"] == "apps/desktop/reports/stryker-incremental.json"
    assert stryker_save["with"]["key"] == "${{ steps.stryker-cache.outputs.cache-primary-key }}"

    on_block = wf.get("on") or wf[True]
    dispatch_inputs = on_block["workflow_dispatch"]["inputs"]
    assert dispatch_inputs["scope"]["type"] == "choice"
    assert dispatch_inputs["scope"]["default"] == "all"
    assert dispatch_inputs["scope"]["options"] == ["all", "py", "ui", "rust"]
    assert dispatch_inputs["shard_filter"]["type"] == "string"
    assert dispatch_inputs["shard_filter"]["default"] == ""

    for job_id in ("nightly-hypothesis", "verify-formal", "mutate-py", "mutate-ui", "mutate-rust-core", "mutate-rust"):
        job_if = str(wf["jobs"][job_id]["if"])
        assert "github.event_name != 'workflow_dispatch'" in job_if
        assert re.search(r"(?<![A-Za-z0-9_-])matrix\.", job_if) is None
    assert "inputs.scope == 'all' && inputs.shard_filter == ''" in str(wf["jobs"]["nightly-hypothesis"]["if"])
    assert "inputs.scope == 'all' && inputs.shard_filter == ''" in str(wf["jobs"]["verify-formal"]["if"])
    assert "just --justfile ../Justfile verify-formal" in str(wf["jobs"]["verify-formal"]["steps"][-1]["run"])

    for job_id, out_key in (
        ("mutate-py", "has_py"),
        ("mutate-ui", "has_ui"),
        ("mutate-rust-core", "has_rust_core"),
        ("mutate-rust", "run_rust_win"),
    ):
        assert wf["jobs"][job_id]["needs"] == ["plan-matrix"]
        assert f"needs.plan-matrix.outputs.{out_key} == 'true'" in str(wf["jobs"][job_id]["if"])

    assert (
        wf["jobs"]["mutate-py"]["strategy"]["matrix"]["include"]
        == "${{ fromJson(needs.plan-matrix.outputs.py_matrix) }}"
    )
    assert (
        wf["jobs"]["mutate-ui"]["strategy"]["matrix"]["include"]
        == "${{ fromJson(needs.plan-matrix.outputs.ui_matrix) }}"
    )

    notify_run = str(wf["jobs"]["notify-failure"]["steps"][0]["run"])
    assert "gh issue list" in notify_run
    assert "--state open" in notify_run
    assert "gh issue comment" in notify_run
    assert "gh issue create" in notify_run


def test_nightly_assurance_plan_matrix_filtering_and_ui_globs(tmp_path: Path) -> None:
    """Verify plan-matrix filters shards on workflow_dispatch and preserves all 14 scoped UI shards."""
    full_plan = _run_nightly_plan_matrix(tmp_path, event_name="schedule")
    ui_items: list[dict[str, str]] = json.loads(full_plan["ui_matrix"])
    assert len(ui_items) == 14
    ui_labels = [str(it["label"]) for it in ui_items]
    assert len(ui_labels) == len(set(ui_labels))

    pending_w2_tests = {"src/state/jobStoreUtils.test.ts", "src/state/reviewPairUtils.test.ts"}
    ui_matrix = {it["label"]: it for it in ui_items}
    for label, entry in ui_matrix.items():
        tf = str(entry["test_files"]).strip()
        assert tf, f"{label} missing scoped test_files"
        for pat in tf.split(","):
            if pat not in pending_w2_tests:
                assert list((_REPO_ROOT / "apps/desktop").glob(pat)), f"{label} unmatched test_files pattern: {pat}"

    ui_only = _run_nightly_plan_matrix(tmp_path, event_name="workflow_dispatch", scope="all", shard_filter="hooks-sync")
    assert ui_only["has_py"] == "false"
    assert ui_only["has_ui"] == "true"
    assert [it["label"] for it in json.loads(ui_only["ui_matrix"])] == ["hooks-sync"]
    assert ui_only["has_rust_core"] == "false"
    assert ui_only["run_rust_win"] == "false"

    py_only = _run_nightly_plan_matrix(
        tmp_path, event_name="workflow_dispatch", scope="py", shard_filter="comparisons,libraries"
    )
    assert py_only["has_py"] == "true"
    assert [it["label"] for it in json.loads(py_only["py_matrix"])] == ["comparisons", "libraries"]
    assert py_only["has_ui"] == "false"

    rc_only = _run_nightly_plan_matrix(
        tmp_path, event_name="workflow_dispatch", scope="rust", shard_filter="rust-core-0/4"
    )
    assert rc_only["has_rust_core"] == "true"
    assert json.loads(rc_only["rust_core_shards"]) == ["0/4"]
    assert rc_only["run_rust_win"] == "false"

    _run_nightly_plan_matrix(
        tmp_path, event_name="workflow_dispatch", scope="all", shard_filter="unknown-shard", expect_rc=1
    )


def test_shard_py_tests_covers_all_files_deterministically_without_overlap(tmp_path: Path) -> None:
    """Verify tools/shard_py_tests.py covers 100% of unit+integration test files with zero overlap and determinism."""
    sharder = _load_tool("fuse_test_shard_py_tests", "shard_py_tests.py")
    eng_root = _REPO_ROOT / "engine"
    all_files = sharder.collect_test_files(eng_root)
    expected_files = sorted(
        p.relative_to(eng_root).as_posix()
        for sub in ("tests/unit", "tests/integration")
        for p in (eng_root / sub).rglob("test_*.py")
        if p.is_file()
    )
    assert [p.as_posix() for p in all_files] == expected_files

    buckets_a = sharder.partition_shards(eng_root, all_files, 4)
    buckets_b = sharder.partition_shards(eng_root, all_files, 4)
    assert buckets_a == buckets_b
    assert len(buckets_a) == 4
    assert all(len(b) > 0 for b in buckets_a)
    flattened = [item for bucket in buckets_a for item in bucket]
    assert len(flattened) == len(expected_files)
    assert len(set(flattened)) == len(expected_files)
    assert set(flattened) == set(expected_files)

    # Synthetic LPT balance check
    syn_eng = tmp_path / "engine"
    (syn_eng / "tests/unit").mkdir(parents=True)
    for idx, size in enumerate((1000, 900, 800, 700, 100, 100, 100, 100)):
        (syn_eng / f"tests/unit/test_{idx}.py").write_bytes(b"x" * size)
    syn_files = sharder.collect_test_files(syn_eng)
    syn_buckets = sharder.partition_shards(syn_eng, syn_files, 4)
    syn_loads = sorted(sum((syn_eng / p).stat().st_size for p in b) for b in syn_buckets)
    assert syn_loads == [900, 900, 1000, 1000]
    assert [len(b) for b in syn_buckets] == [1, 2, 2, 3]
    assert sharder.main(["--root", str(syn_eng), "--shard", "1", "--total", "4"]) == 0
    with pytest.raises(ValueError, match="total_shards"):
        sharder.partition_shards(syn_eng, syn_files, 0)
    for bad_argv in (
        ["--root", str(syn_eng), "--shard", "0", "--total", "4"],
        ["--root", str(syn_eng), "--shard", "5", "--total", "4"],
        ["--root", str(syn_eng), "--shard", "1", "--total", "0"],
    ):
        with pytest.raises(SystemExit):
            sharder.main(bad_argv)


def test_ci_verify_py_shards_defer_coverage_floor_to_combine() -> None:
    """Verify verify-py-tests disables per-shard fail_under so verify-py-cov enforces >= 90% after combine."""
    ci_wf = yaml.safe_load((_REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    shard_step = next(
        s
        for s in ci_wf["jobs"]["verify-py-tests"]["steps"]
        if "Run Python unit and integration test shard" in str(s.get("name", ""))
    )
    pytest_lines = [line.strip() for line in str(shard_step["run"]).splitlines() if " pytest " in line]
    assert len(pytest_lines) == 2
    assert all("--cov-fail-under=0" in line for line in pytest_lines)
    cov_runs = "\n".join(str(s.get("run", "")) for s in ci_wf["jobs"]["verify-py-cov"]["steps"])
    assert "coverage report --fail-under=90" in cov_runs


def test_ci_accuracy_lowmem_split_and_path_filter_matrix() -> None:
    """Verify accuracy/lowmem parallel split, dorny/paths-filter config, non-PR fallbacks, and SHA pinning."""
    ci_wf = yaml.safe_load((_REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    jobs = ci_wf["jobs"]

    acc_job = jobs["verify-py-accuracy"]
    low_job = jobs["verify-py-lowmem"]
    assert acc_job["needs"] == ["changes"]
    assert low_job["needs"] == ["changes"]
    assert acc_job["permissions"] == {"contents": "read"}
    assert low_job["permissions"] == {"contents": "read"}
    assert acc_job["env"]["FUSE_DUCKDB_EXTENSIONS_DIR"] == low_job["env"]["FUSE_DUCKDB_EXTENSIONS_DIR"]
    acc_runs = "\n".join(str(s.get("run", "")) for s in acc_job["steps"])
    low_runs = "\n".join(str(s.get("run", "")) for s in low_job["steps"])
    assert 'pytest -n auto --maxprocesses=4 tests/integration -m "accuracy"' in acc_runs
    assert 'pytest tests/integration -m "lowmem"' in low_runs
    assert "-n auto" not in low_runs

    changes_job = jobs["changes"]
    assert "if" not in changes_job
    assert changes_job["permissions"] == {"contents": "read", "pull-requests": "read"}
    filter_step = changes_job["steps"][0]
    assert filter_step["if"] == "github.event_name == 'pull_request'"
    assert filter_step["uses"] == "dorny/paths-filter@ceb8a2b8f2d89434be7ff52d3de7ec3738c5cc9d"
    filters = yaml.safe_load(str(filter_step["with"]["filters"]))
    for expected_py in (
        "engine/**",
        "tools/**",
        "packaging/**",
        "Justfile",
        "openapi.json",
        "site/**",
        "resources/**",
        "scripts/**",
        "package.json",
        "pyproject.toml",
        "CITATION.cff",
        "SECURITY.md",
        "CHANGELOG.md",
        "THIRD_PARTY_NOTICES.txt",
        "docs/licenses.md",
        "docs/perf/math_formal_cert.json",
        "apps/desktop/src-tauri/deny.toml",
        "apps/desktop/src-tauri/capabilities/default.json",
        "apps/desktop/src-tauri/tauri.conf.json",
        "apps/desktop/src-tauri/tauri.installer.conf.json",
        "apps/desktop/src-tauri/windows-app-manifest.xml",
        "Cargo.toml",
        "Cargo.lock",
        "apps/desktop/src-tauri/Cargo.toml",
        "crates/*/Cargo.toml",
        ".github/workflows/**",
    ):
        assert expected_py in filters["py"]
    assert "apps/desktop/package.json" in filters["version_files"]
    assert "apps/desktop/src-tauri/Cargo.toml" in filters["version_files"]
    assert {"apps/desktop/src/**", "apps/desktop/public/**", "pnpm-workspace.yaml", "package.json"} <= set(
        filters["ui"]
    )
    assert {
        "apps/desktop/src-tauri/**",
        "rust-toolchain.toml",
        "engine/uv.lock",
        "engine/pyproject.toml",
        "apps/desktop/src/bindings.ts",
        "scripts/swarm_worktree.ps1",
        "tools/check_drift.py",
    } <= set(filters["rust"])

    assert "needs" not in jobs["workflow-security"]
    assert "if" not in jobs["workflow-security"]
    gated_jobs = (
        "verify-py-lint",
        "verify-py-contract",
        "verify-py-tests",
        "verify-py-cov",
        "verify-py-accuracy",
        "verify-py-lowmem",
        "verify-formal",
        "verify-ui",
        "verify-rust",
        "verify-e2e",
        "audit",
    )
    for jname in gated_jobs:
        assert "github.event_name != 'pull_request'" in str(jobs[jname]["if"])

    sha_pin_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    for jname, job in jobs.items():
        for step in job.get("steps", []):
            if (uses := step.get("uses")) is not None:
                assert sha_pin_re.fullmatch(str(uses)), f"ci.yml:{jname} unpinned: {uses}"
            if (run_body := step.get("run")) is not None:
                assert "${{" not in str(run_body), f"ci.yml:{jname} interpolation in run"


def _expand_glob_braces(pattern: str) -> list[str]:
    match = re.search(r"\{([^{}]+)\}", pattern)
    if match is None:
        return [pattern]
    prefix, suffix = pattern[: match.start()], pattern[match.end() :]
    return [p for alt in match.group(1).split(",") for p in _expand_glob_braces(f"{prefix}{alt}{suffix}")]


def _glob_matches_posix(pattern: str, rel_path: str) -> bool:
    for expanded in _expand_glob_braces(pattern):
        regex = re.escape(expanded).replace(r"\*\*/", "(?:.+/)?").replace(r"\*\*", ".*").replace(r"\*", "[^/]*")
        if re.fullmatch(regex.replace(r"\?", "[^/]"), rel_path):
            return True
    return False


def test_ci_path_filters_guard_contracts_and_skip_prose_docs() -> None:
    """Verify newly guarded contract/footprint paths trigger CI gates while pure prose docs skip all gates."""
    ci_wf = yaml.safe_load((_REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    filter_step = ci_wf["jobs"]["changes"]["steps"][0]
    filters: dict[str, list[str]] = yaml.safe_load(str(filter_step["with"]["filters"]))

    guarded_py = (
        "docs/perf/math_formal_cert.json",
        "apps/desktop/src-tauri/deny.toml",
        "apps/desktop/src-tauri/capabilities/default.json",
        "apps/desktop/src-tauri/tauri.conf.json",
        "apps/desktop/src-tauri/tauri.installer.conf.json",
        "apps/desktop/src-tauri/windows-app-manifest.xml",
        "Cargo.toml",
        "Cargo.lock",
        "apps/desktop/src-tauri/Cargo.toml",
        "crates/fuse-shell-core/Cargo.toml",
    )
    for rel in guarded_py:
        assert any(_glob_matches_posix(pat, rel) for pat in filters["py"]), f"{rel} not matched by py filter"

    guarded_rust = (
        "engine/uv.lock",
        "engine/pyproject.toml",
        "apps/desktop/src/bindings.ts",
        "scripts/swarm_worktree.ps1",
        "tools/check_drift.py",
    )
    for rel in guarded_rust:
        assert any(_glob_matches_posix(pat, rel) for pat in filters["rust"]), f"{rel} not matched by rust filter"

    for doc_path in ("docs/PRD.md", "docs/TDD.md", "README.md"):
        matched = [
            (group, pat) for group, pats in filters.items() for pat in pats if _glob_matches_posix(pat, doc_path)
        ]
        assert matched == [], f"Prose doc {doc_path} unexpectedly matched CI filters: {matched}"


def test_ci_verify_aggregator_script_semantics() -> None:
    """Verify ci.yml verify aggregator allows PR skips only when safe and fails closed on failures/cancels/push skips."""
    ci_wf = yaml.safe_load((_REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    verify_job = ci_wf["jobs"]["verify"]
    assert verify_job["name"] == "Verify (Windows x64)"
    assert verify_job["if"] == "always()"
    step = verify_job["steps"][0]
    assert step["env"]["NEEDS_JSON"] == "${{ toJSON(needs) }}"
    assert step["env"]["EVENT_NAME"] == "${{ github.event_name }}"

    match = re.search(r"python3 - <<'PY'\n(.*?)\nPY(?:\n|$)", str(step["run"]), flags=re.DOTALL)
    assert match is not None
    script = "\n".join(line[10:] if line.startswith(" " * 10) else line for line in match.group(1).splitlines())

    all_needs = {name: {"result": "success"} for name in verify_job["needs"]}
    docs_pr = {
        name: {"result": "success" if name in {"changes", "workflow-security"} else "skipped"} for name in all_needs
    }
    failed_tests_pr = {**all_needs, "verify-py-tests": {"result": "failure"}, "verify-py-cov": {"result": "skipped"}}
    tests_ok_cov_skipped_pr = {
        **all_needs,
        "verify-py-tests": {"result": "success"},
        "verify-py-cov": {"result": "skipped"},
    }
    cancelled_pr = {**all_needs, "verify-ui": {"result": "cancelled"}}
    push_skip = {**all_needs, "verify-ui": {"result": "skipped"}}
    changes_skipped_pr = {**docs_pr, "changes": {"result": "skipped"}}
    changes_failed_pr = {**docs_pr, "changes": {"result": "failure"}}

    cases = (
        ("pull_request", docs_pr, 0),
        ("pull_request", failed_tests_pr, 1),
        ("pull_request", tests_ok_cov_skipped_pr, 1),
        ("pull_request", cancelled_pr, 1),
        ("push", push_skip, 1),
        ("push", all_needs, 0),
        ("pull_request", changes_skipped_pr, 1),
        ("pull_request", changes_failed_pr, 1),
    )
    for event_name, payload, expected_rc in cases:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env={"EVENT_NAME": event_name, "NEEDS_JSON": json.dumps(payload)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == expected_rc, f"{event_name}: rc={proc.returncode} stderr={proc.stderr}"


def test_shard_py_tests_measured_durations_and_overhead_balance(tmp_path: Path) -> None:
    """Verify duration-weighted LPT balances real shards, isolates SBOM from Shard 1 cold_start, and falls back to size."""
    sharder = _load_tool("fuse_test_shard_py_tests_weighted", "shard_py_tests.py")
    eng_root = _REPO_ROOT / "engine"
    files = sharder.collect_test_files(eng_root)
    missing_weights = [p.as_posix() for p in files if p.as_posix() not in sharder._MEASURED_WEIGHT_MS]
    assert missing_weights == [], f"Unlisted test files falling back to byte size: {missing_weights}"
    assert sharder.file_weight_ms(eng_root, Path("tests/unit/test_mutation_fork.py")) >= 25_000
    assert sharder.file_weight_ms(eng_root, Path("tests/unit/test_cr_schemata.py")) > 0
    buckets = sharder.partition_shards(eng_root, files, 4)

    sbom_rel = "tests/unit/test_generate_sbom.py"
    assert sbom_rel not in buckets[0]
    assert sharder.file_weight_ms(eng_root, Path(sbom_rel)) > 14_000

    loads = [sum(sharder.file_weight_ms(eng_root, Path(p)) for p in b) for b in buckets]
    assert max(loads) / min(loads) <= 1.15
    loads[0] += 45_000  # Shard 1 cold_start overhead
    assert max(loads) / min(loads) < 1.05

    syn_eng = tmp_path / "engine"
    (syn_eng / "tests/unit").mkdir(parents=True)
    unlisted = syn_eng / "tests/unit/test_unlisted_new.py"
    unlisted.write_bytes(b"a" * 4321)
    assert sharder.file_weight_ms(syn_eng, Path("tests/unit/test_unlisted_new.py")) == 4321


def test_secret_scanning_hygiene_gitignore_pre_commit_and_ci_gitleaks() -> None:
    """Verify cert/key patterns in .gitignore, staged gitleaks in pre-commit, and SHA-256-pinned gitleaks in ci.yml."""
    gitignore_lines = {
        line.strip() for line in (_REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines() if line.strip()
    }
    assert {"*.pfx", "*.p12", "*.pem", "*.key"}.issubset(gitignore_lines)

    pre_commit = (_REPO_ROOT / "scripts/pre-commit").read_text(encoding="utf-8")
    assert "gitleaks" in pre_commit
    assert "--staged" in pre_commit
    assert "skipping staged secret scan" in pre_commit

    ci_wf = yaml.safe_load((_REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    wf_sec = ci_wf["jobs"]["workflow-security"]
    assert wf_sec["steps"][0]["with"]["fetch-depth"] == 0
    gitleaks_step = next(s for s in wf_sec["steps"] if "gitleaks" in str(s.get("name", "")).lower())
    assert re.fullmatch(r"[0-9a-f]{64}", str(gitleaks_step["env"]["GITLEAKS_SHA256"]))
    assert "sha256sum --check -" in str(gitleaks_step["run"])
    assert "gitleaks" in str(gitleaks_step["run"])


def test_ci_verify_formal_math_filter_and_gate() -> None:
    """Verify ci.yml wires math path filter to live just verify-formal and includes verify-formal in verify.needs."""
    ci_wf = yaml.safe_load((_REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    changes_job = ci_wf["jobs"]["changes"]
    assert "math" in changes_job["outputs"]
    filters: dict[str, list[str]] = yaml.safe_load(str(changes_job["steps"][0]["with"]["filters"]))
    math_pats = filters["math"]
    for rel in (
        "tools/verify_math_formal.py",
        "tools/formal_checks/pillar1_smt.py",
        "docs/perf/math_formal_cert.json",
        "engine/src/fused_engine/review/oasis.py",
        "engine/src/fused_engine/splink_layer/em/estimation.py",
    ):
        assert any(_glob_matches_posix(pat, rel) for pat in math_pats), f"{rel} not matched by math filter"

    formal_job = ci_wf["jobs"]["verify-formal"]
    assert formal_job["needs"] == ["changes"]
    assert "needs.changes.outputs.math == 'true'" in str(formal_job["if"])
    assert "just --justfile ../Justfile verify-formal" in str(formal_job["steps"][-1]["run"])
    assert "verify-formal" in ci_wf["jobs"]["verify"]["needs"]


def test_build_installers_ps1_ast_version_matching_and_fail_closed_7z(tmp_path: Path) -> None:
    """Verify build_installers.ps1 PowerShell 5.1 AST, strict $Version matching, and fail-closed 7z in CI/VerifyOnly."""
    script = _REPO_ROOT / "tools/build_installers.ps1"
    ps_harness = (
        "$errs = $null\n"
        f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$null, [ref]$errs)\n"
        "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }\n"
        "foreach ($fn in $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)) {\n"
        "    if ($fn.Name -in @('Get-SevenZipExecutable','Assert-PeExecutable','Assert-InstallerCompliance','Find-VersionedInstaller')) {\n"
        "        Invoke-Expression $fn.Extent.Text\n"
        "    }\n"
        "}\n"
        "function Get-SevenZipExecutable { return $null }\n"
        f"$root = '{tmp_path}'\n"
        "$nsisDir = Join-Path $root 'target\\release\\bundle\\nsis'; $msiDir = Join-Path $root 'target\\release\\bundle\\msi'\n"
        "New-Item -ItemType Directory -Path $nsisDir, $msiDir -Force | Out-Null\n"
        "$oldExe = New-Item -ItemType File -Path (Join-Path $nsisDir 'FUSE_0.8.0_x64-setup.exe') -Force\n"
        "$oldMsi = New-Item -ItemType File -Path (Join-Path $msiDir 'FUSE_0.8.0_x64_en-US.msi') -Force\n"
        "$null = $oldExe, $oldMsi\n"
        "$miss = Find-VersionedInstaller -BundleRoots @((Join-Path $root 'target\\release\\bundle')) -Subdir 'nsis' -Extension 'exe' -AcceptedVersions @('0.9.0')\n"
        "if ($null -ne $miss) { throw 'Expected null when only 0.8.0 exists' }\n"
        "$rc10 = New-Item -ItemType File -Path (Join-Path $nsisDir 'FUSE_1.0.0-rc10_x64-setup.exe') -Force\n"
        "$rc1 = New-Item -ItemType File -Path (Join-Path $nsisDir 'FUSE_1.0.0-rc1_x64-setup.exe') -Force\n"
        "$wixRc1 = New-Item -ItemType File -Path (Join-Path $msiDir 'FUSE_1.0.0.1_x64_en-US.msi') -Force\n"
        "$null = $rc10\n"
        "$gotExe = Find-VersionedInstaller -BundleRoots @((Join-Path $root 'target\\release\\bundle')) -Subdir 'nsis' -Extension 'exe' -AcceptedVersions @('1.0.0-rc1')\n"
        "$gotMsi = Find-VersionedInstaller -BundleRoots @((Join-Path $root 'target\\release\\bundle')) -Subdir 'msi' -Extension 'msi' -AcceptedVersions @('1.0.0-rc1', '1.0.0.1')\n"
        'if ($gotExe.FullName -ne $rc1.FullName) { throw "Wrong NSIS match: $($gotExe.Name)" }\n'
        'if ($gotMsi.FullName -ne $wixRc1.FullName) { throw "Wrong MSI match: $($gotMsi.Name)" }\n'
        "$fakeNsis = Join-Path $root 'fake-setup.exe'\n"
        "$fs = [System.IO.File]::OpenWrite($fakeNsis); try { $fs.Write([byte[]]@(0x4D,0x5A),0,2); $fs.SetLength(2MB) } finally { $fs.Dispose() }\n"
        "$threw = $false; try { Assert-InstallerCompliance -NsisExePath $fakeNsis -RequireSevenZip } catch { $threw = $true }\n"
        "if (-not $threw) { throw 'Expected Assert-InstallerCompliance -RequireSevenZip to fail when 7z missing' }\n"
        "$env:CI = 'true'; $threwCi = $false; try { Assert-InstallerCompliance -NsisExePath $fakeNsis } catch { $threwCi = $true }\n"
        "if (-not $threwCi) { throw 'Expected Assert-InstallerCompliance under CI=true to fail when 7z missing' }\n"
    )
    proc = subprocess.run(_pwsh_cmd("-Command", ps_harness), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
