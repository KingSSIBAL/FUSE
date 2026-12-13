"""Single-command atomic version bumper for FUSE."""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
_VER_TOK = r"\d+\.\d+\.\d+(?:-rc[1-9]\d*)?"
SEMVER_RE = re.compile(r"^(?P<core>(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*))(?:-rc(?P<rc>[1-9]\d*))?$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

TRACKED_VERSION_FILES: tuple[str, ...] = (
    "package.json",
    "apps/desktop/package.json",
    "apps/desktop/src-tauri/Cargo.toml",
    "crates/fuse-shell-core/Cargo.toml",
    "Cargo.lock",
    "apps/desktop/src-tauri/tauri.conf.json",
    "apps/desktop/src-tauri/windows-app-manifest.xml",
    "engine/pyproject.toml",
    "engine/uv.lock",
    "engine/src/fused_engine/__init__.py",
    "CITATION.cff",
    "SECURITY.md",
    "THIRD_PARTY_NOTICES.txt",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    "site/index.html",
    "site/methodology.html",
    "site/systems.html",
    "site/benchmarks.html",
    "site/cite.html",
    "site/assets/citation-studio.js",
)


@dataclass(frozen=True)
class PlannedUpdate:
    rel_path: str
    path: Path
    original_bytes: bytes
    updated_bytes: bytes
    original_text: str
    updated_text: str


def validate_semver(version: str) -> str:
    if not SEMVER_RE.fullmatch(version):
        raise ValueError(f"Invalid semver {version!r}: expected strict X.Y.Z or X.Y.Z-rcN (e.g. 1.0.0, 1.0.0-rc1)")
    return version


def _core_version(version: str) -> str:
    return version.split("-", 1)[0]


def _pep440_version(version: str) -> str:
    return version.replace("-rc", "rc")


def validate_release_date(raw_date: str | None) -> str:
    if raw_date is None:
        return datetime.now(UTC).date().isoformat()
    if not DATE_RE.fullmatch(raw_date):
        raise ValueError(f"Invalid release date {raw_date!r}: expected YYYY-MM-DD")
    date.fromisoformat(raw_date)
    return raw_date


def _sub_required(text: str, pattern: str, replacement: str, label: str, *, count: int = 0, flags: int = 0) -> str:
    updated, n = re.subn(pattern, replacement, text, count=count, flags=flags)
    if n == 0:
        raise RuntimeError(f"Expected version pattern not found in {label}: {pattern}")
    return updated


def _bump_json_version(text: str, version: str, label: str) -> str:
    updated = _sub_required(
        text, rf'^(\s*"version"\s*:\s*"){_VER_TOK}(")', rf"\g<1>{version}\g<2>", label, count=1, flags=re.MULTILINE
    )
    if json.loads(updated).get("version") != version:
        raise RuntimeError(f"Post-bump JSON version verification failed for {label}")
    return updated


def _bump_toml_section_version(text: str, section: str, version: str, label: str) -> str:
    pattern = rf"(\[{re.escape(section)}\]\n(?:(?!\[)[^\n]*\n)*?version\s*=\s*\")[^\"]+(\")"
    updated = _sub_required(text, pattern, rf"\g<1>{version}\g<2>", label, count=1)
    parsed = tomllib.loads(updated)
    if parsed.get(section, {}).get("version") != version:
        raise RuntimeError(f"Post-bump TOML [{section}] version verification failed for {label}")
    return updated


def _bump_lock_package_version(text: str, pkg_name: str, version: str, label: str) -> str:
    pattern = rf'(\[\[package\]\]\nname = "{re.escape(pkg_name)}"\nversion = ")[^"]+(")'
    updated = _sub_required(text, pattern, rf"\g<1>{version}\g<2>", label, count=1)
    parsed = tomllib.loads(updated)
    found = [str(p["version"]) for p in parsed.get("package", []) if p.get("name") == pkg_name]
    if found != [version]:
        raise RuntimeError(f"Post-bump lockfile verification failed for {pkg_name!r} in {label}: {found!r}")
    return updated


def _bump_manifest_xml(text: str, version: str, label: str) -> str:
    expected = f"{_core_version(version)}.0"
    updated = _sub_required(
        text,
        r'(<assemblyIdentity\b[^>]*?\bversion=")\d+\.\d+\.\d+\.\d+("[^>]*?\bname="com\.fuse\.desktop")',
        rf"\g<1>{expected}\g<2>",
        label,
        count=1,
        flags=re.DOTALL,
    )
    root = ET.fromstring(updated)  # noqa: S314
    ident = root.find("{urn:schemas-microsoft-com:asm.v1}assemblyIdentity")
    if ident is None or ident.attrib.get("version") != expected:
        raise RuntimeError(f"Post-bump manifest XML version verification failed for {label}")
    return updated


def _bump_init_py(text: str, version: str, label: str) -> str:
    return _sub_required(
        text, r'^(__version__\s*=\s*")[^"]+(")', rf"\g<1>{version}\g<2>", label, count=1, flags=re.MULTILINE
    )


def _bump_citation_cff(text: str, version: str, release_date: str, label: str) -> str:
    updated = _sub_required(
        text, r'^(version:\s*")[^"]+(")', rf"\g<1>{version}\g<2>", label, count=1, flags=re.MULTILINE
    )
    return _sub_required(
        updated,
        r'^(date-released:\s*")\d{4}-\d{2}-\d{2}(")',
        rf"\g<1>{release_date}\g<2>",
        label,
        count=1,
        flags=re.MULTILINE,
    )


def _bump_security_md(text: str, version: str, label: str) -> str:
    mm = ".".join(_core_version(version).split(".")[:2])
    updated = _sub_required(
        text, r"(\|\s*`)\d+\.\d+(\.x`\s*\|\s*:white_check_mark:)", rf"\g<1>{mm}\g<2>", label, count=1
    )
    updated = _sub_required(updated, r"(\|\s*`<\s*)\d+\.\d+(\.0`\s*\|\s*:x:)", rf"\g<1>{mm}\g<2>", label, count=1)
    return re.sub(r"(affected version \(`)\d+\.\d+(\.x`\))", rf"\g<1>{mm}\g<2>", updated)


def _bump_third_party_notices(text: str, version: str, label: str) -> str:
    updated = _sub_required(text, rf"(—\s*Version\s+){_VER_TOK}", rf"\g<1>{version}", label, count=1)
    updated = _sub_required(updated, rf"(FUSE\s+v){_VER_TOK}", rf"\g<1>{version}", label)
    updated = _sub_required(updated, rf"(releases/tag/v){_VER_TOK}", rf"\g<1>{version}", label)
    return _sub_required(updated, rf"(tag\s+`v){_VER_TOK}(`)", rf"\g<1>{version}\g<2>", label)


def _bump_bug_report_yml(text: str, version: str, label: str) -> str:
    updated = _sub_required(
        text, rf"(description:\s*e\.g\.,\s*v){_VER_TOK}(\s+portable)", rf"\g<1>{version}\g<2>", label, count=1
    )
    return _sub_required(
        updated, rf'(placeholder:\s*"v){_VER_TOK}(\s+\(portable)', rf"\g<1>{version}\g<2>", label, count=1
    )


def _bump_site_html(text: str, version: str, release_date: str, label: str) -> str:
    year = release_date[:4]
    updated = _sub_required(text, rf'(class="version-pill">v){_VER_TOK}(<)', rf"\g<1>{version}\g<2>", label)
    rules: tuple[tuple[str, str, int], ...] = (
        (rf"(FUSE\s+(?:<code>|\(<code>)?v){_VER_TOK}", rf"\g<1>{version}", 0),
        (rf"(Version\s+<code>){_VER_TOK}(</code>)", rf"\g<1>{version}\g<2>", 0),
        (rf"(Release\s+<code>v){_VER_TOK}(</code>\s*\()\d{{4}}(\))", rf"\g<1>{version}\g<2>{year}\g<3>", 0),
        (rf"(<code>v){_VER_TOK}(</code>\s*·\s*<code>)\d{{4}}(</code>)", rf"\g<1>{version}\g<2>{year}\g<3>", 0),
        (
            rf"(<td><strong>FUSE Workbench &amp; Engine</strong></td><td><code>){_VER_TOK}(</code></td>)",
            rf"\g<1>{version}\g<2>",
            0,
        ),
        (rf"(Empirical\s+v){_VER_TOK}(\s+scale)", rf"\g<1>{version}\g<2>", 0),
        (rf"(baselines\s+\(<code>v){_VER_TOK}(</code>\))", rf"\g<1>{version}\g<2>", 0),
        (rf"(\bversion\s*=\s*\{{){_VER_TOK}(\}})", rf"\g<1>{version}\g<2>", 0),
        (rf'^(version:\s*"){_VER_TOK}(")', rf"\g<1>{version}\g<2>", re.MULTILINE),
        (r"(Published\s+)\d{4}-\d{2}-\d{2}", rf"\g<1>{release_date}", 0),
        (r'^(date-released:\s*")\d{4}-\d{2}-\d{2}(")', rf"\g<1>{release_date}\g<2>", re.MULTILINE),
        (r"(\byear\s*=\s*\{)\d{4}(\})", rf"\g<1>{year}\g<2>", 0),
        (r"(\bagub)\d{4}(fuse\b)", rf"\g<1>{year}\g<2>", 0),
        (r"(\bfuse-)\d{4}(\.bib\b)", rf"\g<1>{year}\g<2>", 0),
    )
    for pattern, repl, flags in rules:
        updated = re.sub(pattern, repl, updated, flags=flags)
    return updated


def _bump_citation_studio_js(text: str, version: str, release_date: str, label: str) -> str:
    year = release_date[:4]
    updated = _sub_required(text, rf"(\bversion\s*=\s*\{{){_VER_TOK}(\}})", rf"\g<1>{version}\g<2>", label)
    updated = _sub_required(updated, r"(\byear\s*=\s*\{)\d{4}(\})", rf"\g<1>{year}\g<2>", label)
    updated = _sub_required(updated, r"(\bagub)\d{4}(fuse\b)", rf"\g<1>{year}\g<2>", label)
    updated = _sub_required(
        updated,
        rf"(Agub,\s*R\.\s*C\.\s*\()\d{{4}}(\)\.\s*FUSE:[^`]*?\(Version\s+){_VER_TOK}(\))",
        rf"\g<1>{year}\g<2>{version}\g<3>",
        label,
    )
    updated = _sub_required(
        updated, rf'(FUSE:[^`]*?,"\s*Version\s+){_VER_TOK}(,\s*)\d{{4}}(\.)', rf"\g<1>{version}\g<2>{year}\g<3>", label
    )
    updated = _sub_required(
        updated,
        rf"(Reijel\s+C\.\s+Agub\.\s+)\d{{4}}(\.\s*FUSE:[^`]*?\(v){_VER_TOK}(\))",
        rf"\g<1>{year}\g<2>{version}\g<3>",
        label,
    )
    updated = _sub_required(
        updated,
        rf"(FUSE:[^`]*?\.\s*Version\s+){_VER_TOK}(,\s*GitHub,\s*)\d{{4}}(,)",
        rf"\g<1>{version}\g<2>{year}\g<3>",
        label,
    )
    updated = _sub_required(
        updated, rf'^(version:\s*"){_VER_TOK}(")', rf"\g<1>{version}\g<2>", label, flags=re.MULTILINE
    )
    return _sub_required(
        updated, r'^(date-released:\s*")\d{4}-\d{2}-\d{2}(")', rf"\g<1>{release_date}\g<2>", label, flags=re.MULTILINE
    )


def _bump_cargo_lock_versions(text: str, version: str, label: str) -> str:
    updated = _bump_lock_package_version(text, "fuse-desktop", version, label)
    if 'name = "fuse-shell-core"' in updated:
        updated = _bump_lock_package_version(updated, "fuse-shell-core", version, label)
    return updated


def _updaters(version: str, release_date: str) -> dict[str, Callable[[str, str], str]]:
    pep440 = _pep440_version(version)
    return {
        "package.json": lambda t, lbl: _bump_json_version(t, version, lbl),
        "apps/desktop/package.json": lambda t, lbl: _bump_json_version(t, version, lbl),
        "apps/desktop/src-tauri/Cargo.toml": lambda t, lbl: _bump_toml_section_version(t, "package", version, lbl),
        "crates/fuse-shell-core/Cargo.toml": lambda t, lbl: _bump_toml_section_version(t, "package", version, lbl),
        "Cargo.lock": lambda t, lbl: _bump_cargo_lock_versions(t, version, lbl),
        "apps/desktop/src-tauri/tauri.conf.json": lambda t, lbl: _bump_json_version(t, version, lbl),
        "apps/desktop/src-tauri/windows-app-manifest.xml": lambda t, lbl: _bump_manifest_xml(t, version, lbl),
        "engine/pyproject.toml": lambda t, lbl: _bump_toml_section_version(t, "project", pep440, lbl),
        "engine/uv.lock": lambda t, lbl: _bump_lock_package_version(t, "fused-engine", pep440, lbl),
        "engine/src/fused_engine/__init__.py": lambda t, lbl: _bump_init_py(t, pep440, lbl),
        "CITATION.cff": lambda t, lbl: _bump_citation_cff(t, version, release_date, lbl),
        "SECURITY.md": lambda t, lbl: _bump_security_md(t, version, lbl),
        "THIRD_PARTY_NOTICES.txt": lambda t, lbl: _bump_third_party_notices(t, version, lbl),
        ".github/ISSUE_TEMPLATE/bug_report.yml": lambda t, lbl: _bump_bug_report_yml(t, version, lbl),
        "site/index.html": lambda t, lbl: _bump_site_html(t, version, release_date, lbl),
        "site/methodology.html": lambda t, lbl: _bump_site_html(t, version, release_date, lbl),
        "site/systems.html": lambda t, lbl: _bump_site_html(t, version, release_date, lbl),
        "site/benchmarks.html": lambda t, lbl: _bump_site_html(t, version, release_date, lbl),
        "site/cite.html": lambda t, lbl: _bump_site_html(t, version, release_date, lbl),
        "site/assets/citation-studio.js": lambda t, lbl: _bump_citation_studio_js(t, version, release_date, lbl),
    }


def plan_version_updates(repo_root: Path, version: str, release_date: str) -> list[PlannedUpdate]:
    validate_semver(version)
    validate_release_date(release_date)
    handlers = _updaters(version, release_date)
    planned: list[PlannedUpdate] = []
    for rel in TRACKED_VERSION_FILES:
        target = repo_root / rel
        if not target.is_file():
            raise FileNotFoundError(f"Tracked version file missing: {rel}")
        raw = target.read_bytes()
        decoded = raw.decode("utf-8")
        newline = "\r\n" if "\r\n" in decoded else "\n"
        norm_in = decoded.replace("\r\n", "\n")
        norm_out = handlers[rel](norm_in, rel)
        out_bytes = (norm_out.replace("\n", newline) if newline == "\r\n" else norm_out).encode("utf-8")
        planned.append(
            PlannedUpdate(
                rel_path=rel,
                path=target,
                original_bytes=raw,
                updated_bytes=out_bytes,
                original_text=norm_in,
                updated_text=norm_out,
            )
        )
    return planned


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
        tmp_path.replace(target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def apply_planned_updates(planned: list[PlannedUpdate]) -> list[str]:
    applied: list[PlannedUpdate] = []
    try:
        for item in planned:
            if item.updated_bytes == item.original_bytes:
                continue
            _atomic_write_bytes(item.path, item.updated_bytes)
            applied.append(item)
    except BaseException:
        for item in reversed(applied):
            try:
                _atomic_write_bytes(item.path, item.original_bytes)
            except OSError:
                item.path.write_bytes(item.original_bytes)
        raise
    return [item.rel_path for item in applied]


def format_dry_run_diff(planned: list[PlannedUpdate]) -> str:
    chunks: list[str] = []
    for item in planned:
        if item.updated_text == item.original_text:
            continue
        diff = difflib.unified_diff(
            item.original_text.splitlines(keepends=True),
            item.updated_text.splitlines(keepends=True),
            fromfile=f"a/{item.rel_path}",
            tofile=f"b/{item.rel_path}",
            n=1,
        )
        chunks.append("".join(diff))
    return "".join(chunks)


def _resolve_powershell_executable() -> str:
    if sys.platform == "win32":
        system_root = os.environ.get("SYSTEMROOT") or r"C:\Windows"
        win_ps = Path(system_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if win_ps.is_file():
            return str(win_ps)
    resolved = shutil.which("pwsh") or shutil.which("powershell.exe")
    if resolved is None:
        raise FileNotFoundError("Could not locate PowerShell executable (powershell.exe or pwsh).")
    return resolved


def run_client_generation(repo_root: Path) -> None:
    script = repo_root / "scripts/generate_client.ps1"
    if not script.is_file():
        raise FileNotFoundError(f"Client generation script missing: {script}")
    ps_exe = _resolve_powershell_executable()
    cmd = [ps_exe, "-NoLogo", "-NoProfile"]
    if Path(ps_exe).name.lower() == "powershell.exe":
        cmd.extend(["-ExecutionPolicy", "Bypass"])
    cmd.extend(["-File", str(script)])
    subprocess.run(cmd, cwd=repo_root, check=True)  # noqa: S603


def bump_version(
    version: str,
    *,
    release_date: str | None = None,
    dry_run: bool = False,
    skip_client_gen: bool = False,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    clean_version = validate_semver(version)
    clean_date = validate_release_date(release_date)
    planned = plan_version_updates(repo_root.resolve(), clean_version, clean_date)
    if dry_run:
        diff_text = format_dry_run_diff(planned)
        print(diff_text if diff_text else f"[DRY-RUN] All {len(planned)} tracked files already at {clean_version}.")
        return [item.rel_path for item in planned if item.updated_bytes != item.original_bytes]
    changed = apply_planned_updates(planned)
    if not skip_client_gen:
        run_client_generation(repo_root.resolve())
    return changed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Atomically bump FUSE version across all tracked files.")
    parser.add_argument("version", help="Target strict X.Y.Z or X.Y.Z-rcN semver (e.g. 1.0.0, 1.0.0-rc1)")
    parser.add_argument(
        "--date", dest="release_date", default=None, help="Release date YYYY-MM-DD (default: UTC today)"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned diffs without modifying disk")
    parser.add_argument("--skip-client-gen", action="store_true", help="Skip scripts/generate_client.ps1")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        changed = bump_version(
            args.version,
            release_date=args.release_date,
            dry_run=args.dry_run,
            skip_client_gen=args.skip_client_gen,
            repo_root=args.repo_root,
        )
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    mode = "DRY-RUN" if args.dry_run else "UPDATED"
    print(f"[{mode}] {len(changed)} file(s) targeted for version {args.version}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
