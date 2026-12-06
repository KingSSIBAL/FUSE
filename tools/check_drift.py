"""Contract drift, version parity, CycloneDX SBOM smoke check, and Vite P-15 entry bundle budget gate."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
REPO_ROOT = _TOOLS.parent
BUNDLE_CEILING_BYTES = 300 * 1024


def _norm_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip()


def check_bundle_budget(repo_root: Path = REPO_ROOT) -> None:
    chunks = sorted((repo_root / "apps/desktop/dist/assets").glob("index-*.js"))
    if not chunks:
        raise RuntimeError("No dist/assets/index-*.js entry chunk produced by Vite build.")
    for chunk in chunks:
        if (size := chunk.stat().st_size) >= BUNDLE_CEILING_BYTES:
            raise RuntimeError(f"Entry bundle {chunk.name} is {size / 1024:.2f} KB (>= 300 KB).")


def _norm_tree(root: Path) -> dict[Path, str]:
    return {p.relative_to(root): _norm_text(p) for p in sorted(root.rglob("*.ts"))} if root.exists() else {}


def _extract_regex_version(path: Path, pattern: str, repo_root: Path = REPO_ROOT) -> str:
    match = re.search(pattern, path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    if match is None:
        rel = path.relative_to(repo_root) if path.is_relative_to(repo_root) else path
        raise RuntimeError(f"Could not extract version from {rel}")
    return match.group(1)


def _extract_supervisor_version(path: Path, cargo_ver: str, repo_root: Path = REPO_ROOT) -> str:
    txt = path.read_text(encoding="utf-8")
    if re.search(r'fn\s+default_version\(\)\s*->\s*String\s*\{\s*env!\("CARGO_PKG_VERSION"\)\.to_string\(\)\s*\}', txt):
        return cargo_ver
    return _extract_regex_version(
        path, r'fn\s+default_version\(\)\s*->\s*String\s*\{\s*"([^"]+)"\.to_string\(\)\s*\}', repo_root
    )


def _check_engine_context_version(repo_root: Path, desktop_pkg_ver: str) -> str:
    ctx_path = repo_root / "apps/desktop/src/context/EngineContext.tsx"
    if not ctx_path.is_file():
        return desktop_pkg_ver
    txt = ctx_path.read_text(encoding="utf-8")
    hardcoded = re.findall(r"""['"](\d+\.\d+\.\d+(?:-dev)?)['"]""", txt)
    if hardcoded:
        mismatched = [v for v in hardcoded if v not in {desktop_pkg_ver, f"{desktop_pkg_ver}-dev"}]
        return mismatched[0] if mismatched else desktop_pkg_ver
    if re.search(r"""from\s+['"]\.\./\.\./package\.json['"]""", txt):
        return desktop_pkg_ver
    raise RuntimeError("Could not verify version source in apps/desktop/src/context/EngineContext.tsx")


def _extract_manifest_version(manifest_path: Path) -> str:
    root = ET.fromstring(manifest_path.read_text(encoding="utf-8"))  # noqa: S314
    ident = root.find("{urn:schemas-microsoft-com:asm.v1}assemblyIdentity")
    if ident is None or not (ver := ident.attrib.get("version")):
        raise RuntimeError("Missing assemblyIdentity version in windows-app-manifest.xml")
    return ver


def _load_cff_metadata(repo_root: Path) -> tuple[str, str]:
    import yaml

    cff = yaml.safe_load((repo_root / "CITATION.cff").read_text(encoding="utf-8"))
    if not isinstance(cff, dict):
        raise RuntimeError("CITATION.cff root document must be a mapping")
    cff_ver = str(cff.get("version", ""))
    cff_date = str(cff.get("date-released", ""))
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", cff_date):
        raise RuntimeError(f"Invalid or missing CITATION.cff date-released: {cff_date!r}")
    return cff_ver, cff_date


def _check_site_citation_parity(repo_root: Path, canon_version: str, cff_date: str) -> None:
    drift: dict[str, str] = {}
    for rel in ("site/cite.html", "site/assets/citation-studio.js"):
        path = repo_root / rel
        ver = _extract_regex_version(path, r'^version:\s*"([^"]+)"', repo_root)
        rel_date = _extract_regex_version(path, r'^date-released:\s*"([^"]+)"', repo_root)
        if ver != canon_version or rel_date != cff_date:
            drift[rel] = f"{ver}@{rel_date}"
    idx_date = _extract_regex_version(repo_root / "site/index.html", r"Published\s+(\d{4}-\d{2}-\d{2})", repo_root)
    if idx_date != cff_date:
        drift["site/index.html"] = idx_date
    if drift:
        raise RuntimeError(f"Citation metadata drift against {canon_version}@{cff_date}: {drift}")


def _check_docs_version_parity(repo_root: Path, canon: str) -> None:
    major_minor = ".".join(canon.split(".")[:2])
    expected_series = f"{major_minor}.x"
    drift: dict[str, str] = {}
    for rel, pattern, expected in (
        ("site/index.html", r'class="version-pill">v([^<]+)<', canon),
        ("site/benchmarks.html", r'class="version-pill">v([^<]+)<', canon),
        ("SECURITY.md", r"\|\s*`(\d+\.\d+\.x)`\s*\|\s*:white_check_mark:", expected_series),
        ("SECURITY.md (< cutoff)", r"\|\s*`<\s*(\d+\.\d+\.\d+)`\s*\|\s*:x:", f"{major_minor}.0"),
        ("THIRD_PARTY_NOTICES.txt", r"Version\s+(\d+\.\d+\.\d+)", canon),
    ):
        rel_path = "SECURITY.md" if rel.startswith("SECURITY.md") else rel
        found = _extract_regex_version(repo_root / rel_path, pattern, repo_root)
        if found != expected:
            drift[rel] = found
    if drift:
        raise RuntimeError(f"Docs/site version parity drift against {canon!r}: {drift}")


def check_version_parity(repo_root: Path = REPO_ROOT) -> str:
    cff_ver, cff_date = _load_cff_metadata(repo_root)
    cargo_ver = str(
        tomllib.loads((repo_root / "apps/desktop/src-tauri/Cargo.toml").read_text(encoding="utf-8"))["package"][
            "version"
        ]
    )
    desktop_ver = str(json.loads((repo_root / "apps/desktop/package.json").read_text(encoding="utf-8"))["version"])
    versions: dict[str, str] = {
        "package.json": str(json.loads((repo_root / "package.json").read_text(encoding="utf-8"))["version"]),
        "apps/desktop/package.json": desktop_ver,
        "apps/desktop/src/context/EngineContext.tsx": _check_engine_context_version(repo_root, desktop_ver),
        "apps/desktop/src-tauri/Cargo.toml": cargo_ver,
        "apps/desktop/src-tauri/tauri.conf.json": str(
            json.loads((repo_root / "apps/desktop/src-tauri/tauri.conf.json").read_text(encoding="utf-8"))["version"]
        ),
        "engine/pyproject.toml": str(
            tomllib.loads((repo_root / "engine/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        ),
        "engine/src/fused_engine/__init__.py": _extract_regex_version(
            repo_root / "engine/src/fused_engine/__init__.py", r'^__version__\s*=\s*"([^"]+)"', repo_root
        ),
        "apps/desktop/src-tauri/src/supervisor.rs": _extract_supervisor_version(
            repo_root / "apps/desktop/src-tauri/src/supervisor.rs", cargo_ver, repo_root
        ),
        "CITATION.cff": cff_ver,
    }
    canon = versions["package.json"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", canon):
        raise RuntimeError(f"Canonical version {canon!r} is not X.Y.Z semver")
    manifest_ver = _extract_manifest_version(repo_root / "apps/desktop/src-tauri/windows-app-manifest.xml")
    if manifest_ver != f"{canon}.0":
        versions["apps/desktop/src-tauri/windows-app-manifest.xml"] = manifest_ver
    mismatches = {k: v for k, v in versions.items() if v != canon}
    if mismatches:
        raise RuntimeError(f"Version parity drift against canonical {canon!r}: {mismatches}")
    _check_site_citation_parity(repo_root, canon, cff_date)
    _check_docs_version_parity(repo_root, canon)
    return canon


def _write_orval_override_config(desktop_dir: Path, repo_openapi: Path, tmp: Path, tmp_gen: Path) -> Path:
    cfg_path = tmp / "orval.config.ts"
    base_url = (desktop_dir / "orval.config.ts").as_uri()
    lines = [
        f"import baseConfig from {base_url!r};",
        f"baseConfig.fused.input = {repo_openapi.as_posix()!r};",
        f"baseConfig.fused.output.target = {(tmp_gen / 'endpoints.ts').as_posix()!r};",
        f"baseConfig.fused.output.schemas = {(tmp_gen / 'model').as_posix()!r};",
        f"baseConfig.fused.output.packageJson = {(desktop_dir / 'package.json').as_posix()!r};",
        f"baseConfig.fused.output.tsconfig = {(desktop_dir / 'tsconfig.json').as_posix()!r};",
        f"baseConfig.fused.output.override.mutator.path = {(tmp / 'client.ts').as_posix()!r};",
        "const mockCfg = baseConfig.fused.output.mock;",
        f"if (mockCfg && typeof mockCfg === 'object' && 'generators' in mockCfg && Array.isArray(mockCfg.generators) && mockCfg.generators[0]?.path) {{ mockCfg.generators[0].path = {(tmp_gen / 'endpoints.msw.ts').as_posix()!r}; }}",
        "export default baseConfig;",
    ]
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg_path


def check_contracts_and_sbom() -> None:
    check_version_parity(REPO_ROOT)
    repo_openapi = REPO_ROOT / "openapi.json"
    desktop_dir = REPO_ROOT / "apps/desktop"
    gen_dir = desktop_dir / "src/api/generated"
    pnpm = shutil.which("pnpm.cmd" if sys.platform == "win32" else "pnpm") or "pnpm"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        tmp_openapi = tmp / "openapi.json"
        subprocess.run(  # noqa: S603
            [sys.executable, "-m", "fused_engine.api.export_openapi", "--output", str(tmp_openapi)], check=True
        )
        if _norm_text(tmp_openapi) != _norm_text(repo_openapi):
            raise RuntimeError("Contract drift: openapi.json out of sync with FastAPI models.")
        shutil.copy2(desktop_dir / "src/api/client.ts", tmp / "client.ts")
        tmp_gen = tmp / "generated"
        cfg_path = _write_orval_override_config(desktop_dir, repo_openapi, tmp, tmp_gen)
        subprocess.run([pnpm, "--dir", str(desktop_dir), "exec", "orval", "--config", str(cfg_path)], check=True)  # noqa: S603
        after_norm = _norm_tree(tmp_gen)
        if not after_norm or Path("endpoints.msw.ts") not in after_norm or after_norm != _norm_tree(gen_dir):
            raise RuntimeError("Contract drift: apps/desktop/src/api/generated out of sync with openapi.json.")
    if str(_TOOLS) not in sys.path:
        sys.path.insert(0, str(_TOOLS))
    from generate_sbom import build_sbom

    json.dumps(build_sbom(REPO_ROOT))


if __name__ == "__main__":
    check_bundle_budget() if "--bundle-only" in sys.argv else check_contracts_and_sbom()
