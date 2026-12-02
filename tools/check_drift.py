"""Contract drift, version parity, CycloneDX SBOM smoke check, and Vite P-15 entry bundle budget gate."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
REPO_ROOT = _TOOLS.parent
BUNDLE_CEILING_BYTES = 300 * 1024


def _norm_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip()


def check_bundle_budget() -> None:
    chunks = sorted((REPO_ROOT / "apps/desktop/dist/assets").glob("index-*.js"))
    if not chunks:
        raise RuntimeError("No dist/assets/index-*.js entry chunk produced by Vite build.")
    for chunk in chunks:
        if (size := chunk.stat().st_size) >= BUNDLE_CEILING_BYTES:
            raise RuntimeError(f"Entry bundle {chunk.name} is {size / 1024:.2f} KB (>= 300 KB).")


def _norm_tree(root: Path) -> dict[Path, str]:
    return {p.relative_to(root): _norm_text(p) for p in sorted(root.rglob("*.ts"))} if root.exists() else {}


def _extract_regex_version(path: Path, pattern: str) -> str:
    match = re.search(pattern, path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    if match is None:
        raise RuntimeError(f"Could not extract version from {path.relative_to(REPO_ROOT)}")
    return match.group(1)


def _extract_manifest_version(manifest_path: Path) -> str:
    root = ET.fromstring(manifest_path.read_text(encoding="utf-8"))  # noqa: S314
    ident = root.find("{urn:schemas-microsoft-com:asm.v1}assemblyIdentity")
    if ident is None or not (ver := ident.attrib.get("version")):
        raise RuntimeError("Missing assemblyIdentity version in windows-app-manifest.xml")
    return ver


def check_version_parity(repo_root: Path = REPO_ROOT) -> str:
    import tomllib

    versions: dict[str, str] = {
        "package.json": str(json.loads((repo_root / "package.json").read_text(encoding="utf-8"))["version"]),
        "apps/desktop/package.json": str(json.loads((repo_root / "apps/desktop/package.json").read_text(encoding="utf-8"))["version"]),
        "apps/desktop/src-tauri/Cargo.toml": str(tomllib.loads((repo_root / "apps/desktop/src-tauri/Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]),
        "apps/desktop/src-tauri/tauri.conf.json": str(json.loads((repo_root / "apps/desktop/src-tauri/tauri.conf.json").read_text(encoding="utf-8"))["version"]),
        "engine/pyproject.toml": str(tomllib.loads((repo_root / "engine/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]),
        "engine/src/fused_engine/__init__.py": _extract_regex_version(repo_root / "engine/src/fused_engine/__init__.py", r'^__version__\s*=\s*"([^"]+)"'),
        "apps/desktop/src-tauri/src/supervisor.rs": _extract_regex_version(repo_root / "apps/desktop/src-tauri/src/supervisor.rs", r'fn\s+default_version\(\)\s*->\s*String\s*\{\s*"([^"]+)"\.to_string\(\)\s*\}'),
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
        subprocess.run([sys.executable, "-m", "fused_engine.api.export_openapi", "--output", str(tmp_openapi)], check=True)  # noqa: S603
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
