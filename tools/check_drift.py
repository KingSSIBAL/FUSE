"""Contract drift, version parity, CycloneDX SBOM smoke check, and Vite P-15 entry bundle budget gate."""

from __future__ import annotations

import ast
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
REPO_ROOT = _TOOLS.parent
BUNDLE_CEILING_BYTES = 300 * 1024
EAGER_JS_CEILING_BYTES = 900 * 1024
RUNTIME_FOOTPRINT_WINDOWS_CEILING_BYTES = 200 * 1024 * 1024
# Linux manylinux wheels (pyarrow/duckdb/igraph) ship unstripped .so libs (~265 MiB vs ~157 MiB on win_amd64);
# the strict <= 200 MiB Windows x64 runtime footprint is enforced on Windows (verify-rust + local).
RUNTIME_FOOTPRINT_CEILING_BYTES = (
    RUNTIME_FOOTPRINT_WINDOWS_CEILING_BYTES if sys.platform == "win32" else 300 * 1024 * 1024
)
_SEMVER_RE = re.compile(r"^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:-rc[1-9]\d*)?$")


def _core_version(version: str) -> str:
    return version.split("-", 1)[0]


def _pep440_version(version: str) -> str:
    return version.replace("-rc", "rc")


class _EagerJsParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = {k.lower(): (v or "").strip() for k, v in attrs}
        if tag == "script" and (src := amap.get("src")):
            self.refs.append(src)
        elif tag == "link":
            rels = {tok.lower() for tok in amap.get("rel", "").split()}
            if "modulepreload" in rels and (href := amap.get("href")):
                self.refs.append(href)


def _norm_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip()


def _resolve_eager_js_assets(dist_dir: Path, index_html: Path) -> list[Path]:
    parser = _EagerJsParser()
    parser.feed(index_html.read_text(encoding="utf-8"))
    dist_root = dist_dir.resolve()
    resolved: dict[Path, None] = {}
    for raw_ref in parser.refs:
        clean = raw_ref.split("?", 1)[0].split("#", 1)[0].strip()
        if not clean or re.match(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*:|//)", clean):
            continue
        if not clean.lower().endswith((".js", ".mjs")):
            continue
        cand = (dist_root / clean.lstrip("/")).resolve()
        if not cand.is_relative_to(dist_root) or not cand.is_file():
            raise RuntimeError(f"Missing or invalid eager JS asset referenced by dist/index.html: {raw_ref!r}")
        resolved[cand] = None
    return list(resolved)


def check_bundle_budget(repo_root: Path = REPO_ROOT) -> None:
    dist_dir = repo_root / "apps/desktop/dist"
    chunks = sorted((dist_dir / "assets").glob("index-*.js"))
    if not chunks:
        raise RuntimeError("No dist/assets/index-*.js entry chunk produced by Vite build.")
    for chunk in chunks:
        if (size := chunk.stat().st_size) >= BUNDLE_CEILING_BYTES:
            raise RuntimeError(f"Entry bundle {chunk.name} is {size / 1024:.2f} KB (>= 300 KB).")
    index_html = dist_dir / "index.html"
    if index_html.is_file():
        eager_files = _resolve_eager_js_assets(dist_dir, index_html)
        total_eager = sum(p.stat().st_size for p in eager_files)
        if total_eager >= EAGER_JS_CEILING_BYTES:
            limit_kb = EAGER_JS_CEILING_BYTES // 1024
            raise RuntimeError(
                f"Total eager JS bundle is {total_eager / 1024:.2f} KB (>= {limit_kb} KB across {len(eager_files)} files)."
            )


def _norm_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _runtime_dep_names_from_lock(lock_path: Path, root_pkg: str = "fused-engine") -> set[str]:
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    pkgs = {_norm_pkg_name(str(p["name"])): p for p in lock.get("package", []) if "name" in p}
    root = pkgs.get(_norm_pkg_name(root_pkg))
    if root is None:
        raise RuntimeError(f"Root package {root_pkg!r} not found in {lock_path}")
    runtime: set[str] = set()
    stack = [_norm_pkg_name(str(d["name"])) for d in root.get("dependencies", []) if "name" in d]
    while stack:
        cur = stack.pop()
        if cur in runtime:
            continue
        runtime.add(cur)
        if (pkg := pkgs.get(cur)) is not None:
            stack.extend(_norm_pkg_name(str(d["name"])) for d in pkg.get("dependencies", []) if "name" in d)
    return runtime


def check_runtime_footprint(
    repo_root: Path = REPO_ROOT, *, ceiling_bytes: int = RUNTIME_FOOTPRINT_CEILING_BYTES
) -> int:
    """Enforce non-dev Python runtime dependency footprint ceiling against engine/uv.lock."""
    runtime_pkgs = _runtime_dep_names_from_lock(repo_root / "engine/uv.lock")
    total_bytes = 0
    matched_pkgs = 0
    seen_files: set[Path] = set()
    for name in sorted(runtime_pkgs):
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        matched_pkgs += 1
        for rel in dist.files or ():
            fp = Path(str(dist.locate_file(rel)))
            if fp not in seen_files and fp.is_file():
                seen_files.add(fp)
                total_bytes += fp.stat().st_size
    if matched_pkgs == 0 or total_bytes <= 0:
        raise RuntimeError("Runtime footprint gate measured zero installed runtime packages.")
    if total_bytes > ceiling_bytes:
        raise RuntimeError(
            f"Runtime dependency footprint is {total_bytes / (1024 * 1024):.2f} MiB "
            f"(> {ceiling_bytes / (1024 * 1024):.0f} MiB across {matched_pkgs} packages)."
        )
    return total_bytes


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
    if (
        re.search(r"pub\s+use\s+fuse_shell_core::supervisor::\*;", txt)
        and (repo_root / "crates/fuse-shell-core/Cargo.toml").is_file()
    ):
        return cargo_ver
    return _extract_regex_version(
        path, r'fn\s+default_version\(\)\s*->\s*String\s*\{\s*"([^"]+)"\.to_string\(\)\s*\}', repo_root
    )


def _collect_rust_crate_versions(repo_root: Path) -> dict[str, str]:
    cargo_ver = str(
        tomllib.loads((repo_root / "apps/desktop/src-tauri/Cargo.toml").read_text(encoding="utf-8"))["package"][
            "version"
        ]
    )
    out: dict[str, str] = {"apps/desktop/src-tauri/Cargo.toml": cargo_ver}
    core_toml = repo_root / "crates/fuse-shell-core/Cargo.toml"
    sup_cargo_ver = cargo_ver
    if core_toml.is_file():
        sup_cargo_ver = str(tomllib.loads(core_toml.read_text(encoding="utf-8"))["package"]["version"])
        out["crates/fuse-shell-core/Cargo.toml"] = sup_cargo_ver
    core_sup = repo_root / "crates/fuse-shell-core/src/supervisor.rs"
    sup_rel = (
        "crates/fuse-shell-core/src/supervisor.rs" if core_sup.is_file() else "apps/desktop/src-tauri/src/supervisor.rs"
    )
    out[sup_rel] = _extract_supervisor_version(repo_root / sup_rel, sup_cargo_ver, repo_root)
    return out


def _check_engine_context_version(repo_root: Path, desktop_pkg_ver: str) -> str:
    ctx_path = repo_root / "apps/desktop/src/context/EngineContext.tsx"
    if not ctx_path.is_file():
        return desktop_pkg_ver
    txt = ctx_path.read_text(encoding="utf-8")
    hardcoded = re.findall(r"""['"](\d+\.\d+\.\d+(?:-rc[1-9]\d*)?(?:-dev)?)['"]""", txt)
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


def _extract_lock_package_version(lock_path: Path, pkg_name: str, repo_root: Path = REPO_ROOT) -> str:
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    versions = [str(p["version"]) for p in lock.get("package", []) if p.get("name") == pkg_name and "version" in p]
    if len(versions) != 1:
        rel = lock_path.relative_to(repo_root) if lock_path.is_relative_to(repo_root) else lock_path
        raise RuntimeError(f"Expected exactly 1 {pkg_name!r} entry in {rel}, found {versions!r}")
    return versions[0]


def _check_docs_version_parity(repo_root: Path, canon: str) -> None:
    core = _core_version(canon)
    pep440 = _pep440_version(canon)
    major_minor = ".".join(core.split(".")[:2])
    expected_series = f"{major_minor}.x"
    drift: dict[str, str] = {}
    for rel, pattern, expected in (
        ("site/index.html", r'class="version-pill">v([^<]+)<', canon),
        ("site/methodology.html", r'class="version-pill">v([^<]+)<', canon),
        ("site/systems.html", r'class="version-pill">v([^<]+)<', canon),
        ("site/benchmarks.html", r'class="version-pill">v([^<]+)<', canon),
        ("site/cite.html", r'class="version-pill">v([^<]+)<', canon),
        ("SECURITY.md", r"\|\s*`(\d+\.\d+\.x)`\s*\|\s*:white_check_mark:", expected_series),
        ("SECURITY.md (< cutoff)", r"\|\s*`<\s*(\d+\.\d+\.\d+)`\s*\|\s*:x:", f"{major_minor}.0"),
        ("THIRD_PARTY_NOTICES.txt", r"Version\s+(\S+)", canon),
        ("CHANGELOG.md", r"^##\s+\[([^\]]+)\]", canon),
    ):
        rel_path = "SECURITY.md" if rel.startswith("SECURITY.md") else rel
        found = _extract_regex_version(repo_root / rel_path, pattern, repo_root)
        if found != expected:
            drift[rel] = found
    lock_checks: list[tuple[str, str, str]] = [
        ("Cargo.lock", "fuse-desktop", canon),
        ("engine/uv.lock", "fused-engine", pep440),
    ]
    if (repo_root / "crates/fuse-shell-core/Cargo.toml").is_file():
        lock_checks.append(("Cargo.lock", "fuse-shell-core", canon))
    for lock_rel, pkg_name, expected_ver in lock_checks:
        found = _extract_lock_package_version(repo_root / lock_rel, pkg_name, repo_root)
        if found != expected_ver:
            drift[f"{lock_rel} ({pkg_name})"] = found
    if drift:
        raise RuntimeError(f"Docs/site version parity drift against {canon!r}: {drift}")


def check_version_parity(repo_root: Path = REPO_ROOT) -> str:
    cff_ver, cff_date = _load_cff_metadata(repo_root)
    desktop_ver = str(json.loads((repo_root / "apps/desktop/package.json").read_text(encoding="utf-8"))["version"])
    versions: dict[str, str] = {
        "package.json": str(json.loads((repo_root / "package.json").read_text(encoding="utf-8"))["version"]),
        "apps/desktop/package.json": desktop_ver,
        "apps/desktop/src/context/EngineContext.tsx": _check_engine_context_version(repo_root, desktop_ver),
        **_collect_rust_crate_versions(repo_root),
        "apps/desktop/src-tauri/tauri.conf.json": str(
            json.loads((repo_root / "apps/desktop/src-tauri/tauri.conf.json").read_text(encoding="utf-8"))["version"]
        ),
        "engine/pyproject.toml": str(
            tomllib.loads((repo_root / "engine/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        ),
        "engine/src/fused_engine/__init__.py": _extract_regex_version(
            repo_root / "engine/src/fused_engine/__init__.py", r'^__version__\s*=\s*"([^"]+)"', repo_root
        ),
        "CITATION.cff": cff_ver,
    }
    canon = versions["package.json"]
    if not _SEMVER_RE.fullmatch(canon):
        raise RuntimeError(f"Canonical version {canon!r} is not X.Y.Z semver (or X.Y.Z-rcN prerelease)")
    core = _core_version(canon)
    pep440 = _pep440_version(canon)
    expected_map: dict[str, str] = {
        **dict.fromkeys(versions, canon),
        "engine/pyproject.toml": pep440,
        "engine/src/fused_engine/__init__.py": pep440,
    }
    manifest_ver = _extract_manifest_version(repo_root / "apps/desktop/src-tauri/windows-app-manifest.xml")
    if manifest_ver != f"{core}.0":
        versions["apps/desktop/src-tauri/windows-app-manifest.xml"] = manifest_ver
        expected_map["apps/desktop/src-tauri/windows-app-manifest.xml"] = f"{core}.0"
    mismatches = {k: v for k, v in versions.items() if v != expected_map[k]}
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


def _extract_pinned_duckdb_ext_sha256(pins_path: Path) -> dict[tuple[str, str, str], str]:
    pins = tomllib.loads(pins_path.read_text(encoding="utf-8"))
    section = pins.get("duckdb_extensions")
    if not isinstance(section, dict):
        raise RuntimeError(f"Missing [duckdb_extensions] section in {pins_path}")
    out: dict[tuple[str, str, str], str] = {}
    for key, val in section.items():
        if key in ("version", "platform"):
            continue
        m = re.fullmatch(r"resources/duckdb_extensions/v([^/]+)/([^/]+)/([^/]+\.duckdb_extension)", str(key))
        if m is None:
            raise RuntimeError(f"Unexpected [duckdb_extensions] pin key in {pins_path}: {key!r}")
        digest = str(val).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise RuntimeError(f"Invalid SHA-256 digest for {key!r} in {pins_path}: {val!r}")
        out[(m.group(1), m.group(2), m.group(3))] = digest
    if not out:
        raise RuntimeError(f"No extension digests found under [duckdb_extensions] in {pins_path}")
    return out


def _find_top_level_assign_value(tree: ast.Module, target_name: str) -> ast.expr | None:
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == target_name:
            return node.value
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == target_name for t in node.targets):
            return node.value
    return None


def _extract_embedded_duckdb_ext_sha256(runtime_path: Path) -> dict[tuple[str, str, str], str]:
    tree = ast.parse(runtime_path.read_text(encoding="utf-8"), filename=str(runtime_path))
    val_node = _find_top_level_assign_value(tree, "BUNDLED_EXTENSION_SHA256")
    if val_node is None:
        raise RuntimeError(f"Could not locate BUNDLED_EXTENSION_SHA256 in {runtime_path}")
    raw = ast.literal_eval(val_node)
    if not isinstance(raw, dict):
        raise RuntimeError(f"BUNDLED_EXTENSION_SHA256 in {runtime_path} must be a dict literal")
    out: dict[tuple[str, str, str], str] = {}
    for k, v in raw.items():
        if not (isinstance(k, tuple) and len(k) == 3 and all(isinstance(part, str) for part in k)):
            raise RuntimeError(f"Invalid BUNDLED_EXTENSION_SHA256 key in {runtime_path}: {k!r}")
        out[(k[0], k[1], k[2])] = str(v).lower()
    return out


def check_duckdb_extension_pin_parity(repo_root: Path = REPO_ROOT) -> dict[tuple[str, str, str], str]:
    """Verify embedded BUNDLED_EXTENSION_SHA256 in duckdb_runtime.py matches tools/pins.toml."""
    pinned = _extract_pinned_duckdb_ext_sha256(repo_root / "tools/pins.toml")
    embedded = _extract_embedded_duckdb_ext_sha256(repo_root / "engine/src/fused_engine/storage/duckdb_runtime.py")
    missing = sorted(set(pinned) - set(embedded))
    extra = sorted(set(embedded) - set(pinned))
    mismatched = sorted(k for k in (set(pinned) & set(embedded)) if pinned[k] != embedded[k])
    if missing or extra or mismatched:
        raise RuntimeError(
            "DuckDB extension SHA-256 drift between tools/pins.toml and "
            f"engine/src/fused_engine/storage/duckdb_runtime.py: "
            f"missing={missing}, extra={extra}, mismatched={mismatched}"
        )
    return pinned


def check_openapi_freshness(repo_root: Path = REPO_ROOT) -> None:
    """Verify cross-repo version parity, DuckDB extension pin parity, and openapi.json freshness without Node/Cargo."""
    check_version_parity(repo_root)
    check_duckdb_extension_pin_parity(repo_root)
    repo_openapi = repo_root / "openapi.json"
    with tempfile.TemporaryDirectory() as td:
        tmp_openapi = Path(td) / "openapi.json"
        subprocess.run(  # noqa: S603
            [sys.executable, "-m", "fused_engine.api.export_openapi", "--output", str(tmp_openapi)], check=True
        )
        if _norm_text(tmp_openapi) != _norm_text(repo_openapi):
            raise RuntimeError("Contract drift: openapi.json out of sync with FastAPI models.")


def check_orval_drift(repo_root: Path = REPO_ROOT) -> None:
    """Verify apps/desktop/src/api/generated matches openapi.json using stdlib-only Python + pnpm."""
    repo_openapi = repo_root / "openapi.json"
    desktop_dir = repo_root / "apps/desktop"
    gen_dir = desktop_dir / "src/api/generated"
    pnpm = shutil.which("pnpm.cmd" if sys.platform == "win32" else "pnpm") or "pnpm"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        shutil.copy2(desktop_dir / "src/api/client.ts", tmp / "client.ts")
        tmp_gen = tmp / "generated"
        cfg_path = _write_orval_override_config(desktop_dir, repo_openapi, tmp, tmp_gen)
        subprocess.run([pnpm, "--dir", str(desktop_dir), "exec", "orval", "--config", str(cfg_path)], check=True)  # noqa: S603
        after_norm = _norm_tree(tmp_gen)
        if not after_norm or Path("endpoints.msw.ts") not in after_norm or after_norm != _norm_tree(gen_dir):
            raise RuntimeError("Contract drift: apps/desktop/src/api/generated out of sync with openapi.json.")


def check_sbom_smoke(repo_root: Path = REPO_ROOT) -> None:
    """Verify CycloneDX SBOM generation succeeds and serializes cleanly to JSON."""
    if str(_TOOLS) not in sys.path:
        sys.path.insert(0, str(_TOOLS))
    from generate_sbom import build_sbom

    json.dumps(build_sbom(repo_root))


def check_contracts_and_sbom(repo_root: Path = REPO_ROOT) -> None:
    check_openapi_freshness(repo_root)
    check_orval_drift(repo_root)
    check_sbom_smoke(repo_root)


def _main(argv: list[str]) -> None:
    if "--bundle-only" in argv:
        check_bundle_budget()
    elif "--runtime-footprint" in argv:
        total = check_runtime_footprint()
        print(
            f"Runtime dependency footprint OK: {total / (1024 * 1024):.2f} MiB "
            f"(ceiling {RUNTIME_FOOTPRINT_CEILING_BYTES / (1024 * 1024):.0f} MiB)"
        )
    elif "--openapi-only" in argv:
        check_openapi_freshness()
    elif "--orval-only" in argv:
        check_orval_drift()
    elif "--sbom-only" in argv:
        check_sbom_smoke()
    else:
        check_contracts_and_sbom()


if __name__ == "__main__":
    _main(sys.argv[1:])
