"""Lockfile-driven CycloneDX v1.6 SBOM generator and SPDX license gate for FUSE (S-13)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import license_expression  # type: ignore[import-untyped]
import yaml
from cyclonedx.schema import SchemaVersion
from cyclonedx.validation.json import JsonStrictValidator

REPO_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_SPDX_LICENSES: frozenset[str] = frozenset(
    {
        "0BSD",
        "Apache-2.0",
        "Artistic-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSL-1.0",
        "CC0-1.0",
        "GPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "ISC",
        "LGPL-2.1",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "LLVM-exception",
        "MIT",
        "MIT-0",
        "MPL-2.0",
        "OFL-1.1",
        "PSF-2.0",
        "Public-Domain",
        "Python-2.0",
        "SIL",
        "Unicode-3.0",
        "Unicode-DFS-2016",
        "Unlicense",
        "Zlib",
    }
)


def _run(args: list[str], stdin: str | None = None) -> str:
    return subprocess.run(  # noqa: S603
        args, input=stdin, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout


def _resolve_sbom_timestamp(repo_root: Path) -> str:
    if (sde := os.environ.get("SOURCE_DATE_EPOCH", "").strip()).isdigit():
        return datetime.fromtimestamp(int(sde), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    git = shutil.which("git") or "git"
    proc = subprocess.run(  # noqa: S603
        [git, "-C", str(repo_root), "log", "-1", "--format=%ct"], capture_output=True, text=True, encoding="utf-8", check=False
    )
    if proc.returncode == 0 and (ts := proc.stdout.strip()).isdigit():
        return datetime.fromtimestamp(int(ts), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _select_win312_sha(pkg: dict[str, Any]) -> str:
    wheels = [(str(w.get("url") or w.get("filename") or "").rsplit("/", 1)[-1], str(w["hash"])[7:]) for w in (pkg.get("wheels") or ()) if isinstance(w, dict) and str(w.get("hash", "")).startswith("sha256:")]
    for name, sha in wheels:
        if "-cp312-" in name and "cp312t" not in name and "win_amd64" in name:
            return sha
    for suffix in ("-abi3-win_amd64.whl", "-none-win_amd64.whl", "-none-any.whl"):
        if hit := next((sha for name, sha in wheels if suffix in name), None):
            return hit
    sdist = pkg.get("sdist")
    if isinstance(sdist, dict) and str(sdist.get("hash", "")).startswith("sha256:"):
        return str(sdist["hash"])[7:]
    return ""


def _collect_python_components(uv_lock_path: Path) -> list[dict[str, Any]]:
    def _norm(s: str) -> str:
        return re.sub(r"[-_.]+", "-", s).lower()

    uv = shutil.which("uv") or "uv"
    # ponytail: uv export lacks --python-platform/--python-version; pin --python 3.12 and select win_amd64 hashes below.
    uv_flags = ["--quiet", "--frozen", "--offline", "--no-dev", "--no-hashes", "--no-emit-project", "--python", "3.12"]
    uv_out = _run([uv, "export", *uv_flags, "--directory", str(uv_lock_path.parent)])
    cdx_args = ["-m", "cyclonedx_py", "requirements", "--of", "JSON", "--sv", "1.6", "-"]
    cdx_out = _run([sys.executable, *cdx_args], stdin=uv_out)
    hashes: dict[tuple[str, str], str] = {}
    for p in tomllib.loads(uv_lock_path.read_text(encoding="utf-8")).get("package", []):
        hashes[(_norm(str(p.get("name", ""))), str(p.get("version", "")))] = _select_win312_sha(p)
    out: list[dict[str, Any]] = []
    for r in json.loads(cdx_out).get("components", []):
        n = str(r.get("name", ""))
        v = str(r.get("version", ""))
        c: dict[str, Any] = {"type": str(r.get("type", "library")), "name": n, "version": v, "purl": str(r.get("purl", f"pkg:pypi/{n}@{v}"))}
        if isinstance(lics := r.get("licenses"), list) and lics:
            c["licenses"] = lics
        if d := hashes.get((_norm(n), v)):
            c["hashes"] = [{"alg": "SHA-256", "content": d}]
        out.append(c)
    return out


def _resolve_rust_runtime_pkg_ids(meta: dict[str, Any]) -> set[str] | None:
    resolve = meta.get("resolve")
    if not isinstance(resolve, dict) or not resolve.get("root"):
        return None
    nodes = {str(n["id"]): n for n in resolve.get("nodes", []) if isinstance(n, dict) and n.get("id")}
    root_id = str(resolve["root"])
    seen: set[str] = set()
    queue = [root_id]
    while queue:
        if (cur := queue.pop()) not in seen:
            seen.add(cur)
            for dep in (nodes.get(cur) or {}).get("deps", []):
                dks = dep.get("dep_kinds") or [{"kind": None}] if isinstance(dep, dict) else []
                if dep.get("pkg") and any(isinstance(k, dict) and k.get("kind") is None for k in dks):
                    queue.append(str(dep["pkg"]))
    seen.discard(root_id)
    return seen


def _load_cargo_lock_hashes(repo_root: Path) -> dict[tuple[str, str], str]:
    lock_path = repo_root / "Cargo.lock"
    if not lock_path.exists():
        lock_path = repo_root / "apps/desktop/src-tauri/Cargo.lock"
    if not lock_path.exists():
        return {}
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    return {(str(p.get("name", "")), str(p.get("version", ""))): str(p["checksum"]) for p in data.get("package", []) if isinstance(p, dict) and isinstance(p.get("checksum"), str) and len(str(p["checksum"])) == 64}


def _collect_rust_components(repo_root: Path) -> tuple[list[dict[str, Any]], str]:
    cargo = shutil.which("cargo") or "cargo"
    c_args = ["metadata", "--format-version", "1", "--locked", "--filter-platform", "x86_64-pc-windows-msvc", "--manifest-path", str(repo_root / "apps/desktop/src-tauri/Cargo.toml")]
    meta = json.loads(_run([cargo, *c_args]))
    rt_ids = _resolve_rust_runtime_pkg_ids(meta)
    lock_hashes = _load_cargo_lock_hashes(repo_root)
    rust: list[dict[str, Any]] = []
    for p in meta.get("packages", []):
        name = str(p.get("name", ""))
        ver = str(p.get("version", ""))
        if not name or name == "fuse-desktop" or (rt_ids is not None and str(p.get("id", "")) not in rt_ids):
            continue
        comp: dict[str, Any] = {"type": "library", "name": name, "version": ver, "purl": f"pkg:cargo/{name}@{ver}"}
        if lic := p.get("license"):
            comp["licenses"] = [{"expression": str(lic).replace("/", " OR ")}]
        if sha := lock_hashes.get((name, ver)):
            comp["hashes"] = [{"alg": "SHA-256", "content": sha}]
        rust.append(comp)
    app_ver = next((str(p["version"]) for p in meta.get("packages", []) if p.get("name") == "fuse-desktop"), "0.1.0")
    return rust, app_ver


def _load_pnpm_lock_hashes(pnpm_lock_path: Path) -> dict[str, str]:
    if not pnpm_lock_path.exists():
        return {}
    hashes: dict[str, str] = {}
    for doc in yaml.safe_load_all(pnpm_lock_path.read_text(encoding="utf-8")):
        if not isinstance(doc, dict):
            continue
        for key, info in (doc.get("packages") or {}).items():
            if not isinstance(info, dict) or not isinstance(res := info.get("resolution"), dict):
                continue
            integ = str(res.get("integrity", ""))
            if integ.startswith("sha512-"):
                hashes[str(key)] = base64.b64decode(integ[7:]).hex()
    return hashes


def _collect_frontend_components(repo_root: Path) -> list[dict[str, Any]]:
    pnpm = shutil.which("pnpm") or shutil.which("pnpm.cmd") or "pnpm"
    fe_raw = json.loads(_run([pnpm, "--dir", str(repo_root / "apps/desktop"), "list", "--prod", "--depth=Infinity", "--json"]))
    fe_stack = [e for e in (fe_raw if isinstance(fe_raw, list) else [fe_raw]) if isinstance(e, dict)]
    lock_hashes = _load_pnpm_lock_hashes(repo_root / "pnpm-lock.yaml")
    fe: list[dict[str, Any]] = []
    while fe_stack:
        cur = fe_stack.pop()
        for key in ("dependencies", "optionalDependencies"):
            if not isinstance(deps := cur.get(key), dict):
                continue
            for n, info in deps.items():
                if isinstance(info, dict) and (v := str(info.get("version", ""))):
                    comp: dict[str, Any] = {"type": "library", "name": n, "version": v, "purl": f"pkg:npm/{n.replace('@', '%40')}@{v}"}
                    if sha512 := lock_hashes.get(f"{n}@{v}"):
                        comp["hashes"] = [{"alg": "SHA-512", "content": sha512}]
                    fe.append(comp)
                    fe_stack.append(info)
    fe.sort(key=lambda c: (str(c["name"]), str(c["version"])))
    return fe


def _collect_pinned(pins_toml: Path, *, unpinned_python: bool = False) -> list[dict[str, Any]]:
    pins = tomllib.loads(pins_toml.read_text(encoding="utf-8"))
    rt = pins.get("runtime", {})
    out: list[dict[str, Any]] = []
    if "python_version" in rt:
        py_c: dict[str, Any] = {"type": "framework", "name": "python-embed-amd64", "version": str(rt["python_version"]), "licenses": [{"license": {"id": "PSF-2.0"}}]}
        if not unpinned_python and (sha := rt.get("python_embed_sha256")):
            py_c["hashes"] = [{"alg": "SHA-256", "content": str(sha)}]
        out.append(py_c)
    ext_v = str(pins.get("duckdb_extensions", {}).get("version", ""))
    schema_v = str(pins.get("schema_version", "1.0.0"))
    for sec, ctype in (("duckdb_extensions", "library"), ("labelling_tool", "file"), ("datasets", "data"), ("libraries", "data")):
        ver = ext_v if sec == "duckdb_extensions" else schema_v
        out.extend({"type": ctype, "name": k, "version": ver, "hashes": [{"alg": "SHA-256", "content": v}]} for k, v in (pins.get(sec) or {}).items() if k.startswith("resources/") and isinstance(v, str) and len(v) == 64)
    return out


def _extract_license_expr(entry: dict[str, Any]) -> str:
    if expr := entry.get("expression"):
        return str(expr)
    if isinstance(lic := entry.get("license"), dict):
        return str(lic.get("id") or lic.get("name") or "")
    return ""


def _validate_sbom_and_licenses(sbom: dict[str, Any]) -> None:
    validator = JsonStrictValidator(SchemaVersion.V1_6)
    if err := validator.validate_str(json.dumps(sbom)):
        raise ValueError(f"CycloneDX v1.6 schema validation failed: {err}")
    spdx = license_expression.get_spdx_licensing()
    for comp in sbom.get("components", []):
        for entry in comp.get("licenses", []):
            if not isinstance(entry, dict) or not (raw_expr := _extract_license_expr(entry)):
                continue
            parsed = spdx.parse(raw_expr.replace("/", " OR "))
            if parsed is None:
                raise ValueError(f"Empty SPDX license expression on component {comp.get('name')}")
            unknown = [s.key for s in parsed.symbols if s.key not in ALLOWED_SPDX_LICENSES]
            if unknown:
                raise ValueError(f"Disallowed SPDX license token(s) {unknown} on {comp.get('name')} ({raw_expr})")


def build_sbom(repo_root: Path = REPO_ROOT, *, unpinned_python: bool = False) -> dict[str, Any]:
    rust, app_version = _collect_rust_components(repo_root)
    fe = _collect_frontend_components(repo_root)
    pinned = _collect_pinned(repo_root / "tools/pins.toml", unpinned_python=unpinned_python)
    py_comps = _collect_python_components(repo_root / "engine/uv.lock")
    all_c = [*pinned, *py_comps, *rust, *fe]
    deduped = list({(c.get("purl") or (str(c.get("type")), str(c.get("name")), str(c.get("version")))): c for c in all_c}.values())
    if len(deduped) < 40:
        raise RuntimeError(f"Invalid lockfile SBOM output (components={len(deduped)})")
    comp = {"name": "FUSE", "version": app_version, "type": "application", "description": "Offline Windows x64 desktop entity-resolution workbench"}
    ts = _resolve_sbom_timestamp(repo_root)
    serial = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, json.dumps({'ts': ts, 'ver': app_version, 'components': deduped}, sort_keys=True))}"
    sbom: dict[str, Any] = {"bomFormat": "CycloneDX", "specVersion": "1.6", "serialNumber": serial, "version": 1, "metadata": {"timestamp": ts, "component": comp}, "components": deduped}
    _validate_sbom_and_licenses(sbom)
    return sbom


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--unpinned-python", action="store_true")
    args = parser.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build_sbom(REPO_ROOT, unpinned_python=bool(args.unpinned_python)), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
