"""Lockfile-driven CycloneDX v1.6 SBOM generator and SPDX license gate for FUSE (S-13)."""

from __future__ import annotations

import argparse
import base64
import importlib.metadata as importlib_metadata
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

_SPDX = license_expression.get_spdx_licensing()

_LICENSE_ALIASES: dict[str, str] = {
    "0bsd": "0BSD",
    "bsd zero clause license": "0BSD",
    "apache": "Apache-2.0",
    "apache 2": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache-2": "Apache-2.0",
    "apache-2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "apache software license": "Apache-2.0",
    "apache software license 2.0": "Apache-2.0",
    "artistic-2.0": "Artistic-2.0",
    "artistic license 2.0": "Artistic-2.0",
    "the artistic license 2.0": "Artistic-2.0",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd 2-clause": "BSD-2-Clause",
    "bsd 2-clause license": "BSD-2-Clause",
    "2-clause bsd": "BSD-2-Clause",
    "simplified bsd": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd 3-clause": "BSD-3-Clause",
    "bsd 3-clause license": "BSD-3-Clause",
    "3-clause bsd": "BSD-3-Clause",
    "new bsd": "BSD-3-Clause",
    "new bsd license": "BSD-3-Clause",
    "modified bsd": "BSD-3-Clause",
    "bsl-1.0": "BSL-1.0",
    "boost software license 1.0": "BSL-1.0",
    "cc0": "CC0-1.0",
    "cc0 1.0": "CC0-1.0",
    "cc0-1.0": "CC0-1.0",
    "gpl-2.0": "GPL-2.0-only",
    "gpl-2.0-only": "GPL-2.0-only",
    "gplv2": "GPL-2.0-only",
    "gpl-2.0-or-later": "GPL-2.0-or-later",
    "gplv2+": "GPL-2.0-or-later",
    "gpl-3.0": "GPL-3.0-only",
    "gpl-3.0-only": "GPL-3.0-only",
    "gplv3": "GPL-3.0-only",
    "gpl-3.0-or-later": "GPL-3.0-or-later",
    "gplv3+": "GPL-3.0-or-later",
    "isc": "ISC",
    "isc license": "ISC",
    "isc license (iscl)": "ISC",
    "lgpl-2.1": "LGPL-2.1-only",
    "lgpl-2.1-only": "LGPL-2.1-only",
    "lgpl-2.1-or-later": "LGPL-2.1-or-later",
    "lgpl-3.0": "LGPL-3.0-only",
    "lgpl-3.0-only": "LGPL-3.0-only",
    "lgpl-3.0-or-later": "LGPL-3.0-or-later",
    "mit": "MIT",
    "mit license": "MIT",
    "the mit license": "MIT",
    "the mit license (mit)": "MIT",
    "expat": "MIT",
    "expat license": "MIT",
    "mit-0": "MIT-0",
    "mpl-2.0": "MPL-2.0",
    "mpl 2.0": "MPL-2.0",
    "mozilla public license 2.0": "MPL-2.0",
    "mozilla public license 2.0 (mpl 2.0)": "MPL-2.0",
    "ofl-1.1": "OFL-1.1",
    "sil ofl 1.1": "OFL-1.1",
    "sil open font license 1.1": "OFL-1.1",
    "psf": "PSF-2.0",
    "psf-2.0": "PSF-2.0",
    "psf license": "PSF-2.0",
    "python software foundation license": "PSF-2.0",
    "python-2.0": "Python-2.0",
    "unlicense": "Unlicense",
    "the unlicense": "Unlicense",
    "zlib": "Zlib",
    "zlib license": "Zlib",
    "zlib/libpng license": "Zlib",
}

_CLASSIFIER_TO_SPDX: dict[str, str] = {
    "License :: CC0 1.0 Universal (CC0 1.0) Public Domain Dedication": "CC0-1.0",
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: BSD License": "BSD-3-Clause",
    "License :: OSI Approved :: Boost Software License 1.0 (BSL-1.0)": "BSL-1.0",
    "License :: OSI Approved :: GNU General Public License v2 (GPLv2)": "GPL-2.0-only",
    "License :: OSI Approved :: GNU General Public License v2 or later (GPLv2+)": "GPL-2.0-or-later",
    "License :: OSI Approved :: GNU General Public License v3 (GPLv3)": "GPL-3.0-only",
    "License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)": "GPL-3.0-or-later",
    "License :: OSI Approved :: GNU Lesser General Public License v2 (LGPLv2)": "LGPL-2.1-only",
    "License :: OSI Approved :: GNU Lesser General Public License v2 or later (LGPLv2+)": "LGPL-2.1-or-later",
    "License :: OSI Approved :: GNU Lesser General Public License v3 (LGPLv3)": "LGPL-3.0-only",
    "License :: OSI Approved :: GNU Lesser General Public License v3 or later (LGPLv3+)": "LGPL-3.0-or-later",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: MIT No Attribution License (MIT-0)": "MIT-0",
    "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: SIL Open Font License 1.1 (OFL-1.1)": "OFL-1.1",
    "License :: OSI Approved :: The Unlicense (Unlicense)": "Unlicense",
    "License :: OSI Approved :: zlib/libpng License": "Zlib",
}

_PINNED_RESOURCE_LICENSES: dict[str, str] = {
    "resources/duckdb_extensions/v1.5.6/windows_amd64/splink_udfs.duckdb_extension": "MIT",
    "resources/duckdb_extensions/v1.5.6/windows_amd64/excel.duckdb_extension": "MIT",
    "resources/labelling_tool/slt.js": "MIT",
    "resources/labelling_tool/d3.js": "ISC",
    "resources/labelling_tool/stdlib.js": "ISC",
    "resources/labelling_tool/template.html": "MIT",
    "resources/labelling_tool/LICENSE": "BSD-3-Clause AND ISC AND MIT AND Unlicense",
    "resources/datasets/fake_1000.parquet": "MIT",
    "resources/datasets/fake_1000_labels.parquet": "MIT",
    "resources/datasets/historical_50k.parquet": "CC0-1.0 AND MIT",
    "resources/datasets/febrl3.parquet": "MIT",
    "resources/datasets/febrl4a.parquet": "MIT",
    "resources/datasets/febrl4b.parquet": "MIT",
    "resources/datasets/transactions_origin.parquet": "MIT",
    "resources/datasets/transactions_destination.parquet": "MIT",
    "resources/libraries/seed/company_legal_forms.csv": "GPL-3.0-or-later",
    "resources/libraries/seed/person_given_names.csv": "GPL-3.0-or-later",
    "resources/libraries/seed/address_terms.csv": "GPL-3.0-or-later",
}

_PINNED_PREFIX_LICENSES: tuple[tuple[str, str], ...] = (("resources/duckdb_extensions/", "MIT"), ("resources/datasets/", "MIT"), ("resources/libraries/seed/", "GPL-3.0-or-later"))

_PLACEHOLDER_LICENSES: frozenset[str] = frozenset({"", "unknown", "none", "n/a", "unspecified"})


def _run(args: list[str], stdin: str | None = None) -> str:
    return subprocess.run(  # noqa: S603
        args, input=stdin, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout


def _norm_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _normalize_spdx_expression(raw: str) -> str | None:
    cleaned = " ".join(raw.replace("/", " OR ").split())
    if cleaned.lower() in _PLACEHOLDER_LICENSES:
        return None
    if aliased := _LICENSE_ALIASES.get(cleaned.lower()):
        return aliased
    if raw_aliased := _LICENSE_ALIASES.get(raw.strip().lower()):
        return raw_aliased
    try:
        info = _SPDX.validate(cleaned)
    except license_expression.ExpressionError:
        return None
    if not info.errors and info.normalized_expression:
        return str(info.normalized_expression)
    return None


def _to_cyclonedx_licenses(spdx_expr: str | None, fallback_name: str | None = None) -> list[dict[str, Any]]:
    if spdx_expr:
        if spdx_expr in ALLOWED_SPDX_LICENSES:
            return [{"license": {"id": spdx_expr}}]
        return [{"expression": spdx_expr}]
    if fallback_name and (cleaned := " ".join(fallback_name.split())) and cleaned.lower() not in _PLACEHOLDER_LICENSES:
        return [{"license": {"name": cleaned[:200]}}]
    return []


def _sniff_license_text(text: str) -> str | None:
    low = " ".join(text[:4000].lower().split())
    if "the artistic license 2.0" in low:
        return "Artistic-2.0"
    if "gnu general public license" in low and "version 2" in low:
        return "GPL-2.0-or-later" if ("either version 2 of the license, or" in low or "any later version" in low) else "GPL-2.0-only"
    if "gnu general public license" in low and "version 3" in low:
        return "GPL-3.0-or-later" if ("either version 3 of the license, or" in low or "any later version" in low) else "GPL-3.0-only"
    if "permission is hereby granted, free of charge" in low and "without restriction" in low:
        return "MIT"
    if "apache license" in low and "version 2.0" in low:
        return "Apache-2.0"
    if "mozilla public license version 2.0" in low:
        return "MPL-2.0"
    if "redistribution and use in source and binary forms" in low:
        return "BSD-3-Clause" if "neither the name of" in low else "BSD-2-Clause"
    return None


def _sniff_dist_files(dist: importlib_metadata.Distribution) -> str | None:
    files = list(dist.files or ())
    candidates = [f for f in files if any(tok in f.name.lower() for tok in ("license", "copying"))]
    candidates.extend(f for f in files if f.name == "__init__.py" and len(f.parts) == 2)
    for rel in candidates[:6]:
        path = Path(str(dist.locate_file(rel)))
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if hit := _sniff_license_text(text):
            return hit
    return None


def _resolve_classifier_spdx(classifiers: list[str]) -> tuple[str | None, str | None]:
    mapped: list[str] = []
    unmapped: list[str] = []
    for cls in classifiers:
        if not cls.startswith("License ::"):
            continue
        if spdx_id := _CLASSIFIER_TO_SPDX.get(cls):
            if spdx_id not in mapped:
                mapped.append(spdx_id)
        else:
            unmapped.append(cls.rsplit("::", 1)[-1].strip())
    if mapped:
        return (" AND ".join(mapped) if len(mapped) > 1 else mapped[0]), None
    return None, (unmapped[0] if unmapped else None)


def _resolve_dist_licenses(dist: importlib_metadata.Distribution) -> list[dict[str, Any]]:
    meta = dist.metadata
    if (expr := str(meta.get("License-Expression") or "").strip()) and (norm := _normalize_spdx_expression(expr)):
        return _to_cyclonedx_licenses(norm)
    raw_lic = str(meta.get("License") or "").strip()
    if raw_lic and "\n" not in raw_lic and len(raw_lic) <= 120 and (norm := _normalize_spdx_expression(raw_lic)):
        return _to_cyclonedx_licenses(norm)
    if raw_lic and (sniffed_raw := _sniff_license_text(raw_lic)):
        return _to_cyclonedx_licenses(sniffed_raw)
    if sniffed_file := _sniff_dist_files(dist):
        return _to_cyclonedx_licenses(sniffed_file)
    cls_spdx, cls_name = _resolve_classifier_spdx(list(meta.get_all("Classifier") or ()))
    if cls_spdx:
        return _to_cyclonedx_licenses(cls_spdx)
    fallback = raw_lic.splitlines()[0] if raw_lic else cls_name
    return _to_cyclonedx_licenses(None, fallback)


def _find_python_dist_map(uv_lock_path: Path) -> dict[str, importlib_metadata.Distribution]:
    search_paths: list[str] = []
    venv_dir = uv_lock_path.parent / ".venv"
    for candidate in (venv_dir / "Lib" / "site-packages", *sorted((venv_dir / "lib").glob("python*/site-packages"))):
        if candidate.is_dir():
            search_paths.append(str(candidate))
    dists = importlib_metadata.distributions(path=search_paths) if search_paths else importlib_metadata.distributions()
    dist_map: dict[str, importlib_metadata.Distribution] = {}
    for dist in dists:
        if name := str(dist.metadata.get("Name") or ""):
            dist_map.setdefault(_norm_pkg_name(name), dist)
    return dist_map


def _resolve_npm_package_license(pkg_dir: Path | None, repo_root: Path, pkg_name: str) -> list[dict[str, Any]]:
    candidates: list[Path] = []
    if pkg_dir is not None:
        candidates.append(pkg_dir / "package.json")
    candidates.append(repo_root / "apps" / "desktop" / "node_modules" / pkg_name / "package.json")
    candidates.append(repo_root / "node_modules" / pkg_name / "package.json")
    pkg_json = next((p for p in candidates if p.is_file()), None)
    if pkg_json is None:
        return []
    data = json.loads(pkg_json.read_text(encoding="utf-8"))
    if isinstance(lic := data.get("license"), str):
        return _to_cyclonedx_licenses(_normalize_spdx_expression(lic), lic)
    if isinstance(lic, dict) and (lic_type := str(lic.get("type") or "")):
        return _to_cyclonedx_licenses(_normalize_spdx_expression(lic_type), lic_type)
    if isinstance(lics := data.get("licenses"), list) and lics:
        parts = [str(item.get("type") if isinstance(item, dict) else item or "").strip() for item in lics]
        joined = " OR ".join(p for p in parts if p)
        return _to_cyclonedx_licenses(_normalize_spdx_expression(joined), joined)
    return []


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
    uv = shutil.which("uv") or "uv"
    # ponytail: uv export lacks --python-platform/--python-version; pin --python 3.12 and select win_amd64 hashes below.
    uv_flags = ["--quiet", "--frozen", "--offline", "--no-dev", "--no-hashes", "--no-emit-project", "--python", "3.12"]
    uv_out = _run([uv, "export", *uv_flags, "--directory", str(uv_lock_path.parent)])
    cdx_args = ["-m", "cyclonedx_py", "requirements", "--of", "JSON", "--sv", "1.6", "-"]
    cdx_out = _run([sys.executable, *cdx_args], stdin=uv_out)
    hashes: dict[tuple[str, str], str] = {}
    for p in tomllib.loads(uv_lock_path.read_text(encoding="utf-8")).get("package", []):
        hashes[(_norm_pkg_name(str(p.get("name", ""))), str(p.get("version", "")))] = _select_win312_sha(p)
    dist_map = _find_python_dist_map(uv_lock_path)
    out: list[dict[str, Any]] = []
    for r in json.loads(cdx_out).get("components", []):
        n = str(r.get("name", ""))
        v = str(r.get("version", ""))
        c: dict[str, Any] = {"type": str(r.get("type", "library")), "name": n, "version": v, "purl": str(r.get("purl", f"pkg:pypi/{n}@{v}"))}
        if isinstance(lics := r.get("licenses"), list) and lics:
            c["licenses"] = lics
        elif (dist := dist_map.get(_norm_pkg_name(n))) is not None and (resolved := _resolve_dist_licenses(dist)):
            c["licenses"] = resolved
        if d := hashes.get((_norm_pkg_name(n), v)):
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
            comp["licenses"] = _to_cyclonedx_licenses(_normalize_spdx_expression(str(lic)), str(lic))
        elif lic_file := p.get("license_file"):
            comp["licenses"] = _to_cyclonedx_licenses(None, f"SEE LICENSE IN {lic_file}")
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
                if not isinstance(info, dict) or not (v := str(info.get("version", ""))):
                    continue
                comp: dict[str, Any] = {"type": "library", "name": n, "version": v, "purl": f"pkg:npm/{n.replace('@', '%40')}@{v}"}
                pkg_dir = Path(str(info["path"])) if info.get("path") else None
                if lics := _resolve_npm_package_license(pkg_dir, repo_root, n):
                    comp["licenses"] = lics
                if sha512 := lock_hashes.get(f"{n}@{v}"):
                    comp["hashes"] = [{"alg": "SHA-512", "content": sha512}]
                fe.append(comp)
                fe_stack.append(info)
    fe.sort(key=lambda c: (str(c["name"]), str(c["version"])))
    return fe


def _resolve_pinned_license(resource_key: str) -> list[dict[str, Any]]:
    if expr := _PINNED_RESOURCE_LICENSES.get(resource_key):
        return _to_cyclonedx_licenses(_normalize_spdx_expression(expr), expr)
    for prefix, expr in _PINNED_PREFIX_LICENSES:
        if resource_key.startswith(prefix):
            return _to_cyclonedx_licenses(_normalize_spdx_expression(expr), expr)
    return []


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
        for k, v in (pins.get(sec) or {}).items():
            if not (k.startswith("resources/") and isinstance(v, str) and len(v) == 64):
                continue
            comp: dict[str, Any] = {"type": ctype, "name": k, "version": ver, "hashes": [{"alg": "SHA-256", "content": v}]}
            if lics := _resolve_pinned_license(k):
                comp["licenses"] = lics
            out.append(comp)
    return out


def _assert_allowed_spdx(expr: str, comp_name: str) -> None:
    parsed = _SPDX.parse(expr.replace("/", " OR "))
    if parsed is None:
        raise ValueError(f"Empty SPDX license expression on component {comp_name}")
    unknown = [s.key for s in parsed.symbols if s.key not in ALLOWED_SPDX_LICENSES]
    if unknown:
        raise ValueError(f"Disallowed SPDX license token(s) {unknown} on {comp_name} ({expr})")


def _validate_license_entry(entry: dict[str, Any], comp_name: str) -> None:
    if expr := entry.get("expression"):
        _assert_allowed_spdx(str(expr), comp_name)
        return
    if not isinstance(lic := entry.get("license"), dict):
        return
    if lic_id := lic.get("id"):
        _assert_allowed_spdx(str(lic_id), comp_name)
    elif not str(lic.get("name", "")).strip():
        raise ValueError(f"Empty license name on component {comp_name}")


def _validate_sbom_and_licenses(sbom: dict[str, Any]) -> None:
    validator = JsonStrictValidator(SchemaVersion.V1_6)
    if err := validator.validate_str(json.dumps(sbom)):
        raise ValueError(f"CycloneDX v1.6 schema validation failed: {err}")
    for comp in sbom.get("components", []):
        comp_name = str(comp.get("name"))
        for entry in comp.get("licenses", []):
            if isinstance(entry, dict):
                _validate_license_entry(entry, comp_name)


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
