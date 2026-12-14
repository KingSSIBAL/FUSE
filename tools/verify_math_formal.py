"""Formal 4-pillar mathematical verification suite for shipping FUSE engine functions.

Runs directly against shipping ``fused_engine`` functions using ephemeral oracle
packages (z3-solver, scipy, mpmath, sympy, networkx) loaded dynamically via
``importlib.import_module`` so zero runtime or locked-dev dependencies are added.

Usage:
    uv run --directory engine --with z3-solver --with scipy --with mpmath --with sympy --with networkx python ../tools/verify_math_formal.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from formal_checks import load_oracle  # noqa: E402
from formal_checks.pillar1_smt import run_pillar1  # noqa: E402
from formal_checks.pillar2_exact import run_pillar2  # noqa: E402
from formal_checks.pillar3_sympy import run_pillar3  # noqa: E402
from formal_checks.pillar4_oracles import run_pillar4  # noqa: E402

ROOT_DIR = _TOOLS_DIR.parent
DEFAULT_OUTPUT = ROOT_DIR / "docs" / "perf" / "math_formal_cert.json"
VERIFIED_MATH_SOURCES: tuple[str, ...] = (
    "engine/src/fused_engine/api/routers/dashboard_stats/__init__.py",
    "engine/src/fused_engine/api/routers/dashboard_stats/survey_ci.py",
    "engine/src/fused_engine/cluster/correlation/constraints.py",
    "engine/src/fused_engine/cluster/correlation/topology.py",
    "engine/src/fused_engine/cluster/incremental_drift.py",
    "engine/src/fused_engine/cluster/metrics/accuracy.py",
    "engine/src/fused_engine/export/imputation.py",
    "engine/src/fused_engine/review/calibration.py",
    "engine/src/fused_engine/review/oasis.py",
    "engine/src/fused_engine/splink_layer/cluster/sbl.py",
    "engine/src/fused_engine/splink_layer/cluster/sbl_prep.py",
    "engine/src/fused_engine/splink_layer/em/estimation.py",
    "engine/src/fused_engine/splink_layer/em/probabilities.py",
    "engine/src/fused_engine/splink_layer/evaluation/truth_space.py",
)


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _certified_paths() -> tuple[str, ...]:
    formal_checks = tuple(
        p.relative_to(ROOT_DIR).as_posix() for p in sorted((_TOOLS_DIR / "formal_checks").glob("*.py")) if p.is_file()
    )
    return (*VERIFIED_MATH_SOURCES, *formal_checks)


def _collect_source_hashes() -> dict[str, str]:
    return {rel: _sha256_lf(ROOT_DIR / rel) for rel in _certified_paths()}


def _git_commit_for_sources() -> str:
    git_bin = shutil.which("git")
    if git_bin is None:
        return "unknown"
    paths = _certified_paths()
    for cmd in (
        [git_bin, "-C", str(ROOT_DIR), "log", "-n", "1", "--format=%H", "--", *paths],
        [git_bin, "-C", str(ROOT_DIR), "rev-parse", "HEAD"],
    ):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5)  # noqa: S603
        except (OSError, subprocess.SubprocessError):
            continue
        sha = proc.stdout.strip()
        if proc.returncode == 0 and len(sha) == 40:
            return sha
    return "unknown"


def _oracle_versions() -> dict[str, str]:
    z3 = load_oracle("z3")
    scipy = load_oracle("scipy")
    mpmath = load_oracle("mpmath")
    sympy = load_oracle("sympy")
    networkx = load_oracle("networkx")
    return {
        "z3": str(z3.get_version_string()),
        "scipy": str(scipy.__version__),
        "mpmath": str(mpmath.__version__),
        "sympy": str(sympy.__version__),
        "networkx": str(networkx.__version__),
    }


def _run_pillar(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = fn()
    elapsed = round(time.perf_counter() - t0, 3)
    checks = res.get("checks", {})
    n_pass = sum(1 for c in checks.values() if bool(c.get("passed")))
    n_tot = len(checks)
    status = "PASS" if res.get("passed") else "FAIL"
    print(f"[{status}] {name}: {n_pass}/{n_tot} checks passed in {elapsed:.3f}s")
    return {**res, "checks_passed": n_pass, "checks_total": n_tot, "elapsed_seconds": elapsed}


def run_all_pillars(output_path: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    """Run all 4 formal verification pillars and write the JSON certificate."""
    t_start = time.perf_counter()
    pillar_specs: tuple[tuple[str, Callable[[], dict[str, Any]]], ...] = (
        ("pillar_1_smt_bounded_model_checking", run_pillar1),
        ("pillar_2_exact_enumeration_minimax", run_pillar2),
        ("pillar_3_sympy_algebraic_kkt", run_pillar3),
        ("pillar_4_independent_library_oracles", run_pillar4),
    )
    pillars: dict[str, Any] = {}
    for pname, fn in pillar_specs:
        pillars[pname] = _run_pillar(pname, fn)

    checks_passed = sum(int(p["checks_passed"]) for p in pillars.values())
    checks_total = sum(int(p["checks_total"]) for p in pillars.values())
    all_passed = all(bool(p["passed"]) for p in pillars.values()) and checks_passed == checks_total

    cert: dict[str, Any] = {
        "schema_version": 1,
        "git_commit": _git_commit_for_sources(),
        "source_sha256": _collect_source_hashes(),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "oracle_versions": _oracle_versions(),
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "all_passed": all_passed,
        "pillars": pillars,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(cert, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Certificate written to {output_path} ({checks_passed}/{checks_total} checks, all_passed={all_passed})")
    return cert


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run FUSE 4-pillar formal math verification suite.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON certificate path.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Confirm offline deterministic execution (no network calls are ever performed).",
    )
    args = parser.parse_args(argv)
    cert = run_all_pillars(args.output)
    return 0 if bool(cert["all_passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
