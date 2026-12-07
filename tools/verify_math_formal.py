"""Formal 4-pillar mathematical verification suite for shipping FUSE engine functions.

Runs directly against shipping ``fused_engine`` functions using ephemeral oracle
packages (z3-solver, scipy, mpmath, sympy, networkx) loaded dynamically via
``importlib.import_module`` so zero runtime or locked-dev dependencies are added.

Usage:
    uv run --directory engine --with z3-solver --with scipy --with mpmath --with sympy --with networkx python ../tools/verify_math_formal.py
"""

from __future__ import annotations

import argparse
import json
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
    args = parser.parse_args(argv)
    cert = run_all_pillars(args.output)
    return 0 if bool(cert["all_passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
