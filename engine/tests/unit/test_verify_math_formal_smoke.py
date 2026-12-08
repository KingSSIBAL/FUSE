"""Pure-stdlib smoke tests for the 4-pillar formal math verification certificate and tool."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
CERT_PATH = ROOT_DIR / "docs" / "perf" / "math_formal_cert.json"
TOOLS_DIR = ROOT_DIR / "tools"
PROHIBITED_IMPORTS = frozenset({"z3", "scipy", "mpmath", "sympy", "networkx", "numpy", "pandas"})
REQUIRED_PILLARS = frozenset(
    {
        "pillar_1_smt_bounded_model_checking",
        "pillar_2_exact_enumeration_minimax",
        "pillar_3_sympy_algebraic_kkt",
        "pillar_4_independent_library_oracles",
    }
)


def _iter_imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", 1)[0])
    return roots


def test_formal_math_certificate_exists_and_all_pillars_pass() -> None:
    assert CERT_PATH.is_file(), f"Missing formal math certificate at {CERT_PATH}"
    cert = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    assert cert["all_passed"] is True
    assert cert["checks_total"] >= 20
    assert cert["checks_passed"] == cert["checks_total"]
    pillars = cert["pillars"]
    assert set(pillars) >= REQUIRED_PILLARS
    for pname in REQUIRED_PILLARS:
        pillar = pillars[pname]
        assert pillar["passed"] is True
        assert pillar["checks_total"] >= 4
        assert pillar["checks_passed"] == pillar["checks_total"]
        for check_name, check in pillar["checks"].items():
            assert check["passed"] is True, f"{pname}.{check_name} failed"


def test_formal_math_tool_has_no_prohibited_static_imports() -> None:
    targets = [TOOLS_DIR / "verify_math_formal.py", *sorted((TOOLS_DIR / "formal_checks").glob("*.py"))]
    assert len(targets) >= 5
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        bad = _iter_imported_roots(tree) & PROHIBITED_IMPORTS
        assert not bad, f"{path.name} has prohibited static import(s): {sorted(bad)}"
