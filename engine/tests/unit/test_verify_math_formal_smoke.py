"""Pure-stdlib smoke tests for the 4-pillar formal math verification certificate and tool."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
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
REQUIRED_VERIFIED_SOURCES = frozenset(
    {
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
    }
)
_SHA_HEX_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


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
    p2_checks = pillars["pillar_2_exact_enumeration_minimax"]["checks"]
    ltt = p2_checks["2_3a_ltt_fwer_minimax_adversary"]
    assert ltt["certify_3zone_multi_tau95_cells"] > 0
    assert ltt["certify_3zone_multi_grid_exact_fwer"] > ltt["certify_3zone_single_grid_exact_fwer"]
    assert p2_checks["2_3c_bipartite_sbl_bruteforce"]["distinct_tie_selection_verified"] is True


def _check_git_commit_ancestry(git_commit: str) -> None:
    git_bin = shutil.which("git")
    if git_bin is None or not (ROOT_DIR / ".git").exists():
        return
    # Shallow CI clones (fetch-depth: 1) and post-squash-merge checkouts lack pre-squash commit objects;
    # the cryptographic source_sha256 digests above already enforce byte-for-byte freshness.
    present = subprocess.run(
        [git_bin, "-C", str(ROOT_DIR), "cat-file", "-e", f"{git_commit}^{{commit}}"],
        capture_output=True,
        check=False,
        timeout=5,
    )
    if present.returncode != 0:
        return
    proc = subprocess.run(
        [git_bin, "-C", str(ROOT_DIR), "merge-base", "--is-ancestor", git_commit, "HEAD"],
        capture_output=True,
        check=False,
        timeout=5,
    )
    assert proc.returncode == 0, f"Certified git_commit {git_commit} is not an ancestor of HEAD"


def test_formal_math_certificate_provenance_and_source_freshness() -> None:
    assert CERT_PATH.is_file(), f"Missing formal math certificate at {CERT_PATH}"
    cert = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    git_commit = cert.get("git_commit")
    assert isinstance(git_commit, str)
    assert _SHA_HEX_RE.fullmatch(git_commit), f"Invalid git_commit: {git_commit!r}"
    source_hashes = cert.get("source_sha256")
    assert isinstance(source_hashes, dict)
    assert set(source_hashes) >= REQUIRED_VERIFIED_SOURCES
    for rel, expected_sha in source_hashes.items():
        assert isinstance(expected_sha, str)
        assert _SHA256_HEX_RE.fullmatch(expected_sha)
        src_path = ROOT_DIR / rel
        assert src_path.is_file(), f"Certified source file missing: {rel}"
        actual_sha = hashlib.sha256(src_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert actual_sha == expected_sha, (
            f"Stale formal math certificate: {rel} changed ({actual_sha[:12]} != {expected_sha[:12]}). "
            "Re-run tools/verify_math_formal.py."
        )
    _check_git_commit_ancestry(git_commit)


def test_git_commit_ancestry_guard_handles_absent_object_in_shallow_clone() -> None:
    # A missing commit object (as in fetch-depth: 1 shallow clones or post-squash main) must not fail the ancestry guard.
    _check_git_commit_ancestry("0" * 40)


def test_formal_math_tool_has_no_prohibited_static_imports() -> None:
    targets = [TOOLS_DIR / "verify_math_formal.py", *sorted((TOOLS_DIR / "formal_checks").glob("*.py"))]
    assert len(targets) >= 5
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        bad = _iter_imported_roots(tree) & PROHIBITED_IMPORTS
        assert not bad, f"{path.name} has prohibited static import(s): {sorted(bad)}"
