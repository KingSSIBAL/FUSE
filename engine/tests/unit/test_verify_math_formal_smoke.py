"""Pure-stdlib smoke tests for the 4-pillar formal math verification certificate and tool."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterable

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


def _run_git(git_bin: str, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([git_bin, "-C", str(ROOT_DIR), *args], capture_output=True, check=False, timeout=5)


def _check_git_commit_ancestry(git_commit: str, source_paths: Iterable[str] = ()) -> None:
    git_bin = shutil.which("git")
    if git_bin is None or not (ROOT_DIR / ".git").exists():
        return
    # Shallow CI clones (fetch-depth: 1) and post-squash-merge checkouts lack pre-squash commit objects;
    # the cryptographic source_sha256 digests above already enforce byte-for-byte freshness.
    if _run_git(git_bin, "cat-file", "-e", f"{git_commit}^{{commit}}").returncode != 0:
        return
    proc = _run_git(git_bin, "merge-base", "--is-ancestor", git_commit, "HEAD")
    if proc.returncode == 0:
        return
    # When a pre-squash commit still lives in local .git/objects after GitHub squash-merge, accept it only
    # if it shares repository history with HEAD and every certified source file is byte-identical to HEAD.
    paths = sorted(source_paths)
    if (
        paths
        and _run_git(git_bin, "merge-base", git_commit, "HEAD").returncode == 0
        and _run_git(git_bin, "diff", "--quiet", git_commit, "HEAD", "--", *paths).returncode == 0
    ):
        return
    assert proc.returncode == 0, f"Certified git_commit {git_commit} is not an ancestor of HEAD"


def test_formal_math_certificate_provenance_and_source_freshness() -> None:
    assert CERT_PATH.is_file(), f"Missing formal math certificate at {CERT_PATH}"
    cert = json.loads(CERT_PATH.read_text(encoding="utf-8"))
    git_commit = cert.get("git_commit")
    assert isinstance(git_commit, str)
    assert _SHA_HEX_RE.fullmatch(git_commit), f"Invalid git_commit: {git_commit!r}"
    source_hashes = cert.get("source_sha256")
    assert isinstance(source_hashes, dict)
    formal_check_rels = {
        p.relative_to(ROOT_DIR).as_posix() for p in sorted((TOOLS_DIR / "formal_checks").glob("*.py")) if p.is_file()
    }
    assert formal_check_rels
    assert set(source_hashes) >= (REQUIRED_VERIFIED_SOURCES | formal_check_rels)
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
    _check_git_commit_ancestry(git_commit, source_hashes)


def test_git_commit_ancestry_guard_handles_absent_object_in_shallow_clone() -> None:
    # A missing commit object (as in fetch-depth: 1 shallow clones or post-squash main) must not fail the ancestry guard.
    _check_git_commit_ancestry("0" * 40)


def test_git_commit_ancestry_guard_accepts_squash_merge_and_rejects_divergent_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_git(diff_rc: int, base_rc: int = 0) -> object:
        def _run(_git_bin: str, *args: str) -> subprocess.CompletedProcess[bytes]:
            rc = 0
            if args[:2] == ("merge-base", "--is-ancestor"):
                rc = 1
            elif args[:1] == ("merge-base",):
                rc = base_rc
            elif args[:1] == ("diff",):
                rc = diff_rc
            return subprocess.CompletedProcess(["git", *args], rc, b"", b"")

        return _run

    monkeypatch.setattr("shutil.which", lambda _name: "git")
    monkeypatch.setattr(f"{__name__}._run_git", _fake_git(diff_rc=0))
    _check_git_commit_ancestry("a" * 40, ["engine/src/a.py"])

    monkeypatch.setattr(f"{__name__}._run_git", _fake_git(diff_rc=1))
    with pytest.raises(AssertionError, match="not an ancestor"):
        _check_git_commit_ancestry("a" * 40, ["engine/src/a.py"])

    monkeypatch.setattr(f"{__name__}._run_git", _fake_git(diff_rc=0, base_rc=1))
    with pytest.raises(AssertionError, match="not an ancestor"):
        _check_git_commit_ancestry("a" * 40, ["engine/src/a.py"])


def test_formal_math_tool_has_no_prohibited_static_imports() -> None:
    targets = [TOOLS_DIR / "verify_math_formal.py", *sorted((TOOLS_DIR / "formal_checks").glob("*.py"))]
    assert len(targets) >= 5
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        bad = _iter_imported_roots(tree) & PROHIBITED_IMPORTS
        assert not bad, f"{path.name} has prohibited static import(s): {sorted(bad)}"


def test_monte_carlo_artifact_has_valid_provenance_and_source_hashes() -> None:
    mc_path = ROOT_DIR / "docs" / "perf" / "math_mc_10k.json"
    assert mc_path.is_file(), f"Missing Monte Carlo artifact at {mc_path}"
    mc = json.loads(mc_path.read_text(encoding="utf-8"))
    assert mc["schema_version"] == 1
    assert mc["all_passed"] is True
    assert mc["replications"] == 10_000
    assert len(mc["suites"]) == 7

    git_commit = mc.get("git_commit")
    assert isinstance(git_commit, str)
    assert _SHA_HEX_RE.fullmatch(git_commit), f"Invalid MC git_commit: {git_commit!r}"

    source_hashes = mc.get("source_sha256")
    assert isinstance(source_hashes, dict)
    assert "tools/verify_math_mc.py" in source_hashes
    assert len(source_hashes) >= 10
    for rel, expected_sha in source_hashes.items():
        assert isinstance(expected_sha, str)
        assert _SHA256_HEX_RE.fullmatch(expected_sha)
        src_path = ROOT_DIR / rel
        assert src_path.is_file(), f"Certified MC source file missing: {rel}"
        actual_sha = hashlib.sha256(src_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert actual_sha == expected_sha, f"Stale MC artifact for {rel}: {actual_sha[:12]} != {expected_sha[:12]}"
    _check_git_commit_ancestry(git_commit, source_hashes)
