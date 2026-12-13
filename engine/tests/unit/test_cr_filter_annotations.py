"""Unit tests for tools/cr_filter_annotations.py PEP-563 & TYPE_CHECKING Cosmic Ray filter."""

from __future__ import annotations

import importlib.util
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any


def _load_filter_module() -> Any:
    mod_path = Path(__file__).resolve().parents[3] / "tools" / "cr_filter_annotations.py"
    spec = importlib.util.spec_from_file_location("cr_filter_annotations", mod_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _init_cr_db(tmp_path: Path, mod_file: Path) -> Path:
    cfg = tmp_path / f"{mod_file.stem}.toml"
    db = tmp_path / f"{mod_file.stem}.sqlite"
    cfg.write_text(
        f'[cosmic-ray]\nmodule-path = "{mod_file.as_posix()}"\ntimeout = 10.0\nexcluded-modules = []\ntest-command = "echo ok"\n[cosmic-ray.distributor]\nname = "local"\n',
        encoding="utf-8",
    )
    cr_exe = Path(sys.executable).with_name("cosmic-ray.exe")
    cmd = [str(cr_exe) if cr_exe.is_file() else "cosmic-ray", "init", str(cfg), str(db)]
    subprocess.run(cmd, check=True, capture_output=True)
    return db


def _remaining_rows(db: Path) -> list[tuple[int, int, int, int, str]]:
    with closing(sqlite3.connect(db)) as con:
        return [
            (int(r[0]), int(r[1]), int(r[2]), int(r[3]), str(r[4]))
            for r in con.execute(
                "SELECT start_pos_row, start_pos_col, end_pos_row, end_pos_col, operator_name FROM mutation_specs ORDER BY start_pos_row, start_pos_col"
            ).fetchall()
        ]


def test_cr_filter_excludes_only_pep563_annotations_and_type_checking_body(tmp_path: Path) -> None:
    """Verify PEP-563 annotation & TYPE_CHECKING body mutants are deleted while runtime expressions and non-PEP-563 annotations stay."""
    # Arrange
    cr_filter = _load_filter_module()
    pep563_src = (
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    X = 1 + 2\n"
        "def fn(a: int | None = 1 + 2, tag: str = 'é') -> list[str] | None:\n"
        "    y: dict[str, int | str] = {'k': 3 + 4}\n"
        "    return None if a is None else [tag, str(y['k'])]\n"
    )
    pep563_mod = tmp_path / "pep563_mod.py"
    pep563_mod.write_text(pep563_src, encoding="utf-8")
    db_pep = _init_cr_db(tmp_path, pep563_mod)

    no_pep563_src = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    Y = 1 + 2\ndef g(a: int | None) -> int | None:\n    return a\n"
    no_pep_mod = tmp_path / "no_pep563_mod.py"
    no_pep_mod.write_text(no_pep563_src, encoding="utf-8")
    db_no_pep = _init_cr_db(tmp_path, no_pep_mod)

    # Act
    removed_pep = cr_filter.filter_session_db(db_pep)
    kept_pep = _remaining_rows(db_pep)
    removed_no_pep = cr_filter.filter_session_db(db_no_pep)
    kept_no_pep = _remaining_rows(db_no_pep)

    # Assert: PEP-563 module removes TYPE_CHECKING body (line 4), arg/return annotations (line 5 cols 10..20, 49..65), AnnAssign annotation (line 6 cols 7..27)
    assert removed_pep > 0
    assert all(row != 4 for row, *_ in kept_pep)
    assert not any(row == 5 and (10 <= sc < 20 or 49 <= sc < 65) for row, sc, *_ in kept_pep)
    assert not any(row == 6 and 7 <= sc < 27 for row, sc, *_ in kept_pep)
    # Runtime default `= 1 + 2` (line 5 col 23..28), AnnAssign value `3 + 4` (line 6 col 36..41), return body (line 7), and `if TYPE_CHECKING:` test (line 3) MUST remain
    assert any(row == 3 for row, *_ in kept_pep)
    assert any(row == 5 and 23 <= sc <= 28 for row, sc, *_ in kept_pep)
    assert any(row == 6 and 36 <= sc <= 41 for row, sc, *_ in kept_pep)
    assert any(row == 7 for row, *_ in kept_pep)

    # Without `from __future__ import annotations`, TYPE_CHECKING body (line 3) is removed but runtime-evaluated annotations on line 4 MUST remain
    assert removed_no_pep > 0
    assert all(row != 3 for row, *_ in kept_no_pep)
    assert any(row == 4 for row, *_ in kept_no_pep)

    # CLI entrypoints & missing-file fail-safe
    assert cr_filter.collect_unevaluated_spans(tmp_path / "does_not_exist.py") == []
    assert cr_filter.main([str(db_pep)]) == 0
    assert cr_filter.main([]) == 2


def _seed_synthetic_db(db_path: Path, rows: list[tuple[str, str, int, int, int, int]]) -> None:
    with closing(sqlite3.connect(db_path)) as con:
        con.execute("CREATE TABLE work_items (job_id TEXT PRIMARY KEY)")
        con.execute(
            "CREATE TABLE mutation_specs (job_id TEXT, module_path TEXT, operator_name TEXT, operator_args TEXT, occurrence INTEGER, start_pos_row INTEGER, start_pos_col INTEGER, end_pos_row INTEGER, end_pos_col INTEGER, definition_name TEXT)"
        )
        con.execute(
            "CREATE TABLE work_results (job_id TEXT PRIMARY KEY, worker_outcome TEXT, output TEXT, test_outcome TEXT, diff TEXT)"
        )
        for jid, mp, sr, sc, er, ec in rows:
            con.execute("INSERT INTO work_items (job_id) VALUES (?)", (jid,))
            con.execute(
                "INSERT INTO mutation_specs VALUES (?, ?, 'core/Add', '{}', 0, ?, ?, ?, ?, NULL)",
                (jid, mp, sr, sc, er, ec),
            )
        con.commit()


def _remaining_job_ids(db_path: Path) -> set[str]:
    with closing(sqlite3.connect(db_path)) as con:
        return {str(r[0]) for r in con.execute("SELECT job_id FROM work_items").fetchall()}


def test_parse_unified_diff_hunks_and_pure_deletions() -> None:
    """Verify unified diff parsing handles additions, single-line hunks, pure deletions, and deleted files."""
    # Arrange
    cr_filter = _load_filter_module()
    diff_text = (
        "diff --git a/engine/src/fused_engine/a.py b/engine/src/fused_engine/a.py\n"
        "index 1111111..2222222 100644\n"
        "--- a/engine/src/fused_engine/a.py\n"
        "+++ b/engine/src/fused_engine/a.py\n"
        "@@ -10,0 +11,3 @@ def foo():\n"
        "+x = 1\n"
        "+y = 2\n"
        "+z = 3\n"
        "@@ -20 +23 @@ def bar():\n"
        "-old\n"
        "+new\n"
        "@@ -30,2 +33,0 @@ def baz():\n"
        "-del1\n"
        "-del2\n"
        "diff --git a/engine/src/fused_engine/deleted.py b/engine/src/fused_engine/deleted.py\n"
        "deleted file mode 100644\n"
        "--- a/engine/src/fused_engine/deleted.py\n"
        "+++ /dev/null\n"
        "@@ -1,4 +0,0 @@\n"
        "-gone\n"
        "diff --git a/engine/src/fused_engine/b.py b/engine/src/fused_engine/b.py\n"
        "--- a/engine/src/fused_engine/b.py\n"
        "+++ b/engine/src/fused_engine/b.py\n"
        "@@ -1,2 +1,1 @@\n"
        "-a\n"
        "-b\n"
        "+c\n"
    )

    # Act
    parsed = cr_filter.parse_unified_diff(diff_text)

    # Assert
    assert parsed == {"engine/src/fused_engine/a.py": [(11, 13), (23, 23)], "engine/src/fused_engine/b.py": [(1, 1)]}


def test_filter_session_db_diff_path_variants_and_interval_boundaries(tmp_path: Path) -> None:
    """Verify module_path normalization and closed-interval [start_row, end_row] overlap boundaries."""
    # Arrange
    cr_filter = _load_filter_module()
    target = tmp_path / "engine" / "src" / "fused_engine" / "foo.py"
    target.parent.mkdir(parents=True)
    target.write_text("\n".join(f"x_{i} = {i}" for i in range(1, 12)) + "\n", encoding="utf-8")
    sibling = tmp_path / "engine" / "src" / "fused_engine" / "bar.py"
    sibling.write_text("y = 1\n", encoding="utf-8")

    db = tmp_path / "session.sqlite"
    rows = [
        ("before", "src/fused_engine/foo.py", 4, 0, 4, 5),
        ("after", "src/fused_engine/foo.py", 7, 0, 7, 5),
        ("exact", "src/fused_engine/foo.py", 5, 0, 5, 5),
        ("touch_start", "fused_engine/foo.py", 3, 0, 5, 2),
        ("touch_end", r"src\fused_engine\foo.py", 6, 0, 8, 2),
        ("enclosing", str(target), 3, 0, 8, 2),
        ("other_file", str(sibling), 5, 0, 5, 5),
    ]
    _seed_synthetic_db(db, rows)
    diff_ranges = {"engine/src/fused_engine/foo.py": [(5, 6)]}

    # Act
    removed = cr_filter.filter_session_db(db, diff_ranges=diff_ranges, repo_root=tmp_path)

    # Assert
    assert removed == 3
    assert _remaining_job_ids(db) == {"exact", "touch_start", "touch_end", "enclosing"}


def test_cr_diff_filter_preserves_cr_rate_and_handles_zero_mutants(tmp_path: Path, capsys: Any) -> None:
    """Verify cr-rate reflects only diff mutants and zero-mutant diffs exit 0 cleanly."""
    # Arrange
    cr_filter = _load_filter_module()
    mod = tmp_path / "calc.py"
    mod.write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\ndef sub(a: int, b: int) -> int:\n    return a - b\n",
        encoding="utf-8",
    )
    test_file = tmp_path / "test_calc.py"
    test_file.write_text(
        "from calc import add\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n", encoding="utf-8"
    )

    cfg = tmp_path / "calc.toml"
    db = tmp_path / "calc.sqlite"
    cfg.write_text(
        f'[cosmic-ray]\nmodule-path = "{mod.as_posix()}"\ntimeout = 30.0\nexcluded-modules = []\n'
        f'test-command = "{Path(sys.executable).as_posix()} -m pytest {test_file.as_posix()} -x -q --tb=no -p no:cov"\n'
        '[cosmic-ray.distributor]\nname = "local"\n',
        encoding="utf-8",
    )
    cr_exe = Path(sys.executable).with_name("cosmic-ray.exe")
    cr_cmd = str(cr_exe) if cr_exe.is_file() else "cosmic-ray"
    subprocess.run([cr_cmd, "init", str(cfg), str(db)], check=True, capture_output=True)

    diff_only_add = tmp_path / "only_add.diff"
    diff_only_add.write_text(
        "--- a/calc.py\n+++ b/calc.py\n@@ -2 +2 @@\n-    return a - b\n+    return a + b\n", encoding="utf-8"
    )

    # Act: filter to line 2 (tested `add`), execute, and check cr-rate
    rc_nonzero = cr_filter.main([str(db), "--diff-file", str(diff_only_add), "--repo-root", str(tmp_path)])
    assert rc_nonzero == 0
    assert _remaining_job_ids(db)
    subprocess.run([cr_cmd, "exec", str(cfg), str(db)], check=True, capture_output=True)
    rate_exe = Path(sys.executable).with_name("cr-rate.exe")
    rate_cmd = str(rate_exe) if rate_exe.is_file() else "cr-rate"
    rate_proc = subprocess.run([rate_cmd, "--fail-over", "10", str(db)], check=True, capture_output=True, text=True)

    # Assert: surviving rate is 0.00 (untested `sub` mutants were excluded, not counted as survivors or skipped kills)
    assert rate_proc.stdout.strip() == "0.00"

    # Zero-mutant diff (pure deletion) exits 0 cleanly and cr-rate remains 0.00
    db_zero = tmp_path / "calc_zero.sqlite"
    subprocess.run([cr_cmd, "init", str(cfg), str(db_zero)], check=True, capture_output=True)
    diff_zero = tmp_path / "zero.diff"
    diff_zero.write_text("--- a/calc.py\n+++ b/calc.py\n@@ -2,1 +2,0 @@\n-x = 1\n", encoding="utf-8")
    rc_zero = cr_filter.main([str(db_zero), "--diff-file", str(diff_zero), "--repo-root", str(tmp_path)])
    captured = capsys.readouterr()
    assert rc_zero == 0
    assert "0 remaining" in captured.out
    assert _remaining_job_ids(db_zero) == set()
    rate_zero = subprocess.run(
        [rate_cmd, "--fail-over", "10", str(db_zero)], check=True, capture_output=True, text=True
    )
    assert rate_zero.stdout.strip() == "0.00"


def test_cr_filter_cli_git_ref_and_invalid_inputs(tmp_path: Path) -> None:
    """Verify --diff accepts both a git ref and a diff file path, and rejects missing files or bad refs."""
    # Arrange
    cr_filter = _load_filter_module()
    repo = tmp_path / "repo"
    repo.mkdir()
    mod = repo / "m.py"
    mod.write_text("a = 1 + 2\nb = 3 + 4\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, capture_output=True
    )
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "m.py"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
    mod.write_text("a = 1 + 2\nb = 3 * 4\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "m.py"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "edit line 2"], check=True, capture_output=True)

    db = tmp_path / "git.sqlite"
    _seed_synthetic_db(db, [("line1", "m.py", 1, 0, 1, 9), ("line2", "m.py", 2, 0, 2, 9)])
    db_file_flag = tmp_path / "diff_arg_file.sqlite"
    _seed_synthetic_db(db_file_flag, [("line1", "m.py", 1, 0, 1, 9), ("line2", "m.py", 2, 0, 2, 9)])
    patch = tmp_path / "m.diff"
    patch.write_text("--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-x\n+y\n", encoding="utf-8")

    # Act
    rc = cr_filter.main([str(db), "--diff", "HEAD~1..HEAD", "--repo-root", str(repo)])
    rc_file_flag = cr_filter.main([str(db_file_flag), "--diff", str(patch), "--repo-root", str(repo)])

    # Assert
    assert rc == 0
    assert _remaining_job_ids(db) == {"line2"}
    assert rc_file_flag == 0
    assert _remaining_job_ids(db_file_flag) == {"line1"}
    assert cr_filter.main([str(db), "--diff-file", str(tmp_path / "missing.diff")]) == 2
    assert cr_filter.main([str(db), "--diff", "nonexistent_ref_12345", "--repo-root", str(repo)]) != 0


def test_cr_shard_disjoint_partition_and_deterministic_ordering(tmp_path: Path) -> None:
    """Verify --shard 0/N..(N-1)/N partitions remaining work_items disjointly and deterministically regardless of insertion order."""
    # Arrange
    cr_filter = _load_filter_module()
    rows = [
        ("j_b2", "b.py", 2, 0, 2, 4),
        ("j_a1_b", "a.py", 1, 0, 1, 4),
        ("j_a1_a", "a.py", 1, 0, 1, 4),
        ("j_a2", "a.py", 2, 0, 2, 4),
        ("j_b1", "b.py", 1, 0, 1, 4),
        ("j_c1", "c.py", 1, 0, 1, 4),
        ("j_c2", "c.py", 2, 0, 2, 4),
    ]
    all_ids = {r[0] for r in rows}

    # Act: partition into N=3 shards from original order and reversed insertion order
    shards_fwd: list[set[str]] = []
    shards_rev: list[set[str]] = []
    for k in range(3):
        db_fwd = tmp_path / f"fwd_{k}.sqlite"
        db_rev = tmp_path / f"rev_{k}.sqlite"
        _seed_synthetic_db(db_fwd, rows)
        _seed_synthetic_db(db_rev, list(reversed(rows)))
        assert cr_filter.main([str(db_fwd), "--shard", f"{k}/3"]) == 0
        assert cr_filter.main([str(db_rev), "--shard", f"{k}/3"]) == 0
        shards_fwd.append(_remaining_job_ids(db_fwd))
        shards_rev.append(_remaining_job_ids(db_rev))

    db_single = tmp_path / "single.sqlite"
    _seed_synthetic_db(db_single, rows)
    assert cr_filter.main([str(db_single), "--shard", "0/1"]) == 0

    # Assert: exact disjoint union, balanced sizes (3, 2, 2), and identical across insertion orders
    assert shards_fwd == shards_rev
    assert sorted(len(s) for s in shards_fwd) == [2, 2, 3]
    assert set().union(*shards_fwd) == all_ids
    assert sum(len(s) for s in shards_fwd) == len(all_ids)
    assert _remaining_job_ids(db_single) == all_ids


def test_cr_shard_combined_with_diff_and_invalid_inputs(tmp_path: Path, capsys: Any) -> None:
    """Verify --shard runs after --diff filtering and invalid --shard specs return exit code 2 without modifying DB."""
    # Arrange
    cr_filter = _load_filter_module()
    target = tmp_path / "m.py"
    target.write_text(
        "from __future__ import annotations\nx: int = 1 + 2\ny = 3 + 4\nz = 5 + 6\nw = 7 + 8\n", encoding="utf-8"
    )
    rows = [
        ("ann", str(target), 2, 3, 2, 6),
        ("d1", str(target), 2, 9, 2, 14),
        ("d2", str(target), 3, 4, 3, 9),
        ("d3", str(target), 4, 4, 4, 9),
        ("out_of_diff", str(target), 5, 4, 5, 9),
    ]
    patch = tmp_path / "m.diff"
    patch.write_text("--- a/m.py\n+++ b/m.py\n@@ -2,3 +2,3 @@\n-a\n+b\n", encoding="utf-8")

    # Act: shard the 3 post-annotation/post-diff mutants across 2 shards
    kept: list[set[str]] = []
    for k in range(2):
        db = tmp_path / f"diff_shard_{k}.sqlite"
        _seed_synthetic_db(db, rows)
        assert (
            cr_filter.main([str(db), "--diff-file", str(patch), "--repo-root", str(tmp_path), "--shard", f"{k}/2"]) == 0
        )
        kept.append(_remaining_job_ids(db))

    # Assert: exact 2+1 split over {d1, d2, d3}; annotation and out_of_diff excluded first
    assert kept == [{"d1", "d3"}, {"d2"}]
    assert "[shard 1/2]" in capsys.readouterr().out

    # Invalid --shard values all return exit code 2 and leave DB intact
    db_bad = tmp_path / "bad.sqlite"
    _seed_synthetic_db(db_bad, rows)
    for bad_spec in ("3/3", "-1/2", "0/0", "1/0", "abc", "1/2/3", "", "0/2 ", "\u00b2/3"):
        assert cr_filter.main([str(db_bad), "--shard", bad_spec]) == 2
    assert _remaining_job_ids(db_bad) == {r[0] for r in rows}


def test_cr_filter_prunes_logger_args_and_preserves_keywords_calls_and_non_loggers(tmp_path: Path) -> None:
    """Verify real Cosmic Ray mutants in pure logger positional args are pruned while extra=, calls, and non-loggers stay."""
    # Arrange
    cr_filter = _load_filter_module()
    src = (
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        "_log = logging.getLogger('sub')\n"
        "def compute(v: int) -> int:\n"
        "    return v * 2\n"
        "class Box:\n"
        "    def __init__(self, logger_obj: logging.Logger) -> None:\n"
        "        self.logger = logger_obj\n"
        "    def run(self, a: int, b: int, flag: bool, client: logging.Logger) -> int:\n"
        "        logger.debug('d %s %s', 1 + 2, not flag)\n"
        "        _log.info('i %s', a + 3, extra={'k': 4 + 5}, stacklevel=1 + 1)\n"
        "        self.logger.warning(f'res={compute(a > 0)} count={b + 1}')\n"
        "        logging.getLogger(__name__).error('err %s', compute(b + 2), exc_info=True)\n"
        "        logger.exception('walrus %s', (w := a + 4))\n"
        "        logger.info('guard %s', compute(a + 5) if a > 0 else 0)\n"
        "        client.info('client %s', 6 + 7)\n"
        "        status_ok = client.error('status %s', b > 0)\n"
        "        return w + (1 if status_ok else 0)\n"
    )
    mod = tmp_path / "log_mod.py"
    mod.write_text(src, encoding="utf-8")
    db = _init_cr_db(tmp_path, mod)
    before_rows = _remaining_rows(db)

    # Act
    removed = cr_filter.filter_session_db(db)
    kept = _remaining_rows(db)

    # Assert: pure positional args on logger.debug/info/warning/error/exception are pruned (lines 10, 11 args, 12 `b + 1`)
    assert removed > 0
    assert len(kept) < len(before_rows)
    assert all(row != 10 for row, *_ in kept)
    # Line 11: positional `a + 3` (cols 26..31) pruned; `extra={'k': 4 + 5}` (44..49) & `stacklevel=1 + 1` (63..68) kept
    assert not any(row == 11 and sc < 33 for row, sc, *_ in kept)
    assert any(row == 11 and 33 <= sc < 52 for row, sc, *_ in kept)
    assert any(row == 11 and sc >= 52 for row, sc, *_ in kept)
    # Line 12: f-string call `compute(a > 0)` (cols 35..49) kept; non-call interpolation `b + 1` (cols 58..63) pruned
    assert any(row == 12 and 35 <= sc <= 49 for row, sc, *_ in kept)
    assert not any(row == 12 and sc >= 58 for row, sc, *_ in kept)
    # Line 13: `compute(b + 2)` (cols 52..66) & `exc_info=True` (cols >= 68) kept; line 14: walrus kept; line 15: `a > 0` guard (cols >= 50) kept
    assert any(row == 13 and 52 <= sc <= 66 for row, sc, *_ in kept)
    assert any(row == 13 and sc >= 68 for row, sc, *_ in kept)
    assert any(row == 14 for row, *_ in kept)
    assert any(row == 15 and sc >= 50 for row, sc, *_ in kept)
    # Lines 16-17: non-logger receivers (`client.info`, `client.error`) never pruned
    assert any(row == 16 for row, *_ in kept)
    assert any(row == 17 for row, *_ in kept)


def test_cr_filter_preserves_short_circuit_comprehension_yield_and_utf8_logger(tmp_path: Path) -> None:
    """Verify chained Compare, BoolOp, comprehension filter around Call, and yield stay while UTF-8 logger args prune."""
    # Arrange
    cr_filter = _load_filter_module()
    src = (
        "import logging\n"
        "from collections.abc import Iterator\n"
        "logger = logging.getLogger(__name__)\n"
        "def compute(v: int) -> int:\n"
        "    return v * 2\n"
        "def gen(a: int, b: int, xs: list[int]) -> Iterator[int]:\n"
        "    logger.info('chain %s', (a + 1) < 10 < compute(b))\n"
        "    logger.info('bool %s', (a > 0) and compute(b))\n"
        "    logger.info('comp %s', [compute(i) for i in xs if i > 0])\n"
        "    logger.info('utf8 é=%s', a + 1)\n"
        "    logger.info('yield %s', (yield a + 1))\n"
    )
    mod = tmp_path / "log_sc_mod.py"
    mod.write_text(src, encoding="utf-8")
    db = _init_cr_db(tmp_path, mod)

    # Act
    removed = cr_filter.filter_session_db(db)
    kept = _remaining_rows(db)

    # Assert: line 10 UTF-8 pure arg pruned; lines 7-9 short-circuit/comprehension guards and line 11 yield preserved
    assert removed > 0
    assert all(row != 10 for row, *_ in kept)
    assert any(row == 7 and sc < 45 for row, sc, *_ in kept)
    assert any(row == 8 and sc < 40 for row, sc, *_ in kept)
    assert any(row == 9 and sc >= 55 for row, sc, *_ in kept)
    assert any(row == 11 for row, *_ in kept)


def test_cr_filter_repr_preserves_behavioral_strings_in_calls_subscripts_match(tmp_path: Path) -> None:
    """Verify __repr__ keeps string literals inside Call, Subscript, Dict, If.test, and match patterns."""
    # Arrange
    cr_filter = _load_filter_module()
    src = (
        "class Sample:\n"
        "    def __init__(self, mode: str, data: dict[str, int]) -> None:\n"
        "        self.mode = mode\n"
        "        self.data = data\n"
        "    def lookup(self, k: str) -> int:\n"
        "        return self.data.get(k, 0)\n"
        "    def __repr__(self) -> str:\n"
        "        a = self.lookup('active')\n"
        "        b = self.data['key']\n"
        "        d = {'k': 1}\n"
        "        if hasattr(self, 'secret'):\n"
        "            return f'Sample({a},{b},{d})'\n"
        "        match self.mode:\n"
        "            case 'raw':\n"
        "                return 'Sample(raw)'\n"
        "        return 'Sample(other)'\n"
    )
    mod = tmp_path / "repr_behav.py"
    mod.write_text(src, encoding="utf-8")
    db = tmp_path / "repr_behav.sqlite"
    _seed_synthetic_db(
        db,
        [
            ("call_str", str(mod), 8, 24, 8, 32),
            ("subscript_str", str(mod), 9, 22, 9, 27),
            ("dict_str", str(mod), 10, 13, 10, 16),
            ("if_test_str", str(mod), 11, 25, 11, 33),
            ("match_case_str", str(mod), 14, 17, 14, 22),
            ("repr_fstr", str(mod), 12, 21, 12, 28),
            ("repr_match_ret", str(mod), 15, 23, 15, 36),
            ("repr_fallback_ret", str(mod), 16, 15, 16, 30),
        ],
    )

    # Act
    span_lines = {sp[0][0] for sp in cr_filter.collect_unevaluated_spans(mod)}
    removed = cr_filter.filter_session_db(db)

    # Assert
    assert span_lines == {12, 15, 16}
    assert removed == 3
    assert _remaining_job_ids(db) == {"call_str", "subscript_str", "dict_str", "if_test_str", "match_case_str"}


def test_cr_filter_prunes_repr_string_literals_and_works_with_or_without_pep563(tmp_path: Path) -> None:
    """Verify __repr__ string literals are pruned regardless of PEP-563 while behavioral __repr__ logic stays."""
    # Arrange
    cr_filter = _load_filter_module()
    body = (
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        "class Item:\n"
        "    def __init__(self, x: int, mode: str) -> None:\n"
        "        self.x = x\n"
        "        self.mode = mode\n"
        "    def compute(self, n: int) -> int:\n"
        "        return self.x + n\n"
        "    def __repr__(self) -> str:\n"
        "        val = self.compute(1 + 2)\n"
        "        if self.mode == 'raw':\n"
        "            return 'Item(raw)'\n"
        "        if self.x > 0:\n"
        "            return f'Item(x={self.x}, val={val})'\n"
        "        return 'Item(empty)'\n"
        "def helper() -> str:\n"
        "    logger.info('helper %s', 1 + 2)\n"
        "    return 'outside'\n"
    )
    for use_pep563 in (False, True):
        prefix = "from __future__ import annotations\n" if use_pep563 else ""
        offset = 1 if use_pep563 else 0
        mod = tmp_path / f"repr_{'pep' if use_pep563 else 'plain'}.py"
        mod.write_text(prefix + body, encoding="utf-8")

        # Act: collect spans directly and run real Cosmic Ray init + filter
        spans = cr_filter.collect_unevaluated_spans(mod)
        db = _init_cr_db(tmp_path, mod)
        removed = cr_filter.filter_session_db(db)
        kept = _remaining_rows(db)

        # Assert: string literals on lines 12, 14 (f-string chunks), 15 (+offset) are in spans; compare 'raw', behavioral lines 10/11/13, and 'outside' line 18 are NOT
        span_lines = {sp[0][0] for sp in spans}
        assert {12 + offset, 14 + offset, 15 + offset, 17 + offset}.issubset(span_lines)
        assert not ({10 + offset, 11 + offset, 13 + offset, 18 + offset} & span_lines)
        assert removed > 0
        # Real CR mutants inside __repr__ behavioral lines (10, 11, 13) and helper return (18) remain intact, while logger arg (17) is pruned
        assert any(row == 10 + offset for row, *_ in kept)
        assert any(row == 11 + offset for row, *_ in kept)
        assert any(row == 13 + offset for row, *_ in kept)
        assert not any(row == 17 + offset for row, *_ in kept)

        # Synthetic mutant spans verify string-literal mutant pruning inside __repr__ vs preservation outside __repr__
        synth_db = tmp_path / f"synth_{'pep' if use_pep563 else 'plain'}.sqlite"
        _seed_synthetic_db(
            synth_db,
            [
                ("repr_lit", str(mod), 12 + offset, 19, 12 + offset, 30),
                ("repr_fstr_chunk", str(mod), 14 + offset, 21, 14 + offset, 28),
                ("repr_compare_str", str(mod), 11 + offset, 24, 11 + offset, 29),
                ("outside_str", str(mod), 18 + offset, 11, 18 + offset, 20),
            ],
        )
        assert cr_filter.filter_session_db(synth_db) == 2
        assert _remaining_job_ids(synth_db) == {"repr_compare_str", "outside_str"}
