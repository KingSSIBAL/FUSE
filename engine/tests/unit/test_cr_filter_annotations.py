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
    cfg.write_text(f'[cosmic-ray]\nmodule-path = "{mod_file.as_posix()}"\ntimeout = 10.0\nexcluded-modules = []\ntest-command = "echo ok"\n[cosmic-ray.distributor]\nname = "local"\n', encoding="utf-8")
    cr_exe = Path(sys.executable).with_name("cosmic-ray.exe")
    cmd = [str(cr_exe) if cr_exe.is_file() else "cosmic-ray", "init", str(cfg), str(db)]
    subprocess.run(cmd, check=True, capture_output=True)
    return db


def _remaining_rows(db: Path) -> list[tuple[int, int, int, int, str]]:
    with closing(sqlite3.connect(db)) as con:
        return [
            (int(r[0]), int(r[1]), int(r[2]), int(r[3]), str(r[4])) for r in con.execute("SELECT start_pos_row, start_pos_col, end_pos_row, end_pos_col, operator_name FROM mutation_specs ORDER BY start_pos_row, start_pos_col").fetchall()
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
