"""Unit tests for Splink Layer slt.js HTML rendering, nonce/CSP security, waterfall charts, and wide pair scoring."""

from __future__ import annotations

import datetime
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest
import splink.comparison_library as cl
from splink import SettingsCreator
from splink.internals import labelling_tool as _slt

from fused_engine.splink_layer import _compat, predict, slt_scoring, training

from .conftest import extract_script_bodies

if TYPE_CHECKING:
    import duckdb

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _cmp(col: str = "name", *, m: float | None = None, u: float | None = None) -> dict[str, Any]:
    ex: dict[str, Any] = {"sql_condition": f'"{col}_l" = "{col}_r"'}
    el: dict[str, Any] = {"sql_condition": "ELSE"}
    if m is not None and u is not None:
        ex.update(m_probability=m, u_probability=u, fix_m_probability=True, fix_u_probability=True)
        el.update(m_probability=u, u_probability=m, fix_m_probability=True, fix_u_probability=True)
    nl = {"sql_condition": f'"{col}_l" IS NULL OR "{col}_r" IS NULL', "is_null_level": True}
    return {"output_column_name": col, "comparison_levels": [nl, ex, el]}


def test_slt_rendering_nonce_vendored_assets_and_waterfall(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify slt.js renders from vendored assets without slt.read_resource, escapes nonces, and normalizes Okabe-Ito colors."""
    # Arrange
    monkeypatch.setenv("FUSE_RESOURCES_DIR", str(_REPO_ROOT / "resources"))

    def _forbidden_read_resource(_path: str) -> str:
        raise FileNotFoundError("splink.internals.labelling_tool.read_resource must not be called")

    monkeypatch.setattr(_slt, "read_resource", _forbidden_read_resource)
    settings_dict = SettingsCreator(link_type="dedupe_only", comparisons=[cl.ExactMatch("fn")]).create_settings_dict(
        "duckdb"
    )
    rec = {
        "unique_id_l": "1",
        "unique_id_r": "2",
        "fn_l": "Alice",
        "fn_r": "Alicia",
        "cluster_l": "120",
        "cluster_r": "107",
        "secret_truth_l": "T1",
        "secret_truth_r": "T2",
        "match_weight": 3.5,
        "match_probability": 0.91,
    }
    upper_rec = {
        "unique_id_l": "1",
        "unique_id_r": "2",
        "FN_l": "Alice",
        "FN_r": "Alicia",
        "match_weight": 3.5,
        "match_probability": 0.91,
    }

    ml: Any = MagicMock()
    ml._settings_obj._retain_matching_columns = False
    ml._settings_obj._retain_intermediate_calculation_columns = False
    ml.inference.score_pair.return_value = MagicMock(as_record_list=lambda: [{"unique_id_l": "1", "unique_id_r": "2"}])
    wf_layer = [
        {
            "mark": {"type": "bar"},
            "encoding": {"color": {"condition": {"value": "red", "test": "x<0"}, "value": "green"}},
        }
    ]
    ml.visualisations.waterfall_chart.return_value = MagicMock(
        chart_dict={"params": [{"name": "record_number", "value": 0, "bind": {"input": "range"}}], "layer": wf_layer}
    )

    # Act
    html = slt_scoring.render_labelling_tool_html(
        [rec], settings_dict, nonce='nonce"test<1>', show_predictions=False, hidden_columns=["secret_truth"]
    )
    empty_html = slt_scoring.render_labelling_tool_html([], settings_dict, nonce="empty_nonce", show_predictions=False)
    upper_html = slt_scoring.render_labelling_tool_html(
        [upper_rec], settings_dict, nonce="upper_nonce", show_predictions=False
    )
    wf = slt_scoring.score_pair_waterfall(ml, {"unique_id": "1"}, {"unique_id": "2"})
    nm = training.normalize_splink_chart_spec(
        {"mark": {"type": "bar", "color": "green"}, "encoding": {"color": {"scale": {"range": ["red", "green"]}}}}
    )
    sw = slt_scoring.score_pairs_wide(
        ephemeral_duckdb_con,
        {"link_type": "dedupe_only", "unique_id_column_name": "id", "comparisons": [_cmp("fn")]},
        tmp_path / "sw",
        [({"id": "1", "fn": "A"}, {"id": "2", "fn": "B"})],
    )

    # Assert
    assert "<!doctype html>" in html.lower()
    assert all(
        tok in html
        for tok in (
            "slt-blind-banner",
            "scores-hidden",
            "FUSE.decision",
            "event.source !== window.parent",
            "data.nonce !== window.FUSE_NONCE",
        )
    )
    assert 'nonce\\"test<1>' in html or "nonce&quot;test&lt;1&gt;" in html
    assert not re.search(r"<script[^>]*>>", html, flags=re.I)
    assert all(leak not in html for leak in ("cluster_l", "cluster_r", "secret_truth_l", "secret_truth_r"))
    assert '"unique_id_r": "1"' in empty_html or '"unique_id_r":"1"' in empty_html
    assert 'FUSE_VISIBLE_COLUMNS = ["FN"]' in upper_html
    assert _compat.labelling_template_fragments(view_in_jupyter=False, show_splink_predictions_in_interface=False) == {
        "prediction_control": "",
        "labels_textarea": "",
        "prediction_inspector": "",
        "labels_inspector": "",
    }
    assert "bind" not in wf["params"][0]
    assert wf["layer"][0]["encoding"]["color"]["condition"]["value"] == "#D55E00"
    assert wf["layer"][0]["encoding"]["color"]["value"] == "#0072B2"
    assert nm["mark"]["color"] == "#0072B2"
    assert nm["encoding"]["color"]["scale"]["range"] == ["#D55E00", "#0072B2"]
    assert [(r["id_l"], r["id_r"]) for r in sw] == [("1", "2")]


def test_score_pair_waterfall_cleans_up_compare_two_records_tables(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify SLT-SCORE-PAIR-COMPARE-TABLE-LEAK: score_pair_waterfall cleans up __splink__compare_two_records_% tables."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE df_wf_leak (unique_id INT, fn VARCHAR); INSERT INTO df_wf_leak VALUES (1, 'Alice');")
    linker = predict.create_splink_linker(
        con, "df_wf_leak", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )

    # Act
    wf = slt_scoring.score_pair_waterfall(linker, {"unique_id": 1, "fn": "Alice"}, {"unique_id": 2, "fn": "Bob"})
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__compare_two_records_%'"
        ).fetchall()
    ]

    # Assert
    assert isinstance(wf, dict)
    assert leaked == []


def test_wide_linker_dummy_path_drops_input_table_views(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify SLT-WIDE-LINKER-DANGLING-INPUT-VIEW-LEAK: no __splink__input_table_% or compare tables remain."""
    # Arrange
    con = ephemeral_duckdb_con
    cfg: dict[str, Any] = {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}

    # Act
    with slt_scoring._wide_linker(con, cfg, tmp_path / "wl", ["unique_id", "fn"]):
        pass
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__input_table_%' OR table_name LIKE '__splink__compare_two_records_%' OR table_name LIKE '_fuse_dummy_wide_%'"
        ).fetchall()
    ]

    # Assert
    assert leaked == []
    con.execute("DESCRIBE")


def test_score_pairs_wide_input_tables_cleans_up_compare_two_records_tables(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify SLT-SCORE-PAIR-WIDE-TABLE-LEAK-ON-INPUT-TABLES: _wide_linker cleans up __splink__compare_two_records_% tables when custom input_tables are supplied."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tbl_custom_l (unique_id INT, fn VARCHAR); INSERT INTO tbl_custom_l VALUES (1, 'Alice');")
    cfg: dict[str, Any] = {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}

    # Act
    res = slt_scoring.score_pairs_wide(
        con,
        cfg,
        tmp_path / "sw_leak",
        [({"unique_id": 1, "fn": "Alice"}, {"unique_id": 2, "fn": "Alicia"})],
        input_tables={"tbl_custom_l": "tbl_custom_l"},
    )
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__compare_two_records_%' OR table_name LIKE '__splink__input_table_%'"
        ).fetchall()
    ]
    wf = slt_scoring.score_pair_waterfall_from_settings(
        con,
        cfg,
        tmp_path / "wf_leak",
        {"unique_id": 1, "fn": "Alice"},
        {"unique_id": 2, "fn": "Alicia"},
        input_tables={"tbl_custom_l": "tbl_custom_l"},
    )
    leaked_wf = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__compare_two_records_%' OR table_name LIKE '__splink__input_table_%'"
        ).fetchall()
    ]

    # Assert
    assert len(res) == 1
    assert leaked == []
    assert isinstance(wf, dict)
    assert leaked_wf == []
    assert con.execute("SELECT COUNT(*) FROM tbl_custom_l").fetchone() == (1,)


def test_slt_bridge_custom_unique_id_and_source_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _slt_bridge_js resolves custom uc/sc columns and attaches canonical unique_id/source_dataset keys on emitted labels."""
    # Arrange
    monkeypatch.setenv("FUSE_RESOURCES_DIR", str(_REPO_ROOT / "resources"))
    cfg = SettingsCreator(
        link_type="dedupe_only",
        unique_id_column_name="person_id",
        source_dataset_column_name="src_col",
        comparisons=[cl.ExactMatch("fn")],
    ).create_settings_dict("duckdb")
    recs = [
        {
            "person_id_l": "10",
            "person_id_r": "20",
            "src_col_l": "s1",
            "src_col_r": "s2",
            "fn_l": "Alice",
            "fn_r": "Alicia",
            "match_weight": 2.0,
            "match_probability": 0.8,
        }
    ]

    # Act
    rendered = slt_scoring.render_labelling_tool_html(
        recs, cfg, nonce="nonce_custom_id_1234567890", show_predictions=False
    )

    # Assert
    for tok in (
        'FUSE_UID_COL = "person_id"',
        'FUSE_SRC_COL = "src_col"',
        'row[FUSE_UID_COL + "_" + side]',
        "unique_id_l: rowUid(r",
        "d[FUSE_UID_COL]",
    ):
        assert tok in rendered


def test_score_pairs_wide_link_only_clears_new_record_source_dataset(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify score_pairs_wide overrides Splink's 'new_record' placeholder with provided source_dataset or None."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE sw_left (unique_id INT, fn VARCHAR); INSERT INTO sw_left VALUES (1, 'Alice'); CREATE TABLE sw_right (unique_id INT, fn VARCHAR); INSERT INTO sw_right VALUES (2, 'Alice');"
    )
    cfg: dict[str, Any] = {"link_type": "link_only", "comparisons": [cl.ExactMatch("fn")]}

    # Act
    no_src = slt_scoring.score_pairs_wide(
        con,
        cfg,
        tmp_path / "sw_no_src",
        [({"unique_id": 1, "fn": "Alice"}, {"unique_id": 2, "fn": "Alice"})],
        input_tables={"sw_left": "sw_left", "sw_right": "sw_right"},
    )
    with_src = slt_scoring.score_pairs_wide(
        con,
        cfg,
        tmp_path / "sw_with_src",
        [
            (
                {"unique_id": 1, "fn": "Alice", "source_dataset": "sw_left"},
                {"unique_id": 2, "fn": "Alice", "source_dataset": "sw_right"},
            )
        ],
        input_tables={"sw_left": "sw_left", "sw_right": "sw_right"},
    )

    # Assert
    assert no_src[0]["source_dataset_l"] is None
    assert no_src[0]["source_dataset_r"] is None
    assert with_src[0]["source_dataset_l"] == "sw_left"
    assert with_src[0]["source_dataset_r"] == "sw_right"


def test_asymmetric_date_timestamp_and_fixed_array_wide_and_waterfall(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify typed DATE/TIMESTAMP/FLOAT[N] comparisons work across asymmetric, all-None, and dummy-linker pairs without SQLNULL crashes."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE asym_dt_l (unique_id INT, fn VARCHAR, dob DATE, vec FLOAT[3]); "
        "INSERT INTO asym_dt_l VALUES (1, 'Alice', DATE '1990-01-01', [1.0, 0.0, 0.0]); "
        "CREATE TABLE asym_dt_r (unique_id INT, fn VARCHAR, ts TIMESTAMP); "
        "INSERT INTO asym_dt_r VALUES (2, 'Alice', TIMESTAMP '2020-01-01 12:00:00');"
    )
    cfg: dict[str, Any] = {
        "link_type": "link_only",
        "comparisons": [
            cl.ExactMatch("fn"),
            cl.DateOfBirthComparison("dob", input_is_string=False),
            cl.AbsoluteTimeDifferenceAtThresholds("ts", input_is_string=False, thresholds=[1], metrics=["day"]),
            cl.CosineSimilarityAtThresholds("vec", [0.8]),
        ],
    }
    rec_l = {
        "unique_id": 1,
        "fn": "Alice",
        "dob": datetime.date(1990, 1, 1),
        "vec": [1.0, 0.0, 0.0],
        "source_dataset": "asym_dt_l",
    }
    rec_r = {
        "unique_id": 2,
        "fn": "Alice",
        "ts": datetime.datetime.fromisoformat("2020-01-01T12:00:00"),
        "source_dataset": "asym_dt_r",
    }
    rec_none_l = {"unique_id": 3, "fn": "Alice", "dob": None, "ts": None, "vec": None, "source_dataset": "asym_dt_l"}
    rec_none_r = {"unique_id": 4, "fn": "Alice", "dob": None, "ts": None, "vec": None, "source_dataset": "asym_dt_r"}
    it = {"asym_dt_l": "asym_dt_l", "asym_dt_r": "asym_dt_r"}
    cfg_no_vec: dict[str, Any] = {
        "link_type": "dedupe_only",
        "comparisons": [
            cl.ExactMatch("fn"),
            cl.DateOfBirthComparison("dob", input_is_string=False),
            cl.AbsoluteTimeDifferenceAtThresholds("ts", input_is_string=False, thresholds=[1], metrics=["day"]),
        ],
    }

    # Act
    wide = slt_scoring.score_pairs_wide(
        con, cfg, tmp_path / "dt_sw", [(rec_l, rec_r), (rec_none_l, rec_none_r)], input_tables=it
    )
    wf = slt_scoring.score_pair_waterfall_from_settings(con, cfg, tmp_path / "dt_wf", rec_l, rec_r, input_tables=it)
    wide_opp = slt_scoring.score_pairs_wide(
        con,
        cfg_no_vec,
        tmp_path / "dt_opp",
        [
            (
                {"unique_id": 1, "fn": "Alice", "dob": datetime.date(1990, 1, 1)},
                {"unique_id": 2, "fn": "Alice", "ts": datetime.datetime.fromisoformat("2020-01-01T12:00:00")},
            )
        ],
    )
    lnk = predict.create_splink_linker(
        con,
        "asym_dt_l",
        {
            "link_type": "dedupe_only",
            "comparisons": [
                cl.ExactMatch("fn"),
                cl.DateOfBirthComparison("dob", input_is_string=False),
                cl.CosineSimilarityAtThresholds("vec", [0.8]),
            ],
        },
        validate_settings=False,
    )
    try:
        wf_direct = slt_scoring.score_pair_waterfall(
            lnk,
            {"unique_id": 1, "fn": "Alice", "dob": datetime.date(1990, 1, 1), "vec": [1.0, 0.0, 0.0]},
            {"unique_id": 2, "fn": "Alice"},
        )
    finally:
        _compat.drop_sdfs(*(getattr(lnk, "_input_tables_dict", None) or {}).values(), force=True)
        _compat.drop_created_tables(con, lnk)
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_fuse_wide_v_%' OR table_name LIKE '_fuse_dummy_wide_%'"
        ).fetchall()
    ]

    # Assert
    assert len(wide) == 2
    for row in wide:
        assert isinstance(row.get("match_weight"), float)
        assert row.get("gamma_dob") == -1
        assert row.get("gamma_ts") == -1
        assert row.get("gamma_vec") == -1
    assert isinstance(wf, dict)
    assert "layer" in wf or "encoding" in wf
    assert len(wide_opp) == 1
    assert isinstance(wide_opp[0].get("match_weight"), float)
    assert wide_opp[0].get("gamma_dob") == -1
    assert wide_opp[0].get("gamma_ts") == -1
    assert isinstance(wf_direct, dict)
    assert "layer" in wf_direct or "encoding" in wf_direct
    assert leaked == []


def test_multisource_column_type_mismatch_dob_wide_and_waterfall(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify _prepare_wide_multisource_views and _typed_rel widen DATE vs VARCHAR columns for DateOfBirthComparison."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ms_dob_a (unique_id INT, fn VARCHAR, dob DATE); "
        "INSERT INTO ms_dob_a VALUES (1, 'Alice', DATE '1990-01-01'); "
        "CREATE TABLE ms_dob_b (unique_id INT, fn VARCHAR, dob VARCHAR); "
        "INSERT INTO ms_dob_b VALUES (2, 'Alice', '1990-01-01');"
    )
    cfg: dict[str, Any] = {
        "link_type": "link_only",
        "comparisons": [cl.ExactMatch("fn"), cl.DateOfBirthComparison("dob", input_is_string=True)],
    }
    rec_l = {"unique_id": 1, "fn": "Alice", "dob": datetime.date(1990, 1, 1), "source_dataset": "ms_dob_a"}
    rec_r = {"unique_id": 2, "fn": "Alice", "dob": "1990-01-01", "source_dataset": "ms_dob_b"}
    it = {"ms_dob_a": "ms_dob_a", "ms_dob_b": "ms_dob_b"}

    # Act
    wide = slt_scoring.score_pairs_wide(con, cfg, tmp_path / "dob_sw", [(rec_l, rec_r)], input_tables=it)
    wf = slt_scoring.score_pair_waterfall_from_settings(con, cfg, tmp_path / "dob_wf", rec_l, rec_r, input_tables=it)
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_fuse_wide_v_%' OR table_name LIKE '_fuse_dummy_wide_%'"
        ).fetchall()
    ]

    # Assert
    assert len(wide) == 1
    assert isinstance(wide[0].get("match_weight"), float)
    assert wide[0].get("gamma_dob") == 5
    assert isinstance(wf, dict)
    assert "layer" in wf or "encoding" in wf
    assert leaked == []


def test_dummy_linker_fixed_array_cosine_similarity(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify CosineSimilarityAtThresholds works with omitted input_tables (dummy linker) including one-side all-null rows."""
    # Arrange
    con = ephemeral_duckdb_con
    cfg: dict[str, Any] = {
        "link_type": "dedupe_only",
        "comparisons": [cl.ExactMatch("fn"), cl.CosineSimilarityAtThresholds("vec", [0.8])],
    }
    rec_l = {"unique_id": 1, "fn": "Alice", "vec": [1.0, 0.0, 0.0]}
    rec_r = {"unique_id": 2, "fn": "Alice", "vec": [1.0, 0.0, 0.0]}
    rec_null = {"unique_id": 3, "fn": "Alice", "vec": None}

    # Act
    wide_match = slt_scoring.score_pairs_wide(con, cfg, tmp_path / "cos_sw", [(rec_l, rec_r)])
    wide_one_null = slt_scoring.score_pairs_wide(con, cfg, tmp_path / "cos_null", [(rec_l, rec_null)])
    wf = slt_scoring.score_pair_waterfall_from_settings(con, cfg, tmp_path / "cos_wf", rec_l, rec_r)
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_fuse_wide_v_%' OR table_name LIKE '_fuse_dummy_wide_%'"
        ).fetchall()
    ]

    # Assert
    assert len(wide_match) == 1
    assert isinstance(wide_match[0].get("match_weight"), float)
    assert wide_match[0].get("gamma_vec") == 1
    assert len(wide_one_null) == 1
    assert isinstance(wide_one_null[0].get("match_weight"), float)
    assert wide_one_null[0].get("gamma_vec") == -1
    assert isinstance(wf, dict)
    assert "layer" in wf or "encoding" in wf
    assert leaked == []


def test_array_intersect_bigint_not_rounded_to_float(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify ArrayIntersectAtSizes on BIGINT[] preserves 64-bit integer precision without 32-bit float rounding."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE arr_big (unique_id INT, ids BIGINT[]); INSERT INTO arr_big VALUES (1, [100000001, 100000002]), (2, [100000003, 100000004]);"
    )
    cfg: dict[str, Any] = {"link_type": "dedupe_only", "comparisons": [cl.ArrayIntersectAtSizes("ids", [1])]}
    rec_l = {"unique_id": 1, "ids": [100000001, 100000002]}
    rec_r = {"unique_id": 2, "ids": [100000003, 100000004]}

    # Act
    wide_tbl = slt_scoring.score_pairs_wide(
        con, cfg, tmp_path / "arr_tbl", [(rec_l, rec_r)], input_tables={"arr_big": "arr_big"}
    )
    wide_dummy = slt_scoring.score_pairs_wide(con, cfg, tmp_path / "arr_dummy", [(rec_l, rec_r)])

    # Assert
    for res in (wide_tbl, wide_dummy):
        assert len(res) == 1
        assert isinstance(res[0].get("match_weight"), float)
        assert res[0].get("gamma_ids") == 0
        assert list(res[0]["ids_l"]) == [100000001, 100000002]
        assert list(res[0]["ids_r"]) == [100000003, 100000004]


def test_score_pairs_wide_cfg_without_uid_and_case_variant_uc(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify cfg omitting unique_id_col does not overwrite non-first uc with rows[0], and case-variant uc avoids dummy/batch failures."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE sw_nonfirst (fn VARCHAR, cust_code VARCHAR); INSERT INTO sw_nonfirst VALUES ('Alice', 'C1'), ('Bob', 'C2'); CREATE TABLE sw_case (left_pk INT, fn VARCHAR); INSERT INTO sw_case VALUES (1, 'Alice'), (2, 'Alice');"
    )
    fn_comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    cust_settings: dict[str, Any] = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "cust_code",
        "comparisons": [fn_comp],
    }
    case_settings: dict[str, Any] = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "left_pk",
        "comparisons": [fn_comp],
    }
    case_pairs = [
        (
            {"LEFT_PK": 1, "fn": "Alice", "source_dataset": "sw_case"},
            {"LEFT_PK": 2, "fn": "Alice", "source_dataset": "sw_case"},
        )
    ]

    # Act
    cust_res = slt_scoring.score_pairs_wide(
        con,
        cust_settings,
        tmp_path / "cust_sw",
        [
            (
                {"fn": "Alice", "cust_code": "C1", "source_dataset": "left"},
                {"fn": "Bob", "cust_code": "C2", "source_dataset": "left"},
            )
        ],
        input_tables={"left": "sw_nonfirst"},
        cfg={"sources": [{"name": "left"}]},
    )
    with patch.object(slt_scoring, "_score_typed_batch", wraps=slt_scoring._score_typed_batch) as spy_batch:
        case_with_tbl = slt_scoring.score_pairs_wide(
            con, case_settings, tmp_path / "case_tbl", case_pairs, input_tables={"sw_case": "sw_case"}
        )
        case_no_tbl = slt_scoring.score_pairs_wide(con, case_settings, tmp_path / "case_notbl", case_pairs)
    wf_with_tbl = slt_scoring.score_pair_waterfall_from_settings(
        con, case_settings, tmp_path / "wf_tbl", case_pairs[0][0], case_pairs[0][1], input_tables={"sw_case": "sw_case"}
    )
    wf_no_tbl = slt_scoring.score_pair_waterfall_from_settings(
        con, case_settings, tmp_path / "wf_notbl", case_pairs[0][0], case_pairs[0][1]
    )

    # Assert
    assert [(r["cust_code_l"], r["cust_code_r"]) for r in cust_res] == [("C1", "C2")]
    assert [(r["left_pk_l"], r["left_pk_r"]) for r in case_with_tbl] == [(1, 2)]
    assert [(r["left_pk_l"], r["left_pk_r"]) for r in case_no_tbl] == [(1, 2)]
    assert spy_batch.call_count == 2
    assert all(not call.kwargs.get("single") for call in spy_batch.call_args_list)
    assert isinstance(wf_with_tbl, dict)
    assert "layer" in wf_with_tbl
    assert isinstance(wf_no_tbl, dict)
    assert "layer" in wf_no_tbl


def test_wide_linker_normalizes_link_type_and_reconciles_stale_dedupe(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify _wide_linker normalizes link/link_dedupe and reconciles stale dedupe_only with project_cfg."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE wl_a (unique_id INT, age INT); INSERT INTO wl_a VALUES (1, 30); CREATE TABLE wl_b (unique_id INT, age VARCHAR); INSERT INTO wl_b VALUES (2, '30-ish');"
    )
    age_cmp = _cmp("age", m=0.9, u=0.1)
    pair = (
        {"unique_id": 1, "age": 30, "source_dataset": "wl_a"},
        {"unique_id": 2, "age": "30-ish", "source_dataset": "wl_b"},
    )
    tbls = {"wl_a": "wl_a", "wl_b": "wl_b"}

    # Act
    stale_wide = slt_scoring.score_pairs_wide(
        con,
        {"link_type": "dedupe_only", "comparisons": [age_cmp]},
        tmp_path / "stale",
        [pair],
        input_tables=tbls,
        cfg={"link_mode": "link_only"},
    )
    stale_wf = slt_scoring.score_pair_waterfall_from_settings(
        con,
        {"link_type": "dedupe", "comparisons": [age_cmp]},
        tmp_path / "stale_wf",
        pair[0],
        pair[1],
        input_tables=tbls,
        cfg={"link_mode": "link_dedupe"},
    )
    link_wide = slt_scoring.score_pairs_wide(
        con, {"link_type": "link", "comparisons": [age_cmp]}, tmp_path / "link_alias", [pair], input_tables=tbls
    )
    ld_wide = slt_scoring.score_pairs_wide(
        con, {"link_type": "link_dedupe", "comparisons": [age_cmp]}, tmp_path / "ld_alias", [pair], input_tables=tbls
    )

    # Assert
    for res in (stale_wide, link_wide, ld_wide):
        assert res[0]["match_weight"] < 0.0
        assert res[0]["source_dataset_l"] == "wl_a"
        assert res[0]["source_dataset_r"] == "wl_b"
    assert isinstance(stale_wf, dict)
    assert "layer" in stale_wf


def test_score_pairs_wide_case_variant_source_dataset(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify _resolve_wide_uid and score_pairs_wide handle case-variant SOURCE_DATASET keys and source_dataset values."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE cs_l (left_pk INT, fn VARCHAR); INSERT INTO cs_l VALUES (1, 'Alice'); CREATE TABLE cs_r (right_pk VARCHAR, left_pk VARCHAR, fn VARCHAR); INSERT INTO cs_r VALUES ('r1', 'NON_PK', 'Alice');"
    )
    project_cfg: dict[str, Any] = {
        "link_mode": "link_only",
        "sources": [
            {"name": "left_alias", "unique_id_col": "left_pk"},
            {"name": "right_alias", "unique_id_col": "right_pk"},
        ],
    }
    cfg = {"link_type": "link_only", "unique_id_column_name": "left_pk", "comparisons": [_cmp("fn", m=0.9, u=0.1)]}
    pair = (
        {"left_pk": 1, "fn": "Alice", "source_dataset": "left_alias"},
        {"right_pk": "r1", "left_pk": "NON_PK", "fn": "Alice", "SOURCE_DATASET": "right_alias"},
    )
    pair_val_case = (
        {"left_pk": 1, "fn": "Alice", "source_dataset": "Left_Alias"},
        {"right_pk": "r1", "left_pk": "NON_PK", "fn": "Alice", "SOURCE_DATASET": "Right_Alias"},
    )
    pair_tbl_case = (
        {"left_pk": 1, "fn": "Alice", "source_dataset": "Left_Alias"},
        {"right_pk": "r1", "fn": "Alice", "SOURCE_DATASET": "Right_Alias"},
    )

    # Act
    wide = slt_scoring.score_pairs_wide(
        con,
        cfg,
        tmp_path / "case_src",
        [pair],
        input_tables={"left_alias": "cs_l", "right_alias": "cs_r"},
        cfg=project_cfg,
    )
    wide_val = slt_scoring.score_pairs_wide(
        con,
        cfg,
        tmp_path / "case_val",
        [pair_val_case],
        input_tables={"left_alias": "cs_l", "right_alias": "cs_r"},
        cfg=project_cfg,
    )
    wide_tbl = slt_scoring.score_pairs_wide(
        con,
        {**cfg, "unique_id_column_name": "unique_id"},
        tmp_path / "case_tbl",
        [pair_tbl_case],
        input_tables={"left_alias": "cs_l", "right_alias": "cs_r"},
    )

    # Assert
    assert wide[0]["left_pk_l"] == 1
    assert wide[0]["left_pk_r"] == "r1"
    assert wide[0]["source_dataset_l"] == "left_alias"
    assert wide[0]["source_dataset_r"] == "right_alias"
    assert wide_val[0]["left_pk_l"] == 1
    assert wide_val[0]["left_pk_r"] == "r1"
    assert wide_tbl[0]["unique_id_l"] == 1
    assert wide_tbl[0]["unique_id_r"] == "r1"


def test_wide_uid_hints_and_resolve_mixed_case_src_norm_prefixes(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify _wide_uid_hints, _resolve_wide_uid, and score_pairs_wide strip mixed-case SRC_/NORM_ prefixes."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE mc_l (left_pk INT, fn VARCHAR); INSERT INTO mc_l VALUES (1, 'Alice'); CREATE TABLE mc_r (right_pk VARCHAR, left_pk VARCHAR, fn VARCHAR); INSERT INTO mc_r VALUES ('r1', 'WRONG', 'Alice');"
    )
    project_cfg: dict[str, Any] = {
        "link_mode": "link_only",
        "sources": [
            {"name": "SRC_Left_A", "unique_id_col": "left_pk"},
            {"name": "NORM_Right_B", "unique_id_col": "right_pk"},
        ],
    }
    cfg = {"link_type": "link_only", "unique_id_column_name": "left_pk", "comparisons": [_cmp("fn", m=0.9, u=0.1)]}
    pair = (
        {"left_pk": 1, "fn": "Alice", "source_dataset": "norm_left_a"},
        {"right_pk": "r1", "left_pk": "WRONG", "fn": "Alice", "source_dataset": "SRC_Right_B"},
    )

    # Act
    cfg_by_src, tbl_by_src, _ = slt_scoring._wide_uid_hints(
        con, project_cfg, {"SRC_Left_A": "mc_l", "NORM_Right_B": "mc_r"}
    )
    uid_r = slt_scoring._resolve_wide_uid(pair[1], 0, "left_pk", "source_dataset", cfg_by_src, tbl_by_src, [])
    wide = slt_scoring.score_pairs_wide(
        con,
        cfg,
        tmp_path / "mc_sw",
        [pair],
        input_tables={"SRC_Left_A": "mc_l", "NORM_Right_B": "mc_r"},
        cfg=project_cfg,
    )

    # Assert
    assert cfg_by_src == {"left_a": "left_pk", "right_b": "right_pk"}
    assert tbl_by_src == {"left_a": "left_pk", "right_b": "right_pk"}
    assert uid_r == "r1"
    assert [(r["left_pk_l"], r["left_pk_r"]) for r in wide] == [(1, "r1")]


def test_slt_empty_resources_fallback_and_score_pairs_wide_batch_recovery(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify render_labelling_tool_html falls back to Splink assets when FUSE_RESOURCES_DIR is empty and score_pairs_wide recovers per-pair on batch failure."""
    # Arrange
    empty_res = tmp_path / "empty_resources"
    empty_res.mkdir()
    monkeypatch.setenv("FUSE_RESOURCES_DIR", str(empty_res))
    settings_dict = SettingsCreator(link_type="dedupe_only", comparisons=[cl.ExactMatch("fn")]).create_settings_dict(
        "duckdb"
    )
    rec = {
        "unique_id_l": "1",
        "unique_id_r": "2",
        "fn_l": "Alice",
        "fn_r": "Alicia",
        "match_weight": 3.5,
        "match_probability": 0.91,
    }
    orig_batch = slt_scoring._score_typed_batch

    def _flaky_batch(lnk: Any, l_in: list[dict[str, Any]], r_in: list[dict[str, Any]], *, single: bool = False) -> Any:
        if not single:
            raise RuntimeError("simulated micro-batch failure")
        return orig_batch(lnk, l_in, r_in, single=True)

    # Act
    html_out = slt_scoring.render_labelling_tool_html([rec], settings_dict, nonce="fb_nonce_42", show_predictions=False)
    with patch.object(_slt, "read_resource", side_effect=FileNotFoundError("missing")):
        d3_fallback = _compat.read_splink_labelling_resource("d3.js")
    with patch.object(slt_scoring, "_score_typed_batch", side_effect=_flaky_batch):
        recovered = slt_scoring.score_pairs_wide(
            ephemeral_duckdb_con,
            {"link_type": "dedupe_only", "unique_id_column_name": "id", "comparisons": [_cmp("fn", m=0.9, u=0.1)]},
            tmp_path / "sw_recover",
            [
                ({"id": "1", "fn": "Alice"}, {"id": "2", "fn": "Alice"}),
                ({"id": "3", "fn": "Alice"}, {"id": "4", "fn": "Bob"}),
            ],
        )

    # Assert
    script_tags = re.findall(r"<script[^>]*>", html_out, flags=re.IGNORECASE)
    assert len(script_tags) > 0
    assert all('nonce="fb_nonce_42"' in tag for tag in script_tags)
    assert "__FUSE_SLT_PH_" not in html_out
    assert "window.FUSE_NONCE" in html_out
    assert len(d3_fallback) > 1000
    assert [(r["id_l"], r["id_r"]) for r in recovered] == [("1", "2"), ("3", "4")]
    assert recovered[0]["match_weight"] > recovered[1]["match_weight"]


def test_slt_bridge_multisource_uid_collision_and_no_compare_sweep(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _slt_bridge_js disambiguates multi-source focal/candidate UIDs and slt_scoring does not sweep __splink__compare_two_records_%."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE \"__splink__compare_two_records_otherjob\" AS SELECT 1 AS x; CREATE TABLE sw_iso (unique_id INT, fn VARCHAR); INSERT INTO sw_iso VALUES (1, 'Alice');"
    )
    cfg = SettingsCreator(link_type="link_only", comparisons=[cl.ExactMatch("fn")]).create_settings_dict("duckdb")
    monkeypatch.setenv("FUSE_RESOURCES_DIR", str(_REPO_ROOT / "resources"))
    recs = [
        {
            "unique_id_l": "1",
            "source_dataset_l": "src_a",
            "unique_id_r": "1",
            "source_dataset_r": "src_b",
            "fn_l": "Alice",
            "fn_r": "Alicia",
            "match_weight": 2.0,
            "match_probability": 0.8,
        },
        {
            "unique_id_l": "1",
            "source_dataset_l": "src_a",
            "unique_id_r": "2",
            "source_dataset_r": "src_b",
            "fn_l": "Alice",
            "fn_r": "Alison",
            "match_weight": 1.5,
            "match_probability": 0.7,
        },
        {
            "unique_id_l": "1",
            "source_dataset_l": "src_a",
            "unique_id_r": "2",
            "source_dataset_r": "src_c",
            "fn_l": "Alice",
            "fn_r": "Alyssa",
            "match_weight": 1.0,
            "match_probability": 0.6,
        },
    ]

    # Act
    slt_scoring.score_pairs_wide(
        con,
        cfg,
        tmp_path / "iso_sw",
        [({"unique_id": 1, "fn": "Alice"}, {"unique_id": 2, "fn": "Alicia"})],
        input_tables={"sw_iso": "sw_iso"},
    )
    slt_scoring.score_pair_waterfall_from_settings(
        con,
        cfg,
        tmp_path / "iso_wf",
        {"unique_id": 1, "fn": "Alice"},
        {"unique_id": 2, "fn": "Alicia"},
        input_tables={"sw_iso": "sw_iso"},
    )
    kept = con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_name = '__splink__compare_two_records_otherjob'"
    ).fetchall()
    rendered = slt_scoring.render_labelling_tool_html(recs, cfg, nonce="ms_nonce_99", show_predictions=False)
    bridge_js = extract_script_bodies(rendered)[-1]

    node_bin = shutil.which("node")
    assert node_bin is not None
    harness = (
        "const msgs = [], listeners = {}; "
        "const mkTr = (u, s) => { const ctrl = { value: null, dispatchEvent() {} }; return { __data__: { unique_id: u, source_dataset: s }, ctrl, querySelector: () => ctrl, scrollIntoView() {} }; }; "
        "const trs = [mkTr('1', 'src_b'), mkTr('2', 'src_b'), mkTr('2', 'src_c')]; "
        "const parentWin = { postMessage: m => msgs.push(m) }; "
        "global.Event = class { constructor(t) { this.type = t; } }; "
        "global.document = { documentElement: { classList: { toggle() {} } }, body: { classList: { toggle() {} } }, getElementById: () => null, querySelector: () => null, querySelectorAll: sel => sel.includes('potential_match_table_row') ? trs : [] }; "
        f"global.window = {{ parent: parentWin, SHOW_SPLINK_PREDICTIONS: false, pairwise_comparison_data_from_splink: {json.dumps(slt_scoring._normalize_slt_inputs(recs, cfg)[0])}, addEventListener: (k, fn) => {{ listeners[k] = fn; }} }}; "
        f"{bridge_js}\n"
        "window.__fuse_output_data = ["
        "{ unique_id_l: '1', source_dataset_l: 'src_a', unique_id_r: '1', source_dataset_r: 'src_b', original_record_unique_id: '1', original_record_source_dataset: 'src_a' },"
        "{ unique_id_l: '1', source_dataset_l: 'src_a', unique_id_r: '2', source_dataset_r: 'src_b', original_record_unique_id: '1', original_record_source_dataset: 'src_a' },"
        "{ unique_id_l: '1', source_dataset_l: 'src_a', unique_id_r: '2', source_dataset_r: 'src_c', original_record_unique_id: '1', original_record_source_dataset: 'src_a' }"
        "]; "
        "listeners.message({ source: parentWin, data: { type: 'FUSE.decision', nonce: 'ms_nonce_99', uid_l: '1', src_l: 'src_a', uid_r: '2', src_r: 'src_b', decision: 'match' } }); "
        "listeners.message({ source: parentWin, data: { type: 'FUSE.decision', nonce: 'ms_nonce_99', uid_l: '2', src_l: 'src_c', uid_r: '1', src_r: 'src_a', decision: 'non_match' } }); "
        "window.dispatchFuseLabel('1', '1', 0.5, 'src_a', 'src_b'); "
        "console.log(JSON.stringify({ ctrls: trs.map(t => t.ctrl.value), scores: window.__fuse_output_data.map(r => r.clerical_match_score) }));"
    )
    proc = subprocess.run([node_bin, "-e", harness], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout.strip())

    # Assert
    assert not hasattr(slt_scoring, "_drop_compare_two_records_tables")
    assert kept == [("__splink__compare_two_records_otherjob",)]
    assert "pairMatch" in bridge_js
    assert "getFocal" in bridge_js
    assert out["ctrls"] == [None, 1.0, 0.0]
    assert out["scores"] == [0.5, 1.0, 0.0]


def test_prepare_widened_multisource_views_strips_shadowing_source_dataset(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify prepare_widened_multisource_views strips source_dataset (and custom source_dataset_column_name) across asymmetric and schema-equal tables."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ms_sales_a (unique_id INT, fn VARCHAR, email VARCHAR); INSERT INTO ms_sales_a VALUES (1, 'Alice', 'a@x'), (2, 'Bob', 'b@x'); "
        "CREATE TABLE ms_sales_b (unique_id INT, fn VARCHAR); INSERT INTO ms_sales_b VALUES (10, 'Alice'); "
        "CREATE TABLE ms_delta (unique_id INT, fn VARCHAR, source_dataset VARCHAR); INSERT INTO ms_delta VALUES (99, 'Zed', 'legacy_src'); "
        "CREATE TABLE ms_lbl (unique_id_l INT, source_dataset_l VARCHAR, unique_id_r INT, source_dataset_r VARCHAR, clerical_match_score DOUBLE); "
        "INSERT INTO ms_lbl VALUES (1, 'Sales_A', 10, 'Sales_B', 1.0); "
        "CREATE TABLE ms_eq_a (unique_id INT, fn VARCHAR, source_dataset VARCHAR); INSERT INTO ms_eq_a VALUES (1, 'Alice', 'stale_src'); "
        "CREATE TABLE ms_eq_b (unique_id INT, fn VARCHAR, source_dataset VARCHAR); INSERT INTO ms_eq_b VALUES (2, 'Alice', 'stale_src'); "
        "CREATE TABLE ms_cust_a (unique_id INT, fn VARCHAR); INSERT INTO ms_cust_a VALUES (1, 'Alice'); "
        "CREATE TABLE ms_cust_b (unique_id INT, fn VARCHAR, src_origin VARCHAR); INSERT INTO ms_cust_b VALUES (2, 'Alice', 'wrong_origin');"
    )
    tv1: list[str] = []
    tv2: list[str] = []
    tv3: list[str] = []
    lnk1 = None
    lnk2 = None

    # Act
    try:
        v1 = slt_scoring.prepare_widened_multisource_views(
            con, {"Sales_A": "ms_sales_a", "Sales_B": "ms_sales_b", "delta": "ms_delta"}, tv1
        )
        cols_v1 = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {v1['Sales_A']}").fetchall()}
        lnk1 = predict.create_splink_linker(
            con,
            v1,
            {
                "link_type": "link_and_dedupe",
                "comparisons": [cl.ExactMatch("fn")],
                "blocking_rules_to_generate_predictions": ["l.fn = r.fn"],
            },
            validate_settings=False,
        )
        fn_exact = lnk1._settings_obj.comparisons[0].comparison_levels[1]
        fn_exact.m_probability = 0.6
        pred1 = lnk1.inference.predict().as_record_list()
        lnk1 = training.estimate_m_from_pairwise_labels(lnk1, "ms_lbl", alpha_0=20.0)
        m_after = float(lnk1._settings_obj.comparisons[0].comparison_levels[1].m_probability or 0.0)

        v2 = slt_scoring.prepare_widened_multisource_views(con, {"Eq_A": "ms_eq_a", "Eq_B": "ms_eq_b"}, tv2)
        cols_v2 = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {v2['Eq_B']}").fetchall()}
        lnk2 = predict.create_splink_linker(
            con,
            v2,
            {
                "link_type": "link_only",
                "comparisons": [cl.ExactMatch("fn")],
                "blocking_rules_to_generate_predictions": ["l.fn = r.fn"],
            },
            validate_settings=False,
        )
        pred2 = lnk2.inference.predict().as_record_list()

        v3 = slt_scoring.prepare_widened_multisource_views(
            con, {"Cust_A": "ms_cust_a", "Cust_B": "ms_cust_b"}, tv3, cfg={"source_dataset_column_name": "src_origin"}
        )
        cols_v3 = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {v3['Cust_B']}").fetchall()}
    finally:
        for lnk in (lnk1, lnk2):
            if lnk is not None:
                _compat.drop_sdfs(*(getattr(lnk, "_input_tables_dict", None) or {}).values(), force=True)
                _compat.drop_created_tables(con, lnk)
        slt_scoring.drop_temp_views(con, [*tv1, *tv2, *tv3])

    # Assert
    assert "source_dataset" not in cols_v1
    assert len(pred1) == 1
    assert m_after > 0.61
    assert "source_dataset" not in cols_v2
    assert len(pred2) == 1
    assert "src_origin" not in cols_v3


def test_slt_row_guards_non_finite_and_bool_scores() -> None:
    """Verify _slt_row falls back to match_weight=0.0 and match_probability=0.5 on NaN, Inf, and bool inputs (#39)."""
    # Arrange
    bad_rows: list[dict[str, Any]] = [
        {"unique_id_l": "1", "unique_id_r": "2", "match_weight": float("nan"), "match_probability": float("nan")},
        {"unique_id_l": "1", "unique_id_r": "2", "match_weight": float("inf"), "match_probability": float("-inf")},
        {"unique_id_l": "1", "unique_id_r": "2", "match_weight": True, "match_probability": True},
    ]

    # Act
    cleaned = [slt_scoring._slt_row(r, "unique_id", "source_dataset", {"unique_id"}) for r in bad_rows]

    # Assert
    for row in cleaned:
        assert row["match_weight"] == pytest.approx(0.0)
        assert row["match_probability"] == pytest.approx(0.5)


def test_p3_a5_01_integer_zero_id_and_pa2_a5_02_cached_slt_template(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify P3-A5-01 preserves integer primary key 0 in _slt_row and PA2-A5-02 caches static SLT template parts across pair renders."""
    # P3-A5-01: integer ID 0 on custom primary key column must not fall through to secondary unique_id_l/uid_l
    zero_row = slt_scoring._slt_row(
        {
            "person_id_l": 0,
            "unique_id_l": 999,
            "uid_l": 888,
            "person_id_r": 0,
            "unique_id_r": 777,
            "src_col_l": 0,
            "source_dataset_l": "wrong",
            "match_weight": 2.5,
            "match_probability": 0.85,
        },
        "person_id",
        "src_col",
        {"person_id"},
    )
    assert zero_row["person_id_l"] == "0"
    assert zero_row["person_id_r"] == "0"
    assert zero_row["src_col_l"] == "0"

    # PA2-A5-02: _cached_slt_template_parts reads disk once and reuses pre-split template on subsequent renders
    monkeypatch.setenv("FUSE_RESOURCES_DIR", str(_REPO_ROOT / "resources"))
    slt_scoring._cached_slt_template_parts.cache_clear()
    cfg = SettingsCreator(link_type="dedupe_only", comparisons=[cl.ExactMatch("fn")]).create_settings_dict("duckdb")
    orig_read_text = Path.read_text
    reads: list[str] = []

    def _counting_read_text(self_path: Path, *args: Any, **kwargs: Any) -> str:
        reads.append(self_path.name)
        return orig_read_text(self_path, *args, **kwargs)

    with patch.object(Path, "read_text", _counting_read_text):
        h1 = slt_scoring.render_labelling_tool_html(
            [
                {
                    "unique_id_l": 0,
                    "unique_id_r": 1,
                    "fn_l": "Ada",
                    "fn_r": "Ada",
                    "match_weight": 3.0,
                    "match_probability": 0.9,
                }
            ],
            cfg,
            nonce="n_first_1",
            show_predictions=False,
        )
        first_reads = len(reads)
        h2 = slt_scoring.render_labelling_tool_html(
            [
                {
                    "unique_id_l": 2,
                    "unique_id_r": 3,
                    "fn_l": "Grace",
                    "fn_r": "Hopper",
                    "match_weight": -2.0,
                    "match_probability": 0.2,
                }
            ],
            cfg,
            nonce="n_second_2",
            show_predictions=False,
        )
        second_reads = len(reads)

    assert first_reads >= 4
    assert second_reads == first_reads
    assert "Ada" in h1
    assert "n_first_1" in h1
    assert "Hopper" in h2
    assert "n_second_2" in h2
    assert "n_first_1" not in h2


def test_m04_slt_postmessage_target_origin_binding_no_wildcard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify M-04: render_labelling_tool_html binds all 4 child-to-parent postMessage calls to parent_origin with zero '*' wildcards."""
    monkeypatch.setenv("FUSE_RESOURCES_DIR", str(_REPO_ROOT / "resources"))
    cfg = SettingsCreator(link_type="dedupe_only", comparisons=[cl.ExactMatch("fn")]).create_settings_dict("duckdb")
    rec = {
        "unique_id_l": "1",
        "unique_id_r": "2",
        "fn_l": "Ada",
        "fn_r": "Ada",
        "match_weight": 3.0,
        "match_probability": 0.9,
    }

    html_tauri = slt_scoring.render_labelling_tool_html(
        [rec], cfg, nonce="n_m04", parent_origin="https://tauri.localhost"
    )
    html_star = slt_scoring.render_labelling_tool_html([rec], cfg, nonce="n_m04_star", parent_origin="*")
    assert 'const FUSE_PARENT_ORIGIN = "https://tauri.localhost"' in html_tauri
    assert 'const FUSE_PARENT_ORIGIN = "http://tauri.localhost"' in html_star
    assert not re.search(r"""postMessage\([^;]*['"]\*['"]\s*\)""", html_tauri)

    node_bin = shutil.which("node")
    assert node_bin is not None
    bridge_js = extract_script_bodies(html_tauri)[-1]
    harness = (
        "const posted = [], listeners = {}; "
        "const parentWin = { postMessage(msg, orig) { posted.push({ type: msg.type, orig }); } }; "
        "const doc = { documentElement: { classList: { toggle(){} } }, body: { classList: { toggle(){} } }, "
        "querySelector() { return null; }, querySelectorAll() { return []; }, getElementById() { return null; } }; "
        "globalThis.window = { parent: parentWin, document: doc, pairwise_comparison_data_from_splink: "
        '[{unique_id_l:"1",unique_id_r:"1",fn_l:"Ada",fn_r:"Ada",match_weight:20,match_probability:1},'
        '{unique_id_l:"1",unique_id_r:"2",fn_l:"Ada",fn_r:"Ada",match_weight:3,match_probability:0.9}], '
        "addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); } }; "
        "globalThis.document = doc; globalThis.MutationObserver = class { observe(){} }; "
        f"{bridge_js}\n"
        '(listeners.message || []).forEach(fn => fn({ source: parentWin, origin: "https://evil.example", data: { nonce: "n_m04", type: "FUSE.set_theme", theme: "light" } })); '
        "(listeners.DOMContentLoaded || []).forEach(fn => fn()); "
        'window.dispatchFuseLabel("1", "2", 1.0, "default", "default"); '
        '(listeners.keydown || []).forEach(fn => fn({ key: "m", preventDefault(){}, target: { tagName: "DIV" } })); '
        "console.log(JSON.stringify(posted));"
    )
    proc = subprocess.run([node_bin, "-e", harness], check=True, capture_output=True, text=True, timeout=15)
    posted = json.loads(proc.stdout.strip())
    assert [p["type"] for p in posted] == ["FUSE.columns", "FUSE.labels", "label_decision", "FUSE.hotkey"]
    assert all(p["orig"] == "https://tauri.localhost" for p in posted)


def test_extract_model_columns_word_boundaries_and_linear_time() -> None:
    """Verify _extract_model_columns handles Splink SQL column patterns, skips interior/meta prefixes, and avoids ReDoS."""
    import time

    from fused_engine.splink_layer.slt_scoring import typing_batch

    settings: dict[str, Any] = {
        "comparisons": [
            {
                "output_column_name": "name_cmp",
                "comparison_levels": [
                    {"sql_condition": '"first_name_l" = "first_name_r" AND _x_l = _x_r'},
                    {"sql_condition": 'jaro_winkler("city_l", "city_r") >= 0.9 AND l.col_2_r IS NOT NULL'},
                    {"sql_condition": "foo_l_r = foo_l_bar AND tf_city_l > 0 AND gamma_x_l = 1 AND bf_y_r > 0"},
                    {"sql_condition": "0" * 20_000 + " " + "_" * 20_000, "tf_adjustment_column": "postcode"},
                ],
            }
        ]
    }
    t0 = time.perf_counter()
    cols = typing_batch._extract_model_columns(settings)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.5
    assert cols == ["name_cmp", "first_name", "_x", "city", "col_2", "foo_l", "postcode"]
    assert "foo" not in cols
    assert not any(c.startswith(("tf_", "gamma_", "bf_")) for c in cols)


def test_pr43_101_score_pairs_wide_dedupe_only_multitable_pools_all_tf_sources(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """PR43-101: direct score_pairs_wide with 2+ tables, dedupe_only, and project_cfg=None pools TF across ALL tables."""
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tf_t1 (unique_id INT, city VARCHAR); INSERT INTO tf_t1 VALUES (1, 'Rare'), (2, 'Rare');")
    con.execute("CREATE TABLE tf_t2 (unique_id INT, city VARCHAR)")
    con.executemany("INSERT INTO tf_t2 VALUES (?, ?)", [(i, "Common" if i > 1 else "Rare") for i in range(1, 21)])
    cmp_city = {
        "output_column_name": "city",
        "comparison_levels": [
            {"sql_condition": '"city_l" IS NULL OR "city_r" IS NULL', "is_null_level": True},
            {
                "sql_condition": '"city_l" = "city_r"',
                "m_probability": 0.9,
                "u_probability": 0.1,
                "tf_adjustment_column": "city",
            },
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    pair = (
        {"unique_id": 1, "city": "Rare", "source_dataset": "tf_t1"},
        {"unique_id": 2, "city": "Rare", "source_dataset": "tf_t1"},
    )
    tbls = {"tf_t1": "tf_t1", "tf_t2": "tf_t2"}
    res_dedupe = slt_scoring.score_pairs_wide(
        con, {"link_type": "dedupe_only", "comparisons": [cmp_city]}, tmp_path / "d_tf", [pair], input_tables=tbls
    )
    res_multi = slt_scoring.score_pairs_wide(
        con, {"link_type": "link_and_dedupe", "comparisons": [cmp_city]}, tmp_path / "m_tf", [pair], input_tables=tbls
    )
    # Pooled TF for 'Rare' is 3/22 (not 2/2=1.0 from tf_t1 alone) -> matches link_and_dedupe bit-for-bit
    assert res_dedupe[0]["match_weight"] == pytest.approx(res_multi[0]["match_weight"], abs=1e-9)
    assert res_dedupe[0]["tf_city_l"] == pytest.approx(3.0 / 22.0, abs=1e-9)


def test_build_wide_inputs_three_tables_and_source_dataset_precedence(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify _build_wide_inputs handles 1 vs 3 tables, default uid_col, and cfg vs project_cfg source_dataset precedence."""
    from fused_engine.splink_layer.slt_scoring import typing_batch

    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE bw_a (unique_id INT, fn VARCHAR, cfg_src VARCHAR, proj_src VARCHAR); "
        "INSERT INTO bw_a VALUES (1, 'Alice', 'ca', 'pa'); "
        "CREATE TABLE bw_b (unique_id INT, fn VARCHAR, cfg_src VARCHAR, proj_src VARCHAR); "
        "INSERT INTO bw_b VALUES (2, 'Alice', 'cb', 'pb'); "
        "CREATE TABLE bw_c (unique_id INT, fn VARCHAR, cfg_src VARCHAR, proj_src VARCHAR); "
        "INSERT INTO bw_c VALUES (3, 'Alice', 'cc', 'pc'); "
        "CREATE TABLE bw_d (pk_d VARCHAR, fn VARCHAR); "
        "INSERT INTO bw_d VALUES ('d1', 'Alice');"
    )
    tv1: list[str] = []
    tv2: list[str] = []
    tv3: list[str] = []
    tv4: list[str] = []
    tv5: list[str] = []
    tbls3 = {"bw_a": "bw_a", "bw_b": "bw_b", "bw_c": "bw_c"}
    tbls2 = {"bw_a": "bw_a", "bw_b": "bw_b"}
    cmp_fn = _cmp("fn", m=0.9, u=0.1)

    try:
        # Act: 1-table link_only stays dedupe_only without widening; 3-table link_and_dedupe widens all 3
        it1, lt1, tf1 = typing_batch._build_wide_inputs(con, {"link_type": "link_only"}, {"bw_a": "bw_a"}, None, tv1)
        it3, lt3, tf3 = typing_batch._build_wide_inputs(
            con, {"link_type": "link_and_dedupe", "source_dataset_column_name": "cfg_src"}, tbls3, None, tv2
        )
        # project_cfg without source_dataset_column_name inherits cfg's; project_cfg with it overrides cfg's
        it_inh, _, _ = typing_batch._build_wide_inputs(
            con,
            {"link_type": "link_only", "source_dataset_column_name": "cfg_src"},
            tbls2,
            {"link_mode": "link_only"},
            tv3,
        )
        it_ovr, _, _ = typing_batch._build_wide_inputs(
            con,
            {"link_type": "link_only", "source_dataset_column_name": "cfg_src"},
            tbls2,
            {"source_dataset_column_name": "proj_src"},
            tv4,
        )
        it_uid, _, _ = typing_batch._build_wide_inputs(
            con,
            {"link_type": "link_only"},
            {"bw_a": "bw_a", "bw_d": "bw_d"},
            {
                "link_mode": "link_only",
                "sources": [{"name": "bw_a", "unique_id_col": "unique_id"}, {"name": "bw_d", "unique_id_col": "pk_d"}],
            },
            tv5,
        )
        wide3 = slt_scoring.score_pairs_wide(
            con,
            {"link_type": "link_and_dedupe", "comparisons": [cmp_fn]},
            tmp_path / "bw3",
            [
                (
                    {"unique_id": 1, "fn": "Alice", "source_dataset": "bw_a"},
                    {"unique_id": 3, "fn": "Alice", "source_dataset": "bw_c"},
                )
            ],
            input_tables=tbls3,
        )

        # Assert
        assert it1 == {"bw_a": "bw_a"}
        assert lt1 == "dedupe_only"
        assert tf1 == ["bw_a"]
        assert tv1 == []

        assert set(it3) == {"bw_a", "bw_b", "bw_c"}
        assert lt3 == "link_and_dedupe"
        assert len(tf3) == 3
        cols_cfg_none = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {it3['bw_a']}").fetchall()}
        assert "cfg_src" not in cols_cfg_none
        assert "proj_src" in cols_cfg_none

        cols_inh = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {it_inh['bw_a']}").fetchall()}
        assert "cfg_src" not in cols_inh
        assert "proj_src" in cols_inh

        cols_ovr = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {it_ovr['bw_a']}").fetchall()}
        assert "proj_src" not in cols_ovr
        assert "cfg_src" in cols_ovr

        cols_uid = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {it_uid['bw_d']}").fetchall()}
        assert "unique_id" in cols_uid
        assert "none" not in cols_uid

        assert wide3[0]["source_dataset_l"] == "bw_a"
        assert wide3[0]["source_dataset_r"] == "bw_c"
        assert wide3[0]["gamma_fn"] == 1
    finally:
        slt_scoring.drop_temp_views(con, [*tv1, *tv2, *tv3, *tv4, *tv5])
