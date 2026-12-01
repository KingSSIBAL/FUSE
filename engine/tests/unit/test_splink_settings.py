"""Unit tests for Splink Layer settings compilation, _compat firewall, custom rules, and multi-source type widening."""

from __future__ import annotations

import importlib.metadata
from typing import TYPE_CHECKING, Any, cast

import pytest
import splink.blocking_rule_library as brl
import splink.comparison_library as cl
from splink import DuckDBAPI
from splink.internals.dialects import SplinkDialect

from fused_engine.splink_layer import _compat, predict, settings, slt_scoring, training

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb


def _cmp(col: str = "name", *, m: float | None = None, u: float | None = None) -> dict[str, Any]:
    ex: dict[str, Any] = {"sql_condition": f'"{col}_l" = "{col}_r"'}
    el: dict[str, Any] = {"sql_condition": "ELSE"}
    if m is not None and u is not None:
        ex.update(m_probability=m, u_probability=u, fix_m_probability=True, fix_u_probability=True)
        el.update(m_probability=u, u_probability=m, fix_m_probability=True, fix_u_probability=True)
    nl = {"sql_condition": f'"{col}_l" IS NULL OR "{col}_r" IS NULL', "is_null_level": True}
    return {"output_column_name": col, "comparison_levels": [nl, ex, el]}


def test_sentinel_null_level_suffixes_and_settings_compiler() -> None:
    """Verify P-02/A-03 -100 sentinel null levels use _l/_r suffixes (never l./r. table aliases) and settings compile cleanly."""
    # Arrange
    fuzzy_specs: tuple[tuple[str, dict[str, Any]], ...] = (
        ("LevenshteinAtThresholds", {"distance_thresholds": [1, 2]}),
        ("DamerauLevenshteinAtThresholds", {"distance_thresholds": [1, 2]}),
        ("JaroWinklerAtThresholds", {"score_thresholds": [0.95, 0.88]}),
        ("JaroAtThresholds", {"score_thresholds": [0.9, 0.8]}),
    )
    raw_cfg: dict[str, Any] = {"link_mode": "dedupe", "comparisons": [_cmp("surname", m=0.9, u=0.05)], "blocking_rules": [{"rule_sql": "l.surname = r.surname", "salting_partitions": 4, "arrays_to_explode": ["sn_arr"]}]}

    # Act / Assert
    for ctype, kw in fuzzy_specs:
        comp_obj: Any = settings.build_splink_comparison(ctype, "surname", **kw).get_comparison("duckdb")
        comp_dict = comp_obj.as_dict()
        null_lvl = comp_dict["comparison_levels"][0]
        sql = null_lvl["sql_condition"]
        assert null_lvl.get("is_null_level") is True
        assert "-100" in sql
        assert '"surname_l"' in sql
        assert '"surname_r"' in sql
        assert "l." not in sql
        assert "r." not in sql

    assert settings.normalize_custom_level_sql('l."fn" = r."fn"') == '"fn_l" = "fn_r"'
    assert settings.normalize_custom_level_sql("address_l.postcode = address_r.postcode") == "address_l.postcode = address_r.postcode"
    with pytest.raises(ValueError, match="Invalid table alias"):
        settings.normalize_custom_level_sql("other_tbl.postcode = address_r.postcode")
    with pytest.raises(ValueError, match="scalar boolean predicate"):
        settings.normalize_custom_level_sql(r"l.fn = E'\\' AND l.sn = 'x'")

    lv_clamped = settings._build_comparison_level_creator({"sql_condition": "l.d = r.d", "m_probability": 1e-9, "u_probability": 1.0 - 1e-9}, "d")
    m_val, u_val = _compat.safe_level_probabilities(lv_clamped.get_comparison_level("duckdb"))
    assert m_val is not None
    assert u_val is not None
    assert m_val >= 1e-6
    assert u_val <= 1.0 - 1e-6

    compiled_dict = settings.compile_settings_dict(raw_cfg, sql_dialect=DuckDBAPI())
    assert compiled_dict["link_type"] == "dedupe_only"
    assert compiled_dict["blocking_rules_to_generate_predictions"][0]["arrays_to_explode"] == ["sn_arr"]
    assert getattr(settings.create_custom_blocking_rule("l.surname = r.surname", salting_partitions=4), "salting_partitions", None) == 4
    assert getattr(settings.create_block_on_rule("surname", salting_partitions=2), "salting_partitions", None) == 2


def test_compat_firewall_and_unpatched_splink_globals() -> None:
    """Verify _compat.verify_splink_compat() passes on Splink 5 and global Splink classes remain unpatched."""
    # Arrange
    expected_ver = importlib.metadata.version("splink")
    brl_custom: Any = brl.CustomRule
    creator = settings.compile_settings({"link_type": "dedupe_only", "comparisons": [_cmp("surname")]})

    # Act
    report = _compat.verify_splink_compat()
    null_lvl = creator.get_settings("duckdb").comparisons[0].comparison_levels[0]

    # Assert
    assert _compat.splink_version() == expected_ver
    assert report["compatible"] is True
    assert "splink.Linker" in report["checked_symbols"]
    assert SplinkDialect.from_string.__name__ == "from_string"
    with pytest.raises(TypeError):
        brl_custom("l.surname = r.surname", salting_partitions=4)
    with pytest.raises(ValueError, match="Null levels"):
        _ = null_lvl.m_probability
    assert _compat.safe_level_probabilities(null_lvl) == (None, None)


def test_unnormalized_blocking_rules_rewritten_and_predict_safe(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify custom blocking rules with _l and _r suffixes are normalized to l. and r. table prefixes."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE df_blocking (unique_id INT, fn VARCHAR, tags VARCHAR[]); INSERT INTO df_blocking VALUES (1, 'Alice', ['x','y']), (2, 'Alice', ['y','z']), (3, 'Bob', ['q']);")
    cfg: dict[str, Any] = {
        "link_type": "dedupe_only",
        "comparisons": [cl.ExactMatch("fn")],
        "blocking_rules": ["fn_l = fn_r", {"rule_sql": "array_intersect(tags_l, tags_r) > 0"}, "len(list_intersect(l.tags, r.tags)) > 0", "array_has_any(l.tags, r.tags)"],
    }
    con.execute("CREATE TABLE df_arr_edge (unique_id INT, city VARCHAR, tags VARCHAR[]); INSERT INTO df_arr_edge VALUES (1,'NY',['a','b','c']),(2,'NY',['a','b']),(3,'NY',['a','d']),(4,'NY',['z']);")
    edge_rules = [
        "l.city = r.city AND len(list_intersect(l.tags, r.tags)) = 0",
        "l.city = r.city AND NOT array_has_any(l.tags, r.tags)",
        "l.city = r.city AND len(list_intersect(l.tags, r.tags)) >= 2",
        "l.city = r.city AND array_has_any(l.tags, r.tags) AND len(l.tags) >= 3",
    ]

    # Act
    compiled = settings.compile_settings_dict(cfg, sql_dialect=DuckDBAPI())
    brs = compiled["blocking_rules_to_generate_predictions"]
    linker = predict.create_splink_linker(
        con, "df_blocking", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")], "blocking_rules": ["array_has_any(l.tags, r.tags)", "len(list_intersect(l.tags, r.tags)) > 0"]}, validate_settings=False
    )
    pred = linker.inference.predict()
    edge_compiled = settings.compile_settings_dict({"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("city")], "blocking_rules": edge_rules}, sql_dialect=DuckDBAPI())

    # Assert
    assert "l.fn = r.fn" in brs[0]["blocking_rule"]
    for idx in (1, 2, 3):
        assert brs[idx]["arrays_to_explode"] == ["tags"]
        assert brs[idx]["blocking_rule"].lower() == "l.tags = r.tags"
    assert pred is not None
    assert [(r["unique_id_l"], r["unique_id_r"]) for r in pred.as_record_list()] == [(1, 2)]

    for br in edge_compiled["blocking_rules_to_generate_predictions"]:
        assert not br.get("arrays_to_explode")
        assert "l.tags = r.tags" not in br["blocking_rule"].lower()
    expected_pairs = [[(1, 4), (2, 4), (3, 4)], [(1, 4), (2, 4), (3, 4)], [(1, 2)], [(1, 2), (1, 3)]]
    for erule, exp_pairs in zip(edge_rules, expected_pairs, strict=True):
        elnk = predict.create_splink_linker(con, "df_arr_edge", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("city")], "blocking_rules": [erule]}, validate_settings=False)
        got = sorted((r["unique_id_l"], r["unique_id_r"]) for r in elnk.inference.predict().as_record_list())
        assert got == exp_pairs


def test_prior_only_score_pairs_wide_and_chart_generators(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    """Verify score_pairs_wide with comparisons=[] (prior_only_prediction_guard), generate_charts_for_settings, and accuracy charts."""
    # Arrange
    con = ephemeral_duckdb_con
    cfg: dict[str, Any] = {"link_type": "dedupe_only", "probability_two_random_records_match": 0.01, "comparisons": []}
    chart_cfg: dict[str, Any] = {
        "link_type": "dedupe_only",
        "comparisons": [
            _cmp("fn", m=0.9, u=0.05),
            {"output_column_name": "addr", "comparison_levels": [{"sql_condition": "addr_l.postcode = addr_r.postcode", "m_probability": 0.9, "u_probability": 0.05}, {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.95}]},
        ],
    }
    lbl_sql = "SELECT 1.0::DOUBLE AS clerical_match_score, TRUE AS found_by_blocking_rules, 4.0::DOUBLE AS match_weight UNION ALL SELECT 0.0::DOUBLE, TRUE, -4.0::DOUBLE"

    # Act
    scored = slt_scoring.score_pairs_wide(con, cfg, tmp_path / "prior_wide", [({"unique_id": "1", "fn": "Ada"}, {"unique_id": "2", "fn": "Ada"})])
    charts = training.generate_charts_for_settings(chart_cfg, temp_dir=tmp_path / "charts")

    # Assert
    assert len(scored) == 1
    assert isinstance(scored[0]["match_weight"], float)
    assert 0.0 < scored[0]["match_probability"] < 1.0
    assert {"m_u_parameters_chart", "match_weights_chart", "parameter_estimate_comparisons_chart"} <= set(charts)
    for kind in ("precision_recall", "roc", "accuracy"):
        spec = training.generate_splink_accuracy_chart_from_scored(con, lbl_sql, kind)
        assert len(spec) > 0


@pytest.mark.parametrize(("t_l", "t_r", "vals_l", "vals_r"), [("DOUBLE[3]", "DOUBLE[]", [1.0, 2.0, 3.0], [1.0, 2.0]), ("DOUBLE[3]", "DOUBLE[4]", [1.0, 2.0, 3.0], [1.0, 2.0, 4.0, 5.0])])
def test_widen_type_mixed_and_mismatched_fixed_arrays(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, t_l: str, t_r: str, vals_l: list[float], vals_r: list[float]) -> None:
    """Verify _widen_type widens differing fixed/variable arrays to T[] without narrowing or stringifying, while preserving equal fixed widths."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(f"CREATE TABLE arr_l (unique_id INT, vec {t_l}); INSERT INTO arr_l VALUES (1, {vals_l}::{t_l});")
    con.execute(f"CREATE TABLE arr_r (unique_id INT, vec {t_r}); INSERT INTO arr_r VALUES (2, {vals_r}::{t_r});")
    cfg: dict[str, Any] = {"link_type": "link_only", "comparisons": [cl.ArrayIntersectAtSizes("vec", [2])]}
    rec_l: dict[str, Any] = {"unique_id": 1, "vec": vals_l, "source_dataset": "arr_l"}
    rec_r: dict[str, Any] = {"unique_id": 2, "vec": vals_r, "source_dataset": "arr_r"}
    it = {"arr_l": "arr_l", "arr_r": "arr_r"}

    # Act
    wide = slt_scoring.score_pairs_wide(con, cfg, tmp_path / "arr_mix_sw", [(rec_l, rec_r)], input_tables=it)
    wf = slt_scoring.score_pair_waterfall_from_settings(con, cfg, tmp_path / "arr_mix_wf", rec_l, rec_r, input_tables=it)

    # Assert
    assert slt_scoring._widen_type(con, "FLOAT[3]", "DOUBLE[3]") == "DOUBLE[3]"
    assert len(wide) == 1
    assert isinstance(wide[0].get("match_weight"), float)
    assert wide[0].get("gamma_vec") == 1
    assert isinstance(wf, dict)
    assert "layer" in wf or "encoding" in wf


def test_widen_type_multidim_fixed_arrays_and_multisource_scoring(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    """Verify widen_type widens only mismatched nested array dimensions without nullifying inner elements in score_pairs_wide."""
    # Arrange
    con = ephemeral_duckdb_con
    mat_l = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    mat_r = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]
    con.execute("CREATE TABLE md_l (unique_id INT, fn VARCHAR, mat DOUBLE[2][3]); INSERT INTO md_l VALUES (1, 'Alice', [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);")
    con.execute("CREATE TABLE md_r (unique_id INT, fn VARCHAR, mat DOUBLE[4][3]); INSERT INTO md_r VALUES (2, 'Alice', [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]);")
    cfg: dict[str, Any] = {"link_type": "link_only", "comparisons": [cl.ExactMatch("fn")]}

    # Act
    wide = slt_scoring.score_pairs_wide(
        con, cfg, tmp_path / "md_sw", [({"unique_id": 1, "fn": "Alice", "mat": mat_l, "source_dataset": "md_l"}, {"unique_id": 2, "fn": "Alice", "mat": mat_r, "source_dataset": "md_r"})], input_tables={"md_l": "md_l", "md_r": "md_r"}
    )

    # Assert
    assert slt_scoring.widen_type(con, "DOUBLE[2][3]", "DOUBLE[4][3]") == "DOUBLE[][3]"
    assert slt_scoring.widen_type(con, "FLOAT[2][3]", "DOUBLE[4][3]") == "DOUBLE[][3]"
    assert slt_scoring.widen_type(con, "DOUBLE[2][3]", "DOUBLE[2][4]") == "DOUBLE[2][]"
    assert slt_scoring.widen_type(con, "DOUBLE[2][3]", "DOUBLE[]") == "VARCHAR"
    assert slt_scoring.widen_type(con, "DOUBLE[2][3]", "VARCHAR") == "VARCHAR"
    assert slt_scoring.widen_type(con, 'STRUCT("a[1]" INT)', 'STRUCT("a[1]" BIGINT)') == 'STRUCT("a[1]" BIGINT)'
    assert len(wide) == 1
    assert wide[0]["mat_l"] == mat_l
    assert wide[0]["mat_r"] == mat_r


def test_multisource_widening_in_blocking_counts_prior_and_n_largest_blocks(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify _project_union_targets and compute_splink_n_largest_blocks widen mismatched shared column types across sources."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE mw_a (unique_id INT, fn VARCHAR, vec DOUBLE[3], dob DATE, code INT, only_a DATE); "
        "INSERT INTO mw_a VALUES (1, 'Alice', [1.0, 2.0, 3.0], DATE '1990-01-01', 10, DATE '2020-01-01'), (2, 'Bob', [4.0, 5.0, 6.0], DATE '1991-02-02', 20, NULL); "
        "CREATE TABLE mw_b (unique_id INT, fn VARCHAR, vec DOUBLE[4], dob VARCHAR, code VARCHAR, only_b INT); "
        "INSERT INTO mw_b VALUES (10, 'Alice', [1.0, 2.0, 3.0, 4.0], 'unknown', 'x2', 7), (20, 'Carol', [1.0, 2.0, 3.0, 4.0], '1991-02-02', 'x3', 8);"
    )

    # Act
    counts = training.count_splink_comparisons_from_blocking_rules(con, ["mw_a", "mw_b"], ["l.fn = r.fn"], link_type="link_only")
    prior = training.estimate_probability_two_random_records_match(con, "mw_a", "l.fn = r.fn", input_tables={"a": "mw_a", "b": "mw_b"}, link_type="link_only")
    largest = training.compute_splink_n_largest_blocks(con, ["mw_a", "mw_b"], "l.vec = r.vec", "vec IS NOT NULL", 1)
    leaked = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name = 'result_df'").fetchall()]

    # Assert
    assert counts[0]["marginal_comparison_count"] == 1
    assert prior == pytest.approx(0.25)
    assert largest[0] == ("[1.0, 2.0, 3.0, 4.0]", 2)
    assert leaked == []


def test_widen_type_incompatible_families_and_value_preservation(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify widen_type falls back to VARCHAR on incompatible type families and preserves values in blocking counts and n_largest_blocks."""
    # Arrange
    con = ephemeral_duckdb_con
    incompatible = [
        ("DATE", "INTEGER"),
        ("DATE", "DOUBLE"),
        ("TIMESTAMP", "INTEGER"),
        ("UUID", "VARCHAR"),
        ("STRUCT(a INT)", "VARCHAR"),
        ("DATE[2]", "INT[2]"),
        ("BOOLEAN", "INTEGER"),
        ("BLOB", "VARCHAR"),
        ("BIT", "VARCHAR"),
        ("MAP(INT, VARCHAR)", "VARCHAR"),
        ("UNION(a INT, b VARCHAR)", "VARCHAR"),
        ("DATE", "TIME"),
        ("DATE", "INTERVAL"),
    ]
    compatible = [
        ("INT", "BIGINT", "BIGINT"),
        ("INT", "DOUBLE", "DOUBLE"),
        ("DATE", "TIMESTAMP", "TIMESTAMP"),
        ("INT[2]", "DOUBLE[3]", "DOUBLE[]"),
        ("INT[2][3]", "DOUBLE[2][4]", "DOUBLE[2][]"),
        ("SQLNULL", "INTEGER", "INTEGER"),
        ("INTEGER", "NULL", "INTEGER"),
    ]
    con.execute(
        "CREATE TABLE inc_a (unique_id INT, code UUID, dt DATE); "
        "INSERT INTO inc_a VALUES (1, '550e8400-e29b-41d4-a716-446655440000', DATE '2020-01-01'); "
        "CREATE TABLE inc_b (unique_id INT, code VARCHAR, dt INT); "
        "INSERT INTO inc_b VALUES (2, '550e8400-e29b-41d4-a716-446655440000', 20200101), (3, 'not-a-uuid', 42);"
    )

    # Act
    incompat_out = [(t1, t2, slt_scoring.widen_type(con, t1, t2)) for t1, t2 in incompatible]
    compat_out = [(t1, t2, slt_scoring.widen_type(con, t1, t2), exp_t) for t1, t2, exp_t in compatible]
    counts = training.count_splink_comparisons_from_blocking_rules(con, ["inc_a", "inc_b"], ["l.code = r.code"], link_type="link_only")
    blocks_dt = dict(training.compute_splink_n_largest_blocks(con, ["inc_a", "inc_b"], "l.dt = r.dt", "dt IS NOT NULL", 1, n_largest=10))
    blocks_code = dict(training.compute_splink_n_largest_blocks(con, ["inc_a", "inc_b"], "l.code = r.code", "code IS NOT NULL", 1, n_largest=10))

    # Assert
    for t1, t2, got in incompat_out:
        assert got == "VARCHAR", f"Expected VARCHAR for {t1} + {t2}, got {got}"
    for t1, t2, got, exp_t in compat_out:
        assert got == exp_t, f"Expected {exp_t} for {t1} + {t2}, got {got}"
    assert counts[0]["marginal_comparison_count"] == 1
    assert blocks_dt.get("2020-01-01") == 1
    assert blocks_dt.get("42") == 1
    assert blocks_dt.get("20200101") == 1
    assert blocks_code.get("550e8400-e29b-41d4-a716-446655440000") == 2
    assert blocks_code.get("not-a-uuid") == 1


def test_widen_type_nested_composite_and_runtime_preservation(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify recursive MAP/STRUCT/UNION compatibility checks and runtime value preservation via prepare_widened_multisource_views."""
    # Arrange
    con = ephemeral_duckdb_con
    cases = [
        ("MAP(DATE, VARCHAR)", "MAP(INT, VARCHAR)", "VARCHAR"),
        ("MAP(VARCHAR, DATE)", "MAP(VARCHAR, INT)", "VARCHAR"),
        ("MAP(INT, STRUCT(d DATE))", "MAP(BIGINT, STRUCT(d INT))", "VARCHAR"),
        ("MAP(INT, VARCHAR)", "MAP(BIGINT, VARCHAR)", "MAP(BIGINT, VARCHAR)"),
        ("STRUCT(d DATE)", "STRUCT(d INT)", "VARCHAR"),
        ("STRUCT(d DATE, x INT)", "STRUCT(D INT, y VARCHAR)", "VARCHAR"),
        ("STRUCT(m MAP(DATE, INT))", "STRUCT(m MAP(INT, INT))", "VARCHAR"),
        ("STRUCT(v DOUBLE[2])", "STRUCT(v DOUBLE[])", "VARCHAR"),
        ("STRUCT(u UNION(a INT, b VARCHAR))", "STRUCT(u UNION(a BIGINT, b VARCHAR))", "VARCHAR"),
        ("STRUCT(a INT, b DATE)", "STRUCT(a BIGINT, c VARCHAR)", "STRUCT(a BIGINT, b DATE, c VARCHAR)"),
        ("UNION(a INT, b VARCHAR)", "UNION(a BIGINT, b VARCHAR)", "VARCHAR"),
        ("UNION(a INT, b VARCHAR)[]", "UNION(a BIGINT, b VARCHAR)[]", "VARCHAR"),
        ("UNION(a INT, b VARCHAR)", "UNION(a INTEGER, b TEXT)", "UNION(a INTEGER, b VARCHAR)"),
        ("UNION(a INT, b VARCHAR)[]", "UNION(a INTEGER, b TEXT)[]", "UNION(a INTEGER, b VARCHAR)[]"),
    ]
    con.execute(
        "CREATE TABLE cmp_a AS SELECT 1 AS unique_id, MAP([DATE '2020-01-01'], ['x']) AS m_k, "
        "MAP(['k'], [DATE '2020-01-01']) AS m_v, {'d': DATE '2020-01-01'} AS st_bad, "
        "{'a': 1::INT, 'b': DATE '2020-01-01'} AS st_ok, "
        "union_value(a := 1::INT)::UNION(a INT, b VARCHAR) AS u_bad, "
        "union_value(a := 7::INT)::UNION(a INT, b VARCHAR) AS u_ok; "
        "CREATE TABLE cmp_b AS SELECT 2 AS unique_id, MAP([42], ['y']) AS m_k, "
        "MAP(['k'], [42]) AS m_v, {'d': 42::INT} AS st_bad, {'a': 2::BIGINT, 'c': 'hi'} AS st_ok, "
        "union_value(a := 2::BIGINT)::UNION(a BIGINT, b VARCHAR) AS u_bad, "
        "union_value(b := 'ok')::UNION(a INTEGER, b TEXT) AS u_ok;"
    )
    temp_views: list[str] = []

    # Act
    widened = [(t1, t2, slt_scoring.widen_type(con, t1, t2), exp_t) for t1, t2, exp_t in cases]
    try:
        views = slt_scoring.prepare_widened_multisource_views(con, {"a": "cmp_a", "b": "cmp_b"}, temp_views)
        rows = con.execute(f"SELECT * FROM {views['a']} UNION ALL SELECT * FROM {views['b']} ORDER BY unique_id").fetchall()
    finally:
        slt_scoring.drop_temp_views(con, temp_views)

    # Assert
    for t1, t2, got, exp_t in widened:
        assert got == exp_t, f"Expected {exp_t} for {t1} + {t2}, got {got}"
    assert len(rows) == 2
    assert rows[0][1:4] == ("{2020-01-01=x}", "{k=2020-01-01}", "{'d': 2020-01-01}")
    assert rows[1][1:4] == ("{42=y}", "{k=42}", "{'d': 42}")
    assert rows[0][4]["a"] == 1
    assert str(rows[0][4]["b"]) == "2020-01-01"
    assert rows[0][4]["c"] is None
    assert rows[1][4] == {"a": 2, "b": None, "c": "hi"}
    assert rows[0][5] == "1"
    assert rows[1][5] == "2"
    assert rows[0][6] == 7
    assert rows[1][6] == "ok"


def test_widen_type_null_base_arrays_and_union_proj_exprs(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify null-base array widening and union_proj_exprs sanitization avoid Catalog/Parser errors."""
    # Arrange
    con = ephemeral_duckdb_con
    cases = [
        ("SQLNULL[]", "DOUBLE[]", "DOUBLE[]"),
        ('"NULL"[]', "DOUBLE[3]", "DOUBLE[]"),
        ("NULL[3]", "DOUBLE[3]", "DOUBLE[3]"),
        ("NULL[3]", "DOUBLE[4]", "DOUBLE[]"),
        ("SQLNULL[2][3]", "DOUBLE[4][3]", "DOUBLE[][3]"),
        ("SQLNULL[]", '"NULL"[]', "VARCHAR[]"),
        ("NULL[3]", "SQLNULL[3]", "VARCHAR[3]"),
        ("NULL[3]", "SQLNULL[4]", "VARCHAR[]"),
        ("SQLNULL[]", "DOUBLE", "VARCHAR"),
        ("SQLNULL[2][3]", "DOUBLE[]", "VARCHAR"),
    ]
    union_cols = {"a": ("a", "SQLNULL[]"), "b": ("b", '"NULL"[]'), "c": ("c", "NULL[3]")}
    con.execute('CREATE TEMP TABLE null_arr_src AS SELECT CAST([NULL] AS "NULL"[]) AS b')

    # Act
    widened = [(t1, t2, slt_scoring.widen_type(con, t1, t2), exp_t) for t1, t2, exp_t in cases]
    exprs = slt_scoring.union_proj_exprs(union_cols, [("b", '"NULL"[]')])
    row = con.execute(f"SELECT {', '.join(exprs)} FROM null_arr_src").fetchone()

    # Assert
    for t1, t2, got, exp_t in widened:
        assert got == exp_t, f"Expected {exp_t} for {t1} + {t2}, got {got}"
    assert exprs == ['NULL::VARCHAR[] AS "a"', 'TRY_CAST("b" AS VARCHAR[]) AS "b"', 'NULL::VARCHAR[3] AS "c"']
    assert row == (None, [None], None)


def test_prepare_widened_multisource_views_distinct_uid_col_widening(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify prepare_widened_multisource_views projects distinct source PKs onto widened uid_col while preserving 3-arg compat."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE uid_l (left_pk INT, fn VARCHAR, vec DOUBLE[3], only_l DATE); "
        "INSERT INTO uid_l VALUES (1, 'Alice', [1.0, 2.0, 3.0], DATE '2020-01-01'); "
        "CREATE TABLE uid_r (vec DOUBLE[4], right_pk VARCHAR, fn VARCHAR, left_pk INT, only_r INT); "
        "INSERT INTO uid_r VALUES ([1.0, 2.0, 3.0, 4.0], 'r1', 'Alice', 999, 7);"
    )
    cfg: dict[str, Any] = {"link_mode": "link_only", "sources": [{"name": "uid_l", "unique_id_col": "left_pk"}, {"name": "uid_r", "unique_id_col": "right_pk"}]}
    tv_uid: list[str] = []
    tv_compat: list[str] = []

    # Act
    try:
        aligned = slt_scoring.prepare_widened_multisource_views(con, {"uid_l": "uid_l", "uid_r": "uid_r"}, tv_uid, cfg=cfg, uid_col="left_pk")
        rows = con.execute(f"SELECT left_pk, right_pk, fn, vec, only_r FROM {aligned['uid_l']} UNION ALL SELECT left_pk, right_pk, fn, vec, only_r FROM {aligned['uid_r']} ORDER BY left_pk").fetchall()
        desc_l = {str(r[0]): str(r[1]).upper() for r in con.execute(f"DESCRIBE {aligned['uid_l']}").fetchall()}
        compat = slt_scoring.prepare_widened_multisource_views(con, {"uid_l": "uid_l", "uid_r": "uid_r"}, tv_compat)
    finally:
        slt_scoring.drop_temp_views(con, tv_uid)
        slt_scoring.drop_temp_views(con, tv_compat)

    # Assert
    assert len(compat) == 2
    assert desc_l["left_pk"] == "VARCHAR"
    assert desc_l["vec"] == "DOUBLE[]"
    assert rows[0][:3] == ("1", None, "Alice")
    assert rows[1][:3] == ("r1", "r1", "Alice")
    assert rows[1][3] == [1.0, 2.0, 3.0, 4.0]
    assert rows[1][4] == 7
    assert con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_wide_v_%'").fetchall() == []


def test_prepare_widened_multisource_views_preserves_present_uid_col(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify _widened_uid_overrides does not overwrite uid_col when all sources already contain it."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE rec_a (sn VARCHAR, rec_id INT); INSERT INTO rec_a VALUES ('Smith', 1); "
        "CREATE TABLE rec_b (sn VARCHAR, rec_id VARCHAR); INSERT INTO rec_b VALUES ('Jones', 'r2'); "
        "CREATE TABLE alt_a (unique_id INT, alt_id VARCHAR, sn VARCHAR); INSERT INTO alt_a VALUES (10, 'a1', 'Smith'); "
        "CREATE TABLE alt_b (unique_id INT, alt_id VARCHAR, sn VARCHAR); INSERT INTO alt_b VALUES (20, 'b2', 'Jones');"
    )
    tv: list[str] = []

    # Act
    try:
        aligned_rec = slt_scoring.prepare_widened_multisource_views(con, {"rec_a": "rec_a", "rec_b": "rec_b"}, tv, cfg={"link_mode": "link_only", "sources": [{"name": "rec_a"}, {"name": "rec_b"}]}, uid_col="rec_id")
        rec_vals = con.execute(f"SELECT rec_id, sn FROM {aligned_rec['rec_a']} UNION ALL SELECT rec_id, sn FROM {aligned_rec['rec_b']} ORDER BY rec_id").fetchall()
        rec_type = {str(r[0]): str(r[1]).upper() for r in con.execute(f"DESCRIBE {aligned_rec['rec_a']}").fetchall()}["rec_id"]

        aligned_alt = slt_scoring.prepare_widened_multisource_views(
            con, {"alt_a": "alt_a", "alt_b": "alt_b"}, tv, cfg={"link_mode": "link_only", "sources": [{"name": "alt_a", "unique_id_col": "unique_id"}, {"name": "alt_b", "unique_id_col": "unique_id"}]}, uid_col="alt_id"
        )
        alt_vals = con.execute(f"SELECT alt_id, unique_id FROM {aligned_alt['alt_a']} UNION ALL SELECT alt_id, unique_id FROM {aligned_alt['alt_b']} ORDER BY alt_id").fetchall()
        alt_type = {str(r[0]): str(r[1]).upper() for r in con.execute(f"DESCRIBE {aligned_alt['alt_a']}").fetchall()}["alt_id"]
    finally:
        slt_scoring.drop_temp_views(con, tv)

    # Assert
    assert rec_type == "VARCHAR"
    assert rec_vals == [("1", "Smith"), ("r2", "Jones")]
    assert alt_type == "VARCHAR"
    assert alt_vals == [("a1", 10), ("b2", 20)]
    assert con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_wide_v_%'").fetchall() == []


def test_build_splink_comparison_preserves_tf_adjustments_and_probs(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify build_splink_comparison preserves term_frequency_adjustments and m/u probabilities across ExactMatch, _STR_M sentinel hoisting, and special comparisons."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE df_tf (unique_id INT, fn VARCHAR, sn VARCHAR, email VARCHAR, dob VARCHAR); INSERT INTO df_tf VALUES (1, 'Alice', 'Smith', 'a@x.com', '1990-01-01'), (2, 'Alice', 'Jones', 'b@x.com', '1991-02-02');")
    cfg: dict[str, Any] = {
        "link_type": "dedupe_only",
        "comparisons": [
            {"comparison_type": "ExactMatch", "column_name": "fn", "term_frequency_adjustments": True},
            {"comparison_type": "JaroWinklerAtThresholds", "column_name": "sn", "score_thresholds": [0.92, 0.88], "term_frequency_adjustments": True, "m_probabilities": [0.7, 0.15, 0.1, 0.05], "u_probabilities": [0.01, 0.04, 0.05, 0.9]},
            {"comparison_type": "EmailComparison", "column_name": "email", "term_frequency_adjustments": True},
            {"comparison_type": "DateOfBirthComparison", "column_name": "dob", "term_frequency_adjustments": True},
        ],
    }

    # Act
    compiled = settings.compile_settings_dict(cfg, sql_dialect=DuckDBAPI())
    linker = predict.create_splink_linker(con, "df_tf", compiled, validate_settings=False)
    tf_chart = training.generate_tf_adjustment_chart(linker, "fn")

    # Assert
    cmps = {c["output_column_name"]: c["comparison_levels"] for c in compiled["comparisons"]}
    assert cmps["fn"][1].get("tf_adjustment_column") == "fn"
    assert cmps["sn"][0].get("is_null_level") is True
    assert "-100" in cmps["sn"][0]["sql_condition"]
    assert cmps["sn"][1].get("tf_adjustment_column") == "sn"
    assert cmps["sn"][1].get("m_probability") == pytest.approx(0.7)
    assert cmps["sn"][1].get("u_probability") == pytest.approx(0.01)
    assert any(lv.get("tf_adjustment_column") == "email" for lv in cmps["email"])
    assert any(lv.get("tf_adjustment_column") == "dob" for lv in cmps["dob"])
    assert isinstance(tf_chart, dict)


def test_custom_level_rejects_subquery_agg_window_and_custom_cmp_validates() -> None:
    """Verify normalize_custom_level_sql rejects subqueries/aggregates/windows and build_splink_comparison('custom', ...) validates via _build_cmp."""
    # Arrange
    bad_sqls = ("l.a IN (SELECT 1)", "EXISTS (SELECT 1)", "count(l.a) > 0", "row_number() OVER () = 1")

    # Act / Assert
    for bad_sql in bad_sqls:
        with pytest.raises(ValueError, match="scalar boolean predicate"):
            settings.normalize_custom_level_sql(bad_sql)
    with pytest.raises(ValueError, match="trailing ELSE"):
        settings.build_splink_comparison("CustomComparison", "fn", comparison_levels=[{"sql_condition": "l.fn = r.fn"}])
    with pytest.raises(ValueError, match="scalar boolean predicate"):
        settings.build_splink_comparison("CustomComparison", "fn", comparison_levels=[{"sql_condition": "count(l.fn) > 0"}, {"sql_condition": "ELSE"}])
    direct = settings.build_splink_comparison("CustomComparison", "fn", comparison_levels=[{"sql_condition": "l.fn = r.fn"}, {"sql_condition": "ELSE"}])
    built = settings.compile_settings_dict({"link_type": "dedupe_only", "comparisons": [direct]})
    assert [lv["sql_condition"] for lv in built["comparisons"][0]["comparison_levels"]] == ['"fn_l" = "fn_r"', "ELSE"]


def test_jaccard_null_level_empty_strings_and_settings_prob_tf_guards(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    """Verify Jaccard empty-string null guard (#13), finite fix-flag & prior clamping (#10/#19), and zero TF weight (#23)."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE jac_tbl (unique_id INT, bio VARCHAR, fn VARCHAR); INSERT INTO jac_tbl VALUES (1, '', 'Alice'), (2, '', 'Alice'), (3, 'hello world', 'Alice');")
    jac_cmp: Any = settings.build_splink_comparison("JaccardAtThresholds", "bio", score_thresholds=[0.9, 0.7]).get_comparison("duckdb")
    null_sql = jac_cmp.as_dict()["comparison_levels"][0]["sql_condition"]

    tf_zero_cfg: dict[str, Any] = {
        "link_type": "dedupe_only",
        "probability_two_random_records_match": 1e-12,
        "comparisons": [
            {
                "output_column_name": "fn",
                "comparison_levels": [
                    {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.1, "fix_m_probability": True, "tf_adjustment_column": "fn", "tf_adjustment_weight": 0.0},
                    {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9, "fix_u_probability": True},
                ],
            },
            settings.build_splink_comparison("JaccardAtThresholds", "bio", score_thresholds=[0.9, 0.7]),
        ],
    }

    # Act
    compiled_low = settings.compile_settings_dict(tf_zero_cfg)
    compiled_high = settings.compile_settings_dict({**tf_zero_cfg, "probability_two_random_records_match": 1.0 - 1e-12})
    scored = slt_scoring.score_pairs_wide(con, compiled_low, tmp_path / "jac_sw", [({"unique_id": 1, "bio": "", "fn": "Alice"}, {"unique_id": 2, "bio": "", "fn": "Alice"})], input_tables={"jac_tbl": "jac_tbl"})
    unfixed_creator = settings._build_comparison_level_creator({"sql_condition": "l.fn = r.fn", "fix_m_probability": True, "fix_u_probability": True}, "fn")
    unfixed_dict = cast("dict[str, Any]", cast("Any", unfixed_creator.get_comparison_level("duckdb")).as_dict())

    # Assert
    assert "-100" not in null_sql
    assert 'length("bio_l") = 0' in null_sql
    assert 'length("bio_r") = 0' in null_sql
    assert compiled_low["probability_two_random_records_match"] == pytest.approx(1e-9)
    assert compiled_high["probability_two_random_records_match"] == pytest.approx(1.0 - 1e-9)
    assert "tf_adjustment_column" not in compiled_low["comparisons"][0]["comparison_levels"][1]
    assert scored[0]["gamma_bio"] == -1
    assert unfixed_dict.get("fix_m_probability") is not True
    assert unfixed_dict.get("fix_u_probability") is not True

    for bad_prob in (True, False, float("nan"), float("inf"), -0.1, 1.0):
        with pytest.raises((ValueError, TypeError)):
            settings._build_comparison_level_creator({"sql_condition": "l.fn = r.fn", "m_probability": bad_prob}, "fn")
        with pytest.raises((ValueError, TypeError)):
            settings.compile_settings({"link_type": "dedupe_only", "probability_two_random_records_match": bad_prob, "comparisons": [_cmp("fn")]})
