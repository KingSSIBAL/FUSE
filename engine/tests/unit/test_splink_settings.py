"""Unit tests for Splink Layer settings compilation, _compat firewall, custom rules, and multi-source type widening."""

from __future__ import annotations

import importlib.metadata
from typing import TYPE_CHECKING, Any, cast

import pytest
import splink.blocking_rule_library as brl
import splink.comparison_library as cl
from splink import DuckDBAPI
from splink.internals.dialects import SplinkDialect

from fused_engine.splink_layer import _compat, cluster, predict, settings, slt_scoring, training
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb


def _cmp(col: str = "name", *, m: float | None = None, u: float | None = None) -> dict[str, Any]:
    ex: dict[str, Any] = {"sql_condition": f'"{col}_l" = "{col}_r"'}
    el: dict[str, Any] = {"sql_condition": "ELSE"}
    if m is not None and u is not None:
        ex.update(m_probability=m, u_probability=u, fix_m_probability=True, fix_u_probability=True)
        el.update(m_probability=1.0 - m, u_probability=1.0 - u, fix_m_probability=True, fix_u_probability=True)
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
    raw_cfg: dict[str, Any] = {
        "link_mode": "dedupe",
        "comparisons": [_cmp("surname", m=0.9, u=0.05)],
        "blocking_rules": [
            {"rule_sql": "l.surname = r.surname", "salting_partitions": 4, "arrays_to_explode": ["sn_arr"]}
        ],
    }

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
    assert (
        settings.normalize_custom_level_sql("address_l.postcode = address_r.postcode")
        == "address_l.postcode = address_r.postcode"
    )
    with pytest.raises(ValueError, match="Invalid table alias"):
        settings.normalize_custom_level_sql("other_tbl.postcode = address_r.postcode")
    with pytest.raises(ValueError, match="scalar boolean predicate"):
        settings.normalize_custom_level_sql(r"l.fn = E'\\' AND l.sn = 'x'")

    lv_clamped = settings._build_comparison_level_creator(
        {"sql_condition": "l.d = r.d", "m_probability": 1e-9, "u_probability": 1.0 - 1e-9}, "d"
    )
    m_val, u_val = _compat.safe_level_probabilities(lv_clamped.get_comparison_level("duckdb"))
    assert m_val is not None
    assert u_val is not None
    assert m_val >= 1e-6
    assert u_val <= 1.0 - 1e-6

    compiled_dict = settings.compile_settings_dict(raw_cfg, sql_dialect=DuckDBAPI())
    assert compiled_dict["link_type"] == "dedupe_only"
    assert compiled_dict["blocking_rules_to_generate_predictions"][0]["arrays_to_explode"] == ["sn_arr"]
    assert (
        getattr(
            settings.create_custom_blocking_rule("l.surname = r.surname", salting_partitions=4),
            "salting_partitions",
            None,
        )
        == 4
    )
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


def test_unnormalized_blocking_rules_rewritten_and_predict_safe(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify custom blocking rules with _l and _r suffixes are normalized to l. and r. table prefixes."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_blocking (unique_id INT, fn VARCHAR, tags VARCHAR[]); INSERT INTO df_blocking VALUES (1, 'Alice', ['x','y']), (2, 'Alice', ['y','z']), (3, 'Bob', ['q']);"
    )
    cfg: dict[str, Any] = {
        "link_type": "dedupe_only",
        "comparisons": [cl.ExactMatch("fn")],
        "blocking_rules": [
            "fn_l = fn_r",
            {"rule_sql": "array_intersect(tags_l, tags_r) > 0"},
            "len(list_intersect(l.tags, r.tags)) > 0",
            "array_has_any(l.tags, r.tags)",
        ],
    }
    con.execute(
        "CREATE TABLE df_arr_edge (unique_id INT, city VARCHAR, tags VARCHAR[]); INSERT INTO df_arr_edge VALUES (1,'NY',['a','b','c']),(2,'NY',['a','b']),(3,'NY',['a','d']),(4,'NY',['z']);"
    )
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
        con,
        "df_blocking",
        {
            "link_type": "dedupe_only",
            "comparisons": [cl.ExactMatch("fn")],
            "blocking_rules": ["array_has_any(l.tags, r.tags)", "len(list_intersect(l.tags, r.tags)) > 0"],
        },
        validate_settings=False,
    )
    pred = linker.inference.predict()
    edge_compiled = settings.compile_settings_dict(
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("city")], "blocking_rules": edge_rules},
        sql_dialect=DuckDBAPI(),
    )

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
        elnk = predict.create_splink_linker(
            con,
            "df_arr_edge",
            {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("city")], "blocking_rules": [erule]},
            validate_settings=False,
        )
        got = sorted((r["unique_id_l"], r["unique_id_r"]) for r in elnk.inference.predict().as_record_list())
        assert got == exp_pairs


def test_prior_only_score_pairs_wide_and_chart_generators(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify score_pairs_wide with comparisons=[] (prior_only_prediction_guard), generate_charts_for_settings, and accuracy charts."""
    # Arrange
    con = ephemeral_duckdb_con
    cfg: dict[str, Any] = {"link_type": "dedupe_only", "probability_two_random_records_match": 0.01, "comparisons": []}
    chart_cfg: dict[str, Any] = {
        "link_type": "dedupe_only",
        "comparisons": [
            _cmp("fn", m=0.9, u=0.05),
            {
                "output_column_name": "addr",
                "comparison_levels": [
                    {"sql_condition": "addr_l.postcode = addr_r.postcode", "m_probability": 0.9, "u_probability": 0.05},
                    {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.95},
                ],
            },
        ],
    }
    lbl_sql = "SELECT 1.0::DOUBLE AS clerical_match_score, TRUE AS found_by_blocking_rules, 4.0::DOUBLE AS match_weight UNION ALL SELECT 0.0::DOUBLE, TRUE, -4.0::DOUBLE"

    # Act
    scored = slt_scoring.score_pairs_wide(
        con, cfg, tmp_path / "prior_wide", [({"unique_id": "1", "fn": "Ada"}, {"unique_id": "2", "fn": "Ada"})]
    )
    charts = training.generate_charts_for_settings(chart_cfg, temp_dir=tmp_path / "charts")
    recs = training.compute_splink_truth_space_from_scored(con, lbl_sql)

    # Assert
    assert len(scored) == 1
    assert isinstance(scored[0]["match_weight"], float)
    assert 0.0 < scored[0]["match_probability"] < 1.0
    assert {"m_u_parameters_chart", "match_weights_chart", "parameter_estimate_comparisons_chart"} <= set(charts)
    for kind in ("precision_recall", "roc", "accuracy", "threshold_selection"):
        spec = training.build_splink_accuracy_chart_from_records(recs, kind)
        assert len(spec) > 0


@pytest.mark.parametrize(
    ("t_l", "t_r", "vals_l", "vals_r"),
    [
        ("DOUBLE[3]", "DOUBLE[]", [1.0, 2.0, 3.0], [1.0, 2.0]),
        ("DOUBLE[3]", "DOUBLE[4]", [1.0, 2.0, 3.0], [1.0, 2.0, 4.0, 5.0]),
    ],
)
def test_widen_type_mixed_and_mismatched_fixed_arrays(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
    tmp_path: Path,
    t_l: str,
    t_r: str,
    vals_l: list[float],
    vals_r: list[float],
) -> None:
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
    wf = slt_scoring.score_pair_waterfall_from_settings(
        con, cfg, tmp_path / "arr_mix_wf", rec_l, rec_r, input_tables=it
    )

    # Assert
    assert slt_scoring._widen_type(con, "FLOAT[3]", "DOUBLE[3]") == "DOUBLE[3]"
    assert len(wide) == 1
    assert isinstance(wide[0].get("match_weight"), float)
    assert wide[0].get("gamma_vec") == 1
    assert isinstance(wf, dict)
    assert "layer" in wf or "encoding" in wf


def test_widen_type_multidim_fixed_arrays_and_multisource_scoring(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify widen_type widens only mismatched nested array dimensions without nullifying inner elements in score_pairs_wide."""
    # Arrange
    con = ephemeral_duckdb_con
    mat_l = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    mat_r = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]
    con.execute(
        "CREATE TABLE md_l (unique_id INT, fn VARCHAR, mat DOUBLE[2][3]); INSERT INTO md_l VALUES (1, 'Alice', [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);"
    )
    con.execute(
        "CREATE TABLE md_r (unique_id INT, fn VARCHAR, mat DOUBLE[4][3]); INSERT INTO md_r VALUES (2, 'Alice', [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]);"
    )
    cfg: dict[str, Any] = {"link_type": "link_only", "comparisons": [cl.ExactMatch("fn")]}

    # Act
    wide = slt_scoring.score_pairs_wide(
        con,
        cfg,
        tmp_path / "md_sw",
        [
            (
                {"unique_id": 1, "fn": "Alice", "mat": mat_l, "source_dataset": "md_l"},
                {"unique_id": 2, "fn": "Alice", "mat": mat_r, "source_dataset": "md_r"},
            )
        ],
        input_tables={"md_l": "md_l", "md_r": "md_r"},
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


def test_multisource_widening_in_blocking_counts_prior_and_n_largest_blocks(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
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
    counts = training.count_splink_comparisons_from_blocking_rules(
        con, ["mw_a", "mw_b"], ["l.fn = r.fn"], link_type="link_only"
    )
    prior = training.estimate_probability_two_random_records_match(
        con, "mw_a", "l.fn = r.fn", input_tables={"a": "mw_a", "b": "mw_b"}, link_type="link_only"
    )
    largest = training.compute_splink_n_largest_blocks(con, ["mw_a", "mw_b"], "l.vec = r.vec", "vec IS NOT NULL", 1)
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name = 'result_df'"
        ).fetchall()
    ]

    # Assert
    assert counts[0]["marginal_comparison_count"] == 1
    assert prior == pytest.approx(0.25)
    assert largest[0] == ("[1.0, 2.0, 3.0, 4.0]", 2)
    assert leaked == []


def test_widen_type_incompatible_families_and_value_preservation(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify widen_type falls back to VARCHAR on incompatible type families and preserves values in blocking counts and n_largest_blocks."""
    # Arrange
    con = ephemeral_duckdb_con
    incompatible = [
        ("DATE", "INTEGER"),
        ("DATE", "DOUBLE"),
        ("TIMESTAMP", "INTEGER"),
        ("UUID", "VARCHAR"),
        ("STRUCT(a INT)", "VARCHAR"),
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
        ("DATE[2]", "INT[2]", "VARCHAR[2]"),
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
    counts = training.count_splink_comparisons_from_blocking_rules(
        con, ["inc_a", "inc_b"], ["l.code = r.code"], link_type="link_only"
    )
    blocks_dt = dict(
        training.compute_splink_n_largest_blocks(
            con, ["inc_a", "inc_b"], "l.dt = r.dt", "dt IS NOT NULL", 1, n_largest=10
        )
    )
    blocks_code = dict(
        training.compute_splink_n_largest_blocks(
            con, ["inc_a", "inc_b"], "l.code = r.code", "code IS NOT NULL", 1, n_largest=10
        )
    )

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
        ("UNION(a INT, b VARCHAR)[]", "UNION(a BIGINT, b VARCHAR)[]", "VARCHAR[]"),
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
        rows = con.execute(
            f"SELECT * FROM {views['a']} UNION ALL SELECT * FROM {views['b']} ORDER BY unique_id"
        ).fetchall()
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


def test_f015_widen_type_preserves_array_dims_on_incompatible_elements(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """F-015: widen_type preserves matching array dimensions as VARCHAR[...] when element types are incompatible."""
    con = ephemeral_duckdb_con
    assert slt_scoring.widen_type(con, "INTEGER[]", "VARCHAR[]") == "VARCHAR[]"
    assert slt_scoring.widen_type(con, "DATE[2]", "INT[2]") == "VARCHAR[2]"
    assert slt_scoring.widen_type(con, "INT[2]", "VARCHAR[3]") == "VARCHAR[]"
    assert slt_scoring.widen_type(con, "INT[][3]", "VARCHAR[][3]") == "VARCHAR[][3]"
    assert slt_scoring.widen_type(con, "INT[]", "VARCHAR") == "VARCHAR"

    con.execute(
        "CREATE TABLE arr_a AS SELECT 1 AS unique_id, [101, 102]::INTEGER[] AS tags; "
        "CREATE TABLE arr_b AS SELECT 2 AS unique_id, ['102', 'abc']::VARCHAR[] AS tags;"
    )
    temp_views: list[str] = []
    try:
        views = slt_scoring.prepare_widened_multisource_views(con, {"a": "arr_a", "b": "arr_b"}, temp_views)
        inter = con.execute(
            f"SELECT list_intersect(l.tags, r.tags) FROM {views['a']} l CROSS JOIN {views['b']} r"
        ).fetchone()
        assert inter == (["102"],)
    finally:
        slt_scoring.drop_temp_views(con, temp_views)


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


def test_prepare_widened_multisource_views_distinct_uid_col_widening(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify prepare_widened_multisource_views projects distinct source PKs onto widened uid_col while preserving 3-arg compat."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE uid_l (left_pk INT, fn VARCHAR, vec DOUBLE[3], only_l DATE); "
        "INSERT INTO uid_l VALUES (1, 'Alice', [1.0, 2.0, 3.0], DATE '2020-01-01'); "
        "CREATE TABLE uid_r (vec DOUBLE[4], right_pk VARCHAR, fn VARCHAR, left_pk INT, only_r INT); "
        "INSERT INTO uid_r VALUES ([1.0, 2.0, 3.0, 4.0], 'r1', 'Alice', 999, 7);"
    )
    cfg: dict[str, Any] = {
        "link_mode": "link_only",
        "sources": [{"name": "uid_l", "unique_id_col": "left_pk"}, {"name": "uid_r", "unique_id_col": "right_pk"}],
    }
    tv_uid: list[str] = []
    tv_compat: list[str] = []

    # Act
    try:
        aligned = slt_scoring.prepare_widened_multisource_views(
            con, {"uid_l": "uid_l", "uid_r": "uid_r"}, tv_uid, cfg=cfg, uid_col="left_pk"
        )
        rows = con.execute(
            f"SELECT left_pk, right_pk, fn, vec, only_r FROM {aligned['uid_l']} UNION ALL SELECT left_pk, right_pk, fn, vec, only_r FROM {aligned['uid_r']} ORDER BY left_pk"
        ).fetchall()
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
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_wide_v_%'"
        ).fetchall()
        == []
    )


def test_prepare_widened_multisource_views_preserves_present_uid_col(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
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
        aligned_rec = slt_scoring.prepare_widened_multisource_views(
            con,
            {"rec_a": "rec_a", "rec_b": "rec_b"},
            tv,
            cfg={"link_mode": "link_only", "sources": [{"name": "rec_a"}, {"name": "rec_b"}]},
            uid_col="rec_id",
        )
        rec_vals = con.execute(
            f"SELECT rec_id, sn FROM {aligned_rec['rec_a']} UNION ALL SELECT rec_id, sn FROM {aligned_rec['rec_b']} ORDER BY rec_id"
        ).fetchall()
        rec_type = {str(r[0]): str(r[1]).upper() for r in con.execute(f"DESCRIBE {aligned_rec['rec_a']}").fetchall()}[
            "rec_id"
        ]

        aligned_alt = slt_scoring.prepare_widened_multisource_views(
            con,
            {"alt_a": "alt_a", "alt_b": "alt_b"},
            tv,
            cfg={
                "link_mode": "link_only",
                "sources": [
                    {"name": "alt_a", "unique_id_col": "unique_id"},
                    {"name": "alt_b", "unique_id_col": "unique_id"},
                ],
            },
            uid_col="alt_id",
        )
        alt_vals = con.execute(
            f"SELECT alt_id, unique_id FROM {aligned_alt['alt_a']} UNION ALL SELECT alt_id, unique_id FROM {aligned_alt['alt_b']} ORDER BY alt_id"
        ).fetchall()
        alt_type = {str(r[0]): str(r[1]).upper() for r in con.execute(f"DESCRIBE {aligned_alt['alt_a']}").fetchall()}[
            "alt_id"
        ]
    finally:
        slt_scoring.drop_temp_views(con, tv)

    # Assert
    assert rec_type == "VARCHAR"
    assert rec_vals == [("1", "Smith"), ("r2", "Jones")]
    assert alt_type == "VARCHAR"
    assert alt_vals == [("a1", 10), ("b2", 20)]
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_wide_v_%'"
        ).fetchall()
        == []
    )


def test_build_splink_comparison_preserves_tf_adjustments_and_probs(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify build_splink_comparison preserves term_frequency_adjustments and m/u probabilities across ExactMatch, _STR_M sentinel hoisting, and special comparisons."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_tf (unique_id INT, fn VARCHAR, sn VARCHAR, email VARCHAR, dob VARCHAR); INSERT INTO df_tf VALUES (1, 'Alice', 'Smith', 'a@x.com', '1990-01-01'), (2, 'Alice', 'Jones', 'b@x.com', '1991-02-02');"
    )
    cfg: dict[str, Any] = {
        "link_type": "dedupe_only",
        "comparisons": [
            {"comparison_type": "ExactMatch", "column_name": "fn", "term_frequency_adjustments": True},
            {
                "comparison_type": "JaroWinklerAtThresholds",
                "column_name": "sn",
                "score_thresholds": [0.92, 0.88],
                "term_frequency_adjustments": True,
                "m_probabilities": [0.7, 0.15, 0.1, 0.05],
                "u_probabilities": [0.01, 0.04, 0.05, 0.9],
            },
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
        settings.build_splink_comparison(
            "CustomComparison",
            "fn",
            comparison_levels=[{"sql_condition": "count(l.fn) > 0"}, {"sql_condition": "ELSE"}],
        )
    direct = settings.build_splink_comparison(
        "CustomComparison", "fn", comparison_levels=[{"sql_condition": "l.fn = r.fn"}, {"sql_condition": "ELSE"}]
    )
    built = settings.compile_settings_dict({"link_type": "dedupe_only", "comparisons": [direct]})
    assert [lv["sql_condition"] for lv in built["comparisons"][0]["comparison_levels"]] == ['"fn_l" = "fn_r"', "ELSE"]


def test_jaccard_null_level_empty_strings_and_settings_prob_tf_guards(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify Jaccard empty-string null guard (#13), finite fix-flag & prior clamping (#10/#19), and zero TF weight (#23)."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE jac_tbl (unique_id INT, bio VARCHAR, fn VARCHAR); INSERT INTO jac_tbl VALUES (1, '', 'Alice'), (2, '', 'Alice'), (3, 'hello world', 'Alice');"
    )
    jac_cmp: Any = settings.build_splink_comparison(
        "JaccardAtThresholds", "bio", score_thresholds=[0.9, 0.7]
    ).get_comparison("duckdb")
    null_sql = jac_cmp.as_dict()["comparison_levels"][0]["sql_condition"]

    tf_zero_cfg: dict[str, Any] = {
        "link_type": "dedupe_only",
        "probability_two_random_records_match": 1e-12,
        "comparisons": [
            {
                "output_column_name": "fn",
                "comparison_levels": [
                    {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
                    {
                        "sql_condition": '"fn_l" = "fn_r"',
                        "m_probability": 0.9,
                        "u_probability": 0.1,
                        "fix_m_probability": True,
                        "tf_adjustment_column": "fn",
                        "tf_adjustment_weight": 0.0,
                    },
                    {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9, "fix_u_probability": True},
                ],
            },
            settings.build_splink_comparison("JaccardAtThresholds", "bio", score_thresholds=[0.9, 0.7]),
        ],
    }

    # Act
    compiled_low = settings.compile_settings_dict(tf_zero_cfg)
    compiled_high = settings.compile_settings_dict({**tf_zero_cfg, "probability_two_random_records_match": 1.0 - 1e-12})
    scored = slt_scoring.score_pairs_wide(
        con,
        compiled_low,
        tmp_path / "jac_sw",
        [({"unique_id": 1, "bio": "", "fn": "Alice"}, {"unique_id": 2, "bio": "", "fn": "Alice"})],
        input_tables={"jac_tbl": "jac_tbl"},
    )
    unfixed_creator = settings._build_comparison_level_creator(
        {"sql_condition": "l.fn = r.fn", "fix_m_probability": True, "fix_u_probability": True}, "fn"
    )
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
            settings.compile_settings(
                {
                    "link_type": "dedupe_only",
                    "probability_two_random_records_match": bad_prob,
                    "comparisons": [_cmp("fn")],
                }
            )


def test_t5_01_non_string_column_type_restores_tf_adjustment_column(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify T5-01: _unwrap_exact_null_casts restores tf_adjustment_column on BIGINT/numeric columns across fuzzy, email, name, postcode, and forename/surname builders."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE zip_tf (unique_id INT, zip_code BIGINT); INSERT INTO zip_tf VALUES (1, 10001), (2, 10001), (3, 90210), (4, 90210), (5, 90210);"
    )
    specs: list[tuple[str, str, dict[str, Any], set[str]]] = [
        ("jaro_winkler", "zip_code", {"column_type": "BIGINT", "term_frequency_adjustments": True}, {"zip_code"}),
        ("EmailComparison", "acct_num", {"column_type": "BIGINT", "term_frequency_adjustments": True}, {"acct_num"}),
        ("NameComparison", "num_name", {"column_type": "BIGINT", "term_frequency_adjustments": True}, {"num_name"}),
        (
            "PostcodeComparison",
            "postal_int",
            {"column_type": "BIGINT", "term_frequency_adjustments": True},
            {"postal_int"},
        ),
        (
            "ForenameSurnameComparison",
            "fn_code",
            {
                "surname_col_name": "sn_code",
                "column_type": "BIGINT",
                "surname_column_type": "BIGINT",
                "term_frequency_adjustments": True,
            },
            {"fn_code", "sn_code"},
        ),
    ]
    for ctype, col, kw, exp_tf_cols in specs:
        d = settings.build_splink_comparison(ctype, col, **kw).create_comparison_dict("duckdb")
        got_tf = {str(lv["tf_adjustment_column"]) for lv in d["comparison_levels"] if lv.get("tf_adjustment_column")}
        assert got_tf == exp_tf_cols

    cfg = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [
                {
                    "comparison_type": "jaro_winkler",
                    "column_name": "zip_code",
                    "column_type": "BIGINT",
                    "term_frequency_adjustments": True,
                }
            ],
        },
        sql_dialect=DuckDBAPI(),
    )
    scored = slt_scoring.score_pairs_wide(
        con,
        cfg,
        tmp_path / "t5_01_sw",
        [
            ({"unique_id": 1, "zip_code": 10001}, {"unique_id": 2, "zip_code": 10001}),
            ({"unique_id": 3, "zip_code": 90210}, {"unique_id": 4, "zip_code": 90210}),
        ],
        input_tables={"zip_tf": "zip_tf"},
    )
    assert scored[0]["match_weight"] > scored[1]["match_weight"]


def test_t5_05_p2_a5_01_pa2_a5_04_and_pa1_a5_08_settings_and_sanitizer(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify T5-05 scalar zero thresholds, P2-A5-01 _l/_r-suffixed columns, PA2-A5-04 YAML/em_convergence guards, and PA1-A5-08 _sanitize_sbl_sources."""
    con = ephemeral_duckdb_con
    # T5-05: scalar 0 / 0.0 thresholds preserved across all five comparison builders
    lev0 = settings.build_splink_comparison(
        "LevenshteinAtThresholds", "sn", distance_thresholds=0
    ).create_comparison_dict("duckdb")
    pw0 = settings.build_splink_comparison(
        "PairwiseStringDistanceFunctionAtThresholds", "sn", distance_function_name="levenshtein", distance_thresholds=0
    ).create_comparison_dict("duckdb")
    df0 = settings.build_splink_comparison(
        "DistanceFunctionAtThresholds", "sn", distance_function_name="levenshtein", distance_thresholds=0
    ).create_comparison_dict("duckdb")
    cos0 = settings.build_splink_comparison(
        "CosineSimilarityAtThresholds", "vec", score_thresholds=0.0
    ).create_comparison_dict("duckdb")
    assert len(lev0["comparison_levels"]) == 4
    assert "<= 0" in str(lev0["comparison_levels"][2]["sql_condition"])
    assert any("<= 0" in str(lv.get("sql_condition")) for lv in pw0["comparison_levels"])
    assert any("<= 0" in str(lv.get("sql_condition")) for lv in df0["comparison_levels"])
    assert any(">= 0.0" in str(lv.get("sql_condition")) for lv in cos0["comparison_levels"])
    arr0 = settings.build_splink_comparison("ArrayIntersectAtSizes", "tags", size_thresholds=0).create_comparison_dict(
        "duckdb"
    )
    assert any(">= 0" in str(lv.get("sql_condition")) for lv in arr0["comparison_levels"])

    # P2-A5-01: l.<col_l> / r.<col_r> table-qualified columns ending in _l/_r append side suffix cleanly
    assert settings.normalize_custom_level_sql("l.code_l = r.code_l") == '"code_l_l" = "code_l_r"'
    assert settings.normalize_custom_level_sql("l.val_r = r.val_r") == '"val_r_l" = "val_r_r"'
    con.execute(
        "CREATE TABLE sfx_tbl (unique_id INT, code_l VARCHAR); INSERT INTO sfx_tbl VALUES (1, 'X1'), (2, 'X1');"
    )
    sfx_cfg = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [
                {
                    "comparison_type": "CustomComparison",
                    "column_name": "code_l",
                    "comparison_levels": [{"sql_condition": "l.code_l = r.code_l"}, {"sql_condition": "ELSE"}],
                }
            ],
        }
    )
    sfx_lnk = predict.create_splink_linker(con, "sfx_tbl", sfx_cfg, validate_settings=False)
    assert len(sfx_lnk.inference.predict().as_record_list()) == 1

    # PA2-A5-04: uppercase .YAML supported, empty YAML raises ValueError, NaN/inf/<=0 em_convergence rejected
    upper_yaml = tmp_path / "MODEL.YAML"
    upper_yaml.write_text(
        "link_type: dedupe_only\ncomparisons:\n  - column_name: fn\n    comparison_type: ExactMatch\n", encoding="utf-8"
    )
    assert settings.compile_settings_dict(upper_yaml)["link_type"] == "dedupe_only"
    empty_yaml = tmp_path / "EMPTY.YAML"
    empty_yaml.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        settings.compile_settings_dict(empty_yaml)
    for bad_emc in (float("nan"), float("inf"), float("-inf"), 0.0, -1e-4, True):
        with pytest.raises(ValueError, match="em_convergence"):
            settings.compile_settings(
                {"link_type": "dedupe_only", "em_convergence": bad_emc, "comparisons": [_cmp("fn")]}
            )

    # PA1-A5-08: _sanitize_sbl_sources deduplicates, guards empty string, and maps unknown/NULL to NULL (never 's_0')
    assert cluster._sanitize_sbl_sources([], "src") == ([], "src")
    assert cluster._sanitize_sbl_sources(["alpha", "alpha", "", "beta_2"], "src_expr") == (
        ["alpha", "beta_2"],
        "NULLIF(src_expr, '')",
    )
    safe_s, case_sql = cluster._sanitize_sbl_sources(["crm-a", "crm-a", "erp.b"], "src_expr")
    assert safe_s == ["s_0", "s_1"]
    assert "ELSE NULL END" in case_sql
    assert "ELSE 's_0'" not in case_sql


def test_settings_datetime_geo_config_inputs_and_validation_branches() -> None:
    """Cover datetime, distance-km, JSON/YAML/model_dump config parsers, block_on dicts, and validation error branches."""
    from types import SimpleNamespace

    import splink.comparison_level_library as cll

    dt_cmp = settings.build_splink_comparison(
        "AbsoluteDateDifferenceAtThresholds", "dob", thresholds=[10], metrics="day", datetime_format="%Y-%m-%d"
    ).create_comparison_dict("duckdb")
    tm_cmp = settings.build_splink_comparison(
        "AbsoluteTimeDifferenceAtThresholds", "ts", thresholds=[30, 120], metrics=["second", "minute"]
    ).create_comparison_dict("duckdb")
    km_cmp = settings.build_splink_comparison(
        "DistanceInKMAtThresholds", "lat", long_col="lon", km_thresholds=[2.5, 10.0]
    ).create_comparison_dict("duckdb")
    assert len(dt_cmp["comparison_levels"]) == 4
    assert len(tm_cmp["comparison_levels"]) == 5
    assert len(km_cmp["comparison_levels"]) == 4

    json_cfg = '{"link_type": "dedupe_only", "linker_uid": "u1", "blocking_rules": [{"columns": ["fn"]}, {"rule_sql": "1 > array_length(list_intersect(l.tags, r.tags))"}], "comparisons": [{"comparison_levels": []}]}'
    with pytest.raises(ValueError, match="output_column_name"):
        settings.compile_settings(json_cfg)

    yaml_str = "link_type: dedupe_only\nlinker_uid: u1\nblocking_rules:\n  - columns: fn\n  - blocking_rule: l.sn = r.sn\n    enabled: false\ncomparisons:\n  - output_column_name: fn\n    comparison_levels:\n      - is_null_level: true\n      - sql_condition: l.fn = r.fn\n        tf_adjustment: true\n        tf_minimum_u_value: 0.001\n        disable_tf_exact_match_detection: true\n      - sql_condition: ELSE\n"
    compiled_yaml = settings.compile_settings_dict(yaml_str)
    assert compiled_yaml["linker_uid"] == "u1"
    assert len(compiled_yaml["blocking_rules_to_generate_predictions"]) == 1

    model_obj = SimpleNamespace(
        model_dump=lambda: {
            "link_type": "dedupe_only",
            "comparisons": [
                SimpleNamespace(
                    output_column_name="fn",
                    comparison_description="d",
                    comparison_levels=[cll.CustomLevel("l.fn = r.fn"), SimpleNamespace(sql_condition="ELSE")],
                )
            ],
        }
    )
    assert settings.compile_settings_dict(model_obj)["comparisons"][0]["output_column_name"] == "fn"

    for bad_call in (
        lambda: settings.build_splink_comparison("UnknownMetricXYZ", "fn"),
        lambda: settings.build_splink_comparison("DistanceInKMAtThresholds", "lat"),
        lambda: settings.build_splink_comparison("ForenameSurnameComparison", "fn"),
        lambda: settings.build_splink_comparison(
            "PairwiseStringDistanceFunctionAtThresholds", "fn", distance_function_name="bad"
        ),
        lambda: settings.build_splink_comparison("DistanceFunctionAtThresholds", "fn", distance_function_name="bad;fn"),
        lambda: settings.build_splink_comparison(
            "AbsoluteDateDifferenceAtThresholds", "dob", datetime_format="bad'fmt"
        ),
        lambda: settings.build_splink_comparison("AbsoluteDateDifferenceAtThresholds", "dob", metrics="decade"),
        lambda: settings.build_splink_comparison("LevenshteinAtThresholds", "fn", distance_thresholds=[True]),
        lambda: settings.compile_settings(12345),
        lambda: settings.compile_settings(
            {"link_type": "dedupe_only", "unique_id_column_name": "bad-id", "comparisons": [_cmp("fn")]}
        ),
        lambda: settings.compile_settings(
            {"link_type": "dedupe_only", "blocking_rules": [""], "comparisons": [_cmp("fn")]}
        ),
        lambda: settings.compile_settings(
            {"link_type": "dedupe_only", "blocking_rules": [123], "comparisons": [_cmp("fn")]}
        ),
        lambda: settings._build_cmp(123),
        lambda: settings._build_comparison_level_creator(123, "fn"),
        lambda: settings._validate_tf_col(123),
        lambda: settings._validate_tf_col("bad;col"),
    ):
        with pytest.raises((ValueError, TypeError)):
            bad_call()


def test_w3_s5_01_prior_only_predict_wide_eval_and_incremental(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify W3-S5-01 comparisons=[] prior-only scoring across chunk, pool, waterfall, wide, holdout/eval, and incremental scoring."""
    from fused_engine.cluster import incremental_scoring as inc_sc

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE pr_a (unique_id INT, fn VARCHAR); INSERT INTO pr_a VALUES (1, 'Ada'), (2, 'Ada'), (3, 'Bob'); "
        "CREATE TABLE pr_b (unique_id INT, fn VARCHAR); INSERT INTO pr_b VALUES (10, 'Ada'), (20, 'Carol'); "
        "CREATE TABLE pr_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); INSERT INTO pr_lbl VALUES (1, 2, 1.0), (1, 3, 0.0);"
    )
    cfg_1 = {
        "link_type": "dedupe_only",
        "probability_two_random_records_match": 0.2,
        "comparisons": [],
        "blocking_rules_to_generate_predictions": ["l.fn = r.fn"],
    }
    cfg_2 = {
        "link_type": "link_only",
        "probability_two_random_records_match": 0.2,
        "comparisons": [],
        "blocking_rules_to_generate_predictions": ["l.fn = r.fn"],
    }
    lnk1 = predict.create_splink_linker(con, {"a": "pr_a"}, cfg_1, tmp_path / "pr1", validate_settings=False)
    lnk2 = predict.create_splink_linker(
        con, {"a": "pr_a", "b": "pr_b"}, cfg_2, tmp_path / "pr2", validate_settings=False
    )

    b1 = predict.compute_blocked_pairs_for_chunk(lnk1, (1, 1), (1, 1), tmp_path / "b1.parquet")
    s1 = predict.score_blocked_pairs_chunk(lnk1, b1, tmp_path / "s1.parquet", threshold_match_weight=-10.0)
    s1_empty = predict.score_blocked_pairs_chunk(lnk1, b1, tmp_path / "s1_hi.parquet", threshold_match_weight=0.0)
    b2 = predict.compute_blocked_pairs_for_chunk(lnk2, (1, 1), (1, 1), tmp_path / "b2.parquet")
    s2 = predict.score_blocked_pairs_chunk(lnk2, b2, tmp_path / "s2.parquet", threshold_match_weight=-10.0)
    p1 = predict.score_pool_pairs(lnk1, b1, tmp_path / "p1.parquet", threshold_match_weight=-10.0)
    p2 = predict.score_pool_pairs(lnk2, b2, tmp_path / "p2.parquet", threshold_match_weight=-10.0)

    r1 = con.read_parquet(str(s1)).fetchall()
    assert len(r1) == 1
    assert r1[0][0] == pytest.approx(-2.0)
    assert r1[0][1] == pytest.approx(0.2)
    assert con.read_parquet(str(s1_empty)).fetchall() == []
    assert len(con.read_parquet(str(s2)).fetchall()) == 2
    assert len(con.read_parquet(str(p1)).fetchall()) == 1
    assert len(con.read_parquet(str(p2)).fetchall()) == 2

    wf = slt_scoring.score_pair_waterfall(lnk1, {"unique_id": 1, "fn": "Ada"}, {"unique_id": 2, "fn": "Ada"})
    micro = slt_scoring._score_wide_microbatches(
        lnk1,
        [({"unique_id": 1, "fn": "Ada"}, {"unique_id": 2, "fn": "Ada"})],
        {"unique_id": None, "fn": None},
        "unique_id",
    )
    ho = training.score_holdout_labels_with_linker(lnk1, "pr_lbl")
    ev = training.evaluate_thresholds_from_labels(lnk1, "pr_lbl")
    assert isinstance(wf, dict)
    assert micro[("__fuse_l_0", "__fuse_r_0")]["match_weight"] == pytest.approx(-2.0)
    assert ho[0]["match_weight"] == pytest.approx(-2.0)
    assert len(ev) >= 1

    new_sdf = lnk1._db_api.register(
        con.sql("SELECT 4 AS unique_id, 'delta' AS source_dataset, 'Ada' AS fn UNION ALL SELECT 5, 'delta', 'Ada'"),
        table_name="__splink__inc_pr_t",
    )
    try:
        assert inc_sc._run_splink_predict_calls(lnk1, {"a": "pr_a"}, new_sdf, 2, threshold_weight=0.0) == (None, None)
        w_sdf, bt_sdf = inc_sc._run_splink_predict_calls(lnk1, {"a": "pr_a"}, new_sdf, 2, threshold_weight=-5.0)
        assert w_sdf is not None
        assert bt_sdf is not None
        assert len(w_sdf.as_record_list()) == 1
        assert len(bt_sdf.as_record_list()) == 4
        _compat.drop_sdfs(w_sdf, bt_sdf, force=True, evict_linker=lnk1)
    finally:
        _compat.drop_sdfs(new_sdf, force=True, evict_linker=lnk1)


def test_w3_r2_incremental_scoring_omits_matching_and_intermediate_cols(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify incremental scoring settings and _run_splink_predict_calls omit matching and intermediate columns by default."""
    from fused_engine.cluster import incremental_scoring as inc_sc

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE inc_ret_a (unique_id INT, fn VARCHAR); INSERT INTO inc_ret_a VALUES (1, 'Ada'), (2, 'Ada');"
    )
    fb_s = inc_sc._build_fallback_splink_settings(
        {"fn": ("fn", "VARCHAR")}, [{"unique_id": 4, "fn": "Ada"}], link_type="dedupe_only", uid_col="unique_id"
    )
    prep_s = inc_sc._prepare_linker_settings(
        {
            "comparisons": fb_s["comparisons"],
            "retain_matching_columns": True,
            "retain_intermediate_calculation_columns": True,
        },
        {"fn": ("fn", "VARCHAR")},
        [{"unique_id": 4, "fn": "Ada"}],
        None,
        is_ms=False,
        n_ex=1,
        uid_col="unique_id",
    )
    assert fb_s["retain_matching_columns"] is False
    assert fb_s["retain_intermediate_calculation_columns"] is False
    assert prep_s is not None
    assert prep_s["retain_matching_columns"] is False
    assert prep_s["retain_intermediate_calculation_columns"] is False

    lnk_ret = predict.create_splink_linker(
        con,
        {"a": "inc_ret_a"},
        {
            "link_type": "dedupe_only",
            "comparisons": [cl.ExactMatch("fn")],
            "blocking_rules_to_generate_predictions": ["l.fn = r.fn"],
            "retain_matching_columns": True,
            "retain_intermediate_calculation_columns": True,
        },
        tmp_path / "inc_ret",
        validate_settings=False,
    )
    inc_new = lnk_ret._db_api.register(
        con.sql("SELECT 4 AS unique_id, 'Ada' AS fn UNION ALL SELECT 5, 'Ada'"), table_name="__splink__inc_ret_t"
    )
    try:
        w_ret, bt_ret = inc_sc._run_splink_predict_calls(
            lnk_ret, {"a": "inc_ret_a"}, inc_new, 2, threshold_weight=-10.0
        )
        assert w_ret is not None
        assert bt_ret is not None
        for sdf_out in (w_ret, bt_ret):
            assert {"fn_l", "fn_r", "gamma_fn", "bf_fn"}.isdisjoint(con.table(sdf_out.physical_name).columns)
        _compat.drop_sdfs(w_ret, bt_ret, force=True, evict_linker=lnk_ret)
    finally:
        _compat.drop_sdfs(inc_new, force=True, evict_linker=lnk_ret)


def test_w3_s5_01_check_splink_compat_ast_bans_mutations_and_settings_obj(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify tools/check_splink_compat.py bans splink.* writes/setattr everywhere and bans _settings_obj outside _compat.py."""
    import importlib
    import sys
    from types import SimpleNamespace

    tools_dir = str(
        next(
            p / "tools"
            for p in type(tmp_path)(__file__).resolve().parents
            if (p / "tools" / "check_splink_compat.py").is_file()
        )
    )
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    mod: Any = importlib.import_module("check_splink_compat")

    assert mod._lookup_splink_symbol("") is None
    assert mod._lookup_splink_symbol("os.path") is None
    assert mod._lookup_splink_symbol("splink.no_such_pkg_a.no_such_pkg_b") is None
    assert mod._lookup_splink_symbol("splink.Linker") is not None

    pkg = tmp_path / "pkg"
    (pkg / "splink_layer").mkdir(parents=True)
    (pkg / "splink_layer" / "_compat.py").write_text(
        "import builtins\nimport os\nimport splink\nimport splink.internals.misc as _m\n"
        "from splink import *\nfrom splink import Linker\nfrom os import path\nfrom . import sibling\n"
        "def bad_patch(lnk):\n"
        "    splink.Linker.patched = 1\n"
        "    builtins.setattr(_m, 'x', 2)\n"
        "    delattr(splink.Linker, 'x')\n"
        "    delattr(lnk._settings_obj, 'x')\n"
        "    lnk._settings_obj = None\n"
        "    lnk._settings_obj._retain_matching_columns = False\n"
        "    lnk._settings_obj.sub.flag = True\n"
        "    setattr(lnk, '_settings_obj', None)\n"
        "    ok_a = lnk._settings_obj\n"
        "    ok_b = getattr(lnk, '_settings_obj', None)\n"
        "    ok_c = getattr(lnk, 'other_attr', None)\n"
        "    ok_d = getattr()\n"
        "    return ok_a, ok_b, ok_c, ok_d\n",
        encoding="utf-8",
    )
    (pkg / "feature.py").write_text(
        "import builtins\nimport splink\nimport splink.internals\nimport splink.internals.misc as _im\nimport splink.no_such_mod\n"
        "from splink import Linker, no_such_sym\nfrom splink.no_such_mod import X\n"
        "import splink.comparison_library as cl\n"
        "def bad_feat(lnk):\n"
        "    a = lnk._settings_obj\n"
        "    b = getattr(lnk, '_settings_obj', None)\n"
        "    b2 = builtins.hasattr(lnk, '_settings_obj')\n"
        "    c = _im.ascii_uid\n"
        "    d = splink.no_such_attr\n"
        "    e = splink.block_on('fn')\n"
        "    f = cl.ExactMatch('fn', bogus_kw=1)\n"
        "    return a, b, b2, c, d, e, f\n",
        encoding="utf-8",
    )
    issues = mod.scan_splink_compat(pkg)
    expected_issues = sorted(
        [
            "feature.py:3: forbidden splink.internals import 'splink.internals' outside splink_layer/_compat.py",
            "feature.py:4: forbidden splink.internals import 'splink.internals.misc' outside splink_layer/_compat.py",
            "feature.py:5: missing Splink module 'splink.no_such_mod'",
            "feature.py:6: missing Splink symbol 'splink.no_such_sym'",
            "feature.py:7: missing Splink module 'splink.no_such_mod'",
            "feature.py:10: forbidden '_settings_obj' access outside splink_layer/_compat.py",
            "feature.py:11: forbidden '_settings_obj' access outside splink_layer/_compat.py",
            "feature.py:12: forbidden '_settings_obj' access outside splink_layer/_compat.py",
            "feature.py:13: forbidden splink.internals access 'splink.internals.misc.ascii_uid' outside splink_layer/_compat.py",
            "feature.py:14: missing Splink attribute 'splink.no_such_attr'",
            "feature.py:16: unsupported keyword argument 'bogus_kw' in call to 'splink.comparison_library.ExactMatch'",
            "splink_layer/_compat.py:10: forbidden mutation of Splink attribute 'splink.Linker.patched'",
            "splink_layer/_compat.py:10: missing Splink attribute 'splink.Linker.patched'",
            "splink_layer/_compat.py:11: forbidden setattr on Splink object 'splink.internals.misc'",
            "splink_layer/_compat.py:12: forbidden delattr on Splink object 'splink.Linker'",
            "splink_layer/_compat.py:13: forbidden delattr on '_settings_obj'",
            "splink_layer/_compat.py:14: forbidden mutation of '_settings_obj'",
            "splink_layer/_compat.py:15: forbidden mutation of '_settings_obj' attribute '_retain_matching_columns'",
            "splink_layer/_compat.py:16: forbidden mutation of '_settings_obj' attribute 'flag'",
            "splink_layer/_compat.py:17: forbidden setattr on '_settings_obj'",
        ]
    )
    assert issues == expected_issues
    ok_dir = tmp_path / "ok_pkg"
    ok_dir.mkdir()
    (ok_dir / "clean.py").write_text(
        "import splink\nx = splink.SettingsCreator(link_type='dedupe_only')\n", encoding="utf-8"
    )
    assert mod.scan_splink_compat(ok_dir) == []
    monkeypatch.setattr(mod, "_DEFAULT_TARGET_DIR", ok_dir)
    assert mod.main([str(tmp_path / "no_such_dir")]) == 1
    assert mod.main([str(pkg)]) == 1
    assert mod.main([str(ok_dir)]) == 0
    assert mod.main([]) == 0

    stub = SimpleNamespace(
        _settings_obj=SimpleNamespace(_probability_two_random_records_match=0.0, as_dict=lambda: {"comparisons": []})
    )
    assert _compat.linker_has_comparisons(stub) is False
    assert _compat.linker_prior_mw_mp(stub)[1] == pytest.approx(1e-9)
    assert not hasattr(_compat, "clamp_linker_prior")


def test_compat_pure_json_clamp_clone_and_sync(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify clamp_linker_probabilities, clone_linker_with_settings, and sync_trained_linker_params use pure JSON + public TF API."""
    from fused_engine.splink_layer.em import clamp_linker_probabilities

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE cln_t (unique_id INT, fn VARCHAR); INSERT INTO cln_t VALUES (1, 'Ada'), (2, 'Ada');")
    lnk = _compat.clone_linker_with_settings(
        predict.create_splink_linker(
            con,
            "cln_t",
            {
                "link_type": "dedupe_only",
                "comparisons": [cl.ExactMatch("fn").configure(term_frequency_adjustments=True)],
            },
            validate_settings=False,
        ),
        probability_two_random_records_match=1e-15,
    )
    tf_sdf = _compat.register_linker_tf_lookup(lnk, con, con.sql("SELECT 'Ada' AS fn, 0.5::DOUBLE AS tf_fn"), "fn")
    try:
        clamped_lnk = clamp_linker_probabilities(lnk)
        assert clamped_lnk is not lnk
        assert _compat.linker_settings_dict(clamped_lnk)["probability_two_random_records_match"] == pytest.approx(1e-9)
        assert clamp_linker_probabilities(clamped_lnk) is clamped_lnk
        assert _compat.clone_linker_with_settings(lnk, link_type="dedupe_only") is lnk
        cloned = _compat.clone_linker_with_settings(
            lnk, retain_matching_columns=False, retain_intermediate_calculation_columns=False
        )
        assert cloned is not lnk
        assert "__splink__df_tf_fn" in cloned._intermediate_table_cache
        synced = _compat.sync_trained_linker_params(clamped_lnk, lnk)
        assert synced is not lnk
        assert _compat.linker_settings_dict(synced)["probability_two_random_records_match"] == pytest.approx(1e-9)
        assert "__splink__df_tf_fn" in synced._intermediate_table_cache
        assert _compat.sync_trained_linker_params(lnk, lnk) is lnk
        assert _compat.sync_trained_linker_params(object(), lnk) is lnk
        _compat._copy_tf_cache_entries(lnk, lnk)
        assert _compat._clamped_comparisons_json(["skip", {"output_column_name": "x"}]) == [{"output_column_name": "x"}]
    finally:
        _compat.drop_sdfs(tf_sdf, force=True, evict_linker=lnk)


def test_f017_settings_blocking_rule_guards_empty_base_and_known_lr_columns() -> None:
    """Verify F-017: splink_layer.settings uses guarded normalize_lr_suffix_ast instead of mangling _l/known *_l columns."""
    from fused_engine.splink_layer import settings as settings_mod

    assert not hasattr(settings_mod, "_norm_ast")
    rule_short = settings_mod.create_custom_blocking_rule("l.surname = r.surname AND _l IS NOT NULL")
    sql_short = rule_short.get_blocking_rule("duckdb").blocking_rule_sql
    assert 'l.""' not in sql_short
    assert "_l IS NULL" in sql_short

    rule_known = settings_mod.create_custom_blocking_rule(
        "surname_l = surname_r AND flag_l = 'Y'", known_columns=["flag_l"]
    )
    sql_known = rule_known.get_blocking_rule("duckdb").blocking_rule_sql
    assert "l.surname = r.surname" in sql_known
    assert "flag_l = 'Y'" in sql_known
    assert "l.flag" not in sql_known


def test_f120_compile_settings_identifier_and_empty_comparison_guards() -> None:
    """Verify F-120: compile_settings aligns identifier rules (<=128 chars, no spaces/hyphens/leading digits) even with allow_empty_comparisons."""
    for bad_id in ("bad-id", "record id", "123id", "a.b", "x" * 129, 999):
        with pytest.raises(ValueError, match="not a valid identifier"):
            settings.compile_settings(
                {"link_type": "dedupe_only", "unique_id_column_name": bad_id, "comparisons": [_cmp("fn")]}
            )
        with pytest.raises(ValueError, match="not a valid identifier"):
            settings.compile_settings(
                {"link_type": "dedupe_only", "unique_id_column_name": bad_id, "comparisons": []},
                allow_empty_comparisons=True,
            )

    with pytest.raises(ValueError, match="At least one comparison is required"):
        settings.compile_settings({"link_type": "dedupe_only", "comparisons": []})
    sc_empty = settings.compile_settings(
        {"link_type": "dedupe_only", "unique_id_column_name": "person_id", "comparisons": []},
        allow_empty_comparisons=True,
    )
    assert sc_empty.create_settings_dict("duckdb")["unique_id_column_name"] == "person_id"


def test_pr43_05_31_65_empty_string_null_and_single_threshold_hoisting(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify PR43-05, PR43-31, PR43-65: single-threshold/sentinel_hoisting=False jaccard never crashes on '' and fuzzy comparators map ('','')/('','abc') to gamma=-1."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE emp_t (unique_id INT, bio VARCHAR); INSERT INTO emp_t VALUES (1, ''), (2, ''), (3, 'abc');"
    )
    for kw in ({"score_thresholds": [0.8]}, {"score_thresholds": [0.8], "sentinel_hoisting": False}):
        jac_cfg = settings.compile_settings_dict(
            {
                "link_type": "dedupe_only",
                "comparisons": [settings.build_splink_comparison("JaccardAtThresholds", "bio", **kw)],
                "blocking_rules": ["l.unique_id < r.unique_id"],
            }
        )
        rows = (
            predict.create_splink_linker(con, "emp_t", jac_cfg, validate_settings=False)
            .inference.predict()
            .as_record_list()
        )
        assert len(rows) == 3
        assert all(r["gamma_bio"] == -1 for r in rows)

    fuzzy_cases: tuple[tuple[str, dict[str, Any]], ...] = (
        ("JaroWinklerAtThresholds", {"score_thresholds": [0.8]}),
        ("JaroWinklerAtThresholds", {"score_thresholds": [0.9, 0.7]}),
        ("JaroAtThresholds", {"score_thresholds": [0.8]}),
        ("LevenshteinAtThresholds", {"distance_thresholds": [1]}),
        ("DamerauLevenshteinAtThresholds", {"distance_thresholds": [1]}),
    )
    for ctype, fkw in fuzzy_cases:
        cfg = settings.compile_settings_dict(
            {
                "link_type": "dedupe_only",
                "comparisons": [settings.build_splink_comparison(ctype, "bio", **fkw)],
                "blocking_rules": ["l.unique_id < r.unique_id"],
            }
        )
        null_sql = cfg["comparisons"][0]["comparison_levels"][0]["sql_condition"]
        assert "-100" in null_sql
        rows = (
            predict.create_splink_linker(con, "emp_t", cfg, validate_settings=False)
            .inference.predict()
            .as_record_list()
        )
        by_pair = {(r["unique_id_l"], r["unique_id_r"]): r["gamma_bio"] for r in rows}
        assert by_pair[(1, 2)] == -1
        assert by_pair[(1, 3)] == -1


def test_pr43_08_33_125_132_tf_bounds_prob_normalization_and_duplicate_else() -> None:
    """Verify PR43-08, PR43-33, PR43-125, PR43-132: TF bounds, prob simplex renormalization, fuzzy TF error, duplicate ELSE, and _configure_cmp m/u validation."""
    for bad_tw in (-1.0, -0.5, 2.5, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="tf_adjustment_weight"):
            settings.compile_settings(
                {
                    "link_type": "dedupe_only",
                    "comparisons": [
                        {
                            "output_column_name": "sn",
                            "comparison_levels": [
                                {"sql_condition": '"sn_l" IS NULL OR "sn_r" IS NULL', "is_null_level": True},
                                {
                                    "sql_condition": '"sn_l" = "sn_r"',
                                    "tf_adjustment_column": "sn",
                                    "tf_adjustment_weight": bad_tw,
                                },
                                {"sql_condition": "ELSE"},
                            ],
                        }
                    ],
                }
            )

    for bad_min_u in (0.0, -0.5, 1.0, 1.5, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="tf_minimum_u_value"):
            settings.compile_settings(
                {
                    "link_type": "dedupe_only",
                    "comparisons": [
                        {
                            "output_column_name": "sn",
                            "comparison_levels": [
                                {"sql_condition": '"sn_l" IS NULL OR "sn_r" IS NULL', "is_null_level": True},
                                {
                                    "sql_condition": '"sn_l" = "sn_r"',
                                    "tf_adjustment_column": "sn",
                                    "tf_minimum_u_value": bad_min_u,
                                },
                                {"sql_condition": "ELSE"},
                            ],
                        }
                    ],
                }
            )

    # PR43-33: clipped probs must renormalize to 1.0; unnormalized [0.8, 0.8] and silent fuzzy TF drop rejected
    clipped = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [
                {
                    "output_column_name": "sn",
                    "comparison_levels": [
                        {"sql_condition": '"sn_l" IS NULL OR "sn_r" IS NULL', "is_null_level": True},
                        {"sql_condition": '"sn_l" = "sn_r"', "m_probability": 1e-9, "u_probability": 0.1},
                        {
                            "sql_condition": 'jaro_winkler_similarity("sn_l", "sn_r") >= 0.8',
                            "m_probability": 0.5,
                            "u_probability": 0.2,
                        },
                        {"sql_condition": "ELSE", "m_probability": 0.5 - 1e-9, "u_probability": 0.7},
                    ],
                }
            ],
        }
    )
    m_vals = [
        lv["m_probability"] for lv in clipped["comparisons"][0]["comparison_levels"] if not lv.get("is_null_level")
    ]
    assert sum(m_vals) == pytest.approx(1.0, abs=1e-12)
    assert all(1e-6 <= p <= 1.0 - 1e-6 for p in m_vals)

    with pytest.raises(ValueError, match=r"sum to 1\.0"):
        settings.compile_settings(
            {
                "link_type": "dedupe_only",
                "comparisons": [
                    {
                        "output_column_name": "sn",
                        "comparison_levels": [
                            {"sql_condition": '"sn_l" = "sn_r"', "m_probability": 0.8},
                            {"sql_condition": "ELSE", "m_probability": 0.8},
                        ],
                    }
                ],
            }
        )

    with pytest.raises(ValueError, match="exact match level"):
        settings.compile_settings(
            {
                "link_type": "dedupe_only",
                "comparisons": [
                    {
                        "output_column_name": "sn",
                        "comparison_levels": [
                            {"sql_condition": '"sn_l" IS NULL OR "sn_r" IS NULL', "is_null_level": True},
                            {"sql_condition": 'jaro_winkler_similarity("sn_l", "sn_r") >= 0.9', "tf_adjustment": True},
                            {"sql_condition": "ELSE"},
                        ],
                    }
                ],
            }
        )

    # PR43-125: duplicate ELSE before final level rejected
    with pytest.raises(ValueError, match="ELSE"):
        settings.compile_settings(
            {
                "link_type": "dedupe_only",
                "comparisons": [
                    {
                        "output_column_name": "sn",
                        "comparison_levels": [
                            {"sql_condition": '"sn_l" = "sn_r"'},
                            {"sql_condition": "ELSE"},
                            {"sql_condition": "ELSE"},
                        ],
                    }
                ],
            }
        )

    # PR43-132: _configure_cmp validates m_probabilities/u_probabilities
    for bad_probs in ([float("nan"), 0.5], [float("inf"), 0.5], [1.0, 0.5], [True, 0.5], [0.8, 0.8]):
        with pytest.raises(ValueError, match=r"probabilities|must be in|sum to 1\.0"):
            settings.build_splink_comparison("ExactMatch", "sn", m_probabilities=bad_probs)
        with pytest.raises(ValueError, match=r"probabilities|must be in|sum to 1\.0"):
            settings.build_splink_comparison("ExactMatch", "sn", u_probabilities=bad_probs)


def test_pr43_35_84_96_threshold_ordering_uppercase_sim_and_max_iterations() -> None:
    """Verify PR43-35 threshold sorting, PR43-84 case-insensitive similarity detection, and PR43-96 strict int max_iterations."""
    jw = settings.build_splink_comparison(
        "JaroWinklerAtThresholds", "sn", score_thresholds=[0.7, 0.92]
    ).create_comparison_dict("duckdb")
    jw_sqls = [lv["sql_condition"] for lv in jw["comparison_levels"]]
    assert jw_sqls.index('jaro_winkler_similarity("sn_l", "sn_r") >= 0.92') < jw_sqls.index(
        'jaro_winkler_similarity("sn_l", "sn_r") >= 0.7'
    )

    lev = settings.build_splink_comparison(
        "LevenshteinAtThresholds", "sn", distance_thresholds=[3, 1, 2]
    ).create_comparison_dict("duckdb")
    lev_sqls = [lv["sql_condition"] for lv in lev["comparison_levels"]]
    assert lev_sqls.index('levenshtein("sn_l", "sn_r") <= 1') < lev_sqls.index('levenshtein("sn_l", "sn_r") <= 3')

    # PR43-84: uppercase JARO_WINKLER_SIMILARITY emits >= descending, not <=
    df_up = settings.build_splink_comparison(
        "DistanceFunctionAtThresholds", "sn", distance_function_name="JARO_WINKLER_SIMILARITY", thresholds=[0.7, 0.92]
    ).create_comparison_dict("duckdb")
    df_sqls = [lv["sql_condition"] for lv in df_up["comparison_levels"]]
    assert any(">= 0.92" in s for s in df_sqls)
    assert not any("<=" in s for s in df_sqls)
    assert next(i for i, s in enumerate(df_sqls) if ">= 0.92" in s) < next(
        i for i, s in enumerate(df_sqls) if ">= 0.7" in s
    )

    # PR43-96: non-integer float / inf / nan max_iterations rejected with ValueError
    for bad_mi in (1.7, float("inf"), float("-inf"), float("nan"), 0, -5, True):
        with pytest.raises(ValueError, match="max_iterations"):
            settings.compile_settings(
                {"link_type": "dedupe_only", "max_iterations": bad_mi, "comparisons": [_cmp("fn")]}
            )


def test_pr43_83_105_array_blocking_transforms_and_cross_column_preds(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify PR43-83 preserves list_filter/slice transforms and PR43-105 avoids cross-column auto-explosion and single-explode crash."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE arr_tf (unique_id INT, tags VARCHAR[]); "
        "INSERT INTO arr_tf VALUES (1, ['stop', 'a']), (2, ['stop', 'b']), (3, ['stop', 'a']);"
    )
    filt_rule = "list_has_any(list_filter(l.tags, x -> x != 'stop'), list_filter(r.tags, x -> x != 'stop'))"
    slice_rule = "len(list_intersect(l.tags[2:2], r.tags[2:2])) > 0"
    for r_sql in (filt_rule, slice_rule):
        compiled = settings.compile_settings_dict(
            {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("unique_id")], "blocking_rules": [r_sql]}
        )
        br = compiled["blocking_rules_to_generate_predictions"][0]
        assert not br.get("arrays_to_explode")
        rows = (
            predict.create_splink_linker(con, "arr_tf", compiled, validate_settings=False)
            .inference.predict()
            .as_record_list()
        )
        assert [(r["unique_id_l"], r["unique_id_r"]) for r in rows] == [(1, 3)]

    con.execute(
        "CREATE TABLE org_arr (unique_id INT, legal_tokens VARCHAR[], dba_tokens VARCHAR[]); "
        "INSERT INTO org_arr VALUES (1, ['acme'], []), (2, ['beta'], ['acme']), (3, ['gamma'], NULL);"
    )
    # Cross-column auto-inference must NOT explode both columns (which drops rows with []/NULL in opposite col)
    cross_compiled = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [cl.ExactMatch("unique_id")],
            "blocking_rules": ["list_has_any(l.legal_tokens, r.dba_tokens)"],
        }
    )
    assert not cross_compiled["blocking_rules_to_generate_predictions"][0].get("arrays_to_explode")
    cross_rows = (
        predict.create_splink_linker(con, "org_arr", cross_compiled, validate_settings=False)
        .inference.predict()
        .as_record_list()
    )
    assert [(r["unique_id_l"], r["unique_id_r"]) for r in cross_rows] == [(1, 2)]

    # Explicit single-column arrays_to_explode on cross-column predicate must not crash DuckDB
    single_exp = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [cl.ExactMatch("unique_id")],
            "blocking_rules": [
                {"rule_sql": "list_has_any(l.legal_tokens, r.dba_tokens)", "arrays_to_explode": ["legal_tokens"]}
            ],
        }
    )
    single_rows = (
        predict.create_splink_linker(con, "org_arr", single_exp, validate_settings=False)
        .inference.predict()
        .as_record_list()
    )
    assert [(r["unique_id_l"], r["unique_id_r"]) for r in single_rows] == [(1, 2)]


def test_pr43_property_threshold_sort_and_simplex_invariants() -> None:
    """Property check via Hypothesis: arbitrary finite thresholds sort monotonically and clipped m/u vectors always sum to 1.0."""
    from hypothesis import given
    from hypothesis import settings as hyp_settings
    from hypothesis import strategies as st

    @hyp_settings(max_examples=capped_examples(30), deadline=None)
    @given(
        ts=st.lists(
            st.floats(min_value=0.05, max_value=0.99, allow_nan=False, allow_infinity=False),
            min_size=2,
            max_size=5,
            unique=True,
        )
    )
    def _check_thresholds(ts: list[float]) -> None:
        d = settings.build_splink_comparison(
            "JaroWinklerAtThresholds", "sn", score_thresholds=ts
        ).create_comparison_dict("duckdb")
        emitted = [
            float(str(lv["sql_condition"]).split(">=")[-1].strip())
            for lv in d["comparison_levels"]
            if ">=" in str(lv.get("sql_condition") or "")
        ]
        assert emitted == sorted(ts, reverse=True)

    @hyp_settings(max_examples=capped_examples(30), deadline=None)
    @given(p0=st.floats(min_value=1e-12, max_value=1e-7, allow_nan=False, allow_infinity=False))
    def _check_simplex(p0: float) -> None:
        p1 = 0.5
        p2 = 1.0 - p0 - p1
        d = settings.build_splink_comparison(
            "JaroWinklerAtThresholds", "sn", score_thresholds=[0.9], m_probabilities=[p0, p1, p2]
        ).create_comparison_dict("duckdb")
        ms = [lv["m_probability"] for lv in d["comparison_levels"] if not lv.get("is_null_level")]
        assert sum(ms) == pytest.approx(1.0, abs=1e-12)
        assert all(1e-6 <= m <= 1.0 - 1e-6 for m in ms)

    _check_thresholds()
    _check_simplex()


def test_settings_comparison_defaults_dedup_and_blocking_arg_guards() -> None:
    """Verify default thresholds, _num_thresholds dedup/order, max_iterations=1, non-jaccard sentinel_hoisting=False, and _afn_cols_and_eq guards."""
    from fused_engine.splink_layer.settings import blocking as sb
    from fused_engine.splink_layer.settings import comparisons as sc

    # compiler max_iterations=1 boundary
    assert (
        settings.compile_settings({"link_type": "dedupe_only", "max_iterations": 1, "comparisons": [_cmp("fn")]})
        is not None
    )

    # _num_thresholds: descending=None preserves order, descending=True/False deduplicates int/float duplicates
    assert sc._num_thresholds([3, 1, 2], [9], descending=None) == [3, 1, 2]
    assert sc._num_thresholds([0.8, 0.9, float("0.8"), 0.8], [0.5], descending=True) == [0.9, 0.8]
    assert sc._num_thresholds([2, 1, 1.0], [5], descending=False) == [1, 2]

    # Default thresholds across all 7 comparison builders + non-jaccard sentinel_hoisting=False
    d_fs = settings.build_splink_comparison(
        "ForenameSurnameComparison", "fn", surname_col_name="sn"
    ).create_comparison_dict("duckdb")
    assert any(">= 0.92" in str(lv.get("sql_condition")) for lv in d_fs["comparison_levels"])
    assert any(">= 0.88" in str(lv.get("sql_condition")) for lv in d_fs["comparison_levels"])

    d_km = settings.build_splink_comparison("DistanceInKMAtThresholds", "lat", long_col="lon").create_comparison_dict(
        "duckdb"
    )
    assert any("<= 5" in str(lv.get("sql_condition")) for lv in d_km["comparison_levels"])
    assert any("<= 25" in str(lv.get("sql_condition")) for lv in d_km["comparison_levels"])

    d_pw_jw = settings.build_splink_comparison(
        "PairwiseStringDistanceFunctionAtThresholds", "sn", distance_function_name="jaro_winkler"
    ).create_comparison_dict("duckdb")
    d_pw_lv = settings.build_splink_comparison(
        "PairwiseStringDistanceFunctionAtThresholds", "sn", distance_function_name="levenshtein"
    ).create_comparison_dict("duckdb")
    assert any(">= 0.92" in str(lv.get("sql_condition")) for lv in d_pw_jw["comparison_levels"])
    assert any("<= 2" in str(lv.get("sql_condition")) for lv in d_pw_lv["comparison_levels"])

    d_df_j = settings.build_splink_comparison(
        "DistanceFunctionAtThresholds", "sn", distance_function_name="jaro"
    ).create_comparison_dict("duckdb")
    d_df_l = settings.build_splink_comparison(
        "DistanceFunctionAtThresholds",
        "sn",
        distance_function_name="levenshtein",
        higher_is_more_similar=False,
        thresholds=[3, 1],
    ).create_comparison_dict("duckdb")
    assert any(">= 0.9" in str(lv.get("sql_condition")) for lv in d_df_j["comparison_levels"])
    assert any("<= 1" in str(lv.get("sql_condition")) for lv in d_df_l["comparison_levels"])

    d_cos = settings.build_splink_comparison("CosineSimilarityAtThresholds", "vec").create_comparison_dict("duckdb")
    assert any(">= 0.7" in str(lv.get("sql_condition")) for lv in d_cos["comparison_levels"])

    d_arr = settings.build_splink_comparison("ArrayIntersectAtSizes", "tags").create_comparison_dict("duckdb")
    d_arr_s = settings.build_splink_comparison(
        "ArrayIntersectAtSizes", "tags", size_thresholds=[1, 3]
    ).create_comparison_dict("duckdb")
    assert any(">= 1" in str(lv.get("sql_condition")) for lv in d_arr["comparison_levels"])
    assert [lv["sql_condition"] for lv in d_arr_s["comparison_levels"][1:3]] == [
        'array_length(list_intersect("tags_l", "tags_r")) >= 3',
        'array_length(list_intersect("tags_l", "tags_r")) >= 1',
    ]

    d_nm = settings.build_splink_comparison("NameComparison", "fn").create_comparison_dict("duckdb")
    d_pc = settings.build_splink_comparison(
        "PostcodeComparison", "pc", lat_col="lat", long_col="lon"
    ).create_comparison_dict("duckdb")
    assert any(">= 0.7" in str(lv.get("sql_condition")) for lv in d_nm["comparison_levels"])
    assert any("<= 100" in str(lv.get("sql_condition")) for lv in d_pc["comparison_levels"])

    d_lev_nosent = settings.build_splink_comparison(
        "LevenshteinAtThresholds", "sn", distance_thresholds=[1], sentinel_hoisting=False
    ).create_comparison_dict("duckdb")
    assert "-100" not in str(d_lev_nosent["comparison_levels"][0]["sql_condition"])

    # Blocking AST helpers: 1-arg, 3-arg, literal arg, same/bad sides, reversed r./l., and single-side explode
    for non_pair_sql in (
        "len(list_unique(l.tags)) > 0",
        "len(list_slice(l.tags, 1, 2)) > 0",
        "array_has_any(l.tags, ['a'])",
        "array_has_any(['a'], r.tags)",
        "array_has_any(l.tags, l.tags)",
        "array_has_any(l.tags, x.tags)",
    ):
        br_np = settings.compile_settings_dict(
            {"link_type": "dedupe_only", "comparisons": [_cmp("fn")], "blocking_rules": [non_pair_sql]}
        )["blocking_rules_to_generate_predictions"][0]
        assert not br_np.get("arrays_to_explode")

    br_rev = settings.compile_settings_dict(
        {"link_type": "dedupe_only", "comparisons": [_cmp("fn")], "blocking_rules": ["array_has_any(r.tags, l.tags)"]}
    )["blocking_rules_to_generate_predictions"][0]
    assert br_rev["arrays_to_explode"] == ["tags"]
    assert br_rev["blocking_rule"].lower() == "l.tags = r.tags"

    br_single_r = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [_cmp("fn")],
            "blocking_rules": [
                {"rule_sql": "array_has_any(r.dba_tokens, l.legal_tokens)", "arrays_to_explode": ["dba_tokens"]}
            ],
        }
    )["blocking_rules_to_generate_predictions"][0]
    assert "list_contains(l.legal_tokens, r.dba_tokens)" in br_single_r["blocking_rule"].lower()
    assert sb._infer_explode_arrays("array_has_any(l.tags, r.tags)") == ["tags"]


def test_settings_levels_simplex_reconcile_and_tf_validation_boundaries() -> None:
    """Verify _clamp_and_normalize_probs, _validate_prob_vector, _apply_tf_config, leading ELSE, and _reconcile_comparison_levels edge cases."""
    from types import SimpleNamespace

    import splink.comparison_level_library as cll

    from fused_engine.splink_layer.settings import levels as sl

    # _clamp_and_normalize_probs: n=0, n=1, total<1.0, multi-iteration redistribution, free==[]
    assert sl._clamp_and_normalize_probs([]) == []
    assert sl._clamp_and_normalize_probs([0.0], eps=1e-6) == [1e-6]
    up = sl._clamp_and_normalize_probs([0.99995, 0.00001], eps=1e-6)
    assert sum(up) == pytest.approx(1.0, abs=1e-12)
    assert up[0] > 0.99995
    multi = sl._clamp_and_normalize_probs([1e-9, 1.01e-6, 0.6, 0.5], eps=1e-6)
    assert sum(multi) == pytest.approx(1.0, abs=1e-12)
    assert multi[:2] == [1e-6, 1e-6]
    assert multi[2] / multi[3] == pytest.approx(0.6 / 0.5, abs=1e-12)
    saturated = sl._clamp_and_normalize_probs([0.1, 0.1], eps=0.6)
    assert saturated == [0.6, 0.6]

    # _validate_prob_vector boundaries
    for bad_seq in ("0.5", [], [0.5, 0.5002], [0.4, 0.4]):
        with pytest.raises(ValueError, match=r"sequence|sum to 1\.0"):
            sl._validate_prob_vector(bad_seq, "m_probabilities")
    assert sum(sl._validate_prob_vector([0.5, 0.50005], "m_probabilities")) == pytest.approx(1.0, abs=1e-12)

    # _apply_tf_config non-zero tf_adjustment_weight + _validate_cmp_dict leading ELSE
    tf_d = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [
                {
                    "output_column_name": "fn",
                    "comparison_levels": [
                        {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
                        {"sql_condition": '"fn_l" = "fn_r"', "tf_adjustment_column": "fn", "tf_adjustment_weight": 0.5},
                        {"sql_condition": "ELSE"},
                    ],
                }
            ],
        }
    )
    assert tf_d["comparisons"][0]["comparison_levels"][1]["tf_adjustment_weight"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="ELSE"):
        settings.compile_settings(
            {
                "link_type": "dedupe_only",
                "comparisons": [
                    {
                        "output_column_name": "fn",
                        "comparison_levels": [
                            {"sql_condition": "ELSE"},
                            {"sql_condition": '"fn_l" = "fn_r"'},
                            {"sql_condition": "ELSE"},
                        ],
                    }
                ],
            }
        )

    # _reconcile_comparison_levels: partial <1.0 ok, partial >=1.0 raises, full <1.0 raises, type="NullLevel", SimpleNamespace, ComparisonLevelCreator
    ok_partial = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [
                {
                    "output_column_name": "fn",
                    "comparison_levels": [
                        {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "type": "NullLevel"},
                        {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.7},
                        {"sql_condition": "ELSE"},
                    ],
                }
            ],
        }
    )
    assert ok_partial["comparisons"][0]["comparison_levels"][1]["m_probability"] == pytest.approx(0.7)

    for bad_lvs in (
        [
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.5},
            {"sql_condition": 'levenshtein("fn_l", "fn_r") <= 1', "m_probability": 0.5},
            {"sql_condition": "ELSE"},
        ],
        [{"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.4}, {"sql_condition": "ELSE", "m_probability": 0.4}],
    ):
        with pytest.raises(ValueError, match=r"sum to"):
            settings.compile_settings(
                {
                    "link_type": "dedupe_only",
                    "comparisons": [{"output_column_name": "fn", "comparison_levels": bad_lvs}],
                }
            )

    reconciled_ns = sl._reconcile_comparison_levels([SimpleNamespace(sql_condition="ELSE", m_probability=None)])
    assert isinstance(reconciled_ns[0], dict)
    mixed = sl._reconcile_comparison_levels([cll.ExactMatchLevel("fn"), {"sql_condition": "ELSE"}])
    assert isinstance(mixed[0], _compat.ComparisonLevelCreator)


def test_compiler_defaults_aliases_enabled_flags_and_dialect_validation() -> None:
    """Kill compiler.py mutants across defaults, key aliases, enabled=None/0, exact 1e-9 clamping, and dialect errors."""
    compiled = settings.compile_settings_dict({"link_type": "dedupe_only", "comparisons": [_cmp("fn")]})
    assert compiled["em_convergence"] == pytest.approx(0.0001, abs=1e-12)
    assert compiled["max_iterations"] == 25
    assert compiled["retain_intermediate_calculation_columns"] is False

    alias_specs: list[dict[str, Any]] = [
        {"type": "ExactMatch", "col_name": "fn"},
        {"metric": "ExactMatch", "output_column_name": "sn"},
        {"template": "ExactMatch", "column": "city"},
        {"comparison_type": "ExactMatch", "column_name": "dob"},
    ]
    alias_compiled = settings.compile_settings_dict({"link_type": "dedupe_only", "comparisons": alias_specs})
    assert [c["output_column_name"] for c in alias_compiled["comparisons"]] == ["fn", "sn", "city", "dob"]

    with pytest.raises(ValueError, match="Settings failed dialect validation"):
        settings.compile_settings({"link_type": "dedupe_only", "comparisons": [{"comparison_type": "ExactMatch"}]})
    with pytest.raises(ValueError, match="Comparison must contain at least one comparison level"):
        settings.compile_settings({"link_type": "dedupe_only", "comparisons": [{"column_name": "fn"}]})

    br_cfg = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [_cmp("fn")],
            "blocking_rules": [
                {"rule_sql": "l.fn = r.fn", "enabled": None},
                {"rule_sql": "l.sn = r.sn", "enabled": 0},
                {"rule_sql": "l.dob = r.dob", "enabled": False},
            ],
        }
    )
    assert len(br_cfg["blocking_rules_to_generate_predictions"]) == 2

    low_p = settings.compile_settings_dict(
        {"link_type": "dedupe_only", "probability_two_random_records_match": 1e-12, "comparisons": [_cmp("fn")]}
    )["probability_two_random_records_match"]
    hi_p = settings.compile_settings_dict(
        {"link_type": "dedupe_only", "probability_two_random_records_match": 1.0 - 1e-12, "comparisons": [_cmp("fn")]}
    )["probability_two_random_records_match"]
    assert low_p == pytest.approx(1e-9, abs=1e-15)
    assert hi_p == pytest.approx(1.0 - 1e-9, abs=1e-15)


def test_comparisons_defaults_nonstring_types_and_datetime_guards() -> None:
    """Kill comparisons.py mutants on default thresholds, ordering, non-string type detection, and datetime formats."""
    from fused_engine.splink_layer.settings import comparisons as sc

    assert "exactmatch" in sc._cls_map(cl, _compat.ComparisonCreator)

    lev_def = settings.build_splink_comparison("LevenshteinAtThresholds", "fn").create_comparison_dict("duckdb")
    lev_sqls = [str(lv["sql_condition"]) for lv in lev_def["comparison_levels"]]
    assert 'levenshtein("fn_l", "fn_r") <= 1' in lev_sqls
    assert 'levenshtein("fn_l", "fn_r") <= 2' in lev_sqls

    dlev_def = settings.build_splink_comparison("DamerauLevenshteinAtThresholds", "fn").create_comparison_dict("duckdb")
    dlev_sqls = [str(lv["sql_condition"]) for lv in dlev_def["comparison_levels"]]
    assert 'damerau_levenshtein("fn_l", "fn_r") <= 1' in dlev_sqls
    assert 'damerau_levenshtein("fn_l", "fn_r") <= 2' in dlev_sqls

    ordered_checks: list[tuple[str, dict[str, Any], list[str]]] = [
        ("ForenameSurnameComparison", {"surname_col": "sn"}, [">= 0.92", ">= 0.88"]),
        ("DistanceInKMAtThresholds", {"lat_col": "lat_x", "long_col": "lon_x"}, ["<= 5", "<= 25"]),
        ("PairwiseStringDistanceFunctionAtThresholds", {"distance_function_name": "jaro"}, [">= 0.92", ">= 0.8"]),
        ("PairwiseStringDistanceFunctionAtThresholds", {"distance_function_name": "levenshtein"}, ["<= 1", "<= 2"]),
        ("DistanceFunctionAtThresholds", {"distance_function_name": "jaro"}, [">= 0.9", ">= 0.8"]),
        ("DistanceFunctionAtThresholds", {"distance_function_name": "levenshtein"}, ["<= 1", "<= 2"]),
        ("CosineSimilarityAtThresholds", {}, [">= 0.9", ">= 0.8", ">= 0.7"]),
        ("NameComparison", {}, [">= 0.92", ">= 0.88", ">= 0.7"]),
        ("PostcodeComparison", {"lat_col": "lat_x", "long_col": "lon_x"}, ["<= 1.0", "<= 10.0", "<= 100.0"]),
        ("AbsoluteTimeDifferenceAtThresholds", {}, ["<= 60", "<= 3600"]),
    ]
    for ctype, kw, tokens in ordered_checks:
        sqls = [
            str(lv["sql_condition"])
            for lv in settings.build_splink_comparison(ctype, "col_a", **kw).create_comparison_dict("duckdb")[
                "comparison_levels"
            ]
        ]
        idxs = [next(i for i, s in enumerate(sqls) if tok in s) for tok in tokens]
        assert idxs == sorted(idxs), f"Unexpected level order for {ctype}: {sqls}"

    pc_null = settings.build_splink_comparison(
        "PostcodeComparison", "pc", invalid_postcodes_as_null=True
    ).create_comparison_dict("duckdb")
    pc_keep = settings.build_splink_comparison("PostcodeComparison", "pc").create_comparison_dict("duckdb")
    assert pc_null["comparison_levels"][0]["sql_condition"] != pc_keep["comparison_levels"][0]["sql_condition"]

    dt_def = settings.build_splink_comparison("AbsoluteDateDifferenceAtThresholds", "dob").create_comparison_dict(
        "duckdb"
    )
    assert all(lv.get("tf_adjustment_column") is None for lv in dt_def["comparison_levels"])
    dt_inv = settings.build_splink_comparison(
        "AbsoluteDateDifferenceAtThresholds",
        "dob",
        thresholds=[10, 20],
        metrics=["day", "month"],
        invalid_dates_as_null=False,
    ).create_comparison_dict("duckdb")
    dt_val = settings.build_splink_comparison(
        "AbsoluteDateDifferenceAtThresholds", "dob", thresholds=[], metrics=[]
    ).create_comparison_dict("duckdb")
    assert len(dt_inv["comparison_levels"]) == 5
    assert dt_inv["comparison_levels"][0]["sql_condition"] != dt_val["comparison_levels"][0]["sql_condition"]

    dob_inv = settings.build_splink_comparison(
        "DateOfBirthComparison", "dob", datetime_thresholds=[], datetime_metrics=[], invalid_dates_as_null=False
    ).create_comparison_dict("duckdb")
    dob_def = settings.build_splink_comparison("DateOfBirthComparison", "dob").create_comparison_dict("duckdb")
    assert dob_inv["comparison_levels"][0]["sql_condition"] != dob_def["comparison_levels"][0]["sql_condition"]


def test_comparisons_type_casts_sentinel_and_format_boundaries() -> None:
    """Kill comparisons.py mutants in is_non_string_col_type, _safe_dt_fmt, _dt_metrics, _num_thresholds, and sentinel hoisting."""
    import splink.comparison_level_library as cll

    from fused_engine.splink_layer.settings import comparisons as sc

    for str_like in (
        "",
        "   ",
        "INT[2]",
        "LIST<INT>",
        "ARRAY(INT)",
        "STRUCT(a INT)",
        "MAP(INT, VARCHAR)",
        "VARCHAR(255)",
        "VARCHAR(255) NOT NULL",
    ):
        assert sc.is_non_string_col_type(str_like) is False
    for non_str in ("INT", "DECIMAL(10, 2)", "DOUBLE PRECISION"):
        assert sc.is_non_string_col_type(non_str) is True

    for ok_fmt in ("%Y %m %d", "%Y-%m-%d\u00e9"):
        d = settings.build_splink_comparison(
            "DateOfBirthComparison", "dob", datetime_format=ok_fmt
        ).create_comparison_dict("duckdb")
        assert any(ok_fmt in str(lv["sql_condition"]) for lv in d["comparison_levels"])
    for bad_fmt in ("\x1f%Y", "\x7f%Y", 123):
        with pytest.raises(ValueError, match="datetime_format"):
            settings.build_splink_comparison("DateOfBirthComparison", "dob", datetime_format=bad_fmt)
    for bad_m in (["day!"], ["week"], [123]):
        with pytest.raises(ValueError, match="datetime metric"):
            settings.build_splink_comparison("AbsoluteDateDifferenceAtThresholds", "dob", metrics=bad_m)
    assert sc._num_thresholds([], [1, 2]) == [1, 2]
    with pytest.raises(ValueError, match="finite numbers"):
        sc._num_thresholds(["bad"], [1])

    fs_sn = settings.build_splink_comparison(
        "ForenameSurnameComparison", "fn", surname="sn", column_type="VARCHAR", surname_column_type="BIGINT"
    ).create_comparison_dict("duckdb")
    assert any('CAST("sn_l" AS TEXT)' in str(lv["sql_condition"]) for lv in fs_sn["comparison_levels"])
    assert not any('CAST("fn_l" AS TEXT)' in str(lv["sql_condition"]) for lv in fs_sn["comparison_levels"])

    lev_snt = settings.build_splink_comparison(
        "LevenshteinAtThresholds", "fn", surname_column_type="BIGINT"
    ).create_comparison_dict("duckdb")
    assert not any("CAST(" in str(lv["sql_condition"]) for lv in lev_snt["comparison_levels"])

    jaro_no_hoist = settings.build_splink_comparison(
        "JaroAtThresholds", "fn", score_thresholds=[0.8], sentinel_hoisting=False
    ).create_comparison_dict("duckdb")
    assert "-100" not in str(jaro_no_hoist["comparison_levels"][0]["sql_condition"])

    jw_notf = settings.build_splink_comparison(
        "JaroWinklerAtThresholds", "zip", column_type="BIGINT", term_frequency_adjustments=False
    ).create_comparison_dict("duckdb")
    assert all(lv.get("tf_adjustment_column") is None for lv in jw_notf["comparison_levels"])

    raw_cast = cl.CustomComparison(
        [
            cll.CustomLevel('CAST("zip_l" AS VARCHAR) IS NULL OR CAST("zip_r" AS VARCHAR) IS NULL').configure(
                is_null_level=True
            ),
            cll.CustomLevel('CAST("zip_l" AS VARCHAR) = CAST("zip_r" AS VARCHAR)'),
            cll.ElseLevel(),
        ],
        output_column_name="zip",
    )
    unwrapped = sc._unwrap_exact_null_casts(raw_cast, ["other", "zip"], tf=True).create_comparison_dict("duckdb")
    assert unwrapped["comparison_levels"][1]["tf_adjustment_column"] == "zip"


def test_levels_exact_helpers_tf_and_reconciliation_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill levels.py mutants across _is_exact, _exact_col_name, _validate_tf_weight, _clamp_and_normalize_probs, and level builders."""
    from types import SimpleNamespace

    import splink.comparison_level_library as cll
    import sqlglot

    from fused_engine.splink_layer.settings import levels as sl

    with pytest.raises(ValueError, match="Invalid SQL syntax"):
        settings.normalize_custom_level_sql("l.fn = )(")
    monkeypatch.setattr(sqlglot, "parse_one", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("bad ast")))
    with pytest.raises(ValueError, match="Invalid CustomLevel SQL syntax"):
        settings.normalize_custom_level_sql("l.fn = r.fn")
    monkeypatch.undo()

    assert sl._is_exact('((("fn_l" = "fn_r")))', "fn") is True
    assert sl._is_exact('("fn_r" = "fn_l")', "fn") is True
    for non_ex in ("", "   ", "ELSE", "((ELSE))", '"fn_l" = "fn_l"', '"fn_r" = "fn_r"'):
        assert sl._is_exact(non_ex, "fn") is False
    assert sl._exact_col_name('((("fn_l" = "fn_r")))') == "fn"
    assert sl._exact_col_name('"fn_l" = "fn_l"') is None

    with pytest.raises(ValueError, match="exact match level"):
        settings.compile_settings(
            {
                "link_type": "dedupe_only",
                "comparisons": [
                    {
                        "output_column_name": "x",
                        "comparison_levels": [
                            {"sql_condition": '"x_l" = "x_l"'},
                            {"sql_condition": 'jaro_winkler_similarity("x_l", "x_r") >= 0.9', "tf_adjustment": True},
                            {"sql_condition": "ELSE"},
                        ],
                    }
                ],
            }
        )

    assert sl._validate_tf_weight(1.0) == 1.0
    assert sl._validate_tf_weight(0.0) == 0.0
    with pytest.raises(ValueError, match="tf_adjustment_weight"):
        sl._validate_tf_weight(1.5)
    with pytest.raises(ValueError, match="must be in"):
        sl._validate_open_unit_prob("0.5", "m_probability")

    assert sl._clamp_and_normalize_probs([0.5]) == [0.5]
    assert sum(sl._clamp_and_normalize_probs([1.5, 0.5])) == pytest.approx(1.0, abs=1e-12)
    assert sum(sl._clamp_and_normalize_probs([0.999999, 1e-8, 1e-8])) == pytest.approx(1.0, abs=1e-12)
    assert sum(sl._validate_prob_vector([0.5, 0.50009], "m_probabilities")) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError, match=r"sum to 1\.0"):
        sl._validate_prob_vector([0.5, 0.5001001], "m_probabilities")

    # Null level and ELSE ignore m/u/fix/tf; partial > 1.0 fails; explicit tf_adjustment_column allowed on fuzzy
    cfg = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [
                {
                    "column_name": "fn",
                    "comparison_levels": [
                        {
                            "type": "null",
                            "col_name": "fn",
                            "m_probability": 0.5,
                            "fix_m_probability": True,
                            "tf_adjustment_column": "fn",
                        },
                        {"sql_condition": '((("fn_l" = "fn_r")))', "label": "Exact"},
                        {
                            "sql_condition": 'jaro_winkler_similarity("fn_l", "fn_r") >= 0.8',
                            "tf_adjustment": True,
                            "m_probability": 0.5,
                        },
                        {
                            "sql_condition": 'jaro_winkler_similarity("fn_l", "fn_r") >= 0.6',
                            "tf_adjustment_column": "sn",
                        },
                        {"sql_condition": "ELSE", "tf_adjustment_column": "fn"},
                    ],
                }
            ],
        }
    )
    lvls = cfg["comparisons"][0]["comparison_levels"]
    assert lvls[0]["sql_condition"] == '"fn_l" IS NULL OR "fn_r" IS NULL'
    assert lvls[0].get("fix_m_probability") is not True
    assert "tf_adjustment_column" not in lvls[0]
    assert lvls[2]["tf_adjustment_column"] == "fn"
    assert lvls[2].get("fix_m_probability") is not True
    assert lvls[3]["tf_adjustment_column"] == "sn"
    assert "tf_adjustment_column" not in lvls[4]
    assert sl._level_sql_summary({"type": "ElseLevel"}) == ("ELSE", False)

    lvl_c = settings._build_comparison_level_creator(cll.CustomLevel("l.fn = r.fn"), "fn")
    assert lvl_c.get_comparison_level("duckdb").sql_condition == '"fn_l" = "fn_r"'
    lvl_ns = settings._build_comparison_level_creator(SimpleNamespace(sql_condition="l.fn = r.fn"), "fn")
    assert lvl_ns.get_comparison_level("duckdb").sql_condition == '"fn_l" = "fn_r"'

    for bad_cmp in (
        {
            "output_column_name": "fn",
            "comparison_levels": [{"type": "null", "is_null_level": True}, {"sql_condition": "ELSE"}],
        },
        {"col_name": "fn", "comparison_levels": []},
        {
            "column": "fn",
            "comparison_levels": [
                {"sql_condition": '"fn_l" = "fn_r"'},
                {"sql_condition": "ELSE", "tf_adjustment_column": "bad;tf"},
            ],
        },
        {
            "output_column_name": "fn",
            "comparison_levels": [
                {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.7},
                {"sql_condition": 'levenshtein("fn_l", "fn_r") <= 1', "m_probability": 0.5},
                {"sql_condition": "ELSE"},
            ],
        },
    ):
        with pytest.raises(ValueError, match=r"level|empty|tf_adjustment_column|sum"):
            settings.compile_settings({"link_type": "dedupe_only", "comparisons": [bad_cmp]})

    allow_all, exact_cols = sl._collect_exact_cols(
        [
            {"sql_condition": '"fn_l" = "fn_r"', "is_null_level": True},
            {"sql_condition": None},
            {"sql_condition": "   "},
            {"sql_condition": "((("},
            SimpleNamespace(sql_condition='("sn_r" = "sn_l")'),
        ],
        "fn",
    )
    assert allow_all is False
    assert exact_cols == {"sn"}
    assert sl._reconcile_comparison_levels([{"is_null_level": True}])[0]["is_null_level"] is True


def test_levels_clamp_bounds_column_alias_and_disable_tf() -> None:
    """Kill levels.py mutants on upper clamp 1.0 - eps, column alias fallback, and disable_tf_exact_match_detection without explicit column."""
    from fused_engine.splink_layer.settings import levels as sl

    assert sl._clamp_and_normalize_probs([1.0], eps=1e-6) == pytest.approx([1.0 - 1e-6], abs=1e-12)
    assert sl._clamp_and_normalize_probs([1.0, 0.1], eps=0.25) == pytest.approx([0.75, 0.25], abs=1e-12)

    col_alias = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [
                {
                    "column": "fn",
                    "comparison_levels": [
                        {
                            "sql_condition": 'jaro_winkler_similarity("fn_l", "fn_r") >= 0.9',
                            "tf_adjustment": True,
                            "disable_tf_exact_match_detection": True,
                        },
                        {"sql_condition": "ELSE"},
                    ],
                }
            ],
        }
    )
    assert col_alias["comparisons"][0]["output_column_name"] == "fn"
    assert col_alias["comparisons"][0]["comparison_levels"][0]["tf_adjustment_column"] == "fn"


def test_blocking_array_threshold_boundaries_and_rule_specs() -> None:
    """Kill blocking.py mutants across _nd, _unwrap_len, _num_lit, _pos_single_afn boundaries, _filter_branch_arrays, and rule specs."""
    from types import SimpleNamespace

    from fused_engine.splink_layer.settings import blocking as sb

    assert sb._nd("") == "duckdb"
    assert sb._nd(None) == "duckdb"
    assert sb._nd("   ") == "duckdb"

    explode_rules = (
        "array_overlaps(l.tags, r.tags)",
        "cardinality(list_intersect(l.tags, r.tags)) > 0",
        "size(list_intersect(l.tags, r.tags)) > 0",
        "length(list_intersect(l.tags, r.tags)) > 0",
        "len(list_intersect(l.tags, r.tags)) > 0.5",
        "len(list_intersect(l.tags, r.tags)) >= 1",
        "len(list_intersect(l.tags, r.tags)) >= 0.5",
        "0 < len(list_intersect(l.tags, r.tags))",
        "0.5 < len(list_intersect(l.tags, r.tags))",
        "1 <= len(list_intersect(l.tags, r.tags))",
        "0.5 <= len(list_intersect(l.tags, r.tags))",
    )
    no_explode_rules = (
        "cardinality(list_intersect(l.tags, r.tags), 1) > 0",
        "len(list_intersect(l.tags, r.tags)) > -0.5",
        "len(list_intersect(l.tags, r.tags)) > 1",
        "len(list_intersect(l.tags, r.tags)) >= 0",
        "len(list_intersect(l.tags, r.tags)) >= 2",
        "1 < len(list_intersect(l.tags, r.tags))",
        "-0.5 < len(list_intersect(l.tags, r.tags))",
        "0 <= len(list_intersect(l.tags, r.tags))",
        "2 <= len(list_intersect(l.tags, r.tags))",
    )
    for r in explode_rules:
        assert sb._infer_explode_arrays(r) == ["tags"], f"Expected explode for {r}"
    for r in no_explode_rules:
        assert sb._infer_explode_arrays(r) is None, f"Unexpected explode for {r}"

    assert sb._filter_branch_arrays(None, "l.tags = r.tags", "duckdb", ["tags", "other"]) == ["tags"]
    assert sb._filter_branch_arrays(None, "(((", "duckdb", ["tags", "other"]) == ["tags", "other"]
    assert sb._filter_branch_arrays(None, "l.tags = r.tags", "duckdb", []) == []

    assert len(sb.create_block_on_rule(["fn", "sn"]).get_blocking_rule("duckdb")._equi_join_conditions) == 2
    assert len(sb.create_block_on_rule("fn", "sn").get_blocking_rule("duckdb")._equi_join_conditions) == 2
    assert len(sb.create_block_on_rule("fn").get_blocking_rule("duckdb")._equi_join_conditions) == 1

    split_rules = sb._build_blocking_rule_creator(brl.CustomRule("l.fn = r.fn OR l.sn = r.sn"))
    assert isinstance(split_rules, list)
    assert len(split_rules) == 2
    assert isinstance(sb._build_blocking_rule_creator(brl.block_on("fn")), _compat.BlockingRuleCreator)
    assert isinstance(sb._build_blocking_rule_creator({"block_on": ["fn", "sn"]}), _compat.BlockingRuleCreator)
    assert isinstance(sb._build_blocking_rule_creator({"columns": "fn"}), _compat.BlockingRuleCreator)
    for spec in (
        {"blocking_rule": "l.fn = r.fn"},
        {"sql_condition": "l.fn = r.fn"},
        {"rule": "l.fn = r.fn"},
        SimpleNamespace(blocking_rule="l.fn = r.fn"),
        SimpleNamespace(rule_sql="l.fn = r.fn"),
        SimpleNamespace(sql_condition="l.fn = r.fn"),
    ):
        assert "l.fn = r.fn" in sb._build_blocking_rule_creator(spec).get_blocking_rule("duckdb").blocking_rule_sql
    with pytest.raises(ValueError, match="cannot be empty"):
        sb._build_blocking_rule_creator(SimpleNamespace(sql_condition="  "))
    passthru_rule = SimpleNamespace(sql_condition=None, blocking_rule=None)
    assert isinstance(sb._build_blocking_rule_creator(brl.block_on("city")), _compat.BlockingRuleCreator)
    del passthru_rule


def test_levels_and_blocking_remaining_mutant_boundaries() -> None:
    """Kill remaining levels.py and blocking.py mutants on simplex edge cases, TF min_u, allow_non_exact_tf, array bounds, and dialects."""
    import sqlglot

    from fused_engine.splink_layer.settings import blocking as sb
    from fused_engine.splink_layer.settings import levels as sl

    # levels.py: line 100 (upper clamp before scaling), line 103 (eps=0.0 & total==2.0), line 105 (eps=0.0 when total<1)
    assert sl._clamp_and_normalize_probs([1.0, 0.5], eps=0.1) == pytest.approx([0.9 / 1.4, 0.5 / 1.4], abs=1e-12)
    assert sl._clamp_and_normalize_probs([1.0, 0.0], eps=0.0) == [1.0, 0.0]
    assert sl._clamp_and_normalize_probs([0.9, 0.9, 0.2], eps=0.1) == pytest.approx([0.45, 0.45, 0.1], abs=1e-12)
    assert sl._clamp_and_normalize_probs([0.4, 0.4], eps=0.0) == pytest.approx([0.5, 0.5], abs=1e-12)

    # levels.py: line 167 (tf_minimum_u_value preserved when set, omitted when None) & line 188 (allow_non_exact_tf default True)
    tf_min_cfg = settings.compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [
                {
                    "output_column_name": "fn",
                    "comparison_levels": [
                        {"sql_condition": '"fn_l" = "fn_r"', "tf_adjustment": True, "tf_minimum_u_value": 0.001},
                        {"sql_condition": "ELSE"},
                    ],
                },
                {
                    "output_column_name": "sn",
                    "comparison_levels": [
                        {"sql_condition": '"sn_l" = "sn_r"', "tf_adjustment": True},
                        {"sql_condition": "ELSE"},
                    ],
                },
            ],
        }
    )
    assert tf_min_cfg["comparisons"][0]["comparison_levels"][0]["tf_minimum_u_value"] == pytest.approx(0.001)
    assert "tf_minimum_u_value" not in tf_min_cfg["comparisons"][1]["comparison_levels"][0]
    fuzzy_tf_lv = settings._build_comparison_level_creator(
        {"sql_condition": 'jaro_winkler_similarity("fn_l", "fn_r") >= 0.9', "tf_adjustment": True}, "fn"
    ).get_comparison_level("duckdb")
    assert cast("Any", fuzzy_tf_lv).as_dict()["tf_adjustment_column"] == "fn"

    # blocking.py: lines 56, 67, 75, 85, 86, 89, 90, 252, 264, 276, 306
    assert sb._infer_explode_arrays("len(array_concat(l.tags, r.tags)) > 0") is None
    zero_arg_size = sqlglot.parse_one("size()", read="duckdb")
    assert sb._unwrap_len(zero_arg_size) is zero_arg_size
    assert sb._num_lit(sqlglot.parse_one("-1", read="duckdb")) == -1.0
    assert sb._num_lit(sqlglot.parse_one("1", read="duckdb")) == 1.0
    for out_of_range_rule in (
        "len(list_intersect(l.tags, r.tags)) > 2",
        "len(list_intersect(l.tags, r.tags)) >= -1",
        "2 < len(list_intersect(l.tags, r.tags))",
        "-1 <= len(list_intersect(l.tags, r.tags))",
    ):
        assert sb._infer_explode_arrays(out_of_range_rule) is None

    assert len(sb.create_block_on_rule(["fn"], "sn").get_blocking_rule("duckdb")._equi_join_conditions) == 2
    pg_rule = sb._compile_blocking_rule_sql("l.fn = r.fn", dial="postgres")
    assert getattr(pg_rule, "base_dialect_str", None) == "postgres"
    assert isinstance(sb._compile_blocking_rule_sql("l.fn = )("), _compat.BlockingRuleCreator)
    assert (
        'l."fn" = r."fn"'
        in sb._build_blocking_rule_creator({"columns": "fn"}).get_blocking_rule("duckdb").blocking_rule_sql
    )
    assert (
        'l."sn" = r."sn"'
        in sb._build_blocking_rule_creator({"block_on": ["fn", "sn"]}).get_blocking_rule("duckdb").blocking_rule_sql
    )


def test_settings_comparisons_remaining_mutant_boundaries() -> None:
    """Kill remaining settings/comparisons.py mutants on _unwrap_exact_null_casts, _dt_metrics, ordering, DOB empty lists, lat_col, and output name."""
    import splink.comparison_level_library as cll

    from fused_engine.splink_layer.settings import comparisons as sc

    # line 54: _unwrap_exact_null_casts default tf=False
    raw_cast = cl.CustomComparison(
        [
            cll.CustomLevel('CAST("zip_l" AS VARCHAR) IS NULL OR CAST("zip_r" AS VARCHAR) IS NULL').configure(
                is_null_level=True
            ),
            cll.CustomLevel('CAST("zip_l" AS VARCHAR) = CAST("zip_r" AS VARCHAR)'),
            cll.ElseLevel(),
        ],
        output_column_name="zip",
    )
    unwrapped = sc._unwrap_exact_null_casts(raw_cast, ["zip"]).create_comparison_dict("duckdb")
    assert unwrapped["comparison_levels"][1].get("tf_adjustment_column") is None

    # lines 120 & 122: _dt_metrics count=0 and empty non-list/tuple iterable
    assert sc._dt_metrics(None, "day", 0) == ["day"]
    assert sc._dt_metrics(set(), "day", 1) == []

    # line 132: ForenameSurnameComparison sorts unsorted score_thresholds descending
    fs_sorted = settings.build_splink_comparison(
        "ForenameSurnameComparison", "fn", surname_col_name="sn", score_thresholds=[0.88, 0.92]
    ).create_comparison_dict("duckdb")
    fs_sqls = [str(lv["sql_condition"]) for lv in fs_sorted["comparison_levels"]]
    assert next(i for i, s in enumerate(fs_sqls) if ">= 0.92" in s) < next(
        i for i, s in enumerate(fs_sqls) if ">= 0.88" in s
    )

    # line 146: DateOfBirthComparison with empty lists uses ["month", "year", "year"]
    dob_empty = settings.build_splink_comparison(
        "DateOfBirthComparison", "dob", datetime_thresholds=[], datetime_metrics=[]
    ).create_comparison_dict("duckdb")
    assert any("<= 1 month" in str(lv.get("label_for_charts")) for lv in dob_empty["comparison_levels"])

    # line 176: DistanceInKMAtThresholds uses explicit lat_col when given, else falls back to col
    km_explicit = settings.build_splink_comparison(
        "DistanceInKMAtThresholds", "col_a", lat_col="lat_x", long_col="lon_x"
    ).create_comparison_dict("duckdb")
    km_fallback = settings.build_splink_comparison(
        "DistanceInKMAtThresholds", "lat_col", long_col="lon_x"
    ).create_comparison_dict("duckdb")
    assert any("lat_x_l" in str(lv["sql_condition"]) for lv in km_explicit["comparison_levels"])
    assert any("lat_col_l" in str(lv["sql_condition"]) for lv in km_fallback["comparison_levels"])

    # line 234: PostcodeComparison sorts descending km_thresholds ascending
    pc_sorted = settings.build_splink_comparison(
        "PostcodeComparison", "pc", lat_col="lat_x", long_col="lon_x", km_thresholds=[100, 10, 1]
    ).create_comparison_dict("duckdb")
    pc_sqls = [str(lv["sql_condition"]) for lv in pc_sorted["comparison_levels"]]
    pc_idxs = [next(i for i, s in enumerate(pc_sqls) if tok in s) for tok in ("<= 1.0", "<= 10.0", "<= 100.0")]
    assert pc_idxs == sorted(pc_idxs)

    # line 316: _build_str_m_cmp uses comp.create_output_column_name() over raw column_name when quoted
    quoted_jw = settings.build_splink_comparison("JaroWinklerAtThresholds", '"my_col"').create_comparison_dict("duckdb")
    assert quoted_jw["output_column_name"] == "_my_col_"
