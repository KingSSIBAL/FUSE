"""Unit tests for Splink Layer EM training, Dirichlet m-estimation, prior estimation, blocking analysis, and charts."""

from __future__ import annotations

import math
import random
import tempfile
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
import splink.comparison_library as cl
import sqlglot
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st
from sqlglot import exp

from fused_engine.splink_layer import _compat, evaluation, predict, training, type_align

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import duckdb


def _pw_metrics(
    con: duckdb.DuckDBPyConnection, scored_table: str, truth_table: str, uid_col: str, clean_truth_sql: str, **kw: Any
) -> dict[str, float]:
    tw = kw.pop("threshold_weight", 0.0)
    recs = training.compute_splink_pairwise_truth_space(con, scored_table, truth_table, uid_col, clean_truth_sql, **kw)
    return training.extract_truth_space_metrics_at_threshold(recs, threshold_weight=tw)


def test_em_probabilities_simplex_exact_branches() -> None:
    """Verify exact boundaries in _project_bounded_simplex and _clamp_subfloor_levels."""
    from fused_engine.splink_layer.em import probabilities as em_prob

    eps = em_prob.PROB_EPSILON
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="total_mass"):
            em_prob._project_bounded_simplex([1.0], bad)
        with pytest.raises(ValueError, match="floor"):
            em_prob._project_bounded_simplex([1.0], 1.0, floor=bad)
    with pytest.raises(ValueError, match="floor"):
        em_prob._project_bounded_simplex([1.0], 1.0, floor=-1e-6)

    assert em_prob._project_bounded_simplex([], 0.5) == []
    assert em_prob._project_bounded_simplex([1.0], 0.05, floor=0.2) == pytest.approx([0.2])
    assert em_prob._project_bounded_simplex([1.0], 0.4, floor=0.1) == pytest.approx([0.4])
    assert em_prob._project_bounded_simplex([1.0], 1.5, floor=0.1) == pytest.approx([1.0 - eps])
    assert em_prob._project_bounded_simplex([1.0, 100.0], 0.4, floor=0.2) == pytest.approx([0.2, 0.2])
    assert em_prob._project_bounded_simplex([1.0, 100.0], 0.3, floor=0.2) == pytest.approx([0.2, 0.2])
    assert em_prob._project_bounded_simplex([1.0, 3.0], 1.0, floor=0.0) == pytest.approx([0.25, 0.75], abs=1e-12)
    assert em_prob._project_bounded_simplex([0.0, -1.0, float("nan")], 0.6, floor=0.1) == pytest.approx([0.2, 0.2, 0.2])
    assert em_prob._project_bounded_simplex([1e-308, 3e-308], 1.0) == pytest.approx([0.25, 0.75], abs=1e-12)

    comp_u_none = {
        "output_column_name": "c_un",
        "comparison_levels": [
            {"sql_condition": "l0", "u_probability": None, "m_probability": 0.0},
            {"sql_condition": "l1", "u_probability": None, "m_probability": 0.5},
        ],
    }
    res_un = em_prob._clamp_subfloor_levels(comp_u_none)
    assert [lv["m_probability"] for lv in res_un["comparison_levels"]] == pytest.approx([eps, 0.5 - eps], abs=1e-12)

    comp_hi1 = {
        "output_column_name": "c_hi1",
        "comparison_levels": [{"sql_condition": "l0", "m_probability": 1.0 - 1e-8, "u_probability": 1.0 - eps}],
    }
    res_hi1 = em_prob._clamp_subfloor_levels(comp_hi1)
    assert res_hi1["comparison_levels"][0]["m_probability"] == pytest.approx(1.0 - eps, abs=1e-12)
    assert res_hi1["comparison_levels"][0]["u_probability"] == 1.0 - eps


def test_em_probabilities_subfloor_and_median_exact_branches() -> None:
    """Verify _clamp_subfloor_levels cap/exact-preservation and _apply_median_probs branches."""
    from fused_engine.splink_layer.em import probabilities as em_prob

    eps = em_prob.PROB_EPSILON
    comp_eps = {
        "output_column_name": "c_eps",
        "comparison_levels": [
            {"sql_condition": "f", "m_probability": 0.6, "fix_m_probability": True, "u_probability": eps},
            {"sql_condition": "u1", "m_probability": 0.2, "u_probability": 0.5},
            {"sql_condition": "u2", "m_probability": 0.2 + 1e-10, "u_probability": 0.5 - eps},
        ],
    }
    res_eps = em_prob._clamp_subfloor_levels(comp_eps)
    assert res_eps["comparison_levels"][0]["u_probability"] == eps
    assert sum(lv["m_probability"] for lv in res_eps["comparison_levels"][1:]) == pytest.approx(0.4, abs=1e-13)

    comp_cap = {
        "output_column_name": "c_cap",
        "comparison_levels": [
            {"is_null_level": True, "sql_condition": "NULL"},
            {"sql_condition": "f", "m_probability": 0.6, "fix_m_probability": True, "u_probability": None},
            {"sql_condition": "u1", "m_probability": 0.3, "u_probability": 0.0},
            {"sql_condition": "u2", "m_probability": 0.3, "u_probability": 0.4},
        ],
    }
    res_cap = em_prob._clamp_subfloor_levels(comp_cap)
    nn_cap = res_cap["comparison_levels"][1:]
    assert nn_cap[0]["m_probability"] == pytest.approx(0.6)
    assert [nn_cap[1]["m_probability"], nn_cap[2]["m_probability"]] == pytest.approx([0.2, 0.2], abs=1e-12)
    assert [nn_cap[1]["u_probability"], nn_cap[2]["u_probability"]] == pytest.approx([eps, 0.4 - eps], abs=1e-12)

    comp_valid = {
        "output_column_name": "c_ok",
        "comparison_levels": [
            {"sql_condition": "f", "m_probability": 0.6, "fix_m_probability": True, "u_probability": 0.11},
            {"sql_condition": "u1", "m_probability": 0.2, "u_probability": 0.23},
            {"sql_condition": "u2", "m_probability": 0.2 + 5e-13, "u_probability": 0.37},
        ],
    }
    assert em_prob._clamp_subfloor_levels(comp_valid) == comp_valid

    comp_all_u_fixed = {
        "output_column_name": "c_uf",
        "comparison_levels": [
            {"sql_condition": "u1", "m_probability": 0.2, "u_probability": 0.5, "fix_u_probability": True},
            {"sql_condition": "u2", "m_probability": 0.2, "u_probability": None},
        ],
    }
    assert em_prob._clamp_subfloor_levels(comp_all_u_fixed) == comp_all_u_fixed

    comp_med = {
        "output_column_name": "c_med",
        "comparison_levels": [
            {"is_null_level": True, "sql_condition": "NULL"},
            {"sql_condition": "f", "m_probability": 0.4, "fix_m_probability": True, "u_probability": 0.2},
            {"sql_condition": "u1", "m_probability": 0.2, "u_probability": 0.2},
            {"sql_condition": "u2", "m_probability": 0.2, "u_probability": 0.2},
        ],
    }
    med_u_only = em_prob._apply_median_probs(comp_med, {("c_med", 1, "u"): [0.6], ("c_med", 2, "u"): [0.6]}, {"c_med"})
    nn_mu = med_u_only["comparison_levels"][1:]
    assert [nn_mu[1]["m_probability"], nn_mu[2]["m_probability"]] == pytest.approx([0.2, 0.2])
    assert sum(lv["u_probability"] for lv in nn_mu) == pytest.approx(1.0, abs=1e-12)

    med_m_fix = em_prob._apply_median_probs(comp_med, {("c_med", 1, "m"): [0.1], ("c_med", 2, "m"): [0.3]}, {"c_med"})
    nn_mf = med_m_fix["comparison_levels"][1:]
    assert nn_mf[0]["m_probability"] == pytest.approx(0.4)
    assert [nn_mf[1]["m_probability"], nn_mf[2]["m_probability"]] == pytest.approx([0.15, 0.45], abs=1e-12)

    comp_none = {
        "output_column_name": "c_none",
        "comparison_levels": [
            {"sql_condition": "l0", "m_probability": 0.2},
            {"sql_condition": "l1", "m_probability": 0.2},
            {"sql_condition": "l2", "m_probability": None},
        ],
    }
    med_none_small = em_prob._apply_median_probs(comp_none, {("c_none", 0, "m"): [0.2]}, {"c_none"})
    assert [
        med_none_small["comparison_levels"][0]["m_probability"],
        med_none_small["comparison_levels"][1]["m_probability"],
    ] == pytest.approx([0.2, 0.2], abs=1e-12)
    med_none_big = em_prob._apply_median_probs(
        comp_none, {("c_none", 0, "m"): [0.6], ("c_none", 1, "m"): [0.6]}, {"c_none"}
    )
    assert [
        med_none_big["comparison_levels"][0]["m_probability"],
        med_none_big["comparison_levels"][1]["m_probability"],
    ] == pytest.approx([0.5, 0.5], abs=1e-12)

    comp_all_fix = {
        "output_column_name": "c_af",
        "comparison_levels": [{"sql_condition": "l0", "m_probability": 1.0, "fix_m_probability": True}],
    }
    assert em_prob._apply_median_probs(comp_all_fix, {("c_af", 0, "m"): [0.5]}, {"c_af"}) == comp_all_fix


def test_dirichlet_shrinkage_prior_preserves_default_m_probabilities(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify estimate_m_from_pairwise_labels preserves default m-probability prior instead of uniform 0.5 collapse."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_dirichlet (unique_id INT, fn VARCHAR); "
        "INSERT INTO df_dirichlet VALUES (1, 'Alice'), (2, 'Alice'); "
        "CREATE TABLE labels_dirichlet (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO labels_dirichlet VALUES (1, 2, 1.0);"
    )
    linker = predict.create_splink_linker(
        con, "df_dirichlet", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    exact_lvl = linker._settings_obj.comparisons[0].comparison_levels[1]
    assert _compat.safe_level_probabilities(exact_lvl, raw=False)[0] == 0.95
    assert _compat.safe_level_probabilities(exact_lvl, raw=True)[0] is None

    # Act
    linker = training.estimate_m_from_pairwise_labels(linker, "labels_dirichlet", alpha_0=20.0)
    m_est = _compat.safe_level_probabilities(exact_lvl)[0]

    # Assert
    assert m_est is not None
    assert m_est > 0.9

    # Default alpha_0=20.0 when omitted
    linker_def = predict.create_splink_linker(
        con, "df_dirichlet", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    linker_def = training.estimate_m_from_pairwise_labels(linker_def, "labels_dirichlet")
    m_def = _compat.safe_level_probabilities(linker_def._settings_obj.comparisons[0].comparison_levels[1])[0]
    assert m_def == pytest.approx((1.0 + 20.0 * 0.95) / 21.0, abs=1e-6)


def test_unlinkables_chart_cleans_up_splink_tables(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify generate_unlinkables_chart drops internal __splink__df_self_link_% and __splink__blocked_id_pairs_% tables."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_unlink (unique_id INT, fn VARCHAR); INSERT INTO df_unlink VALUES (1, 'Alice'), (2, 'Bob'), (3, 'Charlie');"
    )
    linker = predict.create_splink_linker(
        con, "df_unlink", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )

    # Act
    chart = training.generate_unlinkables_chart(linker)
    remaining = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__df_self_link_%' OR table_name LIKE '__splink__blocked_id_pairs_%'"
        ).fetchall()
    ]

    # Assert
    assert isinstance(chart, dict)
    assert remaining == []


def test_chart_cleanup_keeps_other_jobs_splink_tables(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """A UI chart call must only drop tables it created, not a concurrent job's __splink__* tables on the shared DB."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_keep (unique_id INT, fn VARCHAR); INSERT INTO df_keep VALUES (1, 'Alice'), (2, 'Bob'), (3, 'Charlie');"
    )
    for tbl_name in ("__splink__df_predict_job123", "__splink__input_table_job123", "__splink__df_self_link_job123"):
        con.execute(f'CREATE TABLE "{tbl_name}" AS SELECT 1 AS x')
    linker = predict.create_splink_linker(
        con, "df_keep", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )

    # Act
    training.generate_unlinkables_chart(linker)
    kept = {
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '%job123'"
        ).fetchall()
    }

    # Assert
    assert kept == {"__splink__df_predict_job123", "__splink__input_table_job123", "__splink__df_self_link_job123"}


def test_estimate_probability_deterministic_rule_dict_and_cleanup(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify estimate_probability_two_random_records_match handles single dict rules without key iteration crash and cleans up tables."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_prior (unique_id INT, fn VARCHAR); INSERT INTO df_prior VALUES (1, 'Alice'), (2, 'Alice'), (3, 'Bob');"
    )

    # Act
    prob = training.estimate_probability_two_random_records_match(con, "df_prior", {"rule_sql": "fn_l = fn_r"})
    zero_prob = training.estimate_probability_two_random_records_match(con, "df_prior", "1 = 0")
    remaining = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name = 'result_df' OR table_name LIKE '__splink__df_count_%' OR table_name LIKE '__splink__input_table_%'"
        ).fetchall()
    ]
    validated_linker = predict.create_splink_linker(
        con,
        "df_prior",
        {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": zero_prob,
            "comparisons": [cl.ExactMatch("fn")],
        },
        validate_settings=True,
    )

    # Assert
    assert prob > 0.1
    assert zero_prob == pytest.approx(1e-9)
    assert remaining == []
    assert validated_linker is not None


def test_histogram_temp_tables_and_input_views_cleaned_up(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify generate_splink_match_weights_histogram cleans up lnk input tables and Splink histogram temp tables."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE scored_hist (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_hist VALUES (1, 2, 3.2), (2, 3, -1.5);"
    )

    # Act
    hist = training.generate_splink_match_weights_histogram(con, "scored_hist")
    remaining = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__input_table_%' OR table_name LIKE '__splink__df_hist_%' OR table_name LIKE '__splink__df_min_max_%'"
        ).fetchall()
    ]

    # Assert
    assert isinstance(hist, dict)
    assert remaining == []


def test_unlinkables_chart_reservoir_sampling_collision_and_cleanup(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify generate_unlinkables_chart uses unique input views on sampling, cleans up slnk tables, and keeps caller linker runnable."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE df_unlink_sample (unique_id INT, fn VARCHAR);")
    for idx in range(50):
        con.execute(f"INSERT INTO df_unlink_sample VALUES ({idx}, 'Person_{idx % 10}');")
    linker = predict.create_splink_linker(
        con,
        "df_unlink_sample",
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )
    caller_inputs = {s.physical_name for s in linker._input_tables_dict.values()}

    # Act
    chart = training.generate_unlinkables_chart(linker, max_rows=10)
    remaining = {
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_unlink_samp_%' OR table_name LIKE '__splink__df_self_link_%' OR table_name LIKE '__splink__blocked_id_pairs_%' OR table_name LIKE '__splink__input_table_%'"
        ).fetchall()
    }

    # Assert
    assert isinstance(chart, dict)
    assert remaining == caller_inputs
    assert len(linker.inference.predict().as_record_list()) > 0


def test_unnormalized_blocking_rules_across_training_and_blocking_analysis(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify unnormalized blocking rules with _l/_r suffixes are accepted by EM, count comparisons, n_largest_blocks, and probability estimation."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_rules (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO df_rules VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Smith'), (3, 'Bob', 'Jones');"
    )
    linker = predict.create_splink_linker(
        con,
        "df_rules",
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn"), cl.ExactMatch("sn")]},
        validate_settings=False,
    )

    # Act
    counts = training.count_splink_comparisons_from_blocking_rules(con, ["df_rules"], ["fn_l = fn_r"])
    largest = training.compute_splink_n_largest_blocks(con, "df_rules", "fn_l = fn_r", "fn IS NOT NULL", 1)
    leaked_largest = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_fuse_sk_%'"
        ).fetchall()
        if r[0] not in _compat.splink_table_names(linker)
    ]
    before_em = _compat.splink_table_names(linker)
    training.estimate_parameters_using_expectation_maximisation(linker, "fn_l = fn_r")
    exact_lvl = linker._settings_obj.comparisons[0].comparison_levels[1]
    leaked_em = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'"
        ).fetchall()
        if r[0] not in before_em
    ]

    con.execute('CREATE TEMP TABLE "__splink__tmp_cache_1" AS SELECT 1 AS x')
    linker._db_api._created_tables.add("__splink__tmp_cache_1")
    linker._intermediate_table_cache["__splink__tmp_cache"] = linker._table_to_splink_dataframe(
        "__splink__tmp_cache", "__splink__tmp_cache_1"
    )
    _compat.drop_created_tables(con, linker, before_em)
    prob = training.estimate_probability_two_random_records_match(con, "df_rules", "fn_l = fn_r")

    # Assert
    assert len(counts) > 0
    assert any(name == "Alice" for name, _ in largest)
    assert leaked_largest == []
    assert _compat.safe_level_probabilities(exact_lvl)[0] is not None
    assert leaked_em == []
    assert all(getattr(v, "physical_name", None) in before_em for v in linker._intermediate_table_cache.values())
    assert "__splink__tmp_cache" not in linker._intermediate_table_cache
    assert prob > 0.1


def test_dirichlet_shrinkage_exception_restores_priors(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify estimate_m_from_pairwise_labels restores saved priors when an exception occurs."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_err (unique_id INT, fn VARCHAR); "
        "INSERT INTO df_err VALUES (1, 'Alice'), (2, 'Alicia'); "
        "CREATE TABLE labels_err (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO labels_err VALUES (1, 2, 1.0);"
    )
    linker = predict.create_splink_linker(
        con, "df_err", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    exact_lvl = linker._settings_obj.comparisons[0].comparison_levels[1]
    init_m = exact_lvl.m_probability
    assert init_m == 0.95

    def _failing_estimate(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise RuntimeError("Simulated failure during pairwise estimation")

    monkeypatch.setattr(linker.training, "estimate_m_from_pairwise_labels", _failing_estimate)

    # Act / Assert
    with pytest.raises(RuntimeError, match="Simulated failure"):
        training.estimate_m_from_pairwise_labels(linker, "labels_err")
    assert exact_lvl.m_probability == init_m


def test_dirichlet_shrinkage_preserves_fixed_m_probabilities(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify estimate_m_from_pairwise_labels checks _fix_m_probability and does not zero out or update fixed levels."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_fix (unique_id INT, fn VARCHAR); "
        "INSERT INTO df_fix VALUES (1, 'Alice'), (2, 'Alicia'); "
        "CREATE TABLE labels_fix (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO labels_fix VALUES (1, 2, 1.0);"
    )
    linker = predict.create_splink_linker(
        con,
        "df_fix",
        {"link_type": "dedupe_only", "comparisons": [cl.LevenshteinAtThresholds("fn", [1, 2])]},
        validate_settings=False,
    )
    comp = linker._settings_obj.comparisons[0]
    exact_lvl = comp.comparison_levels[1]
    exact_lvl.m_probability = 0.95
    exact_lvl._fix_m_probability = True

    # Act
    linker = training.estimate_m_from_pairwise_labels(linker, "labels_fix")

    # Assert
    assert linker._settings_obj.comparisons[0].comparison_levels[1].m_probability == 0.95


def test_compute_splink_n_largest_blocks_asymmetric_multi_table(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify compute_splink_n_largest_blocks formats per-table filters without column not found crash on asymmetric rules."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE asym_l (unique_id INT, fn VARCHAR, city VARCHAR); "
        "INSERT INTO asym_l VALUES (1, 'Alice', 'London'), (2, 'Bob', 'London'), (3, NULL, 'London'); "
        "CREATE TABLE asym_r (unique_id INT, forename VARCHAR, town VARCHAR); "
        "INSERT INTO asym_r VALUES (10, 'Alice', 'London'), (20, 'Bob', 'London'), (30, NULL, 'London');"
    )

    # Act
    largest = training.compute_splink_n_largest_blocks(
        con, ["asym_l", "asym_r"], "l.fn = r.forename", "l.fn IS NOT NULL AND r.forename IS NOT NULL", 1
    )
    names = [name for name, _ in largest]

    # Assert
    assert "Alice" in names
    assert "Bob" in names
    assert "None" not in names
    assert "NULL" not in names


def test_dirichlet_shrinkage_per_comparison_null_counts_and_scoped_cleanup(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify estimate_m_from_pairwise_labels shrinks by per-comparison non-null n_c, preserves prior when n_c == 0, and drops only its own m_u_counts tables."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_null_m (unique_id INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO df_null_m VALUES (1, 'Alice', NULL), (2, 'Alice', NULL), (3, 'Bob', 'Smith'), (4, 'Bob', 'Smyth'); "
        "CREATE TABLE lbl_null_m (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_null_m VALUES (1, 2, 1.0); "
        'CREATE TABLE "__splink__m_u_counts_otherjob" (x INT);'
    )
    linker = predict.create_splink_linker(
        con,
        "df_null_m",
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn"), cl.LevenshteinAtThresholds("sn", [1, 2])]},
        validate_settings=False,
    )
    sn_comp = linker._settings_obj.comparisons[1]
    fixed_lvl = sn_comp.comparison_levels[1]
    fixed_lvl.m_probability = 0.8
    fixed_lvl._fix_m_probability = True
    unfixed_lvl = sn_comp.comparison_levels[2]
    prior_m = _compat.safe_level_probabilities(unfixed_lvl, raw=False)[0]
    assert prior_m is not None
    free_prior_total = sum(
        float(_compat.safe_level_probabilities(lv, raw=False)[0] or 0.0)
        for lv in sn_comp.comparison_levels
        if not lv.is_null_level and lv is not fixed_lvl
    )

    # Act
    linker = training.estimate_m_from_pairwise_labels(linker, "lbl_null_m", alpha_0=20.0)
    sn_comp = linker._settings_obj.comparisons[1]
    unfixed_lvl = sn_comp.comparison_levels[2]
    remaining_mu = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__m_u_counts%'"
        ).fetchall()
    ]

    con.execute("INSERT INTO lbl_null_m VALUES (3, 4, 1.0);")
    linker2 = predict.create_splink_linker(
        con,
        "df_null_m",
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn"), cl.LevenshteinAtThresholds("sn", [1, 2])]},
        validate_settings=False,
    )
    sn2_exact = linker2._settings_obj.comparisons[1].comparison_levels[1]
    prior_sn2 = float(_compat.safe_level_probabilities(sn2_exact, raw=False)[0] or 0.95)
    linker2 = training.estimate_m_from_pairwise_labels(linker2, "lbl_null_m", alpha_0=20.0)
    sn2_exact = linker2._settings_obj.comparisons[1].comparison_levels[1]

    # Assert
    assert _compat.safe_level_probabilities(unfixed_lvl)[0] == pytest.approx(0.2 * prior_m / free_prior_total)
    assert sum(
        float(_compat.safe_level_probabilities(lv)[0] or 0.0)
        for lv in sn_comp.comparison_levels
        if not lv.is_null_level
    ) == pytest.approx(1.0)
    assert remaining_mu == ["__splink__m_u_counts_otherjob"]
    expected = (20.0 * prior_sn2) / 21.0
    assert _compat.safe_level_probabilities(sn2_exact)[0] == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize(
    "fixed_values",
    [
        (1.01, None),
        (-0.01, None),
        (0.0, None),
        (1.0, None),
        (1e-7, None),
        (1.0 - 1e-7, None),
        (float("nan"), None),
        (float("inf"), None),
        (True, None),
        (0.6, 0.6),
        (0.6, 0.2),
    ],
    ids=[
        "over-one",
        "negative",
        "zero",
        "one",
        "below-eps",
        "above-1-minus-eps",
        "nan",
        "inf",
        "bool",
        "sum-over-one",
        "all-fixed-under-one",
    ],
)
def test_dirichlet_shrinkage_rejects_invalid_fixed_m_probabilities(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, fixed_values: tuple[Any, Any]
) -> None:
    """Verify estimate_m_from_pairwise_labels rejects invalid, non-finite, bool, out-of-bounds, and non-unit fixed m vectors."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE OR REPLACE TABLE df_inv_fix (unique_id INT, fn VARCHAR); "
        "INSERT INTO df_inv_fix VALUES (1, 'Alice'), (2, 'Alice'); "
        "CREATE OR REPLACE TABLE lbl_inv_fix (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_inv_fix VALUES (1, 2, 1.0);"
    )
    linker = predict.create_splink_linker(
        con, "df_inv_fix", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    levels = [lv for lv in linker._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    for lv, prob in zip(levels, fixed_values, strict=True):
        if prob is not None:
            lv.__dict__["_m_probability"] = prob
            lv._fix_m_probability = True
    with pytest.raises(ValueError, match="Fixed m probabilities"):
        training.estimate_m_from_pairwise_labels(linker, "lbl_inv_fix")


def test_dirichlet_shrinkage_ieee_sum_near_boundary_projection_charts_and_save_reload(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify IEEE-754 all-fixed [0.34, 0.56, 0.1], insufficient residual rejection, bounded simplex projection, charts, and save/reload invariance."""
    from fused_engine.training import _clamp_settings_probabilities

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_bndry (unique_id INT, fn VARCHAR); "
        "INSERT INTO df_bndry VALUES (1, 'Alice'), (2, 'Alice'), (3, 'Bob'); "
        "CREATE TABLE lbl_bndry (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_bndry VALUES (1, 2, 1.0);"
    )

    # 1. IEEE-754 sum([0.34, 0.56, 0.1]) == 1.0000000000000002 must be accepted
    lnk_ieee = predict.create_splink_linker(
        con,
        "df_bndry",
        {"link_type": "dedupe_only", "comparisons": [cl.LevenshteinAtThresholds("fn", [1])]},
        validate_settings=False,
    )
    ieee_lvs = [lv for lv in lnk_ieee._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    for lv, p in zip(ieee_lvs, (0.34, 0.56, 0.1), strict=True):
        lv.m_probability = p
        lv._fix_m_probability = True
    lnk_ieee = training.estimate_m_from_pairwise_labels(lnk_ieee, "lbl_bndry")
    assert [
        float(lv.m_probability or 0.0)
        for lv in lnk_ieee._settings_obj.comparisons[0].comparison_levels
        if not lv.is_null_level
    ] == pytest.approx([0.34, 0.56, 0.1])

    # 2. Insufficient residual mass for 2 unfixed levels (1 - 0.9999985 = 1.5e-6 < 2e-6) must raise
    lnk_tight = predict.create_splink_linker(
        con,
        "df_bndry",
        {"link_type": "dedupe_only", "comparisons": [cl.LevenshteinAtThresholds("fn", [1])]},
        validate_settings=False,
    )
    tight_lvs = [lv for lv in lnk_tight._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    tight_lvs[0].m_probability = 1.0 - 1.5e-6
    tight_lvs[0]._fix_m_probability = True
    with pytest.raises(ValueError, match="Fixed m probabilities"):
        training.estimate_m_from_pairwise_labels(lnk_tight, "lbl_bndry")

    # 3. Near-boundary fixed=0.999995 with free priors (0.9, 0.1) -> bounded simplex [0.999995, 4e-6, 1e-6]
    lnk_proj = predict.create_splink_linker(
        con,
        "df_bndry",
        {"link_type": "dedupe_only", "comparisons": [cl.LevenshteinAtThresholds("fn", [1])]},
        validate_settings=False,
    )
    proj_lvs = [lv for lv in lnk_proj._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    proj_lvs[0].m_probability = 0.999995
    proj_lvs[0]._fix_m_probability = True
    proj_lvs[1].m_probability = 0.9
    proj_lvs[2].m_probability = 0.1
    for lv in proj_lvs:
        lv.u_probability = 1.0 / 3.0
    lnk_proj = training.estimate_m_from_pairwise_labels(lnk_proj, "lbl_bndry", alpha_0=20.0)
    proj_lvs = [lv for lv in lnk_proj._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]

    got_m = [float(lv.m_probability or 0.0) for lv in proj_lvs]
    assert got_m == pytest.approx([0.999995, 4e-6, 1e-6], abs=1e-12)
    assert sum(got_m) == pytest.approx(1.0, abs=1e-12)
    assert all(p >= training.PROB_EPSILON for p in got_m)
    charts = training.generate_model_charts(lnk_proj)
    assert "match_weights_chart" in charts
    saved = _clamp_settings_probabilities(lnk_proj.misc.save_model_to_json())
    saved_m = [
        float(lv["m_probability"]) for lv in saved["comparisons"][0]["comparison_levels"] if not lv.get("is_null_level")
    ]
    assert saved_m == pytest.approx([0.999995, 4e-6, 1e-6], abs=1e-12)

    # 4. Direct clamp_linker_probabilities preserves bounded residual simplex
    proj_lvs[1].m_probability = 9e-7
    proj_lvs[2].m_probability = 1e-7
    lnk_proj = training.clamp_linker_probabilities(lnk_proj)
    assert [
        float(lv.m_probability or 0.0)
        for lv in lnk_proj._settings_obj.comparisons[0].comparison_levels
        if not lv.is_null_level
    ] == pytest.approx([0.999995, 4e-6, 1e-6], abs=1e-12)

    # 5. Unfixed level holding Splink LEVEL_NOT_OBSERVED_TEXT alongside 0.0 or 5e-6 still projects cleanly
    proj_lvs = [lv for lv in lnk_proj._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    proj_lvs[1]._m_probability = 0.0
    proj_lvs[2]._m_probability = "level not observed in training dataset"
    lnk_proj = training.clamp_linker_probabilities(lnk_proj)
    got_lno_zero = [
        float(lv.m_probability or 0.0)
        for lv in lnk_proj._settings_obj.comparisons[0].comparison_levels
        if not lv.is_null_level
    ]
    assert sum(got_lno_zero) == pytest.approx(1.0, abs=1e-12)
    assert all(p >= training.PROB_EPSILON for p in got_lno_zero)
    assert "match_weights_chart" in training.generate_model_charts(lnk_proj)

    lvs2 = [lv for lv in lnk_proj._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    lvs2[1]._m_probability, lvs2[2]._m_probability = 5e-6, "level not observed in training dataset"
    lnk_proj = training.clamp_linker_probabilities(lnk_proj)
    assert [
        float(lv.m_probability or 0.0)
        for lv in lnk_proj._settings_obj.comparisons[0].comparison_levels
        if not lv.is_null_level
    ] == pytest.approx([0.999995, 4e-6, 1e-6], abs=1e-12)


def test_custom_unique_id_labels_aliasing_for_m_and_eval(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _chk_lbls aliases unique_id_l/r to <uid_col>_l/r for custom unique_id_column_name (with or without clerical_match_score)."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_cust_uid (person_id INT, fn VARCHAR); "
        "INSERT INTO df_cust_uid VALUES (1, 'Alice'), (2, 'Alice'), (3, 'Bob'); "
        "CREATE TABLE lbl_cust_uid (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_cust_uid VALUES (1, 2, 1.0), (1, 3, 0.0); "
        "CREATE TABLE lbl_cust_no_score (unique_id_l INT, unique_id_r INT); "
        "INSERT INTO lbl_cust_no_score VALUES (1, 2);"
    )
    linker = predict.create_splink_linker(
        con,
        "df_cust_uid",
        {"link_type": "dedupe_only", "unique_id_column_name": "person_id", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )
    seen_cols: list[list[str]] = []
    orig_eval = linker.evaluation.accuracy_analysis_from_labels_table

    def _spy_eval(tbl_name: str, **kw: Any) -> Any:
        del kw
        seen_cols.append([str(r[0]) for r in con.execute(f'DESCRIBE "{tbl_name}"').fetchall()])
        return MagicMock(as_record_list=lambda: [{"f1": 1.0}])

    # Act
    training.estimate_m_from_pairwise_labels(linker, "lbl_cust_uid")
    m_est = _compat.safe_level_probabilities(linker._settings_obj.comparisons[0].comparison_levels[1])[0]
    eval_rows = training.evaluate_thresholds_from_labels(linker, "lbl_cust_uid")

    monkeypatch.setattr(linker.evaluation, "accuracy_analysis_from_labels_table", _spy_eval)
    no_score_eval = training.evaluate_thresholds_from_labels(linker, "lbl_cust_no_score")
    monkeypatch.setattr(linker.evaluation, "accuracy_analysis_from_labels_table", orig_eval)
    training.estimate_m_from_pairwise_labels(linker, "lbl_cust_no_score")

    # Assert
    assert m_est is not None
    assert m_est > 0.5
    assert len(eval_rows) > 0
    assert "f1" in eval_rows[0]
    assert no_score_eval == [{"f1": 1.0}]
    assert seen_cols == [["person_id_l", "person_id_r"]]
    assert _compat.safe_level_probabilities(linker._settings_obj.comparisons[0].comparison_levels[1])[0] is not None


def test_estimate_prior_multisource_custom_uid_and_fuse_uid_fallback(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify prior estimation preserves multi-source input_tables with custom UID or per-table __fuse_uid projection."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE src_m1 (person_id INT, fn VARCHAR); INSERT INTO src_m1 VALUES (1, 'Alice'), (2, 'Bob'); "
        "CREATE TABLE src_m2 (person_id INT, fn VARCHAR); INSERT INTO src_m2 VALUES (10, 'Alice'), (20, 'Carol'); "
        "CREATE TABLE src_diff1 (id_a INT, fn VARCHAR); INSERT INTO src_diff1 VALUES (1, 'Alice'), (2, 'Bob'); "
        "CREATE TABLE src_diff2 (id_b INT, fn VARCHAR); INSERT INTO src_diff2 VALUES (10, 'Alice'), (20, 'Carol');"
    )

    # Act
    p_custom = training.estimate_probability_two_random_records_match(
        con,
        "src_m1",
        "fn_l = fn_r",
        input_tables={"m1": "src_m1", "m2": "src_m2"},
        link_type="link_only",
        unique_id_column_name="person_id",
    )
    p_proj = training.estimate_probability_two_random_records_match(
        con, "src_diff1", "fn_l = fn_r", input_tables={"d1": "src_diff1", "d2": "src_diff2"}, link_type="link_only"
    )
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name = 'result_df'"
        ).fetchall()
    ]

    # Assert
    assert p_custom == pytest.approx(0.25)
    assert p_proj == pytest.approx(0.25)
    assert leaked == []


def test_estimate_prior_multisource_asymmetric_schemas(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify _build_prior_targets NULL-pads union columns for both common-UID and __fuse_uid multi-source asymmetric schemas."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE asym_p1 (unique_id INT, fn VARCHAR, email VARCHAR); INSERT INTO asym_p1 VALUES (1, 'Alice', 'a@x'), (2, 'Bob', 'b@x'); "
        "CREATE TABLE asym_p2 (unique_id INT, fn VARCHAR, phone VARCHAR); INSERT INTO asym_p2 VALUES (10, 'Alice', '555'), (20, 'Carol', '999'); "
        "CREATE TABLE asym_u1 (id_a INT, fn VARCHAR, tags VARCHAR[]); INSERT INTO asym_u1 VALUES (1, 'Alice', ['x']), (2, 'Bob', ['y']); "
        "CREATE TABLE asym_u2 (id_b INT, fn VARCHAR, phone VARCHAR); INSERT INTO asym_u2 VALUES (10, 'Alice', '555'), (20, 'Carol', '999');"
    )

    # Act
    p_common = training.estimate_probability_two_random_records_match(
        con,
        "asym_p1",
        ["l.fn = r.fn", "l.email = r.email"],
        input_tables={"p1": "asym_p1", "p2": "asym_p2"},
        link_type="link_only",
    )
    p_synth = training.estimate_probability_two_random_records_match(
        con,
        "asym_u1",
        ["l.fn = r.fn", "l.phone = r.phone"],
        input_tables={"u1": "asym_u1", "u2": "asym_u2"},
        link_type="link_only",
    )
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name = 'result_df'"
        ).fetchall()
    ]

    # Assert
    assert p_common == pytest.approx(0.25)
    assert p_synth == pytest.approx(0.25)
    assert leaked == []


def test_training_normalizes_link_type_variants(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify training helpers normalize link_type variants ('link_dedupe', 'LINK_AND_DEDUPE', 'LINK_ONLY', 'dedupe')."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE lt_a (unique_id INT, fn VARCHAR, cluster INT); INSERT INTO lt_a VALUES (1, 'Alice', 1), (2, 'Alice', 1); "
        "CREATE TABLE lt_b (unique_id INT, fn VARCHAR, cluster INT); INSERT INTO lt_b VALUES (10, 'Alice', 1), (20, 'Bob', 2); "
        "CREATE TABLE lt_truth AS SELECT *, 'lt_a' AS source_dataset FROM lt_a UNION ALL SELECT *, 'lt_b' AS source_dataset FROM lt_b; "
        "CREATE TABLE lt_scored (unique_id_l INT, source_dataset_l VARCHAR, unique_id_r INT, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO lt_scored VALUES (1, 'lt_a', 10, 'lt_b', 5.0);"
    )

    # Act
    c_ld = training.count_splink_comparisons_from_blocking_rules(
        con, ["lt_a", "lt_b"], ["l.fn = r.fn"], link_type="link_dedupe"
    )
    c_up = training.count_splink_comparisons_from_blocking_rules(
        con, ["lt_a", "lt_b"], ["l.fn = r.fn"], link_type="LINK_AND_DEDUPE"
    )
    c_lo = training.count_splink_comparisons_from_blocking_rules(
        con, ["lt_a", "lt_b"], ["l.fn = r.fn"], link_type="LINK_ONLY"
    )
    c_de = training.count_splink_comparisons_from_blocking_rules(
        con, ["lt_a", "lt_b"], ["l.fn = r.fn"], link_type="dedupe"
    )
    m_ld = _pw_metrics(con, "lt_scored", "lt_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="link_dedupe")
    m_up = _pw_metrics(
        con, "lt_scored", "lt_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="LINK_AND_DEDUPE"
    )
    m_lo = _pw_metrics(con, "lt_scored", "lt_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="LINK_ONLY")

    # Assert
    assert c_ld[0]["marginal_comparison_count"] == 3
    assert c_up[0]["marginal_comparison_count"] == 3
    assert c_lo[0]["marginal_comparison_count"] == 2
    assert c_de[0]["marginal_comparison_count"] == 1
    assert m_ld["recall"] == pytest.approx(1 / 3)
    assert m_up["recall"] == pytest.approx(1 / 3)
    assert m_lo["recall"] == pytest.approx(0.5)


def test_chk_lbls_aliases_custom_source_dataset_for_m_and_eval(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify _chk_lbls aliases source_dataset_l/r to <src_col>_l/r on multi-source Linkers with custom source_dataset_column_name."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE cs_concat (person_id INT, src_origin VARCHAR, fn VARCHAR); "
        "INSERT INTO cs_concat VALUES (1, 'src_a', 'Alice'), (2, 'src_a', 'Bob'), (10, 'src_b', 'Alice'), (20, 'src_b', 'Carol'); "
        "CREATE TABLE lbl_cust_src (unique_id_l INT, source_dataset_l VARCHAR, unique_id_r INT, source_dataset_r VARCHAR, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_cust_src VALUES (1, 'src_a', 10, 'src_b', 1.0), (2, 'src_a', 20, 'src_b', 0.0);"
    )
    cfg = {
        "link_type": "link_only",
        "unique_id_column_name": "person_id",
        "source_dataset_column_name": "src_origin",
        "comparisons": [cl.ExactMatch("fn")],
    }
    linker = predict.create_splink_linker(con, "cs_concat", cfg, validate_settings=False)

    # Act
    training.estimate_m_from_pairwise_labels(linker, "lbl_cust_src")
    eval_rows = training.evaluate_thresholds_from_labels(linker, "lbl_cust_src")

    # Assert
    m_est = _compat.safe_level_probabilities(linker._settings_obj.comparisons[0].comparison_levels[1])[0]
    assert m_est is not None
    assert m_est > 0.5
    assert len(eval_rows) > 0
    assert "f1" in eval_rows[0]


def test_training_splits_top_level_or_blocking_rules_without_cartesian(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify training reuses _build_blocking_rule_creator to split OR rules across count, prior, and EM without cartesian joins."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE or_trn (unique_id INT, zip VARCHAR, city VARCHAR, tags VARCHAR[]); "
        "INSERT INTO or_trn VALUES (1, '10001', 'NY', ['a']), (2, '10001', 'NY', ['a']), (3, '20002', 'LA', ['b']), (4, '30003', 'LA', ['b']), (5, '40004', 'SF', ['c']);"
    )
    disj_rule = "l.zip = r.zip OR array_has_any(l.tags, r.tags)"
    linker = predict.create_splink_linker(
        con,
        "or_trn",
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("zip"), cl.ExactMatch("city")]},
        validate_settings=False,
    )

    # Act
    cnt_recs = training.count_splink_comparisons_from_blocking_rules(con, ["or_trn"], [disj_rule])
    prior = training.estimate_probability_two_random_records_match(con, "or_trn", disj_rule)
    training.estimate_parameters_using_expectation_maximisation(linker, "l.zip = r.zip OR l.city = r.city")
    training.estimate_parameters_using_expectation_maximisation(linker, disj_rule)

    # Assert
    assert not hasattr(training, "_norm_blocking_rule")
    assert len(cnt_recs) == 2
    assert all(r.get("equi_join_conditions") for r in cnt_recs)
    assert [r["marginal_comparison_count"] for r in cnt_recs] == [1, 1]
    assert prior == pytest.approx(0.2)
    assert _compat.safe_level_probabilities(linker._settings_obj.comparisons[0].comparison_levels[1])[0] is not None


def test_match_weights_histogram_empty_raises_and_avoids_tempdir(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify generate_splink_match_weights_histogram raises ValueError on empty weights and runs without TemporaryDirectory."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE empty_mwh (match_weight DOUBLE); INSERT INTO empty_mwh VALUES (NULL);")
    monkeypatch.setattr(
        tempfile, "TemporaryDirectory", MagicMock(side_effect=AssertionError("TemporaryDirectory should not be used"))
    )

    # Act / Assert
    with pytest.raises(ValueError, match="zero non-null match weights"):
        training.generate_splink_match_weights_histogram(con, "empty_mwh")
    spec = training.generate_splink_match_weights_histogram(
        con, "SELECT 2.5 AS match_weight UNION ALL SELECT -1.0 AS match_weight"
    )
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fused_mwh_%' OR table_name LIKE '__splink__%'"
        ).fetchall()
    ]
    assert "encoding" in spec
    assert leaked == []


def test_exploratory_completeness_display_names_and_profile_column_sampling_cleanup(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify multi-source completeness display names, profile_columns scalar/AST guards, and reservoir cleanup."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE src_a (unique_id INT, first_name VARCHAR, age INT, __row INT); INSERT INTO src_a VALUES (1, 'Alice', 30, 1), (2, NULL, 25, 2);"
    )
    con.execute(
        "CREATE TABLE src_b (unique_id INT, first_name VARCHAR, city VARCHAR); INSERT INTO src_b VALUES (1, 'Bob', 'NYC');"
    )
    rows = ", ".join(f"({idx}, 'Name{idx % 7}', {20 + idx}, NULL)" for idx in range(1, 26))
    con.execute(
        f"CREATE TABLE prof_tbl (unique_id INT, first_name VARCHAR, age INT, empty_col VARCHAR); INSERT INTO prof_tbl VALUES {rows};"
    )
    bad_cases = [
        ("", "cannot be empty"),
        ("unknown_col", "unqualified columns"),
        ("prof_tbl.first_name", "unqualified columns"),
        ("read_csv('evil.csv')", "Prohibited SQL function"),
        ("1 + 1", "unqualified columns"),
        ("count(first_name)", "scalar expression"),
        ("row_number() OVER ()", "scalar expression"),
        ("(SELECT max(age) FROM prof_tbl)", r"(?i)(subquer|scalar|select|prohibited)"),
        ("first_name; DROP TABLE prof_tbl", "Invalid WHERE clause"),
        (r"first_name || E'\\'", "scalar expression"),
        ("CAST(first_name AS INT)", r"(?i)(convert|cast|evaluation)"),
    ]

    # Act
    report = _compat.verify_splink_compat()
    comp_spec = training.generate_splink_completeness_chart(
        con, ["src_a", "src_b"], display_names=["Customers' A", "Orders"]
    )
    spec_col = training.generate_splink_profile_column_chart(con, "prof_tbl", "first_name", max_rows=10, seed=7)
    empty_spec = training.generate_splink_profile_column_chart(con, "prof_tbl", "empty_col")
    spec_expr = training.generate_splink_profile_column_chart(con, "prof_tbl", "substr(first_name, 1, 3)", max_rows=100)
    spec_arith = training.generate_splink_profile_column_chart(con, "prof_tbl", "age + 1", max_rows=100)

    # Assert
    assert {"splink.ColumnExpression", "splink.exploratory.profile_columns"} <= set(report["checked_symbols"])
    vals = comp_spec["data"]["values"]
    col_names = {r.get("column_name") for r in vals}
    assert {r.get("source_dataset") for r in vals} == {"Customers' A", "Orders"}
    assert {"age", "city"} <= col_names
    assert "__row" not in col_names

    vconcat_col = spec_col.get("vconcat")
    assert isinstance(vconcat_col, list)
    assert len(vconcat_col) > 0
    assert empty_spec == {}
    vconcat_expr = spec_expr.get("vconcat")
    assert isinstance(vconcat_expr, list)
    assert len(vconcat_expr) > 0
    vconcat_arith = spec_arith.get("vconcat")
    assert isinstance(vconcat_arith, list)
    assert len(vconcat_arith) > 0

    for bad_col, err_pat in bad_cases:
        with pytest.raises(ValueError, match=err_pat) as exc_info:
            training.generate_splink_profile_column_chart(con, "prof_tbl", bad_col)
        assert "__splink__" not in str(exc_info.value)

    remaining = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    assert remaining == {"src_a", "src_b", "prof_tbl"}


def test_dirichlet_shrinkage_reused_linker_fixed_absorb_and_trained_m_sync(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify direct m_u_counts shrinkage on reused EM linkers, fixed-level hit absorption, alpha_0=0, and rollback of _trained_m_probabilities."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_reuse (unique_id INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO df_reuse VALUES (1, 'Alice', 'Smith'), (2, 'Alicx', 'Smith'), (3, 'Bob', 'Smith'), (4, 'Bob', 'Smith'), (5, 'Carol', 'White'), (6, 'Dave', 'Brown'); "
        "CREATE TABLE lbl_reuse (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_reuse VALUES (1, 2, 1.0);"
    )
    cfg = {"link_type": "dedupe_only", "comparisons": [cl.LevenshteinAtThresholds("fn", [1, 2]), cl.ExactMatch("sn")]}
    linker = predict.create_splink_linker(con, "df_reuse", cfg, validate_settings=False)
    training.estimate_u_using_random_sampling(linker, max_pairs=100, seed=42)
    training.estimate_parameters_using_expectation_maximisation(linker, "l.sn = r.sn")
    fn_levels = [lv for lv in linker._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    m0_exact = float(fn_levels[0].m_probability or 0.0)
    m0_lev1 = float(fn_levels[1].m_probability or 0.0)
    m0_sum = sum(float(_compat.safe_level_probabilities(lv, raw=False)[0] or 0.0) for lv in fn_levels)
    saved_trained_before_err = list(fn_levels[0]._trained_m_probabilities)
    assert len(saved_trained_before_err) > 0

    monkeypatch.setattr(
        linker.training,
        "estimate_m_from_pairwise_labels",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        training.estimate_m_from_pairwise_labels(linker, "lbl_reuse", alpha_0=20.0)
    assert fn_levels[0].m_probability == pytest.approx(m0_exact)
    assert fn_levels[0]._trained_m_probabilities == saved_trained_before_err
    monkeypatch.undo()

    # Act: Reused EM linker where 0 hits land on exact (c_0 = 0) and 1 hit lands on lev1 (c_1 = 1, n_c = 1)
    linker = training.estimate_m_from_pairwise_labels(linker, "lbl_reuse", alpha_0=20.0)
    fn_levels = [lv for lv in linker._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    shrunk_exact = float(fn_levels[0].m_probability or 0.0)
    shrunk_lev1 = float(fn_levels[1].m_probability or 0.0)
    linker = training.estimate_u_using_random_sampling(linker, max_pairs=100, seed=42)
    fn_levels = [lv for lv in linker._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    charts = training.generate_model_charts(linker)

    # Fixed exact level absorbs 100% of positive hits (n_c = 1, unfixed c_k = 0)
    con.execute(
        "CREATE TABLE lbl_exact_hit (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); INSERT INTO lbl_exact_hit VALUES (3, 4, 1.0);"
    )
    linker_fix = predict.create_splink_linker(
        con,
        "df_reuse",
        {"link_type": "dedupe_only", "comparisons": [cl.LevenshteinAtThresholds("fn", [1, 2])]},
        validate_settings=False,
    )
    fix_levels = [lv for lv in linker_fix._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    fix_levels[0].m_probability = 0.95
    fix_levels[0]._fix_m_probability = True
    reg_unfixed = float(_compat.safe_level_probabilities(fix_levels[1], raw=False)[0] or 0.0)
    unfixed_sum = sum(float(_compat.safe_level_probabilities(lv, raw=False)[0] or 0.0) for lv in fix_levels[1:])
    linker_fix = training.estimate_m_from_pairwise_labels(linker_fix, "lbl_exact_hit", alpha_0=20.0)
    fix_levels = [lv for lv in linker_fix._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]

    linker_mle = predict.create_splink_linker(
        con, "df_reuse", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    linker_mle = training.estimate_m_from_pairwise_labels(linker_mle, "lbl_exact_hit", alpha_0=0.0)
    mle_levels = [lv for lv in linker_mle._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]

    # Assert
    assert shrunk_exact == pytest.approx((20.0 * (m0_exact / m0_sum)) / 21.0)
    assert shrunk_lev1 == pytest.approx((1.0 + 20.0 * (m0_lev1 / m0_sum)) / 21.0)
    assert sum(float(lv.m_probability or 0.0) for lv in fn_levels) == pytest.approx(1.0)
    assert float(fn_levels[0].m_probability or 0.0) == pytest.approx(shrunk_exact)
    assert float(fn_levels[1].m_probability or 0.0) == pytest.approx(shrunk_lev1)
    assert "parameter_estimate_comparisons_chart" in charts
    assert fix_levels[0].m_probability == pytest.approx(0.95)
    assert fix_levels[1].m_probability == pytest.approx(0.05 * (reg_unfixed / unfixed_sum))
    assert sum(float(lv.m_probability or 0.0) for lv in fix_levels) == pytest.approx(1.0)
    assert mle_levels[0].m_probability == pytest.approx(1.0 - 1e-6)
    assert mle_levels[1].m_probability == pytest.approx(1e-6)


def test_pairwise_truth_metrics_single_dedupe_ignores_provenance_source_dataset(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify compute_splink_pairwise_truth_space joins bare UIDs when single_dedupe=True even if truth table has source_dataset."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE hosp_truth (unique_id INT, source_dataset VARCHAR, cluster INT); "
        "INSERT INTO hosp_truth VALUES (1, 'HospA', 10), (2, 'HospB', 10), (3, 'HospA', 20); "
        "CREATE TABLE hosp_scored (unique_id_l INT, source_dataset_l VARCHAR, unique_id_r INT, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO hosp_scored VALUES (1, 'default', 2, 'default', 5.5), (1, 'default', 3, 'default', -4.0);"
    )

    # Act
    metrics = _pw_metrics(
        con,
        "hosp_scored",
        "hosp_truth",
        "unique_id",
        "CAST(cluster AS VARCHAR)",
        link_type="dedupe_only",
        single_dedupe=True,
        threshold_weight=0.0,
    )

    # Assert
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)


@given(
    p0=st.floats(min_value=0.05, max_value=0.8),
    p1=st.floats(min_value=0.05, max_value=0.8),
    p2=st.floats(min_value=0.05, max_value=0.8),
    c0=st.integers(min_value=0, max_value=20),
    c1=st.integers(min_value=0, max_value=20),
    c2=st.integers(min_value=1, max_value=20),
)
@hyp_settings(max_examples=25, deadline=None)
def test_dirichlet_shrinkage_simplex_normalization_property(
    p0: float, p1: float, p2: float, c0: int, c1: int, c2: int
) -> None:
    """Verify _shrink_comparison_m_dict normalizes unfixed priors and posterior onto residual simplex mass (#21)."""
    from fused_engine.splink_layer.em import _shrink_comparison_m_dict

    comp_d = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"fix_m_probability": False, "is_null_level": False},
            {"fix_m_probability": False, "is_null_level": False},
            {"fix_m_probability": False, "is_null_level": False},
        ],
    }
    n_tot = float(c0 + c1 + c2)
    patched = _shrink_comparison_m_dict(
        comp_d,
        [2, 1, 0],
        [p0, p1, p2],
        has_mu=True,
        level_counts={("fn", 2): float(c0), ("fn", 1): float(c1), ("fn", 0): float(c2)},
        comp_counts={"fn": n_tot},
        pos_cnt=int(n_tot),
        alpha_0=20.0,
    )
    out = [float(lv["m_probability"]) for lv in patched["comparison_levels"]]
    assert sum(out) == pytest.approx(1.0, abs=5e-6)


def test_truth_space_float32_drift_pr_auc_ties_ht_greatest_and_ubigint_holdout(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify truth_space float32 normalization (#1), bf1/PR-AUC tie-breaking (#40), HT GREATEST (#27-partA), and UBIGINT holdout (#11)."""
    # Arrange
    con = ephemeral_duckdb_con
    lbl_sql = "SELECT 1.0::DOUBLE AS clerical_match_score, TRUE AS found_by_blocking_rules, -0.3::DOUBLE AS match_weight UNION ALL SELECT 0.0::DOUBLE, TRUE, -5.0::DOUBLE"
    ht_sql = "SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 2.0::DOUBLE AS match_weight, TRUE AS found_by_blocking_rules UNION ALL SELECT 0, 0.0::DOUBLE, -2.0::DOUBLE, TRUE"
    con.execute(
        "CREATE TABLE ub_src (unique_id UBIGINT, fn VARCHAR); "
        "INSERT INTO ub_src VALUES (10000000000000000001, 'Alice'), (10000000000000000002, 'Alice'), (10000000000000000003, 'Bob'); "
        "CREATE TABLE ub_lbl (unique_id_l VARCHAR, unique_id_r VARCHAR, clerical_match_score DOUBLE, band_id INT); "
        "INSERT INTO ub_lbl VALUES ('10000000000000000001', '10000000000000000002', 1.0, 0), ('10000000000000000001', '10000000000000000003', 0.0, 0);"
    )
    lnk = predict.create_splink_linker(
        con,
        "ub_src",
        {"link_type": "dedupe_only", "probability_two_random_records_match": 0.2, "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )
    tie_a = [
        {"truth_threshold": 1.0, "recall": 0.5, "precision": 1.0, "tp": 1.0, "fp": 0.0},
        {"truth_threshold": 1.0, "recall": 1.0, "precision": 0.5, "tp": 2.0, "fp": 2.0},
    ]
    tie_b = list(reversed(tie_a))
    p_zero_recs = [
        {"truth_threshold": -12.0, "f1": 0.0, "accuracy": 0.0, "p": 0.0, "n": 4.0, "tp": 0.0, "fp": 4.0},
        {"truth_threshold": 3.5, "f1": 0.0, "accuracy": 0.75, "p": 0.0, "n": 4.0, "tp": 0.0, "fp": 1.0},
    ]

    # Act
    recs = training.compute_splink_truth_space_from_scored(con, lbl_sql)
    m_neg03 = training.extract_truth_space_metrics_at_threshold(recs, threshold_weight=-0.3)
    m_none = training.extract_truth_space_metrics_at_threshold(recs, threshold_weight=None)
    ht_recs = training.compute_horvitz_thompson_truth_space_from_scored(con, ht_sql, {0: 1.0})
    m_pzero = training.extract_truth_space_metrics_at_threshold(p_zero_recs, threshold_weight=0.0)
    ho_recs, ho_metrics = training.evaluate_holdout_with_linker(lnk, "ub_lbl", {0: 10})

    # Assert
    assert [r["truth_threshold"] for r in recs] == [-5.0, -0.3]
    assert m_neg03["f1"] == pytest.approx(1.0)
    assert m_none["f1"] == pytest.approx(1.0)
    assert m_none["optimal_threshold_weight"] == pytest.approx(-0.3)
    assert ht_recs[0]["total_clerical_labels"] == pytest.approx(2.0)
    assert training._compute_pr_auc(tie_a) == pytest.approx(training._compute_pr_auc(tie_b))
    assert training._compute_pr_auc(tie_a) == pytest.approx(0.820699, abs=1e-5)
    assert m_pzero["optimal_threshold_weight"] == pytest.approx(3.5)
    assert len(ho_recs) == 2
    assert ho_metrics["f1"] == pytest.approx(1.0)


def test_prior_estimation_multisource_edge_denominators_and_3source_largest_blocks(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify prior lambda across (1,0), (0,3,3), multi-table dedupe_only, source_dataset shadowing (#10), K>=3 link_only blocks (#31-partA), and NaN/bool clamp (#39)."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE pr_one (unique_id INT, fn VARCHAR); INSERT INTO pr_one VALUES (1, 'Alice'); "
        "CREATE TABLE pr_empty (unique_id INT, fn VARCHAR); "
        "CREATE TABLE pr_t1 (unique_id INT, fn VARCHAR, source_dataset VARCHAR); INSERT INTO pr_t1 VALUES (1, 'Alice', 'same'), (2, 'Bob', 'same'), (3, 'Carol', 'same'); "
        "CREATE TABLE pr_t2 (unique_id INT, fn VARCHAR, source_dataset VARCHAR); INSERT INTO pr_t2 VALUES (1, 'Alice', 'same'), (2, 'Alice', 'same'), (3, 'Dave', 'same'); "
        "CREATE TABLE sk3_a (unique_id INT, city VARCHAR); INSERT INTO sk3_a SELECT i, 'London' FROM range(1, 101) t(i); "
        "CREATE TABLE sk3_b (unique_id INT, city VARCHAR); INSERT INTO sk3_b VALUES (1, 'Paris'); "
        "CREATE TABLE sk3_c (unique_id INT, city VARCHAR); INSERT INTO sk3_c VALUES (1, 'Paris');"
    )
    lnk = predict.create_splink_linker(
        con, "pr_one", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lnk._settings_obj._probability_two_random_records_match = float("nan")
    lvl = lnk._settings_obj.comparisons[0].comparison_levels[1]
    lvl._m_probability = True

    # Act
    p_1_0 = training.estimate_probability_two_random_records_match(
        con, "pr_one", "l.fn = r.fn", input_tables={"a": "pr_one", "b": "pr_empty"}, link_type="link_only"
    )
    p_0_3_3 = training.estimate_probability_two_random_records_match(
        con,
        "pr_empty",
        "l.fn = r.fn",
        input_tables={"e": "pr_empty", "t1": "pr_t1", "t2": "pr_t2"},
        link_type="link_only",
    )
    p_dedupe = training.estimate_probability_two_random_records_match(
        con, "pr_t1", "l.fn = r.fn", input_tables={"t1": "pr_t1", "t2": "pr_t2"}, link_type="dedupe_only"
    )
    blocks_3 = training.compute_splink_n_largest_blocks(
        con, ["sk3_a", "sk3_b", "sk3_c"], "l.city = r.city", "city IS NOT NULL", 1, link_type="link_only"
    )
    training.clamp_linker_probabilities(lnk)

    # Assert
    assert p_1_0 == pytest.approx(1e-9)
    assert p_0_3_3 == pytest.approx(2.0 / 9.0)
    assert p_dedupe == pytest.approx(3.0 / 15.0)
    assert blocks_3 == [("Paris", 2)]
    assert lnk._settings_obj._probability_two_random_records_match != pytest.approx(1.0 - 1e-9)
    assert lvl._m_probability is True


def _kl_div(p: list[float], q: list[float]) -> float:
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q, strict=True))


@st.composite
def _simplex_case_strategy(draw: st.DrawFn) -> tuple[list[float], float, float, list[float]]:
    k = draw(st.integers(min_value=2, max_value=8))
    eps = draw(st.floats(min_value=1e-6, max_value=0.05, allow_nan=False, allow_infinity=False))
    total_mass = draw(st.floats(min_value=k * eps + 1e-4, max_value=1.0, allow_nan=False, allow_infinity=False))
    weights = draw(
        st.lists(
            st.floats(min_value=1e-9, max_value=1e3, allow_nan=False, allow_infinity=False), min_size=k, max_size=k
        )
    )
    alt_raw = draw(
        st.lists(
            st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False), min_size=k, max_size=k
        )
    )
    alt_sum = sum(alt_raw)
    slack = total_mass - k * eps
    alt_feasible = [eps + slack * (a / alt_sum if alt_sum > 0.0 else 1.0 / k) for a in alt_raw]
    return weights, total_mass, eps, alt_feasible


@hyp_settings(max_examples=80, deadline=None)
@given(case=_simplex_case_strategy())
def test_project_bounded_simplex_hypothesis_invariants_and_kl_minimality(
    case: tuple[list[float], float, float, list[float]],
) -> None:
    """Phase 2 Oracle: _project_bounded_simplex satisfies sum=R, p_i>=eps, idempotence, unclamped odds-ratio preservation, and I-projection KL minimality."""
    # Arrange
    weights, total_mass, eps, alt_p = case

    # Act
    proj = training._project_bounded_simplex(weights, total_mass, floor=eps)
    reproj = training._project_bounded_simplex(proj, total_mass, floor=eps)

    # Assert: feasibility & idempotence
    assert len(proj) == len(weights)
    assert sum(proj) == pytest.approx(total_mass, rel=1e-9, abs=1e-12)
    assert all(p >= eps - 1e-12 for p in proj)
    assert reproj == pytest.approx(proj, rel=1e-9, abs=1e-12)

    # Assert: unclamped odds-ratio preservation
    unclamped = [i for i, p in enumerate(proj) if p > eps + 1e-12]
    for idx_a in range(len(unclamped)):
        for idx_b in range(idx_a + 1, len(unclamped)):
            i, j = unclamped[idx_a], unclamped[idx_b]
            assert (proj[i] / proj[j]) == pytest.approx(weights[i] / weights[j], rel=1e-7, abs=1e-12)

    # Assert: KL minimality (both reverse I-projection D_KL(p||q) and forward D_KL(q||p) share unique minimizer proj)
    w_sum = sum(weights)
    q = [total_mass * w / w_sum for w in weights]
    assert _kl_div(proj, q) <= _kl_div(alt_p, q) + 1e-9
    assert _kl_div(q, proj) <= _kl_div(q, alt_p) + 1e-9


def test_h5_holdout_rejects_negative_band_id_and_nonpositive_band_population(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify H5: band_id == -1 is rejected when band metadata exists (no silent score re-binning) and N_h <= 0 with n_decided > 0 raises ValueError."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE h5_src (unique_id INT, fn VARCHAR); "
        "INSERT INTO h5_src VALUES (1, 'Alice'), (2, 'Alice'), (3, 'Bob'); "
        "CREATE TABLE h5_lbl_neg (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, band_id INT); "
        "INSERT INTO h5_lbl_neg VALUES (1, 2, 1.0, 3), (1, 3, 0.0, -1); "
        "CREATE TABLE h5_lbl_all_neg (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, band_id INT); "
        "INSERT INTO h5_lbl_all_neg VALUES (1, 2, 1.0, -1);"
    )
    lnk = predict.create_splink_linker(
        con,
        "h5_src",
        {"link_type": "dedupe_only", "probability_two_random_records_match": 0.2, "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )
    zero_pop_sql = "SELECT 1 AS band_id, 1.0::DOUBLE AS clerical_match_score, 2.0::DOUBLE AS match_weight, TRUE AS found_by_blocking_rules"

    # Act & Assert: negative band_id rejected when valid band metadata exists or require_bands/band_populations is provided
    with pytest.raises(ValueError, match="band_id"):
        training.score_holdout_labels_with_linker(lnk, "h5_lbl_neg", cutpoints=(-4.0, 0.0, 4.0))
    with pytest.raises(ValueError, match="band_id"):
        training.score_holdout_labels_with_linker(lnk, "h5_lbl_all_neg", cutpoints=(-4.0, 0.0, 4.0), require_bands=True)
    with pytest.raises(ValueError, match="band_id"):
        training.evaluate_holdout_with_linker(lnk, "h5_lbl_neg", [10, 10, 10, 10], cutpoints=(-4.0, 0.0, 4.0))
    with pytest.raises(ValueError, match="band_id"):
        training.evaluate_holdout_with_linker(lnk, "h5_lbl_all_neg", [10, 10, 10, 10], cutpoints=(-4.0, 0.0, 4.0))

    # Imported holdout (no pair_band metadata, all band_id=-1) and clerical unfloored mode remain allowed
    imported_rows = training.score_holdout_labels_with_linker(lnk, "h5_lbl_all_neg", cutpoints=(-4.0, 0.0, 4.0))
    clerical_rows = training.score_holdout_labels_with_linker(lnk, "h5_lbl_all_neg", cutpoints=[])
    assert len(imported_rows) == 1
    assert len(clerical_rows) == 1

    # Non-positive N_h with n_decided > 0 raises ValueError instead of inventing phantom population via GREATEST
    with pytest.raises(
        ValueError, match=r"Holdout band 1 has non-positive population N_h=0\.0 for 1 decided label\(s\)\."
    ):
        training.compute_horvitz_thompson_truth_space_from_scored(con, zero_pop_sql, [10, 0, 10, 10])
    with pytest.raises(
        ValueError, match=r"Holdout band 1 has non-positive population N_h=-5\.0 for 1 decided label\(s\)\."
    ):
        training.compute_horvitz_thompson_truth_space_from_scored(con, zero_pop_sql, {1: -5.0})


def test_fixed_level_validation_raw_m_and_clamp_error_names(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill mutants in _raw_level_m, _parse_fixed_values, _validate_fixed_levels, _clamp_comparison_levels, and estimate_m_from_pairwise_labels."""
    con = ephemeral_duckdb_con
    lv_dict = SimpleNamespace(_m_probability=None, _comparison_level_dict={"m_probability": 0.42})
    lv_fallback = cl.ExactMatch("fn").get_comparison("duckdb").comparison_levels[1]
    assert training._raw_level_m(lv_dict) == pytest.approx(0.42)
    assert training._raw_level_m(lv_fallback) == pytest.approx(0.95)

    lv_unfixed_no_attr = SimpleNamespace(_m_probability=0.4)
    lv_fixed = SimpleNamespace(_m_probability=0.6, _fix_m_probability=True)
    fixed, unfixed, mass = training._validate_fixed_levels([lv_unfixed_no_attr, lv_fixed], "c1")
    assert len(fixed) == 1
    assert len(unfixed) == 1
    assert mass == pytest.approx(0.6)

    lv_bad = SimpleNamespace(_m_probability=1.5, _fix_m_probability=True)
    with pytest.raises(ValueError, match=r"comparison 'my_col'.*\[1e-06, 0\.999999\]"):
        training._parse_fixed_values([lv_bad], 2, "my_col")

    comp_none = {
        "output_column_name": None,
        "comparison_levels": [{"m_probability": 1.5, "fix_m_probability": True}, {"m_probability": 0.2}],
    }
    with pytest.raises(ValueError, match=r"comparison ''"):
        training._clamp_comparison_levels(comp_none)

    con.execute(
        "CREATE TABLE fm_src (unique_id INT, fn VARCHAR); INSERT INTO fm_src VALUES (1, 'Ada'), (2, 'Ada'); CREATE TABLE fm_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); INSERT INTO fm_lbl VALUES (1, 2, 1.0);"
    )
    lnk = predict.create_splink_linker(
        con, "fm_src", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lnk._settings_obj.comparisons[0].output_column_name = None
    lnk._settings_obj.comparisons[0].comparison_levels[1]._fix_m_probability = True
    lnk._settings_obj.comparisons[0].comparison_levels[1]._m_probability = 1.5
    with pytest.raises(ValueError, match=r"comparison ''"):
        training.estimate_m_from_pairwise_labels(lnk, "fm_lbl")


def test_holdout_band_coverage_defaults_and_cutpoint_boundaries(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Kill mutants in _check_ht_band_coverage, _holdout_band_select_expr, _build_holdout_band_join_sql, and score_holdout_labels_with_linker."""
    con = ephemeral_duckdb_con
    # Missing decided labels in a positive-population band (< 1.0) returns [] / False
    sub_one_sql = "SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 2.0::DOUBLE AS match_weight, TRUE AS found_by_blocking_rules"
    assert training.compute_horvitz_thompson_truth_space_from_scored(con, sub_one_sql, {0: 0.5, 1: 0.5}) == []

    # Direct _holdout_band_select_expr and _build_holdout_band_join_sql default require_bands=False
    con.execute(
        "CREATE TABLE hb_neg (unique_id_l INT, unique_id_r INT, band_id INT); INSERT INTO hb_neg VALUES (1, 2, -1);"
    )
    con.execute(
        "CREATE TABLE hb_pos (unique_id_l INT, unique_id_r INT, band_id INT); INSERT INTO hb_pos VALUES (1, 2, 2);"
    )
    con.execute(
        "CREATE TABLE hb_pred (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, match_weight DOUBLE, found_by_blocking_rules BOOLEAN); INSERT INTO hb_pred VALUES (1, 2, 1.0, 1.5, TRUE);"
    )
    assert training._holdout_band_select_expr(con, "hb_neg", "CP") == ("CP", False)
    assert training._holdout_band_select_expr(con, "hb_pos", "CP") == ("MAX(bl.band_id)", True)
    join_sql = training._build_holdout_band_join_sql(con, "hb_pred", "hb_neg", "unique_id", (-4.0, 0.0, 4.0))
    join_row = con.sql(join_sql).fetchone()
    assert join_row is not None
    assert join_row[-1] == 2

    # Default cutpoints (-4.0, 0.0, 4.0) boundary straddling: +4.5, +3.5, +0.5, -0.5, -3.5, -4.5
    w_a, w_b, w_c = 2.5, 1.5, 0.5
    m_a, u_a = 2.0**w_a / (1.0 + 2.0**w_a), 1.0 / (1.0 + 2.0**w_a)
    m_b, u_b = 2.0**w_b / (1.0 + 2.0**w_b), 1.0 / (1.0 + 2.0**w_b)
    m_c, u_c = 2.0**w_c / (1.0 + 2.0**w_c), 1.0 / (1.0 + 2.0**w_c)

    def _comp(col: str, m: float, u: float) -> dict[str, Any]:
        return {
            "output_column_name": col,
            "comparison_levels": [
                {"sql_condition": f'"{col}_l" IS NULL OR "{col}_r" IS NULL', "is_null_level": True},
                {"sql_condition": f'"{col}_l" = "{col}_r"', "m_probability": m, "u_probability": u},
                {"sql_condition": "ELSE", "m_probability": u, "u_probability": m},
            ],
        }

    con.execute(
        "CREATE TABLE cp_src (unique_id INT, a VARCHAR, b VARCHAR, c VARCHAR); "
        "INSERT INTO cp_src VALUES (1,'1','1','1'), (2,'1','1','1'), (3,'1','1','0'), (4,'1','0','1'), (5,'1','0','0'), (6,'0','1','1'), (7,'0','0','0'), (8,'0','0','1'); "
        "CREATE TABLE cp_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO cp_lbl VALUES (1,2,1.0), (1,3,1.0), (1,4,1.0), (1,5,0.0), (1,6,0.0), (1,7,0.0), (1,8,0.0);"
    )
    lnk_cp = predict.create_splink_linker(
        con,
        "cp_src",
        {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": 0.5,
            "comparisons": [_comp("a", m_a, u_a), _comp("b", m_b, u_b), _comp("c", m_c, u_c)],
        },
        validate_settings=False,
    )
    scored = training.score_holdout_labels_with_linker(lnk_cp, "cp_lbl")
    by_pair = {(int(r["uid_l"]), int(r["uid_r"])): int(r["band_id"]) for r in scored}
    assert by_pair == {(1, 2): 3, (1, 3): 2, (1, 4): 2, (1, 5): 2, (1, 6): 1, (1, 7): 0, (1, 8): 1}


def test_compute_pr_auc_davis_goadrich_nonlinear_ties_and_fallbacks() -> None:
    """Verify Davis-Goadrich analytical nonlinear PR-AUC vs step AP, linear trapezoid, and count-less fallback."""
    # Tied lattice: (0,0) -> (10,0) [P=1.0] -> (20,20) [P=0.5]; step=0.75, linear=0.875, DG=0.820699
    tied = [
        {"truth_threshold": 2.0, "recall": 0.5, "precision": 1.0, "tp": 10.0, "fp": 0.0, "p": 20.0},
        {"truth_threshold": 0.0, "recall": 1.0, "precision": 0.5, "tp": 20.0, "fp": 20.0, "p": 20.0},
    ]
    dg = training.compute_pr_auc(tied)
    assert 0.75 < dg < 0.875
    assert dg == pytest.approx(0.820699, abs=1e-5)

    # Pure TP increment (dfp == 0): (1,1) -> (2,1) adds (1 - 1*ln(3/2))/2 = 0.297267 to (0.5*0.5=0.25) -> 0.547267
    pure_tp = [
        {"truth_threshold": 2.0, "recall": 0.5, "precision": 0.5, "tp": 1.0, "fp": 1.0, "p": 2.0},
        {"truth_threshold": 1.0, "recall": 1.0, "precision": 2.0 / 3.0, "tp": 2.0, "fp": 1.0, "p": 2.0},
    ]
    assert training.compute_pr_auc(pure_tp) == pytest.approx(0.547267, abs=1e-5)

    # Count-less rows fall back cleanly to step-rule (0.5*1.0 + 0.5*0.5 = 0.75); NaN and non-increasing recall rows skipped
    no_counts = [
        {"truth_threshold": 2.0, "recall": float("nan"), "precision": 1.0},
        {"truth_threshold": 1.5, "recall": 0.5, "precision": 1.0},
        {"truth_threshold": 1.0, "recall": 0.5, "precision": 0.2},
        {"truth_threshold": 0.0, "recall": 1.0, "precision": 0.5},
    ]
    assert training.compute_pr_auc(no_counts) == pytest.approx(0.75)


def test_compute_pr_auc_pure_fp_intermediate_and_mutation_guards() -> None:
    """Verify pure-FP intermediate threshold updates fp_prev, p_tot fallback without p, isnan(pv), and count-less step fallback."""
    pure_fp_mid = [
        {"truth_threshold": 3.0, "recall": 0.5, "precision": 1.0, "tp": 10.0, "fp": 0.0, "p": 20.0},
        {"truth_threshold": 2.0, "recall": 0.5, "precision": 0.5, "tp": 10.0, "fp": 10.0, "p": 20.0},
        {"truth_threshold": 1.0, "recall": 1.0, "precision": 2.0 / 3.0, "tp": 20.0, "fp": 10.0, "p": 20.0},
    ]
    assert training.compute_pr_auc(pure_fp_mid) == pytest.approx(0.797267, abs=1e-5)

    no_p_key = [
        {"truth_threshold": 2.0, "recall": 0.5, "precision": 1.0, "tp": 10.0, "fp": 0.0},
        {"truth_threshold": 0.0, "recall": 1.0, "precision": 0.5, "tp": 20.0, "fp": 20.0},
    ]
    assert training.compute_pr_auc(no_p_key) == pytest.approx(0.820699, abs=1e-5)

    step_fb = [
        {"truth_threshold": 3.0, "recall": 0.4, "precision": float("nan"), "tp": 0.0, "fp": 1.0},
        {"truth_threshold": 2.0, "recall": 0.5, "precision": 0.8, "tp": 0.0, "fp": 1.0},
        {"truth_threshold": 1.0, "recall": 0.8, "precision": 0.5, "tp": 0.0, "fp": 2.0},
    ]
    assert training.compute_pr_auc(step_fb) == pytest.approx(0.5 * 0.8 + 0.3 * 0.5, abs=1e-5)


def test_t5_02_p2_a5_02_and_p2_a5_03_multi_source_block_skew_fixes(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify T5-02 auto-inferred array explosion, P2-A5-02 _format_table_where suffix preservation, and P2-A5-03 3+ source asymmetric block counts."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE arr3_a (unique_id INT, tags VARCHAR[]); INSERT INTO arr3_a VALUES (1, ['tok1', 'tok2']); "
        "CREATE TABLE arr3_b (unique_id INT, tags VARCHAR[]); INSERT INTO arr3_b VALUES (10, ['tok1', 'other']); "
        "CREATE TABLE arr3_c (unique_id INT, tags VARCHAR[]); INSERT INTO arr3_c VALUES (20, ['tok1', 'third']);"
    )
    arr_blocks = dict(
        training.compute_splink_n_largest_blocks(
            con,
            ["arr3_a", "arr3_b", "arr3_c"],
            "array_has_any(l.tags, r.tags)",
            "",
            1,
            link_type="link_only",
            arrays_to_explode=None,
        )
    )
    assert arr_blocks.get("tok1") == 3

    t_cols = {"unique_id", "code_l", "fn"}
    assert (
        training._format_table_where("code_l IS NOT NULL AND l.code_l = 'A'", t_cols, 0, multi=True)
        == "NOT code_l IS NULL AND code_l = 'A'"
    )
    assert training._format_table_where("r.code_l = 'B'", t_cols, 1, multi=True) == "code_l = 'B'"
    assert training._format_table_where("fn_l IS NOT NULL", t_cols, 0, multi=True) == "NOT fn IS NULL"

    con.execute(
        "CREATE TABLE asym3_a (unique_id INT, code VARCHAR, parent_code VARCHAR); INSERT INTO asym3_a VALUES (1, 'K1', 'NONE'); "
        "CREATE TABLE asym3_b (unique_id INT, code VARCHAR, parent_code VARCHAR); INSERT INTO asym3_b VALUES (2, 'K2', 'K1'), (3, 'K1', 'K1'); "
        "CREATE TABLE asym3_c (unique_id INT, code VARCHAR, parent_code VARCHAR); INSERT INTO asym3_c VALUES (4, 'NONE', 'K2'), (5, 'NONE', 'K1');"
    )
    asym_blocks = dict(
        training.compute_splink_n_largest_blocks(
            con, ["asym3_a", "asym3_b", "asym3_c"], "l.code = r.parent_code", "", 1, link_type="link_only"
        )
    )
    assert asym_blocks == {"K1": 4, "K2": 2}


def test_t5_03_pa1_a5_09_pa2_a5_03_pa2_a5_06_and_pa2_a5_07_evaluation_fixes(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify T5-03 custom source_dataset holdout join, PA1-A5-09 lock-free HT eval, PA2-A5-03 float guards, PA2-A5-06 pure-EQ joins, and PA2-A5-07 SQL helpers."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ho_concat (unique_id INT, origin_src VARCHAR, fn VARCHAR); "
        "INSERT INTO ho_concat VALUES (1, 'ho_ca', 'Alice'), (2, 'ho_ca', 'Bob'), (1, 'ho_cb', 'Alice'), (2, 'ho_cb', 'Carol'); "
        "CREATE TABLE ho_clbl (unique_id_l INT, source_dataset_l VARCHAR, unique_id_r INT, source_dataset_r VARCHAR, clerical_match_score DOUBLE, band_id INT); "
        "INSERT INTO ho_clbl VALUES (1, 'ho_ca', 1, 'ho_cb', 1.0, 3), (1, 'ho_ca', 2, 'ho_cb', 0.0, 0);"
    )
    lnk_cust_src = predict.create_splink_linker(
        con,
        "ho_concat",
        {
            "link_type": "link_only",
            "source_dataset_column_name": "origin_src",
            "probability_two_random_records_match": 0.2,
            "comparisons": [cl.ExactMatch("fn")],
        },
        validate_settings=False,
    )
    ho_rows = training.score_holdout_labels_with_linker(lnk_cust_src, "ho_clbl", require_bands=True)
    assert {(r["uid_l"], r["src_l"], r["uid_r"], r["src_r"], r["band_id"]) for r in ho_rows} == {
        ("1", "ho_ca", "1", "ho_cb", 3),
        ("1", "ho_ca", "2", "ho_cb", 0),
    }
    _, ho_m = training.evaluate_holdout_with_linker(lnk_cust_src, "ho_clbl", {0: 5, 3: 5})
    assert ho_m["f1"] == pytest.approx(1.0)

    ht_sql = "SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 2.5::DOUBLE AS match_weight, TRUE AS found_by_blocking_rules"
    ready = threading.Event()
    release = threading.Event()

    def _hold_lock() -> None:
        with training.SPLINK_BLOCKING_ANALYSIS_LOCK:
            ready.set()
            release.wait(timeout=5.0)

    holder = threading.Thread(target=_hold_lock)
    holder.start()
    try:
        assert ready.wait(timeout=2.0)
        ht_out = training.compute_horvitz_thompson_truth_space_from_scored(con, ht_sql, {0: 4.0})
        assert len(ht_out) == 1
    finally:
        release.set()
        holder.join(timeout=2.0)
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_ht_lbls_%'"
        ).fetchall()
        == []
    )

    for bad_pops in ({0: float("nan")}, {0: float("inf")}, {0: True}, [float("-inf")]):
        with pytest.raises(ValueError, match="Band population"):
            training.compute_horvitz_thompson_truth_space_from_scored(con, ht_sql, bad_pops)
    for bad_ta in (float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="threshold_actual"):
            training.compute_horvitz_thompson_truth_space_from_scored(con, ht_sql, {0: 2.0}, threshold_actual=bad_ta)
    for bad_rn in (0.0, -0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="match_weight_round_to_nearest"):
            training.compute_horvitz_thompson_truth_space_from_scored(
                con, ht_sql, {0: 2.0}, match_weight_round_to_nearest=bad_rn
            )


def test_pa2_a5_06_and_pa2_a5_07_pairwise_truth_ast_and_sql_helpers(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify PA2-A5-06 pure column-equality ON predicates and PA2-A5-07 SQL helper functions."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE eq_truth (unique_id VARCHAR, source_dataset VARCHAR, cluster INT); INSERT INTO eq_truth VALUES ('1', 'a', 1), ('2', 'b', 1); "
        "CREATE TABLE eq_scored (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO eq_scored VALUES ('1', 'a', '2', 'b', 4.0);"
    )
    ctes_sql, _ = evaluation._pairwise_truth_ctes_sql(
        con, "eq_scored", "eq_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="link_only"
    )
    parsed_q = sqlglot.parse_one(f"{ctes_sql} SELECT * FROM sn", read="duckdb")
    sn_cte = next(c for c in parsed_q.find_all(exp.CTE) if c.alias_or_name == "sn")
    joins = list(sn_cte.find_all(exp.Join))
    assert len(joins) == 6
    for jn in joins:
        on_expr = jn.args.get("on")
        assert isinstance(on_expr, exp.EQ)
        assert isinstance(on_expr.left, exp.Column)
        assert isinstance(on_expr.right, exp.Column)

    assert training.resolve_int_uid_sql_type([]) is None
    assert training.resolve_int_uid_sql_type(["BIGINT", "VARCHAR"]) is None
    assert training.resolve_int_uid_sql_type(["INT", "BIGINT"]) == "BIGINT"
    assert training.resolve_int_uid_sql_type(["UBIGINT", "UBIGINT"]) == "UBIGINT"
    assert training.resolve_int_uid_sql_type(["UBIGINT", "INTEGER"]) == "HUGEINT"
    assert training.resolve_int_uid_sql_type(["HUGEINT", "INT"]) == "HUGEINT"
    assert training.resolve_int_uid_sql_type(["UHUGEINT", "UBIGINT"]) == "UHUGEINT"
    assert training.resolve_int_uid_sql_type(["UHUGEINT", "BIGINT"]) == "HUGEINT"

    assert training.cutpoint_band_case_sql("w", ()) == "0::INTEGER"
    cp_sql = training.cutpoint_band_case_sql("w", (-4.0, 0.0, 4.0))
    got_bands = [
        int(r[0])
        for r in con.execute(
            f"SELECT {cp_sql} FROM (VALUES (-4.1), (-4.0), (-0.1), (0.0), (3.9), (4.0)) AS t(w)"
        ).fetchall()
    ]
    assert got_bands == [0, 1, 1, 2, 2, 3]


def test_em_and_prior_validation_and_simplex_edge_branches(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Cover simplex k=0/1/floor, EM tolerance/max_iterations & missing-rule guards, and prior synth-UID & error branches in em.py."""
    con = ephemeral_duckdb_con
    assert training._project_bounded_simplex([], 1.0) == []
    assert training._project_bounded_simplex([0.5], 0.8) == [pytest.approx(0.8)]
    assert training._project_bounded_simplex([0.5, 0.5], 1e-7, floor=1e-6) == [1e-6, 1e-6]

    con.execute(
        "CREATE TABLE no_uid_tbl (fn VARCHAR, sn VARCHAR); INSERT INTO no_uid_tbl VALUES ('Ada', 'Lovelace'), ('Ada', 'Byron');"
    )
    con.execute("CREATE TABLE empty_prior_tbl (unique_id INT, fn VARCHAR);")
    p_nouid = training.estimate_probability_two_random_records_match(con, "no_uid_tbl", "l.fn = r.fn")
    assert p_nouid > 0.1
    p_seq = training.estimate_probability_two_random_records_match(
        con, "no_uid_tbl", "l.fn = r.fn", input_tables=["no_uid_tbl", "no_uid_tbl"], link_type="link_only"
    )
    assert p_seq > 0.1

    lnk = predict.create_splink_linker(
        con,
        {"u": con.sql("SELECT 1 AS unique_id, 'Ada' AS fn UNION ALL SELECT 2, 'Ada'")},
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )
    training.estimate_parameters_using_expectation_maximisation(lnk, "l.fn = r.fn", max_iterations=5, tolerance=1e-3)

    for bad_call in (
        lambda: training.estimate_parameters_using_expectation_maximisation(lnk, None),
        lambda: training.estimate_m_from_pairwise_labels(lnk, None),
        lambda: training.estimate_m_from_pairwise_labels(lnk, "missing_lbl_tbl"),
        lambda: training.estimate_m_from_pairwise_labels(lnk, "empty_prior_tbl"),
        lambda: training.estimate_probability_two_random_records_match(con, "no_uid_tbl", "l.fn = r.fn", recall=0.0),
        lambda: training.estimate_probability_two_random_records_match(con, "empty_prior_tbl", "l.fn = r.fn"),
        lambda: training.estimate_probability_two_random_records_match(con, "missing_prior_tbl", "l.fn = r.fn"),
    ):
        with pytest.raises(ValueError, match=r"(blocking_rule|labels_table_name|Failed to query|0 records|must be in)"):
            bad_call()


@st.composite
def _pr_auc_row_strategy(draw: st.DrawFn) -> dict[str, Any]:
    val_s = st.one_of(
        st.floats(-5.0, 25.0, allow_nan=False, allow_infinity=False),
        st.sampled_from([float("nan"), float("inf"), float("-inf")]),
        st.booleans(),
        st.none(),
    )
    row: dict[str, Any] = {"truth_threshold": draw(val_s), "recall": draw(val_s), "precision": draw(val_s)}
    if draw(st.booleans()):
        row["tp"] = draw(val_s)
        row["fp"] = draw(val_s)
    if draw(st.booleans()):
        row["p"] = draw(val_s)
    return row


@hyp_settings(max_examples=40, deadline=None)
@given(rows=st.lists(_pr_auc_row_strategy(), min_size=0, max_size=12))
def test_compute_pr_auc_finite_bounded_and_permutation_invariant_property(rows: list[dict[str, Any]]) -> None:
    """Verify W3-S2-06 / W3-S3-06: compute_pr_auc is always finite in [0, 1] and invariant to row reversal."""
    auc = training.compute_pr_auc(rows)
    rev_auc = training.compute_pr_auc(list(reversed(rows)))
    assert math.isfinite(auc)
    assert 0.0 <= auc <= 1.0
    assert auc == pytest.approx(rev_auc, abs=1e-9)


def test_compute_pr_auc_nonfinite_fields_and_deterministic_synth_uid(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify W3-S2-06 non-finite PR-AUC field guards and M-03 deterministic synthetic __fuse_uid anchoring."""
    con = ephemeral_duckdb_con
    bad_rows = [
        {
            "truth_threshold": float("nan"),
            "recall": 0.5,
            "precision": float("inf"),
            "tp": float("nan"),
            "fp": 0.0,
            "p": float("nan"),
        },
        {
            "truth_threshold": float("inf"),
            "recall": 0.5,
            "precision": 0.8,
            "tp": 5.0,
            "fp": float("inf"),
            "p": float("inf"),
        },
        {"truth_threshold": 0.0, "recall": 1.0, "precision": 0.6, "tp": 10.0, "fp": 5.0, "p": float("nan")},
    ]
    auc = training.compute_pr_auc(bad_rows)
    assert math.isfinite(auc)
    assert 0.0 <= auc <= 1.0

    con.execute(
        "CREATE TABLE row_anchor_tbl (__row BIGINT, fn VARCHAR); INSERT INTO row_anchor_tbl VALUES (7, 'Ada'), (3, 'Ada');"
    )
    p_row = training.estimate_probability_two_random_records_match(con, "row_anchor_tbl", "l.fn = r.fn")
    assert p_row > 0.1
    assert type_align.deterministic_synth_uid_expr([("__row", "BIGINT"), ("fn", "VARCHAR")]) == '"__row" AS __fuse_uid'
    ord_uid = type_align.deterministic_synth_uid_expr([("fn", "VARCHAR"), ("vec", "DOUBLE[2]")])
    assert ord_uid == 'row_number() OVER (ORDER BY "fn", "vec") AS __fuse_uid'
    assert (
        type_align.deterministic_synth_uid_expr([("__fuse_uid", "VARCHAR")])
        == "row_number() OVER (ORDER BY 1) AS __fuse_uid"
    )


def test_em_override_clone_preserves_multi_session_history_and_charts(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify EM with max_iterations/tolerance overrides returns updated Linker with trained m_probability and working charts."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE em_hist (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO em_hist VALUES (1,'Ada','Lovelace'), (2,'Ada','Lovelace'), (3,'Ada','Byron'), (4,'Bob','Jones'), (5,'Bob','Jones'), (6,'Carol','Smith');"
    )
    lnk = predict.create_splink_linker(
        con,
        "em_hist",
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn"), cl.ExactMatch("sn")]},
        validate_settings=False,
    )
    lnk = training.estimate_u_using_random_sampling(lnk, max_pairs=100, seed=42)
    before_sn_m = _compat.linker_settings_dict(lnk)["comparisons"][1]["comparison_levels"][1].get("m_probability")
    sess1, lnk = training.estimate_parameters_using_expectation_maximisation(
        lnk, "l.fn = r.fn", max_iterations=4, tolerance=1e-3
    )
    sess2, lnk = training.estimate_parameters_using_expectation_maximisation(
        lnk, "l.sn = r.sn", max_iterations=4, tolerance=1e-3
    )
    after_sn_m = _compat.linker_settings_dict(lnk)["comparisons"][1]["comparison_levels"][1].get("m_probability")
    assert sess1 is not None
    assert sess2 is not None
    assert after_sn_m is not None
    assert after_sn_m != before_sn_m
    assert "parameter_estimate_comparisons_chart" in training.generate_model_charts(lnk)

    base_lnk = _compat.clone_linker_with_settings(
        predict.create_splink_linker(
            con,
            "em_hist",
            {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn"), cl.ExactMatch("sn")]},
            validate_settings=False,
        ),
        probability_two_random_records_match=1e-15,
    )
    clamped = training.clamp_linker_probabilities(base_lnk)
    assert clamped is not base_lnk
    assert _compat.linker_settings_dict(clamped)["probability_two_random_records_match"] == pytest.approx(1e-9)
    assert _compat.linker_settings_dict(base_lnk)["probability_two_random_records_match"] == pytest.approx(1e-15)


def test_tf_lookup_survives_linker_reconstruction_via_public_api(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify TF lookup tables survive clone_linker_with_settings, clamp_linker_probabilities, and sync_trained_linker_params via public API."""
    import splink.comparison_library as cl
    from splink import block_on

    from fused_engine.splink_layer import _compat
    from fused_engine.splink_layer import predict as splink_predict

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE tf_clone_t (unique_id INT, fn VARCHAR); INSERT INTO tf_clone_t VALUES (1, 'Ada'), (2, 'Ada'), (3, 'Bob');"
    )
    cfg = {
        "link_type": "dedupe_only",
        "comparisons": [cl.ExactMatch("fn").configure(term_frequency_adjustments=True)],
        "blocking_rules_to_generate_predictions": [block_on("fn")],
    }
    lnk = _compat.clone_linker_with_settings(
        splink_predict.create_splink_linker(con, "tf_clone_t", cfg, validate_settings=False),
        probability_two_random_records_match=1e-15,
    )
    tf_sdf = _compat.register_linker_tf_lookup(lnk, con, con.sql("SELECT 'Ada' AS fn, 0.25::DOUBLE AS tf_fn"), "fn")
    try:
        cloned = _compat.clone_linker_with_settings(
            lnk, retain_matching_columns=False, retain_intermediate_calculation_columns=False
        )
        clamped = training.clamp_linker_probabilities(lnk)
        synced = _compat.sync_trained_linker_params(clamped, lnk)
        for rebuilt in (cloned, clamped, synced):
            assert rebuilt is not lnk
            assert "__splink__df_tf_fn" in rebuilt._intermediate_table_cache
            assert rebuilt._intermediate_table_cache["__splink__df_tf_fn"].physical_name == tf_sdf.physical_name
        pred = clamped.inference.predict()
        rows = pred.as_duckdbpyrelation().fetchall()
        assert len(rows) == 1
        _compat.drop_sdfs(pred, force=True, evict_linker=clamped)
    finally:
        _compat.drop_sdfs(tf_sdf, force=True, evict_linker=lnk)


def test_multisession_em_preserves_splink_median_history_and_chart_values(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify F-118: multi-session EM preserves _trained_m/u_probabilities, _em_training_sessions, cross-session median, and chart rows."""
    import splink
    import splink.blocking_rule_library as brl

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE f118_t (unique_id INT, fn VARCHAR, sn VARCHAR, city VARCHAR, zip VARCHAR)")
    rows: list[tuple[int, str, str, str, str]] = []
    for i in range(60):
        g = i // 2
        # Pairs sharing fn agree on city 80% of the time; pairs sharing sn agree on city 50% of the time
        fn = f"fn_{g}" if i % 6 != 5 else f"fn_alt_{i}"
        sn = f"sn_{g}" if i % 4 != 3 else f"sn_alt_{i}"
        city = f"city_{g % 8}" if (i % 2 == 0 or g % 5 != 0) else f"city_x_{g}"
        z = f"z_{g % 10}" if (i % 2 == 0 or g % 3 != 0) else f"z_x_{g}"
        rows.append((i, fn, sn, city, z))
    con.executemany("INSERT INTO f118_t VALUES (?, ?, ?, ?, ?)", rows)
    comps: list[Any] = [cl.ExactMatch("fn"), cl.ExactMatch("sn"), cl.ExactMatch("city"), cl.ExactMatch("zip")]

    api_nat = splink.DuckDBAPI(connection=con)
    l_nat = splink.Linker(
        api_nat.register(con.table("f118_t"), table_name="f118_nat"),
        splink.SettingsCreator(link_type="dedupe_only", comparisons=comps),
    )
    l_nat.training.estimate_u_using_random_sampling(max_pairs=2000, seed=42)
    l_nat.training.estimate_parameters_using_expectation_maximisation(
        brl.block_on("fn"), estimate_without_term_frequencies=True, fix_u_probabilities=True
    )
    l_nat.training.estimate_parameters_using_expectation_maximisation(
        brl.block_on("sn"), estimate_without_term_frequencies=True, fix_u_probabilities=True
    )

    l_fuse = predict.create_splink_linker(
        con, "f118_t", {"link_type": "dedupe_only", "comparisons": comps, "max_iterations": 25}, validate_settings=False
    )
    l_fuse = training.estimate_u_using_random_sampling(l_fuse, max_pairs=2000, seed=42)
    _, l_fuse = training.estimate_parameters_using_expectation_maximisation(
        l_fuse, "l.fn = r.fn", max_iterations=25, estimate_without_term_frequencies=True, fix_u_probabilities=True
    )
    _, l_fuse = training.estimate_parameters_using_expectation_maximisation(
        l_fuse, "l.sn = r.sn", max_iterations=25, estimate_without_term_frequencies=True, fix_u_probabilities=True
    )

    assert len(l_fuse._em_training_sessions) == 2
    city_nat = l_nat._settings_obj.comparisons[2]._comparison_levels_excluding_null[0]
    city_fuse = l_fuse._settings_obj.comparisons[2]._comparison_levels_excluding_null[0]
    assert len(city_fuse._trained_m_probabilities) == 2
    assert len(city_fuse._trained_u_probabilities) == 1
    assert float(city_fuse.m_probability or 0.0) == pytest.approx(float(city_nat.m_probability or 0.0), abs=1e-4)

    chart_nat = training.normalize_splink_chart_spec(l_nat.visualisations.parameter_estimate_comparisons_chart())
    chart_fuse = training.normalize_splink_chart_spec(l_fuse.visualisations.parameter_estimate_comparisons_chart())
    nat_vals = (chart_nat.get("data") or {}).get("values") or []
    fuse_vals = (chart_fuse.get("data") or {}).get("values") or []
    assert len(fuse_vals) == len(nat_vals)
    assert len(fuse_vals) > 0


def test_clamp_linker_probabilities_projects_nonfixed_m_and_u_onto_simplex(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify F-074: _clamp_comparison_levels projects non-fixed m and u vectors onto the bounded simplex summing to 1.0."""
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE f074_t (unique_id INT, fn VARCHAR); INSERT INTO f074_t VALUES (1, 'Ada'), (2, 'Bob');")
    comp_4 = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 1.0 - 3e-9, "u_probability": 1.0 - 3e-9},
            {"sql_condition": 'levenshtein("fn_l", "fn_r") <= 1', "m_probability": 1e-9, "u_probability": 1e-9},
            {"sql_condition": 'levenshtein("fn_l", "fn_r") <= 2', "m_probability": 1e-9, "u_probability": 1e-9},
            {"sql_condition": "ELSE", "m_probability": 1e-9, "u_probability": 1e-9},
        ],
    }
    lnk = predict.create_splink_linker(
        con, "f074_t", {"link_type": "dedupe_only", "comparisons": [comp_4]}, validate_settings=False
    )
    clamped = training.clamp_linker_probabilities(lnk)
    nn = [lv for lv in clamped._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    ms = [float(lv.m_probability or 0.0) for lv in nn]
    us = [float(lv.u_probability or 0.0) for lv in nn]
    expected = [1.0 - 3e-6, 1e-6, 1e-6, 1e-6]
    assert ms == pytest.approx(expected, abs=1e-12)
    assert us == pytest.approx(expected, abs=1e-12)
    assert sum(ms) == pytest.approx(1.0, abs=1e-12)
    assert sum(us) == pytest.approx(1.0, abs=1e-12)

    # Degenerate [1, 0, 0, 0] direct dict check
    deg_comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"m_probability": 1.0, "u_probability": 1.0},
            {"m_probability": 0.0, "u_probability": 0.0},
            {"m_probability": 0.0, "u_probability": 0.0},
            {"m_probability": 0.0, "u_probability": 0.0},
        ],
    }
    deg_res = training._clamp_comparison_levels(deg_comp)
    assert [lv["m_probability"] for lv in deg_res["comparison_levels"]] == pytest.approx(expected, abs=1e-12)
    assert [lv["u_probability"] for lv in deg_res["comparison_levels"]] == pytest.approx(expected, abs=1e-12)


def test_no_select_star_in_em_exploded_blocks_and_evaluation_pipelines(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify F-078: em.py exploded multi-link blocks and evaluation.py prior-only / holdout pipelines avoid SELECT *."""
    con = ephemeral_duckdb_con
    for tbl, tag in (("ml_a", "['k1', 'k2']"), ("ml_b", "['k1']"), ("ml_c", "['k1', 'k3']")):
        con.execute(
            f"CREATE TABLE {tbl} (unique_id INT, tags VARCHAR[]); INSERT INTO {tbl} VALUES (1, {tag}), (2, {tag});"
        )
    blocks = training.compute_splink_n_largest_blocks(
        con, ["ml_a", "ml_b", "ml_c"], "l.tags = r.tags", "1=1", 1, link_type="link_only", arrays_to_explode=["tags"]
    )
    assert blocks == [("k1", 6)]

    con.execute(
        "CREATE TABLE ev_t (unique_id INT, fn VARCHAR); INSERT INTO ev_t VALUES (1, 'Ada'), (2, 'Ada'), (3, 'Bob'); "
        "CREATE TABLE ev_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, band_id INT); "
        "INSERT INTO ev_lbl VALUES (1, 2, 1.0, 0), (1, 3, 0.0, 0);"
    )
    lnk_empty = predict.create_splink_linker(
        con,
        "ev_t",
        {"link_type": "dedupe_only", "comparisons": [], "blocking_rules_to_generate_predictions": ["l.fn = r.fn"]},
        validate_settings=False,
    )
    eval_recs = training.evaluate_thresholds_from_labels(lnk_empty, "ev_lbl")
    assert len(eval_recs) >= 1
    ho_recs, ho_metrics = training.evaluate_holdout_with_linker(lnk_empty, "ev_lbl", {0: 10})
    assert len(ho_recs) >= 1
    assert ho_metrics["pr_auc"] >= 0.0

    con.execute(
        "CREATE TABLE ev_a (unique_id INT, fn VARCHAR); INSERT INTO ev_a VALUES (1, 'Ada'), (2, 'Bob'); "
        "CREATE TABLE ev_b (unique_id INT, fn VARCHAR); INSERT INTO ev_b VALUES (1, 'Ada'), (2, 'Cat'); "
        "CREATE TABLE ev_ms_lbl (source_dataset_l VARCHAR, unique_id_l INT, source_dataset_r VARCHAR, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO ev_ms_lbl VALUES ('ev_a', 1, 'ev_b', 1, 1.0), ('ev_a', 2, 'ev_b', 2, 0.0);"
    )
    lnk_ms_empty = predict.create_splink_linker(
        con,
        {"ev_a": "ev_a", "ev_b": "ev_b"},
        {"link_type": "link_only", "comparisons": [], "blocking_rules_to_generate_predictions": ["l.fn = r.fn"]},
        validate_settings=False,
    )
    assert len(training.evaluate_thresholds_from_labels(lnk_ms_empty, "ev_ms_lbl")) >= 1


def test_tf_metadata_fingerprint_zero_hash_scan_and_invalidation(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify PR 0.6-02: compute_tf_table avoids full-column hash() scans while accurately invalidating on mutations."""
    import time

    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.splink_layer import tf as splink_tf

    class _SpyCon:
        def __init__(self, raw: duckdb.DuckDBPyConnection) -> None:
            self._raw = raw
            self.sqls: list[str] = []

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            self.sqls.append(sql)
            return self._raw.execute(sql, *args, **kwargs)

    con = ephemeral_duckdb_con
    spy: Any = _SpyCon(con)
    cache_dir = tmp_path / "tf_cache"
    cache_dir.mkdir()

    # 1. Materialized DuckDB base table: hit does zero hash() and zero GROUP BY recomputation
    con.execute(
        "CREATE TABLE mat_cities (unique_id INT, city VARCHAR); INSERT INTO mat_cities VALUES (1,'A'),(2,'A'),(3,'B');"
    )
    assert splink_tf.compute_tf_table(spy, "mat_cities", "city", cache_dir=cache_dir) == "tf_city"
    spy.sqls.clear()
    assert splink_tf.compute_tf_table(spy, "mat_cities", "city", cache_dir=cache_dir) == "tf_city"
    assert not any("hash(" in s.lower() for s in spy.sqls)
    assert not any("group by" in s.lower() for s in spy.sqls)

    # 2. Replacing table invalidates via table_oid / storage metadata
    con.execute(
        "CREATE OR REPLACE TABLE mat_cities (unique_id INT, city VARCHAR); INSERT INTO mat_cities VALUES (1,'B'),(2,'B'),(3,'B');"
    )
    spy.sqls.clear()
    assert splink_tf.compute_tf_table(spy, "mat_cities", "city", cache_dir=cache_dir) == "tf_city"
    assert not any("hash(" in s.lower() for s in spy.sqls)
    assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["B"] == pytest.approx(1.0)

    # 3. Complex filtered view over Parquet: zero hash() scan on hits, invalidates when underlying Parquet changes
    pq_file = tmp_path / "src_cities.parquet"
    pq.write_table(pa.table({"unique_id": [1, 2, 3], "city": ["manila", "manila", "cebu"]}), pq_file)
    con.execute(f"CREATE VIEW pq_cities AS SELECT * FROM read_parquet('{pq_file.as_posix()}')")
    con.execute(
        "CREATE VIEW filt_cities AS WITH base AS (SELECT * FROM pq_cities WHERE unique_id > 0) SELECT upper(city) AS city FROM base"
    )
    assert splink_tf.compute_tf_table(spy, "filt_cities", "city", cache_dir=None) == "tf_city"
    spy.sqls.clear()
    assert splink_tf.compute_tf_table(spy, "filt_cities", "city", cache_dir=None) == "tf_city"
    assert not any("hash(" in s.lower() for s in spy.sqls)
    assert not any("group by" in s.lower() for s in spy.sqls)

    time.sleep(0.01)
    pq.write_table(pa.table({"unique_id": [1, 2, 3, 4], "city": ["cebu", "cebu", "cebu", "manila"]}), pq_file)
    assert splink_tf.compute_tf_table(spy, "filt_cities", "city", cache_dir=None) == "tf_city"
    assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["CEBU"] == pytest.approx(0.75)

    # 4. Explicit track_table_mutation / invalidate_tf_cache bump forces clean recomputation
    assert splink_tf.track_table_mutation(con, "filt_cities") == 1
    spy.sqls.clear()
    assert splink_tf.compute_tf_table(spy, "filt_cities", "city", cache_dir=None) == "tf_city"
    assert any("group by" in s.lower() for s in spy.sqls)
    splink_tf.invalidate_tf_cache(con)
    spy.sqls.clear()
    assert splink_tf.compute_tf_table(spy, "filt_cities", "city", cache_dir=None) == "tf_city"
    assert any("group by" in s.lower() for s in spy.sqls)


def test_tf_cache_bypasses_repeated_updates_and_same_shape_registered_relations(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify w5-verifier #2: 2nd in-place UPDATE (unchanged COUNT/MIN/MAX) and same-shape con.register replacement never return stale TF."""
    import pyarrow as pa

    from fused_engine.splink_layer import tf as splink_tf

    con = ephemeral_duckdb_con
    cdir = tmp_path / "tf_dirty_cache"
    cdir.mkdir()

    # 1. Repeated in-place UPDATE keeping COUNT=4, MIN='Alice', MAX='Zara' identical
    con.execute(
        "CREATE TABLE upd_tbl (id INT, city VARCHAR); "
        "INSERT INTO upd_tbl VALUES (1, 'Alice'), (2, 'Bob'), (3, 'Charlie'), (4, 'Zara');"
    )
    splink_tf.compute_tf_table(con, "upd_tbl", "city", cache_dir=cdir)
    con.execute("UPDATE upd_tbl SET city = 'David' WHERE id = 3")
    splink_tf.compute_tf_table(con, "upd_tbl", "city", cache_dir=cdir)
    assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["David"] == pytest.approx(0.25)

    con.execute("UPDATE upd_tbl SET city = 'Bob' WHERE id = 3")
    splink_tf.compute_tf_table(con, "upd_tbl", "city", cache_dir=cdir)
    tf_after_second = dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())
    assert tf_after_second["Bob"] == pytest.approx(0.5)
    assert "David" not in tf_after_second

    # 2. Same-shape con.register replacement (3 rows, same schema) never serves stale TF
    con.register("reg_src", pa.table({"city": ["Alpha", "Alpha", "Beta"]}))
    splink_tf.compute_tf_table(con, "reg_src", "city", cache_dir=cdir)
    assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["Alpha"] == pytest.approx(2.0 / 3.0)

    con.register("reg_src", pa.table({"city": ["Gamma", "Delta", "Epsilon"]}))
    splink_tf.compute_tf_table(con, "reg_src", "city", cache_dir=cdir)
    tf_reg2 = dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())
    assert tf_reg2 == {
        "Gamma": pytest.approx(1.0 / 3.0),
        "Delta": pytest.approx(1.0 / 3.0),
        "Epsilon": pytest.approx(1.0 / 3.0),
    }


def _make_shrink_comp(k: int, fixed_idx: int | None, fixed_val: float) -> dict[str, Any]:
    lvs: list[dict[str, Any]] = [{"sql_condition": "NULL", "is_null_level": True}]
    for i in range(k):
        lv: dict[str, Any] = {"sql_condition": f"lvl_{i}", "m_probability": 1.0 / k, "u_probability": 1.0 / k}
        if fixed_idx == i:
            lv["m_probability"] = fixed_val
            lv["fix_m_probability"] = True
        lvs.append(lv)
    return {"output_column_name": "c_hyp", "comparison_levels": lvs}


@hyp_settings(max_examples=50, deadline=None)
@given(
    k=st.integers(min_value=2, max_value=5),
    raw_priors=st.lists(
        st.floats(min_value=0.05, max_value=10.0, allow_nan=False, allow_infinity=False), min_size=5, max_size=5
    ),
    raw_counts=st.lists(st.integers(min_value=0, max_value=50), min_size=5, max_size=5),
    alpha_0=st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    use_fixed=st.booleans(),
    fixed_val=st.floats(min_value=0.05, max_value=0.5, allow_nan=False, allow_infinity=False),
)
def test_shrink_comparison_m_dict_hypothesis_invariants(
    k: int, raw_priors: list[float], raw_counts: list[int], alpha_0: float, use_fixed: bool, fixed_val: float
) -> None:
    """Wave 2 Hypothesis: Dirichlet m-shrinkage preserves fixed levels, simplex sum=1, [1e-6, 1-1e-6], zero-count prior, and monotonicity."""
    from fused_engine.splink_layer.em import estimation as em_est

    priors = raw_priors[:k]
    counts = raw_counts[:k]
    cv_vals = list(range(k - 1, -1, -1))
    fixed_idx = 0 if use_fixed else None
    comp = _make_shrink_comp(k, fixed_idx, fixed_val)
    lvl_counts = {("c_hyp", cv): float(c) for cv, c in zip(cv_vals, counts, strict=True)}
    comp_counts = {"c_hyp": float(sum(counts))}

    out = em_est._shrink_comparison_m_dict(
        comp,
        cv_vals,
        priors,
        has_mu=True,
        level_counts=lvl_counts,
        comp_counts=comp_counts,
        pos_cnt=max(1, sum(counts)),
        alpha_0=alpha_0,
    )
    nn = [lv for lv in out["comparison_levels"] if not lv.get("is_null_level")]
    ms = [float(lv["m_probability"]) for lv in nn]
    assert sum(ms) == pytest.approx(1.0, abs=1e-9)
    assert all(1e-6 - 1e-12 <= m <= 1.0 - 1e-6 + 1e-12 for m in ms)
    if fixed_idx is not None:
        assert ms[fixed_idx] == pytest.approx(fixed_val, abs=1e-12)

    # Zero unfixed counts recover normalized prior on residual mass
    zero_out = em_est._shrink_comparison_m_dict(
        comp, cv_vals, priors, has_mu=True, level_counts={}, comp_counts={"c_hyp": 0.0}, pos_cnt=1, alpha_0=20.0
    )
    z_nn = [lv for lv in zero_out["comparison_levels"] if not lv.get("is_null_level")]
    unfixed_idxs = [i for i in range(k) if i != fixed_idx]
    p_sum = sum(priors[i] for i in unfixed_idxs)
    res_mass = 1.0 - (fixed_val if fixed_idx is not None else 0.0)
    for i in unfixed_idxs:
        exp_m = max(1e-6, res_mass * priors[i] / p_sum)
        assert float(z_nn[i]["m_probability"]) == pytest.approx(exp_m, rel=1e-4, abs=1e-5)

    # Monotonicity toward prior as alpha_0 grows (when counts > 0 and no clamping interference)
    if sum(counts[i] for i in unfixed_idxs) > 0:
        out_hi = em_est._shrink_comparison_m_dict(
            comp,
            cv_vals,
            priors,
            has_mu=True,
            level_counts=lvl_counts,
            comp_counts=comp_counts,
            pos_cnt=max(1, sum(counts)),
            alpha_0=alpha_0 + 50.0,
        )
        m_hi = [float(lv["m_probability"]) for lv in out_hi["comparison_levels"] if not lv.get("is_null_level")]
        prior_vec = [float(lv["m_probability"]) for lv in z_nn]
        d_lo = sum((a - b) ** 2 for a, b in zip(ms, prior_vec, strict=True))
        d_hi = sum((a - b) ** 2 for a, b in zip(m_hi, prior_vec, strict=True))
        assert d_hi <= d_lo + 1e-9

    for bad_a in (float("nan"), float("inf"), float("-inf"), -1.0):
        with pytest.raises(ValueError, match="alpha_0"):
            em_est._shrink_comparison_m_dict(
                comp, cv_vals, priors, has_mu=True, level_counts={}, comp_counts={}, pos_cnt=1, alpha_0=bad_a
            )


@hyp_settings(max_examples=50, deadline=None)
@given(
    vals=st.lists(
        st.floats(min_value=0.0, max_value=1.5, allow_nan=False, allow_infinity=False), min_size=2, max_size=5
    ),
    scale_exp=st.floats(min_value=-100.0, max_value=307.0, allow_nan=False, allow_infinity=False),
    floor_k1=st.floats(min_value=1e-6, max_value=0.4, allow_nan=False, allow_infinity=False),
    mass_k1=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_clamp_subfloor_apply_median_and_simplex_scale_hypothesis_invariants(
    vals: list[float], scale_exp: float, floor_k1: float, mass_k1: float
) -> None:
    """Wave 2 Hypothesis: _clamp_subfloor_levels, _apply_median_probs, and _project_bounded_simplex maintain [1e-6, 1-1e-6], sum<=1, scale invariance, and k==1 floor."""
    from fused_engine.splink_layer.em import probabilities as em_prob

    comp = {
        "output_column_name": "c_prob",
        "comparison_levels": [
            {"is_null_level": True, "sql_condition": "NULL"},
            *[{"sql_condition": f"l_{i}", "m_probability": v, "u_probability": v} for i, v in enumerate(vals)],
        ],
    }
    clamped = em_prob._clamp_subfloor_levels(comp)
    nn_c = [lv for lv in clamped["comparison_levels"] if not lv.get("is_null_level")]
    for key in ("m_probability", "u_probability"):
        ps = [float(lv[key]) for lv in nn_c]
        assert all(1e-6 - 1e-12 <= p <= 1.0 - 1e-6 + 1e-12 for p in ps)
        assert sum(ps) <= 1.0 + 1e-9

    samples = {("c_prob", i, "m"): [v, v * 0.5, min(1.0, v + 0.1)] for i, v in enumerate(vals)}
    med_out = em_prob._apply_median_probs(comp, samples, {"c_prob"})
    nn_m = [lv for lv in med_out["comparison_levels"] if not lv.get("is_null_level")]
    ms = [float(lv["m_probability"]) for lv in nn_m]
    assert all(1e-6 - 1e-12 <= p <= 1.0 - 1e-6 + 1e-12 for p in ms)
    assert sum(ms) == pytest.approx(1.0, abs=1e-9)

    pos_w = [max(1e-3, v) for v in vals]
    base_proj = em_prob._project_bounded_simplex(pos_w, 1.0)
    scaled_w = [w * (10.0**scale_exp) for w in pos_w]
    if all(math.isfinite(w) and w > 0.0 for w in scaled_w):
        scaled_proj = em_prob._project_bounded_simplex(scaled_w, 1.0)
        assert scaled_proj == pytest.approx(base_proj, rel=1e-7, abs=1e-12)
    assert em_prob._project_bounded_simplex([1e308, 1e308], 1.0) == pytest.approx([0.5, 0.5], abs=1e-12)
    res_k1 = em_prob._project_bounded_simplex([1.0], mass_k1, floor=floor_k1)
    assert res_k1[0] >= floor_k1 - 1e-12
    assert res_k1[0] <= max(floor_k1, 1.0 - 1e-6) + 1e-12


def _multinomial_draw(rng: random.Random, n: int, probs: Sequence[float]) -> list[int]:
    counts = [0] * len(probs)
    cdf: list[float] = []
    acc = 0.0
    for p in probs:
        acc += p
        cdf.append(acc)
    for _ in range(n):
        u = rng.random()
        idx = next((i for i, c in enumerate(cdf) if u <= c), len(probs) - 1)
        counts[idx] += 1
    return counts


def test_dirichlet_m_shrinkage_monte_carlo_mse_vs_mle() -> None:
    """Commit-gate MC (R=300): Dirichlet m-shrinkage beats MLE MSE at small n_pos and converges to true m at large n_pos."""
    from fused_engine.splink_layer.em import estimation as em_est

    m_true = [0.75, 0.20, 0.05]
    m_prior = [0.70, 0.22, 0.08]
    cv_vals = [2, 1, 0]
    comp = _make_shrink_comp(3, None, 0.0)
    rng = random.Random(202604)

    for n_pos in (10, 20):
        mse_shrunk = 0.0
        mse_mle = 0.0
        for _ in range(300):
            cnts = _multinomial_draw(rng, n_pos, m_true)
            lmap = {("c_hyp", cv): float(c) for cv, c in zip(cv_vals, cnts, strict=True)}
            cmap = {"c_hyp": float(n_pos)}
            out_s = em_est._shrink_comparison_m_dict(
                comp, cv_vals, m_prior, has_mu=True, level_counts=lmap, comp_counts=cmap, pos_cnt=n_pos, alpha_0=20.0
            )
            out_m = em_est._shrink_comparison_m_dict(
                comp, cv_vals, m_prior, has_mu=True, level_counts=lmap, comp_counts=cmap, pos_cnt=n_pos, alpha_0=0.0
            )
            ms_s = [float(lv["m_probability"]) for lv in out_s["comparison_levels"] if not lv.get("is_null_level")]
            ms_m = [float(lv["m_probability"]) for lv in out_m["comparison_levels"] if not lv.get("is_null_level")]
            mse_shrunk += sum((a - b) ** 2 for a, b in zip(ms_s, m_true, strict=True)) / 300.0
            mse_mle += sum((a - b) ** 2 for a, b in zip(ms_m, m_true, strict=True)) / 300.0
        assert mse_shrunk < mse_mle

    # Large-n convergence to m_true
    err_500 = 0.0
    for _ in range(300):
        cnts = _multinomial_draw(rng, 500, m_true)
        lmap = {("c_hyp", cv): float(c) for cv, c in zip(cv_vals, cnts, strict=True)}
        out_l = em_est._shrink_comparison_m_dict(
            comp,
            cv_vals,
            m_prior,
            has_mu=True,
            level_counts=lmap,
            comp_counts={"c_hyp": 500.0},
            pos_cnt=500,
            alpha_0=20.0,
        )
        ms_l = [float(lv["m_probability"]) for lv in out_l["comparison_levels"] if not lv.get("is_null_level")]
        err_500 += math.sqrt(sum((a - b) ** 2 for a, b in zip(ms_l, m_true, strict=True))) / 300.0
    assert err_500 < 0.05
