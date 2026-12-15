"""Unit tests for Splink Layer EM training, Dirichlet m-estimation, prior estimation, blocking analysis, and charts."""

from __future__ import annotations

import math
import random
import tempfile
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import duckdb
import pytest
import splink.comparison_library as cl
import sqlglot
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st
from sqlglot import exp

from fused_engine.splink_layer import _compat, evaluation, predict, training, type_align
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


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
    assert em_prob._project_bounded_simplex([1.0], 1.5, floor=0.1) == pytest.approx([1.0 - 0.1])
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
    assert [lv["m_probability"] for lv in res_un["comparison_levels"]] == pytest.approx([eps, 1.0 - eps], abs=1e-12)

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
@hyp_settings(max_examples=capped_examples(25), deadline=None)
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
    # PR43-54: n_h=2 > N_h=1.0 now raises HOLDOUT_INVALID_BANDS instead of silently clamping via GREATEST(N_h, n_h)
    with pytest.raises(ValueError, match="HOLDOUT_INVALID_BANDS"):
        training.compute_horvitz_thompson_truth_space_from_scored(con, ht_sql, {0: 1.0})
    ht_recs = training.compute_horvitz_thompson_truth_space_from_scored(con, ht_sql, {0: 2.0})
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


@hyp_settings(max_examples=capped_examples(80), deadline=None)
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


@hyp_settings(max_examples=capped_examples(40), deadline=None)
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

    # 1. Materialized DuckDB base table: hit does zero GROUP BY recomputation (content hash guards in-place mutations per PR43-82)
    con.execute(
        "CREATE TABLE mat_cities (unique_id INT, city VARCHAR); INSERT INTO mat_cities VALUES (1,'A'),(2,'A'),(3,'B');"
    )
    assert splink_tf.compute_tf_table(spy, "mat_cities", "city", cache_dir=cache_dir) == "tf_city"
    spy.sqls.clear()
    assert splink_tf.compute_tf_table(spy, "mat_cities", "city", cache_dir=cache_dir) == "tf_city"
    assert not any("group by" in s.lower() for s in spy.sqls)

    # 2. Replacing table invalidates via table_oid / storage metadata
    con.execute(
        "CREATE OR REPLACE TABLE mat_cities (unique_id INT, city VARCHAR); INSERT INTO mat_cities VALUES (1,'B'),(2,'B'),(3,'B');"
    )
    spy.sqls.clear()
    assert splink_tf.compute_tf_table(spy, "mat_cities", "city", cache_dir=cache_dir) == "tf_city"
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


@hyp_settings(max_examples=capped_examples(50), deadline=None)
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


@hyp_settings(max_examples=capped_examples(50), deadline=None)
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


def test_pr43_06_em_max_iterations_tolerance_preserves_prior_sessions(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """PR43-06 (F-118): passing max_iterations/tolerance reconciles prior EM sessions without mutating _settings_obj."""
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE pr43_06 (unique_id INT, a VARCHAR, b VARCHAR, c VARCHAR)")
    rows = [
        (i, f"a{i % 5}", f"b{i % 5}" if i % 3 != 0 else f"y{i}", f"c{i % 5}" if i % 2 == 0 else f"x{i}")
        for i in range(1, 41)
    ]
    con.executemany("INSERT INTO pr43_06 VALUES (?, ?, ?, ?)", rows)
    base_cfg = {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("a"), cl.ExactMatch("b"), cl.ExactMatch("c")]}
    lnk = predict.create_splink_linker(con, "pr43_06", base_cfg, validate_settings=False)
    _, lnk = training.estimate_parameters_using_expectation_maximisation(lnk, "l.a = r.a")
    s1_b_m = float(lnk.misc.save_model_to_json()["comparisons"][1]["comparison_levels"][1]["m_probability"])
    _, lnk2 = training.estimate_parameters_using_expectation_maximisation(
        lnk, "l.b = r.b", max_iterations=10, tolerance=1e-4
    )
    ref_cfg = {**base_cfg, "max_iterations": 10, "em_convergence": 1e-4}
    ref = predict.create_splink_linker(con, "pr43_06", ref_cfg, validate_settings=False)
    _, ref = training.estimate_parameters_using_expectation_maximisation(ref, "l.a = r.a")
    _, ref = training.estimate_parameters_using_expectation_maximisation(ref, "l.b = r.b")
    sdict = lnk2.misc.save_model_to_json()
    ref_dict = ref.misc.save_model_to_json()
    assert sdict["max_iterations"] == 10
    assert sdict["em_convergence"] == pytest.approx(1e-4)
    assert sdict["comparisons"][1]["comparison_levels"][1]["m_probability"] == pytest.approx(s1_b_m, abs=1e-6)
    assert sdict["comparisons"][2]["comparison_levels"][1]["m_probability"] == pytest.approx(
        ref_dict["comparisons"][2]["comparison_levels"][1]["m_probability"], abs=1e-4
    )


def test_pr43_07_39_42_57_simplex_projection_u_validation_and_median_reconcile(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """PR43-07/39/42/57: bounded simplex projection on non-simplex m/u, fixed u validation, k==1 flr, and pre-clone-only median reconcile."""
    import splink

    from fused_engine.splink_layer.em import probabilities as em_prob

    # PR43-57: k == 1 respects flr instead of hardcoding PROB_EPSILON
    assert em_prob._project_bounded_simplex([1.0], 1.0, floor=0.0) == pytest.approx([1.0], abs=1e-12)
    assert em_prob._project_bounded_simplex([1.0], 1.5, floor=0.1) == pytest.approx([0.9], abs=1e-12)

    # PR43-07: non-simplex finite vector [0.60, 0.25, 0.05] (sum=0.90) projects to sum=1.0
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE pr43_07 (unique_id INT, fn VARCHAR); INSERT INTO pr43_07 VALUES (1, 'Ada'), (2, 'Bob');")
    comp3 = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.60, "u_probability": 0.05},
            {"sql_condition": 'levenshtein("fn_l", "fn_r") <= 1', "m_probability": 0.25, "u_probability": 0.10},
            {"sql_condition": "ELSE", "m_probability": 0.05, "u_probability": 0.75},
        ],
    }
    db_api = splink.DuckDBAPI(connection=con)
    sdf = db_api.register(con.table("pr43_07"), table_name="pr43_07_reg")
    sc = splink.SettingsCreator.from_path_or_dict({"link_type": "dedupe_only", "comparisons": [comp3]})
    lnk = splink.Linker(sdf, settings=sc, validate_settings=False)
    clamped = training.clamp_linker_probabilities(lnk)
    nn = clamped._settings_obj.comparisons[0]._comparison_levels_excluding_null
    ms = [float(lv.m_probability or 0.0) for lv in nn]
    us = [float(lv.u_probability or 0.0) for lv in nn]
    assert sum(ms) == pytest.approx(1.0, abs=1e-12)
    assert sum(us) == pytest.approx(1.0, abs=1e-12)
    assert ms == pytest.approx([0.60 / 0.90, 0.25 / 0.90, 0.05 / 0.90], abs=1e-12)

    # PR43-42: fixed u_probability mass > 1.0 raises ValueError
    bad_u = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" = "fn_r"', "u_probability": 0.7, "fix_u_probability": True},
            {"sql_condition": 'levenshtein("fn_l", "fn_r") <= 1', "u_probability": 0.6, "fix_u_probability": True},
            {"sql_condition": "ELSE", "u_probability": 0.1},
        ],
    }
    with pytest.raises(ValueError, match="Fixed u probabilities"):
        em_prob._clamp_comparison_levels(bad_u)

    # PR43-39: _clamp_subfloor_levels does not lock sum=0.90 and reconcile_em_session_medians reconciles pre-clone-only 'a'
    sub_comp = {
        "output_column_name": "a",
        "comparison_levels": [
            {"sql_condition": "x", "m_probability": 0.9},
            {"sql_condition": "ELSE", "m_probability": 0.0},
        ],
    }
    sub_out = em_prob._clamp_subfloor_levels(sub_comp)["comparison_levels"]
    assert sum(float(lv["m_probability"]) for lv in sub_out) == pytest.approx(1.0, abs=1e-12)

    comp_a = {
        "output_column_name": "a",
        "comparison_levels": [
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.7, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.2, "u_probability": 0.9},
        ],
    }
    comp_b = {
        "output_column_name": "b",
        "comparison_levels": [
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.8, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.2, "u_probability": 0.9},
        ],
    }
    sc_ab = splink.SettingsCreator.from_path_or_dict({"link_type": "dedupe_only", "comparisons": [comp_a, comp_b]})
    lnk_ab = splink.Linker(sdf, settings=sc_ab, validate_settings=False)
    rec_lnk = em_prob.reconcile_em_session_medians(lnk_ab, {("a", 0, "m"): [0.7], ("a", 1, "m"): [0.2]})
    a_ms = [
        float(lv.m_probability or 0.0) for lv in rec_lnk._settings_obj.comparisons[0]._comparison_levels_excluding_null
    ]
    assert sum(a_ms) == pytest.approx(1.0, abs=1e-12)


@hyp_settings(max_examples=capped_examples(40), deadline=None)
@given(
    ms=st.lists(
        st.floats(min_value=1e-4, max_value=0.95, allow_nan=False, allow_infinity=False), min_size=2, max_size=5
    )
)
def test_pr43_07_property_project_level_probs_always_unit_simplex(ms: list[float]) -> None:
    """PR43-07 Hypothesis: _project_level_probs always enforces [PROB_EPSILON, 1-PROB_EPSILON] and sum == 1.0."""

    from fused_engine.splink_layer.em import probabilities as em_prob

    targets = [{"m_probability": v} for v in ms]
    em_prob._project_level_probs(targets, "m_probability", 1.0)
    out = [float(t["m_probability"]) for t in targets]
    assert sum(out) == pytest.approx(1.0, abs=1e-12)
    assert all(em_prob.PROB_EPSILON - 1e-12 <= p <= 1.0 - em_prob.PROB_EPSILON + 1e-12 for p in out)


def test_pr43_09_66_prior_recall_error_propagates_and_fallback_and_rsp(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR43-09 & PR43-66: recall inconsistency raises ValueError (no 1-1e-9 saturation), fallback is 0.0001, and rsp < 1.0 is honored."""
    from fused_engine.splink_layer.em import prior as em_prior

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE pr43_09 (unique_id INT, fn VARCHAR); INSERT INTO pr43_09 VALUES (1, 'A'), (2, 'A'), (3, 'A');"
    )
    with pytest.raises(ValueError, match="recall must be at least"):
        training.estimate_probability_two_random_records_match(con, "pr43_09", "l.fn = r.fn", recall=0.5)

    # W1B: unexpected runtime/schema errors propagate; only degenerate count errors fall back to 0.0001.
    monkeypatch.setattr(
        em_prior, "_run_prior_linker_estimate", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with pytest.raises(RuntimeError, match="boom"):
        training.estimate_probability_two_random_records_match(con, "pr43_09", "l.fn = r.fn")
    monkeypatch.setattr(
        em_prior, "_run_prior_linker_estimate", lambda *_a, **_k: (_ for _ in ()).throw(ZeroDivisionError("zero denom"))
    )
    assert training.estimate_probability_two_random_records_match(con, "pr43_09", "l.fn = r.fn") == pytest.approx(
        0.0001
    )
    monkeypatch.undo()

    # PR43-66: explicit record_sample_proportion < 1.0 is forwarded even when tot <= 100_000
    seen_rsp: list[float] = []
    orig_create = predict.create_splink_linker

    def _spy_create(*a: Any, **kw: Any) -> Any:
        lnk = orig_create(*a, **kw)
        orig_est = lnk.training.estimate_probability_two_random_records_match

        def _wrapped(rules: Any, recall: float, record_sample_proportion: float = 1.0) -> Any:
            seen_rsp.append(record_sample_proportion)
            return orig_est(rules, recall=recall, record_sample_proportion=record_sample_proportion)

        monkeypatch.setattr(lnk.training, "estimate_probability_two_random_records_match", _wrapped)
        return lnk

    monkeypatch.setattr(em_prior, "create_splink_linker", _spy_create)
    con.execute(
        "CREATE TABLE pr43_66 (unique_id INT, fn VARCHAR); INSERT INTO pr43_66 VALUES (1, 'A'), (2, 'A'), (3, 'B'), (4, 'C');"
    )
    training.estimate_probability_two_random_records_match(
        con, "pr43_66", "l.fn = r.fn", recall=1.0, record_sample_proportion=0.5
    )
    assert seen_rsp == [0.5]


def test_pr43_37_40_41_dirichlet_residual_nonnull_al_filter_and_soft_score(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR43-37/40/41: AL queue exclusion, conditional Dirichlet alpha_0*residual_mass, has_mu=False non-null fallback, and >=0.5 score."""
    from fused_engine.splink_layer.em import estimation as em_est

    # PR43-40: conditional Dirichlet scales alpha_0 by residual_mass (0.035000 vs unscaled 0.016000)
    comp = {
        "output_column_name": "c_res",
        "comparison_levels": [
            {"sql_condition": "a", "m_probability": 0.95, "fix_m_probability": True},
            {"sql_condition": "b", "m_probability": 0.01},
            {"sql_condition": "ELSE", "m_probability": 0.04},
        ],
    }
    shrunk = em_est._shrink_comparison_m_dict(
        comp,
        [2, 1, 0],
        [0.95, 0.01, 0.04],
        has_mu=True,
        level_counts={("c_res", 1): 4.0, ("c_res", 0): 1.0},
        comp_counts={"c_res": 5.0},
        pos_cnt=5,
        alpha_0=20.0,
    )
    assert shrunk["comparison_levels"][1]["m_probability"] == pytest.approx(0.035, abs=1e-6)

    # PR43-40 (has_mu=False excludes NULL pairs) + PR43-41 (score=0.8 accepted) + PR43-37 (uncertain excluded)
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE pr43_40_df (unique_id INT, fn VARCHAR)")
    rows = (
        [(i, "Same") for i in range(1, 11)]
        + [(i, f"Diff{i}") for i in range(11, 21)]
        + [(i, None) for i in range(21, 41)]
    )
    con.executemany("INSERT INTO pr43_40_df VALUES (?, ?)", rows)
    con.execute(
        "CREATE TABLE pr43_40_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, queue_source VARCHAR)"
    )
    # 5 exact + 5 else = 10 non-null random positives (score=0.8), plus 10 NULL random positives + 20 uncertain disagree positives
    lbls = (
        [
            (1, 2, 0.8, "random"),
            (2, 3, 0.8, "random"),
            (3, 4, 0.8, "random"),
            (4, 5, 0.8, "random"),
            (5, 6, 0.8, "random"),
        ]
        + [
            (1, 11, 0.8, "random"),
            (2, 12, 0.8, "random"),
            (3, 13, 0.8, "random"),
            (4, 14, 0.8, "random"),
            (5, 15, 0.8, "random"),
        ]
        + [(21 + i, 31 + i, 0.8, "random") for i in range(10)]
        + [(1 + (i % 5), 11 + (i % 5), 1.0, "uncertain") for i in range(20)]
    )
    con.executemany("INSERT INTO pr43_40_lbl VALUES (?, ?, ?, ?)", lbls)
    cmp_fn = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    lnk = predict.create_splink_linker(
        con, "pr43_40_df", {"link_type": "dedupe_only", "comparisons": [cmp_fn]}, validate_settings=False
    )
    monkeypatch.setattr(em_est, "_read_mu_nonnull_counts", lambda *_a: (False, {}, {}))
    lnk_out = training.estimate_m_from_pairwise_labels(lnk, "pr43_40_lbl", alpha_0=20.0)
    m_exact = float(lnk_out._settings_obj.comparisons[0]._comparison_levels_excluding_null[0].m_probability or 0.0)
    # Exact non-null random count: (5 + 20 * 0.9) / (10 + 20) = 23/30 = 0.766667 (neither NULL-diluted 0.70 nor AL-biased!)
    assert m_exact == pytest.approx(23.0 / 30.0, abs=1e-6)

    # PR43-37: uncertain-only positives preserve EM prior unchanged without error
    con.execute("CREATE TABLE pr43_37_only_al AS SELECT * FROM pr43_40_lbl WHERE queue_source = 'uncertain'")
    lnk_al = predict.create_splink_linker(
        con, "pr43_40_df", {"link_type": "dedupe_only", "comparisons": [cmp_fn]}, validate_settings=False
    )
    lnk_al_out = training.estimate_m_from_pairwise_labels(lnk_al, "pr43_37_only_al", alpha_0=20.0)
    m_al = float(lnk_al_out._settings_obj.comparisons[0]._comparison_levels_excluding_null[0].m_probability or 0.0)
    assert m_al == pytest.approx(0.9, abs=1e-9)


def test_pr43_68_69_sparse_probe_retry_and_tf_em_default(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """PR43-68 & PR43-69: sparse probe retries to non-zero pair count; TF-enabled linker defaults estimate_without_term_frequencies=False."""
    from fused_engine.splink_layer.em import estimation as em_est

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE pr43_68 (unique_id INT, email VARCHAR)")
    rows = [(i, f"u{i}@x.com") for i in range(1, 51)] + [(51, "u1@x.com"), (52, "u2@x.com")]
    con.executemany("INSERT INTO pr43_68 VALUES (?, ?)", rows)
    lnk_tf = predict.create_splink_linker(
        con,
        "pr43_68",
        {
            "link_type": "dedupe_only",
            "comparisons": [cl.ExactMatch("email").configure(term_frequency_adjustments=True)],
        },
        validate_settings=False,
    )
    lnk_notf = predict.create_splink_linker(
        con, "pr43_68", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("email")]}, validate_settings=False
    )
    p_hat = training.probe_em_rule_pair_count(lnk_notf, "l.email = r.email", 0.05)
    assert p_hat is not None
    assert p_hat >= 2.0
    _, ek_tf = em_est._prepare_em_linker_and_kwargs(lnk_tf, {})
    _, ek_notf = em_est._prepare_em_linker_and_kwargs(lnk_notf, {})
    assert ek_tf["estimate_without_term_frequencies"] is False
    assert ek_notf["estimate_without_term_frequencies"] is True


def test_pr43_86_multilink_asymmetric_distinct_records_and_where_valid_third_table(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """PR43-86: 3-source asymmetric _multi_link_asymmetric_sql counts distinct records via inclusion-exclusion (29 vs 19) and applies where_valid to t_idx >= 2."""
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE s0_a (unique_id INT, a VARCHAR, b VARCHAR)")
    con.execute("CREATE TABLE s1_m (unique_id INT, a VARCHAR, b VARCHAR)")
    con.execute("CREATE TABLE s2_z (unique_id INT, a VARCHAR, b VARCHAR)")
    con.executemany("INSERT INTO s0_a VALUES (?, ?, ?)", [(i, "K", "nope") for i in range(5)])
    # Middle source s1_m: 10 left-only (a='K', b='y') + 10 right-only (a='z', b='K') -> 20 distinct records!
    con.executemany(
        "INSERT INTO s1_m VALUES (?, ?, ?)",
        [(i, "K", "y") for i in range(10)] + [(100 + i, "z", "K") for i in range(10)],
    )
    con.executemany("INSERT INTO s2_z VALUES (?, ?, ?)", [(i, "nope", "K") for i in range(4)])
    blocks = training.compute_splink_n_largest_blocks(
        con, ["s0_a", "s1_m", "s2_z"], "l.a = r.b", "1=1", 1, link_type="link_only"
    )
    assert blocks == [("K", 29)]

    # Overlap case: 3 records in s1_m have BOTH a='K' and b='K' -> 5 + (13 + 13 - 3) + 4 = 32
    con.executemany("INSERT INTO s1_m VALUES (?, ?, ?)", [(200 + i, "K", "K") for i in range(3)])
    blocks_ov = training.compute_splink_n_largest_blocks(
        con, ["s0_a", "s1_m", "s2_z"], "l.a = r.b", "1=1", 1, link_type="link_only"
    )
    assert blocks_ov == [("K", 32)]

    # where_valid must NOT be dropped for t_idx >= 2
    con.execute("CREATE TABLE w0 (unique_id INT, city VARCHAR); INSERT INTO w0 VALUES (1, 'NYC'), (2, 'BAD');")
    con.execute("CREATE TABLE w1 (unique_id INT, city VARCHAR); INSERT INTO w1 VALUES (1, 'NYC'), (2, 'BAD');")
    con.execute(
        "CREATE TABLE w2 (unique_id INT, city VARCHAR); INSERT INTO w2 VALUES (1, 'NYC'), (2, 'BAD'), (3, 'BAD');"
    )
    w_blocks = training.compute_splink_n_largest_blocks(
        con, ["w0", "w1", "w2"], "l.city = r.city", "l.city != 'BAD' AND r.city != 'BAD'", 1, link_type="link_only"
    )
    assert w_blocks == [("NYC", 3)]


def _first_exact_m(linker: Any) -> float:
    for cc in linker._settings_obj.comparisons:
        if cc.output_column_name == "fn":
            return float(cc._comparison_levels_excluding_null[0].m_probability or 0.0)
    raise AssertionError("fn comparison not found")


def test_pr43_06_multisession_em_preserves_medians_after_estimate_u_and_3_sessions(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Audit blocker #1 (PR43-06): max_iterations clones must preserve EM medians after estimate_u and across 3+ sessions."""
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE pr43_06_multi (unique_id INT, fn VARCHAR, sn VARCHAR, city VARCHAR, dob VARCHAR)")
    rows: list[tuple[int, str, str, str, str]] = []
    for eid in range(1, 101):
        base_fn, base_sn, base_city, base_dob = f"F{eid}", f"S{eid}", f"C{eid % 25}", f"1990-01-{(eid % 28) + 1:02d}"
        rows.append((eid * 3 - 2, base_fn, base_sn, base_city, base_dob))
        rows.append((eid * 3 - 1, base_fn if eid % 4 else f"X{eid}", base_sn, base_city, base_dob))
        rows.append((eid * 3, base_fn, base_sn if eid % 5 else f"Y{eid}", base_city, base_dob if eid % 3 else "1985"))
    con.executemany("INSERT INTO pr43_06_multi VALUES (?, ?, ?, ?, ?)", rows)
    settings_dict = {
        "link_type": "dedupe_only",
        "comparisons": [cl.ExactMatch("fn"), cl.ExactMatch("sn"), cl.ExactMatch("city"), cl.ExactMatch("dob")],
    }
    rules = ["l.sn = r.sn", "l.city = r.city", "l.dob = r.dob"]

    def _fresh() -> Any:
        lnk = predict.create_splink_linker(con, "pr43_06_multi", settings_dict, validate_settings=False)
        return training.estimate_u_using_random_sampling(lnk, max_pairs=5_000, seed=42)

    # Native 2-session and 3-session baselines (no kwargs clones)
    l_nat2 = _fresh()
    for r in rules[:2]:
        _, l_nat2 = training.estimate_parameters_using_expectation_maximisation(l_nat2, r)
    l_nat3 = _fresh()
    for r in rules:
        _, l_nat3 = training.estimate_parameters_using_expectation_maximisation(l_nat3, r)

    # Scenario 1: estimate_u -> s1(max_iterations=10) -> s2(max_iterations=10) must NOT wipe s1!
    l_s2 = _fresh()
    for r in rules[:2]:
        _, l_s2 = training.estimate_parameters_using_expectation_maximisation(l_s2, r, max_iterations=10)
    assert _first_exact_m(l_s2) == pytest.approx(_first_exact_m(l_nat2), abs=1e-4)

    # Scenario 2: 3 sessions with varying max_iterations=(10, 11, 12) must match 3-session median!
    l_vary = _fresh()
    for r, mi in zip(rules, (10, 11, 12), strict=True):
        _, l_vary = training.estimate_parameters_using_expectation_maximisation(l_vary, r, max_iterations=mi)
    assert _first_exact_m(l_vary) == pytest.approx(_first_exact_m(l_nat3), abs=1e-4)

    # Scenario 3: s1() -> s2(max_iterations=10) -> s3() must preserve all 3 sessions!
    l_mix = _fresh()
    _, l_mix = training.estimate_parameters_using_expectation_maximisation(l_mix, rules[0])
    _, l_mix = training.estimate_parameters_using_expectation_maximisation(l_mix, rules[1], max_iterations=10)
    _, l_mix = training.estimate_parameters_using_expectation_maximisation(l_mix, rules[2])
    assert _first_exact_m(l_mix) == pytest.approx(_first_exact_m(l_nat3), abs=1e-4)


def test_pr43_06_carried_samples_survive_fix_m_clamp_and_reconcile_interleavings(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Audit #1-#3: carried+native EM samples stay disjoint across fix_m=True, clamp_linker_probabilities, and external reconcile."""
    from fused_engine.splink_layer import _compat as _c

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE pr43_06_int (unique_id INT, fn VARCHAR, sn VARCHAR, city VARCHAR, dob VARCHAR)")
    rows: list[tuple[int, str, str, str, str]] = []
    for eid in range(1, 101):
        base_fn, base_sn, base_city, base_dob = f"F{eid}", f"S{eid}", f"C{eid % 25}", f"1990-01-{(eid % 28) + 1:02d}"
        rows.append((eid * 3 - 2, base_fn, base_sn, base_city, base_dob))
        rows.append((eid * 3 - 1, base_fn if eid % 4 else f"X{eid}", base_sn, base_city, base_dob))
        rows.append((eid * 3, base_fn, base_sn if eid % 5 else f"Y{eid}", base_city, base_dob if eid % 3 else "1985"))
    con.executemany("INSERT INTO pr43_06_int VALUES (?, ?, ?, ?, ?)", rows)
    settings_dict = {
        "link_type": "dedupe_only",
        "comparisons": [cl.ExactMatch("fn"), cl.ExactMatch("sn"), cl.ExactMatch("city"), cl.ExactMatch("dob")],
    }
    rules = ["l.sn = r.sn", "l.city = r.city", "l.dob = r.dob"]

    def _fresh() -> Any:
        lnk = predict.create_splink_linker(con, "pr43_06_int", settings_dict, validate_settings=False)
        return training.estimate_u_using_random_sampling(lnk, max_pairs=5_000, seed=42)

    # Interleaving 1: fix_m=True/fix_u=False clone preserves earlier native m samples into session 3
    l_nat = _fresh()
    _, l_nat = training.estimate_parameters_using_expectation_maximisation(l_nat, rules[0])
    _, l_nat = training.estimate_parameters_using_expectation_maximisation(
        l_nat, rules[1], fix_m_probabilities=True, fix_u_probabilities=False
    )
    _, l_nat = training.estimate_parameters_using_expectation_maximisation(l_nat, rules[2])

    l_int = _fresh()
    _, l_int = training.estimate_parameters_using_expectation_maximisation(l_int, rules[0])
    _, l_int = training.estimate_parameters_using_expectation_maximisation(
        l_int, rules[1], max_iterations=26, fix_m_probabilities=True, fix_u_probabilities=False
    )
    _, l_int = training.estimate_parameters_using_expectation_maximisation(l_int, rules[2])
    assert _first_exact_m(l_int) == pytest.approx(_first_exact_m(l_nat), abs=1e-4)

    # Interleaving 2: clamp_linker_probabilities cloning a linker with pure native EM samples preserves them
    l_nat2 = _fresh()
    for r in rules[:2]:
        _, l_nat2 = training.estimate_parameters_using_expectation_maximisation(l_nat2, r)
    l_cl = _fresh()
    _, l_cl = training.estimate_parameters_using_expectation_maximisation(l_cl, rules[0])
    # Trigger a real clamp clone on native linker via sub-floor prior override in settings_obj
    l_cl._settings_obj._probability_two_random_records_match = 1e-12
    l_cl_after = training.clamp_linker_probabilities(l_cl)
    assert l_cl_after is not l_cl
    assert ("fn", 0, "m") in _c.get_carried_em_samples(l_cl_after)
    _, l_cl_after = training.estimate_parameters_using_expectation_maximisation(l_cl_after, rules[1])
    assert _first_exact_m(l_cl_after) == pytest.approx(_first_exact_m(l_nat2), abs=1e-4)

    # Interleaving 3: reconcile_em_session_medians merges with existing carried samples without wiping unrelated tags
    l_ext = _fresh()
    _, l_ext = training.estimate_parameters_using_expectation_maximisation(l_ext, rules[0], max_iterations=26)
    _, l_ext = training.estimate_parameters_using_expectation_maximisation(l_ext, rules[1], max_iterations=27)
    u_before = float(l_ext._settings_obj.comparisons[0]._comparison_levels_excluding_null[0].u_probability or 0.0)
    l_rec = training.reconcile_em_session_medians(l_ext, {("fn", 0, "m"): [0.5]})
    assert len(_c.get_carried_em_samples(l_rec)[("fn", 0, "m")]) == 3
    u_after = float(l_rec._settings_obj.comparisons[0]._comparison_levels_excluding_null[0].u_probability or 0.0)
    assert u_after == pytest.approx(u_before, abs=1e-12)


def test_f014_match_weights_histogram_filters_nan_and_inf(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """F-014: generate_splink_match_weights_histogram must filter NaN and +/-Inf without crashing or leaking NaN JSON."""
    import json

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE mwh_mixed (match_weight DOUBLE); "
        "INSERT INTO mwh_mixed VALUES (-3.0), (-1.0), (0.5), (2.0), (4.5), "
        "(CAST('nan' AS DOUBLE)), (CAST('inf' AS DOUBLE)), (CAST('-inf' AS DOUBLE)), (NULL);"
    )
    spec = training.generate_splink_match_weights_histogram(con, "mwh_mixed")
    assert isinstance(spec, dict)
    assert json.dumps(spec, allow_nan=False, default=float)
    vals = spec.get("data", {}).get("values", [])
    assert vals
    for row in vals:
        for v in row.values():
            if isinstance(v, float):
                assert math.isfinite(v)

    con.execute(
        "CREATE TABLE mwh_only_nonfinite (match_weight DOUBLE); "
        "INSERT INTO mwh_only_nonfinite VALUES (CAST('nan' AS DOUBLE)), (CAST('inf' AS DOUBLE)), (CAST('-inf' AS DOUBLE)), (NULL);"
    )
    with pytest.raises(ValueError, match="zero non-null match weights"):
        training.generate_splink_match_weights_histogram(con, "mwh_only_nonfinite")


def test_em_prior_uid_denom_cleanup_and_validation_boundaries(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill prior.py mutants across UID resolution, _prior_candidate_denom, relation targets, validation, and cleanup."""
    from fused_engine.splink_layer.em import prior as em_prior

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE p_id (id INT, surname VARCHAR); INSERT INTO p_id VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones'); "
        "CREATE TABLE p_key (person_key INT, email VARCHAR); INSERT INTO p_key VALUES (1, 'a@x'), (2, 'a@x'), (3, 'b@x'); "
        "CREATE TABLE p_rec (city VARCHAR, rec_num INT); INSERT INTO p_rec VALUES ('NY', 1), ('NY', 2), ('LA', 3); "
        "CREATE TABLE p_only_uid (unique_id INT); INSERT INTO p_only_uid VALUES (1), (2); "
        "CREATE TABLE p_no_uid (fn VARCHAR); INSERT INTO p_no_uid VALUES ('Alice'), ('Alice'), ('Bob'); "
        "CREATE TABLE p_empty (unique_id INT, fn VARCHAR); "
        "CREATE TABLE p_csrc1 (unique_id INT, custom_src VARCHAR, fn VARCHAR); INSERT INTO p_csrc1 VALUES (1, 's1', 'Alice'), (2, 's1', 'Bob'); "
        "CREATE TABLE p_csrc2 (unique_id INT, custom_src VARCHAR, fn VARCHAR); INSERT INTO p_csrc2 VALUES (10, 's2', 'Alice'), (20, 's2', 'Carol'); "
        "CREATE TABLE p_partial_uid1 (unique_id INT, fn VARCHAR); INSERT INTO p_partial_uid1 VALUES (1, 'Ada'), (2, 'Bob'); "
        "CREATE TABLE p_partial_uid2 (other_id INT, fn VARCHAR); INSERT INTO p_partial_uid2 VALUES (10, 'Ada'), (20, 'Carol');"
    )

    assert em_prior._prior_candidate_denom([2, 3, 4], "link_only") == 26
    assert em_prior._prior_candidate_denom([5], "dedupe_only") == 10
    assert em_prior._prior_candidate_denom([1], "dedupe_only") == 0
    assert em_prior._count_target_rows(con, con.sql("SELECT 1 AS a WHERE 1=0")) == 0
    assert em_prior._count_target_rows(con, "p_empty") == 0

    assert training.estimate_probability_two_random_records_match(con, "p_id") == pytest.approx(1.0 / 3.0)
    assert training.estimate_probability_two_random_records_match(con, "p_key") == pytest.approx(1.0 / 3.0)
    assert training.estimate_probability_two_random_records_match(
        con, "p_rec", cfg={"unique_id_column_name": "rec_num"}
    ) == pytest.approx(1.0 / 3.0)
    assert training.estimate_probability_two_random_records_match(con, "p_only_uid") == pytest.approx(1e-9, abs=1e-15)
    assert training.estimate_probability_two_random_records_match(con, "p_no_uid", "l.fn = r.fn") == pytest.approx(
        1.0 / 3.0
    )
    assert training.estimate_probability_two_random_records_match(
        con, "p_no_uid", "l.fn = r.fn", input_tables={"a": "p_no_uid", "b": "p_empty"}, link_type="link_and_dedupe"
    ) == pytest.approx(1.0 / 3.0)
    assert training.estimate_probability_two_random_records_match(
        con,
        "p_csrc1",
        "l.fn = r.fn",
        input_tables=["p_csrc1", "p_csrc2"],
        link_type="link_and_dedupe",
        cfg={"source_dataset_column_name": "custom_src"},
    ) == pytest.approx(1.0 / 6.0)
    assert training.estimate_probability_two_random_records_match(
        con,
        "p_partial_uid1",
        "l.fn = r.fn",
        input_tables={"a": "p_partial_uid1", "b": "p_partial_uid2"},
        link_type="link_only",
    ) == pytest.approx(0.25)
    rel_only = con.sql("SELECT 'Alice' AS fn UNION ALL SELECT 'Alice' AS fn UNION ALL SELECT 'Bob' AS fn")
    _, rel_tgt, _ = em_prior._build_prior_targets(con, "p_no_uid", ["fn"], {"fn": "fn"}, {}, {"r": rel_only})
    assert "_prior" in rel_tgt

    with pytest.raises(ValueError, match="Failed to query table"):
        training.estimate_probability_two_random_records_match(con, "missing_prior_tbl")
    with pytest.raises(ValueError, match="Failed to query table"):
        training.estimate_probability_two_random_records_match(
            con, "p_id", input_tables={"a": "p_id", "b": "missing_prior_tbl"}
        )
    with pytest.raises(ValueError, match="contains 0 records"):
        training.estimate_probability_two_random_records_match(con, "p_empty")
    for bad_r in (0.0, -0.1, 1.1):
        with pytest.raises(ValueError, match="recall"):
            training.estimate_probability_two_random_records_match(con, "p_id", recall=bad_r)
        with pytest.raises(ValueError, match="record_sample_proportion"):
            training.estimate_probability_two_random_records_match(con, "p_id", record_sample_proportion=bad_r)

    fake_lnk = SimpleNamespace(
        _settings_obj=SimpleNamespace(as_dict=lambda: {"probability_two_random_records_match": float("nan")})
    )
    monkeypatch.setattr(
        em_prior,
        "create_splink_linker",
        lambda *_a, **_k: SimpleNamespace(
            _settings_obj=SimpleNamespace(as_dict=lambda: {"probability_two_random_records_match": float("nan")}),
            training=SimpleNamespace(estimate_probability_two_random_records_match=lambda *_a2, **_k2: None),
            _input_tables_dict={},
            _db_api=SimpleNamespace(_created_tables=set()),
            _intermediate_table_cache={},
        ),
    )
    del fake_lnk
    assert em_prior._run_prior_linker_estimate(con, "p_id", "dedupe_only", "id", [], 1.0, 1.0)[1] == pytest.approx(
        0.0001
    )


def test_em_blocking_analysis_where_formatting_and_multilink_boundaries(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Kill blocking_analysis.py mutants across empty rules, UID resolution, _format_table_where, and 2/3/4-source blocks."""
    from fused_engine.splink_layer.em import blocking_analysis as em_ba

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ba_u (Unique_ID INT, fn VARCHAR, a VARCHAR, b VARCHAR); "
        "INSERT INTO ba_u VALUES (1, 'Alice', 'X', 'P'), (2, 'Alice', 'X', 'P'), (3, 'Bob', 'Y', 'Q'); "
        "CREATE TABLE ba_r (custom_pk INT, fn VARCHAR, a VARCHAR, b VARCHAR); "
        "INSERT INTO ba_r VALUES (10, 'Alice', 'X', 'P'), (20, 'Carol', 'Z', 'R'); "
        "CREATE TABLE ml4_a (unique_id INT, a VARCHAR, b VARCHAR, tags VARCHAR[]); "
        "INSERT INTO ml4_a VALUES (1, 'K', 'nope', ['t1']), (2, 'K', 'nope', ['t1']); "
        "CREATE TABLE ml4_b (unique_id INT, a VARCHAR, b VARCHAR, tags VARCHAR[]); "
        "INSERT INTO ml4_b VALUES (10, 'K', 'K', ['t1']), (11, 'K', 'y', ['t1']); "
        "CREATE TABLE ml4_c (unique_id INT, a VARCHAR, b VARCHAR, tags VARCHAR[]); "
        "INSERT INTO ml4_c VALUES (20, 'z', 'K', ['t1']), (21, 'K', 'K', ['t2']); "
        "CREATE TABLE ml4_d (unique_id INT, a VARCHAR, b VARCHAR, tags VARCHAR[]); "
        "INSERT INTO ml4_d VALUES (30, 'nope', 'K', ['t1']);"
    )

    assert training.count_splink_comparisons_from_blocking_rules(con, ["ba_u"], ["", "   "]) == []
    c_single_link = training.count_splink_comparisons_from_blocking_rules(
        con, ["ba_u"], ["l.fn = r.fn"], link_type="link"
    )
    c_fuse_uid = training.count_splink_comparisons_from_blocking_rules(
        con, ["ba_u"], ["l.fn = r.fn"], unique_id_col="__fuse_uid"
    )
    c_cfg_uid = training.count_splink_comparisons_from_blocking_rules(
        con, ["ba_r"], ["l.fn = r.fn"], cfg={"unique_id_col": "custom_pk"}
    )
    assert c_single_link[0]["marginal_comparison_count"] == 1
    assert c_fuse_uid[0]["marginal_comparison_count"] == 1
    assert c_cfg_uid[0]["marginal_comparison_count"] == 0

    t_cols = {"unique_id", "firstname", "a", "b"}
    assert em_ba._format_table_where("", t_cols) == "1=1"
    assert em_ba._format_table_where("   ", t_cols) == "1=1"
    assert em_ba._format_table_where("(((", t_cols) == "((("
    assert em_ba._format_table_where("left.a = 'X' AND right.b = 'Y'", t_cols, t_idx=0, multi=True) == "a = 'X'"
    assert em_ba._format_table_where("left.a = 'X' AND right.b = 'Y'", t_cols, t_idx=1, multi=True) == "b = 'Y'"
    assert (
        em_ba._format_table_where("FirstName_l = 'Alice' AND FirstName_r = 'Bob'", t_cols, t_idx=2, multi=True)
        == "FirstName = 'Alice' AND FirstName = 'Bob'"
    )
    assert em_ba._combine_side_wheres("l.a = 'X'", t_cols, frozenset({"l"})) == "a = 'X'"
    assert (
        em_ba._combine_side_wheres("l.a = 'X' AND r.b = 'Y'", t_cols, frozenset({"l", "r"}))
        == "((a = 'X') OR (b = 'Y'))"
    )
    assert em_ba._combine_side_wheres("l.a = 'X' AND r.missing = 'Y'", t_cols, frozenset({"l", "r"})) == "1=1"

    b4 = training.compute_splink_n_largest_blocks(
        con,
        ["ml4_a", "ml4_b", "ml4_c", "ml4_d"],
        "l.a = r.b AND array_has_any(l.tags, r.tags)",
        "l.a != 'bad' AND r.b != 'bad'",
        1,
        link_type="link_only",
        n_largest=1,
    )
    b3_multi_key = training.compute_splink_n_largest_blocks(
        con, ["ml4_a", "ml4_b", "ml4_c"], "l.a = r.a AND l.b = r.b", "1=1", 2, link_type="link_only", n_largest=1
    )
    b2_link = training.compute_splink_n_largest_blocks(
        con, ["ba_u", "ba_r"], "l.fn = r.fn", "l.a = 'X' AND r.b = 'P'", 1, link_type="link_only"
    )
    b2_ld = training.compute_splink_n_largest_blocks(
        con, ["ba_u", "ba_r"], "l.fn = r.fn", "1=1", 1, link_type="link_and_dedupe"
    )
    b1_lim = training.compute_splink_n_largest_blocks(
        con, "ba_u", "l.fn = r.fn", "1=1", 0, link_type="dedupe_only", n_largest=1
    )
    b_empty = training.compute_splink_n_largest_blocks(con, "ba_u", "l.fn = r.fn", "1=0", 1)

    assert b4 == [("K - t1", 6)]
    assert b3_multi_key == [("K - K", 2)]
    assert b2_link == [("Alice", 3)]
    assert b2_ld[0] == ("Alice", 3)
    assert len(b1_lim) == 1
    assert b_empty == []


def test_em_probabilities_fixed_and_simplex_boundaries() -> None:
    """Kill probabilities.py mutants across _clamp, _parse_fixed_values, _validate_fixed_levels, and _waterfill_simplex."""
    from fused_engine.splink_layer.em import probabilities as em_prob

    eps = em_prob.PROB_EPSILON
    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite float"):
            em_prob._clamp(bad)
    assert em_prob._clamp(0.0) == eps
    assert em_prob._clamp(1.0) == pytest.approx(1.0 - eps, abs=1e-15)
    assert em_prob._clamp(0.5) == 0.5

    lv_exact = cl.ExactMatch("fn").get_comparison("duckdb").comparison_levels[1]
    assert em_prob._raw_level_prob(lv_exact, "u_probability") == pytest.approx(float(lv_exact.u_probability or 0.0))

    assert (
        em_prob._parse_fixed_values([SimpleNamespace(_m_probability=1.0, _fix_m_probability=True)], 1, "c")[0][1] == 1.0
    )
    assert (
        em_prob._parse_fixed_values([SimpleNamespace(_m_probability=eps, _fix_m_probability=True)], 2, "c")[0][1] == eps
    )
    assert em_prob._parse_fixed_values([SimpleNamespace(_m_probability=1.0 - eps, _fix_m_probability=True)], 2, "c")[0][
        1
    ] == pytest.approx(1.0 - eps, abs=1e-15)

    _, _, mass_ok = em_prob._validate_fixed_levels(
        [SimpleNamespace(_m_probability=1.0 + 5e-10, _fix_m_probability=True)], "c"
    )
    assert mass_ok == pytest.approx(1.0, abs=1e-8)
    _, _, mass_tight = em_prob._validate_fixed_levels(
        [
            SimpleNamespace(_m_probability=1.0 - 2 * eps, _fix_m_probability=True),
            SimpleNamespace(_m_probability=eps),
            SimpleNamespace(_m_probability=eps),
        ],
        "c",
    )
    assert mass_tight == pytest.approx(1.0 - 2 * eps, abs=1e-15)
    with pytest.raises(ValueError, match="insufficient residual mass"):
        em_prob._validate_fixed_levels(
            [
                SimpleNamespace(_m_probability=1.0 - 2 * eps + 1e-8, _fix_m_probability=True),
                SimpleNamespace(_m_probability=eps),
                SimpleNamespace(_m_probability=eps),
            ],
            "c",
        )

    assert em_prob._waterfill_simplex([0.0, 0.0], 0.4, 0.1) == pytest.approx([0.2, 0.2])
    assert em_prob._waterfill_simplex([0.1, 0.9], 1.0, 0.1) == pytest.approx([0.1, 0.9])
    assert em_prob._any_prob_out_of_bounds([eps, 1.0 - eps]) is False
    assert em_prob._needs_simplex_project([0.5, 0.5 + 1e-13], 1.0, all_finite=True) is False
    assert em_prob._needs_simplex_project([0.5, 0.5 + 1e-11], 1.0, all_finite=True) is True

    em_prob._project_level_probs([], "m_probability", 1.0)
    none_targets: list[dict[str, Any]] = [{"m_probability": None}]
    em_prob._project_level_probs(none_targets, "m_probability", 1.0)
    assert none_targets[0]["m_probability"] is None
    part_targets: list[dict[str, Any]] = [{"m_probability": 0.5}, {"m_probability": None}]
    em_prob._project_level_probs(part_targets, "m_probability", 1.0)
    assert [t["m_probability"] for t in part_targets] == pytest.approx([1.0 - eps, eps], abs=1e-12)


def test_em_probabilities_clamping_subfloor_and_reconcile(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill probabilities.py mutants across _clamp_comparison_levels, _clamp_subfloor_levels, stabilize_em_subfloor, and reconcile."""
    import splink

    from fused_engine.splink_layer.em import probabilities as em_prob

    eps = em_prob.PROB_EPSILON
    u_comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" = "fn_r"', "u_probability": 0.2, "fix_u_probability": True, "m_probability": 0.8},
            {"sql_condition": 'levenshtein("fn_l", "fn_r") <= 1', "u_probability": 0.1, "m_probability": 0.1},
            {"sql_condition": "ELSE", "u_probability": 0.3, "m_probability": 0.1},
        ],
    }
    clamped_u = em_prob._clamp_comparison_levels(u_comp)
    assert clamped_u["comparison_levels"][0]["u_probability"] == pytest.approx(0.2)
    assert sum(lv["u_probability"] for lv in clamped_u["comparison_levels"]) == pytest.approx(1.0, abs=1e-12)
    assert em_prob._clamp_comparison_levels({"output_column_name": "x", "comparison_levels": None}) == {
        "output_column_name": "x",
        "comparison_levels": None,
    }
    sub_exact = {
        "output_column_name": "x",
        "comparison_levels": [
            {"sql_condition": "a", "m_probability": eps},
            {"sql_condition": "b", "m_probability": 1.0 - eps},
        ],
    }
    assert em_prob._clamp_subfloor_levels(sub_exact) == sub_exact

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE prob_t (unique_id INT, fn VARCHAR); INSERT INTO prob_t VALUES (1, 'A'), (2, 'B');")
    lnk = predict.create_splink_linker(
        con, "prob_t", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    assert em_prob.stabilize_em_subfloor(lnk) == (lnk, {}, False)
    assert em_prob.reconcile_em_session_medians(lnk, {}) is lnk
    lnk._settings_obj.comparisons[0]._comparison_levels_excluding_null[0].m_probability = 0.95
    unchanged = em_prob.reconcile_em_session_medians(lnk, {("fn", 0, "m"): [0.95]})
    assert unchanged is lnk
    assert ("fn", 0, "m") in _compat.get_carried_em_samples(unchanged)

    # Subfloor stabilize clone path
    sc_sub = splink.SettingsCreator.from_path_or_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [
                {
                    "output_column_name": "fn",
                    "comparison_levels": [
                        {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 1e-8, "u_probability": 0.1},
                        {"sql_condition": "ELSE", "m_probability": 1.0 - 1e-8, "u_probability": 0.9},
                    ],
                }
            ],
        }
    )
    lnk_sub = splink.Linker(
        splink.DuckDBAPI(connection=con).register(con.table("prob_t"), table_name="prob_sub_r"),
        settings=sc_sub,
        validate_settings=False,
    )
    lnk_sub._settings_obj.comparisons[0]._comparison_levels_excluding_null[0]._trained_m_probabilities = [
        {"probability": 1e-8}
    ]
    stab_lnk, stab_samples, did_stab = em_prob.stabilize_em_subfloor(lnk_sub)
    assert did_stab is True
    assert stab_lnk is not lnk_sub
    assert ("fn", 0, "m") in stab_samples


def test_em_estimation_probe_errors_fallbacks_and_shrinkage(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill estimation.py mutants across probe_em_rule_pair_count, EM exceptions, _chk_lbls, fallback counts, and shrinkage."""
    from fused_engine.splink_layer.em import estimation as em_est

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE est_a (unique_id INT, fn VARCHAR); INSERT INTO est_a VALUES (1, 'Ada'), (2, 'Ada'), (3, 'Bob'); "
        "CREATE TABLE est_b (unique_id INT, fn VARCHAR); INSERT INTO est_b VALUES (10, 'Ada'), (20, 'Carol'); "
        "CREATE TABLE est_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, queue_source VARCHAR); "
        "INSERT INTO est_lbl VALUES (1, 2, 0.5, 'random'), (1, 3, 0.4, 'random'), (2, 3, 1.0, ' Bridge '); "
        "CREATE TABLE est_low (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO est_low VALUES (1, 3, 0.49), (2, 3, 1.1); "
        "CREATE TABLE est_empty (unique_id_l INT, unique_id_r INT);"
    )
    lnk1 = predict.create_splink_linker(
        con, "est_a", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lnk2 = predict.create_splink_linker(
        con,
        {"a": "est_a", "b": "est_b"},
        {"link_type": "link_only", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )

    assert (
        training.probe_em_rule_pair_count(SimpleNamespace(_db_api=None, _input_tables_dict={}), "l.fn = r.fn", 0.1)
        is None
    )
    assert training.probe_em_rule_pair_count(lnk2, "l.fn = r.fn", 0.5) == pytest.approx(2.0)
    assert training.probe_em_rule_pair_count(lnk1, "l.unique_id = -999 AND r.unique_id = -998", 0.1) == pytest.approx(
        0.0
    )
    assert training.probe_em_rule_pair_count(lnk1, "l.nonexistent_col = r.nonexistent_col", 0.1) is None

    import splink.blocking_analysis as ba

    monkeypatch.setattr(
        ba,
        "count_comparisons_from_blocking_rules",
        lambda *_a, **_k: [{"cumulative_comparison_count": 5.0, "total_possible_comparison_count": 3.0}],
    )
    assert training.probe_em_rule_pair_count(lnk1, "l.fn = r.fn", 0.25) == pytest.approx(3.0)
    monkeypatch.undo()

    training.estimate_u_using_random_sampling(lnk1, max_pairs=0, min_count_per_level=1, num_chunks=2, seed=7)
    with pytest.raises(ValueError, match="blocking_rule or training_rule"):
        training.estimate_parameters_using_expectation_maximisation(lnk1)
    _, lnk_tr = training.estimate_parameters_using_expectation_maximisation(lnk1, training_rule="l.fn = r.fn")
    assert lnk_tr is lnk1

    _compat.set_carried_em_samples(lnk1, {("fn", 0, "m"): [0.8]})
    with pytest.raises(ValueError, match="EM training failed"):
        training.estimate_parameters_using_expectation_maximisation(lnk1, "l.unique_id = -999 AND r.unique_id = -998")
    assert _compat.get_carried_em_samples(lnk1) == {("fn", 0, "m"): [0.8]}

    monkeypatch.setattr(
        lnk1.training,
        "estimate_parameters_using_expectation_maximisation",
        lambda *_a, **_k: (_ for _ in ()).throw(
            _compat.SplinkException(
                "missing __splink__agreement_pattern_counts and count(*) as agreement_pattern_count"
            )
        ),
    )
    assert training.estimate_parameters_using_expectation_maximisation(lnk1, "l.fn = r.fn")[0] is None
    monkeypatch.setattr(
        lnk1.training,
        "estimate_parameters_using_expectation_maximisation",
        lambda *_a, **_k: (_ for _ in ()).throw(_compat.SplinkException("other splink error")),
    )
    with pytest.raises(ValueError, match="Splink training exception"):
        training.estimate_parameters_using_expectation_maximisation(lnk1, "l.fn = r.fn")
    monkeypatch.undo()

    for bad_lbl, pat in (
        ("", "must be provided"),
        ("no_such_lbl", "Failed to query"),
        ("est_empty", "0 records"),
        ("est_low", "clerical_match_score >= 0.5"),
    ):
        with pytest.raises(ValueError, match=pat):
            training.estimate_m_from_pairwise_labels(lnk1, bad_lbl)
    with pytest.raises(ValueError, match="active DuckDB connection"):
        training.estimate_m_from_pairwise_labels(
            cast("Any", SimpleNamespace(_db_api=None, _settings_obj=None)), "est_lbl"
        )
    for bad_a in (-1.0, float("nan"), True):
        with pytest.raises(ValueError, match="alpha_0"):
            training.estimate_m_from_pairwise_labels(lnk1, "est_lbl", alpha_0=bad_a)

    lnk_m = predict.create_splink_linker(
        con, "est_a", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lnk_s05 = training.estimate_m_from_pairwise_labels(lnk_m, "est_lbl", alpha_0=20.0)
    assert float(lnk_s05._settings_obj.comparisons[0].comparison_levels[1].m_probability or 0.0) == pytest.approx(
        (1.0 + 20.0 * 0.95) / 21.0, abs=1e-6
    )

    assert em_est._comp_cv_case_sql({"comparison_levels": None}, []) is None
    assert (
        em_est._comp_cv_case_sql(
            {"comparison_levels": ["skip", {"sql_condition": "ELSE", "is_null_level": True}, {"sql_condition": ""}]}, []
        )
        is None
    )
    assert em_est._shrink_comparison_m_dict(
        {"comparison_levels": None}, [], [], has_mu=True, level_counts={}, comp_counts={}, pos_cnt=1, alpha_0=1.0
    ) == {"comparison_levels": None}
    assert em_est._shrink_level_m(1.0, 0.0, 0.3, 10.0) == pytest.approx(0.3)
    bad_fb = em_est._fallback_nonnull_counts_from_labels(con, lnk1, "missing_tbl", [], [])
    assert bad_fb == (False, {}, {})


def test_em_build_oof_scored_labels_table_full_and_edge_cases(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill estimation.py mutants in _score_label_fold, _oof_partition_labels, _run_oof_fold, and build_oof_scored_labels_table."""
    from fused_engine.splink_layer.em import estimation as em_est

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE oof_src (person_id INT, origin VARCHAR, fn VARCHAR); "
        "INSERT INTO oof_src VALUES "
        "(1, 'a', 'Alice'), (2, 'a', 'Alice'), (3, 'b', 'Alice'), (4, 'a', 'Bob'), (5, 'b', 'Bob'), (6, 'b', 'Carol'); "
        "CREATE TABLE oof_lbl (person_id_l INT, origin_l VARCHAR, person_id_r INT, origin_r VARCHAR, clerical_match_score DOUBLE, queue_source VARCHAR); "
        "INSERT INTO oof_lbl VALUES "
        "(1, 'a', 2, 'a', 1.0, 'random'), (1, 'a', 3, 'b', 1.0, 'random'), (4, 'a', 5, 'b', 1.0, 'random'), "
        "(1, 'a', 4, 'a', 0.0, 'random'), (2, 'a', 6, 'b', 0.0, 'random'), (3, 'b', 5, 'b', 0.0, 'random'), "
        "(1, 'a', 6, 'b', CAST('nan' AS DOUBLE), 'random'), (2, 'a', 5, 'b', 1.5, 'random'); "
        "CREATE TABLE oof_noscore (person_id_l INT, person_id_r INT); INSERT INTO oof_noscore VALUES (1, 2), (2, 3); "
        "CREATE TABLE oof_one (person_id_l INT, person_id_r INT, clerical_match_score DOUBLE); INSERT INTO oof_one VALUES (1, 2, 1.0); "
        "CREATE TABLE oof_one_pos (person_id_l INT, origin_l VARCHAR, person_id_r INT, origin_r VARCHAR, clerical_match_score DOUBLE); "
        "INSERT INTO oof_one_pos VALUES (1, 'a', 2, 'a', 1.0), (1, 'a', 4, 'a', 0.0), (2, 'a', 6, 'b', 0.0), (3, 'b', 5, 'b', 0.0);"
    )
    cfg = {
        "link_type": "link_and_dedupe",
        "unique_id_column_name": "person_id",
        "source_dataset_column_name": "origin",
        "probability_two_random_records_match": 0.2,
        "comparisons": [cl.ExactMatch("fn")],
    }
    lnk = predict.create_splink_linker(con, "oof_src", cfg, validate_settings=False)
    lnk_prior = predict.create_splink_linker(
        con,
        "oof_src",
        {
            "link_type": "link_and_dedupe",
            "unique_id_column_name": "person_id",
            "source_dataset_column_name": "origin",
            "probability_two_random_records_match": 0.2,
            "comparisons": [],
        },
        validate_settings=False,
    )

    res = em_est.build_oof_scored_labels_table(lnk, "oof_lbl", alpha_0=20.0, n_folds=3)
    assert res is not None
    out_con, oof_tbl = res
    assert out_con is con
    oof_rows = con.execute(
        f"SELECT clerical_match_score, match_weight, found_by_blocking_rules FROM {oof_tbl}"
    ).fetchall()
    assert len(oof_rows) == 6
    assert sum(1 for r in oof_rows if r[0] == 1.0 and r[1] > 0.0) == 3
    assert sum(1 for r in oof_rows if r[0] == 0.0 and r[1] < 0.0) == 3
    con.execute(f"DROP TABLE IF EXISTS {oof_tbl}")

    res_pr = em_est.build_oof_scored_labels_table(lnk_prior, "oof_one_pos", n_folds=2)
    assert res_pr is not None
    pr_rows = con.execute(f"SELECT clerical_match_score, match_weight FROM {res_pr[1]}").fetchall()
    assert len(pr_rows) == 4
    assert all(r[1] == pytest.approx(-2.0) for r in pr_rows)
    con.execute(f"DROP TABLE IF EXISTS {res_pr[1]}")

    assert em_est.build_oof_scored_labels_table(lnk, "oof_noscore") is None
    assert em_est.build_oof_scored_labels_table(lnk, "oof_one") is None

    monkeypatch.setattr(em_est, "_run_oof_fold", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("oof boom")))
    assert em_est.build_oof_scored_labels_table(lnk, "oof_lbl", n_folds=2) is None
    monkeypatch.undo()

    leaked_oof = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_oof_%' OR table_name LIKE '__splink__%'"
        ).fetchall()
        if r[0] not in _compat.splink_table_names(lnk) and r[0] not in _compat.splink_table_names(lnk_prior)
    ]
    assert leaked_oof == []


def test_em_prior_uid_resolution_targets_denom_and_cleanup(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill remaining prior.py mutants in UID resolution, _count_target_rows, _prior_candidate_denom, targets, probe, and cleanup."""
    import splink

    from fused_engine.splink_layer.em import prior as em_prior

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE p_row (__row INT, fn VARCHAR); INSERT INTO p_row VALUES (1, 'A'), (2, 'A'); "
        "CREATE TABLE p_nonid (fn VARCHAR, tag VARCHAR); INSERT INTO p_nonid VALUES ('A', 't1'), ('B', 't2'); "
        "CREATE TABLE p_s1 (unique_id INT, custom_src VARCHAR, fn VARCHAR); INSERT INTO p_s1 VALUES (1, 'x', 'Ada'), (2, 'x', 'Bob'); "
        "CREATE TABLE p_s2 (unique_id INT, custom_src VARCHAR, fn VARCHAR); INSERT INTO p_s2 VALUES (3, 'y', 'Ada'); "
        "CREATE TABLE p_sd1 (unique_id INT, source_dataset VARCHAR, fn VARCHAR); INSERT INTO p_sd1 VALUES (1, 'a', 'Ada'); "
        "CREATE TABLE p_sd2 (unique_id INT, source_dataset VARCHAR, fn VARCHAR); INSERT INTO p_sd2 VALUES (2, 'b', 'Ada'); "
        "CREATE TABLE p_part1 (unique_id INT, fn VARCHAR); INSERT INTO p_part1 VALUES (1, 'Ada'); "
        "CREATE TABLE p_part2 (other_id INT, fn VARCHAR); INSERT INTO p_part2 VALUES (2, 'Ada'); "
        "CREATE TABLE p_empty_pr (unique_id INT, fn VARCHAR); "
        "CREATE TABLE p_one_pr (unique_id INT, fn VARCHAR); INSERT INTO p_one_pr VALUES (1, 'Ada');"
    )

    assert em_prior._resolve_prior_uid(con, "p_s1", {"unique_id": "unique_id", "id": "id"}, {}) == "unique_id"
    assert em_prior._resolve_prior_uid(con, "p_row", {"__row": "__row", "fn": "fn"}, {}) == "__row"
    assert (
        em_prior._resolve_prior_uid(
            con, "p_nonid", {"fn": "fn", "tag": "tag"}, {"cfg": {"unique_id_column_name": "tag"}}
        )
        == "tag"
    )

    none_con = cast("Any", SimpleNamespace(execute=lambda _q: SimpleNamespace(fetchone=lambda: None)))
    null_con = cast("Any", SimpleNamespace(execute=lambda _q: SimpleNamespace(fetchone=lambda: (None,))))
    none_rel = SimpleNamespace(aggregate=lambda _e: SimpleNamespace(fetchone=lambda: None))
    null_rel = SimpleNamespace(aggregate=lambda _e: SimpleNamespace(fetchone=lambda: (None,)))
    assert em_prior._count_target_rows(none_con, "t") == 0
    assert em_prior._count_target_rows(null_con, "t") == 0
    assert em_prior._count_target_rows(con, none_rel) == 0
    assert em_prior._count_target_rows(con, null_rel) == 0

    denom = em_prior._prior_candidate_denom([4], "dedupe_only")
    assert denom == 6
    assert type(denom) is int

    uc_c, tgt_c, _ = em_prior._build_prior_targets(
        con,
        "p_s1",
        ["unique_id", "custom_src", "fn"],
        {"unique_id": "unique_id", "custom_src": "custom_src", "fn": "fn"},
        {"cfg": {"source_dataset_column_name": "custom_src"}, "link_type": "link_only"},
        {"a": "p_s1", "b": "p_s2"},
    )
    assert uc_c == "unique_id"
    assert "custom_src" not in tgt_c["a"].columns
    _, tgt_sd, _ = em_prior._build_prior_targets(
        con,
        "p_sd1",
        ["unique_id", "source_dataset", "fn"],
        {"unique_id": "unique_id", "source_dataset": "source_dataset", "fn": "fn"},
        {"link_type": "link_only"},
        {"a": "p_sd1", "b": "p_sd2"},
    )
    assert "source_dataset" not in tgt_sd["a"].columns
    uc_part, _, _ = em_prior._build_prior_targets(
        con,
        "p_part1",
        ["unique_id", "fn"],
        {"unique_id": "unique_id", "fn": "fn"},
        {"link_type": "link_only"},
        {"a": "p_part1", "b": "p_part2"},
    )
    assert uc_part == "__fuse_uid"
    _, only_tgt, _ = em_prior._build_prior_targets(con, "p_empty_pr", ["fn"], {"fn": "fn"}, {}, {"b": "p_s2"})
    assert only_tgt == "p_s2"

    assert em_prior._probe_prior_counts(con, "p_s1", {"a": "p_empty_pr"}) == (2, {}, [2])
    assert em_prior._probe_prior_counts(con, "p_s1", {"a": "p_empty_pr", "b": "p_one_pr"}) == (
        1,
        {"b": "p_one_pr"},
        [1],
    )
    assert em_prior._probe_prior_counts(con, "p_empty_pr", {}) == (0, {}, [])
    assert em_prior._probe_prior_counts(con, "p_one_pr", {}) == (1, {}, [1])

    api = splink.DuckDBAPI(connection=con)
    s_keep = api.register(con.sql("SELECT 1 AS x"), table_name="_prior_keep_me")
    s_drop = api.register(con.sql("SELECT 1 AS x"), table_name="_prior_drop_me")
    fake_lnk = SimpleNamespace(_input_tables_dict={"a": s_keep, "b": s_drop}, _db_api=api, _intermediate_table_cache={})
    em_prior._cleanup_prior_linker(con, None, "_prior_keep_me", None)
    em_prior._cleanup_prior_linker(con, fake_lnk, "_prior_keep_me", None)
    rem = {
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_prior_%'"
        ).fetchall()
    }
    assert rem == {"_prior_keep_me"}
    _compat.drop_sdfs(s_keep, force=True)


def test_em_prior_validation_denom_and_error_fallbacks(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill prior.py mutants in recall validation, single-vs-multi denom, upper clamp, and fallback paths."""
    from fused_engine.splink_layer.em import prior as em_prior

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE p_two_pr (unique_id INT, fn VARCHAR); INSERT INTO p_two_pr VALUES (1, 'Ada'), (2, 'Ada'); "
        "CREATE TABLE p_zero_pr (unique_id INT, fn VARCHAR);"
    )

    with pytest.raises(ValueError, match="record_sample_proportion"):
        training.estimate_probability_two_random_records_match(
            con, "p_two_pr", recall=0.5, record_sample_proportion=0.0
        )

    assert training.estimate_probability_two_random_records_match(
        con, "p_two_pr", "l.fn = r.fn", link_type="link_only"
    ) == pytest.approx(1.0 - 1e-9, abs=1e-12)
    assert training.estimate_probability_two_random_records_match(
        con, "p_two_pr", "l.fn = r.fn", input_tables={"a": "p_two_pr", "b": "p_zero_pr"}, link_type="link_only"
    ) == pytest.approx(1e-9, abs=1e-15)

    monkeypatch.setattr(
        em_prior,
        "create_splink_linker",
        lambda *_a, **_k: SimpleNamespace(
            _settings_obj=SimpleNamespace(as_dict=lambda: {"probability_two_random_records_match": 1.5}),
            training=SimpleNamespace(estimate_probability_two_random_records_match=lambda *_a2, **_k2: None),
            _input_tables_dict={},
            _db_api=SimpleNamespace(_created_tables=set()),
            _intermediate_table_cache={},
        ),
    )
    assert em_prior._run_prior_linker_estimate(con, "p_two_pr", "dedupe_only", "unique_id", [], 1.0, 1.0)[
        1
    ] == pytest.approx(1.0 - 1e-9, abs=1e-15)

    monkeypatch.undo()
    with pytest.raises(_compat.SplinkException, match="missing_col") as binder_exc:
        training.estimate_probability_two_random_records_match(con, "p_two_pr", "l.missing_col = r.missing_col")
    assert isinstance(binder_exc.value.__cause__, duckdb.BinderException)

    for bug_exc in (TypeError("bad arg type"), ValueError("unrelated value error"), KeyError("missing")):
        monkeypatch.setattr(
            em_prior, "_run_prior_linker_estimate", lambda *_a, _e=bug_exc, **_k: (_ for _ in ()).throw(_e)
        )
        with pytest.raises(type(bug_exc)):
            training.estimate_probability_two_random_records_match(con, "p_two_pr", "l.fn = r.fn")

    for deg_exc in (ZeroDivisionError("zero pairs"), IndexError("empty records")):
        monkeypatch.setattr(
            em_prior, "_run_prior_linker_estimate", lambda *_a, _e=deg_exc, **_k: (_ for _ in ()).throw(_e)
        )
        assert training.estimate_probability_two_random_records_match(con, "p_two_pr", "l.fn = r.fn") == pytest.approx(
            0.0001
        )

    rule_obj = SimpleNamespace(sql_condition="1 = 0")
    monkeypatch.setattr(em_prior, "_resolve_prior_rules", lambda *_a, **_k: [rule_obj])
    assert training.estimate_probability_two_random_records_match(con, "p_two_pr", "l.fn = r.fn") == pytest.approx(
        1e-9, abs=1e-15
    )


def test_em_probabilities_direct_kw_fixed_and_subfloor_boundaries(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Kill remaining probabilities.py mutants in key lookup, kwargs, fixed limits, waterfill, and clamping."""
    from fused_engine.splink_layer.em import probabilities as em_prob

    eps = em_prob.PROB_EPSILON
    lv_exact = cl.ExactMatch("fn").get_comparison("duckdb").comparison_levels[1]
    dyn_key = "m_" + "".join(["prob", "ability"])
    assert em_prob._raw_level_prob(lv_exact, dyn_key) == pytest.approx(0.95)

    assert em_prob._parse_fixed_values(fixed_lvs=[], total_levels=2, cname="c") == []
    assert em_prob._validate_fixed_levels(nn=[], cname="c") == ([], [], 0.0)
    assert em_prob._needs_simplex_project([0.5, 0.5], 1.0, all_finite=True) is False
    em_prob._project_level_probs(targets=[], key="m_probability", total_mass=1.0)

    with pytest.raises(ValueError, match="Fixed m probabilities"):
        em_prob._parse_fixed_values([SimpleNamespace(_m_probability=1.0 - eps + 1e-8)], 2, "c")
    assert em_prob._parse_fixed_values([SimpleNamespace(_m_probability=1.0 - eps)], 3, "c")[0][1] == pytest.approx(
        1.0 - eps
    )
    with pytest.raises(ValueError, match="Fixed m probabilities"):
        em_prob._parse_fixed_values([SimpleNamespace(_m_probability=1.0 + 2e-9)], 1, "c")

    with pytest.raises(ValueError, match=r"exceeding 1\.0"):
        em_prob._validate_fixed_levels(
            [
                SimpleNamespace(_m_probability=0.5, _fix_m_probability=True),
                SimpleNamespace(_m_probability=0.5 + 2e-9, _fix_m_probability=True),
                SimpleNamespace(_m_probability=0.1),
            ],
            "c",
        )
    assert em_prob._validate_fixed_levels(
        [
            SimpleNamespace(_m_probability=0.5, _fix_m_probability=True),
            SimpleNamespace(_m_probability=0.5 - 1e-12, _fix_m_probability=True),
        ],
        "c",
    )[2] == pytest.approx(1.0, abs=1e-11)

    assert em_prob._project_bounded_simplex([0.5, -1.0], 1.0, floor=0.1) == pytest.approx([0.9, 0.1])
    assert em_prob._project_bounded_simplex([0.5, float("nan")], 1.0, floor=0.1) == pytest.approx([0.9, 0.1])
    assert em_prob._project_bounded_simplex([1e-300, 3e-300], 1e-30, floor=0.0) == pytest.approx([0.25e-30, 0.75e-30])
    assert em_prob._any_prob_out_of_bounds([1.0 - 0.5 * eps]) is True
    assert em_prob._any_prob_out_of_bounds([1.0]) is True
    assert em_prob._needs_simplex_project([0.5, 0.5 - 1e-13], 1.0, all_finite=True) is False

    u_int_lvs: list[dict[str, Any]] = [{"u_probability": 1, "fix_u_probability": True}]
    em_prob._clamp_u_levels(u_int_lvs, "c")
    assert type(u_int_lvs[0]["u_probability"]) is float

    m_lt_half = {
        "output_column_name": "m_half",
        "comparison_levels": [
            {"sql_condition": "a", "m_probability": 0.3, "fix_m_probability": True, "u_probability": 0.5},
            {"sql_condition": "b", "m_probability": 0.1, "u_probability": 0.25},
            {"sql_condition": "c", "m_probability": 0.1, "u_probability": 0.25},
        ],
    }
    clamped_half = em_prob._clamp_comparison_levels(m_lt_half)
    assert sum(lv["m_probability"] for lv in clamped_half["comparison_levels"][1:]) == pytest.approx(0.7, abs=1e-12)

    sub_ok = {
        "output_column_name": "x",
        "comparison_levels": [
            {"sql_condition": "a", "m_probability": eps},
            {"sql_condition": "b", "m_probability": 0.5},
        ],
    }
    assert em_prob._clamp_subfloor_levels(sub_ok) == sub_ok

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE prob_valid (unique_id INT, fn VARCHAR); INSERT INTO prob_valid VALUES (1, 'A'), (2, 'B');"
    )
    lnk_ok = predict.create_splink_linker(
        con, "prob_valid", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lnk_ok = em_prob.clamp_linker_probabilities(lnk_ok)
    assert em_prob.clamp_linker_probabilities(lnk_ok) is lnk_ok


def test_em_blocking_analysis_register_where_and_asymmetric_sql(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Kill blocking_analysis.py mutants in _register_ba_sdfs, cleanup, _format_table_where, _combine_side_wheres, and _multi_link_asymmetric_sql."""
    import splink

    from fused_engine.splink_layer.em import blocking_analysis as em_ba

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ba_cfg (fn VARCHAR, my_uid INT); INSERT INTO ba_cfg VALUES ('Ada', 1), ('Ada', 2); "
        "CREATE TABLE ba_other (other_id INT, fn VARCHAR); INSERT INTO ba_other VALUES (10, 'Ada'); "
        "CREATE TABLE ba_case (z_col INT, Unique_ID INT, a_col INT, fn VARCHAR); INSERT INTO ba_case VALUES (1, 1, 1, 'Ada'); "
        "CREATE TABLE ba_aaa (aaa INT, fn VARCHAR); INSERT INTO ba_aaa VALUES (1, 'Ada'); "
        "CREATE TABLE ba_c3 (unique_id INT, fn VARCHAR); INSERT INTO ba_c3 VALUES (20, 'Ada');"
    )
    api = splink.DuckDBAPI(connection=con)
    s1, u1 = em_ba._register_ba_sdfs(con, api, ["ba_cfg"], {"cfg": {"unique_id_column_name": "my_uid"}})
    s2, u2 = em_ba._register_ba_sdfs(
        con, api, ["ba_cfg"], {"unique_id_col": "my_uid", "cfg": {"unique_id_column_name": "fn"}}
    )
    s3, u3 = em_ba._register_ba_sdfs(con, api, ["ba_cfg", "ba_other"], {"cfg": {"unique_id_column_name": "my_uid"}})
    s4, u4 = em_ba._register_ba_sdfs(con, api, ["ba_case"], {"unique_id_col": "unique_" + "id"})
    s5, u5 = em_ba._register_ba_sdfs(con, api, ["ba_aaa"], {"unique_id_col": "aaa"})
    _compat.drop_sdfs(*s1, *s2, *s3, *s4, *s5, force=True)
    assert (u1, u2, len(s3), u3, u4, u5) == ("my_uid", "my_uid", 2, "__fuse_uid", "Unique_ID", "aaa")

    res3 = training.count_splink_comparisons_from_blocking_rules(
        con, ["ba_cfg", "ba_other", "ba_c3"], ["l.fn = r.fn"], link_type="link_only"
    )
    assert len(res3) == 1
    leaked_ba = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_ba_%'"
        ).fetchall()
    ]
    assert leaked_ba == []

    cols = {"a", "b"}
    assert em_ba._format_table_where("a_l = 'X' AND b_r = 'Y'", cols, allowed_sides=frozenset({"l"})) == "a = 'X'"
    assert em_ba._format_table_where("a_l = 'X' AND b_r = 'Y'", cols, allowed_sides=frozenset({"r"})) == "b = 'Y'"
    assert em_ba._format_table_where("l.a = 'X' AND r.b = 'Y'", cols) == "a = 'X' AND b = 'Y'"
    assert em_ba._format_table_where("l.a = 'X' AND r.b = 'Y'", cols, multi=True) == "a = 'X'"
    assert em_ba._format_table_where("l.a = 'X' AND r.b = 'Y'", cols, t_idx=-1, multi=True) == "a = 'X' AND b = 'Y'"
    assert em_ba._combine_side_wheres("l.a = 'X' AND r.b = 'Y'", cols, frozenset()) == "1=1"
    assert em_ba._combine_side_wheres("0 = l.a AND 0 = r.b", cols, frozenset({"l", "r"})) == "((0 = a) OR (0 = b))"

    sql = em_ba._multi_link_asymmetric_sql(
        [
            ("t0", "SELECT * FROM t0", "SELECT * FROM t0", "SELECT * FROM t0"),
            ("t1", "SELECT * FROM t1", "SELECT * FROM t1", "SELECT * FROM t1"),
            ("t2", "SELECT * FROM t2", "SELECT * FROM t2", "SELECT * FROM t2"),
        ],
        [("a", "b")],
        [],
        ["a", "b"],
        5,
    )
    l_part = sql.split("l_side AS (")[1].split("), r_side AS (")[0]
    r_part = sql.split("r_side AS (")[1].split("), b_side AS (")[0]
    b_part = sql.split("b_side AS (")[1].split("), pairs AS (")[0]
    assert "SELECT 2 AS src_idx" not in l_part
    assert "SELECT 0 AS src_idx" not in r_part
    assert "SELECT 1 AS src_idx" in b_part
    assert "SELECT 0 AS src_idx" not in b_part
    assert "SELECT 2 AS src_idx" not in b_part


def test_em_blocking_analysis_multilink_wr_flip_and_counts(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill remaining blocking_analysis.py mutants in asymmetric key order, wb, n_largest default, 2-link routing, and 1+1."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ml_z0 (unique_id INT, z VARCHAR, a VARCHAR, tag VARCHAR); "
        "INSERT INTO ml_z0 VALUES (1, 'K', 'nope', 'ok'); "
        "CREATE TABLE ml_z1 (unique_id INT, z VARCHAR, a VARCHAR, tag VARCHAR); "
        "INSERT INTO ml_z1 VALUES (10, 'K', 'K', 'ok'), (11, 'K', 'K', 'bad'); "
        "CREATE TABLE ml_z2 (unique_id INT, z VARCHAR, a VARCHAR, tag VARCHAR); "
        "INSERT INTO ml_z2 VALUES (20, 'nope', 'K', 'ok'); "
        "CREATE TABLE ba_11 (unique_id INT, fn VARCHAR); "
        "INSERT INTO ba_11 VALUES "
        + ", ".join(f"({2 * i}, 'K{i}'), ({2 * i + 1}, 'K{i}')" for i in range(11))
        + "; CREATE TABLE ba_s0 (unique_id INT, fn VARCHAR, side_col VARCHAR); "
        "INSERT INTO ba_s0 VALUES (1, 'Alice', 'L'), (2, 'Alice', 'R'), (3, 'Alice', 'R'); "
        "CREATE TABLE ba_s1 (unique_id INT, fn VARCHAR, side_col VARCHAR); "
        "INSERT INTO ba_s1 VALUES (10, 'Alice', 'R'), (11, 'Alice', 'L'), (12, 'Alice', 'L');"
    )

    res_wb = training.compute_splink_n_largest_blocks(
        con, ["ml_z0", "ml_z1", "ml_z2"], "l.z = r.a", "l.z != 'bad' AND r.tag != 'bad'", 1, link_type="link_only"
    )
    assert res_wb == [("K", 4)]
    res_wb_lt = training.compute_splink_n_largest_blocks(
        con, ["ml_z0", "ml_z1", "ml_z2"], "l.z = r.a", "l.a != 'bad' AND r.tag != 'bad'", 1, link_type="link_only"
    )
    assert res_wb_lt == [("K", 4)]

    res_10 = training.compute_splink_n_largest_blocks(con, "ba_11", "l.fn = r.fn", "1=1", 1)
    assert len(res_10) == 10

    res_ld3 = training.compute_splink_n_largest_blocks(
        con, ["ml_z0", "ml_z1", "ml_z2"], "l.z = r.z", "1=1", 1, link_type="link_and_dedupe"
    )
    assert res_ld3 == [("K", 3), ("nope", 1)]

    res_l1 = training.compute_splink_n_largest_blocks(con, ["ba_s0"], "l.fn = r.fn", "1=1", 1, link_type="link_only")
    assert res_l1 == [("Alice", 3)]

    res_2side = training.compute_splink_n_largest_blocks(
        con, ["ba_s0", "ba_s1"], "l.fn = r.fn", "l.side_col = 'L' AND r.side_col = 'R'", 1, link_type="link_only"
    )
    assert res_2side == [("Alice", 2)]


def test_em_estimation_probe_and_chk_lbls_direct(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill estimation.py mutants in probe_em_rule_pair_count, estimate_u defaults, _run_em_branch, and _chk_lbls."""
    import splink.blocking_analysis as ba

    from fused_engine.splink_layer.em import estimation as em_est

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE est_p1 (unique_id INT, origin VARCHAR, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO est_p1 VALUES (1, 'a', 'Ada', 'Lovelace'), (2, 'a', 'Ada', 'Byron'); "
        "CREATE TABLE est_p2 (unique_id INT, origin VARCHAR, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO est_p2 VALUES (10, 'b', 'Ada', 'King'); "
        "CREATE TABLE est_u_l (unique_id_l INT, unique_id_r INT, source_dataset_l VARCHAR, source_dataset_r VARCHAR); "
        "INSERT INTO est_u_l VALUES (1, 2, 'a', 'b'); "
        "CREATE TABLE est_part_ul (person_id_l INT, unique_id_l INT, unique_id_r INT, origin_l VARCHAR, origin_r VARCHAR); "
        "INSERT INTO est_part_ul VALUES (1, 1, 2, 'a', 'b'); "
        "CREATE TABLE est_part_ur (person_id_r INT, unique_id_l INT, unique_id_r INT, origin_l VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR); "
        "INSERT INTO est_part_ur VALUES (2, 1, 2, 'a', 'a', 'b'); "
        "CREATE TABLE est_part_ol (person_id_l INT, person_id_r INT, origin_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR); "
        "INSERT INTO est_part_ol VALUES (1, 2, 'b', 'a', 'b'); "
        "CREATE TABLE est_part_or (unique_id_l INT, origin_l VARCHAR, origin_r VARCHAR); "
        "INSERT INTO est_part_or VALUES (1, 'a', 'b'); "
        "CREATE TABLE est_src_r (person_id_l INT, person_id_r INT, source_dataset_r VARCHAR); "
        "INSERT INTO est_src_r VALUES (1, 2, 'b');"
    )
    lnk1 = predict.create_splink_linker(
        con, "est_p1", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lnk2 = predict.create_splink_linker(
        con,
        {"a": "est_p1", "b": "est_p2"},
        {"link_type": "link_only", "source_dataset_column_name": "origin", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )
    assert training.probe_em_rule_pair_count(lnk1, "l.fn = r.fn OR l.sn = r.sn", 1.0) == pytest.approx(1.0)
    assert training.probe_em_rule_pair_count(lnk2, "l.fn = r.fn", 1.0) == pytest.approx(2.0)

    seen_props: list[float] = []
    mock_rows: list[dict[str, Any]] = []

    def _mock_count(*_a: Any, **k: Any) -> list[dict[str, Any]]:
        seen_props.append(float(k["record_sample_proportion"]))
        return mock_rows

    monkeypatch.setattr(ba, "count_comparisons_from_blocking_rules", _mock_count)
    mock_rows = [{"cumulative_comparison_count": 0.0, "total_possible_comparison_count": 1.0}]
    assert training.probe_em_rule_pair_count(lnk1, "l.fn = r.fn", 0.25) == pytest.approx(0.0)
    assert seen_props == [0.25, 1.0]
    seen_props.clear()
    assert training.probe_em_rule_pair_count(lnk1, "l.fn = r.fn", 1.0) == pytest.approx(0.0)
    assert seen_props == [1.0]
    for ret_rows, exp_val, exp_calls in (
        (
            [
                {"cumulative_comparison_count": 1.0, "total_possible_comparison_count": 10.0},
                {"cumulative_comparison_count": 4.0, "total_possible_comparison_count": 10.0},
            ],
            4.0,
            1,
        ),
        ([{"cumulative_comparison_count": None, "total_possible_comparison_count": None}], 0.0, 1),
        ([{"cumulative_comparison_count": 0.5, "total_possible_comparison_count": 10.0}], 0.5, 1),
        ([{"cumulative_comparison_count": 0.0, "total_possible_comparison_count": -1.0}], 0.0, 1),
        ([{"cumulative_comparison_count": -1.0, "total_possible_comparison_count": 10.0}], 0.0, 2),
        ([{"cumulative_comparison_count": 2.0, "total_possible_comparison_count": 0.5}], 0.5, 1),
        ([{"cumulative_comparison_count": 2.0, "total_possible_comparison_count": 0.0}], 2.0, 1),
        ([{"cumulative_comparison_count": 2.0, "total_possible_comparison_count": -1.0}], 2.0, 1),
    ):
        seen_props.clear()
        mock_rows = ret_rows
        assert training.probe_em_rule_pair_count(lnk1, "l.fn = r.fn", 0.25) == pytest.approx(exp_val)
        assert len(seen_props) == exp_calls
    monkeypatch.undo()

    u_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(lnk1.training, "estimate_u_using_random_sampling", lambda **k: u_calls.append(k))
    em_est.estimate_u_using_random_sampling(lnk1)
    assert u_calls[0] == {"max_pairs": 5_000_000.0, "seed": 42, "min_count_per_level": 10, "num_chunks": 1}
    monkeypatch.undo()

    monkeypatch.setattr(
        lnk1.training,
        "estimate_parameters_using_expectation_maximisation",
        lambda *_a, **_k: (_ for _ in ()).throw(_compat.EMTrainingException("no pairs")),
    )
    with pytest.raises(ValueError, match="l\\.fn = r\\.fn"):
        em_est._run_em_branch(lnk1, SimpleNamespace(sql_condition="l.fn = r.fn"), {})
    with pytest.raises(ValueError, match="l\\.sn = r\\.sn"):
        em_est._run_em_branch(lnk1, SimpleNamespace(sql_condition=None, rule_sql="l.sn = r.sn"), {})
    for partial in ("missing __splink__agreement_pattern_counts", "missing count(*) as agreement_pattern_count"):
        monkeypatch.setattr(
            lnk1.training,
            "estimate_parameters_using_expectation_maximisation",
            lambda *_a, p=partial, **_k: (_ for _ in ()).throw(_compat.SplinkException(p)),
        )
        with pytest.raises(ValueError, match="Splink training exception"):
            em_est._run_em_branch(lnk1, "l.fn = r.fn", {})
    monkeypatch.undo()

    lnk_z = SimpleNamespace(
        _settings_obj=SimpleNamespace(unique_id_column_name="z_id", source_dataset_column_name="aaa_src"),
        _db_api=lnk1._db_api,
    )
    assert em_est._chk_lbls(cast("Any", lnk_z), "est_u_l")[6] is True
    lnk_u = SimpleNamespace(
        _settings_obj=SimpleNamespace(
            unique_id_column_name="unique_" + "id", source_dataset_column_name="source_" + "dataset"
        ),
        _db_api=lnk1._db_api,
    )
    assert em_est._chk_lbls(cast("Any", lnk_u), "est_u_l")[6] is False
    lnk_p = SimpleNamespace(
        _settings_obj=SimpleNamespace(unique_id_column_name="person_id", source_dataset_column_name="origin"),
        _db_api=lnk1._db_api,
    )
    for tbl in ("est_part_ul", "est_part_ur", "est_part_ol", "est_part_or", "est_src_r"):
        assert em_est._chk_lbls(cast("Any", lnk_p), tbl)[6] is False


def test_em_estimation_mu_counts_shrinkage_and_oof_branches(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill estimation.py mutants in _read_mu_nonnull_counts, _comp_cv_case_sql, _fallback, _prepare, _shrink, and OOF."""
    from fused_engine.splink_layer.em import estimation as em_est

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE est_sh (unique_id INT, fn VARCHAR); INSERT INTO est_sh VALUES (1, 'Ada'), (2, 'Ada'); "
        "CREATE TABLE est_sh_lbl (unique_id_l INT, unique_id_r INT); INSERT INTO est_sh_lbl VALUES (1, 2); "
        "CREATE TABLE est_qs_only (unique_id_l INT, unique_id_r INT, queue_source VARCHAR); "
        "INSERT INTO est_qs_only VALUES (1, 2, 'bridge'); "
        "CREATE TABLE est_prep_s (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO est_prep_s VALUES (1, 2, 1.0), (1, 2, 0.0), (1, 2, 0.0); "
        "CREATE TABLE est_prep_q (unique_id_l INT, unique_id_r INT, queue_source VARCHAR); "
        "INSERT INTO est_prep_q VALUES (1, 2, 'manual'), (1, 2, 'bridge'); "
        'CREATE TEMP TABLE "__splink__m_u_counts_prior" (output_column_name VARCHAR, comparison_vector_value INT, m_count DOUBLE); '
        "INSERT INTO \"__splink__m_u_counts_prior\" VALUES ('fn', 1, 999.0); "
        'CREATE TEMP TABLE "__splink__m_u_counts_cur" (output_column_name VARCHAR, comparison_vector_value INT, m_count DOUBLE); '
        "INSERT INTO \"__splink__m_u_counts_cur\" VALUES ('fn', 1, 3.0), ('fn', 0, NULL);"
    )
    lnk = predict.create_splink_linker(
        con, "est_sh", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lnk._db_api._created_tables.update({"__splink__m_u_counts_prior", "__splink__m_u_counts_cur"})
    assert em_est._read_mu_nonnull_counts(con, lnk, {"__splink__m_u_counts_prior"}) == (
        True,
        {("fn", 1): 3.0, ("fn", 0): 0.0},
        {"fn": 3.0},
    )
    lnk._db_api._created_tables.difference_update({"__splink__m_u_counts_prior", "__splink__m_u_counts_cur"})
    con.execute('DROP TABLE "__splink__m_u_counts_prior"; DROP TABLE "__splink__m_u_counts_cur";')

    case_sql = em_est._comp_cv_case_sql(
        {
            "comparison_levels": [
                "skip_me",
                {"is_null_level": True, "sql_condition": "z_l IS NULL"},
                {"sql_condition": "z_l = z_r"},
                {"sql_condition": "ELSE"},
            ]
        },
        [2, 5],
    )
    assert case_sql == "CASE WHEN (z_l IS NULL) THEN -1 WHEN (z_l = z_r) THEN 2 ELSE 5 END"
    assert (
        em_est._comp_cv_case_sql(
            {"comparison_levels": [{"sql_condition": "z_l = z_r"}, {"sql_condition": "ELSE"}]}, [2]
        )
        == "CASE WHEN (z_l = z_r) THEN 2 ELSE 0 END"
    )

    fb = em_est._fallback_nonnull_counts_from_labels(
        con,
        lnk,
        "est_sh_lbl",
        [{"output_column_name": ""}, cast("Any", cl.ExactMatch("fn").get_comparison("duckdb")).as_dict()],
        [[], [1, 0]],
    )
    assert fb == (True, {("fn", 1): 1.0}, {"fn": 1.0})

    assert (
        em_est._prepare_positive_labels_target(
            con, "est_sh_lbl", '"est_sh_lbl"', {"unique_id_l", "unique_id_r"}, '"unique_id_l", "unique_id_r"', 1, False
        )[1]
        is None
    )
    _, pt_s, cnt_s = em_est._prepare_positive_labels_target(
        con,
        "est_prep_s",
        '"est_prep_s"',
        {"unique_id_l", "unique_id_r", "clerical_match_score"},
        '"unique_id_l", "unique_id_r", "clerical_match_score"',
        3,
        True,
    )
    _, pt_q, cnt_q = em_est._prepare_positive_labels_target(
        con,
        "est_prep_q",
        '"est_prep_q"',
        {"unique_id_l", "unique_id_r", "queue_source"},
        '"unique_id_l", "unique_id_r", "queue_source"',
        2,
        False,
    )
    assert (cnt_s, cnt_q) == (1, 1)
    con.execute(f'DROP TABLE IF EXISTS "{pt_s}"; DROP TABLE IF EXISTS "{pt_q}";')

    assert em_est._shrink_level_m(1.0, -2.0, 0.3, 10.0) == pytest.approx(0.3)
    assert em_est._shrink_level_m(3.0, 4.0, 0.3, 0.0) == pytest.approx(0.75)
    assert em_est._shrink_level_m(3.0, 4.0, 0.3, -1.0) == pytest.approx(0.75)
    assert em_est._shrink_level_m(3.0, 4.0, 0.3, 0.5) == pytest.approx(0.7)
    assert em_est._shrink_level_m(2.0, 5.0, 0.4, 10.0) == pytest.approx(6.0 / 15.0)

    comp_3: dict[str, Any] = {
        "output_column_name": "fn",
        "comparison_levels": [
            "skip_me",
            {"sql_condition": "a", "m_probability": 0.8},
            {"sql_condition": "b", "m_probability": 0.15},
            {"sql_condition": "ELSE", "m_probability": None},
        ],
    }
    res_skip = em_est._shrink_comparison_m_dict(
        comp_3,
        [2, 1, 0],
        [0.6, 0.0, None],
        has_mu=True,
        level_counts={("fn", 2): 10.0},
        comp_counts={},
        pos_cnt=5,
        alpha_0=10.0,
    )
    assert comp_3["comparison_levels"][1]["m_probability"] == 0.8
    got_prior = [lv["m_probability"] for lv in res_skip["comparison_levels"][1:]]
    assert got_prior == pytest.approx(
        [0.6 / (0.6 + 2.0 / 3.0), (1.0 / 3.0) / (0.6 + 2.0 / 3.0), (1.0 / 3.0) / (0.6 + 2.0 / 3.0)]
    )
    res_neg = em_est._shrink_comparison_m_dict(
        comp_3,
        [2, 1, 0],
        [0.5, 0.3, 0.2],
        has_mu=False,
        level_counts={},
        comp_counts={"fn": -0.5},
        pos_cnt=5,
        alpha_0=10.0,
    )
    assert [lv["m_probability"] for lv in res_neg["comparison_levels"][1:]] == pytest.approx([0.5, 0.3, 0.2])
    res_nomu = em_est._shrink_comparison_m_dict(
        comp_3,
        [2, 1, 0],
        [0.5, 0.3, 0.2],
        has_mu=False,
        level_counts={},
        comp_counts={"fn": 10.0},
        pos_cnt=10,
        alpha_0=10.0,
    )
    assert [lv["m_probability"] for lv in res_nomu["comparison_levels"][1:]] == pytest.approx(
        [13.0 / 19.5, 4.5 / 19.5, 2.0 / 19.5]
    )

    m_before = float(lnk._settings_obj.comparisons[0].comparison_levels[1].m_probability or 0.0)
    lnk_zero = training.estimate_m_from_pairwise_labels(lnk, "est_qs_only")
    assert float(lnk_zero._settings_obj.comparisons[0].comparison_levels[1].m_probability or 0.0) == pytest.approx(
        m_before
    )


def test_em_estimation_oof_fold_and_identifier_edge_cases(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill remaining estimation.py OOF mutants: no intermediates, origin_l, n_folds=1/2, k_actual=1, and uppercase UID."""
    from fused_engine.splink_layer.em import estimation as em_est

    con = ephemeral_duckdb_con
    con.execute(
        'CREATE TABLE oof_u ("Person_ID" INT, fn VARCHAR); '
        "INSERT INTO oof_u VALUES (1, 'Ada'), (2, 'Ada'), (3, 'Bob'), (4, 'Bob'), (5, 'Cat'), (6, 'Dog'); "
        'CREATE TABLE oof_ul ("Person_ID_l" INT, "Person_ID_r" INT, source_dataset_l VARCHAR, source_dataset_r VARCHAR, clerical_match_score DOUBLE); '
        "INSERT INTO oof_ul VALUES "
        "(1, 2, 's', 's', 1.0), (3, 4, 's', 's', 1.0), (1, 3, 's', 's', 0.0), "
        "(2, 5, 's', 's', 0.0), (4, 6, 's', 's', 0.0), (5, 6, 's', 's', 0.0); "
        "CREATE TABLE oof_one_full (unique_id_l INT, origin_l VARCHAR, unique_id_r INT, origin_r VARCHAR, clerical_match_score DOUBLE); "
        "INSERT INTO oof_one_full VALUES (1, 'a', 2, 'a', 1.0); "
        "CREATE TABLE oof_o_src (unique_id INT, origin VARCHAR, fn VARCHAR); "
        "INSERT INTO oof_o_src VALUES (1, 'a', 'Ada'), (2, 'a', 'Ada');"
    )
    lnk_u = predict.create_splink_linker(
        con,
        "oof_u",
        {"link_type": "dedupe_only", "unique_id_column_name": "Person_ID", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )
    lnk_o = predict.create_splink_linker(
        con,
        "oof_o_src",
        {"link_type": "dedupe_only", "source_dataset_column_name": "origin", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )

    fold_sdf = em_est._score_label_fold(lnk_u, "oof_ul")
    assert "bf_fn" not in fold_sdf.columns
    assert "gamma_fn" not in fold_sdf.columns
    _compat.drop_sdfs(fold_sdf, force=True)

    assert em_est.build_oof_scored_labels_table(lnk_o, "oof_one_full") is None

    res_n1 = em_est.build_oof_scored_labels_table(lnk_u, "oof_ul", n_folds=1)
    assert res_n1 is not None
    rows_n1 = con.execute(f"SELECT match_weight FROM {res_n1[1]}").fetchall()
    con.execute(f"DROP TABLE IF EXISTS {res_n1[1]}")
    assert len(rows_n1) == 6

    res_n2 = em_est.build_oof_scored_labels_table(lnk_u, "oof_ul", n_folds=2)
    assert res_n2 is not None
    rows_n2 = con.execute(f"SELECT match_weight FROM {res_n2[1]}").fetchall()
    con.execute(f"DROP TABLE IF EXISTS {res_n2[1]}")

    res_n3 = em_est.build_oof_scored_labels_table(lnk_u, "oof_ul", n_folds=3)
    assert res_n3 is not None
    rows_n3 = con.execute(f"SELECT match_weight FROM {res_n3[1]}").fetchall()
    con.execute(f"DROP TABLE IF EXISTS {res_n3[1]}")
    assert sorted(r[0] for r in rows_n2) != sorted(r[0] for r in rows_n3)

    con.execute(
        "CREATE TABLE oof_src_ord (unique_id_l INT, origin_l VARCHAR, unique_id_r INT, origin_r VARCHAR, clerical_match_score DOUBLE); "
        "INSERT INTO oof_src_ord VALUES (1, 'a', 2, 'a', 1.0), (1, 'b', 2, 'b', 1.0), (1, 'c', 2, 'c', 1.0), (1, 'd', 2, 'd', 1.0);"
    )
    pt_o, ko = em_est._oof_partition_labels(
        con,
        '"oof_src_ord"',
        '"unique_id_l", "origin_l", "unique_id_r", "origin_r", "clerical_match_score"',
        "unique_id",
        "origin",
        {"unique_id_l", "origin_l", "unique_id_r", "origin_r", "clerical_match_score"},
        4,
    )
    assert ko == 4
    fold_seq = [r[0] for r in con.execute(f'SELECT origin_l FROM "{pt_o}" ORDER BY __fuse_fold').fetchall()]
    assert fold_seq != ["a", "b", "c", "d"]
    con.execute(f'DROP TABLE IF EXISTS "{pt_o}"')


def test_em_estimation_probe_u_branch_and_alias_kills(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill estimation.py mutants in probe_em_rule_pair_count list arg, estimate_u max_pairs=1, _run_em_branch, and _chk_lbls."""
    import splink.blocking_analysis as ba

    from fused_engine.splink_layer.em import estimation as em_est

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ep_t1 (unique_id INT, fn VARCHAR); INSERT INTO ep_t1 VALUES (1, 'Ada'), (2, 'Ada'); "
        "CREATE TABLE ep_t2 (unique_id INT, fn VARCHAR); INSERT INTO ep_t2 VALUES (10, 'Ada'); "
        "CREATE TABLE ep_lbl (unique_id_l INT, unique_id_r INT, source_dataset_l VARCHAR, source_dataset_r VARCHAR); "
        "INSERT INTO ep_lbl VALUES (1, 2, 'a', 'b');"
    )
    lnk1 = predict.create_splink_linker(
        con, "ep_t1", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lnk2 = predict.create_splink_linker(
        con,
        {"a": "ep_t1", "b": "ep_t2"},
        {"link_type": "link_only", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )

    seen_arg0: list[Any] = []
    orig_cnt = ba.count_comparisons_from_blocking_rules

    def _spy_cnt(arg0: Any, *args: Any, **kwargs: Any) -> Any:
        seen_arg0.append(arg0)
        return orig_cnt(arg0, *args, **kwargs)

    monkeypatch.setattr(ba, "count_comparisons_from_blocking_rules", _spy_cnt)
    training.probe_em_rule_pair_count(lnk1, "l.fn = r.fn", 1.0)
    training.probe_em_rule_pair_count(lnk2, "l.fn = r.fn", 1.0)
    monkeypatch.undo()
    assert not isinstance(seen_arg0[0], list)
    assert isinstance(seen_arg0[1], list)

    u_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(lnk1.training, "estimate_u_using_random_sampling", lambda **k: u_calls.append(k))
    em_est.estimate_u_using_random_sampling(lnk1, max_pairs=1)
    monkeypatch.undo()
    assert u_calls[0]["max_pairs"] == 1.0

    monkeypatch.setattr(
        lnk1.training,
        "estimate_parameters_using_expectation_maximisation",
        lambda *_a, **_k: (_ for _ in ()).throw(_compat.EMTrainingException("no pairs")),
    )
    with pytest.raises(ValueError, match="rule 'l\\.sn = r\\.sn'"):
        em_est._run_em_branch(lnk1, SimpleNamespace(sql_condition=None, rule_sql="l.sn = r.sn"), {})
    monkeypatch.undo()

    lnk_uid = SimpleNamespace(
        _settings_obj=SimpleNamespace(unique_id_column_name="z_id", source_dataset_column_name="source_dataset"),
        _db_api=lnk1._db_api,
    )
    lnk_src = SimpleNamespace(
        _settings_obj=SimpleNamespace(unique_id_column_name="unique_id", source_dataset_column_name="aaa_src"),
        _db_api=lnk1._db_api,
    )
    lnk_nonint = SimpleNamespace(
        _settings_obj=SimpleNamespace(
            unique_id_column_name="".join(["unique", "_", "id"]),
            source_dataset_column_name="".join(["source", "_", "dataset"]),
        ),
        _db_api=lnk1._db_api,
    )
    assert em_est._chk_lbls(cast("Any", lnk_uid), "ep_lbl")[6] is True
    assert em_est._chk_lbls(cast("Any", lnk_src), "ep_lbl")[6] is True
    assert em_est._chk_lbls(cast("Any", lnk_nonint), "ep_lbl")[6] is False


def test_em_estimation_stale_mu_neg_prior_pos_zero_and_oof_alpha(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill estimation.py mutants in _read_mu_nonnull_counts xor, neg prior, pos_cnt==0 guard, and OOF alpha_0/cols_keep."""
    from fused_engine.splink_layer.em import estimation as em_est

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE em_src (unique_id INT, fn VARCHAR); "
        "INSERT INTO em_src VALUES (1, 'Ada'), (2, 'Ada'), (3, 'Bob'), (4, 'Bob'), (5, 'Cat'), (6, 'Dog'); "
        "CREATE TABLE em_qs (unique_id_l INT, unique_id_r INT, queue_source VARCHAR); "
        "INSERT INTO em_qs VALUES (1, 2, 'bridge'); "
        "CREATE TABLE em_oof_l (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO em_oof_l VALUES (1, 2, 1.0), (3, 4, 1.0), (1, 3, 0.0), (2, 5, 0.0), (4, 6, 0.0), (5, 6, 0.0); "
        'CREATE TEMP TABLE "__splink__m_u_counts_stale" (output_column_name VARCHAR, comparison_vector_value INT, m_count DOUBLE); '
        "INSERT INTO \"__splink__m_u_counts_stale\" VALUES ('fn', 1, 77.0);"
    )
    lnk = predict.create_splink_linker(
        con, "em_src", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    assert em_est._read_mu_nonnull_counts(con, lnk, {"__splink__m_u_counts_stale"}) == (False, {}, {})
    con.execute('DROP TABLE "__splink__m_u_counts_stale"')

    comp_2: dict[str, Any] = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": "a", "m_probability": 0.8},
            {"sql_condition": "ELSE", "m_probability": 0.2},
        ],
    }
    res_neg_p = em_est._shrink_comparison_m_dict(
        comp_2,
        [1, 0],
        [-0.5, 0.5],
        has_mu=True,
        level_counts={("fn", 1): 1.0},
        comp_counts={"fn": 1.0},
        pos_cnt=1,
        alpha_0=10.0,
    )
    got_neg_m = [lv["m_probability"] for lv in res_neg_p["comparison_levels"]]
    assert got_neg_m == pytest.approx([6.0 / 11.0, 5.0 / 11.0])

    train_calls: list[str] = []
    monkeypatch.setattr(lnk.training, "estimate_m_from_pairwise_labels", lambda tgt: train_calls.append(tgt))
    training.estimate_m_from_pairwise_labels(lnk, "em_qs")
    monkeypatch.undo()
    assert train_calls == []

    seen_cols_keep: list[str] = []
    orig_fold = em_est._run_oof_fold

    def _spy_fold(
        c: Any, pl: Any, pt: str, cols_keep: str, fold: int, oof_t: str, created: bool, a0: float, exs: Any
    ) -> bool:
        seen_cols_keep.append(cols_keep)
        return orig_fold(c, pl, pt, cols_keep, fold, oof_t, created, a0, exs)

    monkeypatch.setattr(em_est, "_run_oof_fold", _spy_fold)
    res_def = em_est.build_oof_scored_labels_table(prior_linker=lnk, labels_table_name="em_oof_l", n_folds=2)
    monkeypatch.undo()
    assert res_def is not None
    assert all("__fuse_fold" not in ck for ck in seen_cols_keep)
    w_def = sorted(r[0] for r in con.execute(f"SELECT match_weight FROM {res_def[1]}").fetchall())
    con.execute(f"DROP TABLE IF EXISTS {res_def[1]}")

    res_19 = em_est.build_oof_scored_labels_table(lnk, "em_oof_l", alpha_0=19.0, n_folds=2)
    assert res_19 is not None
    w_19 = sorted(r[0] for r in con.execute(f"SELECT match_weight FROM {res_19[1]}").fetchall())
    con.execute(f"DROP TABLE IF EXISTS {res_19[1]}")
    assert w_def != pytest.approx(w_19, abs=1e-9)


def test_em_blocking_analysis_uid_lt_no_union_3table_count_and_4table(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill blocking_analysis.py mutants in __fuse_uid <, single-table union skip, >=2 tables, _combine_side_wheres, and 4-table asymmetric SQL."""
    import splink

    from fused_engine.splink_layer.em import blocking_analysis as em_ba

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ba_lt (\"__a\" INT, fn VARCHAR); INSERT INTO ba_lt VALUES (1, 'Ada'), (2, 'Ada'); "
        "CREATE TABLE ba_t1 (unique_id INT, fn VARCHAR, tags VARCHAR[]); INSERT INTO ba_t1 VALUES (1, 'Ada', ['x']); "
        "CREATE TABLE ba_t2 (unique_id INT, fn VARCHAR, tags VARCHAR[]); INSERT INTO ba_t2 VALUES (10, 'Ada', ['x']); "
        "CREATE TABLE ba_t3 (unique_id INT, fn VARCHAR, tags VARCHAR[]); INSERT INTO ba_t3 VALUES (20, 'Ada', ['x']); "
        "CREATE TABLE ba_a0 (unique_id INT, z VARCHAR, a VARCHAR); INSERT INTO ba_a0 VALUES (1, 'K', 'no'); "
        "CREATE TABLE ba_a1 (unique_id INT, z VARCHAR, a VARCHAR); INSERT INTO ba_a1 VALUES (10, 'K', 'K'); "
        "CREATE TABLE ba_a2 (unique_id INT, z VARCHAR, a VARCHAR); INSERT INTO ba_a2 VALUES (20, 'K', 'K'); "
        "CREATE TABLE ba_a3 (unique_id INT, z VARCHAR, a VARCHAR); INSERT INTO ba_a3 VALUES (30, 'no', 'K');"
    )
    api = splink.DuckDBAPI(connection=con)
    union_calls: list[Any] = []
    orig_proj = type_align.project_union_targets

    def _spy_proj(*args: Any, **kwargs: Any) -> Any:
        union_calls.append(args)
        return orig_proj(*args, **kwargs)

    monkeypatch.setattr(em_ba, "project_union_targets", _spy_proj)
    sdfs_lt, uid_lt = em_ba._register_ba_sdfs(con, api, ["ba_lt"], {"unique_id_col": "__a"})
    monkeypatch.undo()
    _compat.drop_sdfs(*sdfs_lt, force=True)
    assert uid_lt == "__a"
    assert union_calls == []

    res_cnt = training.count_splink_comparisons_from_blocking_rules(
        con, ["ba_lt", "ba_t1", "ba_t2"], ["l.fn = r.fn"], link_type="link_only", unique_id_col="fn"
    )
    assert res_cnt[0]["cumulative_comparison_count"] == 5

    assert em_ba._combine_side_wheres("l.a = 'X' AND r.a = 'X'", {"a"}, frozenset({"l", "r"})) == "a = 'X'"

    sql4 = em_ba._multi_link_asymmetric_sql(
        [
            ("t0", "SELECT * FROM t0", "SELECT * FROM t0", "SELECT * FROM t0"),
            ("t1", "SELECT * FROM t1", "SELECT * FROM t1", "SELECT * FROM t1"),
            ("t2", "SELECT * FROM t2", "SELECT * FROM t2", "SELECT * FROM t2"),
            ("t3", "SELECT * FROM t3", "SELECT * FROM t3", "SELECT * FROM t3"),
        ],
        [("a", "b")],
        [],
        ["a", "b"],
        5,
    )
    b_part = sql4.split("b_side AS (")[1].split("), pairs AS (")[0]
    assert "SELECT 2 AS src_idx" in b_part
    assert "SELECT 3 AS src_idx" not in b_part

    res4 = training.compute_splink_n_largest_blocks(
        con, ["ba_a0", "ba_a1", "ba_a2", "ba_a3"], "l.z = r.a", "1=1", 1, link_type="link_only"
    )
    assert res4 == [("K", 4)]
    res_arr = training.compute_splink_n_largest_blocks(
        con, ["ba_t1", "ba_t2", "ba_t3"], "list_has_any(l.tags, r.tags)", "1=1", 1, link_type="link_only"
    )
    assert res_arr == [("x", 3)]


def test_em_probabilities_raw_prob_fixed_bound_ulp_kwonly_and_clamp(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Kill probabilities.py mutants in _raw_level_prob, _validate_fixed_levels, _project_bounded_simplex w_max, _needs_simplex_project, and clamp."""
    from fused_engine.splink_layer.em import probabilities as em_prob

    eps = em_prob.PROB_EPSILON
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE p_kill (unique_id INT, fn VARCHAR); INSERT INTO p_kill VALUES (1, 'A'), (2, 'B');")
    lnk = predict.create_splink_linker(
        con,
        "p_kill",
        {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": float("0.999999999"),
            "comparisons": [cl.ExactMatch("fn")],
        },
        validate_settings=False,
    )
    exact_lv = lnk._settings_obj.comparisons[0].comparison_levels[1]
    exact_lv._m_probability = 0.8
    exact_lv._u_probability = 0.2
    assert em_prob._raw_level_prob(SimpleNamespace(_comparison_level_dict={}), "a_probability") is None
    lnk_p = predict.create_splink_linker(
        con, "p_kill", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lv_p = lnk_p._settings_obj.comparisons[0].comparison_levels[1]
    lv_p._m_probability = None
    lv_p._u_probability = None
    cast("Any", lv_p)._comparison_level_dict = {}
    assert _compat.safe_level_probabilities(lv_p, raw=False)[0] != _compat.safe_level_probabilities(lv_p, raw=False)[1]
    assert em_prob._raw_level_prob(lv_p, "a_probability") == _compat.safe_level_probabilities(lv_p, raw=False)[1]

    fixed, unfixed, mass = em_prob._validate_fixed_levels(
        [
            {"m_probability": 0.5, "fix_m_probability": True},
            {"m_probability": 0.5 - eps + 1e-12, "fix_m_probability": True},
            {"m_probability": 1e-9},
        ],
        "c",
    )
    assert len(fixed) == 2
    assert len(unfixed) == 1
    assert mass == pytest.approx(1.0 - eps + 1e-12)

    assert em_prob._project_bounded_simplex([0.2, 0.7], 1.0, floor=0.0) != em_prob._waterfill_simplex(
        [0.2, 0.7], 1.0, 0.0
    )
    assert em_prob._needs_simplex_project([0.5, 0.5], 1.0, all_finite=True) is False

    lnk_clamped = em_prob.clamp_linker_probabilities(lnk)
    assert em_prob.clamp_linker_probabilities(lnk_clamped) is lnk_clamped
    # Non-interned 1.0 - 1e-9 object identity check
    lnk_exact = predict.create_splink_linker(
        con,
        "p_kill",
        {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": float("0.999999999"),
            "comparisons": [
                {
                    "output_column_name": "fn",
                    "comparison_levels": [
                        {"sql_condition": "fn_l IS NULL OR fn_r IS NULL", "is_null_level": True},
                        {"sql_condition": "fn_l = fn_r", "m_probability": 0.9, "u_probability": 0.1},
                        {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                    ],
                }
            ],
        },
        validate_settings=False,
    )
    assert em_prob.clamp_linker_probabilities(lnk_exact) is lnk_exact

    comp_tight_cap = {
        "output_column_name": "tight",
        "comparison_levels": [
            {"sql_condition": "f", "m_probability": 1.0 - 1e-7, "fix_m_probability": True, "u_probability": 0.5},
            {"sql_condition": "u1", "m_probability": 0.0, "u_probability": 0.25},
            {"sql_condition": "u2", "m_probability": 0.0, "u_probability": 0.25},
        ],
    }
    res_tc = em_prob._clamp_subfloor_levels(comp_tight_cap)
    assert [lv["m_probability"] for lv in res_tc["comparison_levels"][1:]] == pytest.approx([eps, eps], abs=1e-12)


def test_em_estimation_shard_survivors(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill remaining estimation.py mutants: _Rule alias, 0.25 probe step, src_col, estimate_u cleanup, else_cv, strict zip, pv>0, and OOF raw_src."""
    import splink.blocking_analysis as ba

    from fused_engine.splink_layer.em import estimation as em_est

    assert em_est._Rule.__value__ == (str | _compat.BlockingRuleCreator)

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE es_t1 (unique_id INT, origin VARCHAR, fn VARCHAR); "
        "INSERT INTO es_t1 VALUES (1, 'a', 'Ada'), (2, 'a', 'Ada'), (3, 'a', 'Bob'); "
        "CREATE TABLE es_t2 (unique_id INT, origin VARCHAR, fn VARCHAR); "
        "INSERT INTO es_t2 VALUES (10, 'b', 'Ada'); "
        "CREATE TABLE es_oof_o (unique_id_l INT, origin_l VARCHAR, unique_id_r INT, origin_r VARCHAR, clerical_match_score DOUBLE); "
        "INSERT INTO es_oof_o VALUES (1, 'a', 2, 'a', 1.0), (1, 'a', 3, 'a', 0.0);"
    )
    lnk1 = predict.create_splink_linker(
        con, "es_t1", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lnk2 = predict.create_splink_linker(
        con,
        {"a": "es_t1", "b": "es_t2"},
        {"link_type": "link_only", "source_dataset_column_name": "origin", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )

    seen_src_cols: list[str | None] = []
    orig_cnt = ba.count_comparisons_from_blocking_rules

    def _spy_cnt(arg0: Any, *args: Any, **kwargs: Any) -> Any:
        seen_src_cols.append(kwargs.get("source_dataset_column_name"))
        return orig_cnt(arg0, *args, **kwargs)

    monkeypatch.setattr(ba, "count_comparisons_from_blocking_rules", _spy_cnt)
    training.probe_em_rule_pair_count(lnk1, "l.fn = r.fn", 1.0)
    training.probe_em_rule_pair_count(lnk2, "l.fn = r.fn", 1.0)
    assert seen_src_cols == [None, "origin"]

    seen_props: list[float] = []

    def _spy_prop(*_a: Any, **k: Any) -> list[dict[str, float]]:
        seen_props.append(float(k["record_sample_proportion"]))
        return [{"cumulative_comparison_count": 0.0, "total_possible_comparison_count": 1.0}]

    monkeypatch.setattr(ba, "count_comparisons_from_blocking_rules", _spy_prop)
    assert training.probe_em_rule_pair_count(lnk1, "l.fn = r.fn", 0.1) == pytest.approx(0.0)
    assert seen_props == [0.1, 0.25, 1.0]
    monkeypatch.undo()

    before_splink = {
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'"
        ).fetchall()
    }
    em_est.estimate_u_using_random_sampling(lnk1, max_pairs=50, seed=7)
    after_splink = {
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'"
        ).fetchall()
    }
    assert after_splink <= before_splink

    assert em_est._comp_cv_case_sql({"comparison_levels": [{"sql_condition": "z_l = z_r"}]}, [2]) == (
        "CASE WHEN (z_l = z_r) THEN 2 ELSE 0 END"
    )

    comp_2: dict[str, Any] = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": "a", "m_probability": 0.8},
            {"sql_condition": "ELSE", "m_probability": 0.2},
        ],
    }
    with pytest.raises(ValueError, match="zip"):
        em_est._shrink_comparison_m_dict(
            comp_2,
            [1],
            [0.5, 0.5],
            has_mu=True,
            level_counts={("fn", 1): 1.0},
            comp_counts={"fn": 1.0},
            pos_cnt=1,
            alpha_0=10.0,
        )
    res_neg = em_est._shrink_comparison_m_dict(
        comp_2,
        [1, 0],
        [-0.2, 0.8],
        has_mu=True,
        level_counts={("fn", 1): 1.0},
        comp_counts={"fn": 1.0},
        pos_cnt=1,
        alpha_0=10.0,
    )
    assert [lv["m_probability"] for lv in res_neg["comparison_levels"]] == pytest.approx(
        [(1.0 + 10.0 * (0.5 / 1.3)) / 11.0, (10.0 * (0.8 / 1.3)) / 11.0], abs=1e-12
    )

    seen_oof_src: list[str] = []

    def _spy_oof(_c: Any, _te: Any, _ec: Any, _u: Any, src_col: str, _cn: Any, _nf: Any) -> tuple[str, int]:
        seen_oof_src.append(src_col)
        return ("p", 1)

    monkeypatch.setattr(em_est, "_oof_partition_labels", _spy_oof)
    lnk_o = predict.create_splink_linker(
        con,
        "es_t1",
        {"link_type": "dedupe_only", "source_dataset_column_name": "origin", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )
    em_est.build_oof_scored_labels_table(lnk_o, "es_oof_o")
    monkeypatch.setattr(_compat, "linker_uid_and_src_cols", lambda *_a, **_k: ("unique_id", None))
    em_est.build_oof_scored_labels_table(lnk_o, "es_oof_o")
    assert seen_oof_src == ["origin", "source_dataset"]


def test_em_blocking_prob_and_prior_shard_survivors(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill remaining blocking_analysis.py, probabilities.py, and prior.py mutants."""
    import splink
    import splink.blocking_analysis as ba

    from fused_engine.splink_layer.em import blocking_analysis as em_ba
    from fused_engine.splink_layer.em import prior as em_prior
    from fused_engine.splink_layer.em import probabilities as em_prob

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ba_u0 (id INT, unique_id INT, fn VARCHAR); INSERT INTO ba_u0 VALUES (1, 10, 'Ada'); "
        "CREATE TABLE ba_u1 (unique_id INT, fn VARCHAR); INSERT INTO ba_u1 VALUES (20, 'Ada'); "
        "CREATE TABLE ba_a0 (unique_id INT, z VARCHAR, a VARCHAR, tag VARCHAR); INSERT INTO ba_a0 VALUES (1, 'K', 'no', 'ok'); "
        "CREATE TABLE ba_a1 (unique_id INT, z VARCHAR, a VARCHAR, tag VARCHAR); INSERT INTO ba_a1 VALUES (10, 'K', 'K', 'ok'); "
        "CREATE TABLE ba_a2 (unique_id INT, z VARCHAR, a VARCHAR, tag VARCHAR); INSERT INTO ba_a2 VALUES (20, 'no', 'K', 'ok'); "
        "CREATE TABLE ba_t0 (unique_id INT, tags VARCHAR[]); INSERT INTO ba_t0 VALUES (1, ['k1']); "
        "CREATE TABLE ba_t1 (unique_id INT, tags VARCHAR[]); INSERT INTO ba_t1 VALUES (2, ['k1']); "
        "CREATE TABLE ba_t2 (unique_id INT, tags VARCHAR[]); INSERT INTO ba_t2 VALUES (3, ['k1']);"
    )
    api = splink.DuckDBAPI(connection=con)
    s_u, uid_u = em_ba._register_ba_sdfs(
        con,
        api,
        ["ba_u0", "ba_u1"],
        {
            "cfg": {
                "sources": [{"name": "ba_u0", "unique_id_col": "id"}, {"name": "ba_u1", "unique_id_col": "unique_id"}]
            }
        },
    )
    _compat.drop_sdfs(*s_u, force=True)
    assert uid_u == "__fuse_uid"

    seen_arg0: list[Any] = []
    orig_cnt = ba.count_comparisons_from_blocking_rules

    def _spy_cnt(arg0: Any, *args: Any, **kwargs: Any) -> Any:
        seen_arg0.append(arg0)
        return orig_cnt(arg0, *args, **kwargs)

    monkeypatch.setattr(ba, "count_comparisons_from_blocking_rules", _spy_cnt)
    res_1 = training.count_splink_comparisons_from_blocking_rules(con, ["ba_u0"], ["l.fn = r.fn"])
    res_2 = training.count_splink_comparisons_from_blocking_rules(
        con, ["ba_u0", "ba_u1"], ["l.fn = r.fn"], link_type="link"
    )
    monkeypatch.undo()
    assert not isinstance(seen_arg0[0], list)
    assert len(res_1) == 1
    assert res_2[0]["marginal_comparison_count"] == 1

    seen_ordered: list[Any] = []
    orig_asym = em_ba._multi_link_asymmetric_sql

    def _spy_asym(ordered: Any, ejc: Any, arr_cols: Any, all_cols: Any, n_largest: int) -> str:
        seen_ordered.append(list(ordered))
        return orig_asym(ordered, ejc, arr_cols, all_cols, n_largest)

    monkeypatch.setattr(em_ba, "_multi_link_asymmetric_sql", _spy_asym)
    assert training.compute_splink_n_largest_blocks(
        con, ["ba_a0", "ba_a1", "ba_a2"], "l.z = r.a", "l.tag = 'ok' AND r.tag = 'ok'", 1, link_type="link_only"
    ) == [("K", 3)]
    assert seen_ordered[0][0][3].endswith("WHERE tag = 'ok'")
    monkeypatch.undo()

    from fused_engine.splink_layer.settings import create_custom_blocking_rule as orig_brc

    def _fake_brc(sql_cond: str, arrays_to_explode: Any = None) -> Any:
        real = orig_brc(sql_cond, arrays_to_explode=arrays_to_explode)
        real_br = real.get_blocking_rule("duckdb")
        fake_br = SimpleNamespace(_equi_join_conditions=real_br._equi_join_conditions, array_columns_to_explode=None)
        return SimpleNamespace(arrays_to_explode=["tags"], get_blocking_rule=lambda _d: fake_br)

    monkeypatch.setattr(em_ba, "create_custom_blocking_rule", _fake_brc, raising=True)
    assert training.compute_splink_n_largest_blocks(
        con, ["ba_t0", "ba_t1", "ba_t2"], "l.tags = r.tags", "1=1", 1, link_type="link_only", arrays_to_explode=None
    ) == [("k1", 3)]
    monkeypatch.undo()

    with pytest.raises(ValueError, match="Fixed m probabilities"):
        em_prob._parse_fixed_values([SimpleNamespace(_m_probability=1.0)], 3, "c")
    with pytest.raises(ValueError, match=r"must sum to 1\.0"):
        em_prob._validate_fixed_levels([SimpleNamespace(_m_probability=1.0 + 1e-9, _fix_m_probability=True)], "c")

    class _OpaqueRule:
        sql_condition = "1 = 0"

        def __str__(self) -> str:
            return "opaque_rule"

    monkeypatch.setattr(em_prior, "_resolve_prior_rules", lambda *_a, **_k: [_OpaqueRule()])
    assert training.estimate_probability_two_random_records_match(con, "ba_u0", "l.fn = r.fn") == pytest.approx(
        1e-9, abs=1e-15
    )


def test_splink_charts_specs_and_settings_edge_cases(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Cover remaining charts.py branches in normalize_splink_chart_spec, chart_comparisons_from_records, and generate_charts_for_settings."""
    from fused_engine.splink_layer import charts as splink_charts

    assert splink_charts.normalize_splink_chart_spec(
        SimpleNamespace(
            to_dict=lambda: {
                "mark": {"color": "RED", "fill": "gray"},
                "encoding": {"color": {"scale": {"range": ["green", {"value": "black"}, "#112233"]}}},
                "layer": [{"mark": {"stroke": "grey"}}],
            }
        )
    ) == {
        "mark": {"color": "#D55E00", "fill": "#94a3b8"},
        "encoding": {"color": {"scale": {"range": ["#0072B2", {"value": "#e2e8f0"}, "#112233"]}}},
        "layer": [{"mark": {"stroke": "#94a3b8"}}],
    }
    assert splink_charts.normalize_splink_chart_spec(SimpleNamespace(chart_dict={"mark": {"color": "green"}})) == {
        "mark": {"color": "#0072B2"}
    }
    with pytest.raises(TypeError, match="Cannot convert"):
        splink_charts.normalize_splink_chart_spec(42)

    assert splink_charts.chart_comparisons_from_records([]) is None

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ch_t (unique_id INT, fn VARCHAR); INSERT INTO ch_t VALUES (1, 'Ada'), (2, 'Ada'), (3, 'Bob'); "
        "CREATE TABLE ch_l (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); INSERT INTO ch_l VALUES (1, 2, 1.0), (1, 3, 0.0);"
    )
    ba_recs = training.count_splink_comparisons_from_blocking_rules(con, ["ch_t"], ["l.fn = r.fn"])
    cmp_chart = splink_charts.chart_comparisons_from_records(ba_recs)
    assert isinstance(cmp_chart, dict)
    assert "data" in cmp_chart

    lnk = predict.create_splink_linker(
        con, "ch_t", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lnk = training.estimate_u_using_random_sampling(lnk, max_pairs=10, seed=42)
    eval_recs = training.evaluate_thresholds_from_labels(lnk, "ch_l")
    for kind in ("precision_recall", "roc", "accuracy", "threshold_selection"):
        spec = splink_charts.build_splink_accuracy_chart_from_records(eval_recs, kind)
        assert isinstance(spec, dict)
        assert "$schema" in spec

    default_charts = splink_charts.generate_charts_for_settings({"link_type": "dedupe_only", "comparisons": []})
    assert {"m_u_parameters_chart", "match_weights_chart", "parameter_estimate_comparisons_chart"} == set(
        default_charts
    )

    scalars, structs = splink_charts._collect_chart_cols(
        {
            "comparisons": [
                {
                    "output_column_name": "addr",
                    "comparison_levels": [
                        "non_dict_skip",
                        {"sql_condition": None},
                        {"sql_condition": "addr_l.city = addr_r.city AND addr_l.City = addr_r.city"},
                        {"sql_condition": "tbl.fn_l = tbl.fn_r"},
                        {"sql_condition": "_l.ignored = _r.ignored"},
                        {"sql_condition": "((("},
                    ],
                }
            ]
        },
        "unique_id",
    )
    assert scalars == ["addr", "fn"]
    assert structs == {"addr": ["city"]}

    struct_charts = splink_charts.generate_charts_for_settings(
        {
            "link_type": "dedupe_only",
            "comparisons": [
                {
                    "output_column_name": "addr",
                    "comparison_levels": [
                        {"sql_condition": '"addr_l"."city" IS NULL OR "addr_r"."city" IS NULL', "is_null_level": True},
                        {
                            "sql_condition": '"addr_l"."city" = "addr_r"."city"',
                            "m_probability": 0.9,
                            "u_probability": 0.1,
                        },
                        {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                    ],
                }
            ],
        }
    )
    assert isinstance(struct_charts["m_u_parameters_chart"], dict)


def test_splink_charts_completeness_profile_and_unlinkables_edges(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Cover remaining charts.py branches in completeness, profile sampling/empty, match weights SQL, and unlinkables con=None/sampling."""
    from fused_engine.splink_layer import charts as splink_charts

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ch_row (__row INT, fn VARCHAR); INSERT INTO ch_row VALUES (1, 'Ada'), (2, 'Bob'); "
        "CREATE TABLE ch_empty (unique_id INT, fn VARCHAR); "
        "CREATE TABLE ch_mw (match_weight DOUBLE); INSERT INTO ch_mw VALUES (-1.0), (2.5); "
        "CREATE TABLE ch_un (unique_id INT, fn VARCHAR); "
        "INSERT INTO ch_un SELECT i, CASE WHEN i % 2 = 0 THEN 'Ada' ELSE 'Bob' END FROM range(1, 15) t(i);"
    )
    with pytest.raises(ValueError, match="At least one table name"):
        splink_charts.generate_splink_completeness_chart(con, [])
    with pytest.raises(ValueError, match="display_names must match"):
        splink_charts.generate_splink_completeness_chart(con, ["ch_row"], display_names=["a", "b"])
    assert splink_charts._strip_internal_row_col([("__row", "INT")]) == [("__row", "INT")]

    comp_single = splink_charts.generate_splink_completeness_chart(con, ["ch_row"])
    assert {r.get("column_name") for r in comp_single["data"]["values"]} == {"fn"}
    assert (
        con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_comp_%'").fetchall()
        == []
    )

    assert splink_charts._profile_sample_cols(["fn", "age"], "fn || ' ' || fn") == ["fn"]
    assert splink_charts._profile_sample_cols(["fn", "age"], "1 + 1") == ["fn", "age"]
    assert splink_charts._profile_sample_cols(["fn", "age"], "(((") == ["fn", "age"]
    with pytest.raises(ValueError, match="is empty"):
        splink_charts.generate_splink_profile_column_chart(con, "ch_empty", "fn")

    mw_spec = splink_charts.generate_splink_match_weights_histogram(con, "SELECT match_weight FROM ch_mw")
    assert isinstance(mw_spec, dict)
    assert mw_spec["data"]["values"]

    lnk = predict.create_splink_linker(
        con, "ch_un", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    sampled_un = splink_charts.generate_unlinkables_chart(lnk, x_col="match_weight", max_rows=5, seed=9)
    assert isinstance(sampled_un, dict)
    assert "$schema" in sampled_un
    fake_un_lnk = SimpleNamespace(
        _db_api=None,
        _input_tables_dict={},
        evaluation=SimpleNamespace(unlinkables_chart=lambda x_col="match_weight": {"mark": "bar", "x": x_col}),
    )
    assert splink_charts.generate_unlinkables_chart(cast("Any", fake_un_lnk), x_col="match_probability") == {
        "mark": "bar",
        "x": "match_probability",
    }


def test_type_align_widen_types_and_complex_types(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Cover remaining type_align.py branches in _resolve_tbl, array dims, STRUCT/MAP/UNION/NULL widening, and fallbacks."""
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE src_hit (id INT);")

    assert type_align._resolve_tbl(con, "norm_hit") == "src_hit"
    assert type_align._resolve_tbl(con, "norm_missing") == "norm_missing"
    assert type_align._array_dim_suffix("", "[3]") is None
    assert type_align._array_dim_suffix("[]", "[][]") is None
    assert type_align._array_dim_suffix("[3]", "[3]") == "[3]"
    assert type_align._array_dim_suffix("[3]", "[5]") == "[]"
    assert type_align._parse_dtype("BAD(((") is None
    assert type_align._canonical_typeof(con, "NO_SUCH_TYPE") is None

    assert type_align.widen_type(con, "SQLNULL", "INT") == "INT"
    assert type_align.widen_type(con, "INT", "SQLNULL") == "INT"
    assert type_align.widen_type(con, "INT[]", "INT") == "VARCHAR"
    assert type_align.widen_type(con, "SQLNULL[]", "INT[]") == "INT[]"
    assert type_align.widen_type(con, "SQLNULL[]", "NULL[]") == "VARCHAR[]"
    assert type_align.widen_type(con, "INT[]", "DATE[]") == "VARCHAR[]"
    assert type_align.widen_type(con, "INT[3]", "BIGINT[3]") == "BIGINT[3]"
    assert type_align.widen_type(con, "INT[3]", "BIGINT[5]") == "BIGINT[]"

    assert type_align.widen_type(con, "STRUCT(a INT, b VARCHAR)", "STRUCT(a BIGINT, c DOUBLE)") == (
        "STRUCT(a BIGINT, b VARCHAR, c DOUBLE)"
    )
    assert type_align.widen_type(con, "STRUCT(a INT)", "STRUCT(a DATE)") == "VARCHAR"
    assert type_align.widen_type(con, "STRUCT(a INT)", "STRUCT(INT)") == "VARCHAR"
    assert type_align.widen_type(con, "STRUCT(x INT[])", "STRUCT(x BIGINT[])") == "STRUCT(x BIGINT[])"
    assert type_align.widen_type(con, "STRUCT(x INT[2])", "STRUCT(x INT[3])") == "VARCHAR"
    assert type_align.widen_type(con, "STRUCT(x INT[])", "STRUCT(x INT)") == "VARCHAR"
    assert type_align.widen_type(con, "MAP(VARCHAR, INT)", "MAP(VARCHAR, BIGINT)") == "MAP(VARCHAR, BIGINT)"
    assert type_align.widen_type(con, "MAP(INT, VARCHAR)", "MAP(DATE, VARCHAR)") == "VARCHAR"
    assert type_align.widen_type(con, "MAP(INT)", "MAP(INT, VARCHAR)") == "VARCHAR"
    assert type_align.widen_type(con, "UNION(a INT, b VARCHAR)", "UNION(a INTEGER, b VARCHAR)") == (
        "UNION(a INTEGER, b VARCHAR)"
    )
    assert type_align.widen_type(con, "UNION(a INT, b VARCHAR)", "UNION(a INT, c DOUBLE)") == "VARCHAR"
    assert type_align.widen_type(con, "UNION(a INT, b VARCHAR)", "INT") == "VARCHAR"

    assert (
        type_align._dt_compatible(con, exp.DataType.build("NULL", dialect="duckdb"), exp.DataType.build("INT")) is True
    )
    assert type_align._bases_compatible(con, "BAD(((", "BAD(((") is True
    assert type_align._bases_compatible(con, "BAD(((", "OTHER(((") is False
    assert type_align.widen_type(con, "FOO(1)", "FOO(2)") == "VARCHAR"


def test_type_align_multisource_uid_widening_and_view_cache(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Cover remaining type_align.py branches in _widened_uid_overrides and prepare_widened_multisource_views."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ta_a (pk_a INT, fn VARCHAR); INSERT INTO ta_a VALUES (1, 'Ada'); "
        "CREATE TABLE ta_b (pk_b BIGINT, fn VARCHAR); INSERT INTO ta_b VALUES (2, 'Bob'); "
        "CREATE TABLE ta_shared (unique_id INT, source_dataset VARCHAR, fn VARCHAR); "
        "INSERT INTO ta_shared VALUES (1, 's1', 'Ada');"
    )
    assert type_align._widened_uid_overrides(con, {"a": "ta_a"}, {"a": [("pk_a", "INTEGER")]}, None, "unique_id") == (
        {},
        None,
    )
    assert type_align.prepare_widened_multisource_views(con, {"a": "ta_a", "b": "ta_missing"}, []) == {
        "a": "ta_a",
        "b": "ta_missing",
    }

    temp_views: list[str] = []
    wide = type_align.prepare_widened_multisource_views(
        con,
        {"a": "ta_a", "b": "ta_b"},
        temp_views,
        cfg={"sources": [{"name": "a", "unique_id_col": "pk_a"}, {"name": "b", "unique_id_col": "pk_b"}]},
        uid_col="unique_id",
    )
    assert len(temp_views) == 2
    assert dict(type_align.describe_cols_types(con, wide["a"]))["unique_id"] == "BIGINT"

    shared_views: list[str] = []
    cached = type_align.prepare_widened_multisource_views(con, {"s1": "ta_shared", "s2": "ta_shared"}, shared_views)
    assert cached["s1"] == cached["s2"]
    assert len(shared_views) == 1
    type_align.drop_temp_views(con, [*temp_views, *shared_views])
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_wide_v_%'"
        ).fetchall()
        == []
    )


def test_charts_normalize_settings_and_accuracy_chart_variants() -> None:
    """Verify normalize_splink_chart_spec range guards, generate_charts_for_settings column discovery, and all 4 accuracy chart kinds."""
    from fused_engine.splink_layer import charts

    raw_spec = {
        "alpha": ["red", "green"],
        "zebra": ["red"],
        "range": "red",
        "scale": {"".join(["ran", "ge"]): ["red", "green", "grey"]},
    }
    norm = charts.normalize_splink_chart_spec(raw_spec)
    assert norm["alpha"] == ["red", "green"]
    assert norm["zebra"] == ["red"]
    assert norm["range"] == "red"
    assert norm["scale"]["range"] == ["#D55E00", "#0072B2", "#94a3b8"]

    c_settings: dict[str, Any] = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "person_id",
        "comparisons": [
            {
                "column_name": "surname",
                "comparison_levels": [
                    {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"surname_l" = "surname_r"', "m_probability": 0.9, "u_probability": 0.1},
                    {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                ],
            },
            {
                "col_name": "city",
                "comparison_levels": [
                    {"sql_condition": '"city_l" IS NULL OR "city_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"city_l" = "city_r"', "m_probability": 0.8, "u_probability": 0.2},
                    {"sql_condition": "ELSE", "m_probability": 0.2, "u_probability": 0.8},
                ],
            },
        ],
    }
    assert charts._collect_chart_cols(c_settings, "person_id")[0] == ["surname", "city"]
    assert charts._collect_chart_cols({"comparisons": [{"output_column_name": "only_out"}]}, "unique_id")[0] == [
        "only_out"
    ]
    assert charts._collect_chart_cols({"comparisons": [{"column_name": "only_col"}]}, "unique_id")[0] == ["only_col"]
    assert charts._collect_chart_cols(
        {"comparisons": [{"comparison_levels": [{"sql_condition": '"postal_code_l" = "postal_code_r"'}]}]}, "unique_id"
    )[0] == ["postal_code"]
    assert charts._collect_chart_cols({"comparisons": []}, "unique_id")[0] == ["first_name", "surname", "dob"]
    c_multi = charts.generate_charts_for_settings(c_settings)
    assert "match_weights_chart" in c_multi
    c_empty = charts.generate_charts_for_settings({"link_type": "link_only", "comparisons": []})
    assert "m_u_parameters_chart" in c_empty
    c_uid_col = charts.generate_charts_for_settings(
        {
            "link_type": "dedupe_only",
            "unique_id_column_name": "person_id",
            "comparisons": [
                {
                    "output_column_name": "unique_id",
                    "comparison_levels": [
                        {"sql_condition": '"unique_id_l" = "unique_id_r"', "m_probability": 0.9, "u_probability": 0.1},
                        {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                    ],
                }
            ],
        }
    )
    assert "match_weights_chart" in c_uid_col

    recs = [
        {
            "truth_threshold": 0.5,
            "match_weight": 0.0,
            "row_count": 10,
            "p": 5,
            "n": 5,
            "tp": 4,
            "tn": 4,
            "fp": 1,
            "fn": 1,
            "P_rate": 0.5,
            "N_rate": 0.5,
            "tp_rate": 0.8,
            "tn_rate": 0.8,
            "fp_rate": 0.2,
            "fn_rate": 0.2,
            "precision": 0.8,
            "recall": 0.8,
            "specificity": 0.8,
            "npv": 0.8,
            "accuracy": 0.8,
            "f1": 0.8,
            "f2": 0.8,
            "f0_5": 0.8,
            "p4": 0.8,
            "phi": 0.6,
        }
    ]
    pr_spec = charts.build_splink_accuracy_chart_from_records(recs, "".join(["precision", "_recall"]))
    roc_spec = charts.build_splink_accuracy_chart_from_records(recs, "roc")
    acc_spec = charts.build_splink_accuracy_chart_from_records(recs, "".join(["acc", "uracy"]))
    tst_spec = charts.build_splink_accuracy_chart_from_records(recs, "threshold_selection_tool")
    assert (
        "precision" in str(pr_spec.get("title", "")).lower()
        or pr_spec.get("encoding", {}).get("y", {}).get("field") == "precision"
    )
    assert (
        "roc" in str(roc_spec.get("title", "")).lower()
        or roc_spec.get("encoding", {}).get("x", {}).get("field") == "fp_rate"
    )
    assert {"vconcat", "hconcat", "concat"}.isdisjoint(acc_spec)
    assert "vconcat" in tst_spec or "hconcat" in tst_spec or "concat" in tst_spec


def test_charts_unlinkables_proportional_sampling_and_tf_defaults(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify generate_unlinkables_chart proportional multi-table sampling, boundary, and generate_tf_adjustment_chart defaults."""
    import inspect

    from fused_engine.splink_layer import charts

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ul_a AS SELECT i::INT AS unique_id, 'A' || (i % 4)::VARCHAR AS fn FROM range(1, 11) t(i); "
        "CREATE TABLE ul_b AS SELECT (100 + i)::INT AS unique_id, 'A' || (i % 4)::VARCHAR AS fn FROM range(1, 31) t(i); "
        "CREATE TABLE ul_tiny AS SELECT i::INT AS unique_id, 'A1' AS fn FROM range(1, 4) t(i);"
    )
    cfg: dict[str, Any] = {"link_type": "link_and_dedupe", "comparisons": [cl.ExactMatch("fn")]}
    lnk_ab = predict.create_splink_linker(con, {"a": "ul_a", "b": "ul_b"}, cfg, validate_settings=False)
    sampled_sizes: list[dict[str, int]] = []
    orig_create = predict.create_splink_linker

    def _spy_create(c: Any, tbls: Any, s: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(tbls, dict):
            sampled_sizes.append(
                {k: int((c.execute(f'SELECT COUNT(*) FROM "{v}"').fetchone() or (0,))[0]) for k, v in tbls.items()}
            )
        return orig_create(c, tbls, s, *a, **kw)

    monkeypatch.setattr(charts, "create_splink_linker", _spy_create)
    # Boundaries: tot < max_rows (40 < 50) and tot == max_rows (40 == 40) must NOT sample; tot > 8 samples (2, 6)
    charts.generate_unlinkables_chart(lnk_ab, max_rows=50)
    charts.generate_unlinkables_chart(lnk_ab, max_rows=40)
    assert sampled_sizes == []
    charts.generate_unlinkables_chart(lnk_ab, max_rows=8, seed=42)
    assert sampled_sizes[-1] == {"a": 2, "b": 6}
    # 3-row table + 30-row table with max_rows=4 clamps small table to max(1, round(4*3/33)=0) == 1 (kills max(2, ...))
    lnk_tiny = predict.create_splink_linker(con, {"t": "ul_tiny", "b": "ul_b"}, cfg, validate_settings=False)
    charts.generate_unlinkables_chart(lnk_tiny, max_rows=4, seed=42)
    assert sampled_sizes[-1] == {"t": 1, "b": 4}
    # Defaults check for unlinkables & tf_adjustment (25 values with distinct frequencies -> top 10 + bottom 10 = 20 rows)
    sig_tf = inspect.signature(charts.generate_tf_adjustment_chart)
    assert (sig_tf.parameters["n_most_freq"].default, sig_tf.parameters["n_least_freq"].default) == (10, 10)
    con.execute(
        "CREATE TABLE tf_many AS SELECT row_number() OVER ()::INT AS unique_id, 'V' || i::VARCHAR AS fn "
        "FROM range(1, 26) t(i), range(0, i) r(j);"
    )
    lnk_tf = predict.create_splink_linker(
        con,
        "tf_many",
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn").configure(term_frequency_adjustments=True)]},
        validate_settings=False,
    )
    tf_spec = charts.generate_tf_adjustment_chart(lnk_tf, "fn")
    assert len(tf_spec["datasets"]["data"]) == 18


def test_charts_completeness_and_profile_column_boundaries(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify completeness __row/display_names/source_dataset fallbacks and profile_column sampling, expression, and error branches."""
    import inspect

    import splink.exploratory as splink_expl

    from fused_engine.splink_layer import charts

    con = ephemeral_duckdb_con
    con.execute(
        'CREATE TABLE cmp_row ("__row" INT, "0col" VARCHAR, first_name VARCHAR, surname VARCHAR); '
        "INSERT INTO cmp_row SELECT i, 'x' || i::VARCHAR, 'Fn' || (i % 15)::VARCHAR, 'Sn' || i::VARCHAR FROM range(1, 25) t(i); "
        "CREATE TABLE cmp_plain (first_name VARCHAR); INSERT INTO cmp_plain VALUES ('Ada'); "
        "CREATE TABLE cmp_src1 (source_dataset VARCHAR); INSERT INTO cmp_src1 VALUES ('s1'); "
        "CREATE TABLE cmp_src2 (source_dataset VARCHAR); INSERT INTO cmp_src2 VALUES ('s2');"
    )
    sp_row = charts.generate_splink_completeness_chart(con, ["cmp_row"])
    col_names = {r["column_name"] for r in sp_row["data"]["values"]}
    assert '"0col"' in col_names
    assert "__row" not in col_names
    tv_plain: list[str] = []
    assert charts._aligned_completeness_tables(con, ["cmp_plain"], "t1", tv_plain) == ["cmp_plain"]
    assert tv_plain == []
    assert charts.generate_splink_completeness_chart(con, ["cmp_plain"])["data"]["values"]
    assert charts.generate_splink_completeness_chart(con, ["cmp_src1", "cmp_src2"])["data"]["values"]
    with pytest.raises(ValueError, match="display_names"):
        charts.generate_splink_completeness_chart(con, ["cmp_row", "cmp_plain"], display_names=["only_one"])

    # Profile column defaults, sampling boundary (== vs >), || expression, quoted col, row_count=1/0/-1, and SplinkException formatting
    sig = inspect.signature(charts.generate_splink_profile_column_chart)
    assert (
        sig.parameters["seed"].default,
        sig.parameters["max_rows"].default,
        sig.parameters["top_n"].default,
        sig.parameters["bottom_n"].default,
    ) == (42, 100_000, 10, 10)
    seen_counts: list[tuple[int, bool]] = []
    orig_prof = splink_expl.profile_columns

    def _spy_prof(sdf: Any, **kw: Any) -> Any:
        cnt = int((con.execute(f'SELECT COUNT(*) FROM "{sdf.physical_name}"').fetchone() or (0,))[0])
        has_samp = any(
            str(r[0]).startswith("_fuse_prof_samp_")
            for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()
        )
        seen_counts.append((cnt, has_samp))
        return orig_prof(sdf, **kw)

    monkeypatch.setattr(splink_expl, "profile_columns", _spy_prof)
    assert charts._resolve_profile_column_expr(["first_name"], '"first_name"') == '"first_name"'
    assert (
        charts._validate_scalar_col_ast(
            "first_name || surname", {"first_name": "first_name", "surname": "surname"}
        ).raw_sql_expression
        == "first_name || surname"
    )
    charts.generate_splink_profile_column_chart(con, "cmp_row", '"first_name"', max_rows=50)
    charts.generate_splink_profile_column_chart(con, "cmp_row", '"first_name"', max_rows=24)
    assert seen_counts == [(24, False), (24, False)]
    charts.generate_splink_profile_column_chart(con, "cmp_row", "first_name || ' ' || surname", max_rows=10)
    assert seen_counts[-1] == (10, True)
    assert charts.generate_splink_profile_column_chart(con, "cmp_plain", "first_name")
    for bad_cnt in (0, -1):
        with pytest.raises(ValueError, match="is empty"):
            charts.generate_splink_profile_column_chart(con, "cmp_row", "first_name", row_count=bad_cnt)

    for raw_msg, expected in (
        ("Prefix\nError was: bad cast here\n\nLINE 1: SELECT 1", "bad cast here"),
        ("First summary line\nSecond detail line", "First summary line"),
        ("Error was:   \n\nLINE 1: x", "Column expression evaluation failed."),
    ):

        def _fail_prof(*_a: Any, _m: str = raw_msg, **_kw: Any) -> Any:
            raise _compat.SplinkException(_m)

        monkeypatch.setattr(splink_expl, "profile_columns", _fail_prof)
        with pytest.raises(ValueError, match=expected):
            charts.generate_splink_profile_column_chart(con, "cmp_plain", "first_name")


def test_type_align_widening_projection_and_multisource_edges(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify type_align widening, union_proj_exprs SQL strings, deterministic_synth_uid_expr, and prepare_widened_multisource_views."""
    con = ephemeral_duckdb_con
    assert type_align.widen_type(con, "DECIMAL(10, 2)", "INTEGER") != "VARCHAR"
    assert type_align.widen_type(con, "INT[][]", "INT[]") == "VARCHAR"
    assert type_align.widen_type(con, "INT[3]", "INT[2]") == "INTEGER[]"
    assert type_align.widen_type(con, "STRUCT(v FLOAT[2])", "STRUCT(v FLOAT[3])") == "VARCHAR"
    assert type_align.widen_type(con, "STRUCT(v FLOAT[3])", "STRUCT(v FLOAT[2])") == "VARCHAR"
    assert type_align.widen_type(con, "STRUCT(x INT[])", "STRUCT(x VARCHAR)") == "VARCHAR"
    assert type_align.widen_type(con, "STRUCT(a INT)", "INTEGER") == "VARCHAR"
    assert type_align.widen_type(con, "MAP(INT, VARCHAR)", "MAP(INT, INT)") == "VARCHAR"
    assert type_align.widen_type(con, "UNION(a INT, c VARCHAR)", "UNION(a INT, b VARCHAR)") == "VARCHAR"
    assert type_align.widen_type(con, "BOOLEAN", "INTEGER") == "VARCHAR"
    assert type_align.widen_type(con, "INT", "INT") == "INT"
    assert type_align.widen_type(con, "FOO_B(", "FOO_A(") == "VARCHAR"
    assert type_align._bases_compatible(con, "Z_BAD(((", "A_BAD(((") is False
    assert (
        type_align._list_compatible(
            con, exp.DataType.build("INT[]", dialect="duckdb"), exp.DataType.build("INT", dialect="duckdb")
        )
        is False
    )
    assert (
        type_align._dt_compatible(
            con, exp.DataType.build("INT", dialect="duckdb"), exp.DataType.build("INT[]", dialect="duckdb")
        )
        is False
    )
    dt_int = exp.DataType.build("INT", dialect="duckdb")
    dt_f2 = exp.DataType.build("FLOAT[2]", dialect="duckdb")
    dt_f3 = exp.DataType.build("FLOAT[3]", dialect="duckdb")
    dt_u1 = exp.DataType.build("UNION(a INT, b VARCHAR)", dialect="duckdb")
    dt_u2 = exp.DataType.build("UNION(a INT, c VARCHAR)", dialect="duckdb")
    assert type_align._list_compatible(con, dt_f2, dt_f3) is False
    assert type_align._list_compatible(con, dt_f3, dt_f2) is False
    assert type_align._union_compatible(con, dt_u1, dt_u2) is False
    assert type_align._union_compatible(con, dt_u2, dt_u1) is False
    assert type_align._union_compatible(con, dt_u1, dt_u1) is True
    assert type_align._children_compatible(con, [dt_int, dt_int], [dt_int], 1) is False
    assert type_align._children_compatible(con, [dt_int], [dt_int, dt_int], 1) is False
    assert type_align._children_compatible(con, [], [dt_int], 1) is False
    assert type_align._children_compatible(con, [dt_int], [], 1) is False

    proj = type_align.union_proj_exprs(
        {"a": ("a", "INTEGER"), "b": ("b", "VARCHAR"), "c": ("c", "DOUBLE"), "d": ("d", "VARCHAR")},
        [("a", "INTEGER"), ("B", "VARCHAR"), ("c", "BIGINT")],
    )
    assert proj == ['"a"', '"B" AS "b"', 'TRY_CAST("c" AS DOUBLE) AS "c"', 'NULL::VARCHAR AS "d"']
    proj_ovr = type_align.union_proj_exprs(
        {"uid": ("uid", "BIGINT")}, [("other", "BIGINT")], col_override=("uid", "other", "BIGINT")
    )
    assert proj_ovr == ['"other" AS "uid"']
    assert '"0_col"' in type_align.deterministic_synth_uid_expr([("0_col", "INT"), ("__fuse_uid", "INT")])
    type_align.drop_temp_views(None, ["v_noop"])

    con.execute(
        "CREATE TABLE ta_u1 (__fuse_uid INT, source_dataset VARCHAR, a INT, b INT); INSERT INTO ta_u1 VALUES (9, 's1', 1, 2); "
        "CREATE TABLE ta_s_only (source_dataset VARCHAR); INSERT INTO ta_s_only VALUES ('s1');"
    )
    tgts, _ = type_align.project_union_targets(
        con, {"u1": "ta_u1"}, {"u1": type_align.describe_cols_types(con, "ta_u1")}, synth_uid=True
    )
    assert list(tgts["u1"].columns) == ["__fuse_uid", "a", "b"]
    tgts_so, _ = type_align.project_union_targets(
        con, {"s": "ta_s_only"}, {"s": [("source_dataset", "VARCHAR")]}, synth_uid=True
    )
    assert "source_dataset" in tgts_so["s"].columns


def test_type_align_prepare_widened_views_identical_three_sources_and_uid_order(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify prepare_widened_multisource_views handles 0/1/2 identical tables, 3-table dedupe cache continue, and ordered UID overrides."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE tw_id1 (a_id INT, fn VARCHAR); INSERT INTO tw_id1 VALUES (1, 'A'); "
        "CREATE TABLE tw_id2 (a_id INT, fn VARCHAR); INSERT INTO tw_id2 VALUES (2, 'B'); "
        "CREATE TABLE tw_one_src (a_id INT, source_dataset VARCHAR); INSERT INTO tw_one_src VALUES (1, 's1'); "
        "CREATE TABLE tw_z (z_id BIGINT, fn VARCHAR); INSERT INTO tw_z VALUES (3, 'C'); "
        "CREATE TABLE tw_case (person_id INT, origin VARCHAR, fn VARCHAR); INSERT INTO tw_case VALUES (4, 'o1', 'D');"
    )
    tv_empty: list[str] = []
    assert type_align.prepare_widened_multisource_views(con, {}, tv_empty) == {}
    assert type_align.prepare_widened_multisource_views(con, {"a": "tw_one_src"}, tv_empty) == {"a": "tw_one_src"}
    assert type_align.prepare_widened_multisource_views(con, {"a": "tw_id1", "b": "tw_id2"}, tv_empty) == {
        "a": "tw_id1",
        "b": "tw_id2",
    }
    assert tv_empty == []

    # 3 tables where first two share physical table and third is distinct (kills continue -> break)
    tv3: list[str] = []
    out3 = type_align.prepare_widened_multisource_views(con, {"a": "tw_id1", "b": "tw_id1", "c": "tw_z"}, tv3)
    assert out3["a"] == out3["b"]
    assert set(out3) == {"a", "b", "c"}
    assert len(tv3) == 2

    # Ordered UID overrides: a_id < m_id < z_id in both (INT, BIGINT) and (BIGINT, INT) orders + custom source_dataset_column_name
    for tbl_map, srcs in (
        (
            {"a": "tw_id1", "b": "tw_z"},
            [{"name": "a", "unique_id_col": "a_id"}, {"name": "b", "unique_id_col": "z_id"}],
        ),
        (
            {"b": "tw_z", "a": "tw_id1"},
            [{"name": "b", "unique_id_col": "z_id"}, {"name": "a", "unique_id_col": "a_id"}],
        ),
    ):
        tv_o: list[str] = []
        out_o = type_align.prepare_widened_multisource_views(con, tbl_map, tv_o, cfg={"sources": srcs}, uid_col="m_id")
        assert len(tv_o) == 2
        assert dict(type_align.describe_cols_types(con, out_o["a"]))["m_id"] == "BIGINT"
        assert dict(type_align.describe_cols_types(con, out_o["b"]))["m_id"] == "BIGINT"
        type_align.drop_temp_views(con, tv_o)

    tv_c: list[str] = []
    out_c = type_align.prepare_widened_multisource_views(
        con,
        {"c1": "tw_case", "c2": "tw_z"},
        tv_c,
        cfg={
            "source_dataset_column_name": "origin",
            "sources": [{"name": "c1", "unique_id_col": "person_id"}, {"name": "c2", "unique_id_col": "z_id"}],
        },
        uid_col="Person_ID",
    )
    cols_c = dict(type_align.describe_cols_types(con, out_c["c1"]))
    assert "person_id" in cols_c
    assert cols_c["person_id"] == "BIGINT"
    assert "origin" not in cols_c
    # Both tables contain 'id', but source b specifies unique_id_col='b_id' -> cfg_src_uids must trigger override only for b
    con.execute(
        "CREATE TABLE tw_both_a (id INT, fn VARCHAR); CREATE TABLE tw_both_b (id INT, b_id BIGINT, fn VARCHAR);"
    )
    ovrs, pk_t = type_align._widened_uid_overrides(
        con,
        {"a": "tw_both_a", "b": "tw_both_b"},
        {"a": [("id", "INTEGER"), ("fn", "VARCHAR")], "b": [("id", "INTEGER"), ("b_id", "BIGINT"), ("fn", "VARCHAR")]},
        {"sources": [{"name": "a", "unique_id_col": "id"}, {"name": "b", "unique_id_col": "b_id"}]},
        "id",
    )
    assert ovrs == {"b": ("b_id", "BIGINT")}
    assert pk_t == "BIGINT"
    type_align.drop_temp_views(con, [*tv3, *tv_c])


def test_charts_unlinkables_and_aligned_completeness(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    import importlib

    _aligned_completeness_tables = importlib.import_module(
        "fused_engine.splink_layer.charts"
    )._aligned_completeness_tables
    generate_unlinkables_chart = importlib.import_module("fused_engine.splink_layer.charts").generate_unlinkables_chart
    import splink.comparison_library as cl
    from splink import DuckDBAPI, Linker

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE ul (unique_id VARCHAR, first_name VARCHAR); INSERT INTO ul VALUES ('1', 'a');")
    api = DuckDBAPI(connection=con)
    linker = Linker(
        api.register(con.table("ul"), table_name="ul_reg"),
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("first_name")]},
    )

    res = generate_unlinkables_chart(linker, max_rows=10, seed=42)
    assert res is not None

    con.execute("CREATE TABLE c1 (unique_id VARCHAR, a VARCHAR); INSERT INTO c1 VALUES ('1', 'x');")
    con.execute("CREATE TABLE c2 (unique_id VARCHAR, b VARCHAR); INSERT INTO c2 VALUES ('2', 'y');")
    tv: list[str] = []
    res2 = _aligned_completeness_tables(con, ["c1", "c2"], "tmp", tv)
    assert len(res2) == 2


def test_type_align_widen_type(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    import importlib

    widen_type = importlib.import_module("fused_engine.splink_layer.type_align").widen_type
    widened_union_cols = importlib.import_module("fused_engine.splink_layer.type_align").widened_union_cols
    con = ephemeral_duckdb_con
    _ = widen_type(con, "UNION(a VARCHAR, b BIGINT)", "BIGINT")
    res = widened_union_cols(con, ["a", "b"], {"a": [("x", "SQLNULL")], "b": [("x", "SQLNULL")]})
    assert res["x"][1] == "SQLNULL"


def test_type_align_edge_widening_and_uid_overrides(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill type_align shard 0/2 mutants for null-array sanitization, union alias/struct compatibility, proj identity, source_dataset fallback, and ordered PK overrides."""
    con = ephemeral_duckdb_con

    assert type_align.widen_type(con, "NULL", "SQLNULL[]") == "VARCHAR[]"
    assert (
        type_align.widen_type(con, "UNION(a INT4, b TEXT)", "UNION(a INTEGER, b VARCHAR)")
        == "UNION(a INTEGER, b VARCHAR)"
    )
    assert type_align.widen_type(con, "STRUCT(u UNION(a INT))", "STRUCT(u INT)") == "VARCHAR"

    c1, c2 = "First_Name", "".join(["First", "_Name"])
    assert type_align.union_proj_exprs({c1.lower(): (c1, "VARCHAR")}, [(c2, "VARCHAR")]) == [f'"{c1}"']

    con.execute("CREATE TABLE ta_sd (source_dataset VARCHAR); CREATE TABLE tb_sd (source_dataset VARCHAR);")
    _tgts, ucols = type_align.project_union_targets(
        con,
        {"a": "ta_sd", "b": "tb_sd"},
        {"a": [("source_dataset", "VARCHAR")], "b": [("source_dataset", "VARCHAR")]},
        synth_uid=True,
    )
    assert "source_dataset" in ucols

    con.execute("CREATE TABLE pk_b (id_b INT, name VARCHAR); INSERT INTO pk_b VALUES (1, 'Ada');")
    con.execute("CREATE TABLE pk_c (id_c VARCHAR, name VARCHAR); INSERT INTO pk_c VALUES ('x2', 'Bob');")
    tv: list[str] = []
    vmap = type_align.prepare_widened_multisource_views(
        con,
        {"a": "pk_b", "b": "pk_c"},
        tv,
        cfg={"sources": [{"name": "a", "unique_id_col": "id_b"}, {"name": "b", "unique_id_col": "id_c"}]},
        uid_col="id_a",
    )
    assert "id_a" in dict(type_align.describe_cols_types(con, vmap["a"]))
    assert con.execute(f"SELECT id_a FROM {vmap['b']}").fetchall() == [("x2",)]
    type_align.drop_temp_views(con, tv)
