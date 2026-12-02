"""Unit tests for Splink Layer EM training, Dirichlet m-estimation, prior estimation, blocking analysis, and charts."""

from __future__ import annotations

import math
import tempfile
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
import splink.comparison_library as cl
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from fused_engine.splink_layer import _compat, predict, training

if TYPE_CHECKING:
    import duckdb


def test_dirichlet_shrinkage_prior_preserves_default_m_probabilities(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify estimate_m_from_pairwise_labels preserves default m-probability prior instead of uniform 0.5 collapse."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_dirichlet (unique_id INT, fn VARCHAR); "
        "INSERT INTO df_dirichlet VALUES (1, 'Alice'), (2, 'Alice'); "
        "CREATE TABLE labels_dirichlet (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO labels_dirichlet VALUES (1, 2, 1.0);"
    )
    linker = predict.create_splink_linker(con, "df_dirichlet", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
    exact_lvl = linker._settings_obj.comparisons[0].comparison_levels[1]
    assert _compat.safe_level_probabilities(exact_lvl, raw=False)[0] == 0.95
    assert _compat.safe_level_probabilities(exact_lvl, raw=True)[0] is None

    # Act
    training.estimate_m_from_pairwise_labels(linker, "labels_dirichlet", alpha_0=20.0)
    m_est = _compat.safe_level_probabilities(exact_lvl)[0]

    # Assert
    assert m_est is not None
    assert m_est > 0.9


def test_unlinkables_chart_cleans_up_splink_tables(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify generate_unlinkables_chart drops internal __splink__df_self_link_% and __splink__blocked_id_pairs_% tables."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE df_unlink (unique_id INT, fn VARCHAR); INSERT INTO df_unlink VALUES (1, 'Alice'), (2, 'Bob'), (3, 'Charlie');")
    linker = predict.create_splink_linker(con, "df_unlink", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)

    # Act
    chart = training.generate_unlinkables_chart(linker)
    remaining = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__df_self_link_%' OR table_name LIKE '__splink__blocked_id_pairs_%'").fetchall()]

    # Assert
    assert isinstance(chart, dict)
    assert remaining == []


def test_chart_cleanup_keeps_other_jobs_splink_tables(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """A UI chart call must only drop tables it created, not a concurrent job's __splink__* tables on the shared DB."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE df_keep (unique_id INT, fn VARCHAR); INSERT INTO df_keep VALUES (1, 'Alice'), (2, 'Bob'), (3, 'Charlie');")
    for tbl_name in ("__splink__df_predict_job123", "__splink__input_table_job123", "__splink__df_self_link_job123"):
        con.execute(f'CREATE TABLE "{tbl_name}" AS SELECT 1 AS x')
    linker = predict.create_splink_linker(con, "df_keep", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)

    # Act
    training.generate_unlinkables_chart(linker)
    kept = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '%job123'").fetchall()}

    # Assert
    assert kept == {"__splink__df_predict_job123", "__splink__input_table_job123", "__splink__df_self_link_job123"}


def test_estimate_probability_deterministic_rule_dict_and_cleanup(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify estimate_probability_two_random_records_match handles single dict rules without key iteration crash and cleans up tables."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE df_prior (unique_id INT, fn VARCHAR); INSERT INTO df_prior VALUES (1, 'Alice'), (2, 'Alice'), (3, 'Bob');")

    # Act
    prob = training.estimate_probability_two_random_records_match(con, "df_prior", {"rule_sql": "fn_l = fn_r"})
    zero_prob = training.estimate_probability_two_random_records_match(con, "df_prior", "1 = 0")
    remaining = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name = 'result_df' OR table_name LIKE '__splink__df_count_%' OR table_name LIKE '__splink__input_table_%'").fetchall()]
    validated_linker = predict.create_splink_linker(con, "df_prior", {"link_type": "dedupe_only", "probability_two_random_records_match": zero_prob, "comparisons": [cl.ExactMatch("fn")]}, validate_settings=True)

    # Assert
    assert prob > 0.1
    assert zero_prob == pytest.approx(1e-9)
    assert remaining == []
    assert validated_linker is not None


def test_histogram_temp_tables_and_input_views_cleaned_up(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify generate_splink_match_weights_histogram cleans up lnk input tables and Splink histogram temp tables."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE scored_hist (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_hist VALUES (1, 2, 3.2), (2, 3, -1.5);")

    # Act
    hist = training.generate_splink_match_weights_histogram(con, "scored_hist")
    remaining = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__input_table_%' OR table_name LIKE '__splink__df_hist_%' OR table_name LIKE '__splink__df_min_max_%'").fetchall()]

    # Assert
    assert isinstance(hist, dict)
    assert remaining == []


def test_unlinkables_chart_reservoir_sampling_collision_and_cleanup(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify generate_unlinkables_chart uses unique input views on sampling, cleans up slnk tables, and keeps caller linker runnable."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE df_unlink_sample (unique_id INT, fn VARCHAR);")
    for idx in range(50):
        con.execute(f"INSERT INTO df_unlink_sample VALUES ({idx}, 'Person_{idx % 10}');")
    linker = predict.create_splink_linker(con, "df_unlink_sample", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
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


def test_unnormalized_blocking_rules_across_training_and_blocking_analysis(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify unnormalized blocking rules with _l/_r suffixes are accepted by EM, count comparisons, n_largest_blocks, and probability estimation."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE df_rules (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO df_rules VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Smith'), (3, 'Bob', 'Jones');")
    linker = predict.create_splink_linker(con, "df_rules", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn"), cl.ExactMatch("sn")]}, validate_settings=False)

    # Act
    counts = training.count_splink_comparisons_from_blocking_rules(con, ["df_rules"], ["fn_l = fn_r"])
    largest = training.compute_splink_n_largest_blocks(con, "df_rules", "fn_l = fn_r", "fn IS NOT NULL", 1)
    leaked_largest = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_fuse_sk_%'").fetchall() if r[0] not in _compat.splink_table_names(linker)]
    before_em = _compat.splink_table_names(linker)
    training.estimate_parameters_using_expectation_maximisation(linker, "fn_l = fn_r")
    exact_lvl = linker._settings_obj.comparisons[0].comparison_levels[1]
    leaked_em = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'").fetchall() if r[0] not in before_em]

    con.execute('CREATE TEMP TABLE "__splink__tmp_cache_1" AS SELECT 1 AS x')
    linker._db_api._created_tables.add("__splink__tmp_cache_1")
    linker._intermediate_table_cache["__splink__tmp_cache"] = linker._table_to_splink_dataframe("__splink__tmp_cache", "__splink__tmp_cache_1")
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


def test_dirichlet_shrinkage_exception_restores_priors(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify estimate_m_from_pairwise_labels restores saved priors when an exception occurs."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_err (unique_id INT, fn VARCHAR); "
        "INSERT INTO df_err VALUES (1, 'Alice'), (2, 'Alicia'); "
        "CREATE TABLE labels_err (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO labels_err VALUES (1, 2, 1.0);"
    )
    linker = predict.create_splink_linker(con, "df_err", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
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
    linker = predict.create_splink_linker(con, "df_fix", {"link_type": "dedupe_only", "comparisons": [cl.LevenshteinAtThresholds("fn", [1, 2])]}, validate_settings=False)
    comp = linker._settings_obj.comparisons[0]
    exact_lvl = comp.comparison_levels[1]
    _compat.set_level_probability(exact_lvl, "m", 0.95)
    exact_lvl._fix_m_probability = True

    # Act
    training.estimate_m_from_pairwise_labels(linker, "labels_fix")

    # Assert
    assert exact_lvl.m_probability == 0.95


def test_compute_splink_n_largest_blocks_asymmetric_multi_table(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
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
    largest = training.compute_splink_n_largest_blocks(con, ["asym_l", "asym_r"], "l.fn = r.forename", "l.fn IS NOT NULL AND r.forename IS NOT NULL", 1)
    names = [name for name, _ in largest]

    # Assert
    assert "Alice" in names
    assert "Bob" in names
    assert "None" not in names
    assert "NULL" not in names


def test_dirichlet_shrinkage_per_comparison_null_counts_and_scoped_cleanup(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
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
    linker = predict.create_splink_linker(con, "df_null_m", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn"), cl.LevenshteinAtThresholds("sn", [1, 2])]}, validate_settings=False)
    sn_comp = linker._settings_obj.comparisons[1]
    fixed_lvl = sn_comp.comparison_levels[1]
    _compat.set_level_probability(fixed_lvl, "m", 0.8)
    fixed_lvl._fix_m_probability = True
    unfixed_lvl = sn_comp.comparison_levels[2]
    prior_m = _compat.safe_level_probabilities(unfixed_lvl, raw=False)[0]
    assert prior_m is not None
    free_prior_total = sum(float(_compat.safe_level_probabilities(lv, raw=False)[0] or 0.0) for lv in sn_comp.comparison_levels if not lv.is_null_level and lv is not fixed_lvl)

    # Act
    training.estimate_m_from_pairwise_labels(linker, "lbl_null_m", alpha_0=20.0)
    remaining_mu = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__m_u_counts%'").fetchall()]

    con.execute("INSERT INTO lbl_null_m VALUES (3, 4, 1.0);")
    linker2 = predict.create_splink_linker(con, "df_null_m", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn"), cl.LevenshteinAtThresholds("sn", [1, 2])]}, validate_settings=False)
    sn2_exact = linker2._settings_obj.comparisons[1].comparison_levels[1]
    prior_sn2 = float(_compat.safe_level_probabilities(sn2_exact, raw=False)[0] or 0.95)
    training.estimate_m_from_pairwise_labels(linker2, "lbl_null_m", alpha_0=20.0)

    # Assert
    assert _compat.safe_level_probabilities(unfixed_lvl)[0] == pytest.approx(0.2 * prior_m / free_prior_total)
    assert sum(float(_compat.safe_level_probabilities(lv)[0] or 0.0) for lv in sn_comp.comparison_levels if not lv.is_null_level) == pytest.approx(1.0)
    assert remaining_mu == ["__splink__m_u_counts_otherjob"]
    expected = (20.0 * prior_sn2) / 21.0
    assert _compat.safe_level_probabilities(sn2_exact)[0] == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize(
    "fixed_values",
    [(1.01, None), (-0.01, None), (0.0, None), (1.0, None), (1e-7, None), (1.0 - 1e-7, None), (float("nan"), None), (float("inf"), None), (True, None), (0.6, 0.6), (0.6, 0.2)],
    ids=["over-one", "negative", "zero", "one", "below-eps", "above-1-minus-eps", "nan", "inf", "bool", "sum-over-one", "all-fixed-under-one"],
)
def test_dirichlet_shrinkage_rejects_invalid_fixed_m_probabilities(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, fixed_values: tuple[Any, Any]) -> None:
    """Verify estimate_m_from_pairwise_labels rejects invalid, non-finite, bool, out-of-bounds, and non-unit fixed m vectors."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE OR REPLACE TABLE df_inv_fix (unique_id INT, fn VARCHAR); "
        "INSERT INTO df_inv_fix VALUES (1, 'Alice'), (2, 'Alice'); "
        "CREATE OR REPLACE TABLE lbl_inv_fix (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_inv_fix VALUES (1, 2, 1.0);"
    )
    linker = predict.create_splink_linker(con, "df_inv_fix", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
    levels = [lv for lv in linker._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    for lv, prob in zip(levels, fixed_values, strict=True):
        if prob is not None:
            _compat.set_level_probability(lv, "m", prob)
            lv._fix_m_probability = True
    with pytest.raises(ValueError, match="Fixed m probabilities"):
        training.estimate_m_from_pairwise_labels(linker, "lbl_inv_fix")


def test_dirichlet_shrinkage_ieee_sum_near_boundary_projection_charts_and_save_reload(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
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
    lnk_ieee = predict.create_splink_linker(con, "df_bndry", {"link_type": "dedupe_only", "comparisons": [cl.LevenshteinAtThresholds("fn", [1])]}, validate_settings=False)
    ieee_lvs = [lv for lv in lnk_ieee._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    for lv, p in zip(ieee_lvs, (0.34, 0.56, 0.1), strict=True):
        _compat.set_level_probability(lv, "m", p)
        lv._fix_m_probability = True
    training.estimate_m_from_pairwise_labels(lnk_ieee, "lbl_bndry")
    assert [float(lv.m_probability or 0.0) for lv in ieee_lvs] == pytest.approx([0.34, 0.56, 0.1])

    # 2. Insufficient residual mass for 2 unfixed levels (1 - 0.9999985 = 1.5e-6 < 2e-6) must raise
    lnk_tight = predict.create_splink_linker(con, "df_bndry", {"link_type": "dedupe_only", "comparisons": [cl.LevenshteinAtThresholds("fn", [1])]}, validate_settings=False)
    tight_lvs = [lv for lv in lnk_tight._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    _compat.set_level_probability(tight_lvs[0], "m", 1.0 - 1.5e-6)
    tight_lvs[0]._fix_m_probability = True
    with pytest.raises(ValueError, match="Fixed m probabilities"):
        training.estimate_m_from_pairwise_labels(lnk_tight, "lbl_bndry")

    # 3. Near-boundary fixed=0.999995 with free priors (0.9, 0.1) -> bounded simplex [0.999995, 4e-6, 1e-6]
    lnk_proj = predict.create_splink_linker(con, "df_bndry", {"link_type": "dedupe_only", "comparisons": [cl.LevenshteinAtThresholds("fn", [1])]}, validate_settings=False)
    proj_lvs = [lv for lv in lnk_proj._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    _compat.set_level_probability(proj_lvs[0], "m", 0.999995)
    proj_lvs[0]._fix_m_probability = True
    _compat.set_level_probability(proj_lvs[1], "m", 0.9)
    _compat.set_level_probability(proj_lvs[2], "m", 0.1)
    for lv in proj_lvs:
        _compat.set_level_probability(lv, "u", 1.0 / 3.0)
    training.estimate_m_from_pairwise_labels(lnk_proj, "lbl_bndry", alpha_0=20.0)

    got_m = [float(lv.m_probability or 0.0) for lv in proj_lvs]
    assert got_m == pytest.approx([0.999995, 4e-6, 1e-6], abs=1e-12)
    assert sum(got_m) == pytest.approx(1.0, abs=1e-12)
    assert all(p >= training.PROB_EPSILON for p in got_m)
    assert float(proj_lvs[1]._trained_m_probabilities[-1]["probability"]) == pytest.approx(4e-6, abs=1e-12)
    assert float(proj_lvs[2]._trained_m_probabilities[-1]["probability"]) == pytest.approx(1e-6, abs=1e-12)
    charts = training.generate_model_charts(lnk_proj)
    assert "match_weights_chart" in charts
    saved = _clamp_settings_probabilities(lnk_proj.misc.save_model_to_json())
    saved_m = [float(lv["m_probability"]) for lv in saved["comparisons"][0]["comparison_levels"] if not lv.get("is_null_level")]
    assert saved_m == pytest.approx([0.999995, 4e-6, 1e-6], abs=1e-12)

    # 4. Direct clamp_linker_probabilities preserves bounded residual simplex
    _compat.set_level_probability(proj_lvs[1], "m", 9e-7)
    _compat.set_level_probability(proj_lvs[2], "m", 1e-7)
    training.clamp_linker_probabilities(lnk_proj)
    assert [float(lv.m_probability or 0.0) for lv in proj_lvs] == pytest.approx([0.999995, 4e-6, 1e-6], abs=1e-12)

    # 5. Unfixed level holding Splink LEVEL_NOT_OBSERVED_TEXT alongside 0.0 or 5e-6 still projects cleanly
    proj_lvs[1]._m_probability = 0.0
    proj_lvs[2]._m_probability = "level not observed in training dataset"
    training.clamp_linker_probabilities(lnk_proj)
    got_lno_zero = [float(lv.m_probability or 0.0) for lv in proj_lvs]
    assert sum(got_lno_zero) == pytest.approx(1.0, abs=1e-12)
    assert all(p >= training.PROB_EPSILON for p in got_lno_zero)
    assert "match_weights_chart" in training.generate_model_charts(lnk_proj)

    proj_lvs[1]._m_probability = 5e-6
    proj_lvs[2]._m_probability = "level not observed in training dataset"
    training.clamp_linker_probabilities(lnk_proj)
    assert [float(lv.m_probability or 0.0) for lv in proj_lvs] == pytest.approx([0.999995, 4e-6, 1e-6], abs=1e-12)


def test_custom_unique_id_labels_aliasing_for_m_and_eval(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch) -> None:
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
    linker = predict.create_splink_linker(con, "df_cust_uid", {"link_type": "dedupe_only", "unique_id_column_name": "person_id", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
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


def test_estimate_prior_multisource_custom_uid_and_fuse_uid_fallback(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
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
    p_custom = training.estimate_probability_two_random_records_match(con, "src_m1", "fn_l = fn_r", input_tables={"m1": "src_m1", "m2": "src_m2"}, link_type="link_only", unique_id_column_name="person_id")
    p_proj = training.estimate_probability_two_random_records_match(con, "src_diff1", "fn_l = fn_r", input_tables={"d1": "src_diff1", "d2": "src_diff2"}, link_type="link_only")
    leaked = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name = 'result_df'").fetchall()]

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
    p_common = training.estimate_probability_two_random_records_match(con, "asym_p1", ["l.fn = r.fn", "l.email = r.email"], input_tables={"p1": "asym_p1", "p2": "asym_p2"}, link_type="link_only")
    p_synth = training.estimate_probability_two_random_records_match(con, "asym_u1", ["l.fn = r.fn", "l.phone = r.phone"], input_tables={"u1": "asym_u1", "u2": "asym_u2"}, link_type="link_only")
    leaked = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name = 'result_df'").fetchall()]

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
    c_ld = training.count_splink_comparisons_from_blocking_rules(con, ["lt_a", "lt_b"], ["l.fn = r.fn"], link_type="link_dedupe")
    c_up = training.count_splink_comparisons_from_blocking_rules(con, ["lt_a", "lt_b"], ["l.fn = r.fn"], link_type="LINK_AND_DEDUPE")
    c_lo = training.count_splink_comparisons_from_blocking_rules(con, ["lt_a", "lt_b"], ["l.fn = r.fn"], link_type="LINK_ONLY")
    c_de = training.count_splink_comparisons_from_blocking_rules(con, ["lt_a", "lt_b"], ["l.fn = r.fn"], link_type="dedupe")
    m_ld = training.compute_splink_pairwise_truth_metrics(con, "lt_scored", "lt_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="link_dedupe")
    m_up = training.compute_splink_pairwise_truth_metrics(con, "lt_scored", "lt_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="LINK_AND_DEDUPE")
    m_lo = training.compute_splink_pairwise_truth_metrics(con, "lt_scored", "lt_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="LINK_ONLY")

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
    cfg = {"link_type": "link_only", "unique_id_column_name": "person_id", "source_dataset_column_name": "src_origin", "comparisons": [cl.ExactMatch("fn")]}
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


def test_training_splits_top_level_or_blocking_rules_without_cartesian(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify training reuses _build_blocking_rule_creator to split OR rules across count, prior, and EM without cartesian joins."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE or_trn (unique_id INT, zip VARCHAR, city VARCHAR, tags VARCHAR[]); "
        "INSERT INTO or_trn VALUES (1, '10001', 'NY', ['a']), (2, '10001', 'NY', ['a']), (3, '20002', 'LA', ['b']), (4, '30003', 'LA', ['b']), (5, '40004', 'SF', ['c']);"
    )
    disj_rule = "l.zip = r.zip OR array_has_any(l.tags, r.tags)"
    linker = predict.create_splink_linker(con, "or_trn", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("zip"), cl.ExactMatch("city")]}, validate_settings=False)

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


def test_match_weights_histogram_empty_raises_and_avoids_tempdir(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify generate_splink_match_weights_histogram raises ValueError on empty weights and runs without TemporaryDirectory."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE empty_mwh (match_weight DOUBLE); INSERT INTO empty_mwh VALUES (NULL);")
    monkeypatch.setattr(tempfile, "TemporaryDirectory", MagicMock(side_effect=AssertionError("TemporaryDirectory should not be used")))

    # Act / Assert
    with pytest.raises(ValueError, match="zero non-null match weights"):
        training.generate_splink_match_weights_histogram(con, "empty_mwh")
    spec = training.generate_splink_match_weights_histogram(con, "SELECT 2.5 AS match_weight UNION ALL SELECT -1.0 AS match_weight")
    leaked = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fused_mwh_%' OR table_name LIKE '__splink__%'").fetchall()]
    assert "encoding" in spec
    assert leaked == []


def test_exploratory_completeness_display_names_and_profile_column_sampling_cleanup(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify multi-source completeness display names, profile_columns scalar/AST guards, and reservoir cleanup."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE src_a (unique_id INT, first_name VARCHAR, age INT, __row INT); INSERT INTO src_a VALUES (1, 'Alice', 30, 1), (2, NULL, 25, 2);")
    con.execute("CREATE TABLE src_b (unique_id INT, first_name VARCHAR, city VARCHAR); INSERT INTO src_b VALUES (1, 'Bob', 'NYC');")
    rows = ", ".join(f"({idx}, 'Name{idx % 7}', {20 + idx}, NULL)" for idx in range(1, 26))
    con.execute(f"CREATE TABLE prof_tbl (unique_id INT, first_name VARCHAR, age INT, empty_col VARCHAR); INSERT INTO prof_tbl VALUES {rows};")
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
    comp_spec = training.generate_splink_completeness_chart(con, ["src_a", "src_b"], display_names=["Customers' A", "Orders"])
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


def test_dirichlet_shrinkage_reused_linker_fixed_absorb_and_trained_m_sync(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch) -> None:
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

    monkeypatch.setattr(linker.training, "estimate_m_from_pairwise_labels", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        training.estimate_m_from_pairwise_labels(linker, "lbl_reuse", alpha_0=20.0)
    assert fn_levels[0].m_probability == pytest.approx(m0_exact)
    assert fn_levels[0]._trained_m_probabilities == saved_trained_before_err
    monkeypatch.undo()

    # Act: Reused EM linker where 0 hits land on exact (c_0 = 0) and 1 hit lands on lev1 (c_1 = 1, n_c = 1)
    training.estimate_m_from_pairwise_labels(linker, "lbl_reuse", alpha_0=20.0)
    shrunk_exact = float(fn_levels[0].m_probability or 0.0)
    shrunk_lev1 = float(fn_levels[1].m_probability or 0.0)
    training.estimate_u_using_random_sampling(linker, max_pairs=100, seed=42)
    charts = training.generate_model_charts(linker)

    # Fixed exact level absorbs 100% of positive hits (n_c = 1, unfixed c_k = 0)
    con.execute("CREATE TABLE lbl_exact_hit (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); INSERT INTO lbl_exact_hit VALUES (3, 4, 1.0);")
    linker_fix = predict.create_splink_linker(con, "df_reuse", {"link_type": "dedupe_only", "comparisons": [cl.LevenshteinAtThresholds("fn", [1, 2])]}, validate_settings=False)
    fix_levels = [lv for lv in linker_fix._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    _compat.set_level_probability(fix_levels[0], "m", 0.95)
    fix_levels[0]._fix_m_probability = True
    reg_unfixed = float(_compat.safe_level_probabilities(fix_levels[1], raw=False)[0] or 0.0)
    unfixed_sum = sum(float(_compat.safe_level_probabilities(lv, raw=False)[0] or 0.0) for lv in fix_levels[1:])
    training.estimate_m_from_pairwise_labels(linker_fix, "lbl_exact_hit", alpha_0=20.0)

    linker_mle = predict.create_splink_linker(con, "df_reuse", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
    mle_levels = [lv for lv in linker_mle._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    training.estimate_m_from_pairwise_labels(linker_mle, "lbl_exact_hit", alpha_0=0.0)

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


def test_pairwise_truth_metrics_single_dedupe_ignores_provenance_source_dataset(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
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
    metrics = training.compute_splink_pairwise_truth_metrics(con, "hosp_scored", "hosp_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="dedupe_only", single_dedupe=True, threshold_weight=0.0)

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
def test_dirichlet_shrinkage_simplex_normalization_property(p0: float, p1: float, p2: float, c0: int, c1: int, c2: int) -> None:
    """Verify _apply_dirichlet_m_shrinkage normalizes unfixed priors and posterior onto residual simplex mass (#21)."""
    # Arrange
    lv0 = MagicMock(_fix_m_probability=False, comparison_vector_value=2, is_null_level=False, _comparison_level_dict={})
    lv1 = MagicMock(_fix_m_probability=False, comparison_vector_value=1, is_null_level=False, _comparison_level_dict={})
    lv2 = MagicMock(_fix_m_probability=False, comparison_vector_value=0, is_null_level=False, _comparison_level_dict={})
    comp = MagicMock(output_column_name="fn")
    n_tot = float(c0 + c1 + c2)

    # Act
    training._apply_dirichlet_m_shrinkage([comp], [[lv0, lv1, lv2]], [[p0, p1, p2]], has_mu=True, level_counts={("fn", 2): float(c0), ("fn", 1): float(c1), ("fn", 0): float(c2)}, comp_counts={"fn": n_tot}, pos_cnt=int(n_tot), alpha_0=20.0)
    out = [float(lv._m_probability) for lv in (lv0, lv1, lv2)]

    # Assert
    assert sum(out) == pytest.approx(1.0, abs=5e-6)


def test_truth_space_float32_drift_pr_auc_ties_ht_greatest_and_ubigint_holdout(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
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
    lnk = predict.create_splink_linker(con, "ub_src", {"link_type": "dedupe_only", "probability_two_random_records_match": 0.2, "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
    tie_a = [{"truth_threshold": 1.0, "recall": 0.5, "precision": 1.0, "tp": 1.0, "fp": 0.0}, {"truth_threshold": 1.0, "recall": 1.0, "precision": 0.5, "tp": 2.0, "fp": 2.0}]
    tie_b = list(reversed(tie_a))
    p_zero_recs = [{"truth_threshold": -12.0, "f1": 0.0, "accuracy": 0.0, "p": 0.0, "n": 4.0, "tp": 0.0, "fp": 4.0}, {"truth_threshold": 3.5, "f1": 0.0, "accuracy": 0.75, "p": 0.0, "n": 4.0, "tp": 0.0, "fp": 1.0}]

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
    assert training._compute_pr_auc(tie_a) == pytest.approx(0.75)
    assert m_pzero["optimal_threshold_weight"] == pytest.approx(3.5)
    assert len(ho_recs) == 2
    assert ho_metrics["f1"] == pytest.approx(1.0)


def test_prior_estimation_multisource_edge_denominators_and_3source_largest_blocks(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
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
    lnk = predict.create_splink_linker(con, "pr_one", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
    lnk._settings_obj._probability_two_random_records_match = float("nan")
    lvl = lnk._settings_obj.comparisons[0].comparison_levels[1]
    lvl._m_probability = True

    # Act
    p_1_0 = training.estimate_probability_two_random_records_match(con, "pr_one", "l.fn = r.fn", input_tables={"a": "pr_one", "b": "pr_empty"}, link_type="link_only")
    p_0_3_3 = training.estimate_probability_two_random_records_match(con, "pr_empty", "l.fn = r.fn", input_tables={"e": "pr_empty", "t1": "pr_t1", "t2": "pr_t2"}, link_type="link_only")
    p_dedupe = training.estimate_probability_two_random_records_match(con, "pr_t1", "l.fn = r.fn", input_tables={"t1": "pr_t1", "t2": "pr_t2"}, link_type="dedupe_only")
    blocks_3 = training.compute_splink_n_largest_blocks(con, ["sk3_a", "sk3_b", "sk3_c"], "l.city = r.city", "city IS NOT NULL", 1, link_type="link_only")
    training.clamp_linker_probabilities(lnk)

    # Assert
    assert p_1_0 == pytest.approx(1e-9)
    assert p_0_3_3 == pytest.approx(2.0 / 9.0)
    assert p_dedupe == pytest.approx(3.0 / 15.0)
    assert blocks_3 == [("Paris", 2)]
    assert lnk._settings_obj._probability_two_random_records_match != pytest.approx(1.0 - 1e-9)
    assert lvl._m_probability is True


@given(
    weights=st.lists(st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False), min_size=1, max_size=50),
    scale=st.floats(min_value=0.05, max_value=50.0, allow_nan=False, allow_infinity=False),
    raw_prop=st.floats(min_value=1e-9, max_value=1e6, allow_nan=False, allow_infinity=False),
)
@hyp_settings(max_examples=40, deadline=None)
def test_kish_neff_and_ipw_weight_properties(weights: list[float], scale: float, raw_prop: float) -> None:
    """Verify Kish n_eff scale-invariance & Cauchy-Schwarz bounds and IPW winsorization/monotonicity invariants."""
    # Act
    neff = training.compute_kish_neff(weights)
    neff_scaled = training.compute_kish_neff([w * scale for w in weights])
    neff_equal = training.compute_kish_neff([scale] * len(weights))
    w_clamped = training.compute_ipw_weight(propensity=raw_prop)

    # Assert
    assert 1.0 - 1e-9 <= neff <= len(weights) + 1e-9
    assert neff_scaled == pytest.approx(neff, rel=1e-9, abs=1e-9)
    assert neff_equal == pytest.approx(float(len(weights)), rel=1e-9, abs=1e-9)
    assert training.IPW_WEIGHT_MIN <= w_clamped <= training.IPW_WEIGHT_MAX
    assert training.compute_kish_neff([]) == 0.0
    assert training.compute_kish_neff([0.0, -1.0, float("nan"), float("inf")]) == 0.0
    assert training.compute_ipw_weight(None, None) == pytest.approx(1.0)
    assert training.compute_ipw_weight("random", -6.0) > training.compute_ipw_weight("uncertain", -6.0) > training.compute_ipw_weight("suspicious", -6.0)
    assert training.compute_ipw_weight("random", -6.0) > training.compute_ipw_weight("random", -2.0) > training.compute_ipw_weight("random", 2.0) > training.compute_ipw_weight("random", 6.0)


@given(
    p0=st.floats(min_value=1e-4, max_value=0.95, allow_nan=False, allow_infinity=False),
    p1=st.floats(min_value=1e-4, max_value=0.95, allow_nan=False, allow_infinity=False),
    p2=st.floats(min_value=1e-4, max_value=0.95, allow_nan=False, allow_infinity=False),
    alpha_0_u=st.floats(min_value=20.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    n_obs=st.integers(min_value=20, max_value=60),
    n_exact=st.integers(min_value=0, max_value=20),
)
@hyp_settings(max_examples=30, deadline=None)
def test_ipw_u_shrinkage_simplex_and_clamping_property(p0: float, p1: float, p2: float, alpha_0_u: float, n_obs: int, n_exact: int) -> None:
    """Verify _shrink_comparison_u preserves [1e-6, 1-1e-6] bounds and simplex normalization when n_eff >= gate."""
    # Arrange
    lv0 = MagicMock(_fix_u_probability=False, comparison_vector_value=2, is_null_level=False, _comparison_level_dict={}, _u_probability=p0)
    lv1 = MagicMock(_fix_u_probability=False, comparison_vector_value=1, is_null_level=False, _comparison_level_dict={}, _u_probability=p1)
    lv2 = MagicMock(_fix_u_probability=False, comparison_vector_value=0, is_null_level=False, _comparison_level_dict={}, _u_probability=p2)
    comp = MagicMock(output_column_name="fn")
    k_exact = min(n_exact, n_obs)
    obs = [(2, 1.0)] * k_exact + [(0, 1.0)] * (n_obs - k_exact)

    # Act
    n_eff, updated = training._shrink_comparison_u(comp, [lv0, lv1, lv2], [p0, p1, p2], obs, alpha_0_u=alpha_0_u, min_n_eff=20.0)
    out = [float(lv._u_probability) for lv in (lv0, lv1, lv2)]

    # Assert
    assert updated is True
    assert n_eff == pytest.approx(float(n_obs))
    assert sum(out) == pytest.approx(1.0, abs=1e-9)
    assert all(training.PROB_EPSILON <= u <= 1.0 - training.PROB_EPSILON for u in out)


def _seed_u_learning_records(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("CREATE TABLE df_u_ipw (unique_id INT, fn VARCHAR, sn VARCHAR);")
    rows = [(i, "Alice" if i <= 30 else f"Name{i}", "Smith" if i % 2 == 0 else f"Sur{i}") for i in range(1, 61)]
    con.executemany("INSERT INTO df_u_ipw VALUES (?, ?, ?)", rows)


def _make_u_linker(con: duckdb.DuckDBPyConnection) -> Any:
    cfg = {
        "link_type": "dedupe_only",
        "probability_two_random_records_match": 0.05,
        "comparisons": [
            {
                "output_column_name": "fn",
                "comparison_levels": [
                    {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.2},
                    {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.8},
                ],
            },
            {
                "output_column_name": "sn",
                "comparison_levels": [
                    {"sql_condition": '"sn_l" IS NULL OR "sn_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"sn_l" = "sn_r"', "m_probability": 0.9, "u_probability": 0.1},
                    {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                ],
            },
        ],
    }
    return predict.create_splink_linker(con, "df_u_ipw", cfg, validate_settings=False)


def test_estimate_u_from_pairwise_labels_noop_gates_and_extreme_weights(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify zero 0.0 labels, sparse (<20) negatives, and extreme-weight low-n_eff samples leave baseline u_0 unchanged."""
    # Arrange
    con = ephemeral_duckdb_con
    _seed_u_learning_records(con)
    con.execute(
        "CREATE TABLE lbl_u_pos (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_u_pos VALUES (1, 2, 1.0), (2, 3, 1.0); "
        "CREATE TABLE lbl_u_empty (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "CREATE TABLE lbl_u_noscore (unique_id_l INT, unique_id_r INT); INSERT INTO lbl_u_noscore VALUES (1, 2); "
        "CREATE TABLE lbl_u_sparse (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, queue_source VARCHAR); "
        "CREATE TABLE lbl_u_extreme (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, sampling_propensity DOUBLE);"
    )
    con.executemany("INSERT INTO lbl_u_sparse VALUES (?, ?, 0.0, 'random')", [(1, i) for i in range(2, 20)])
    # 1 extreme low-propensity row (winsorized w=10.0) + 24 high-propensity rows (winsorized w=0.05) -> n_eff ≈ 1.25 < 20.0
    extreme_rows = [(1, 2, 0.0, 1e-6)] + [(1, i, 0.0, 100.0) for i in range(3, 27)]
    con.executemany("INSERT INTO lbl_u_extreme VALUES (?, ?, ?, ?)", extreme_rows)

    lnk = _make_u_linker(con)
    u0 = [float(lv.u_probability or 0.0) for c in lnk._settings_obj.comparisons for lv in c.comparison_levels if not lv.is_null_level]

    # Act: default enable_u_learning=False is a no-op; explicit enable_u_learning=True enforces gates
    assert training.estimate_u_from_pairwise_labels(lnk, "lbl_u_extreme") == {}
    for tbl in ("lbl_u_pos", "lbl_u_empty", "lbl_u_noscore", "lbl_u_sparse"):
        assert training.estimate_u_from_pairwise_labels(lnk, tbl, enable_u_learning=True) == {}
    ext_summary = training.estimate_u_from_pairwise_labels(lnk, "lbl_u_extreme", enable_u_learning=True)
    u_after = [float(lv.u_probability or 0.0) for c in lnk._settings_obj.comparisons for lv in c.comparison_levels if not lv.is_null_level]

    # Assert
    assert u_after == u0
    assert ext_summary["fn"]["updated"] is False
    assert float(ext_summary["fn"]["n_eff"]) < 2.0
    with pytest.raises(ValueError, match="alpha_0_u"):
        training.estimate_u_from_pairwise_labels(lnk, "lbl_u_pos", enable_u_learning=True, alpha_0_u=10.0)
    with pytest.raises(ValueError, match="min_n_eff"):
        training.estimate_u_from_pairwise_labels(lnk, "lbl_u_pos", enable_u_learning=True, min_n_eff=0.0)
    with pytest.raises(ValueError, match="Weight bounds"):
        training.estimate_u_from_pairwise_labels(lnk, "lbl_u_pos", enable_u_learning=True, w_min=2.0, w_max=1.0)


def test_estimate_u_from_pairwise_labels_ipw_bias_correction_fixed_u_and_rollback(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify IPW de-biases active-learning 0.0 labels, respects _fix_u_probability, rolls back on error, and leaves m untouched."""
    # Arrange
    con = ephemeral_duckdb_con
    _seed_u_learning_records(con)
    # 25 random non-matching fn pairs (i=31..55 paired with 56: all disagree on fn) + 15 uncertain hard-negative fn-agreeing pairs (1..15 paired with 16)
    con.execute("CREATE TABLE lbl_u_bias (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, queue_source VARCHAR);")
    bias_rows = [(i, 56, 0.0, "random") for i in range(31, 56)] + [(i, 16, 0.0, "uncertain") for i in range(1, 16)]
    con.executemany("INSERT INTO lbl_u_bias VALUES (?, ?, ?, ?)", bias_rows)

    lnk_ipw = _make_u_linker(con)
    lnk_unif = _make_u_linker(con)
    con.execute("CREATE TABLE lbl_u_unif AS SELECT unique_id_l, unique_id_r, clerical_match_score FROM lbl_u_bias")
    # Fix sn u probabilities on lnk_ipw to verify _fix_u_probability preservation
    sn_lvs = [lv for lv in lnk_ipw._settings_obj.comparisons[1].comparison_levels if not lv.is_null_level]
    sn_lvs[0]._fix_u_probability = True
    sn_lvs[1]._fix_u_probability = True

    # Act
    summary = training.estimate_u_from_pairwise_labels(lnk_ipw, "lbl_u_bias", enable_u_learning=True, alpha_0_u=50.0, min_n_eff=20.0)
    training.estimate_u_from_pairwise_labels(lnk_unif, "lbl_u_unif", enable_u_learning=True, alpha_0_u=50.0, min_n_eff=20.0)
    fn_ipw = [float(lv.u_probability or 0.0) for lv in lnk_ipw._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    fn_unif = [float(lv.u_probability or 0.0) for lv in lnk_unif._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    fn_m = [float(lv.m_probability or 0.0) for lv in lnk_ipw._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]

    # Exception rollback check
    lnk_err = _make_u_linker(con)
    monkeypatch.setattr(training, "_run_unfloored_labels_pipeline", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("u pipe fail")))
    with pytest.raises(RuntimeError, match="u pipe fail"):
        training.estimate_u_from_pairwise_labels(lnk_err, "lbl_u_bias", enable_u_learning=True)
    monkeypatch.undo()
    err_u = [float(lv.u_probability or 0.0) for lv in lnk_err._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    leaked = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_neg_lbls_%'").fetchall()]

    # Assert: IPW downweights uncertain fn-agreeing hard negatives so u(exact) moves strictly lower than unweighted and below prior 0.2
    assert summary["fn"]["updated"] is True
    assert float(summary["fn"]["n_eff"]) >= 20.0
    assert fn_ipw[0] < fn_unif[0]
    assert fn_ipw[0] < 0.2
    assert sum(fn_ipw) == pytest.approx(1.0, abs=1e-9)
    assert all(training.PROB_EPSILON <= p <= 1.0 - training.PROB_EPSILON for p in fn_ipw)
    assert fn_m == pytest.approx([0.9, 0.1])
    assert [float(lv.u_probability or 0.0) for lv in sn_lvs] == pytest.approx([0.1, 0.9])
    assert err_u == pytest.approx([0.2, 0.8])
    assert leaked == []


def test_kish_neff_extreme_scale_stability_and_nan_gate_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compute_kish_neff resists overflow/underflow at 1e±200..1e±308 and _shrink_comparison_u rejects NaN n_eff."""
    # Act & Assert: scale stability
    assert training.compute_kish_neff([1e-200, 1e-200]) == pytest.approx(2.0)
    assert training.compute_kish_neff([1e200, 1e200]) == pytest.approx(2.0)
    assert training.compute_kish_neff([1e-308, 1e-308]) == pytest.approx(2.0)
    assert training.compute_kish_neff([1e308, 1e308]) == pytest.approx(2.0)
    assert training.compute_kish_neff([1e308, 1e-308]) == pytest.approx(1.0)

    # Arrange: NaN n_eff must NOT bypass the min_n_eff gate
    lv0 = MagicMock(_fix_u_probability=False, comparison_vector_value=1, is_null_level=False, _comparison_level_dict={}, _u_probability=0.2)
    lv1 = MagicMock(_fix_u_probability=False, comparison_vector_value=0, is_null_level=False, _comparison_level_dict={}, _u_probability=0.8)
    comp = MagicMock(output_column_name="fn")
    monkeypatch.setattr(training, "compute_kish_neff", lambda _w: float("nan"))

    # Act
    n_eff, updated = training._shrink_comparison_u(comp, [lv0, lv1], [0.2, 0.8], [(1, 1.0)] * 25, alpha_0_u=50.0, min_n_eff=20.0)

    # Assert
    assert math.isnan(n_eff)
    assert updated is False
    assert lv0._u_probability == pytest.approx(0.2)
    assert lv1._u_probability == pytest.approx(0.8)


def test_estimate_u_blocking_column_exclusion_and_propensity_override(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify estimate_u_from_pairwise_labels skips comparisons referencing blocking columns unless calibrated propensity or allow_blocked_comparisons=True is supplied."""
    # Arrange
    con = ephemeral_duckdb_con
    _seed_u_learning_records(con)
    con.execute(
        "CREATE TABLE lbl_blk_no_prop (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, queue_source VARCHAR); "
        "CREATE TABLE lbl_blk_full_prop (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, sampling_propensity DOUBLE); "
        "CREATE TABLE lbl_blk_partial_prop (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, sampling_propensity DOUBLE);"
    )
    # 25 pairs agreeing on fn and disagreeing on sn (1..25 paired with 27) -> uniform weight (n_eff=25); fn u would explode if not excluded
    base_pairs = [(i, 27) for i in range(1, 26)]
    con.executemany("INSERT INTO lbl_blk_no_prop VALUES (?, ?, 0.0, 'random')", base_pairs)
    con.executemany("INSERT INTO lbl_blk_full_prop VALUES (?, ?, 0.0, 0.5)", base_pairs)
    con.executemany("INSERT INTO lbl_blk_partial_prop VALUES (?, ?, 0.0, ?)", [(a, b, 0.5 if idx > 0 else None) for idx, (a, b) in enumerate(base_pairs)])

    def _blocked_linker() -> Any:
        cfg = {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": 0.05,
            "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
            "comparisons": [
                {
                    "output_column_name": "fn",
                    "comparison_levels": [
                        {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
                        {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.2},
                        {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.8},
                    ],
                },
                {
                    "output_column_name": "sn",
                    "comparison_levels": [
                        {"sql_condition": '"sn_l" IS NULL OR "sn_r" IS NULL', "is_null_level": True},
                        {"sql_condition": '"sn_l" = "sn_r"', "m_probability": 0.9, "u_probability": 0.1},
                        {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                    ],
                },
            ],
        }
        return predict.create_splink_linker(con, "df_u_ipw", cfg, validate_settings=False)

    # Act: default skips blocked fn, updates unblocked sn; partial propensity also skips fn
    lnk_def = _blocked_linker()
    s_def = training.estimate_u_from_pairwise_labels(lnk_def, "lbl_blk_no_prop", enable_u_learning=True, alpha_0_u=50.0, min_n_eff=20.0)
    fn_def = [float(lv.u_probability or 0.0) for lv in lnk_def._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]

    lnk_part = _blocked_linker()
    s_part = training.estimate_u_from_pairwise_labels(lnk_part, "lbl_blk_partial_prop", enable_u_learning=True, alpha_0_u=50.0, min_n_eff=20.0)

    # Act: explicit calibrated propensity OR allow_blocked_comparisons=True allows fn update
    lnk_prop = _blocked_linker()
    s_prop = training.estimate_u_from_pairwise_labels(lnk_prop, "lbl_blk_full_prop", enable_u_learning=True, alpha_0_u=50.0, min_n_eff=20.0)
    lnk_allow = _blocked_linker()
    s_allow = training.estimate_u_from_pairwise_labels(lnk_allow, "lbl_blk_no_prop", enable_u_learning=True, alpha_0_u=50.0, min_n_eff=20.0, allow_blocked_comparisons=True)

    # Assert
    assert s_def["fn"]["updated"] is False
    assert s_def["fn"].get("skipped_blocked") is True
    assert s_def["sn"]["updated"] is True
    assert fn_def == pytest.approx([0.2, 0.8])
    assert s_part["fn"]["updated"] is False
    assert s_part["fn"].get("skipped_blocked") is True
    assert s_prop["fn"]["updated"] is True
    assert s_allow["fn"]["updated"] is True


def test_evaluate_labeled_calibration_metrics_and_single_class_none(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify evaluate_labeled_calibration computes finite Brier/PR-AUC/max-F1 on two-class labels and returns None on empty/one-class sets."""
    # Arrange
    con = ephemeral_duckdb_con
    _seed_u_learning_records(con)
    con.execute(
        "CREATE TABLE lbl_cal_both (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_cal_both VALUES (1, 2, 1.0), (2, 4, 1.0), (31, 32, 0.0), (33, 34, 0.0); "
        "CREATE TABLE lbl_cal_neg_only (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_cal_neg_only VALUES (31, 32, 0.0), (33, 34, 0.0); "
        "CREATE TABLE lbl_cal_empty (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_cal_empty VALUES (1, 2, NULL);"
    )
    lnk = _make_u_linker(con)

    # Act
    both = training.evaluate_labeled_calibration(lnk, "lbl_cal_both")
    neg_only = training.evaluate_labeled_calibration(lnk, "lbl_cal_neg_only")
    empty = training.evaluate_labeled_calibration(lnk, "lbl_cal_empty")

    # Assert
    assert both is not None
    assert 0.0 <= both["brier"] <= 1.0
    assert 0.0 <= both["pr_auc"] <= 1.0
    assert 0.0 <= both["max_f1"] <= 1.0
    assert neg_only is None
    assert empty is None


def _kl_div(p: list[float], q: list[float]) -> float:
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q, strict=True))


@st.composite
def _simplex_case_strategy(draw: st.DrawFn) -> tuple[list[float], float, float, list[float]]:
    k = draw(st.integers(min_value=2, max_value=8))
    eps = draw(st.floats(min_value=1e-6, max_value=0.05, allow_nan=False, allow_infinity=False))
    total_mass = draw(st.floats(min_value=k * eps + 1e-4, max_value=1.0, allow_nan=False, allow_infinity=False))
    weights = draw(st.lists(st.floats(min_value=1e-9, max_value=1e3, allow_nan=False, allow_infinity=False), min_size=k, max_size=k))
    alt_raw = draw(st.lists(st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False), min_size=k, max_size=k))
    alt_sum = sum(alt_raw)
    slack = total_mass - k * eps
    alt_feasible = [eps + slack * (a / alt_sum if alt_sum > 0.0 else 1.0 / k) for a in alt_raw]
    return weights, total_mass, eps, alt_feasible


@hyp_settings(max_examples=80, deadline=None)
@given(case=_simplex_case_strategy())
def test_project_bounded_simplex_hypothesis_invariants_and_kl_minimality(case: tuple[list[float], float, float, list[float]]) -> None:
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


def test_h5_holdout_rejects_negative_band_id_and_nonpositive_band_population(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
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
    lnk = predict.create_splink_linker(con, "h5_src", {"link_type": "dedupe_only", "probability_two_random_records_match": 0.2, "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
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
    with pytest.raises(ValueError, match="non-positive population"):
        training.compute_horvitz_thompson_truth_space_from_scored(con, zero_pop_sql, [10, 0, 10, 10])
    with pytest.raises(ValueError, match="non-positive population"):
        training.compute_horvitz_thompson_truth_space_from_scored(con, zero_pop_sql, {1: -5.0})
