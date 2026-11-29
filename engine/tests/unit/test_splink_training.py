"""Unit tests for Splink Layer EM training, Dirichlet m-estimation, prior estimation, blocking analysis, and charts."""

from __future__ import annotations

import tempfile
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
import splink.comparison_library as cl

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


@pytest.mark.parametrize("label_pair", [(1, 2), (1, 3)], ids=["fixed-level-hit", "free-level-hit"])
def test_dirichlet_shrinkage_normalizes_around_fixed_m_probability(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, label_pair: tuple[int, int]
) -> None:
    """Fixed-level observations do not enter the free-level posterior, which is scaled to residual probability mass."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_fixed_mass (unique_id INT, fn VARCHAR); "
        "INSERT INTO df_fixed_mass VALUES (1, 'Alice'), (2, 'Alice'), (3, 'Bob'); "
        "CREATE TABLE labels_fixed_mass (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        f"INSERT INTO labels_fixed_mass VALUES ({label_pair[0]}, {label_pair[1]}, 1.0);"
    )
    linker = predict.create_splink_linker(con, "df_fixed_mass", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
    levels = [lv for lv in linker._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    fixed_level, free_level = levels
    _compat.set_level_probability(fixed_level, "m", 0.8)
    fixed_level._fix_m_probability = True

    training.estimate_m_from_pairwise_labels(linker, "labels_fixed_mass", alpha_0=20.0)

    assert fixed_level.m_probability == pytest.approx(0.8)
    assert free_level.m_probability == pytest.approx(0.2)
    assert sum(float(lv.m_probability) for lv in levels) == pytest.approx(1.0)


def test_dirichlet_shrinkage_preserves_zero_residual_mass(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_zero_residual (unique_id INT, fn VARCHAR); "
        "INSERT INTO df_zero_residual VALUES (1, 'Alice'), (2, 'Alice'); "
        "CREATE TABLE labels_zero_residual (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO labels_zero_residual VALUES (1, 2, 1.0);"
    )
    linker = predict.create_splink_linker(con, "df_zero_residual", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
    levels = [lv for lv in linker._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    fixed_level, free_level = levels
    _compat.set_level_probability(fixed_level, "m", 1.0)
    fixed_level._fix_m_probability = True

    training.estimate_m_from_pairwise_labels(linker, "labels_zero_residual")

    assert fixed_level.m_probability == 1.0
    assert free_level.m_probability == 0.0
    assert sum(float(lv.m_probability) for lv in levels) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "fixed_values",
    [(1.01, None), (-0.01, None), (float("nan"), None), (float("inf"), None), (0.6, 0.6)],
    ids=["over-one", "negative", "nan", "infinite", "total-over-one"],
)
def test_dirichlet_shrinkage_rejects_invalid_fixed_m_probabilities(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, fixed_values: tuple[float, float | None]
) -> None:
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE df_invalid_fixed_mass (unique_id INT, fn VARCHAR); "
        "INSERT INTO df_invalid_fixed_mass VALUES (1, 'Alice'), (2, 'Alice'); "
        "CREATE TABLE labels_invalid_fixed_mass (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO labels_invalid_fixed_mass VALUES (1, 2, 1.0);"
    )
    linker = predict.create_splink_linker(con, "df_invalid_fixed_mass", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
    levels = [lv for lv in linker._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    for level, probability in zip(levels, fixed_values, strict=True):
        if probability is not None:
            _compat.set_level_probability(level, "m", probability)
            level._fix_m_probability = True

    with pytest.raises(ValueError, match="Fixed m probabilities"):
        training.estimate_m_from_pairwise_labels(linker, "labels_invalid_fixed_mass")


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
    free_prior_total = sum(
        float(_compat.safe_level_probabilities(lv, raw=False)[0] or 0.0)
        for lv in sn_comp.comparison_levels
        if not lv.is_null_level and lv is not fixed_lvl
    )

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
    training.estimate_m_from_pairwise_labels(linker_fix, "lbl_exact_hit", alpha_0=20.0)

    linker_mle = predict.create_splink_linker(con, "df_reuse", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False)
    mle_levels = [lv for lv in linker_mle._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    training.estimate_m_from_pairwise_labels(linker_mle, "lbl_exact_hit", alpha_0=0.0)

    # Assert
    assert shrunk_exact == pytest.approx((20.0 * m0_exact) / 21.0)
    assert shrunk_lev1 == pytest.approx((1.0 + 20.0 * m0_lev1) / 21.0)
    assert float(fn_levels[0].m_probability or 0.0) == pytest.approx(shrunk_exact)
    assert float(fn_levels[1].m_probability or 0.0) == pytest.approx(shrunk_lev1)
    assert "parameter_estimate_comparisons_chart" in charts
    assert fix_levels[0].m_probability == pytest.approx(0.95)
    assert sum(float(lv.m_probability) for lv in fix_levels[1:]) == pytest.approx(0.05)
    assert sum(float(lv.m_probability) for lv in fix_levels) == pytest.approx(1.0)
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
